"""Reuse training norms within an eligible batched RBF prediction call."""
import __future__
import math
from inspect import CO_NESTED
from pathlib import Path
import sys
from types import CodeType, FunctionType
import numpy as np
from scipy.sparse import csr_array, csr_matrix
import sklearn
import sklearn.metrics.pairwise as pairwise
import sklearn.utils.extmath as extmath
from . import _rbf
from . import kernel_utils as ku
from . import _sparse_features as sparse_features
from . import _guarded_rbf as guarded
from ._named_dispatch import encode_cleanup_table, named_dispatch_layout
from ._named_executor import named_executor_ok

_ROW_NORMS = getattr(extmath, 'row_norms', None)
_PAIRWISE = ku.pairwise_kernels
_RBF = getattr(pairwise, 'rbf_kernel', None)
_EUCLIDEAN = pairwise.euclidean_distances
_CHECK = getattr(pairwise, 'check_pairwise_arrays', None)
_NORM_SUM = _rbf.norm_sum_rbf
_SUM_WITH_NORMS = _rbf._norm_sum_rbf_with_norms
_CSR_CANONICAL = sparse_features.csr_is_canonical
_SPARSE_FEATURES = sparse_features.canonical_sparse_features
_CHECKED_BASIS = sparse_features.checked_prediction_basis
_GUARDED_RBF = guarded.guarded_rbf
_SPARSE_DOT = extmath.safe_sparse_dot
_BATCHED_RBF_MODES = ('sklearn', 'norm_sum') + ku._GUARDED_RBF_MODES + guarded.OWNED_MODES


def _closure_forwarder(target):
    def forward(*args, **kwargs):
        return target(*args, **kwargs)
    return forward


def _global_forwarder(*args, **kwargs):
    return _closure_forwarder(*args, **kwargs)


def _zero_arg_closure(target):
    def forward():
        return target()
    return forward


def _zero_arg_global():
    return _global_forwarder()


def _explicit_forwarders(signature, calls):
    # Only the literal evaluator signatures below are compiled. Both scopes
    # use this interpreter's bytecode, including how it encodes keyword names.
    pairs = []
    for call in calls:
        scope = {}
        exec(f'def direct({signature}):\n    return target({call})\n'
             f'def enclosing(target):\n    def closed({signature}):\n'
             f'        return target({call})\n    return closed\n', scope)
        pairs.append((scope['enclosing'](None), scope['direct']))
    return pairs


_EVALUATOR_FORWARDERS = {
    'rbf_kernel': _explicit_forwarders('X, Y=None, gamma=None',
        ('X, Y, gamma=gamma', 'X, Y, gamma', 'X, Y=Y, gamma=gamma', 'X=X, Y=Y, gamma=gamma')),
    'safe_sparse_dot': _explicit_forwarders('a, b, *, dense_output=False',
        ('a, b, dense_output=dense_output', 'a=a, b=b, dense_output=dense_output')),
}


def _same_forward_signature(function, template):
    code, reference = function.__code__, template.__code__
    if (code.co_argcount != reference.co_argcount or code.co_posonlyargcount != reference.co_posonlyargcount
            or code.co_kwonlyargcount != reference.co_kwonlyargcount or code.co_varnames != reference.co_varnames
            or code.co_consts[1:] != reference.co_consts[1:]):
        return False
    # Compare defaults by identity (None and False) without invoking caller
    # equality. Each prediction and fit reads the actual defaults again.
    actual, expected = function.__defaults__ or (), template.__defaults__ or ()
    kws, expected_kws = function.__kwdefaults__ or {}, template.__kwdefaults__ or {}
    return (len(actual) == len(expected) and all(a is b for a, b in zip(actual, expected))
            and type(kws) is dict and kws.keys() == expected_kws.keys()
            and all(kws[key] is value for key, value in expected_kws.items()))


def _forward_target(function, *, allow_zero_args=False, evaluator=None):
    """Recognize only a single, unconditional call with the original arguments."""
    code = function.__code__
    if code.co_exceptiontable or code.co_cellvars:
        return None
    if code.co_argcount or code.co_kwonlyargcount:
        references = ((closed.__code__, direct.__code__)
                      for closed, direct in _EVALUATOR_FORWARDERS.get(evaluator, ())
                      if _same_forward_signature(function, closed))
    elif function.__defaults__ or function.__kwdefaults__:
        return None
    elif code.co_nlocals == 2:
        references = ((_CLOSURE_FORWARD, _GLOBAL_FORWARD),)
    elif allow_zero_args and code.co_nlocals == 0:
        references = ((_ZERO_ARG_CLOSURE, _ZERO_ARG_GLOBAL),)
    else:
        return None
    # Compare with the compiler of the running interpreter. Names/locations
    # may differ. No constants, attribute lookups, additional instructions,
    # handlers, generators or argument defaults can participate in the call.
    for closure, direct in references:
        if (code.co_code == closure.co_code and not code.co_names and len(code.co_freevars) == 1
                and not (code.co_flags ^ closure.co_flags) & ~_FORWARD_METADATA_FLAGS):
            try:
                return function.__closure__[0].cell_contents
            except ValueError:
                return None
        if (code.co_code == direct.co_code and not code.co_freevars and len(code.co_names) == 1
                and not (code.co_flags ^ direct.co_flags) & ~_FORWARD_METADATA_FLAGS
                and type(function.__globals__) is dict):
            return function.__globals__.get(code.co_names[0])
    return None


_CLOSURE_FORWARD = _closure_forwarder(None).__code__
_GLOBAL_FORWARD = _global_forwarder.__code__
_ZERO_ARG_CLOSURE = _zero_arg_closure(None).__code__
_ZERO_ARG_GLOBAL = _zero_arg_global.__code__
_FORWARD_METADATA_FLAGS = CO_NESTED | __future__.annotations.compiler_flag


def _validation_wrapper(function, filename, resolve):
    owner = function.__globals__.get('__name__')
    provider = sys.modules.get(owner) if type(owner) is str and owner.startswith('sklearn.') else None
    if (provider is None or vars(provider) is not function.__globals__
            or filename != resolve(provider.__file__)
            or not filename.is_relative_to(resolve(sklearn.__file__).parent)):
        return False
    factory = vars(provider).get('validate_params')
    if type(factory) is not FunctionType:
        return False
    # Compare against the installed factory's actual code, including when its
    # provider moves. A same-file wrapper or a copied __wrapped__ is insufficient.
    code = function.__code__
    return (any(code == body for decorator in factory.__code__.co_consts
                if type(decorator) is type(code) and decorator.co_name == 'decorator'
                for body in decorator.co_consts if type(body) is type(code) and body.co_name == 'wrapper')
            and 'func' in code.co_freevars
            and function.__closure__[code.co_freevars.index('func')].cell_contents
                is function.__dict__['__wrapped__'])


def _source_implementation(function, module, name, *, _resolved=None, _allow_forward=False,
                           _allow_zero_args=False):
    """Identify the installed implementation beneath recognized wrappers."""
    def resolve(value):
        path = Path(value)
        if _resolved is None:
            return path.resolve()
        if path not in _resolved:
            _resolved[path] = path.resolve()
        return _resolved[path]

    try:
        # sklearn's own parameter decorators are supported. A caller wrapper
        # remains observable even when functools.wraps supplies __wrapped__.
        source = resolve(module.__file__)
        f = function
        seen = set()
        while type(f) is FunctionType:
            if f in seen:
                return None
            seen.add(f)
            if _allow_forward:
                target = _forward_target(f, allow_zero_args=_allow_zero_args, evaluator=name)
                if target is not None:
                    f = target
                    continue
            if '__wrapped__' not in f.__dict__:
                break
            if not _validation_wrapper(f, resolve(f.__code__.co_filename), resolve):
                return None
            f = f.__dict__['__wrapped__']
        if (type(f) is FunctionType and f.__module__ == module.__name__
                and f.__code__.co_name == name and f.__code__.co_qualname == name
                and resolve(f.__code__.co_filename) == source):
            return f
    except (AttributeError, TypeError, ValueError):
        pass
    return None


def _source_function(function, module, name, *, _resolved=None, _allow_forward=False):
    return _source_implementation(function, module, name, _resolved=_resolved,
                                  _allow_forward=_allow_forward) is not None


def _source_functions_ok():
    # A single initialization checks several functions from the same files.
    # Resolve each path once in this pass; do not retain filesystem state for
    # later direct checks or a module reload.
    resolved = {}
    functions = (
        (_ROW_NORMS, extmath, 'row_norms'),
        (_RBF, pairwise, 'rbf_kernel'),
        (_PAIRWISE, pairwise, 'pairwise_kernels'),
        (_EUCLIDEAN, pairwise, 'euclidean_distances'),
        (_CHECK, pairwise, 'check_pairwise_arrays'),
        (_NORM_SUM, _rbf, 'norm_sum_rbf'),
        (_SUM_WITH_NORMS, _rbf, '_norm_sum_rbf_with_norms'),
    )
    # Preserve eager checking of every helper, including exception behavior.
    return all(tuple(_source_function(*args, _resolved=resolved) for args in functions))


_SOURCE_OK = _source_functions_ok()
_DOT_SOURCE_OK = _source_function(_SPARSE_DOT, extmath, 'safe_sparse_dot')
_DOT_CODE = getattr(_SPARSE_DOT, '__code__', None)
_KERNEL_METRICS = getattr(pairwise, 'kernel_metrics', None)
_KERNEL_METRICS_SOURCE_OK = _source_function(_KERNEL_METRICS, pairwise, 'kernel_metrics')


def _dispatch_references():
    # Compile the supported imports and returns from one selector. The current
    # compiler encodes import levels, local slots and comprehension handlers.
    # Adapted from sklearn's BSD-3-Clause pairwise_kernels (see LICENSE.txt).
    selector = """\
def dispatch(X, Y=None, metric='linear', *, filter_params=False, n_jobs=None, **kwds):
    'Select the named kernel and dispatch it.'
    from IMPORT_PATH import Kernel as GPKernel
    if metric == 'precomputed':
        X, _ = check_pairwise_arrays(X, Y, precomputed=True)
        return X
    elif isinstance(metric, GPKernel):
        func = metric.__call__
    elif metric in PAIRWISE_KERNEL_FUNCTIONS:
        if filter_params:
            kwds = {k: kwds[k] for k in kwds if k in KERNEL_PARAMS[metric]}
        func = PAIRWISE_KERNEL_FUNCTIONS[metric]
    elif callable(metric):
        func = partial(_pairwise_callable, metric=metric, **kwds)
"""
    call = '_parallel_pairwise(X, Y, func, n_jobs, **kwds)'
    references = {}
    for path in ('..gaussian_process.kernels', 'sklearn.gaussian_process.kernels'):
        variants = []
        for ending in (f'    return {call}', f'    result = {call}\n    return result'):
            module = compile(selector.replace('IMPORT_PATH', path) + ending, __file__, 'exec')
            variants.append(next(value for value in module.co_consts if type(value) is CodeType))
        references[path.lstrip('.')] = variants
    return references


_DISPATCH_REFERENCES = _dispatch_references()


def _dispatch_handlers_match(code, reference):
    if code.co_exceptiontable == reference.co_exceptiontable:
        return True
    # CPython can split the inlined comprehension's cleanup range around
    # the loop-back branch after its membership test. Installed .pyc files
    # and the running compiler can use either encoding for identical code.
    from dis import Bytecode, get_instructions
    entries = Bytecode(reference).exception_entries
    if len(entries) not in (1, 2):
        return False
    start, end = entries[0].start, entries[-1].end
    # Preserve coverage of every evaluation, including CONTAINS_OP itself.
    # The matched dispatcher has only this one membership-test loop. Both
    # layouts restore the temporary and re-raise if the evaluation fails.
    ops = list(get_instructions(reference))
    for test, branch, marker, back, resume in zip(ops, ops[1:], ops[2:], ops[3:], ops[4:]):
        if (start < branch.offset < resume.offset < end and
                (test.opname, branch.opname, marker.opname, back.opname) ==
                ('CONTAINS_OP', 'POP_JUMP_IF_TRUE', 'NOT_TAKEN', 'JUMP_BACKWARD')):
            handler = entries[0].target, entries[0].depth, entries[0].lasti
            joined = encode_cleanup_table([(start, end, *handler)])
            split = encode_cleanup_table([(start, branch.offset, *handler), (resume.offset, end, *handler)])
            return (reference.co_exceptiontable, code.co_exceptiontable) in ((joined, split), (split, joined))
    return False


def _dispatch_code_matches(code, reference):
    # CPython 3.11 emits a nested dict-comprehension code object; later
    # interpreters inline it. Compare against the current compiler in either case.
    # Only named arguments are bound by spelling. Other fast locals in these
    # bodies are accessed exclusively by slot, including the returned result.
    named = reference.co_argcount + reference.co_kwonlyargcount
    return (code.co_code == reference.co_code and _dispatch_handlers_match(code, reference)
            and code.co_nlocals == reference.co_nlocals and code.co_varnames[:named] == reference.co_varnames[:named]
            and code.co_freevars == reference.co_freevars
            and code.co_cellvars == reference.co_cellvars and code.co_argcount == reference.co_argcount
            and code.co_kwonlyargcount == reference.co_kwonlyargcount
            and code.co_posonlyargcount == reference.co_posonlyargcount
            and not (code.co_flags ^ reference.co_flags) & ~_FORWARD_METADATA_FLAGS)


def _match_dispatch_names(actual, expected, bindings):
    if len(actual) != len(expected):
        return False
    for live, original in zip(actual, expected):
        if original in bindings and bindings[original] is None:
            bindings[original] = live
        elif live != bindings.get(original, original):
            return False
    return True


def _exact_dispatch_layout(code, *, with_filter=False):
    for module_name, variants in _DISPATCH_REFERENCES.items():
        if module_name in code.co_names:
            break
    else:
        return None
    reference = next((ref for ref in variants if _dispatch_code_matches(code, ref)), None)
    if reference is None:
        return None
    bindings = {'PAIRWISE_KERNEL_FUNCTIONS': None, '_parallel_pairwise': None}
    if with_filter:
        bindings['KERNEL_PARAMS'] = None
    if not _match_dispatch_names(code.co_names, reference.co_names, bindings):
        return None
    if len(code.co_consts) != len(reference.co_consts):
        return None
    for actual, expected in zip(code.co_consts, reference.co_consts):
        if expected == 'Select the named kernel and dispatch it.':
            continue  # Only the reference's unused docstring may differ.
        if type(actual) is not type(expected):
            return None
        if type(expected) is CodeType:
            if (not _dispatch_code_matches(actual, expected)
                    or not _match_dispatch_names(actual.co_names, expected.co_names, bindings)
                    or actual.co_consts != expected.co_consts):
                return None
        elif actual != expected:
            return None
    return tuple(bindings.values())


def _dispatch_layout(code):
    layout = _exact_dispatch_layout(code)
    if layout is not None:
        return layout
    for variants in _DISPATCH_REFERENCES.values():
        for ref in variants:
            if code.co_code == ref.co_code and not _dispatch_handlers_match(code, ref):
                return None
    return named_dispatch_layout(code, _DISPATCH_REFERENCES)


def _dispatch_helper_implementation(helper, name, *, allow_forward):
    # A renamed binding can retain the existing implementation or refer to a
    # correspondingly renamed sklearn definition. A caller's wrapper still
    # has to forward unconditionally to one of these actual implementations.
    impl = _source_implementation(helper, pairwise, name, _allow_forward=allow_forward)
    if impl is None and name != '_parallel_pairwise':
        impl = _source_implementation(helper, pairwise, '_parallel_pairwise', _allow_forward=allow_forward)
    return impl


_PAIRWISE_IMPLEMENTATION = _source_implementation(_PAIRWISE, pairwise, 'pairwise_kernels')
_LAST_DISPATCH = (None, None)
_LAST_LEGACY_DISPATCH = (None, None)
_DISPATCH_HELPER = getattr(pairwise, '_parallel_pairwise', None)
_EXECUTOR_IMPL = _dispatch_helper_implementation(_DISPATCH_HELPER, '_parallel_pairwise', allow_forward=False)


def _linear_filter_keywords(dispatcher, keys, *, legacy=False):
    """Identify the selector and, independently, the keywords it forwards."""
    impl = (_PAIRWISE_IMPLEMENTATION if dispatcher is _PAIRWISE else
            _source_implementation(dispatcher, pairwise, 'pairwise_kernels', _allow_forward=True))
    layout = _exact_dispatch_layout(impl.__code__, with_filter=True) if impl is not None else None
    if layout is None or layout[2] is None:
        return False, None
    if not keys:
        return True, keys  # The recognized comprehension never reads the table.
    # The installed selector can rename its filter table. CPython 3.11 reads
    # it in a nested comprehension; newer compilers inline that same lookup.
    table = impl.__globals__.get(layout[2])
    allowed = table.get('linear') if type(table) is dict else None
    if (type(allowed) in (set, frozenset, list, tuple)
            and all(type(key) is str and (not legacy or key == 'dense_output') for key in allowed)):
        return True, keys.intersection(allowed)
    return True, None


def _sklearn_dispatch_helper_ok(dispatcher, name, *, n_jobs=None, forwarded=()):
    """Verify the selection branch, live registered kernel and executor."""
    global _LAST_DISPATCH
    impl = _PAIRWISE_IMPLEMENTATION if dispatcher is _PAIRWISE else None
    if impl is None:
        impl = _source_implementation(dispatcher, pairwise, 'pairwise_kernels', _allow_forward=True)
    if impl is None:
        return False
    # Eligible callers supply the named metric and may specify n_jobs. Check
    # the defaults used by the ordinary omitted-option paths as well.
    defaults = impl.__kwdefaults__
    if (type(defaults) is not dict or defaults.get('filter_params') is not False
            or defaults.get('n_jobs', False) is not None):
        return False
    if impl.__globals__.get('isinstance', impl.__builtins__.get('isinstance')) is not isinstance:
        return False
    code = impl.__code__
    previous, layout = _LAST_DISPATCH
    if code is not previous:
        layout = _dispatch_layout(code)
        _LAST_DISPATCH = code, layout
    if layout is None:
        return False
    registry, executor = layout
    actual = _registry_entry(impl.__globals__.get(registry), name)
    if (actual is None or actual is not _registered_sklearn_kernel(name)
            or actual is getattr(pairwise, 'euclidean_distances', None)):
        return False
    helper = impl.__globals__.get(executor)
    active = _EXECUTOR_IMPL if helper is _EXECUTOR_IMPL else _dispatch_helper_implementation(
        helper, executor, allow_forward=True)
    return active is not None and named_executor_ok(active, actual, n_jobs=n_jobs, forwarded=forwarded)


def _legacy_rbf_dispatch_ok(dispatcher):
    """Use the selector and executor recognition recorded by older guarded fits."""
    global _LAST_LEGACY_DISPATCH
    impl = _PAIRWISE_IMPLEMENTATION if dispatcher is _PAIRWISE else None
    if impl is None:
        impl = _source_implementation(dispatcher, pairwise, 'pairwise_kernels', _allow_forward=True)
    if impl is None:
        return False
    previous, layout = _LAST_LEGACY_DISPATCH
    if impl.__code__ is not previous:
        layout = _exact_dispatch_layout(impl.__code__)
        _LAST_LEGACY_DISPATCH = (impl.__code__, layout)
    if layout is None:
        return False
    registry, executor = layout
    actual = _registry_entry(impl.__globals__.get(registry), 'rbf')
    if actual is None or actual is not _registered_sklearn_kernel('rbf'):
        return False
    helper = impl.__globals__.get(executor)
    if helper is _DISPATCH_HELPER and _EXECUTOR_IMPL is not None:
        return True
    return _dispatch_helper_implementation(helper, executor, allow_forward=True) is not None


def _registry_entry(registry, name):
    try:
        return registry[name] if name in registry else None
    except (AttributeError, KeyError, TypeError):
        return None


def _registered_sklearn_kernel(name):
    """Read the live named-kernel entry through sklearn's public registry."""
    accessor = getattr(pairwise, 'kernel_metrics', None)
    if not (_KERNEL_METRICS_SOURCE_OK and accessor is _KERNEL_METRICS):
        # A substituted accessor could advertise a different callable than the
        # dispatcher uses. A transparent forwarder must still target sklearn.
        if _source_implementation(accessor, pairwise, 'kernel_metrics', _allow_forward=True,
                                  _allow_zero_args=True) is None:
            return None
    try:
        return _registry_entry(accessor(), name)
    except (AttributeError, NameError, TypeError):
        # The installed accessor can itself reference an unavailable binding.
        return None


def _gaussian_sources(bindings):
    # Read forwarding targets afresh. Both globals and closure cells can be
    # rebound without replacing the outer function.
    resolved = {}
    return all(_source_function(value, module, name, _resolved=resolved, _allow_forward=True)
               for value, module, name in bindings)


def guarded_imports_ok(mode):
    """Recheck dependency aliases retained by DWD when imported under a wrapper."""
    norm_first = mode in ku._GUARDED_NORM_SUM_MODES
    if (_SOURCE_OK and guarded.row_norms is _ROW_NORMS and guarded.check_pairwise_arrays is _CHECK
            and ((_DOT_SOURCE_OK and guarded.safe_sparse_dot is _SPARSE_DOT) if norm_first
                 else guarded.euclidean_distances is _EUCLIDEAN)):
        return True
    # An explicitly replaced DWD-local helper still receives its ordinary call.
    # For an imported dependency alias, a forwarder's target can change even
    # when the outer callable and the fitted marker retain their identities.
    imported = (
        (guarded.row_norms, _ROW_NORMS, extmath, 'row_norms'),
        (guarded.check_pairwise_arrays, _CHECK, pairwise, 'check_pairwise_arrays'),
    )
    if norm_first:
        imported += ((guarded.safe_sparse_dot, _SPARSE_DOT, extmath, 'safe_sparse_dot'),)
    else:
        imported += ((guarded.euclidean_distances, _EUCLIDEAN, pairwise, 'euclidean_distances'),)
    return _gaussian_sources((live, module, name) for live, captured, module, name in imported
                             if live is captured or any(live is item for item in guarded._IMPORTED_HELPERS))


def _sklearn_fallback_hooks():
    return (ku.pairwise_kernels, _registered_sklearn_kernel('rbf'), pairwise.euclidean_distances,
            getattr(pairwise, 'check_pairwise_arrays', None), getattr(pairwise, 'row_norms', None))


def _check_sklearn_fallback(hooks, *, allow_forward=False):
    # Check the bindings used by pairwise_kernels(metric='rbf'). A defining
    # module's alias can be replaced independently of the one actually called.
    definitions = (
        (_PAIRWISE, pairwise, 'pairwise_kernels'),
        (_RBF, pairwise, 'rbf_kernel'),
        (_EUCLIDEAN, pairwise, 'euclidean_distances'),
        (_CHECK, pairwise, 'check_pairwise_arrays'),
        (_ROW_NORMS, extmath, 'row_norms'),
    )
    resolved = {}
    verified = all(
        (_SOURCE_OK and hook is original)
        or _source_function(hook, module, name, _resolved=resolved, _allow_forward=allow_forward)
        for hook, (original, module, name) in zip(hooks, definitions)
    )
    return hooks, verified


# The registry is relevant only when replaying a historical fitted model.
_SKLEARN_FALLBACK = ((), False)


def sklearn_kernel_sources_ok():
    """Replay a guarded sklearn fit while honoring its actual custom hooks."""
    global _SKLEARN_FALLBACK
    if not _legacy_rbf_dispatch_ok(ku._IMPORTED_PAIRWISE_KERNELS):
        return False
    current = _sklearn_fallback_hooks()
    previous, verified = _SKLEARN_FALLBACK
    if verified and all(live is saved for live, saved in zip(current, previous)):
        return verified
    # A custom hook was present at import. Recognize restored originals once,
    # including plain wrappers that exposed no reference to the wrapped call.
    restored = _check_sklearn_fallback(current)
    if restored[1]:
        _SKLEARN_FALLBACK = restored
    return restored[1] or _check_sklearn_fallback(current, allow_forward=True)[1]


def sklearn_replay_dependencies_ok():
    """Only the sklearn hooks actually used by the unguarded fallback."""
    if not _legacy_rbf_dispatch_ok(ku._IMPORTED_PAIRWISE_KERNELS):
        return False
    if (ku.pairwise_kernels is ku._IMPORTED_PAIRWISE_KERNELS and
            not _gaussian_sources(((ku.pairwise_kernels, pairwise, 'pairwise_kernels'),))):
        return False
    return _gaussian_sources((
        (_registered_sklearn_kernel('rbf'), pairwise, 'rbf_kernel'),
        (pairwise.euclidean_distances, pairwise, 'euclidean_distances'),
        (getattr(pairwise, 'check_pairwise_arrays', None), pairwise, 'check_pairwise_arrays'),
        (getattr(pairwise, 'row_norms', None), extmath, 'row_norms'),
        (getattr(pairwise, 'safe_sparse_dot', None), extmath, 'safe_sparse_dot'),
    ))


def sklearn_distance_dot_ok():
    """euclidean_distances reads this module binding on every float64 call."""
    dot = getattr(pairwise, 'safe_sparse_dot', None)
    return ((_DOT_SOURCE_OK and dot is _SPARSE_DOT)
            or _gaussian_sources(((dot, extmath, 'safe_sparse_dot'),)))


def _norm_sum_row_bindings():
    """Remember verified row-norm functions that the fallback can call."""
    bindings = (_ROW_NORMS,)
    if _rbf._IMPORTED_ROW_NORMS is not _ROW_NORMS:
        bindings += (_rbf._IMPORTED_ROW_NORMS,)
    return tuple(f for f in bindings if (f is _ROW_NORMS and _SOURCE_OK)
                 or _source_function(f, extmath, 'row_norms'))


_NORM_SUM_ROWS = _norm_sum_row_bindings()


def norm_sum_kernel_sources_ok():
    """Observe custom fallback hooks independently of sklearn dispatch."""
    return (
        _rbf.norm_sum_rbf is _rbf._ORIGINAL_NORM_SUM_RBF
        and _rbf._norm_sum_rbf_with_norms is _rbf._ORIGINAL_SUM_WITH_NORMS
        and (any(_rbf.row_norms is original for original in _NORM_SUM_ROWS)
             or _gaussian_sources(((_rbf.row_norms, extmath, 'row_norms'),)))
    )


def _sparse_source_functions_ok():
    resolved = {}
    functions = (
        (_CSR_CANONICAL, sparse_features, 'csr_is_canonical'),
        (_SPARSE_FEATURES, sparse_features, 'canonical_sparse_features'),
        (_CHECKED_BASIS, sparse_features, 'checked_prediction_basis'),
        (_GUARDED_RBF, guarded, 'guarded_rbf'),
        (_SPARSE_DOT, extmath, 'safe_sparse_dot'),
    )
    return all(tuple(_source_function(*args, _resolved=resolved) for args in functions))


_SPARSE_SOURCE_OK = _sparse_source_functions_ok()


_GUARDED_SOURCE_OK = _source_function(_GUARDED_RBF, guarded, 'guarded_rbf')


def _common_evaluator_helpers_ok(mode):
    """Norm reuse requires unchanged evaluators for both dense and CSR inputs."""
    if (
        not _DOT_SOURCE_OK
        or extmath.safe_sparse_dot is not _SPARSE_DOT
        or getattr(pairwise, 'safe_sparse_dot', None) is not _SPARSE_DOT
        or _rbf.safe_sparse_dot is not _SPARSE_DOT
    ):
        return False
    if mode in ku._GUARDED_RBF_MODES and (
        not _GUARDED_SOURCE_OK
        or guarded.guarded_rbf is not _GUARDED_RBF
        or guarded.row_norms is not _ROW_NORMS
        or guarded.euclidean_distances is not _EUCLIDEAN
        or guarded.check_pairwise_arrays is not _CHECK
        or guarded.safe_sparse_dot is not _SPARSE_DOT
    ):
        return False
    return True


def _canonical_csr_inputs(train, query, original_query, *, owned=False):
    """Qualify unchanged canonical CSR storage for this prediction call only."""
    if not owned and not _SPARSE_SOURCE_OK:
        return False
    if any(
        type(x) not in (csr_matrix, csr_array)
        or x.ndim != 2
        or x.dtype != np.dtype('float64')
        or not x.dtype.isnative
        for x in (train, query, original_query)
    ):
        return False
    # Existing normalization and legacy-basis checks remain observable when
    # replaced. Noncanonical inputs use that original per-batch route, so this
    # optimization cannot suppress duplicate repair or unsafe-model refusal.
    if (
        sparse_features.csr_is_canonical is not _CSR_CANONICAL
        or sparse_features.canonical_sparse_features is not _SPARSE_FEATURES
        or ku.canonical_sparse_features is not _SPARSE_FEATURES
        or sparse_features.checked_prediction_basis is not _CHECKED_BASIS
        or ku.checked_prediction_basis is not _CHECKED_BASIS
    ):
        return False
    # Inspect the represented indices afresh. Never trust SciPy's mutable
    # canonicality flags, a prior prediction, or read-only status on buffers.
    return _CSR_CANONICAL(train) and _CSR_CANONICAL(query)


def standard_kernel_sources_ok():
    return (
        _SOURCE_OK
        and ku.pairwise_kernels is _PAIRWISE
        and pairwise.pairwise_kernels is _PAIRWISE
        and _legacy_rbf_dispatch_ok(_PAIRWISE)
        and getattr(extmath, 'row_norms', None) is _ROW_NORMS
        and getattr(pairwise, 'row_norms', None) is _ROW_NORMS
        and _rbf.row_norms is _ROW_NORMS
        and _rbf.norm_sum_rbf is _NORM_SUM
        and _rbf._norm_sum_rbf_with_norms is _SUM_WITH_NORMS
        and pairwise.rbf_kernel is _RBF
        and pairwise.euclidean_distances is _EUCLIDEAN
        and getattr(pairwise, 'check_pairwise_arrays', None) is _CHECK
        and _registered_sklearn_kernel('rbf') is _RBF
    )


# Fresh, call-local validation reuse. No array values or validation state survive
# a public prediction call. The original numerical core is unchanged.
from sklearn.utils import validation as _validation_module

_ARRAY_CHECK = getattr(pairwise, 'check_array', None)
_FINITE_CHECK = getattr(_validation_module, '_assert_all_finite', None)
_FITTED_CHECK = _validation_module.check_is_fitted
_FITTED_CHECK_CODE = (_FITTED_CHECK.__code__ if
                      _source_function(_FITTED_CHECK, _validation_module, 'check_is_fitted') else None)
_CONFIG_GET = sklearn.get_config
_config_module = sys.modules.get('sklearn._config')
_CORE = guarded._guarded_rbf_validated
_VALIDATION_SOURCE_OK = all((
    _source_function(_ARRAY_CHECK, _validation_module, 'check_array'),
    _source_function(_FINITE_CHECK, _validation_module, '_assert_all_finite'),
    _source_function(_CONFIG_GET, _config_module, 'get_config'),
    _source_function(_CORE, guarded, '_guarded_rbf_validated'),
))
_VALIDATION_FUNCTIONS = (
    _CHECK, _ARRAY_CHECK, _FINITE_CHECK, _CONFIG_GET, _GUARDED_RBF, _CORE,
)
_VALIDATION_CODES = tuple(getattr(f, '__code__', None) for f in _VALIDATION_FUNCTIONS)
_VALIDATION_DEFAULTS = tuple(
    getattr(f, '__defaults__', None) for f in _VALIDATION_FUNCTIONS
)
_VALIDATION_KWDEFAULTS = tuple(
    dict(getattr(f, '__kwdefaults__', None) or {}) for f in _VALIDATION_FUNCTIONS
)


def _validation_sources_unchanged(*, owned=False, allow_assume_finite=False):
    functions = (
        _CHECK if owned else guarded.check_pairwise_arrays,
        guarded.check_array if owned else getattr(pairwise, 'check_array', None),
        getattr(_validation_module, '_assert_all_finite', None), sklearn.get_config,
        guarded.guarded_rbf, guarded._guarded_rbf_validated,
    )
    return (
        _VALIDATION_SOURCE_OK
        and all(live is original for live, original in zip(functions, _VALIDATION_FUNCTIONS))
        and (owned or getattr(pairwise, 'check_pairwise_arrays', None) is _CHECK)
        and ku.check_array is _ARRAY_CHECK
        and _validation_module.check_array is _ARRAY_CHECK
        and getattr(_config_module, 'get_config', None) is _CONFIG_GET
        and getattr(_validation_module, '_get_config', None) is _CONFIG_GET
        and all(
            getattr(f, '__code__', None) is code
            and getattr(f, '__defaults__', None) == defaults
            and (getattr(f, '__kwdefaults__', None) or {}) == kwdefaults
            for f, code, defaults, kwdefaults in zip(
                functions, _VALIDATION_CODES,
                _VALIDATION_DEFAULTS, _VALIDATION_KWDEFAULTS,
            )
        )
        and (allow_assume_finite or not _CONFIG_GET()['assume_finite'])
    )


def _same_dense_storage(left, right):
    # Equal start address/shape/strides and exact native float64 identify the
    # same represented elements, even when NumPy normalizes a dtype view.
    return (
        type(left) is type(right) is np.ndarray
        and left.dtype == right.dtype == np.dtype('float64')
        and left.dtype.isnative
        and right.dtype.isnative
        and left.dtype.metadata is right.dtype.metadata is None
        and left.shape == right.shape
        and left.strides == right.strides
        and left.flags.writeable == right.flags.writeable
        and left.__array_interface__['data'][0] == right.__array_interface__['data'][0]
    )


def _dense_validation_candidate(train, query, original_query, mode):
    return (
        mode in ('guarded_norm_sum_rel_v2', guarded.OWNED_NORM_FIRST)
        and all(
            type(x) is np.ndarray
            and x.ndim == 2
            and x.dtype == np.dtype('float64')
            and x.dtype.isnative
            and x.dtype.metadata is None
            for x in (train, query, original_query)
        )
        and _same_dense_storage(query, original_query)
        and query.flags.c_contiguous
        and train.shape[0] > 0
        and query.shape[0] > 0
        and train.shape[1] == query.shape[1] > 0
        and _validation_sources_unchanged(owned=mode == guarded.OWNED_NORM_FIRST)
    )


def _contained_dense_batch(batch, query):
    if (
        type(batch) is not np.ndarray
        or batch.ndim != 2
        or batch.dtype != query.dtype
        or batch.dtype.metadata is not None
        or batch.shape[1] != query.shape[1]
        or batch.shape[0] <= 0
        or batch.strides != query.strides
        or batch.flags.writeable != query.flags.writeable
    ):
        return False
    offset = batch.__array_interface__['data'][0] - query.__array_interface__['data'][0]
    return (
        offset >= 0
        and offset % query.strides[0] == 0
        and offset // query.strides[0] + batch.shape[0] <= query.shape[0]
    )


def prepare_norm_kernel(estimator, query, original_query, *, _validated_query=None):
    from .gen_kern_dwd import (
        KernGDWD, _ORIGINAL_TRAINING_KERNEL, _ORIGINAL_KNOWN_PSD_KERNEL,
    )
    if type(estimator) is not KernGDWD:
        return None
    if (
        getattr(estimator._compute_kernel, '__func__', None)
        is not ku._ORIGINAL_COMPUTE_KERNEL
        or getattr(estimator._kernel_decision_product, '__func__', None)
        is not ku._ORIGINAL_KERNEL_DECISION_PRODUCT
        or getattr(estimator.decision_function, '__func__', None)
        is not ku._ORIGINAL_DECISION_FUNCTION
        or getattr(estimator._compute_training_kernel, '__func__', None)
        is not _ORIGINAL_TRAINING_KERNEL
        or getattr(estimator._known_psd_kernel, '__func__', None)
        is not _ORIGINAL_KNOWN_PSD_KERNEL
    ):
        return None
    if getattr(estimator, 'kernel_', estimator.kernel) != 'rbf':
        return None
    mode = getattr(estimator, 'kernel_computation_', 'sklearn')
    if mode not in _BATCHED_RBF_MODES:
        return None
    owned = mode in guarded.OWNED_MODES
    if owned:
        if guarded.guarded_rbf is not guarded._ORIGINAL_GUARDED_RBF:
            return None
    elif not _SOURCE_OK or not _common_evaluator_helpers_ok(mode) or not standard_kernel_sources_ok():
        return None
    train = estimator._Xfit
    dense = all(
        type(x) is np.ndarray
        and x.ndim == 2
        and x.dtype == np.dtype('float64')
        and x.dtype.isnative
        for x in (train, query, original_query)
    )
    if not dense and not _canonical_csr_inputs(train, query, original_query, owned=owned):
        return None
    kws = getattr(estimator, 'kernel_kws_', estimator.kernel_kws)
    if kws is not None and (type(kws) is not dict or set(kws) - {'gamma'}):
        return None
    gamma = (kws or {}).get('gamma')
    if gamma is not None:
        if type(gamma) not in (int, float, np.float64, np.int64):
            return None
        try:
            if not math.isfinite(gamma) or gamma < 0:
                return None
        except (OverflowError, ValueError, TypeError):
            return None
    errors = np.geterr()
    if (
        errors['under'] != 'ignore'
        or any(v not in ('warn', 'ignore') for v in errors.values())
    ):
        return None
    try:
        with np.errstate(over='ignore', invalid='ignore'):
            norms = guarded._owned_row_norms(train) if owned else _ROW_NORMS(train, squared=True)
        if not np.isfinite(norms).all():
            return None
    except MemoryError:
        return None
    gamma = 1. / train.shape[1] if gamma is None else gamma
    validated_pair = None
    if (
        _validated_query is query
        and _dense_validation_candidate(train, query, original_query, mode)
    ):
        # The original public check_array has just validated this exact query.
        # Fresh finite training norms established train finiteness this call.
        validated_pair = (train, query)
    def compute(batch):
        if (
            validated_pair is not None
            and _validation_sources_unchanged(owned=owned)
            and _contained_dense_batch(batch, query)
        ):
            return _CORE(
                validated_pair[0], batch, gamma=gamma, x_norm=norms,
                mode=mode if owned else 'norm_sum', preserve_errors=True,
            )
        if owned or mode in ku._GUARDED_RBF_MODES:
            return ku._fitted_guarded_rbf(mode, train, batch, gamma=gamma, x_norm=norms)
        if mode == 'norm_sum':
            return _SUM_WITH_NORMS(train, batch, gamma=gamma, x_norm=norms)
        checked_train, checked_query = _CHECK(train, batch)
        K = _EUCLIDEAN(checked_train, checked_query, X_norm_squared=norms, squared=True)
        K *= -gamma
        np.exp(K, out=K)
        return K
    return compute

_ORIGINAL_PREPARE_NORM_KERNEL = prepare_norm_kernel
_ORIGINAL_PREPARE_CODE = prepare_norm_kernel.__code__


def prepare_public_norm_kernel(estimator, query, original_query):
    """Private handoff only from the original post-check_array public call site.

    Replaced prepare hooks still receive their original three arguments. Direct
    prepare_norm_kernel calls do not receive a validation handoff.
    """
    live = prepare_norm_kernel
    if (
        live is _ORIGINAL_PREPARE_NORM_KERNEL
        and live.__code__ is _ORIGINAL_PREPARE_CODE
    ):
        return live(estimator, query, original_query, _validated_query=query)
    return live(estimator, query, original_query)


_ORIGINAL_PUBLIC_PREPARE = prepare_public_norm_kernel
