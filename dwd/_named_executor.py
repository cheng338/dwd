"""Recognize the serial call and threaded block assembly of sklearn's named kernels."""
from __future__ import annotations

import __future__
from functools import lru_cache
from numbers import Integral
from types import CodeType, FunctionType

import joblib
from sklearn.metrics import pairwise

from ._named_dispatch import encode_cleanup_table, executor_layout, writer_matches


# The three executor bodies and block writers are adapted from scikit-learn,
# BSD-3-Clause (LICENSE.txt). Compile references on the running interpreter.
_DOC = 'Reference documentation.'
_HEADER = """\
def executor(X, Y, func, n_jobs, **kwds):
    'Reference documentation.'
"""
_LEGACY_INPUT = """\
    if Y is None:
        Y = X
    X, Y, dtype = _return_float_dtype(X, Y)
"""
_ARRAY_INPUT = """\
    xp, _, device = get_namespace_and_device(X, Y)
    X, Y, dtype_float = _find_floating_dtype_allow_sparse(X, Y, xp=xp)
    if Y is None:
        Y = X
"""
_LEGACY_BLOCKS = """\
    fd = delayed(_dist_wrapper)
    ret = np.empty((X.shape[0], Y.shape[0]), dtype=dtype, order="F")
    Parallel(backend="threading", n_jobs=n_jobs)(
        fd(func, ret, s, X, Y[s], **kwds)
        for s in gen_even_slices(_num_samples(Y), effective_n_jobs(n_jobs))
    )
    if (X is Y or Y is None) and func is euclidean_distances:
        np.fill_diagonal(ret, 0)
"""
_ARRAY_BLOCKS = """\
    fd = delayed(_transposed_dist_wrapper)
    ret = xp.empty((X.shape[0], Y.shape[0]), device=device, dtype=dtype_float).T
    Parallel(backend="threading", n_jobs=n_jobs)(
        fd(
            func,
            ret,
            s,
            X,
            Y[s, ...],
            **KWARGS,
        )
        for s in gen_even_slices(_num_samples(Y), effective_n_jobs(n_jobs))
    )
    if (X is Y or Y is None) and func is euclidean_distances:
        _fill_diagonal(ret, 0, xp=xp)
"""
_SLICED_KWARGS = '{k: (v[s] if k == "Y_norm_squared" else v) for k, v in kwds.items()}'
_WRITERS = {
    '_dist_wrapper': 'dist_matrix[:, slice_] = dist_func(*args, **kwargs)',
    '_transposed_dist_wrapper': 'dist_matrix[slice_, ...] = dist_func(*args, **kwargs).T',
}
_FLOAT_INPUT = """\
def normalized(X, Y):
    'Reference documentation.'
NAMESPACE    if not issparse(X) and not isinstance(X, np.ndarray):
        X = ARRAY.asarray(X)
    if Y is None:
        Y_dtype = X.dtype
    elif not issparse(Y) and not isinstance(Y, np.ndarray):
        Y = np.asarray(Y)
        Y_dtype = Y.dtype
    else:
        Y_dtype = Y.dtype
    if X.dtype == Y_dtype == np.float32:
        dtype = np.float32
    else:
        dtype = float
    return X, Y, dtype
"""
_SPARSE_INPUT = """\
def normalized(X, Y, xp=None):
    'Reference documentation.'
    if any([issparse(X), issparse(Y)]) or _is_numpy_namespace(xp):
        X, Y, dtype_float = _return_float_dtype(X, Y)
    else:
        dtype_float = _find_matching_floating_dtype(X, Y, xp=xp)
    return X, Y, dtype_float
"""


@lru_cache(maxsize=64)
def _compiled_body(source):
    module = compile(source, __file__, 'exec', dont_inherit=True)
    return next(value for value in module.co_consts if type(value) is CodeType)


def _returned(expression, indent, local, one_line):
    if local is None:
        return f'{indent}return {expression}\n'
    separator = '; ' if one_line else '\n' + indent
    return f'{indent}{local} = {expression}{separator}return {local}\n'


def _references(writer, sliced_kwargs, *, serial_only=False):
    if writer == '_dist_wrapper':
        inputs, blocks, result = _LEGACY_INPUT, _LEGACY_BLOCKS, 'ret'
    else:
        kwargs = _SLICED_KWARGS if sliced_kwargs else 'kwds'
        inputs, blocks, result = _ARRAY_INPUT, _ARRAY_BLOCKS.replace('KWARGS', kwargs), 'ret.T'
    prefix = _HEADER + inputs + '    if effective_n_jobs(n_jobs) == 1:\n'
    returns = ((None, None), ('result', None))
    if not serial_only:
        returns += ((None, 'result'), ('result', 'result'), ('result', 'other'))
    for serial, threaded in returns:
        # Assignments and returns with the same source line can be fused by
        # the compiler. This also occurs for transformed ASTs with shared
        # source positions. Compile both spellings, using their real jumps.
        for single_serial in ((False, True) if serial and not serial_only else (False,)):
            code = prefix + _returned('func(X, Y, **kwds)', '        ', serial, single_serial)
            for single_threaded in ((False, True) if threaded else (False,)):
                ending = _returned(result, '    ', threaded, single_threaded)
                source = code + blocks + ending
                yield _compiled_body(source)
                if writer == '_dist_wrapper' and not serial_only:
                    # CPython can optimize attribute calls when the module
                    # compiler also sees the import that binds np.
                    yield _compiled_body('import numpy as np\n' + source)


def _same_constants(actual, expected):
    if len(actual) != len(expected):
        return False
    for value, reference in zip(actual, expected):
        if type(value) is not type(reference):
            return False
        if type(reference) is CodeType:
            if not _same_body(value, reference):
                return False
        elif type(reference) is tuple:
            if not _same_constants(value, reference):
                return False
        elif reference != _DOC and value != reference:
            return False
    return True


def _same_body(code, reference):
    # Local temporaries are accessed by slot. Names captured by the nested
    # generator and keyword argument bindings must still match. Check nested
    # code, including exception handlers, before any cache identity shortcut.
    named = reference.co_argcount + reference.co_kwonlyargcount
    return (code.co_code == reference.co_code and code.co_names == reference.co_names
            and (code.co_exceptiontable == reference.co_exceptiontable
                 or code.co_exceptiontable == _alternate_cleanup(reference))
            and code.co_argcount == reference.co_argcount
            and code.co_posonlyargcount == reference.co_posonlyargcount
            and code.co_kwonlyargcount == reference.co_kwonlyargcount
            and code.co_nlocals == reference.co_nlocals
            and code.co_stacksize == reference.co_stacksize
            and code.co_varnames[:named] == reference.co_varnames[:named]
            and code.co_freevars == reference.co_freevars
            and code.co_cellvars == reference.co_cellvars
            and not (code.co_flags ^ reference.co_flags) & ~__future__.annotations.compiler_flag
            and _same_constants(code.co_consts, reference.co_consts))


def _same_generator(actual, expected):
    code, roles = actual
    ref, wanted = expected
    if len(roles) != len(wanted) or len(set(roles)) != len(roles) or set(roles) != set(wanted):
        return False
    if roles != wanted:
        # A rename can reorder the cells packed by the parent. Translate each
        # generator read by its position in the actual closure tuple. The
        # rest of the bytecode, including jumps and cleanup, still must match.
        from dis import get_instructions
        bytecode = bytearray(code.co_code)
        local_slots = code.co_nlocals + len(set(code.co_cellvars).difference(code.co_varnames))
        offsets = [wanted.index(role) for role in roles]
        descriptor = code.replace(co_consts=(None,) * len(code.co_consts))
        for op in get_instructions(descriptor):
            if op.opname == 'LOAD_DEREF' and op.arg >= local_slots:
                position = op.arg - local_slots
                if position >= len(roles) or max(op.arg, local_slots + offsets[position]) > 255:
                    return False
                bytecode[op.offset + 1] = local_slots + offsets[position]
        code = code.replace(co_code=bytes(bytecode))
    if code.co_freevars != ref.co_freevars:
        code = code.replace(co_freevars=ref.co_freevars)
    return _same_body(code, ref)


@lru_cache(maxsize=8)
def _alternate_cleanup(reference):
    # On CPython 3.15 the installed and freshly compiled keyword comprehension
    # can differ solely in cleanup coverage of the NOT_TAKEN branch marker.
    # Only generate that exact alternative from an already matched reference.
    from dis import Bytecode, get_instructions
    if reference.co_name != '<genexpr>' or 'Y_norm_squared' not in reference.co_consts:
        return None
    ops = list(get_instructions(reference))
    for test, jump, marker, resume in zip(ops, ops[1:], ops[2:], ops[3:]):
        if (test.opname, jump.opname, marker.opname) == ('COMPARE_OP', 'POP_JUMP_IF_FALSE', 'NOT_TAKEN'):
            break
    else:
        return None
    entries = list(Bytecode(reference).exception_entries)
    for i, entry in enumerate(entries):
        if entry.start < marker.offset and resume.offset < entry.end:
            alternative = [entry._replace(end=marker.offset), entry._replace(start=resume.offset)]
            changed = entries[:i] + alternative + entries[i+1:]
            break
        if entry.end == marker.offset and i + 1 < len(entries):
            following = entries[i+1]
            if following.start == resume.offset and entry[2:] == following[2:]:
                changed = entries[:i] + [entry._replace(end=following.end)] + entries[i+2:]
                break
    else:
        return None
    if encode_cleanup_table(entries) == reference.co_exceptiontable:
        return encode_cleanup_table(changed)
    return None


_WRITER_CODE = {
    name: _compiled_body("def writer(dist_func, dist_matrix, slice_, *args, **kwargs):\n"
                         f"    '{_DOC}'\n    {body}\n")
    for name, body in _WRITERS.items()
}
_last_layouts = None
_last_writer = None
_last_inputs = {}


def _input_layout(namespace, name, array_api):
    fn = namespace.get(name)
    if type(fn) is not FunctionType or fn.__globals__ is not namespace:
        return None
    code = fn.__code__
    cached = _last_inputs.get(array_api)
    if cached is None or cached[0] is not code:
        source = _SPARSE_INPUT
        if not array_api:
            use_xp = 'get_namespace' in code.co_names
            setup = '    xp, _ = get_namespace(X, Y)\n' if use_xp else ''
            source = _FLOAT_INPUT.replace('NAMESPACE', setup).replace('ARRAY', 'xp' if use_xp else 'np')
        refs = (_compiled_body(source), _compiled_body('import numpy as np\n' + source))
        if any(_same_body(code, ref) for ref in refs):
            layout = {'_return_float_dtype': '_return_float_dtype'} if array_api else {}
        else:
            from ._named_dispatch import normalizer_layout
            layout = normalizer_layout(code, refs, array_api=array_api)
        cached = _last_inputs[array_api] = code, layout
    return cached[1]


def _inputs_ok(namespace, family, name):
    if family == '_transposed_dist_wrapper':
        layout = _input_layout(namespace, name, True)
        if layout is None:
            return False
        name = layout['_return_float_dtype']
    return _input_layout(namespace, name, False) is not None


_JOB_COUNT_REFERENCE = _compiled_body("""\
def effective_n_jobs(n_jobs=-1):
    'Reference documentation.'
    if n_jobs == 1:
        return 1
    backend, backend_n_jobs = get_active_backend()
    if n_jobs is None:
        n_jobs = backend_n_jobs
    return backend.effective_n_jobs(n_jobs=n_jobs)
""")


@lru_cache(maxsize=8)
def _standard_count_code(code):
    return _same_body(code, _JOB_COUNT_REFERENCE)


def stock_resolver(jobs):
    return (type(jobs) is FunctionType and jobs is joblib.effective_n_jobs
            and jobs is joblib.parallel.effective_n_jobs and jobs.__globals__ is vars(joblib.parallel)
            and _standard_count_code(jobs.__code__))


def _effective_jobs(namespace, n_jobs=None):
    # An enclosing parallel_config can change n_jobs=None between two calls
    # using exactly the same executor. This fact is never cached.
    parallel = getattr(joblib, 'parallel', None)
    jobs = namespace.get('effective_n_jobs')
    active = getattr(parallel, 'get_active_backend', None)
    if (type(active) is not FunctionType or active.__globals__ is not vars(parallel)
            or active.__code__.co_name != 'get_active_backend' or type(jobs) is not FunctionType
            or jobs is not getattr(joblib, 'effective_n_jobs', None)
            or jobs is not getattr(parallel, 'effective_n_jobs', None) or jobs.__globals__ is not vars(parallel)
            or jobs.__code__.co_name != 'effective_n_jobs'):
        return 0
    from ._validation import _PLAIN_INTEGER_TYPES
    if ((type(n_jobs) is int or id(type(n_jobs)) in _PLAIN_INTEGER_TYPES)
            and n_jobs == 1 and stock_resolver(jobs)):
        # The actual joblib function returns here before selecting a backend.
        return 1
    # Shape recognition must not instantiate a registered application backend.
    # An unknown width can qualify only when both executor paths match.
    from ._kernel_workers import safe_backend_lookup
    if not safe_backend_lookup():
        return 0
    backend, inherited = active()
    from .kernel_utils import _stock_job_backend, _stock_job_count
    if not _stock_job_backend(backend):
        return 0
    count = jobs(_stock_job_count(n_jobs, inherited, backend))
    return int(count) if isinstance(count, Integral) else 0


def _input_role(family):
    return '_return_float_dtype' if family == '_dist_wrapper' else '_find_floating_dtype_allow_sparse'


def _layouts(code):
    # Try the likely installed variant first. Only the comparison establishes
    # which global operands supply the writer and each input normalizer.
    array = '_transposed_dist_wrapper'
    legacy = '_dist_wrapper'
    family = array if 'get_namespace_and_device' in code.co_names else legacy
    sliced = family == array and any(
        type(body) is CodeType and 'items' in body.co_names for body in code.co_consts)
    if any(_same_body(code, ref) for ref in _references(family, sliced)):
        serial = family, _input_role(family)
        return serial, (*serial, family), True

    def match(variants, threaded):
        for family, keywords in dict.fromkeys(variants):
            roles = (_input_role(family), family) if threaded else (_input_role(family),)
            refs = _references(family, keywords, serial_only=not threaded)
            result = executor_layout(code, refs, roles, _same_generator if threaded else None)
            if result is not None:
                return (family, *result)
        return None

    serial = match(((family, False), (legacy, False), (array, False)), False)
    threaded = match(((family, sliced), (legacy, False), (array, False), (array, True)), True)
    return serial, threaded, False


def _accepts_forwarded(code, forwarded):
    # The verified executor and writer receive every fixed parameter by
    # position. Only a positional-or-keyword slot can bind the same key twice.
    return not forwarded or all(name not in forwarded
                                for name in code.co_varnames[code.co_posonlyargcount:code.co_argcount])


def _writer_ok(namespace, family, name, forwarded):
    global _last_writer
    writer = namespace.get(name)
    if type(writer) is not FunctionType or writer.__globals__ is not namespace:
        return False
    code = writer.__code__
    cached = _last_writer
    if cached is None or cached[0] != family or cached[1] is not code:
        cached = _last_writer = family, code, writer_matches(code, _WRITER_CODE[family])
    return cached[2] and _accepts_forwarded(code, forwarded)


def cached_executor_layouts(code):
    """Recognize the immutable code while checking live dependencies separately."""
    global _last_layouts
    cached = _last_layouts
    if cached is None or cached[0] is not code:
        cached = _last_layouts = code, _layouts(code)
    return cached[1]


def named_executor_ok(impl, evaluator=None, *, n_jobs=None, forwarded=()):
    """Verify the selected executor path and the helpers it actually loads."""
    namespace = vars(pairwise)
    if type(impl) is not FunctionType or impl.__globals__ is not namespace:
        return False
    code = impl.__code__
    if not _accepts_forwarded(code, forwarded):
        return False
    serial, threaded, whole = cached_executor_layouts(code)
    euclidean = namespace.get('euclidean_distances')
    distinct = euclidean is not None and evaluator is not None and euclidean is not evaluator
    valid_threaded = (threaded is not None and (distinct or (whole and evaluator is None))
                      and _writer_ok(namespace, threaded[0], threaded[2], forwarded))
    if whole and valid_threaded:
        return _inputs_ok(namespace, *serial)
    jobs = _effective_jobs(namespace, n_jobs)
    if jobs == 1:
        return serial is not None and _inputs_ok(namespace, *serial)
    return jobs > 1 and valid_threaded and _inputs_ok(namespace, *threaded[:2])
