"""Native tiles for reporting rows too wide for the NumPy expansion scratch."""
from contextvars import ContextVar
import math
import sys
from types import BuiltinFunctionType, FunctionType, MemberDescriptorType, ModuleType

import numpy as np

from . import _compensated_residual as _arithmetic
from . import _compiled_residual
from ._wide_score_workers import _band_worker_count, run_tiles

_SERIAL_REPORTING = ContextVar("dwd_experiment_serial_reporting", default=False)


def _builtin(function, owner, name):
    return (type(function) is BuiltinFunctionType and function.__self__ is owner
            and function.__name__ == name)


def _definition(function, owner, qualified):
    return (type(function) is FunctionType and function.__globals__ is owner.__dict__
            and function.__code__.co_qualname == qualified
            and function.__code__.co_filename == owner.__dict__.get('__file__')
            and '__wrapped__' not in function.__dict__)


def _numpy_method_codes():
    """Capture recognized NumPy 2 methods without invoking a replaced delegate."""
    errors = sys.modules.get('numpy._core._ufunc_config')
    methods = sys.modules.get('numpy._core._methods')
    if type(errors) is not ModuleType or type(methods) is not ModuleType:
        return ()
    cls = errors.__dict__.get('errstate')
    if type(cls) is not type:
        return ()
    members = cls.__dict__
    # An edit can precede DWD's import, even retaining the original filename
    # and qualified name. Admit the known dependency graph before pinning it.
    signatures = (
        (errors, members.get('__init__'), 'errstate.__init__',
         ('_token', '_call', '_all', '_divide', '_over', '_under', '_invalid')),
        (errors, members.get('__enter__'), 'errstate.__enter__',
         ('_token', 'TypeError', '_call', '_Unspecified', '_make_extobj', '_all',
          '_divide', '_over', '_under', '_invalid', '_extobj_contextvar', 'set')),
        (errors, members.get('__exit__'), 'errstate.__exit__', ('_extobj_contextvar', 'reset', '_token')),
        (methods, methods.__dict__.get('_all'), '_all', ('bool_dt', 'umr_all')),
    )
    codes = []
    for owner, fn, qualified, dependencies in signatures:
        if (not _definition(fn, owner, qualified)
                or not all(type(n) is str for n in fn.__code__.co_names)
                or fn.__code__.co_names != dependencies):
            return ()
        codes.append((fn, fn.__code__))
    return tuple(codes)


_NUMPY_METHODS = _numpy_method_codes()


def _error_context(core):
    """Check the actual delegates of the skipped errstate blocks and .all()."""
    errors = sys.modules.get('numpy._core._ufunc_config')
    methods = sys.modules.get('numpy._core._methods')
    if type(errors) is not ModuleType or type(methods) is not ModuleType:
        return False
    cls = np.__dict__.get('errstate')
    if (type(cls) is not type or cls is not errors.__dict__.get('errstate')
            or cls.__bases__ != (object,)):
        return False
    members = cls.__dict__
    reduction = methods.__dict__.get('_all')
    methods_now = (members.get('__init__'), members.get('__enter__'), members.get('__exit__'), reduction)
    if not _NUMPY_METHODS or any(fn is not original or fn.__code__ is not code
                                 for fn, (original, code) in zip(methods_now, _NUMPY_METHODS)):
        return False
    if (any(n in members for n in ('__new__', '__getattr__', '__getattribute__',
                                   '__setattr__', '__del__'))
            or not all(_definition(members.get(n), errors, 'errstate.' + n)
                       for n in ('__init__', '__enter__', '__exit__'))):
        return False
    for name in ('_call', '_all', '_divide', '_over', '_under', '_invalid', '_token'):
        slot = members.get(name)
        if (type(slot) is not MemberDescriptorType or slot.__objclass__ is not cls
                or slot.__name__ != name):
            return False
    defaults = members['__init__'].__kwdefaults__
    sentinel = errors.__dict__.get('_Unspecified')
    if (sentinel is None or type(defaults) is not dict or len(defaults) != 6
            or not all(type(k) is str for k in defaults)
            or defaults.get('call') is not sentinel
            or not all(n in defaults and defaults[n] is None
                       for n in ('all', 'divide', 'over', 'under', 'invalid'))):
        return False
    context = core.__dict__.get('_extobj_contextvar')
    if (type(context) is not ContextVar or errors.__dict__.get('_extobj_contextvar') is not context
            or not _builtin(errors.__dict__.get('_make_extobj'), core, '_make_extobj')
            or not _definition(reduction, methods, '_all')
            or not _builtin(methods.__dict__.get('umr_all'), core.__dict__.get('logical_and'), 'reduce')):
        return False
    where = reduction.__kwdefaults__
    dtypes = sys.modules.get('numpy.dtypes')
    positional = reduction.__defaults__
    return (type(dtypes) is ModuleType
            and type(methods.__dict__.get('bool_dt')) is dtypes.__dict__.get('BoolDType')
            and type(positional) is tuple and len(positional) == 4
            and all(a is b for a, b in zip(positional, (None, None, None, False)))
            and type(where) is dict and len(where) == 1 and all(type(k) is str for k in where)
            and where.get('where') is True)


def _unobserved():
    # A replaced tracing query must not be called just to decide eligibility.
    threads = sys.modules.get('threading')
    if (type(threads) is not ModuleType or '_trace_hook' not in threads.__dict__
            or '_profile_hook' not in threads.__dict__ or threads.__dict__['_trace_hook'] is not None
            or threads.__dict__['_profile_hook'] is not None):
        return False
    trace, profile = sys.__dict__.get('gettrace'), sys.__dict__.get('getprofile')
    if not _builtin(trace, sys, 'gettrace') or not _builtin(profile, sys, 'getprofile'):
        return False
    monitor = sys.__dict__.get('monitoring')
    if monitor is not None:
        if type(monitor) is not ModuleType:
            return False
        tool = monitor.__dict__.get('get_tool')
        if not _builtin(tool, monitor, 'get_tool') or any(tool(i) is not None for i in range(6)):
            return False
    return trace() is None and profile() is None


_ARITHMETIC = _arithmetic._WIDE_PRODUCT_HOOKS
_PRODUCTS = _ARITHMETIC[0][1]
_FSUM = _ARITHMETIC[1][1]


def _eligible(scores, entry, affine):
    core = sys.modules.get('numpy._core._multiarray_umath')
    if (any(type(m) is not ModuleType for m in (core, scores, np, math, _arithmetic))
            or scores.__dict__.get('np') is not np or _arithmetic.__dict__.get('np') is not np
            or _arithmetic.__dict__.get('math') is not math):
        return False
    owner = _compiled_residual._TRUSTED_ACCEL
    if (type(owner) is not ModuleType or _compiled_residual._ACCEL is not owner
            or not _builtin(entry, owner, 'score_affine_rows' if affine else 'score_rows')):
        return False
    for module, hooks in ((scores, scores.__dict__.get('_WIDE_SCALAR_ROWS', ())),
                          (_arithmetic, _ARITHMETIC)):
        if not hooks:
            return False
        for name, fn, code in hooks:
            if (module.__dict__.get(name) is not fn or not _definition(fn, module, name)
                    or fn.__code__ is not code):
                return False
    names = np.__dict__
    if (scores.__dict__.get('_products') is not _PRODUCTS or scores.__dict__.get('_fsum') is not _FSUM
            or not all(_builtin(math.__dict__.get(n), math, n) for n in ('fsum', 'isfinite'))
            or not all(_builtin(names.get(n), core, n) for n in ('asarray', 'empty'))
            or not all(names.get(n) is core.__dict__.get(n) and type(names.get(n)) is names.get('ufunc')
                       and names[n].__name__ == n
                       for n in ('frexp', 'ldexp', 'isfinite'))):
        return False
    # The original facade has already checked storage overlap and the caller's
    # error policy. Consume neither public hook a second time.
    overlap = names.get('may_share_memory')
    if (type(overlap) is not core.__dict__.get('_ArrayFunctionDispatcher')
            or not _builtin(getattr(overlap, '__wrapped__', None), core, 'may_share_memory')):
        return False
    if affine:
        eps, tiny = scores.__dict__.get('_EPS'), scores.__dict__.get('_ETA')
        inf = math.__dict__.get('inf')
        if (scores.__dict__.get('math') is not math or type(eps) is not float or eps != 2.**-52
                or type(tiny) is not float or tiny != 5.e-324 or type(inf) is not float
                or inf != float('inf') or not _builtin(math.__dict__.get('nextafter'), math, 'nextafter')):
            return False
    return _error_context(core) and _unobserved()


def _pair_copies(K, exact, core):
    api = sys.modules.get('numpy._core.multiarray')
    copy = np.__dict__.get('copyto')
    raw_copy = core.__dict__.get('copyto')
    return (type(api) is ModuleType and copy is api.__dict__.get('copyto')
            and type(copy) is core.__dict__.get('_ArrayFunctionDispatcher')
            and _builtin(raw_copy, core, 'copyto')
            and getattr(copy, '_implementation', None) is raw_copy
            and np.__dict__.get('float64') is K.dtype.type
            and (exact is None or np.__dict__.get('bool_') is exact.dtype.type))


def _paired_geometry(core, K, alpha, indices, result, splits, exact):
    """Pure storage and index checks, without running public NumPy validation hooks."""
    array = core.__dict__.get('ndarray')
    if type(alpha) is not array or alpha.ndim != 1 or not 2731 <= len(alpha) <= 4096:
        return None
    if (type(K) is not array or K.ndim != 2 or not K.flags.c_contiguous
            or not K.flags.aligned or K.shape[1] != len(alpha)
            or type(splits) is not tuple or len(splits) != 4 or type(indices) not in (array, range)
            or (type(indices) is array and indices.ndim != 1) or not 256 <= len(indices) <= len(alpha)):
        return None
    dtype = core.__dict__.get('dtype')
    if dtype is None or dtype is not np.dtype:
        return None
    f64 = dtype('float64')
    rows, width = K.shape

    def vector(value, kind, length):
        return (type(value) is array and value.shape == (length,) and value.dtype == kind
                and value.flags.c_contiguous and value.flags.aligned)
    if (K.dtype != f64 or not vector(alpha, f64, width)
            or not vector(result, f64, rows) or not result.flags.writeable
            or (exact is not None and (not vector(exact, dtype('bool'), rows) or not exact.flags.writeable))
            or not all(vector(v, dtype('int32') if i == 1 else f64, width) for i, v in enumerate(splits))):
        return None
    inputs = (K, alpha, *splits)
    if type(indices) is range:
        if indices.step <= 0 or indices[0] < 0 or indices[-1] >= rows:
            return None
    else:
        if (not vector(indices, dtype('intp'), len(indices))
                or not all(0 <= index < rows for index in memoryview(indices))):
            return None
        inputs += (indices,)
    overlaps = core.__dict__.get('may_share_memory')
    if (not _builtin(overlaps, core, 'may_share_memory') or any(overlaps(result, v) for v in inputs)
            or (exact is not None and any(overlaps(exact, v) for v in (*inputs, result)))):
        return None
    return width, len(indices)


def _ordinary_validation(core, indices):
    # Nonstandard validation bindings keep the original pair schedule.
    platform = sys.modules.get('platform')
    if type(platform) is not ModuleType:
        return False
    cached = platform.__dict__.get('_uname_cache')
    if (cached is None or type(cached) is not platform.__dict__.get('uname_result')
            or not _definition(platform.__dict__.get('machine'), platform, 'machine')
            or not _definition(platform.__dict__.get('uname'), platform, 'uname')
            or type(tuple.__getitem__(cached, 4)) is not str
            or tuple.__getitem__(cached, 4).lower() not in ('amd64', 'x86_64')):
        return False
    errors = sys.modules.get('numpy._core._ufunc_config')
    geterr = np.__dict__.get('geterr')
    overlap = np.__dict__.get('may_share_memory')
    if (type(errors) is not ModuleType or not _definition(geterr, errors, 'geterr')
            or geterr is not errors.__dict__.get('geterr')
            or geterr.__code__.co_names != ('_get_extobj_dict', 'pop')
            or not _builtin(errors.__dict__.get('_get_extobj_dict'), core, '_get_extobj_dict')
            or type(overlap) is not core.__dict__.get('_ArrayFunctionDispatcher')
            or not _builtin(getattr(overlap, '_implementation', None), core, 'may_share_memory')
            or np.__dict__.get('dtype') is not core.__dict__.get('dtype')
            or np.__dict__.get('ndarray') is not core.__dict__.get('ndarray')):
        return False
    if type(indices) is range:
        return True
    module = sys.modules.get('numpy._core.fromnumeric')
    multiarray = sys.modules.get('numpy._core.multiarray')
    reduce = np.__dict__.get('all')
    return (type(module) is ModuleType and reduce is module.__dict__.get('all')
            and type(reduce) is core.__dict__.get('_ArrayFunctionDispatcher')
            and type(multiarray) is ModuleType and multiarray.__dict__.get('ndarray') is core.__dict__.get('ndarray')
            and module.__dict__.get('np') is np and module.__dict__.get('mu') is multiarray
            and np.__dict__.get('logical_and') is core.__dict__.get('logical_and')
            and _definition(module.__dict__.get('_wrapreduction_any_all'), module, '_wrapreduction_any_all')
            and _definition(getattr(reduce, '_implementation', None), module, 'all'))


def pair_worker_plan(scorer, scores, K, alpha, indices, result, splits, exact=None):
    """Sample the budget after public validation. None requests the Python fallback."""
    core = sys.modules.get('numpy._core._multiarray_umath')
    owner = _compiled_residual._TRUSTED_ACCEL
    if type(core) is not ModuleType or type(owner) is not ModuleType:
        return 0
    entry = owner.__dict__.get('score_rows' if exact is None else 'score_affine_rows')
    try:
        if (scorer[0].__code__ is not scorer[1] or not _eligible(scores, entry, exact is not None)
                or not _ordinary_validation(core, indices)):
            return 0
        geometry = _paired_geometry(core, K, alpha, indices, result, splits, exact)
        if geometry is None or not _pair_copies(K, exact, core):
            return 0
        width, count = geometry
        even_count = count - count % 2
    except (MemoryError, PermissionError):
        return 0

    # All observable platform, FP and selection validations have completed.
    # A registered controller may now change inputs or bindings before returning.
    if _SERIAL_REPORTING.get() is True:
        workers = 1
    else:
        workers = _band_worker_count((even_count + 7) // 8, even_count, width)
    try:
        if (_paired_geometry(core, K, alpha, indices, result, splits, exact) != geometry
                or _compiled_residual._ACCEL is not owner):
            return None
        policy = core.__dict__.get('_get_extobj_dict')
        if not _builtin(policy, core, '_get_extobj_dict'):
            return None
        modes = policy()
        if any(modes[name] in ('call', 'log') for name in ('divide', 'over', 'under', 'invalid')):
            return None
        # These hooks determine whether the historical native pair computation
        # itself may be used. Copy and tracing hooks only rule out staging.
        if (scores._products is not _PRODUCTS or _arithmetic._products is not _PRODUCTS
                or scores._fsum is not _FSUM or _arithmetic._fsum is not _FSUM
                or not _builtin(math.__dict__.get('fsum'), math, 'fsum')):
            return None
        if exact is not None and (scores._split_operand is not scores._TRUSTED_SPLIT
                or _arithmetic._split_operand is not scores._TRUSTED_SPLIT
                or not all(scores.__dict__.get(fn.__name__) is fn for fn in scores._NATIVE_REPORTING_HOOKS)):
            return None
        if scorer[0].__code__ is not scorer[1] or not _ordinary_validation(core, indices):
            return 0
    except PermissionError:
        return 0
    except MemoryError:
        return None
    return workers


def try_wide_rows(scores, entry, K, alpha, indices, split_alpha, result, b=None, exact=None, *,
                  pair_workers=None):
    """Stage native sums privately. A refusal retries the original rows in order."""
    affine = exact is not None
    try:
        if not _eligible(scores, entry, affine):
            return False
        core = sys.modules.get('numpy._core._multiarray_umath')
        if type(core) is not ModuleType:
            return False
        array_type = core.__dict__.get('ndarray')
        if (type(split_alpha) is not tuple
                or not all(type(v) is array_type for v in (K, alpha, result, *split_alpha))
                or (affine and type(exact) is not array_type)
                or type(indices) not in (range, array_type) or not K.flags.c_contiguous):
            return False
        count, width = len(indices), len(alpha)
        if pair_workers is not None:
            if (not _pair_copies(K, exact, core) or not _ordinary_validation(core, indices)):
                return False
        # The historical scratch bound is O(width), even for tall matrices
        # and arbitrarily long selections with repeated rows.
        if not 2 <= count <= width:
            return False
        if pair_workers is not None and count % 2:
            # The existing capacity-two facade evaluates the singleton itself.
            indices = indices[:-1]
            count -= 1
        raw = np.empty(count)
    except MemoryError:
        return False
    except PermissionError:
        if pair_workers is None:
            raise
        return False
    # The C routine accepts at most eight rows and needs two width-sized
    # vectors of terms per executing thread, independent of tile height.
    block = min(8, max(1, (1 << 20) // (8 * width)))
    chunks = (count + block - 1) // block

    def apply_tile(i):
        try:
            start = i * block
            selected = indices[start:start + block]
            first = int(selected[0])
            if len(selected) == 1 or (selected.step == 1 if type(selected) is range else
                    all(int(row) == first + j for j, row in enumerate(selected))):
                tile = K[first:first + len(selected)]
            else:
                tile = K[selected]
            output = raw[start:start + len(selected)]
            args = (tile, alpha, *split_alpha, output)
            try:
                status = entry(*args, b) if affine else entry(*args)
            except (TypeError, ValueError):
                # The trusted buffer bridge can also decline a layout.
                return False
            if status:
                return False
            # For <=2**20 terms even the smallest normal score is strictly
            # separated from the affine allowance (4 eps |score| + O(n eta)).
            # Replay zeros and subnormals, including their exact certificates.
            return not affine or all(abs(float(x)) >= 2.**-1022 for x in output)
        except (MemoryError, OverflowError, FloatingPointError):
            return False

    if pair_workers == 1:
        accepted = all(apply_tile(i) for i in range(chunks))
    elif pair_workers is not None:
        accepted = run_tiles(apply_tile, chunks, count, width, pair_workers=pair_workers)
    else:
        accepted = run_tiles(apply_tile, chunks, count, width)
    if not accepted:
        # A retained startup traceback can own this closure after retirement.
        # Release its private staging before retrying the scalar rows.
        raw = None
        return False
    if pair_workers is not None:
        return raw
    # Publish only after every tile succeeds. Each affine postcheck still
    # runs on the caller and in the original order, including repeated rows.
    for j, selected in enumerate(indices):
        row = int(selected)
        if affine:
            result[row], exact[row] = scores._finish_score(float(raw[j]), width, K, alpha, b, False, row)
        else:
            result[row] = raw[j]
    return True


_WIDE_SCORER = (try_wide_rows, try_wide_rows.__code__)
