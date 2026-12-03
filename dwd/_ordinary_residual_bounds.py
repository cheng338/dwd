"""Inexpensive forward-error screen for ordinary kernel-system arithmetic.

Assumes IEEE binary64, round-to-nearest, gradual underflow, a faithfully rounded
math.fsum and a BLAS reduction with at most 2*n rounding stages per term.
Uncertain/unsupported screens use the existing compensated measurement. These
are conditional error estimates, not certificates for arbitrary BLAS or K.
"""
import math
import sys
from contextvars import ContextVar
from functools import cached_property
from types import BuiltinFunctionType, FunctionType, MemberDescriptorType, ModuleType

import numpy as np

from ._compensated_residual import _gradual_underflow
from ._native_residual import _round_to_nearest
from ._quadratic_bounds import _compensated_dot

_EPS = np.finfo(float).eps


def _up(value):
    value = float(value)
    if not math.isfinite(value) or value < 0.:
        raise FloatingPointError('Unrepresentable ordinary residual allowance.')
    result = math.nextafter(value, math.inf)
    if not math.isfinite(result):
        raise FloatingPointError('Overflowing ordinary residual allowance.')
    return result


def _gamma(count):
    # eps is twice unit roundoff. Scalar bounds round outwards.
    neps = _up(count * _EPS)
    if neps >= .01:
        raise FloatingPointError('Ordinary reduction error bound is too large.')
    return _up(neps / math.nextafter(1. - neps, 0.))


def _add(a, b):
    return _up(a + b)


def _mul(a, b):
    return _up(a * b)


def _array_up(value):
    result = np.nextafter(value, np.inf)
    if not np.isfinite(result).all() or np.any(result < 0.):
        raise FloatingPointError('Unrepresentable ordinary vector allowance.')
    return result


def _norm_upper(values):
    """Scaled positive reduction avoids overflow/underflow in norm squares."""
    values = np.abs(np.asarray(values, dtype=float))
    scale = float(np.max(values))
    if scale == 0.:
        return 0.
    if not math.isfinite(scale):
        raise FloatingPointError('Nonfinite ordinary residual norm.')
    scaled = values / scale
    squared = float(np.dot(scaled, scaled))
    squared_upper = _mul(squared, _add(1., _gamma(4 * len(values) + 8)))
    return _mul(scale, _up(math.sqrt(squared_upper)))


def _scale_dot_policy():
    """Recognize the unobserved NumPy 2 arithmetic used by the two scale dots.

    Read already-loaded, plain module dictionaries. An unknown implementation
    or a replacement keeps its historical call sequence, including refusals.
    """
    native = sys.modules.get('numpy._core._multiarray_umath')
    errors = sys.modules.get('numpy._core._ufunc_config')
    limits = sys.modules.get('numpy._core.getlimits')
    methods = sys.modules.get('numpy._core._methods')
    quadratic = sys.modules.get(__package__ + '._quadratic_bounds')
    if any(type(m) is not ModuleType for m in (native, errors, limits, methods, quadratic, np, math)):
        return None
    names = np.__dict__
    core = native.__dict__
    q = quadratic.__dict__
    cls, finfo = names.get('errstate'), names.get('finfo')
    if (type(cls) is not type or cls is not errors.__dict__.get('errstate')
            or type(finfo) is not type or finfo is not limits.__dict__.get('finfo')
            or cls.__bases__ != (object,) or finfo.__bases__ != (object,)):
        return None
    bindings, functions = [], []

    def binding(namespace, name, value):
        bindings.append((namespace, name, value))
        return namespace.get(name) is value

    def function(owner, namespace, name, qualified, descriptor=None):
        member = namespace.get(name)
        if descriptor is not None:
            if type(member) is not descriptor:
                return False
            value = member.__func__ if descriptor is staticmethod else member.__dict__.get('func')
        else:
            value = member
        if (type(value) is not FunctionType or value.__globals__ is not owner.__dict__
                or value.__qualname__ != qualified or value.__code__.co_qualname != qualified
                or value.__code__.co_filename != owner.__dict__.get('__file__')
                or '__wrapped__' in value.__dict__):
            return False
        functions.append((value, value.__code__, value.__defaults__))
        return binding(namespace, name, member)

    for owner, namespace, name, qualified, descriptor in (
            (quadratic, q, '_compensated_dot', '_compensated_dot', None),
            (quadratic, q, '_upward_nonnegative', '_upward_nonnegative', None),
            (limits, finfo.__dict__, '__new__', 'finfo.__new__', staticmethod),
            (limits, finfo.__dict__, 'tiny', 'finfo.tiny', cached_property),
            (methods, methods.__dict__, '_all', '_all', None),
            *((errors, cls.__dict__, n, 'errstate.' + n, None)
              for n in ('__init__', '__enter__', '__exit__'))):
        if not function(owner, namespace, name, qualified, descriptor):
            return None
    init = cls.__dict__['__init__']
    defaults = init.__kwdefaults__
    sentinel = errors.__dict__.get('_Unspecified')
    if (type(defaults) is not dict or sentinel is None or defaults.get('call') is not sentinel
            or set(defaults) != {'call', 'all', 'divide', 'over', 'under', 'invalid'}
            or any(defaults[k] is not None for k in ('all', 'divide', 'over', 'under', 'invalid'))
            or not binding(errors.__dict__, '_Unspecified', sentinel)):
        return None
    keywords = tuple(defaults.items())
    for slot in ('_call', '_all', '_divide', '_over', '_under', '_invalid', '_token'):
        value = cls.__dict__.get(slot)
        if (type(value) is not MemberDescriptorType or value.__objclass__ is not cls
                or value.__name__ != slot or not binding(cls.__dict__, slot, value)):
            return None
    for table, name, op, owner in (
            *((names, n, n, native) for n in ('asarray', 'array')),
            (errors.__dict__, '_make_extobj', '_make_extobj', native),
            *((math.__dict__, n, n, math) for n in ('sqrt', 'nextafter', 'isfinite', 'fsum')),
            (q, 'fsum', 'fsum', math),
            *((sys.__dict__, n, n, sys) for n in ('gettrace', 'getprofile'))):
        obj = table.get(name)
        if (type(obj) is not BuiltinFunctionType or obj.__self__ is not owner
                or obj.__name__ != op or not binding(table, name, obj)):
            return None
    context = core.get('_extobj_contextvar')
    if type(context) is not ContextVar or not binding(errors.__dict__, '_extobj_contextvar', context):
        return None
    for name, target in (('abs', 'absolute'), ('multiply', 'multiply'), ('nextafter', 'nextafter'),
                         ('isfinite', 'isfinite')):
        if (type(core.get(target)) is not np.ufunc or core[target].__name__ != target
                or not binding(names, name, core[target])):
            return None
    ndarray, uint64, float64 = core.get('ndarray'), names.get('uint64'), names.get('float64')
    if (type(ndarray) is not type or not binding(names, 'ndarray', ndarray)
            or any(type(t) is not type or t.__module__ != 'numpy' or t.__name__ != name
                   for name, t in (('float64', float64), ('uint64', uint64)))):
        return None
    for name, value in (('finfo', finfo), ('errstate', cls), ('float64', float64), ('uint64', uint64)):
        binding(names, name, value)
    for namespace in (names, math.__dict__):
        infinity = namespace.get('inf')
        if type(infinity) is not float or infinity != float('inf'):
            return None
        binding(namespace, 'inf', infinity)
    for name in ('__init__', '__getattr__', '__getattribute__', 'eps', 'smallest_normal'):
        if not binding(finfo.__dict__, name, None):
            return None
    for name in ('__getattr__', '__getattribute__', '__setattr__', '__new__'):
        if not binding(cls.__dict__, name, None):
            return None
    numeric = limits.__dict__.get('numeric')
    if type(numeric) is not ModuleType or not binding(numeric.__dict__, 'dtype', core.get('dtype')):
        return None
    binding(limits.__dict__, 'numeric', numeric)
    cache = finfo.__dict__.get('_finfo_cache')
    if type(cache) is not dict:
        return None
    binding(finfo.__dict__, '_finfo_cache', cache)
    all_values = methods.__dict__['_all']
    reducer = methods.__dict__.get('umr_all')
    where = all_values.__kwdefaults__
    bool_dtype = methods.__dict__.get('bool_dt')
    if (type(reducer) is not BuiltinFunctionType or reducer.__self__ is not core.get('logical_and')
            or reducer.__name__ != 'reduce' or type(where) is not dict or where.get('where') is not True
            or type(bool_dtype).__module__ != 'numpy.dtypes' or type(bool_dtype).__name__ != 'BoolDType'):
        return None
    binding(methods.__dict__, 'umr_all', reducer)
    binding(methods.__dict__, 'bool_dt', bool_dtype)
    monitor = sys.__dict__.get('monitoring')
    if monitor is not None:
        if type(monitor) is not ModuleType:
            return None
        tool = monitor.__dict__.get('get_tool')
        if type(tool) is not BuiltinFunctionType or tool.__self__ is not monitor or tool.__name__ != 'get_tool':
            return None
        binding(monitor.__dict__, 'get_tool', tool)
    binding(sys.__dict__, 'monitoring', monitor)
    binding(q, 'np', np)
    binding(q, 'math', math)
    dot = q['_compensated_dot']
    math_owner, numpy_owner, sys_owner = math, np, sys
    upper = core.get('maximum')
    mask = core.get('bitwise_and')
    if any(type(op) is not np.ufunc or op.__name__ != name
           for op, name in ((upper, 'maximum'), (mask, 'bitwise_and'))):
        return None

    def unobserved(x, product, score_bounds):
        if (np is not numpy_owner or math is not math_owner or sys is not sys_owner or _compensated_dot is not dot
                or any(table.get(name) is not obj for table, name, obj in bindings)
                or any(f.__code__ is not code or f.__defaults__ is not d for f, code, d in functions)
                or init.__kwdefaults__ is not defaults or len(defaults) != len(keywords)
                or any(defaults.get(k) is not v for k, v in keywords)
                or all_values.__kwdefaults__ is not where or where.get('where') is not True
                or sys.gettrace() is not None or sys.getprofile() is not None
                or (monitor is not None and any(tool(i) is not None for i in range(6)))):
            return False
        if (type(x) is not ndarray or x.ndim != 1 or not 0 < x.size <= 2**20
                or any(type(a) is not ndarray or a.shape != x.shape or
                       a.dtype.type is not float64 or not a.dtype.isnative for a in (x, product, score_bounds))):
            return False
        # finfo(float) must reach an already-populated, ordinary binary64 entry.
        # Reading its dictionary avoids calling a replaced constructor or property.
        info = cache.get(float)
        if info is None:
            info = cache.get(x.dtype)
        if type(info) is not finfo:
            return False
        state = vars(info)
        tiny = state.get('tiny', state.get('smallest_normal'))
        eps = state.get('eps')
        if (type(tiny) is not float64 or tiny.view(uint64).item() != 0x0010000000000000
                or type(eps) is not float64 or eps.view(uint64).item() != 0x3cb0000000000000):
            return False
        # Bound the actual stored operands, independently of any earlier norm.
        # Magnitudes <= 2**128 give absolute product sums <= 2**276. Integer
        # views also reject nonfinite operands without raising float warnings.
        if any(upper.reduce(mask(a.view(uint64), 0x7fffffffffffffff)) > 0x47f0000000000000
               for a in (x, product, score_bounds)):
            return False
        # Retain the skipped dot's checks for both input and output subnormals.
        half_bits, tiny_bits = 0x0008000000000000, 0x0010000000000000
        half = np.array([half_bits], dtype=uint64).view(float64)[0]
        with np.errstate(under='ignore'):
            halved = np.multiply(tiny, float64(.5))
            doubled = np.multiply(half, float64(2.))
        return halved.view(uint64) == half_bits and doubled.view(uint64) == tiny_bits

    return unobserved


try:
    _scale_dots_unobserved = _scale_dot_policy()
except MemoryError:
    _scale_dots_unobserved = None
_SCALE_POLICY = ((_scale_dots_unobserved, _scale_dots_unobserved.__code__)
                 if _scale_dots_unobserved else None)
_SCALE_TAIL = ((_up, _up.__code__), (_add, _add.__code__))


class OrdinaryResidualBounds:
    """O(n) cached state, with an optional bounded-memory BLAS recheck."""

    def __init__(self, K, mean):
        if not _round_to_nearest():
            raise FloatingPointError('Ordinary residual bounds require round-to-nearest.')
        n = len(K)
        self.n = n
        self.gamma = _gamma(2 * n + 8)
        self.row_max = np.empty(n)
        self.row_sum = np.empty(n)
        self.minimum = math.inf
        eta = _gradual_underflow()
        denominator = math.nextafter(1. - self.gamma, 0.)
        with np.errstate(over='ignore', invalid='ignore', under='ignore'):
            for start in range(0, n, 128):
                block = np.abs(K[start:start + 128])
                self.row_max[start:start + len(block)] = np.max(block, axis=1)
                absolute = np.sum(block, axis=1)
                inflated = _array_up(absolute + _mul(2 * n + 2, eta))
                self.row_sum[start:start + len(block)] = _array_up(inflated / denominator)
                self.minimum = min(self.minimum, float(np.min(
                    np.where(block == 0., np.inf, block))))
        self.maximum = float(np.max(self.row_max))
        if not math.isfinite(self.maximum):
            raise FloatingPointError('Nonfinite ordinary kernel bound.')
        # Bound both reductions in H*mean and the two mean rounding errors.
        # The exact mean refers to stored K, not a symmetrized substitute.
        mean_error = _add(_mul(self.gamma, self.maximum), _mul(2 * n + 8, eta))
        average = float(np.mean(mean))
        average_error = _add(mean_error, _add(
            _mul(self.gamma, float(np.max(np.abs(mean)))), _mul(2 * n + 8, eta)))
        centered = mean - average
        centered_error = _add(_add(mean_error, average_error), _add(
            _mul(_gamma(2), max(float(np.max(np.abs(mean))), abs(average))), eta))
        self.centered_mean_norm = _add(
            _norm_upper(centered), _mul(_up(math.sqrt(n)), centered_error))
        upper_mean = math.nextafter(average + average_error, math.inf)
        if not math.isfinite(upper_mean) or upper_mean < 0.:
            raise FloatingPointError('Invalid PSD kernel mean bound.')
        self.mean_root = _up(math.sqrt(upper_mean))

    def measure(self, rhs, target_sum, x, shift, s, product, residual, constraint, summed,
                score_bounds=None):
        """Return (acceptable, maximum, RKHS bound), or decline by exception."""
        if not _round_to_nearest():
            raise FloatingPointError('Ordinary residual bounds require round-to-nearest.')
        eta = _gradual_underflow()
        ordinary_product = score_bounds is None
        absolute_x = np.abs(x)
        largest_x = float(np.max(absolute_x))
        nonzero_x = absolute_x[absolute_x != 0.]
        if len(nonzero_x):
            smallest_x = float(np.min(nonzero_x))
            # Product underflow/DAZ cases use expanded portable measurement.
            # Subsequent subtraction underflow is covered by the eta terms.
            for first in (self.minimum, shift):
                if math.isfinite(first) and first != 0. and (
                        math.frexp(abs(first))[1] + math.frexp(smallest_x)[1] < -1020):
                    raise FloatingPointError('Ordinary product may underflow.')
            if smallest_x < np.finfo(float).tiny or self.minimum < np.finfo(float).tiny:
                raise FloatingPointError('Ordinary operand is subnormal.')
        absolute_sum = math.fsum(absolute_x.tolist())
        absolute_error = _add(_mul(2 * _EPS, absolute_sum), eta)
        absolute_upper = _add(absolute_sum, absolute_error)
        absolute_lower = max(0., math.nextafter(absolute_sum - absolute_error, -math.inf))
        with np.errstate(over='ignore', invalid='ignore', under='ignore'):
            if score_bounds is None:
                sums = np.minimum(_array_up(self.row_max * absolute_upper),
                                  _array_up(self.row_sum * largest_x))
                score_bounds = _array_up(_array_up(self.gamma * sums) + _mul(4 * self.n + 8, eta))
            # fl(rhs - fl(K*x) - fl(shift*x) - s): bound all operations,
            # including shift multiplication, using a four-stage allowance.
            shifted_upper = _array_up(abs(shift) * absolute_x)
            magnitude = _array_up(np.abs(rhs) + np.abs(product))
            magnitude = _array_up(magnitude + shifted_upper)
            magnitude = _array_up(magnitude + abs(s))
            bounds = _array_up(score_bounds + _array_up(_gamma(8) * magnitude))
            bounds = _array_up(bounds + _mul(16, eta))
        # fsum's possible last-bit error and target subtraction are separate.
        sum_error = _add(_mul(2 * _EPS, abs(summed)), eta)
        constraint_bound = _add(sum_error, _add(
            _mul(_gamma(2), _add(abs(target_sum), abs(summed))), _mul(2, eta)))
        maximum = float(np.max(_array_up(np.abs(residual) + bounds)))
        constraint_upper = _add(abs(constraint), constraint_bound)
        constraint_scale = max(1., absolute_lower, abs(target_sum))
        constraint_tolerance = math.nextafter(64 * _EPS * constraint_scale, 0.)
        equation_tolerance = math.nextafter(1e-10 * max(1., float(np.max(np.abs(rhs)))), 0.)

        # ||H||_2=1: use unprojected residual plus its uncertainty. This avoids
        # an unbounded rounded projection authorizing fast acceptance. Tighter
        # compensated checks remain available when this estimate is uncertain.
        numerator = _add(_add(_norm_upper(residual), _norm_upper(bounds)),
                         _mul(constraint_upper, self.centered_mean_norm))
        denominator = math.nextafter(2 * math.sqrt(shift), 0.)
        if denominator <= 0. or not math.isfinite(denominator):
            raise FloatingPointError('Unrepresentable ordinary RKHS denominator.')
        feature_error = _add(_up(numerator / denominator),
                             _mul(constraint_upper, self.mean_root))

        # For binary64 this strict comparison is the downward-rounded tolerance
        # at scale one. The historical dots can only increase that tolerance.
        if (ordinary_product and type(feature_error) is float and 0. <= feature_error < 5e-7
                and _SCALE_POLICY is not None and _scale_dots_unobserved is _SCALE_POLICY[0]
                and _scale_dots_unobserved.__code__ is _SCALE_POLICY[1]
                and _up is _SCALE_TAIL[0][0] and _up.__code__ is _SCALE_TAIL[0][1]
                and _add is _SCALE_TAIL[1][0] and _add.__code__ is _SCALE_TAIL[1][1]):
            try:
                if _scale_dots_unobserved(x, product, score_bounds):
                    return (maximum <= equation_tolerance and constraint_upper <= constraint_tolerance
                            ), maximum, feature_error
            except MemoryError:
                pass
        quadratic, dot_error = _compensated_dot(x, product)
        propagation, propagation_error = _compensated_dot(absolute_x, score_bounds)
        quadratic_error = _add(dot_error, _add(propagation, propagation_error))
        quadratic_lower = math.nextafter(quadratic - quadratic_error, -math.inf)
        scale = max(1., math.nextafter(math.sqrt(max(0., quadratic_lower)), 0.))
        feature_tolerance = math.nextafter(5e-7 * scale, 0.)
        return (maximum <= equation_tolerance and constraint_upper <= constraint_tolerance
                and feature_error <= feature_tolerance), maximum, feature_error

    def blocked_product(self, K, x):
        """Recompute K*x in short dots, with a bound independent of BLAS order.

        At most 128 partial vectors are stored. Each dot has at most block
        terms; their errors sum to gamma_(2*block+8)*sum(abs(K_ij*x_j)).
        The final partial-vector reduction has its own independent allowance.
        Called only after measure has checked the operand/runtime conditions.
        No matrix entry, coefficient or objective is changed.
        """
        eta = _gradual_underflow()
        if not _round_to_nearest():
            raise FloatingPointError('Blocked residual bounds require round-to-nearest.')
        block = max(32, (self.n + 127)//128)
        count = (self.n + block - 1)//block
        parts = np.empty((self.n, count))
        with np.errstate(over='ignore', invalid='ignore', under='ignore'):
            for i, start in enumerate(range(0, self.n, block)):
                parts[:, i] = K[:, start:start + block]@x[start:start + block]
            scores = np.sum(parts, axis=1)
            partial_absolute = np.sum(np.abs(parts), axis=1)
            gamma_sum = _gamma(2 * count + 8)
            partial_upper = _array_up(_array_up(partial_absolute + _mul(2 * count + 8, eta))
                                      / math.nextafter(1. - gamma_sum, 0.))
            absolute = np.abs(x)
            total = math.fsum(absolute.tolist())
            total_upper = _add(total, _add(_mul(2 * _EPS, total), eta))
            magnitude = np.minimum(_array_up(self.row_max * total_upper),
                                   _array_up(self.row_sum * float(np.max(absolute))))
            errors = _array_up(_array_up(_gamma(2 * block + 8) * magnitude)
                                + _array_up(gamma_sum * partial_upper))
            errors = _array_up(errors + _mul(8 * self.n + 8 * count + 16, eta))
        if not np.isfinite(scores).all():
            raise FloatingPointError('Nonfinite blocked kernel product.')
        return scores, errors
