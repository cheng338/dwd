"""Exact full-kernel generalized DWD solvers with a free intercept.

The objective is mean(V_q(y * (K @ alpha + b))) + lambd * alpha.T @ K @ alpha.
No positive eigenvalues are discarded and no intercept penalty is introduced.
This private implementation is shared by the public sklearn estimator.
"""
from time import perf_counter
from importlib import import_module
from types import BuiltinFunctionType, MappingProxyType, ModuleType
import math
import sys
from math import fsum

import numpy as np
from dwd._validation import contains_complex, require_real
from ._objective_mean import objective_mean as _objective_mean
from scipy.optimize import minimize

from .gen_dwd import V, V_grad
from ._dual_certificate import (
    _PSD_CONTRADICTION_REASONS, kernel_dual_lower_bound,
)
from ._eigen import validated_eigh
from ._kernel_linear_system import KernelLinearSystem
from ._reference_mm import reference_update
from ._spectral_linear_system import SpectralLinearSystem
from ._psd_policy import spectral_psd_status
from ._quadratic_bounds import _upward_nonnegative, _compensated_quadratic
from ._accelerated_mm import RestartedMM
from ._kernel_scores import compensated_kernel_matvec, adaptive_kernel_matvec
from ._kernel_scores import _reporting_kernel_matvec
from ._affine_scores import affine_scores
from ._compensated_residual import _products, _fsum
from ._kernel_mm_recovery import KernelMMRecovery
from ._kernel_recovery import ConstrainedSolveFailure, MMRecoveryExhausted
from ._residual_worker_scope import scoped_residual_workers
from . import _stationarity_bounds

# A blocked optional reporting module must leave the historical solver usable.
# Resolve the registered module directly even when the package attribute differs.
try:
    _feature_report_optimization = import_module('._feature_report_optimization', __package__)
except ImportError:
    _feature_report_optimization = None
_ORIGINAL_REPORTING_POLICY = (
    _feature_report_optimization.__dict__.get('_ORIGINAL_REPORTING_POLICY')
    if type(_feature_report_optimization) is ModuleType else None)

_affine_scores = sys.modules[__package__ + '._affine_scores']
_kernel_scores = sys.modules[__package__ + '._kernel_scores']
_compiled_scores = sys.modules.get(__package__ + '._compiled_scores')
_compiled_residual = (_compiled_scores.__dict__.get('_compiled_residual')
                      if type(_compiled_scores) is ModuleType else None)
gen_dwd = sys.modules[__package__ + '.gen_dwd']


def _scalar(value, name, *, positive=False):
    if (isinstance(value, (bool, np.bool_)) or np.ndim(value) != 0
            or not np.issubdtype(np.asarray(value).dtype, np.number)
            or np.iscomplexobj(value)):
        raise ValueError(f'{name} must be a finite real scalar.')
    value = float(value)
    if not np.isfinite(value) or (value <= 0 if positive else value < 0):
        qualifier = 'positive' if positive else 'nonnegative'
        raise ValueError(f'{name} must be finite and {qualifier}.')
    return value


def _integer(value, name, minimum=0):
    if (isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, np.integer)) or value < minimum):
        raise ValueError(f'{name} must be an integer >= {minimum}.')
    return int(value)


def _matrix(K):
    if contains_complex(K):
        raise ValueError('K must be real.')
    K = np.asarray(K, dtype=np.float64)
    if K.ndim != 2 or K.shape[0] != K.shape[1] or len(K) < 2:
        raise ValueError('K must be square with at least two samples.')
    scale, symmetry, norm_bound = 0., 0., 0.
    # Bounded temporary arrays, including for large dense kernels.
    for start in range(0, len(K), 128):
        block = K[start:start + 128]
        if not np.isfinite(block).all():
            raise ValueError('K must contain only finite values.')
        scale = max(scale, float(np.max(np.abs(block))))
        norm_bound = max(norm_bound, float(np.max(np.sum(np.abs(block), axis=1))))
        symmetry = max(symmetry, float(np.max(np.abs(block - K[:, start:start + 128].T))))
    if symmetry > 100 * np.finfo(float).eps * max(1., scale):
        raise ValueError('K must be symmetric.')
    if not np.isfinite(norm_bound):
        raise FloatingPointError('Kernel scale exceeds finite arithmetic.')
    return K, symmetry, norm_bound


def _check_spectrum(values, n):
    """Apply the same PSD/rank safeguards to full or eigenvalues-only results."""
    if np.shape(values) != (n,) or not np.isfinite(values).all():
        raise FloatingPointError('Invalid kernel eigenvalues from spectral preparation.')
    accepted, limit = spectral_psd_status(values, n)
    if not accepted:
        raise ValueError('K must be positive semidefinite. Recompute a rounded '
                         'float32 Gram matrix from float64 features if necessary.')
    return float(limit)


def _eigensystem(K, supplied):
    n = len(K)
    (values, vectors), eigen_info = validated_eigh(
        K, supplied=supplied, return_info=True,
        drivers=('evd', 'evr', 'evx'))
    limit = _check_spectrum(values, n)
    # Only negative floating-point roundoff is made inactive. Every strictly
    # positive eigendirection, however small, remains part of the objective.
    return np.ascontiguousarray(vectors), np.maximum(values, 0.), {
        'min_input_eigenvalue': float(values.min()),
        'positive_eigenvalues_retained': int(np.count_nonzero(values > 0)),
        'negative_roundoff_eigenvalues_clipped': int(np.count_nonzero(values < 0)),
        'psd_tolerance': float(limit),
        'eigendecomposition_supplied': supplied is not None,
        'eigendecomposition_driver': eigen_info['accepted_driver'],
        'eigendecomposition_validation': eigen_info,
    }


def _nonnegative_quadratic(value, scale, name):
    if not np.isfinite(value):
        raise FloatingPointError(f'Nonfinite {name}.')
    if value < -100 * np.finfo(float).eps * max(1., scale):
        raise FloatingPointError(f'Negative {name}; the kernel or coefficient '
                                 'arithmetic is not numerically reliable.')
    return max(0., float(value))


def _check_initial_quadratic(K, alpha):
    """Check and return the actual initial scores, quadratic and error budget.

    Keep the ordinary length-n reduction bound when it passes. Otherwise a
    compensated calculation can show that this bound was overconservative.
    Acceptance then bounds the ACTUAL observed quadratic by its discrepancy
    from the compensated result plus that result's forward-error bound.
    The caller reuses the observed scores and quadratic: no initial coefficient
    is changed, and a bound for a different calculation is never substituted.
    Huge cancellation-dominated states remain outside this precision boundary.
    """
    started = perf_counter()
    details = {'initial_quadratic_method': 'zero',
               'initial_quadratic_fast_error_bound': 0.,
               'initial_quadratic_acceptance_threshold': float(np.sqrt(np.finfo(float).eps)),
               'initial_quadratic_compensated_error_bound': None,
               'initial_quadratic_compensated_discrepancy': None,
               'initial_compensated_score_max_difference': None}
    if not np.any(alpha):
        details['initial_state_check_seconds'] = perf_counter() - started
        return np.zeros(len(alpha)), 0., 0., details
    magnitude = np.abs(alpha)
    absolute_product = 0.
    with np.errstate(over='ignore', invalid='ignore', under='ignore'):
        for start in range(0, len(K), 128):
            absolute_product += float(magnitude[start:start + 128]
                                      @ (np.abs(K[start:start + 128]) @ magnitude))
        scores = K @ alpha
        computed = float(alpha @ scores)
    eps = np.finfo(float).eps
    neps = len(K) * eps
    gamma = neps / (1. - neps)
    bound = (2 * gamma + gamma * gamma) * absolute_product
    threshold = np.sqrt(eps) * max(1., abs(computed))
    if not np.isfinite(computed) or not np.isfinite(bound) or not np.isfinite(scores).all():
        raise FloatingPointError('Nonfinite initial coefficients, scores or quadratic error bound.')
    details['initial_quadratic_method'] = 'ordinary_forward_bound'
    details['initial_quadratic_fast_error_bound'] = float(bound)
    details['initial_quadratic_acceptance_threshold'] = float(threshold)
    if bound > threshold:
        compensated_scores, compensated, compensated_bound = _compensated_quadratic(K, alpha)
        discrepancy = _upward_nonnegative(abs(computed - compensated))
        bound = _upward_nonnegative(discrepancy + compensated_bound)
        with np.errstate(over='ignore', invalid='ignore'):
            score_difference = float(np.max(np.abs(scores - compensated_scores)))
        if not np.isfinite(score_difference):
            raise FloatingPointError('Nonfinite initial score discrepancy in compensated checking.')
        details.update(initial_quadratic_method='compensated_observed_check',
                       initial_quadratic_compensated_error_bound=compensated_bound,
                       initial_quadratic_compensated_discrepancy=discrepancy,
                       initial_compensated_score_max_difference=score_difference)
        if bound > threshold:
            raise FloatingPointError('Initial coefficients are too cancellation-prone '
                                     'for a reliable RKHS norm after compensated checking; '
                                     'use a numerically stable explicit initial state.')
    details['initial_state_check_seconds'] = perf_counter() - started
    return scores, computed, float(bound), details


if type(_ORIGINAL_REPORTING_POLICY) is tuple and len(_ORIGINAL_REPORTING_POLICY) == 2:
    _REPORT_FUNCTIONS = tuple(
        (module, name, _feature_report_optimization._function_token(getattr(module, name)))
        for module, names in (
            (sys.modules[__name__], ('_nonnegative_quadratic',)),
            (gen_dwd, ('V_grad', '_validate_q')),
        ) for name in names)
    _REPORT_NUMPY = tuple(
        (name, getattr(np, name), _feature_report_optimization._numpy_body_token(getattr(np, name)))
        for name in ('sqrt', 'min', 'max', 'sum', 'full', 'count_nonzero',
                     'array', 'maximum', 'diff'))
    _REPORT_PLATFORM = _feature_report_optimization._REPORT_PLATFORM
    _REPORT_PLATFORM_FUNCTIONS = tuple(
        (name, _feature_report_optimization._function_token(_REPORT_PLATFORM.__dict__.get(name)))
        for name in ('machine', 'uname')) if type(_REPORT_PLATFORM) is ModuleType else ()
else:
    _ORIGINAL_REPORTING_POLICY = None
_REPORT_ALIASES = tuple((name, np.__dict__.get(name)) for name in (
    'result_type', 'copyto', 'where', 'may_share_memory', 'bool_', 'intp', 'inf',
    'ndarray', 'float64', 'dtype', 'errstate', 'geterr'))
_REPORT_ACCEL = (_compiled_residual.__dict__.get('_TRUSTED_ACCEL')
                 if type(_compiled_residual) is ModuleType else None)
_REPORT_PACKAGE = sys.modules.get(__package__)
_REPORT_ARRAY_TYPE = np.ndarray
_AFFINE_FACADE_NAME = __package__ + '._compiled_affine_scores'


def _standard_reporting_scorers():
    """Follow the same relative imports and loader bindings as the two scorers."""
    bindings = _feature_report_optimization
    package = sys.modules.get(__package__)
    # Keep the historical first import (and any import hooks) inside affine
    # reporting. A cold process can screen later reports once the façade exists.
    affine_facade = sys.modules.get(_AFFINE_FACADE_NAME)
    if (type(package) is not ModuleType or package is not _REPORT_PACKAGE
            or package.__dict__.get('_affine_scores') is not _affine_scores
            or package.__dict__.get('_kernel_scores') is not _kernel_scores
            or package.__dict__.get('_compiled_affine_scores') is not affine_facade
            or not bindings._standard_modules((affine_facade,))
            or _compiled_scores.__dict__.get('_arithmetic') is not bindings._arithmetic
            or affine_facade.__dict__.get('_arithmetic') is not bindings._arithmetic
            or type(_REPORT_ACCEL) is not ModuleType
            or _compiled_residual.__dict__.get('_ACCEL') is not _REPORT_ACCEL):
        return False
    # The native check calls platform.machine(), which delegates to uname().
    # Inspect both before any extra platform lookup; a cold uname may call OS hooks.
    platform = _compiled_scores.__dict__.get('platform')
    if (type(platform) is not ModuleType or platform is not _REPORT_PLATFORM
            or platform.__dict__.get('_uname_cache') is None
            or type(platform.__dict__['_uname_cache']) is not platform.__dict__.get('uname_result')
            or not all(bindings._matches_function(platform.__dict__.get(name), token)
                       and bindings._definition(platform, name, token[0])
                       for name, token in _REPORT_PLATFORM_FUNCTIONS)):
        return False
    # The shared native-reporting check verifies both façade loaders, the
    # cached affine entry, the array and platform helpers, and score arithmetic.
    policy = bindings.__dict__.get('_native_feature_reporting_available')
    original, code = _ORIGINAL_REPORTING_POLICY
    if (policy is not original or policy.__code__ is not code
            or policy.__defaults__ is not None or policy.__kwdefaults__ is not None
            or not policy('joint', compensated_kernel_matvec, affine_scores)):
        return False
    raw = _REPORT_ACCEL.__dict__.get('score_rows')
    if (type(raw) is not BuiltinFunctionType or raw.__self__ is not _REPORT_ACCEL
            or raw.__name__ != 'score_rows' or raw.__module__ != __package__ + '._residual_accel'
            or not _affine_scores._round_to_nearest_now()):
        return False
    try:
        bindings._arithmetic._gradual_underflow()
    except FloatingPointError:
        return False
    return True


def _standard_numpy_dispatcher(name):
    # On different NumPy releases these C operations can be directly exposed
    # or wrapped in NumPy's array-function dispatcher.
    entry = np.__dict__.get(name)
    if type(entry) is _feature_report_optimization._NUMPY_DISPATCHER:
        entry = getattr(entry, '__wrapped__', None)
    return (type(entry) is BuiltinFunctionType and entry.__name__ == name
            and entry.__module__ in ('numpy', 'numpy._core._multiarray_umath',
                                     'numpy.core._multiarray_umath'))


def _stationarity_hooks_unchanged():
    """Only skip calls on the ordinary, unobserved reporting arithmetic path."""
    bindings = _feature_report_optimization
    return (_ORIGINAL_REPORTING_POLICY is not None
            and _compiled_scores is bindings._REPORT_COMPILED
            and _compiled_residual is bindings._REPORT_RESIDUAL
            and np is bindings._NUMPY_MODULE and math is bindings._MATH_MODULE
            and bindings._standard_modules((gen_dwd, _compiled_scores,
                                            _compiled_residual, _stationarity_bounds))
            and sys.getprofile() is None and sys.gettrace() is None
            and (not hasattr(sys, 'monitoring') or
                 all(sys.monitoring.get_tool(i) is None for i in range(6)))
            and affine_scores is _affine_scores.affine_scores and V_grad is gen_dwd.V_grad
            and _fsum is _affine_scores._fsum and _products is _affine_scores._products
            and fsum is math.fsum is _affine_scores._TRUSTED_MATH_FSUM
            and _reporting_kernel_matvec is _kernel_scores._reporting_kernel_matvec
            and all(np.__dict__.get(name) is value for name, value in _REPORT_ALIASES)
            and all(_standard_numpy_dispatcher(name) for name in
                    ('result_type', 'copyto', 'where', 'may_share_memory'))
            and all(type(f) is BuiltinFunctionType and f.__self__ is math and f.__name__ == name
                    for name, f in (('frexp', math.frexp), ('ldexp', math.ldexp)))
            and all(bindings._matches_function(module.__dict__.get(name), token)
                    and bindings._definition(module, name, token[0])
                    for module, name, token in _REPORT_FUNCTIONS)
            and all(bindings._numpy_entry(*entry) for entry in _REPORT_NUMPY)
            and _standard_reporting_scorers())


def _screened_stationarity_margins(K, y, alpha, offset, q):
    """Zero stands for any proved linear-branch margin, solely as input to V_grad."""
    plateau = _stationarity_bounds.plateau_mask(K, y, alpha, offset, q)
    if plateau is None:
        return None
    margins = np.zeros(len(y), dtype=float)
    active = (~plateau).nonzero()[0]
    if active.size:
        # Preserve original row order and joint intercept summation on every
        # unresolved row. Avoid making an active_rows × n copy of the Gram matrix.
        with np.errstate(over='ignore', invalid='ignore', under='ignore'):
            split = _affine_scores._split_operand(alpha)
        _affine_scores._expanded_dense_rows(K, alpha, float(offset), active, split, margins,
                                            np.zeros(len(y), dtype=bool), reporting=True)
        margins[active] *= y[active]
    return margins


def _final_stationarity(K, y, alpha, offset, lambd, q):
    """Evaluate the original gradient without subtracting large kernel actions.

    Only final reporting uses this calculation. Joint affine summation matters:
    supplied rounded K*alpha scores followed by +b are not interchangeable.
    The residual coefficient w = z + 2*lambda*alpha is formed before K*w;
    product expansions retain small residuals lost by separately rounded
    regularizer products. These are floating-point estimates, not interval
    certificates, and do not change any stopping or acceptance tolerance.
    """
    margins = None
    screen = False
    large_dense = (type(K) is _REPORT_ARRAY_TYPE and K.ndim == 2
                   and K.shape[0] >= _stationarity_bounds.MIN_ROWS)
    if large_dense and _AFFINE_FACADE_NAME not in sys.modules:
        # Keep the first lazy import and its exceptions at the historical call.
        # The kernel-gradient bound may still apply later in this same report.
        margins = y * affine_scores(K, alpha, offset, policy='compensated', _reporting=True)
    try:
        # Short-circuit small fits before inspecting arithmetic bindings.
        screen = (large_dense and _stationarity_hooks_unchanged()
                  and _stationarity_bounds.eligible_inputs(K, y, alpha, offset, lambd, q))
        if screen and margins is None:
            margins = _screened_stationarity_margins(K, y, alpha, offset, q)
    except MemoryError as error:
        # The dispatcher handles its recoverable allocation failures itself.
        # An escaping worker failure must survive the outer scratch retry,
        # including a submission whose workers could not be proved retired.
        worker_module = sys.modules.get(__package__ + '._wide_score_workers')
        worker_code = (vars(worker_module).get('_TILE_DISPATCH_CODE')
                       if type(worker_module) is ModuleType else None)
        tb = BaseException.__traceback__.__get__(error)
        while tb is not None:
            if tb.tb_frame.f_code is worker_code:
                raise
            tb = tb.tb_next
        # Release optional scratch before retrying the compensated calculation.
        screen = False
    if margins is None:
        margins = y * affine_scores(K, alpha, offset, policy='compensated', _reporting=True)
    z = y * V_grad(margins, q=q) / len(y)
    high, low = _products(np.full(len(y), 2 * lambd, dtype=float), alpha)
    w = np.array([_fsum([float(a), float(b), float(c)])
                  for a, b, c in zip(z, high, low)])
    if screen:
        try:
            bias = _fsum(z.tolist())
            if _stationarity_bounds.intercept_dominates(K, w, bias):
                return {'rkhs_gradient_norm': abs(bias), 'gradient_inf_norm': abs(bias),
                        'intercept_gradient': bias}
        except MemoryError:
            pass
    Kw = _reporting_kernel_matvec(K, w)
    high, low = _products(w, Kw)
    raw = _fsum(high.tolist() + low.tolist())
    scale = fsum(abs(float(a) * float(b)) for a, b in zip(w, Kw))
    squared = _nonnegative_quadratic(raw, scale, 'RKHS gradient norm squared')
    bias = _fsum(z.tolist())
    gradient = max(abs(bias), np.sqrt(squared))
    if not np.isfinite(gradient) or not np.isfinite(Kw).all():
        raise FloatingPointError('Nonfinite stable reporting gradient')
    return {'rkhs_gradient_norm': float(gradient),
            'gradient_inf_norm': float(max(abs(bias), np.max(np.abs(Kw)))),
            'intercept_gradient': float(bias)}


def optimality_diagnostics(K, y, alpha, offset, lambd, q, *, scores=None):
    """Return stationarity estimates and a conservative feasible dual endpoint.

    The dual loss conjugate is -rho**(q/(q+1)) on 0 <= rho <= 1, with
    y.T @ rho = 0 from the unregularized intercept. Dual slopes are projected
    onto that equality and balanced exactly before computing the dual endpoint.
    The primal objective and available gap remain numerical estimates. K must
    already satisfy the existing numerical validation policy. If the final dual
    calculation specifically contradicts its PSD assumption, the dual endpoint
    and gap are None; this does not change the iterate or numerical criterion.
    """
    n = len(y)
    scores = K @ alpha if scores is None else scores
    margins = y * (scores + offset)
    norm2 = _nonnegative_quadratic(float(alpha @ scores),
                                  float(np.sum(np.abs(alpha * scores))), 'RKHS norm squared')
    primal = float(_objective_mean(V(margins, q=q), lambd * norm2, inside=False))
    z = y * V_grad(margins, q=q) / n
    coefficient_residual = z + 2 * lambd * alpha
    gradient_alpha = K @ z + 2 * lambd * scores
    residual2 = _nonnegative_quadratic(float(coefficient_residual @ gradient_alpha),
                                      float(np.sum(np.abs(coefficient_residual * gradient_alpha))),
                                      'RKHS gradient norm squared')
    gradient = float(max(abs(z.sum()), np.sqrt(residual2)))
    dual, dual_info = kernel_dual_lower_bound(
        K, y, -V_grad(margins, q=q), lambd, q)
    unavailable = dual is None
    if unavailable and (
            dual_info.get('dual_objective_is_lower_bound') is not False
            or dual_info.get('fallback_reason') not in _PSD_CONTRADICTION_REASONS
            or dual_info.get('kernel_assumption') != (
                'symmetric positive-semidefinite represented kernel (contradicted)')):
        raise ValueError('Unavailable dual diagnostic lacks a specific PSD contradiction.')
    if not unavailable and dual_info.get('dual_objective_is_lower_bound') is False:
        raise ValueError('A numeric dual endpoint cannot have a false lower-bound flag.')
    gap = None if unavailable else primal - dual
    if (not np.isfinite(primal) or not np.isfinite(gradient)
            or (not unavailable and not np.isfinite(dual))):
        raise FloatingPointError('Nonfinite objective or optimality diagnostic.')
    # Tiny negative gaps may arise from floating-point summation. Keep the raw
    # value visible; never hide a materially negative gap by clipping it.
    if gap is not None and gap < -1e-8 * max(1., abs(primal), abs(dual)):
        raise FloatingPointError('Inconsistent primal-dual bound; check the kernel '
                                 'and any explicitly supplied eigensystem.')
    if norm2 == 0:
        C = 0.
    else:
        # Equivalent to ((q+1)**(q+1)/q**q)*norm**(q+1), without huge
        # intermediate powers. C is descriptive, not the penalty used here.
        log_C = np.log(q + 1.) + q * np.log1p(1. / q) + .5 * (q + 1.) * np.log(norm2)
        C = float(np.exp(log_C)) if log_C <= np.log(np.finfo(float).max) else float('inf')
    result = {'final_objective': primal, 'rkhs_norm_squared': norm2,
            'gradient_inf_norm': float(max(abs(z.sum()), np.max(np.abs(gradient_alpha)))),
            'rkhs_gradient_norm': gradient, 'intercept_gradient': float(z.sum()),
            'dual_objective': dual, 'dual_gap': None if gap is None else float(gap),
            'dual_equality_residual': 0., 'dual_certificate': dual_info, 'C': C}
    # Keep every original objective, dual and gradient validation above. Only
    # these three final estimates change; the optimizer's residual is separate.
    result.update(_final_stationarity(K, y, alpha, offset, lambd, q))
    return result


class _RequestedStop(Exception):
    pass


@scoped_residual_workers
def solve_kernel(K, y, lambd, q=1, *, K_eig=None, alpha_init=None,
                 offset_init=None, max_iter=100, obj_tol=1e-5,
                 stopping='objective', tol=1e-6, backend='auto',
                 psd_known=False, callback=None, validation=None,
                 patience=3, min_delta=0., check_interval=1,
                 implementation='optimized', acceleration='auto',
                 residual_check_order='refinement_first', affine_computation='standard',
                 exact_recovery='standard', linear_action='factor', _linear_features=None):
    """Solve one specified kernel DWD problem; no internal parameter search.

    y contains both -1/+1. ``validation`` is an explicitly supplied pair
    (query-by-training kernel, signed labels). ``psd_known`` is private and
    only for internally constructed kernels of a known PSD family.
    Numerical stopping checks max(RKHS gradient 2-norm, |intercept gradient|)
    against ``tol``. The default remains the upstream absolute objective rule.
    This functional API retains refinement_first as its residual-order default.
    Explicit auto resolves only after the actual supplied eigenbasis is known.
    _linear_features is private estimator-proven geometry for the corrected
    dense named-linear L-BFGS final report; other callers leave it absent.
    ``implementation='reference'`` is an internal equation-checking route,
    not an estimator option. It retains its own backend/acceleration guards.
    """
    started = perf_counter()
    from ._linear_action import validate_linear_action
    validate_linear_action(linear_action, implementation=implementation, backend=backend, K_eig=K_eig)
    if not isinstance(exact_recovery, str) or exact_recovery not in ('standard', 'extended'):
        raise ValueError("exact_recovery must be 'standard' or 'extended'.")
    if not isinstance(affine_computation, str) or affine_computation not in ('standard', 'joint'):
        raise ValueError("affine_computation must be 'standard' or 'joint'.")
    if implementation not in ('optimized', 'reference'):
        raise ValueError("implementation must be 'optimized' or 'reference'.")
    if implementation == 'reference' and backend not in ('auto', 'spectral'):
        raise ValueError('The coefficient/eigenbasis reference uses backend=auto or spectral.')
    requested_acceleration = acceleration
    from dwd._acceleration_policy import resolve_acceleration
    acceleration = resolve_acceleration(acceleration,
        implementation=implementation, backend=backend)
    requested_residual_check_order = residual_check_order
    from dwd._residual_order import resolve_residual_check_order
    residual_check_order = resolve_residual_check_order(residual_check_order,
        implementation=implementation, backend=backend, K_eig=K_eig)
    lambd, q = _scalar(lambd, 'lambd', positive=True), _scalar(q, 'q', positive=True)
    obj_tol, tol = _scalar(obj_tol, 'obj_tol'), _scalar(tol, 'tol', positive=True)
    max_iter = _integer(max_iter, 'max_iter')
    patience, check_interval = _integer(patience, 'patience', 1), _integer(check_interval, 'check_interval', 1)
    min_delta = _scalar(min_delta, 'min_delta')
    if backend not in ('auto', 'spectral', 'cholesky', 'lbfgs'):
        raise ValueError('backend must be auto, spectral, cholesky or lbfgs.')
    if _linear_features is not None and (backend != 'lbfgs' or implementation != 'optimized'):
        raise ValueError('Dense linear feature diagnostics require optimized L-BFGS.')
    if stopping not in ('objective', 'fixed', 'optimality', 'validation'):
        raise ValueError('stopping must be objective, fixed, optimality or validation.')
    if callback is not None and not callable(callback):
        raise ValueError('callback must be callable or None.')
    if stopping == 'validation' and validation is None:
        raise ValueError('Validation stopping requires explicit validation_data.')
    if validation is not None and stopping != 'validation':
        raise ValueError('Provide validation_data only with stopping="validation".')
    K, symmetry, norm_bound = _matrix(K)
    n = len(K)
    require_real(y, 'y')
    y = np.asarray(y, dtype=float)
    if y.shape != (n,) or not np.isfinite(y).all() or set(np.unique(y)) != {-1., 1.}:
        raise ValueError('y must match K and contain both -1 and +1.')
    if alpha_init is not None and contains_complex(alpha_init):
        raise ValueError('alpha_init must be real.')
    alpha = np.zeros(n) if alpha_init is None else np.asarray(alpha_init, dtype=float).copy()
    if alpha.shape != (n,) or not np.isfinite(alpha).all():
        raise ValueError('alpha_init must be a finite vector of length n.')
    initial_scores, initial_quadratic, initial_quadratic_bound, initial_details = (
        _check_initial_quadratic(K, alpha))
    if offset_init is None:
        offset = 0.
    elif np.ndim(offset_init) != 0 or contains_complex(offset_init) or not np.isfinite(offset_init):
        raise ValueError('offset_init must be a finite real scalar.')
    else:
        offset = float(offset_init)
    if validation is not None:
        require_real(validation[0], 'Validation kernel')
        require_real(validation[1], 'Validation labels')
        val_K, val_y = np.asarray(validation[0], float), np.asarray(validation[1], float)
        if (val_K.ndim != 2 or val_K.shape[1] != n or not len(val_K)
                or val_y.shape != (len(val_K),) or not np.isfinite(val_K).all()
                or not np.isfinite(val_y).all() or not np.isin(val_y, [-1., 1.]).all()):
            raise ValueError('Validation kernel/labels must be finite query-by-training data.')
    # n/M = n*q/(q+1)^2, evaluated without squaring a huge q.
    step_scale = n * (q / (q + 1.)) / (q + 1.)
    shift = 2 * lambd * step_scale
    if not np.isfinite(shift) or shift <= 0 or not np.isfinite(step_scale) or step_scale <= 0:
        raise ValueError('q and lambd produce an unrepresentable MM shift.')
    requested_backend = backend
    if backend == 'auto':
        backend = 'spectral' if K_eig is not None or implementation == 'reference' else 'cholesky'
    diagnostics = {'symmetry_error': symmetry, 'shift': float(shift),
                   'initial_quadratic_error_bound': initial_quadratic_bound,
                   'positive_eigenvalues_discarded': 0, 'kernel_approximation_used': False,
                   'requested_backend': requested_backend, 'initial_backend': backend,
                   'attempted_backends': [backend], 'auto_fallback': False,
                   'fallback_reason': None, 'cholesky_setup_seconds': 0.,
                   'spectral_setup_seconds': 0., 'eigenvalue_check_seconds': 0.,
                   'implementation': implementation, 'acceleration': acceleration,
                   'requested_acceleration': requested_acceleration,
                   'residual_check_order': residual_check_order,
                   'initial_residual_check_order': residual_check_order,
                   'requested_residual_check_order': requested_residual_check_order}
    diagnostics.update(initial_details)
    diagnostics.update(requested_linear_action=linear_action, linear_action='factor')
    U = values = system = None
    if backend in ('spectral', 'lbfgs') or K_eig is not None:
        spectral_started = perf_counter()
        U, values, details = _eigensystem(K, K_eig)
        diagnostics['spectral_setup_seconds'] = perf_counter() - spectral_started
        diagnostics.update(details)
        diagnostics['psd_validation'] = 'validated eigensystem'
    elif not psd_known:
        check_started = perf_counter()
        check_values, eigen_info = validated_eigh(K, eigvals_only=True, return_info=True)
        _check_spectrum(check_values, n)
        diagnostics['eigenvalue_check_seconds'] = perf_counter() - check_started
        diagnostics['psd_validation'] = 'checked eigenvalues of supplied kernel'
        diagnostics['eigenvalue_validation'] = eigen_info
    else:
        diagnostics['psd_validation'] = 'internally constructed PSD kernel (known family)'
    if implementation == 'reference' or (acceleration is not None and backend == 'spectral'):
        system = SpectralLinearSystem(K, shift, U, values)
        scores = initial_scores
        c = None
    elif backend == 'cholesky':
        cholesky_started = perf_counter()
        system = KernelLinearSystem(K, shift, residual_check_order=residual_check_order, linear_action=linear_action)
        scores = initial_scores
        c = None
        diagnostics['cholesky_setup_seconds'] = perf_counter() - cholesky_started
    else:
        spectral_started = perf_counter()
        c = U.T @ alpha
        # Preserve the exact supplied step-zero state; a checked eigenbasis
        # still has roundoff and does not authorize changing initialization.
        scores = initial_scores
        inverse = 1. / (values + shift)
        h = U.T @ np.ones(n)
        vh = inverse * h
        denominator = float(h @ vh)
        if not np.isfinite(denominator) or denominator <= 0:
            raise FloatingPointError('Invalid free-intercept Schur denominator.')
        diagnostics['spectral_setup_seconds'] += perf_counter() - spectral_started
    diagnostics['effective_backend'] = backend
    setup_seconds = perf_counter() - started
    history, validation_history = [], []
    best_state, best_score, stale = None, -np.inf, 0
    iteration, reason = 0, 'max_iter'
    prediction_precision = 'adaptive'
    state_uses_certified_columns = False

    def reconstructed_scores(coefficients, expected, error_message, *, force_compensated=False):
        """Verify original-K scores, recovering evaluation rather than waiving it.

        Use the model's actual public evaluation policy for reconstruction.
        A fully expanded retry must meet the SAME threshold, and its mode is
        retained for subsequent public queries. Expected optimizer scores are
        never substituted or overwritten by either evaluation.
        """
        nonlocal prediction_precision
        adaptive_drift = None
        if prediction_precision == 'adaptive' and not force_compensated:
            adaptive_scores = adaptive_kernel_matvec(K, coefficients)
            adaptive_drift = float(np.max(np.abs(adaptive_scores - expected)))
            if (np.isfinite(adaptive_drift) and adaptive_drift <= 5e-7 * max(
                    1., float(np.max(np.abs(adaptive_scores))))):
                return adaptive_scores, adaptive_drift
        checked = compensated_kernel_matvec(K, coefficients)
        drift = float(np.max(np.abs(checked - expected)))
        if (not np.isfinite(drift)
                or drift > 5e-7 * max(1., float(np.max(np.abs(checked))))):
            raise FloatingPointError(error_message)
        prediction_precision = 'compensated'
        diagnostics['compensated_score_reconstructions'] = diagnostics.get(
            'compensated_score_reconstructions', 0) + 1
        if adaptive_drift is not None:
            diagnostics['max_adaptive_score_reconstruction_error_before_retry'] = max(
                diagnostics.get('max_adaptive_score_reconstruction_error_before_retry', 0.), adaptive_drift)
        return checked, drift

    def reconstructed_state(coefficients, expected, b, expected_value,
                            score_error, objective_error):
        """Check both original score and objective accuracy before exposure.

        The objective threshold is stricter than the score threshold. A score
        check that passes therefore does not suppress an evaluation retry when
        the original objective calculation still fails its own requirement.
        Neither retry overwrites the expected optimizer state.
        """
        checked, drift = reconstructed_scores(coefficients, expected, score_error)
        for attempt in range(2):
            failure = None
            try:
                norm = _nonnegative_quadratic(float(coefficients @ checked),
                    float(np.sum(np.abs(coefficients * checked))), 'original RKHS norm squared')
                value = float(_objective_mean(
                    V(y * (checked + b), q=q), lambd * norm, inside=False))
                objective_drift = float(value - expected_value)
                good = (np.isfinite(value) and np.isfinite(objective_drift)
                        and abs(objective_drift) <= 5e-8 * max(1., abs(value)))
            except FloatingPointError as exc:
                failure = str(exc)
                good = False
            if good:
                return checked, drift, value, objective_drift
            if attempt == 1 or prediction_precision == 'compensated':
                raise FloatingPointError(objective_error + (f' {failure}' if failure else ''))
            checked, drift = reconstructed_scores(coefficients, expected, score_error,
                                                    force_compensated=True)
            diagnostics['objective_evaluation_retries'] = diagnostics.get(
                'objective_evaluation_retries', 0) + 1

    def objective():
        norm2 = (initial_quadratic if iteration == 0 else
                 float(c @ (values * c)) if c is not None else float(alpha @ scores))
        value = float(_objective_mean(
            V(y * (scores + offset), q=q), lambd * norm2, inside=False))
        if not np.isfinite(value) or not np.isfinite(offset) or not np.isfinite(scores).all():
            raise FloatingPointError('Nonfinite kernel DWD objective or state.')
        return value

    def current_alpha():
        return U @ c if c is not None and iteration > 0 else alpha

    def residual():
        z = y * V_grad(y * (scores + offset), q=q) / n
        if c is not None:
            feature_grad = np.sqrt(values) * (U.T @ z + 2 * lambd * c)
            norm = float(np.linalg.norm(feature_grad))
        else:
            a = z + 2 * lambd * alpha
            Ka = K @ z + 2 * lambd * scores
            norm = np.sqrt(_nonnegative_quadratic(float(a @ Ka),
                            float(np.sum(np.abs(a * Ka))), 'RKHS gradient norm squared'))
        return max(abs(float(z.sum())), norm)

    def record(checked_value=None):
        nonlocal best_state, best_score, stale, reason
        # Only the immediately preceding descent check may supply a value
        # for this exact accepted state. Other routes evaluate normally.
        value = objective() if checked_value is None else checked_value
        validation_due = validation is not None and (iteration > 0 or max_iter == 0) and (
            iteration == 1 or iteration % check_interval == 0 or iteration == max_iter)
        observed_alpha = None
        check_spectral_observation = (c is not None and iteration > 0
                                      and (callback is not None or validation_due))
        if check_spectral_observation or validation_due:
            # Eigen-coordinate scores and norms are inexpensive for unobserved
            # iterations, but they cannot stand in for an unchecked original-K
            # model when a user or validation rule observes a checkpoint.
            # Reject inconsistency; changing scores alone would leave c and the
            # optimized objective in a different numerical representation.
            observed_alpha = current_alpha()
            original_scores, drift, original_value, signed_objective_drift = reconstructed_state(
                observed_alpha, scores, offset, value,
                'Observed kernel checkpoint lost original-kernel score accuracy; '
                'no callback or validation received the inconsistent state.',
                'Observed kernel checkpoint lost original RKHS objective accuracy; '
                'no callback or validation received the inconsistent state.')
            objective_drift = abs(signed_objective_drift)
            diagnostics['observed_checkpoint_checks'] = diagnostics.get('observed_checkpoint_checks', 0) + 1
            diagnostics['observed_checks_are_interval_certificates'] = False
            diagnostics['max_observed_score_discrepancy'] = max(
                diagnostics.get('max_observed_score_discrepancy', 0.), drift)
            diagnostics['max_observed_objective_discrepancy'] = max(
                diagnostics.get('max_observed_objective_discrepancy', 0.), objective_drift)
        history.append(value)
        validation_stop = False
        if validation_due:
            coefficients = current_alpha() if observed_alpha is None else observed_alpha
            if affine_computation == 'joint':
                from ._affine_scores import affine_scores
                validation_values = affine_scores(
                    val_K, coefficients, offset, policy=prediction_precision)
            else:
                validation_scores = (compensated_kernel_matvec(val_K, coefficients)
                                     if prediction_precision == 'compensated'
                                     else adaptive_kernel_matvec(val_K, coefficients))
                validation_values = validation_scores + offset
            score = float(np.mean((validation_values > 0) == (val_y > 0)))
            validation_history.append({'iteration': iteration, 'score': score,
                                       'prediction_precision': prediction_precision})
            if best_state is None or score > best_score + min_delta:
                best_score, stale = score, 0
                best_state = (coefficients.copy(), float(offset), scores.copy(), value,
                              iteration, prediction_precision, state_uses_certified_columns)
            else:
                stale += 1
            if stale >= patience:
                validation_stop = True
        if callback is not None:
            coefficients = (current_alpha() if observed_alpha is None else observed_alpha).copy()
            callback_scores = scores.copy()
            coefficients.flags.writeable = callback_scores.flags.writeable = False
            decision_values = scores + offset
            decision_values.flags.writeable = False
            state = MappingProxyType({'iteration': iteration, 'alpha': coefficients,
                'offset': float(offset), 'intercept': float(offset), 'objective': value,
                'training_scores': callback_scores, 'decision_values': decision_values,
                'elapsed_seconds': perf_counter() - started})
            try:
                requested = callback(state)
            except StopIteration:
                requested = True
            if requested is not None and not isinstance(requested, (bool, np.bool_)):
                raise ValueError('callback must return True to stop, False or None to continue.')
            if requested:
                reason = 'callback_stop'
                raise _RequestedStop()
        if validation_stop:
            reason = 'validation_patience'
            raise _RequestedStop()
        if stopping == 'optimality' and residual() <= tol:
            reason = 'optimality_tolerance'
            raise _RequestedStop()
        if iteration > 0 and stopping == 'objective' and abs(history[-1] - history[-2]) < obj_tol:
            reason = 'objective_tolerance'
            raise _RequestedStop()

    optimizer_details = {}
    mm_recovery = (KernelMMRecovery(K, shift) if exact_recovery == 'standard'
                   else KernelMMRecovery(K, shift, exact_recovery=exact_recovery))
    last_proximal_uses_certified_columns = False
    constrained_recovery_origin = None

    def raise_if_constrained_recovery_exhausted(error):
        """Translate eligible failures; leave other errors to the caller."""
        if constrained_recovery_origin is None:
            return
        # No arrays, factors, histories or exception objects cross the retry
        # boundary. The caller may release this attempt before spectral setup.
        raise MMRecoveryExhausted(str(error), {
            'failed_backend': backend,
            'failed_iteration': int(iteration),
            'completed_iterations': int(max(0, iteration - 1)),
            'setup_seconds': float(setup_seconds),
            'optimization_seconds': float(max(0., perf_counter() - started - setup_seconds)),
            'constrained_failure': constrained_recovery_origin,
            'linear_mode': str(system.mode),
            'linear_solves': int(system.info['linear_solves']),
            'linear_recoveries': int(system.info['linear_recoveries']),
            'mm_function_recovery_attempted': bool(mm_recovery.info['attempted']),
            'mm_function_recovery_accepted_actions': int(mm_recovery.info['accepted_actions']),
            'mm_function_certificate_status': str(mm_recovery.info.get('certificate_status')),
            'acceleration_counts': dict(accelerator.info) if accelerator is not None else {},
        }) from error

    def accelerated_proximal_step(rhs):
        nonlocal last_proximal_uses_certified_columns, constrained_recovery_origin
        # Preserve typed retry eligibility without changing acceptance gates.
        if mm_recovery.active:
            try:
                result = mm_recovery.step(rhs, 0.)
            except FloatingPointError as recovery_error:
                raise_if_constrained_recovery_exhausted(recovery_error)
                raise
            last_proximal_uses_certified_columns = True
            return result
        try:
            coefficients, b = system.solve_constrained(rhs)
            last_proximal_uses_certified_columns = False
            return coefficients, b, system.last_product.copy()
        except FloatingPointError as exc:
            if (backend == 'cholesky' and implementation == 'optimized'
                    and isinstance(exc, ConstrainedSolveFailure)):
                constrained_recovery_origin = str(exc)
            try:
                result = mm_recovery.step(rhs, 0., str(exc))
            except FloatingPointError as recovery_error:
                raise_if_constrained_recovery_exhausted(recovery_error)
                raise
            last_proximal_uses_certified_columns = True
            return result

    def check_mm_descent():
        # A nonfinite or non-descent state cannot be convergence.
        candidate_objective = objective()
        if candidate_objective > history[-1] + 1e-9 * max(1., abs(history[-1])):
            raise FloatingPointError('Kernel MM update increased the original objective; '
                                     'numerical accuracy could not be established.')
        return candidate_objective

    accelerator = (RestartedMM(system, y, lambd, q, step_scale,
                              proximal_step=accelerated_proximal_step)
                   if acceleration is not None else None)
    try:
        record()
        if backend == 'lbfgs' and max_iter > 0:
            sqrt_values = np.sqrt(values)
            inverse_sqrt = np.zeros_like(values)
            np.divide(1., sqrt_values, out=inverse_sqrt, where=values > 0)
            # Unidentifiable zero-eigenvalue directions have no effect on h.
            initial = np.r_[offset, sqrt_values * c]

            def value_gradient(theta):
                b, w = theta[0], theta[1:]
                g = U @ (sqrt_values * w)
                z = y * V_grad(y * (g + b), q=q) / n
                value = float(_objective_mean(
                    V(y * (g + b), q=q), lambd * (w @ w), inside=False))
                gradient = np.r_[z.sum(), sqrt_values * (U.T @ z) + 2 * lambd * w]
                if not np.isfinite(value) or not np.isfinite(gradient).all():
                    raise FloatingPointError('Nonfinite L-BFGS objective or gradient.')
                return value, gradient

            def accepted(theta):
                nonlocal c, offset, scores, iteration
                offset, c = float(theta[0]), inverse_sqrt * theta[1:]
                scores = U @ (sqrt_values * theta[1:])
                iteration += 1
                record()

            result = minimize(value_gradient, initial, jac=True, method='L-BFGS-B',
                callback=accepted, options={'maxiter': max_iter, 'maxfun': 51 * max_iter + 1,
                                            'gtol': 0., 'ftol': 0., 'maxls': 50, 'maxcor': 20})
            optimizer_details = {'optimizer_success': bool(result.success),
                                 'optimizer_message': str(result.message),
                                 'function_evaluations': int(result.nfev)}
            if iteration < max_iter:
                reason = 'optimizer_stationary' if residual() <= tol else 'optimizer_stagnation'
        else:
            for iteration in range(1, max_iter + 1):
                if accelerator is not None:
                    alpha, offset, scores = accelerator.step(scores, offset, history[-1])
                    state_uses_certified_columns = last_proximal_uses_certified_columns
                    checked_value = check_mm_descent()
                else:
                    z = y * V_grad(y * (scores + offset), q=q) / n
                    previous_state = alpha, c, scores, offset, state_uses_certified_columns
                    candidate_rhs, previous_offset = scores - step_scale * z, offset
                    was_recovering = mm_recovery.active
                    try:
                        if was_recovering:
                            try:
                                alpha, offset, scores = mm_recovery.step(candidate_rhs, previous_offset)
                            except FloatingPointError as recovery_error:
                                raise_if_constrained_recovery_exhausted(recovery_error)
                                raise
                            c = None
                            state_uses_certified_columns = True
                        elif implementation == 'reference':
                            candidate_alpha, candidate_offset, candidate_scores = reference_update(
                                K, alpha, offset, z, lambd, step_scale, system)
                            alpha, offset_change, scores = system.refine_candidate(
                                candidate_rhs, candidate_alpha, candidate_offset - previous_offset,
                                candidate_scores)
                            offset = previous_offset + offset_change
                        elif backend == 'cholesky':
                            alpha, s = system.solve_constrained(candidate_rhs)
                            # The residual check already computed the original scores.
                            scores = system.last_product.copy()
                            offset += s
                        else:
                            a = values * c - step_scale * (U.T @ z)
                            s = float(vh @ a / denominator)
                            c = inverse * (a - h * s)
                            scores = U @ (values * c)
                            offset += s
                        checked_value = check_mm_descent()
                    except FloatingPointError as exc:
                        # All ordinary proposals allocate new state arrays.
                        # Restore the untouched previous state before retrying
                        # the SAME MM update in a certified representation.
                        alpha, c, scores, offset, state_uses_certified_columns = previous_state
                        if was_recovering:
                            raise
                        if (backend == 'cholesky' and implementation == 'optimized'
                                and isinstance(exc, ConstrainedSolveFailure)):
                            constrained_recovery_origin = str(exc)
                        try:
                            alpha, offset, scores = mm_recovery.step(
                                candidate_rhs, previous_offset, str(exc))
                        except FloatingPointError as recovery_error:
                            raise_if_constrained_recovery_exhausted(recovery_error)
                            raise
                        c = None
                        state_uses_certified_columns = True
                        checked_value = check_mm_descent()
                # Observation is outside the recovery transaction: a callback,
                # validation error or stop must never be swallowed or replayed.
                record(checked_value)
    except _RequestedStop:
        pass
    optimization_seconds = perf_counter() - started - setup_seconds
    alpha = current_alpha()
    returned_iteration = iteration
    if validation is not None and best_state is not None:
        (alpha, offset, scores, _, returned_iteration, prediction_precision,
         state_uses_certified_columns) = best_state
    exact_scores, score_drift, reconstructed_objective, _ = reconstructed_state(
        alpha, scores, offset, history[returned_iteration],
        'Kernel coefficient conversion lost score accuracy; '
        'check regularization, kernel precision or supplied eigenpairs.',
        'Returned coefficients lost RKHS objective accuracy; '
        'check the kernel, initialization or supplied eigenpairs.')
    if system is not None:
        diagnostics['linear_system_diagnostics'] = dict(system.info)
        diagnostics['linear_action'] = system.info.get('effective_linear_action', 'factor')
        diagnostics['auto_fallback'] = bool(system.info['linear_recoveries'])
        diagnostics['fallback_reason'] = ('original_system_residual_or_factorization' 
                                          if diagnostics['auto_fallback'] else None)
    if mm_recovery.info['attempted']:
        diagnostics['mm_function_recovery'] = dict(mm_recovery.info)
        diagnostics['returned_state_uses_certified_columns'] = state_uses_certified_columns
        if mm_recovery.info['accepted_actions']:
            diagnostics['auto_fallback'] = True
            diagnostics['fallback_reason'] = 'certified_original_kernel_mm_function'
        if state_uses_certified_columns:
            diagnostics['coefficient_representation'] = 'certified_sparse_kernel_columns'
    if _linear_features is None:
        final = optimality_diagnostics(K, y, alpha, offset, lambd, q, scores=exact_scores)
    else:
        from ._linear_feature_diagnostics import linear_feature_diagnostics
        final, geometry_info = linear_feature_diagnostics(
            _linear_features, y, alpha, offset, lambd, q,
            checked_scores=exact_scores, checked_objective=reconstructed_objective,
            optimizer_scores=scores, optimizer_objective=history[returned_iteration])
        diagnostics['rkhs_geometry'] = 'linear_features'
        diagnostics['rkhs_geometry_info'] = geometry_info
    diagnostics['dual_certificate'] = dict(final['dual_certificate'],
        dual_objective_lower_bound=final['dual_objective'])
    objective_drift = float(final['final_objective'] - history[returned_iteration])
    if abs(objective_drift) > 5e-8 * max(1., abs(final['final_objective'])):
        raise FloatingPointError('Returned coefficients lost RKHS objective accuracy; '
                                 'check the kernel, initialization or supplied eigenpairs.')
    diagnostics.update(optimizer_details)
    if accelerator is not None:
        diagnostics.update(accelerator.info)
    diagnostics.update({'setup_seconds': setup_seconds, 'optimization_seconds': optimization_seconds,
                        'total_seconds': perf_counter() - started,
                        'score_reconstruction_max_error': score_drift,
                        'prediction_precision': prediction_precision,
                        'objective_reconstruction_error': objective_drift,
                        'optimality_criterion': 'max(RKHS gradient L2, absolute intercept gradient)',
                        'optimality_tolerance': tol})
    result = dict(final, alpha=np.asarray(alpha), offset=float(offset),
                  objective_history=np.asarray(history), n_iter=int(iteration),
                  returned_iteration=int(returned_iteration), termination_reason=reason,
                  converged=bool(final['rkhs_gradient_norm'] <= tol), backend=backend,
                  prediction_precision=prediction_precision, affine_computation=affine_computation,
                  exact_recovery=exact_recovery,
                  validation_history=validation_history, diagnostics=diagnostics,
                  objective_tolerance_met=bool(iteration > 0 and abs(history[-1] - history[-2]) < obj_tol))
    return result
