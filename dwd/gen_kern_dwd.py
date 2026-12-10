import numpy as np
from dwd._objective_mean import objective_mean as _objective_mean
from copy import copy, deepcopy
from collections import OrderedDict
from numbers import Integral, Real
from types import MethodType

from sklearn.base import BaseEstimator
from sklearn.utils import check_array, check_random_state
from dwd._validation import (_MixedTemporalObservations, _PLAIN_INTEGER_TYPES, _binary_class_error,
                             _comparison_labels, _label_source_and_target,
                             _sorted_class_labels, _temporal_cast, _validate_feature_schema,
                             _temporal_comparison_targets, _temporal_label_matches, check_real_X_y,
                             exact_label_matches, require_real)

from dwd.utils import pm1, parameters_equal
from dwd.gen_dwd import V, V_grad
from dwd.kernel_utils import (KernelClfMixin, _PREDICTION_BATCH_DEFAULT,
                              _PREDICTION_JOBS_DEFAULT, _ORIGINAL_DECISION_FUNCTION,
                              _prediction_batch_width, _validate_prediction_jobs)
from dwd._guarded_rbf import OWNED_MODES, OWNED_NORM_FIRST, OWNED_SEQUENTIAL
from dwd.cv import run_cv, _validate_dwd_candidate_parameters
from dwd._eigen import validated_eigh
from dwd._linear_dispatch import _standard_linear_dispatch
from dwd._fit_state import fit_with_cleanup
from dwd._linear_action import validate_linear_action
from dwd._residual_order import resolve_residual_check_order
from dwd._acceleration_policy import resolve_acceleration
from dwd._sparse_features import (canonical_sparse_features, csr_is_canonical,
                                  promote_sparse_features)


def _ordinary_guarded_rbf_gamma(gamma):
    """Admit inert ordinary scalar representations without broad coercion.

    Preserve the historical accepted types, including their existing int64
    conversion behavior. Newly admitted NumPy scalars must fit binary64
    without losing their represented value. Extended/custom scalars retain
    the original named-kernel route.
    """
    if gamma is None or type(gamma) in (bool, int, float, np.float64, np.int64):
        return True
    if type(gamma) not in (np.float16, np.float32, np.int8, np.int16, np.int32,
                           np.uint8, np.uint16, np.uint32, np.uint64):
        return False
    value = float(gamma)
    if not np.isfinite(value) or value < 0:
        return False
    if type(gamma) in (np.float16, np.float32):
        # Every finite binary16/binary32 value is exact in binary64.
        return True
    # Comparing a NumPy integer directly with a float can round both sides.
    return int(value) == int(gamma)


def _validate_rbf_computation(estimator):
    policy = getattr(estimator, 'rbf_computation', 'standard')
    if not isinstance(policy, str) or policy not in ('standard', 'direct'):
        raise ValueError("rbf_computation must be 'standard' or 'direct'.")
    if policy == 'direct' and (not isinstance(estimator.kernel, str) or estimator.kernel != 'rbf'):
        raise ValueError("rbf_computation='direct' requires named RBF.")


def _validate_affine_computation(estimator):
    policy = getattr(estimator, 'affine_computation', 'standard')
    if not isinstance(policy, str) or policy not in ('standard', 'joint'):
        raise ValueError("affine_computation must be 'standard' or 'joint'; "
                         "'auto' was removed; use 'joint' instead.")


def _resolved_affine_computation(estimator):
    """Return the concrete policy without mutating the constructor request."""
    return getattr(estimator, 'affine_computation', 'standard')


def _validate_exact_recovery(estimator):
    policy = getattr(estimator, 'exact_recovery', 'standard')
    if not isinstance(policy, str) or policy not in ('standard', 'extended'):
        raise ValueError("exact_recovery must be 'standard' or 'extended'.")


def _validate_residual_check_order(estimator):
    # Full eligibility is resolved after fit has selected an actual eigensystem.
    resolve_residual_check_order(estimator.residual_check_order,
        backend=estimator.backend)


def _uses_class_construction_methods(estimator):
    """Check the three bound methods against their current class definitions."""
    return (
        getattr(estimator._compute_kernel, '__func__', None)
        is KernelClfMixin._compute_kernel
        and getattr(estimator._compute_training_kernel, '__func__', None)
            is KernGDWD._compute_training_kernel
        and getattr(estimator._known_psd_kernel, '__func__', None)
            is KernGDWD._known_psd_kernel)


class KernGDWD(KernelClfMixin, BaseEstimator):
    r"""Fit a binary kernel generalized distance-weighted discrimination classifier.

    Minimize the mean generalized DWD loss plus a penalty on the squared
    kernel norm, with a free intercept (Wang and Zou, 2018,
    https://doi.org/10.1111/rssb.12244). Use ``fit(X, y)`` to train,
    ``predict(X)`` for labels and ``decision_function(X)`` for signed scores.

    Parameters
    ----------
    lambd : positive float, default=1.0
        Weight on the squared kernel norm ``alpha.T @ K @ alpha``. Larger
        values strengthen regularization. SOCP models use a separate slack penalty C.
    q : positive float, default=1.0
        DWD loss exponent. Use 1 for standard DWD.
    kernel : str or callable, default='linear'
        Pairwise kernel such as 'linear' or 'rbf'. A matrix callable takes
        ``(X_train, X_query, **kernel_kws)`` and returns training-by-query
        values. For 'precomputed', fit on a square dense training Gram matrix
        and supply query-by-training values at prediction.
    kernel_kws : dict or None, default=None
        Kernel keyword arguments. For RBF, ``{'gamma': 0.1}`` sets the
        coefficient of squared distance. Larger gamma narrows the kernel.
    stopping : {'objective', 'fixed', 'optimality', 'validation'}, default='objective'
        Stop on successive objective change, use a fixed update budget, check
        stationarity, or return the best monitored state, respectively.
        Validation requires ``fit(..., validation_data=(X_monitor, y_monitor))``
        with monitoring data drawn from the training fold.
    max_iter : nonnegative int, default=100
        Maximum updates per solver attempt. Automatic recovery can add an
        attempt. A callback or L-BFGS termination can end a fixed run early.
    obj_tol : nonnegative float, default=1e-5
        Stop in objective mode when the absolute objective change falls below
        this value. Inspect ``converged_`` for the separate stationarity check.
    tol : positive float, default=1e-6
        Upper bound on the stationarity residual for numerical convergence.
    patience : positive int, default=3
        Stop validation after this many consecutive non-improving checkpoints.
    min_delta : nonnegative float, default=0.0
        Validation accuracy must exceed the previous best by more than this amount.
    check_interval : positive int, default=1
        Check validation accuracy on update 1, multiples of this interval,
        and the last scheduled update.
    initialization : {'zero', 'random'}, default='zero'
        Start coefficients at zero or a Gaussian random unit vector.
        Fit-time ``alpha_init`` overrides this choice. Use ``offset_init``
        to set the intercept separately.
    random_state : int, RandomState or None, default=None
        Seed or generator for random coefficient initialization.
    callback : callable or None, default=None
        Receives a solver snapshot. Return True or raise StopIteration to stop.
        A callback disables the automatic fresh spectral retry.
    backend : {'auto', 'spectral', 'cholesky', 'lbfgs'}, default='auto'
        Automatic majorization-minimization (MM) uses a supplied or cached
        eigenbasis, otherwise Cholesky. Eligible internally built RBF fits
        can retry with spectral MM. Choose 'lbfgs' for the L-BFGS optimizer.
    acceleration : {'auto', None, 'restart'}, default='auto'
        Auto uses restarted MM and disables acceleration for L-BFGS. None
        disables acceleration. Explicit 'restart' requires MM.
    residual_check_order : {'auto', 'refinement_first', 'adaptive'}, default='auto'
        Order of residual checks and refinement. Auto uses adaptive checks on
        Cholesky MM without an eigenbasis and refinement first elsewhere.
        Explicit 'adaptive' requires a Cholesky route.
    rbf_computation : {'standard', 'direct'}, default='standard'
        Standard repairs cancellation-sensitive distances for eligible RBF fits.
        Direct uses coordinate differences for every pair and can cost more.
        It requires built-in RBF construction from features. The only optional
        keyword is ``gamma`` (None or a finite nonnegative value).
    affine_computation : {'standard', 'joint'}, default='joint'
        Joint scores ``K @ alpha + b`` with the intercept included in the sum.
        Standard rounds the kernel product first. Joint can cost more and
        change signs near zero. Refit to change the fitted scoring policy.
    exact_recovery : {'standard', 'extended'}, default='standard'
        Budget for bounded exact recovery after an MM numerical failure.
        Extended permits higher rank and larger integers at potentially
        substantial cost. L-BFGS does not use this recovery.
    linear_action : {'factor', 'inverse'}, default='factor'
        Use triangular solves or build a dense inverse action for Cholesky MM.
        Inverse requires explicit Cholesky or auto without an eigenbasis and
        adds an 8-byte-per-entry square matrix plus setup workspace.
    prediction_batch_size : positive int or None, default=None
        Maximum query rows per prediction kernel block. None uses the whole query.
    prediction_jobs : {1, 2}, default=1
        Two workers can score separate batches on eligible dense Gaussian fits
        with one native thread per worker. Other predictions run serially.

    Attributes
    ----------
    termination_reason_ : str
        Reason the solver stopped, such as 'objective_tolerance' or 'max_iter'.
    converged_ : bool
        Whether the returned model passed the stationarity check at ``tol``.

    Notes
    -----
    In the matching DWD source, ``docs/choosing_options.md`` compares settings.
    ``docs/kernel_dwd.md`` covers input formats, solver diagnostics and recovery.
    """

    # Missing requested settings use current constructor defaults.
    # Fitted scoring metadata is interpreted separately during prediction.
    rbf_computation = 'standard'
    residual_check_order = 'auto'
    affine_computation = 'joint'
    exact_recovery = 'standard'
    linear_action = 'factor'
    acceleration = 'auto'

    _prediction_input_dtype = np.float64

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        # Advertise end-to-end sparse training support, not query-only support.
        # Precomputed Gram inputs and chi-squared kernels require dense data.
        # Matrix callables receive validated CSR features; the caller owns
        # callback support for that input and must return a valid dense Gram.
        tags.input_tags.sparse = (
            callable(self.kernel)
            or (isinstance(self.kernel, str)
                and self.kernel in ('linear', 'poly', 'polynomial', 'rbf',
                                    'laplacian', 'sigmoid', 'cosine')))
        return tags

    def __init__(self, lambd=1.0, q=1.0, kernel='linear',
                 kernel_kws=None, *, max_iter=100,
                 obj_tol=1e-5, random_state=None,
                 backend='auto', stopping='objective', initialization='zero',
                 tol=1e-6, patience=3, min_delta=0., check_interval=1,
                 callback=None, prediction_batch_size=None,
                 acceleration='auto', residual_check_order='auto',
                 rbf_computation='standard', affine_computation='joint',
                 exact_recovery='standard', linear_action='factor', prediction_jobs=1):
        self.acceleration = acceleration
        self.residual_check_order = residual_check_order
        self.rbf_computation = rbf_computation
        self.affine_computation = affine_computation
        self.exact_recovery = exact_recovery
        self.linear_action = linear_action
        self.lambd = lambd
        self.q = q

        self.kernel = kernel
        self.kernel_kws = kernel_kws

        self.max_iter = max_iter
        self.obj_tol = obj_tol
        self.random_state = random_state
        self.backend = backend
        self.stopping = stopping
        self.initialization = initialization
        self.tol = tol
        self.patience = patience
        self.min_delta = min_delta
        self.check_interval = check_interval
        self.callback = callback
        self.prediction_batch_size = prediction_batch_size
        self.prediction_jobs = prediction_jobs

    def __sklearn_is_fitted__(self):
        """CV preparation alone does not create a fitted predictor."""
        return all(hasattr(self, name) for name in
                   ('dual_coef_', 'intercept_', 'classes_', '_Xfit'))

    @fit_with_cleanup
    def fit(self, X, y, *, K=None, K_eig=None,
            alpha_init=None, offset_init=None, validation_data=None):
        """Fit the model according to the given training data.

        Parameters
        ----------
        X : {array-like, sparse matrix}, shape = [n_samples, n_features]
            Training vector, where n_samples in the number of samples and
            n_features is the number of features.

        y : array-like, shape = [n_samples]
            Target vector relative to X

        alpha_init, offset_init : optional
            Finite real initial coefficients and intercept. Complex values,
            including complex scalars inside object arrays, are unsupported.

        validation_data : (X_validation, y_validation) or None
            Explicit monitoring data, used only with stopping='validation'.
            For a precomputed kernel, X_validation is query-by-training.
            The labels must belong to the fitted training classes; a validation
            set containing only one of those classes is allowed.

        Returns
        -------
        self : object
        """
        linear_route = (_linear_construction_route(self)
                        if self.backend == 'lbfgs' and K is None and K_eig is None else None)
        self._validate_options(validation_data)
        effective_acceleration = resolve_acceleration(self.acceleration,
            backend=self.backend)
        if self.rbf_computation == 'direct' and K is not None:
            raise ValueError("rbf_computation='direct' constructs K from features; supplied K is unsupported.")
        # Callers own K's correspondence to X. Supplied eigenpairs are also
        # checked numerically against K before any corrected MM iterations.
        _validate_feature_schema(self, X, reset=True)
        X = promote_sparse_features(X, force_float64=True)
        X, y = check_real_X_y(X, y, accept_sparse='csr',
                         dtype=np.float64)
        self.classes_ = _sorted_class_labels(y)
        classes = self.classes_
        class_count = len(classes)
        if class_count != 2:
            raise _binary_class_error('KernGDWD', classes, class_count)
        self.n_features_in_ = X.shape[1]
        X = self._capture_kernel_basis(X)
        internally_constructed = K is None
        used_cv_cache = False
        self.kernel_computation_ = 'sklearn'
        self.kernel_symmetry_correction_ = 0.0
        self.kernel_self_construction_ = None

        if K is None:
            linear_context = _linear_fit_context(self) if _is_named_linear(self) else None
            observation = None
            if linear_context is not None:
                if not linear_context[1]:
                    observation = {}
                elif linear_context[0] is None:
                    from ._kernel_workers import standard_named_executor
                    if not standard_named_executor():
                        observation = {}
            compute_training = self._compute_training_kernel
            if observation is not None:
                def compute_training(X):
                    return self._compute_training_kernel(X, linear_observation=observation)
            cache_check = self._cv_cache_matches
            if _bound_to(cache_check, self, _ORIGINAL_CV_CACHE_MATCHES):
                used_cv_cache = self._cv_inputs_match(X)
            else:
                used_cv_cache = cache_check(X)
            if used_cv_cache and (observation is not None or _linear_cache_needs_comparison(self)):
                # The live evaluator can change even while X and the kernel
                # name stay fixed. Keep its result on a miss as well as a hit.
                K = compute_training(X)
                used_cv_cache = np.array_equal(K, self._cv_K)
            if used_cv_cache:
                if K is None:
                    K = self._cv_K
                    self.kernel_computation_ = getattr(
                        self, '_cv_kernel_computation', 'sklearn')
                    self.kernel_symmetry_correction_ = getattr(
                        self, '_cv_kernel_symmetry_correction', 0.0)
                    self.kernel_self_construction_ = getattr(
                        self, '_cv_rbf_self_generation', None)
                if K_eig is None:
                    K_eig = self._K_eig
            elif K is None:
                K = compute_training(X)
            if linear_context is not None:
                jobs, standard, *filtered = linear_context
                if observation is not None:
                    if 'widths' in observation:
                        jobs = _observed_width(observation['widths'])
                    else:
                        jobs = observation.get('fallback', jobs)
                    options = self.kernel_kws_ or {}
                    filtering = options.get('filter_params', False)
                    if ('forwarded' in observation and type(filtering) in (bool, np.bool_) and filtering
                            and options.keys() - {'filter_params', 'n_jobs'}):
                        filtered = [observation['forwarded']]
                    linear_context = jobs, standard, *filtered
                elif (standard or filtered) and _linear_fit_context(self) != linear_context:
                    linear_context = jobs, False
                self._linear_kernel_context_ = linear_context
        if np.shape(K) != (X.shape[0], X.shape[0]):
            raise ValueError('K must be the square training kernel for X.')
        # Normalize the public array-like argument for both solve and diagnostics.
        K = check_array(K, accept_sparse=False,
                        dtype=np.float64)

        initial = self.initialization
        if alpha_init is None and initial == 'zero':
            alpha_init = np.zeros(len(y))
        elif alpha_init is None:
            alpha_init = check_random_state(self.random_state).normal(size=len(y))
            alpha_init /= np.linalg.norm(alpha_init)
        from dwd._kernel_solver import solve_kernel
        from dwd._kernel_recovery import solve_with_spectral_restart
        validation = self._prepare_validation(validation_data)
        # This reporting geometry is justified only by this call's own
        # ordinary dense linear construction. In particular, a supplied K,
        # supplied eigenbasis or reused cache does not inherit provenance
        # merely because the estimator currently says kernel='linear'.
        linear_features = False
        if (linear_route is not None and not used_cv_cache and K_eig is None
                and type(X) is np.ndarray and X.dtype == np.dtype(np.float64)
                and X is self._Xfit):
            final_linear_route = _linear_construction_route(self)
            linear_features = (final_linear_route == linear_route == 'standard'
                               or (final_linear_route is not None
                                   and _matches_linear_gram(X, K)))
        # A known family name alone does not establish construction
        # provenance when a subclass or an instance replaces either method.
        can_restart = (
            internally_constructed and K_eig is None
            and isinstance(self.kernel, str) and self.kernel == 'rbf'
            and self.backend == 'auto'
            and effective_acceleration in (None, 'restart') and self.callback is None
            and _uses_class_construction_methods(self)
            and (not used_cv_cache or (
                getattr(self, '_cv_trusted_rbf_construction', False)
                and getattr(self.cv_init, '__func__', None) is KernGDWD.cv_init
                and getattr(self._cv_cache_matches, '__func__', None)
                    is KernGDWD._cv_cache_matches))
            and self._known_psd_kernel())
        result = solve_with_spectral_restart(
            solve_kernel,
            K, pm1(y), self.lambd, eligible=can_restart,
            q=self.q, K_eig=K_eig,
            alpha_init=alpha_init, offset_init=offset_init,
            max_iter=self.max_iter, obj_tol=self.obj_tol,
            stopping=self.stopping, tol=self.tol, backend=self.backend,
            psd_known=internally_constructed and self._known_psd_kernel(),
            callback=self.callback, validation=validation,
            patience=self.patience, min_delta=self.min_delta,
            check_interval=self.check_interval, implementation='optimized',
            acceleration=effective_acceleration, residual_check_order=self.residual_check_order,
            affine_computation=_resolved_affine_computation(self),
            linear_action=self.linear_action,
            **({'_linear_features': X} if linear_features else {}),
            **({'exact_recovery': self.exact_recovery}
               if self.exact_recovery != 'standard' else {}))
        result['diagnostics']['requested_acceleration'] = self.acceleration
        result['diagnostics']['acceleration'] = effective_acceleration
        self._set_fit_result(result)
        return self

    def _validate_options(self, validation_data=None):
        self._validate_direct_rbf_configuration()
        _validate_affine_computation(self)
        _validate_exact_recovery(self)
        validate_linear_action(self.linear_action, backend=self.backend)
        _validate_residual_check_order(self)
        resolve_acceleration(self.acceleration, backend=self.backend)
        if self.backend not in ('auto', 'spectral', 'cholesky', 'lbfgs'):
            raise ValueError("backend must be 'auto', 'spectral', 'cholesky', or 'lbfgs'.")
        if self.stopping not in ('objective', 'fixed', 'optimality', 'validation'):
            raise ValueError('Unknown stopping policy.')
        if self.initialization not in ('zero', 'random'):
            raise ValueError("initialization must be 'zero' or 'random'; "
                             "'auto' was removed; use 'zero' instead.")
        if self.callback is not None and not callable(self.callback):
            raise TypeError('callback must be callable or None.')
        _validate_prediction_jobs(self.prediction_jobs)
        _prediction_batch_width(self.prediction_batch_size, integer_types=Integral)
        if self.stopping == 'validation' and validation_data is None:
            raise ValueError("stopping='validation' requires explicit validation_data.")
        if self.stopping != 'validation' and validation_data is not None:
            raise ValueError("validation_data is used only with stopping='validation'.")

    def _validate_direct_rbf_configuration(self):
        _validate_rbf_computation(self)
        if self.rbf_computation == 'direct':
            if self.kernel_kws is not None and not isinstance(self.kernel_kws, dict):
                raise TypeError('Direct RBF kernel_kws must be a dictionary or None.')
            if not self._direct_rbf_eligible():
                raise ValueError('Direct RBF requires finite nonnegative gamma, no other '
                                 'kernel keywords, and the standard kernel construction hooks.')

    def _direct_rbf_eligible(self):
        """Use the opt-in policy only with supported construction provenance."""
        return (self.rbf_computation == 'direct'
                and isinstance(self.kernel, str) and self.kernel == 'rbf'
                and not (set(self.kernel_kws or {}) - {'gamma'})
                and _uses_class_construction_methods(self)
                and self._known_psd_kernel())

    def _guarded_rbf_eligible(self, *, warn_on_fallback=False):
        from . import kernel_utils, _rbf
        if not (self.rbf_computation == 'standard'
                and isinstance(self.kernel, str) and self.kernel == 'rbf'
                and getattr(self._compute_kernel, '__func__', None) is kernel_utils._ORIGINAL_COMPUTE_KERNEL
                and getattr(self._compute_training_kernel, '__func__', None) is _ORIGINAL_TRAINING_KERNEL
                and getattr(self._known_psd_kernel, '__func__', None) is _ORIGINAL_KNOWN_PSD_KERNEL):
            return False
        kws = self.kernel_kws
        if kws is not None and type(kws) not in (dict, OrderedDict):
            return False
        gamma = (kws or {}).get('gamma')
        if not _ordinary_guarded_rbf_gamma(gamma):
            return False
        if set(kws or {}) - {'gamma'} or not self._known_psd_kernel():
            return False
        # An explicit DWD construction override keeps its historical route.
        # Dependency dispatchers, registries and pairwise evaluators are never
        # consulted by an otherwise eligible named Gaussian.
        supported = (kernel_utils.pairwise_kernels is kernel_utils._IMPORTED_PAIRWISE_KERNELS
                     and _rbf.norm_sum_rbf is _rbf._ORIGINAL_NORM_SUM_RBF
                     and _rbf._norm_sum_rbf_with_norms is _rbf._ORIGINAL_SUM_WITH_NORMS)
        if not supported and warn_on_fallback:
            kernel_utils._warn_unguarded_rbf()
        return supported

    def _compute_training_kernel(self, X, *, linear_observation=None):
        """Construct the requested RBF policy without changing solver checks."""
        from ._rbf_self_construction import POLICY, qualified
        self.kernel_self_construction_ = None
        if self.rbf_computation == 'direct':
            self._validate_direct_rbf_configuration()
        if self._direct_rbf_eligible():
            self.kernel_computation_ = 'direct_v1'
            self.kernel_symmetry_correction_ = 0.0
            return self._compute_kernel(X)
        eligible = self._guarded_rbf_eligible
        if getattr(eligible, '__func__', None) is _ORIGINAL_GUARDED_RBF_ELIGIBLE:
            guarded = eligible(warn_on_fallback=True)
        else:
            guarded = eligible()
        trusted_self = guarded and qualified(self, X)
        self.kernel_computation_ = (OWNED_NORM_FIRST if trusted_self else
                                    OWNED_SEQUENTIAL if guarded else 'sklearn')
        self.kernel_symmetry_correction_ = 0.0
        K = (self._compute_kernel(X) if linear_observation is None else
             _observed_linear_kernel(self, X, self.kernel_kws_ or {}, observation=linear_observation))
        if (isinstance(self.kernel, str)
                and self.kernel == 'rbf'
                and getattr(self._compute_kernel, '__func__', None)
                    is KernelClfMixin._compute_kernel
                and self._known_psd_kernel()):
            from ._rbf import self_kernel_asymmetry
            asymmetry, tolerance = self_kernel_asymmetry(K)
            if asymmetry > tolerance:
                self.kernel_computation_ = OWNED_NORM_FIRST if guarded else 'norm_sum'
                self.kernel_symmetry_correction_ = asymmetry
                # Discard the old matrix; reconstruct from trusted features.
                # Existing PSD/solver checks still apply to the result.
                del K
                K = self._compute_kernel(X)
            if trusted_self and qualified(self, X):
                self.kernel_self_construction_ = POLICY
                self.kernel_symmetry_correction_ = max(
                    self.kernel_symmetry_correction_, asymmetry)
        return K

    def _known_psd_kernel(self):
        """Only internally constructed kernels with known PSD parameters qualify."""
        if not isinstance(self.kernel, str):
            return False
        if self.kernel == 'linear':
            return True
        kws = self.kernel_kws or {}
        gamma = kws.get('gamma', None)
        gamma_ok = gamma is None or (isinstance(gamma, Real) and np.isfinite(gamma) and gamma >= 0)
        if self.kernel == 'rbf':
            return gamma_ok
        if self.kernel in ('poly', 'polynomial'):
            degree, coef0 = kws.get('degree', 3), kws.get('coef0', 1)
            return bool(gamma_ok and isinstance(degree, Integral) and degree >= 0 and
                        isinstance(coef0, Real) and np.isfinite(coef0) and coef0 >= 0)
        return False

    def _prepare_validation(self, validation_data):
        if validation_data is None:
            return None
        if not isinstance(validation_data, (tuple, list)) or len(validation_data) != 2:
            raise ValueError('validation_data must be an (X_validation, y_validation) pair.')
        X_val, label_source = validation_data
        _validate_feature_schema(self, X_val)
        X_val = promote_sparse_features(X_val, force_float64=True)
        label_source, original_y = _label_source_and_target(label_source, 'observations')
        original_y, classes = _temporal_comparison_targets(original_y, self.classes_)
        if isinstance(original_y, _MixedTemporalObservations) and not isinstance(classes, _MixedTemporalObservations):
            # The fitted classes supply a known candidate dtype, including
            # its tick multiplier. No held label outside this dtype can match.
            original_y = _temporal_cast(original_y, classes.dtype, None) if classes.dtype.kind in 'Mm' else None
            if original_y is None:
                raise ValueError('Validation labels must belong to exactly one of the training classes.')
        X_val, y_val = check_real_X_y(X_val, original_y, target_mode='observations',
                                      accept_sparse='csr', dtype=np.float64)
        # A common, unaltered native numeric dtype guarantees exact array
        # comparison. Other numeric IDs need their original scalar operands.
        original_dtype = getattr(original_y, 'dtype', None)
        if isinstance(classes, _MixedTemporalObservations):
            positive = _temporal_label_matches(original_y, classes[1:2], paired=False)
            negative = _temporal_label_matches(original_y, classes[:1], paired=False)
        elif (classes.dtype.kind in 'biufO' and y_val.dtype.kind in 'biufO'
                and (y_val.dtype.kind == 'O' or y_val.dtype != classes.dtype
                     or not isinstance(original_dtype, np.dtype) or y_val.dtype != original_dtype)):
            # A sequence can still contain mixed scalar types before NumPy
            # inference; an existing array supplies its own scalar dtype.
            dtype = object if isinstance(original_y, (list, tuple)) else None
            held = np.asarray(original_y, dtype=dtype).reshape(-1)
            positive = exact_label_matches(held, classes[1:2], value_source=label_source)
            negative = exact_label_matches(held, classes[:1], value_source=label_source)
        elif classes.dtype.kind in 'Mm' and y_val.dtype.kind in 'Mm' and y_val.dtype != classes.dtype:
            positive = _temporal_label_matches(y_val, classes[1:2], paired=False)
            negative = _temporal_label_matches(y_val, classes[:1], paired=False)
        else:
            y_val = _comparison_labels(y_val)
            classes = _comparison_labels(classes)
            positive = y_val == classes[1:2]
            negative = y_val == classes[:1]
        if not np.all(positive ^ negative):
            raise ValueError('Validation labels must belong to exactly one of the training classes.')
        if self.kernel != 'precomputed' and X_val.shape[1] != self.n_features_in_:
            raise ValueError('Validation feature count differs from training data.')
        K_val = self._compute_kernel(X_val).T
        if hasattr(K_val, 'toarray'):
            K_val = K_val.toarray()
        return (np.asarray(K_val), np.where(positive, 1., -1.))

    def _set_fit_result(self, result):
        precision = result.get('prediction_precision', 'ordinary')
        if precision not in ('ordinary', 'compensated', 'adaptive'):
            raise ValueError('Invalid fitted kernel prediction precision.')
        self.prediction_precision_ = precision
        self.affine_computation_ = result.get('affine_computation', 'standard')
        self.exact_recovery_ = result.get('exact_recovery', 'standard')
        self.intercept_ = np.asarray(result['offset']).reshape(-1)
        self.dual_coef_ = np.asarray(result['alpha']).reshape(1, -1)
        self.objective_history_ = np.asarray(result['objective_history'])
        self.obj_vals_ = self.objective_history_.tolist()
        self.n_iter_ = int(result['n_iter'])
        self.returned_iteration_ = int(result['returned_iteration'])
        self.final_objective_ = float(result.get('final_objective',
                                     self.objective_history_[self.returned_iteration_]))
        self.converged_ = bool(result['converged'])
        self.termination_reason_ = result['termination_reason']
        self.criterion_reached_ = bool(result.get('criterion_reached', self.converged_ or
                                      self.termination_reason_ == 'objective_tolerance'))
        self.C_ = result['C']
        self.C_conversion_finite_ = bool(np.isfinite(self.C_))
        self.gradient_inf_norm_ = result['gradient_inf_norm']
        self.rkhs_gradient_norm_ = result['rkhs_gradient_norm']
        self.dual_gap_ = result['dual_gap']
        self.dual_equality_residual_ = result.get('dual_equality_residual')
        self.stationarity_residual_ = self.rkhs_gradient_norm_
        self.stationarity_checked_ = self.rkhs_gradient_norm_ is not None
        self.optimality_met_ = self.converged_
        self.objective_tolerance_met_ = bool(result.get('objective_tolerance_met',
                    self.n_iter_ > 0 and abs(self.objective_history_[-1] -
                                            self.objective_history_[-2]) < self.obj_tol))
        self.backend_ = result['backend']
        self.diagnostics_ = result['diagnostics']
        self.requested_linear_action_ = self.diagnostics_.get('requested_linear_action', self.linear_action)
        self.linear_action_ = self.diagnostics_.get('linear_action', 'factor')
        self.requested_acceleration_ = self.diagnostics_.get(
            'requested_acceleration', self.acceleration)
        self.acceleration_ = self.diagnostics_.get('acceleration', None)
        # Preserve constructor intent and the successful fit's actual route.
        self.diagnostics_.setdefault('requested_residual_check_order', self.residual_check_order)
        self.diagnostics_.setdefault('residual_check_order', 'refinement_first')
        self.diagnostics_.setdefault('initial_residual_check_order', self.diagnostics_['residual_check_order'])
        self.requested_residual_check_order_ = self.diagnostics_['requested_residual_check_order']
        self.residual_check_order_ = self.diagnostics_['residual_check_order']
        self.validation_history_ = result.get('validation_history',
                                               self.diagnostics_.get('validation_history', []))

    def _capture_kernel_basis(self, X):
        """Own prediction features and snapshot the parameters used to fit."""
        self.kernel_ = self.kernel
        self.kernel_kws_ = deepcopy(self.kernel_kws)
        if self.kernel == 'precomputed' and isinstance(X, np.ndarray):
            # Prediction uses only the training row count in this mode. A view
            # keeps its shape stable without duplicating the square Gram matrix.
            self._Xfit = X.view()
        elif isinstance(X, np.ndarray):
            self._Xfit = X.copy(order='K')
        else:
            self._Xfit = X.copy()
        if self.kernel == 'rbf' and self.rbf_computation != 'direct':
            self._Xfit = canonical_sparse_features(self._Xfit, copy=False)
        elif self.kernel == 'cosine':
            self._Xfit = canonical_sparse_features(self._Xfit, copy=False)
        return self._Xfit

    @fit_with_cleanup
    def cv_init(self, X):
        """
        Prepare a tuning path and invalidate any previous fitted predictor.

        New training rows cannot be combined with old coefficients. A failed
        preparation also leaves the estimator unfitted; checked private caches
        remain subject to their existing data and parameter validity checks.
        """
        linear_jobs = _standard_linear_cache_jobs(self)
        self._validate_direct_rbf_configuration()
        _validate_affine_computation(self)
        _validate_exact_recovery(self)
        validate_linear_action(self.linear_action, backend=self.backend)
        # Promote before constructing the Gram matrix, not after rounding it.
        X = promote_sparse_features(X, force_float64=True)
        X = check_array(X, accept_sparse='csr',
                        dtype=np.float64)
        if self.kernel == 'precomputed':
            # Unlike ordinary prediction, the CV cache reuses the matrix's
            # values. Own them so caller mutation cannot corrupt a later fit.
            X = X.copy()
        X = self._capture_kernel_basis(X)

        # Record construction-time provenance, not merely the methods that
        # happen to be bound later when fit reuses this cache.
        trusted_rbf = (
            isinstance(self.kernel, str) and self.kernel == 'rbf'
            and _uses_class_construction_methods(self)
            and getattr(self.cv_init, '__func__', None) is KernGDWD.cv_init
            and getattr(self._cv_cache_matches, '__func__', None)
                is KernGDWD._cv_cache_matches
            and self._known_psd_kernel())
        K = self._compute_training_kernel(X)
        if self.backend in ('auto', 'cholesky'):
            self._K_eig = None
        else:
            # Explicit path initialization opts into eigenvalue reuse across
            # lambd/q candidates. A normal single fit need not do this work.
            self._set_K_eig(K)
        self._cv_K = K
        self._cv_linear_jobs = (linear_jobs if linear_jobs is not None
                                and linear_jobs == _standard_linear_cache_jobs(self) else None)
        self._cv_trusted_rbf_construction = bool(trusted_rbf)
        self._cv_kernel_computation = self.kernel_computation_
        self._cv_rbf_generation = ('owned_guarded_v1', self.kernel_computation_)
        self._cv_rbf_self_generation = getattr(self, 'kernel_self_construction_', None)
        self._cv_kernel_symmetry_correction = self.kernel_symmetry_correction_
        # X is already owned by this preparation, including precomputed mode.
        self._cv_X = X
        self._cv_kernel = self.kernel
        self._cv_kernel_kws = deepcopy(self.kernel_kws)
        self._cv_geometry = 'free_intercept_v1'
        self._cv_backend = self.backend
        # Construction provenance is independent of any obsolete attribute on
        # a loaded estimator. Reference preparations may contain an eigenbasis
        # that would change an otherwise automatic Cholesky fit to spectral.
        self._cv_implementation = 'optimized'
        self._cv_rbf_computation = self.rbf_computation
        self._cv_affine_computation = self.affine_computation
        self._cv_exact_recovery = self.exact_recovery
        return self

    def _cv_cache_matches(self, X):
        """Check a proposed CV preparation without changing the fitted model."""
        if not self._cv_inputs_match(X):
            return False
        if not _linear_cache_needs_comparison(self):
            return True
        # The CV driver probes before fit captures X. Use a separate basis for
        # the built-in construction; leave estimator-specific hooks to fit.
        if not _linear_estimator_methods_ok(self):
            return False
        probe = copy(self)
        X = check_array(promote_sparse_features(X, force_float64=True),
                        accept_sparse='csr', dtype=np.float64)
        basis = probe._capture_kernel_basis(X)
        return np.array_equal(probe._compute_training_kernel(basis), self._cv_K)

    def _cv_inputs_match(self, X):
        """Check the cached data, parameters and solver policy."""
        from ._rbf_self_construction import POLICY, qualified
        # A new fit must construct its requested self geometry; do not relabel
        # an older cached matrix. Old fitted cross-prediction routes are intact.
        if self.exact_recovery != getattr(self, '_cv_exact_recovery', 'standard'):
            return False
        if self.affine_computation != getattr(self, '_cv_affine_computation', 'standard'):
            return False
        requested = self.rbf_computation
        if requested != getattr(self, '_cv_rbf_computation', 'standard'):
            return False
        cached_policy = getattr(self, '_cv_kernel_computation', None)
        if requested == 'standard' and isinstance(self.kernel, str) and self.kernel == 'rbf':
            generation = getattr(self, '_cv_rbf_generation', None)
            if generation != ('owned_guarded_v1', cached_policy):
                return False
            if self._guarded_rbf_eligible():
                if cached_policy not in OWNED_MODES:
                    return False
                if qualified(self) and (cached_policy != OWNED_NORM_FIRST
                        or getattr(self, '_cv_rbf_self_generation', None) != POLICY):
                    return False
            # An explicit cv_init owns its represented K. Later instrumentation
            # or an errstate change does not alter that matrix's construction;
            # its recorded policy remains paired with coefficients fitted to K.

        if requested == 'direct':
            if cached_policy != 'direct_v1' or not self._direct_rbf_eligible():
                return False
        elif cached_policy == 'direct_v1':
            return False
        if (not hasattr(self, '_cv_X') or
                not hasattr(self, '_cv_kernel_computation')):
            return False
        if (self.kernel == 'rbf' and cached_policy != 'direct_v1'
                and not csr_is_canonical(self._cv_X)):
            # Earlier norm/dot caches could encode an incorrect Gram matrix
            # for duplicate CSR storage. Equal represented features do not
            # establish that such a cached matrix is reusable.
            return False
        if self.kernel == 'cosine' and not csr_is_canonical(self._cv_X):
            # Equal represented features do not validate an old cosine Gram
            # matrix whose norms may have treated duplicates separately.
            return False
        # Corrected fits and cv_init construct K from float64 features. Compare
        # that same representation before deciding whether a CV candidate needs
        # new preparation; float32 inputs otherwise miss every lambda-path cache.
        if X.dtype != np.dtype(np.float64):
            X = X.astype(np.float64, copy=False)
        if (not parameters_equal(self.kernel, self._cv_kernel) or
                not parameters_equal(self.kernel_kws, self._cv_kernel_kws) or
                getattr(self, '_cv_geometry', None) != 'free_intercept_v1' or
                self.backend != self._cv_backend or
                getattr(self, '_cv_implementation', None) != 'optimized' or
                X.dtype != self._cv_X.dtype or
                X.shape != self._cv_X.shape):
            return False
        if hasattr(X, 'toarray') or hasattr(self._cv_X, 'toarray'):
            if not (hasattr(X, 'toarray') and hasattr(self._cv_X, 'toarray')):
                return False
            if _is_named_linear(self):
                # Accumulation order follows stored coordinates. Represented
                # feature equality alone can hide a different rounded Gram.
                return (type(X) is type(self._cv_X) and X.format == 'csr'
                        and np.array_equal(X.indptr, self._cv_X.indptr)
                        and np.array_equal(X.indices, self._cv_X.indices)
                        and np.array_equal(X.data, self._cv_X.data))
            return (X != self._cv_X).nnz == 0
        if _is_named_linear(self) and X.strides != self._cv_X.strides:
            return False
        return np.array_equal(X, self._cv_X)

    def _set_K_eig(self, X):
        """
        Precomputes eigen decomposition of K matrix which makes
        cross-validation much faster.
        """
        self._K_eig = get_K_eig(X)


_ORIGINAL_KERNGDWD_TYPE = KernGDWD
_ORIGINAL_TRAINING_KERNEL = KernGDWD._compute_training_kernel
_ORIGINAL_KNOWN_PSD_KERNEL = KernGDWD._known_psd_kernel
_ORIGINAL_FIT = KernGDWD.fit
_ORIGINAL_CAPTURE_KERNEL_BASIS = KernGDWD._capture_kernel_basis
_ORIGINAL_CV_CACHE_MATCHES = KernGDWD._cv_cache_matches
_ORIGINAL_CV_INPUTS_MATCH = KernGDWD._cv_inputs_match
_ORIGINAL_CV_INIT = KernGDWD.cv_init
_ORIGINAL_SET_K_EIG = KernGDWD._set_K_eig
_ORIGINAL_GUARDED_RBF_ELIGIBLE = KernGDWD._guarded_rbf_eligible
_ORIGINAL_VALIDATE_OPTIONS = KernGDWD._validate_options
_ORIGINAL_PREPARE_VALIDATION = KernGDWD._prepare_validation
_ORIGINAL_SET_FIT_RESULT = KernGDWD._set_fit_result
_ORIGINAL_PREDICTION_TAGS = KernGDWD.__sklearn_tags__
_ORIGINAL_FITTED_CHECK = KernGDWD.__sklearn_is_fitted__


def _bound_to(method, estimator, original):
    return (getattr(method, '__func__', None) is original
            and getattr(method, '__self__', None) is estimator)


def _linear_estimator_methods_ok(estimator, *, allow_subclass=False):
    from .kernel_utils import (_ORIGINAL_COMPUTE_KERNEL,
                               _ORIGINAL_KERNEL_DECISION_PRODUCT,
                               _ORIGINAL_DECISION_FUNCTION)
    return (allow_subclass or type(estimator) is _ORIGINAL_KERNGDWD_TYPE) and all(
        _bound_to(getattr(estimator, name), estimator, original)
        for name, original in (
            ('fit', _ORIGINAL_FIT),
            ('_compute_kernel', _ORIGINAL_COMPUTE_KERNEL),
            ('_compute_training_kernel', _ORIGINAL_TRAINING_KERNEL),
            ('_capture_kernel_basis', _ORIGINAL_CAPTURE_KERNEL_BASIS),
            ('_known_psd_kernel', _ORIGINAL_KNOWN_PSD_KERNEL),
            ('_cv_cache_matches', _ORIGINAL_CV_CACHE_MATCHES),
            ('_cv_inputs_match', _ORIGINAL_CV_INPUTS_MATCH),
            ('_validate_options', _ORIGINAL_VALIDATE_OPTIONS),
            ('_prepare_validation', _ORIGINAL_PREPARE_VALIDATION),
            ('_set_fit_result', _ORIGINAL_SET_FIT_RESULT),
            ('_kernel_decision_product', _ORIGINAL_KERNEL_DECISION_PRODUCT),
            ('decision_function', _ORIGINAL_DECISION_FUNCTION)))


def _linear_construction_route(estimator):
    """Finite construction/dispatch proof, checked before and after construction."""
    if (type(estimator.kernel) is not str or estimator.kernel != 'linear'
            or not (estimator.kernel_kws is None
                    or (type(estimator.kernel_kws) is dict and not estimator.kernel_kws))
            or not _linear_estimator_methods_ok(estimator)):
        return None
    if _standard_linear_dispatch(None):
        return 'standard'
    # The estimator owns this construction. An unfamiliar dependency binding
    # can still produce the exact represented training operator.
    return 'verify_gram'


def _linear_effective_jobs(request):
    # The caller has proved that inspecting this count runs no application code.
    from joblib import effective_n_jobs
    from .kernel_utils import _kernel_job_request
    return int(effective_n_jobs(_kernel_job_request(request)))


def _linear_job_lookup_safe(request):
    # joblib returns immediately for an explicit scalar one. Only ordinary
    # integer types can take this shortcut without calling application code.
    if (type(request) is int or id(type(request)) in _PLAIN_INTEGER_TYPES) and request == 1:
        from ._linear_dispatch import _stock_resolver
        return _stock_resolver()
    from ._kernel_workers import safe_backend_lookup
    return safe_backend_lookup(require_stock_count=True)


def _linear_fit_context(estimator):
    if not _linear_estimator_methods_ok(estimator, allow_subclass=True):
        return None
    kws = estimator.kernel_kws_
    if kws is not None:
        # An OrderedDict can shadow get/keys on the instance. Its reported
        # settings need not be the keywords passed to sklearn by **kws.
        if type(kws) is OrderedDict:
            if vars(kws):
                return None
        elif type(kws) is not dict:
            return None
        if any(type(key) is not str for key in kws):
            return None
    kws = kws or {}
    request = kws.get('n_jobs')
    if request is not None and (not isinstance(request, Integral) or request == 0):
        # Leave parameter validation to the selected evaluator.
        return None
    jobs = _linear_effective_jobs(request) if _linear_job_lookup_safe(request) else None
    standard, *filtered = _linear_fit_dispatch(kws, request)
    return (jobs, standard, *filtered)


def _linear_fit_dispatch(kws, request):
    filter_params = kws.get('filter_params', False)
    if type(filter_params) not in (bool, np.bool_):
        return (False,)
    _, forwarded = _linear_forwarded_keywords(kws)
    if forwarded is None:
        # An unfamiliar filter leaves the fit-time count known. Keep using the
        # public evaluator at that count and decline an unverified transition.
        return (False,)
    ordinary = all(key == 'dense_output' and type(kws[key]) in (bool, np.bool_) for key in forwarded)
    standard = ordinary and _standard_linear_dispatch(request, forwarded)
    if filter_params and any(key not in ('filter_params', 'n_jobs') for key in kws):
        # Save both the accepted and the discarded keyword bindings by keeping
        # the effective set alongside the estimator's complete fitted options.
        return standard, frozenset(forwarded)
    return (standard,)


def _linear_forwarded_keywords(kws, *, legacy=False):
    if not kws:
        return True, ()
    keys = kws.keys() - {'filter_params', 'n_jobs'}
    if kws.get('filter_params', False):
        from ._prediction_norms import _linear_filter_keywords
        from .kernel_utils import pairwise_kernels
        return _linear_filter_keywords(pairwise_kernels, keys, legacy=legacy)
    return True, keys


def _observed_width(widths):
    # Sklearn selects its branch once, and selects its partition count again
    # on the threaded branch. Stateful backends can return different values.
    if len(widths) == 1 and widths[0] == 1:
        return 1
    if len(widths) == 2 and all(width is not None and width > 0 for width in widths):
        return widths[0] if widths[0] == widths[1] else tuple(widths)
    return None


def _changed_linear_width(expected, actual):
    return ValueError(f'Cannot verify the fitted named linear kernel after the effective job count '
                      f'changed from {expected} to {actual}. Predict with the fitted job count, '
                      'or refit with the intended matrix-level callable kernel.')


def _observed_linear_kernel(estimator, query, kws, *, observation=None, expected=None, fitted_keys=None,
                            restored_keys=None):
    from types import FunctionType
    from . import kernel_utils as ku
    from ._linear_dispatch import (_KernelGlobals, _ReplayWriterGlobals, _replay_target,
                                   bind_observed_selector, observed_selector)
    from ._named_executor import cached_executor_layouts
    from ._prediction_norms import _EXECUTOR_IMPL, _PAIRWISE, _exact_dispatch_layout

    dispatcher = ku.pairwise_kernels
    # The imported wrapper can retain its identity and __wrapped__ while
    # its code changes. Only a currently recognized validation wrapper can
    # be rebound to the call-local selector.
    selector, layout = observed_selector(dispatcher)
    options = ku._named_kernel_options(**kws)
    widths = []
    observe_width = observation is not None or expected is not None
    checked_before_dispatch = False

    def unobserved():
        raise ValueError('Cannot verify the fitted named linear kernel at the fitted job count. '
                         'Refit with the intended matrix-level callable kernel.')

    def unobserved_executor():
        # A replacement can have an arbitrary body. Preserve its original
        # equal-count route only under a separately verifiable stock context.
        request = options.get('n_jobs')
        count = _linear_effective_jobs(request) if _linear_job_lookup_safe(request) else None
        if observation is not None:
            observation['fallback'] = count
        if expected is not None and (count is None or type(expected) is tuple):
            unobserved()
        if expected is not None and count != expected:
            raise _changed_linear_width(expected, count)

    def observed_executor(*args, **kwargs):
        # The selector has performed its actual registry and filter lookups.
        # Read its actual executor, including a rebinding during selection.
        if observation is not None:
            observation['forwarded'] = frozenset(kwargs)
        restored = restored_keys
        if fitted_keys is not None and kwargs.keys() != fitted_keys:
            restored = fitted_keys - kwargs.keys()
            kwargs = {key: value for key, value in kws.items() if key in fitted_keys}
        helper = selector.__globals__[layout[1]]
        replay = fitted_keys is not None or restored_keys is not None
        executor = _replay_target(helper, _EXECUTOR_IMPL) if replay else helper
        serial, threaded, whole = (cached_executor_layouts(executor.__code__)
                                   if executor is not None and executor is _EXECUTOR_IMPL else (None, None, False))
        if observe_width and not checked_before_dispatch and not (whole and executor is helper):
            unobserved_executor()
        if not whole and (not replay or serial is None or threaded is None
                          or args[2] is executor.__globals__.get('euclidean_distances')):
            return helper(*args, **kwargs)

        if observation is not None:
            observation['widths'] = widths

        def observed_count(request):
            count = executor.__globals__['effective_n_jobs'](request)
            # Leave custom integer arithmetic and conversions to sklearn.
            if type(count) is np.ndarray and count.ndim == 0 and count.dtype.kind in 'iu':
                width = int(count.item())
            else:
                width = int(count) if type(count) is int or id(type(count)) in _PLAIN_INTEGER_TYPES else None
            widths.append(width)
            if expected is not None:
                required = expected[len(widths) - 1] if type(expected) is tuple else expected
                if width != required:
                    raise _changed_linear_width(required, width)
            return count

        overrides = {'effective_n_jobs': observed_count} if observe_width else {}
        if restored:
            bindings = _ReplayWriterGlobals(executor, threaded, restored, **overrides)
        elif observe_width:
            bindings = _KernelGlobals(executor.__globals__, executor.__builtins__, **overrides)
        else:
            return helper(*args, **kwargs)
        execute = FunctionType(executor.__code__, bindings, executor.__name__,
                               executor.__defaults__, executor.__closure__)
        return execute(*args, **kwargs)

    bound = (bind_observed_selector(dispatcher, selector, layout[1], observed_executor)
             if layout is not None else None)
    if bound is None:
        if observe_width:
            unobserved_executor()
            checked_before_dispatch = True
        if restored_keys is not None or fitted_keys is not None:
            # Retain the admission check above, then observe the real filter
            # and both width lookups if the selector exposes its executor.
            target = _replay_target(dispatcher, _PAIRWISE)
            selector, layout = observed_selector(target)
            if selector is not None and layout is None:
                layout = _exact_dispatch_layout(selector.__code__, with_filter=True)
            if layout is not None:
                bound = bind_observed_selector(target, selector, layout[1], observed_executor)
        if bound is None and fitted_keys is not None:
            selector_known, live_keys = _linear_forwarded_keywords(kws)
            if not selector_known:
                unobserved()
            if live_keys != fitted_keys:
                options = {key: value for key, value in options.items() if key in fitted_keys or key == 'n_jobs'}
                options['filter_params'] = False
    return (dispatcher if bound is None else bound)(X=estimator._Xfit, Y=query, metric='linear', **options)


def _fixed_linear_prediction_batches(estimator, query):
    """Recognize ordinary numeric slices with an established, fixed inline kernel."""
    from ._aligned_prediction import _standard_warning_output
    from ._linear_dispatch import fixed_inline_batches

    return (type(query) is np.ndarray and query.dtype == np.float64
            and type(estimator._Xfit) is np.ndarray and type(estimator.dual_coef_) is np.ndarray
            and type(estimator.intercept_) is np.ndarray and type(estimator.kernel_) is str
            and (estimator.kernel_kws_ is None or type(estimator.kernel_kws_) is dict and not estimator.kernel_kws_)
            and len(estimator._linear_kernel_context_) == 2 and _linear_estimator_methods_ok(estimator)
            and _standard_warning_output() and fixed_inline_batches(estimator))


def _linear_prediction_kernel(estimator):
    """Choose the fitted named-linear evaluator within the query's job budget."""
    fit_jobs, standard, *filtered = estimator._linear_kernel_context_
    kws = estimator.kernel_kws_ or {}
    request = kws.get('n_jobs')
    if not standard and fit_jobs is not None and _linear_estimator_methods_ok(estimator, allow_subclass=True):
        # Batches are sliced and kernel callbacks run between invocations.
        # Verify the actual resolver inside each selected sklearn executor.
        fitted_keys = filtered[0] if filtered else None
        return lambda query: _observed_linear_kernel(estimator, query, kws, expected=fit_jobs, fitted_keys=fitted_keys)
    safe = _linear_job_lookup_safe(request)
    if fit_jobs is None or not safe or type(fit_jobs) is tuple:
        # A lazy application backend can choose a different width each time
        # it is created. If both paths still use the fitted linear evaluator,
        # leave the first (and each subsequent) real lookup to sklearn.
        if not _linear_estimator_methods_ok(estimator, allow_subclass=True):
            return None
        _, live = _linear_forwarded_keywords(kws, legacy=not filtered)
        forwarded = filtered[0] if filtered else live
        from ._kernel_workers import named_kernel_worker_count, standard_named_executor
        if (standard and forwarded is not None
                and (standard_named_executor() or named_kernel_worker_count(request) == 1)
                and _standard_linear_dispatch(request, forwarded)):
            if not filtered or forwarded == live:
                return None
            return _linear_prediction_replay(estimator, kws, request, forwarded, live)
        if fit_jobs is None:
            raise ValueError('Cannot verify the fitted named linear evaluator after a fit '
                             'with an unobserved worker count. Refit with the intended '
                             'matrix-level callable kernel.')
        if filtered:
            return _linear_prediction_replay(estimator, kws, request, forwarded, live, expected=fit_jobs)
        return lambda query: _observed_linear_kernel(estimator, query, kws, expected=fit_jobs)
    jobs = _linear_effective_jobs(request)
    # Two-field fitted states predate saved bindings. Keep their narrower
    # filtering qualification when a different worker count is requested.
    _, live = (_linear_forwarded_keywords(kws, legacy=not filtered)
               if standard or filtered else (False, None))
    forwarded = filtered[0] if filtered else live
    replay_filter = bool(filtered and forwarded != live)
    ordinary = standard and forwarded is not None and _standard_linear_dispatch(request, forwarded)
    if ordinary and not replay_filter:
        return None
    if not _linear_estimator_methods_ok(estimator, allow_subclass=True):
        return None
    if jobs == fit_jobs:
        if ordinary:
            return _linear_prediction_replay(estimator, kws, request, forwarded, live)
        # The fitted count is still available, but a replacement evaluator
        # or filter can select another backend during this very call.
        keys = filtered[0] if filtered else None
        return lambda query: _observed_linear_kernel(estimator, query, kws, expected=fit_jobs, fitted_keys=keys)
    if not ordinary:
        if (standard and forwarded is not None and fit_jobs < jobs
                and _standard_linear_dispatch(fit_jobs, forwarded)):
            request = fit_jobs
        elif standard and replay_filter and jobs > 1 and _standard_linear_dispatch(1, forwarded):
            request = 1
        else:
            raise _changed_linear_width(fit_jobs, jobs)

    return _linear_prediction_replay(estimator, kws, request, forwarded if replay_filter else None, live)


def _linear_prediction_replay(estimator, kws, request, forwarded, live, *, expected=None):
    from .kernel_utils import _named_kernel_options, pairwise_kernels
    if forwarded is not None:
        # Python passes **kwargs in insertion order, including to a custom kernel.
        options = {key: value for key, value in kws.items() if key in forwarded}
        options.update(filter_params=False, n_jobs=request)
        restored = forwarded if live is None else forwarded - live
        if restored or expected is not None:
            return lambda query: _observed_linear_kernel(estimator, query, options, expected=expected,
                                                         restored_keys=restored)
    else:
        options = dict(kws, n_jobs=request)
    def compute(query):
        return pairwise_kernels(X=estimator._Xfit, Y=query,
                                metric='linear', **_named_kernel_options(**options))

    return compute


def _standard_linear_cache_jobs(estimator):
    if (_linear_construction_route(estimator) == 'standard'
            and _bound_to(estimator.cv_init, estimator, _ORIGINAL_CV_INIT)
            and _bound_to(estimator._set_K_eig, estimator, _ORIGINAL_SET_K_EIG)):
        # Parallel sklearn construction partitions the matrix into different
        # products. Even a standard dispatch can round those blocks differently.
        from sklearn.metrics import pairwise
        from ._named_executor import _effective_jobs
        jobs = _effective_jobs(vars(pairwise))
        if jobs > 0:
            return jobs
    return None


def _linear_cache_needs_comparison(estimator):
    prepared_jobs = getattr(estimator, '_cv_linear_jobs', None)
    return (_is_named_linear(estimator)
            and (prepared_jobs is None or prepared_jobs != _standard_linear_cache_jobs(estimator)))


def _is_named_linear(estimator):
    return (isinstance(estimator.kernel, str) and not callable(estimator.kernel)
            and estimator.kernel == 'linear')


def _matches_linear_gram(X, K):
    """Check this training operator only; prediction retains its own evaluator."""
    # Changing the GEMM shape can change rounding. Reconstruct the complete
    # dense self-product once, then compare every entry in bounded blocks.
    rows = max(1, (1024 * 1024) // len(X))
    with np.errstate(all='ignore'):
        standard = X @ X.T
    for start in range(0, len(X), rows):
        block = slice(start, start + rows)
        if not np.array_equal(K[block], standard[block]):
            return False
    return True


def _direct_prediction_kernel(estimator):
    """Use call-local basis validation only for unchanged built-in direct hooks."""
    from .kernel_utils import (_ORIGINAL_COMPUTE_KERNEL,
                               _ORIGINAL_KERNEL_DECISION_PRODUCT,
                               _ORIGINAL_DECISION_FUNCTION)
    if (type(estimator) is not _ORIGINAL_KERNGDWD_TYPE or
            getattr(estimator, 'kernel_', estimator.kernel) != 'rbf' or
            getattr(estimator, 'kernel_computation_', None) != 'direct_v1' or
            getattr(estimator._compute_kernel, '__func__', None)
                is not _ORIGINAL_COMPUTE_KERNEL or
            getattr(estimator._compute_training_kernel, '__func__', None)
                is not _ORIGINAL_TRAINING_KERNEL or
            getattr(estimator._known_psd_kernel, '__func__', None)
                is not _ORIGINAL_KNOWN_PSD_KERNEL or
            getattr(estimator._kernel_decision_product, '__func__', None)
                is not _ORIGINAL_KERNEL_DECISION_PRODUCT or
            getattr(estimator.decision_function, '__func__', None)
                is not _ORIGINAL_DECISION_FUNCTION):
        return None
    from ._direct_rbf import _prediction_basis_kernel
    basis_kernel = _prediction_basis_kernel(estimator._Xfit)
    if basis_kernel is None:
        return None

    def compute(query):
        gamma = (getattr(estimator, 'kernel_kws_', estimator.kernel_kws) or {}).get('gamma')
        if isinstance(gamma, bool):
            gamma = float(gamma)
        return basis_kernel(query, gamma=gamma)

    return compute


class KernGDWDCV(KernelClfMixin, BaseEstimator):
    """
    Fit kernel generalized DWD with cross-validation.
    Reuses fold-specific kernels and, when needed, validated eigenpairs across
    compatible candidates. The search loop is serial; runtime depends on the
    grid and problem size.

    Parameters
    ----------
    lambd_vals: sequence of floats
        The lambda values to cross-validate over.

    q_vals: sequence of floats
        The q-values to cross validate over.

    kernel: str, callable
        The kernel to use.

    kernel_kws_vals: list of dicts
        The kernel parameters to validate over.

    prediction_jobs : {1, 2}, default=1
        Passed to each candidate and the final estimator. Predictions after
        fitting use the wrapper's current setting or the per-call override.

    rbf_computation : {'standard', 'direct'}, default='standard'
        Forwarded to every candidate and the final refit. Direct requires named
        RBF in Schur mode with gamma-only kernel keywords; see KernGDWD for
        numerical compatibility and cost limits. Standard uses the same
        guarded Gaussian construction as KernGDWD.

    affine_computation : {'standard', 'joint'}, default='joint'
        Forwarded to every candidate and the final refit. Joint is the default
        and uses the full affine decision evaluation described by KernGDWD.
        It can change CV scores and the chosen candidate.

    exact_recovery : {'standard', 'extended'}, default='standard'
        Forwarded to every candidate and the final refit. Extended requires
        Schur mode and increases the bounded exact recovery capacity described
        by KernGDWD; it does not weaken numerical acceptance checks.

    linear_action : {'factor', 'inverse'}, default='factor'
        Forwarded to every candidate and final refit; each solve owns its
        workspace. See KernGDWD for route, recovery and setup-memory limits.

    cv:
        Cross-validation splitter or fold count, interpreted by
        sklearn.model_selection.check_cv.

    scoring:
        Scorer name or callable accepted by sklearn.metrics.check_scoring.
        Must return a finite real scalar.

    acceleration : {'auto', None, 'restart'}, default='auto'
        Forwarded unchanged to every candidate and the final KernGDWD refit.
        The option changes finite-iteration behavior. Use None to retain
        ordinary MM. Auto selects restart only for optimized Schur MM.

    residual_check_order : {'auto', 'refinement_first', 'adaptive'}, default='auto'
        Forwarded to every candidate and the final refit. Adaptive ordering is
        restricted to optimized Cholesky MM, including restart acceleration,
        and may change
        finite-iteration results; see KernGDWD.

    """
    # Missing requested settings use current constructor defaults.
    # Existing prediction delegates to the fitted best estimator.
    rbf_computation = 'standard'
    residual_check_order = 'auto'
    affine_computation = 'joint'
    exact_recovery = 'standard'
    linear_action = 'factor'
    acceleration = 'auto'

    _prediction_input_dtype = np.float64

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        # Advertise end-to-end sparse training support, not query-only support.
        # Precomputed Gram inputs and chi-squared kernels require dense data.
        # Matrix callables receive validated CSR features; the caller owns
        # callback support for that input and must return a valid dense Gram.
        tags.input_tags.sparse = (
            callable(self.kernel)
            or (isinstance(self.kernel, str)
                and self.kernel in ('linear', 'poly', 'polynomial', 'rbf',
                                    'laplacian', 'sigmoid', 'cosine')))
        return tags

    def __init__(self,
                 lambd_vals=tuple(np.logspace(-2, 2, 10)),
                 q_vals=tuple(np.logspace(-2, 2, 5)),
                 kernel='linear',
                 kernel_kws_vals=None,
                 cv=5, scoring='accuracy', max_iter=100, obj_tol=1e-5,
                 random_state=None, *, backend='auto',
                 stopping='objective', initialization='zero', tol=1e-6,
                 patience=3, min_delta=0., check_interval=1, callback=None,
                 prediction_batch_size=None, acceleration='auto',
                 residual_check_order='auto', rbf_computation='standard',
                 affine_computation='joint', exact_recovery='standard', linear_action='factor',
                 prediction_jobs=1):

        self.lambd_vals = lambd_vals
        self.acceleration = acceleration
        self.residual_check_order = residual_check_order
        self.rbf_computation = rbf_computation
        self.affine_computation = affine_computation
        self.exact_recovery = exact_recovery
        self.linear_action = linear_action
        self.q_vals = q_vals
        self.kernel = kernel
        self.kernel_kws_vals = kernel_kws_vals

        self.cv = cv
        self.scoring = scoring
        self.max_iter = max_iter
        self.obj_tol = obj_tol
        self.random_state = random_state
        self.backend = backend
        self.stopping = stopping
        self.initialization = initialization
        self.tol = tol
        self.patience = patience
        self.min_delta = min_delta
        self.check_interval = check_interval
        self.callback = callback
        self.prediction_batch_size = prediction_batch_size
        self.prediction_jobs = prediction_jobs

    def set_params(self, **params):
        """Validate parameter names before delegating supported updates."""
        # Reject unknown top-level parameter names before applying any updates.
        if params:
            _validate_dwd_candidate_parameters(self, (params,))
        return super().set_params(**params)

    @fit_with_cleanup
    def fit(self, X, y):
        """Fit the model according to the given training data.

        Parameters
        ----------
        X : {array-like, sparse matrix}, shape = [n_samples, n_features]
            Training vector, where n_samples in the number of samples and
            n_features is the number of features.

        y : array-like, shape = [n_samples]
            Target vector relative to X

        Returns
        -------
        self : object
        """
        _validate_rbf_computation(self)
        _validate_affine_computation(self)
        _validate_exact_recovery(self)
        _validate_prediction_jobs(self.prediction_jobs)
        validate_linear_action(self.linear_action, backend=self.backend)
        _validate_residual_check_order(self)
        if self.stopping == 'validation':
            raise ValueError('KernGDWDCV does not create monitoring splits. Use a plain '
                             'KernGDWD with explicit validation_data inside an explicitly '
                             'constructed training/monitoring/CV procedure.')
        _validate_feature_schema(self, X, reset=True)
        X = promote_sparse_features(X, force_float64=True)
        X, y = check_real_X_y(X, y, accept_sparse='csr',
                         dtype='numeric')

        self.classes_ = _sorted_class_labels(y)
        classes = self.classes_
        class_count = len(classes)
        if class_count != 2:
            raise _binary_class_error('KernGDWDCV', classes, class_count)
        self.n_features_in_ = X.shape[1]

        # run cross validation
        params = {'q': self.q_vals, 'lambd': self.lambd_vals,
                  'kernel_kws': {} if self.kernel_kws_vals is None else self.kernel_kws_vals}

        best_params, best_score, best_clf, agg_results, all_cv_results = \
            run_cv(clf=KernGDWD(kernel=self.kernel, max_iter=self.max_iter,
                               obj_tol=self.obj_tol, random_state=self.random_state,
                               backend=self.backend,
                               stopping=self.stopping, initialization=self.initialization,
                               tol=self.tol, patience=self.patience, min_delta=self.min_delta,
                               check_interval=self.check_interval, callback=self.callback,
                               prediction_batch_size=self.prediction_batch_size,
                               prediction_jobs=self.prediction_jobs,
                               acceleration=self.acceleration,
                               residual_check_order=self.residual_check_order,
                               rbf_computation=self.rbf_computation,
                               affine_computation=self.affine_computation,
                               exact_recovery=self.exact_recovery, linear_action=self.linear_action),
                   X=X, y=y,
                   params=params,
                   scoring=self.scoring,
                   cv=self.cv,
                   refit_best=True)

        self.best_estimator_ = best_clf
        if hasattr(self, 'feature_names_in_'):
            best_clf.feature_names_in_ = self.feature_names_in_.copy()

        self.best_params_ = best_params
        self.best_score_ = best_score
        self.agg_cv_results_ = agg_results
        self.all_cv_results_ = all_cv_results

        self._Xfit = self.best_estimator_._Xfit
        self.intercept_ = self.best_estimator_.intercept_
        self.dual_coef_ = self.best_estimator_.dual_coef_
        self.prediction_precision_ = getattr(self.best_estimator_, 'prediction_precision_', 'ordinary')
        self.affine_computation_ = getattr(self.best_estimator_, 'affine_computation_', 'standard')
        self.exact_recovery_ = getattr(self.best_estimator_, 'exact_recovery_', 'standard')
        self.requested_residual_check_order_ = self.best_estimator_.requested_residual_check_order_
        self.residual_check_order_ = self.best_estimator_.residual_check_order_
        self.requested_linear_action_ = self.best_estimator_.requested_linear_action_
        self.linear_action_ = self.best_estimator_.linear_action_
        self.requested_acceleration_ = self.best_estimator_.requested_acceleration_
        self.acceleration_ = self.best_estimator_.acceleration_

        return self

    def decision_function(self, X, *, prediction_batch_size=_PREDICTION_BATCH_DEFAULT,
                          prediction_jobs=_PREDICTION_JOBS_DEFAULT):
        """Score with the wrapper's current batch and worker limits, or per-call overrides."""
        from sklearn.utils.validation import check_is_fitted
        check_is_fitted(self, 'best_estimator_')
        batch_size = (getattr(self, 'prediction_batch_size', None)
                      if prediction_batch_size is _PREDICTION_BATCH_DEFAULT
                      else prediction_batch_size)
        jobs = self.prediction_jobs if prediction_jobs is _PREDICTION_JOBS_DEFAULT else prediction_jobs
        winner = self.best_estimator_
        score = winner.decision_function
        if (type(score) is not MethodType or score.__self__ is not winner
                or score.__func__ is not _ORIGINAL_DECISION_FUNCTION):
            from .prediction import single_worker_prediction
            _validate_prediction_jobs(jobs)
            _validate_feature_schema(self, X)
            with single_worker_prediction():
                return score(X, prediction_batch_size=batch_size)
        # A separately refitted winner may now enforce different columns.
        # A stock winner with the same schema checks the original input once.
        names = getattr(self, 'feature_names_in_', None)
        winner_names = getattr(winner, 'feature_names_in_', None)
        if names is not winner_names and not np.array_equal(names, winner_names):
            _validate_feature_schema(self, X)
        return score(X, prediction_batch_size=batch_size, prediction_jobs=jobs)


_ORIGINAL_CV_DECISION_FUNCTION = KernGDWDCV.decision_function


def solve_gen_kern_dwd(K, y, lambd, q=1,
                       alpha_init=None, offset_init=None, *,
                       obj_tol=1e-5, max_iter=100,
                       K_eig=None, random_state=None,
                       acceleration='auto', linear_action='factor'):

    """
    Solves the kernel gDWD problem using the MM algorithm derived in Wang and Zou (2018).

    Parameters
    ----------
    K: array-like, (n_samples, n_samples)
        The kernel.

    y: array-like, (n_samples, )
        The vector of binary class labels.

    lambd : float
        Coefficient of alpha.T @ K @ alpha in mean(V_q(y * f)) plus the
        squared-norm penalty. Must be positive. The intercept is unregularized.

    q : float, default=1.0
        Positive generalized DWD loss exponent. q=1 gives standard DWD.

    alpha_init, offset_init:
        Initial values to start the optimization algorithm from.

    obj_tol: float
        Stopping condition for difference between successive objective
        functions.

    max_iter: int
        Maximum number of iterations to perform.

    K_eig: None or (U, D)
        Optional precomputed eigendecomposition of this exact K. Supplied
        pairs are validated against K for finite values, vector norms,
        orthogonality and eigen-equation consistency. Large matrices use
        bounded numerical probes rather than a full cubic reconstruction;
        these checks are numerical screening, not a formal certificate.
        Invalid supplied pairs are rejected without silently recomputing them.

    acceleration : {'auto', None, 'restart'}, keyword-only, default='auto'
        Auto selects score-space restart for corrected Schur MM.
        Explicit None retains ordinary MM. The objective,
        numerical checks and absolute objective-change stopping rule are
        unchanged; the finite sequence and returned state can change.
    """

    # Remaining controls are keyword-only after the removed selector's slot;
    # obsolete positional calls must fail rather than silently bind differently.
    effective_acceleration = resolve_acceleration(acceleration)
    validate_linear_action(linear_action, K_eig=K_eig)
    # argument checking and formatting
    for name, value in (('lambd', lambd), ('q', q), ('obj_tol', obj_tol)):
        require_real(value, name)
    if not np.isfinite(lambd) or lambd < 0:
        raise ValueError("Penalty term must be positive; got (lambd=%r)"
                         % lambd)

    if not np.isfinite(q) or q <= 0:
        raise ValueError("Weight term must be positive; got (q=%r)" % q)
    if not isinstance(max_iter, (int, np.integer)) or max_iter < 0:
        raise ValueError('max_iter must be a nonnegative integer.')
    if not np.isfinite(obj_tol) or obj_tol < 0:
        raise ValueError('obj_tol must be finite and nonnegative.')
    if lambd <= 0:
        raise ValueError("Kernel DWD requires lambd > 0.")

    K, y = check_real_X_y(K, y, accept_sparse=False,
                     dtype=np.float64)

    if K.shape[0] != K.shape[1]:
        raise ValueError('K must be square.')
    # Block the symmetry check to avoid another large N-by-N temporary.
    for first in range(0, len(K), 128):
        if not np.allclose(K[first:first+128], K[:, first:first+128].T,
                           rtol=1e-10, atol=1e-12):
            raise ValueError('K must be symmetric.')

    # convert y to +/- 1
    y = pm1(y)  # convert y to  y +/- 1

    from dwd._kernel_solver import solve_kernel
    result = solve_kernel(K, y, lambd, q=q, K_eig=K_eig,
                          alpha_init=alpha_init, offset_init=offset_init,
                          max_iter=max_iter, obj_tol=obj_tol,
                          implementation='optimized',
                          acceleration=effective_acceleration, linear_action=linear_action)
    return result['alpha'], result['offset'], result['objective_history'].tolist(), result['C']



def get_K_eig(K):
    """
    Computes the eigendecomposition of K.

    Parameters
    ----------
    K: (n_samples, n_samples)
        Kernel matrix.

    Output
    ------
    U, Lam

    U: (n_samples, n_samples)
        Eigenvectors of K, stored as columns.

    Lam: (n_samples, )
        Eigenvalues of K in descending order, matching the columns of U.
    """

    Lam, U = validated_eigh(K, drivers=('evd', 'evr', 'evx'))
    Lam = Lam[::-1]  # sort evals in descending order
    # A reversed-column view has negative strides. BLAS would copy that entire
    # O(n^2) array at every matrix-vector product; materialize it once here.
    U = np.asfortranarray(U[:, ::-1])

    return U, Lam


def get_step_implicit_P(K, y, q, lambd, alpha, offset, U, Lam, pi, v, g,
                        ULP=None, K_alpha=None):
    """
    Computes the step size for one step of the MM algorithm.
    See Wang and Zou, 2017 for details.
    """
    n_samples = K.shape[0]

    if K_alpha is None:
        K_alpha = K.dot(alpha)
    z = y * V_grad(y * (K_alpha + offset), q=q) / n_samples

    alice = z + 2 * lambd * alpha

    # K v = 1 - shift*v. Cancel shift analytically in the intercept
    # numerator/denominator to avoid subtracting near-equals at tiny lambda.
    factor = n_samples * q / ((q + 1) ** 2)
    shift = 2 * lambd * factor
    h = (v.dot(z) - (1.0 / factor) * (1.0 - shift * v).dot(alpha)) / v.sum()
    if ULP is None:
        ULP = np.multiply(U, 1.0 / (Lam + shift))
    offset_step = factor * h
    alpha_step = factor * ULP.dot(U.T.dot(alice)) - v * offset_step
    return alpha_step, offset_step



def get_step_explicit_P(K, y, q, lambd, alpha, offset, P_inv):
    """
    Computes the step size for one step of the MM algorithm.
    See Wang and Zou, 2017 for details.
    """
    n_samples = K.shape[0]

    z = y * V_grad(y * (K.dot(alpha) + offset), q=q) / n_samples

    gamma = K.dot(z) + 2 * lambd * K.dot(alpha)
    gamma = np.insert(gamma, 0, z.sum())

    step = (n_samples * q / (q + 1) ** 2) * P_inv @ gamma

    offset_step = step[0]
    alpha_step = step[1:]

    return alpha_step, offset_step


def kern_dwd_obj(K, y, q, lambd, alpha, offset, K_alpha=None):
    """
    Objective function for kernel DWD.
    """
    if K_alpha is None:
        K_alpha = K.dot(alpha)
    return _objective_mean(V(y * (K_alpha + offset), q=q),
                           lambd * alpha.T.dot(K_alpha), inside=True)


def c_from_lambd(K, lambd, q, alpha, K_alpha=None):
    """
    Return the descriptive SOCP C conversion, evaluated in log space.

    It can be zero for a zero fitted norm or infinity when the conversion is
    outside floating-point range. Neither changes the supplied lambd or fit.
    """
    if K_alpha is None:
        K_alpha = K.dot(alpha)
    if not np.isfinite(q) or q <= 0:
        raise ValueError('q must be finite and positive.')
    norm_squared = float(alpha.T.dot(K_alpha))
    if not np.isfinite(norm_squared) or norm_squared < 0:
        raise FloatingPointError('Kernel DWD has a nonfinite or negative fitted RKHS norm squared.')
    if norm_squared == 0:
        return 0.
    with np.errstate(over='ignore', under='ignore'):
        log_c = (np.log1p(q) + q * np.log1p(1. / q)
                 + .5 * (q + 1.) * np.log(norm_squared))
        return float(np.exp(log_c))
