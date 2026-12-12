import numpy as np
import warnings
from inspect import getattr_static
from operator import index
from types import MethodType
from joblib import parallel as _joblib_parallel
from scipy.sparse import csr_array, csr_matrix, issparse
from sklearn.metrics import pairwise as _sklearn_pairwise
from sklearn.metrics.pairwise import pairwise_kernels

from sklearn.utils.extmath import safe_sparse_dot
from dwd._validation import (_FeatureClassifierMixin, _PLAIN_INTEGER_TYPES,
                             _feature_count_error, _validate_feature_schema)
from sklearn.utils.validation import FLOAT_DTYPES, check_is_fitted
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils import check_array
from dwd._fit_state import fit_with_cleanup
from dwd._kernel_axes import check_kernel_axes, fitted_kernel_axes
from dwd._guarded_rbf import OWNED_MODES
from dwd._sparse_features import (canonical_sparse_features, promote_sparse_features,
                                  checked_prediction_basis, promote_cosine_query,
                                  promote_kernel_query, prepare_laplacian_features)

_PREDICTION_BATCH_DEFAULT = object()
_PREDICTION_JOBS_DEFAULT = object()


class _DelegatedPredictionJobs(int):
    """A two-worker limit identifying one outer prediction scope."""


_GETERR, _GETERRCALL, _ERRSTATE = np.geterr, np.geterrcall, np.errstate
_IMPORTED_PAIRWISE_KERNELS = pairwise_kernels
_IMPORTED_KERNEL_PRODUCT = safe_sparse_dot
_IMPORTED_JOB_COUNT = _joblib_parallel.effective_n_jobs
_JOB_COUNTS = {cls: getattr_static(cls, 'effective_n_jobs') for cls in
               (_joblib_parallel.SequentialBackend, _joblib_parallel.ThreadingBackend,
                _joblib_parallel.LokyBackend, _joblib_parallel.MultiprocessingBackend)}
_GUARDED_RBF_V2 = ('guarded_sklearn_rel_v2', 'guarded_norm_sum_rel_v2')
_GUARDED_RBF_MODES = ('guarded_sklearn_rel_v1', 'guarded_norm_sum_rel_v1') + _GUARDED_RBF_V2
_GUARDED_NORM_SUM_MODES = ('guarded_norm_sum_rel_v1', 'guarded_norm_sum_rel_v2')


def _prediction_batch_width(size, integer_types=(int, np.integer)):
    """Validate the same integer step that Python uses to partition the rows."""
    if size is None:
        return None
    error = 'prediction_batch_size must be a positive integer or None.'
    if isinstance(size, (bool, np.bool_)) or not isinstance(size, integer_types):
        raise ValueError(error)
    try:
        width = index(size)
    except TypeError as exc:
        raise ValueError(error) from exc
    if width <= 0:
        raise ValueError(error)
    return width


def _validate_prediction_jobs(jobs):
    if (isinstance(jobs, (bool, np.bool_)) or not isinstance(jobs, (int, np.integer))
            or (isinstance(jobs, np.integer) and jobs.dtype.kind not in 'iu')
            or jobs not in (1, 2)):
        raise ValueError('prediction_jobs must be the integer 1 or 2.')
    return int(jobs)


def _stock_job_backend(backend):
    kind = type(backend)
    return (kind in _JOB_COUNTS and kind is getattr(_joblib_parallel, kind.__name__, None)
            and getattr(kind, 'effective_n_jobs', None) is _JOB_COUNTS[kind]
            and 'effective_n_jobs' not in vars(backend))


def _stock_job_count(request, inherited, backend=None):
    count = inherited if request is None else request
    if isinstance(count, np.integer) and id(type(count)) in _PLAIN_INTEGER_TYPES:
        count = request = int(count)
    if backend is not None and type(count) is int and count < 0:
        from ._kernel_workers import named_relative_width
        width = named_relative_width(backend, count)
        if width is not None:
            return width
    return request


def _kernel_job_request(request, *, resolve_relative=True):
    """Normalize stock integer row indices and bound relative kernel widths."""
    if (pairwise_kernels is not _IMPORTED_PAIRWISE_KERNELS or
            (request is not None and not isinstance(request, np.integer)
             and not (resolve_relative and type(request) is int and request < 0))):
        return request
    if (getattr(_sklearn_pairwise, 'effective_n_jobs', None) is not _IMPORTED_JOB_COUNT
            or _joblib_parallel.effective_n_jobs is not _IMPORTED_JOB_COUNT):
        return request
    if request is None:
        # Leave ordinary omitted widths to sklearn. Only a relative request
        # or a NumPy integer in the enclosing context needs normalization.
        config = getattr(getattr(_joblib_parallel, '_backend', None), 'config', None)
        if config is None:
            return None
        if type(config) is dict:
            inherited = config.get('n_jobs')
            if not (isinstance(inherited, np.integer) or type(inherited) is int and inherited < 0):
                return None
    from ._kernel_workers import safe_backend_lookup
    if not safe_backend_lookup():
        return request
    backend, inherited = _joblib_parallel.get_active_backend()
    if not _stock_job_backend(backend):
        return request
    return _stock_job_count(request, inherited, backend if resolve_relative else None)


def _named_kernel_options(**options):
    # Expand the user's mapping once using Python's ordinary keyword protocol.
    request = options.get('n_jobs')
    count = _kernel_job_request(request)
    if count is not request:
        options['n_jobs'] = count
    return options


def _string_features(estimator, X, kernel):
    # Some NumPy versions reject isdtype(StringDType(), ...) in sklearn's
    # initial finite check. A plain array retains its strings for kernel
    # evaluators. Centered fit and scoring check the converted binary64
    # values. Subclasses can trigger earlier conversion by reporting a
    # different dtype, so they must retain sklearn's original finite check.
    if type(X) is not np.ndarray or X.dtype.kind != 'T':
        return False
    from .kern_md import KernMD
    return (isinstance(estimator, KernMD)
            and (callable(kernel) or (type(kernel) in (str, np.str_) and kernel != 'precomputed')))


def _centered_query_scorer(plane, X, exact_sparse):
    from ._linear_kernmd import check_arithmetic, check_finite_values
    check_arithmetic()
    if exact_sparse:
        from ._kernmd_sparse import score_sparse_terms
        def score(rows, basis):
            return score_sparse_terms(plane, basis, rows)
    elif X.dtype.kind in 'biuf':
        check_finite_values(X.data if issparse(X) else X)
        return canonical_sparse_features(X), plane.score
    elif X.dtype.kind in 'Mm':
        # Every temporal tick, including NaT, has a finite binary64 count.
        def score(rows, basis):
            return plane.score(rows.astype(np.float64), basis)
    else:
        # Named pairwise kernels convert other accepted coordinates, including
        # numeric strings, to binary64. Validate before constant scoring.
        def score(rows, basis):
            working = check_array(rows, dtype=np.float64)
            check_finite_values(working)
            return plane.score(working, basis)
    return X, score


def _ambiguous_rbf_error():
    return ValueError(
        "Cannot verify the active scikit-learn evaluator for the named RBF kernel. "
        "Refit with rbf_computation='direct' for Gaussian distances, or pass the "
        "intended evaluator as a matrix-level callable kernel."
    )


def _warn_unguarded_rbf():
    warnings.warn(
        "An unrecognized RBF implementation is active. DWD is using its kernel "
        "values without cancellation repair. Large common feature offsets can "
        "change predictions. For the Gaussian kernel with direct distances, "
        "refit with rbf_computation='direct'.",
        RuntimeWarning, stacklevel=2,
    )


def _fitted_guarded_rbf(policy, basis, query, **kwargs):
    """Replay the recorded arithmetic for either scalar or batched prediction."""
    from ._guarded_rbf import guarded_rbf
    if policy in OWNED_MODES:
        return guarded_rbf(basis, query, mode=policy, preserve_errors=True, **kwargs)
    mode = 'norm_sum' if policy in _GUARDED_NORM_SUM_MODES else 'sklearn'
    if mode == 'sklearn':
        from ._prediction_norms import sklearn_distance_dot_ok
        if not sklearn_distance_dot_ok():
            raise _ambiguous_rbf_error()
    if policy in _GUARDED_RBF_V2:
        kwargs['preserve_errors'] = True
    return guarded_rbf(basis, query, mode=mode, **kwargs)


class KernelClfMixin(_FeatureClassifierMixin):
    """
    Mixin for kernel classifiers.
    """
    # Current estimator capability, independent of constructor configuration.
    # KernMD retains numeric input; corrected DWD overrides this with float64.
    _prediction_input_dtype = 'numeric'
    # Fitted before the constructor option was introduced.
    prediction_jobs = 1

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.classifier_tags.multi_class = False
        tags.input_tags.pairwise = getattr(self, 'kernel', None) == 'precomputed'
        return tags

    def fit(self, X, y):
        """Subclasses must implement fitting and establish their fitted state."""
        raise NotImplementedError

    def _compute_kernel(self, X):
        """

        Parameters
        ----------
        X: array-like, shape (n_samples_test, n_features)
            A matrix of new data

        Returns
        -------
        K: array-like, shape (n_samples_train, n_samples_test)
        """

        # Older serialized models and other users of this mixin may not have
        # a fitted kernel specification. KernGDWD records one during fitting.
        kernel = getattr(self, 'kernel_', self.kernel)
        kernel_kws = getattr(self, 'kernel_kws_', self.kernel_kws)
        if kernel == 'precomputed':
            # Public sklearn convention: queries by training observations.
            # Internally this mixin multiplies K.T by training coefficients.
            X = check_array(X, dtype='numeric', accept_sparse='csr')
            if X.shape[1] != self._Xfit.shape[0]:
                raise ValueError('A precomputed query kernel must have one column per training observation.')
            return X.T

        elif callable(kernel):
            # Matrix-level callable(X_train, X_query, **kernel_kws), matching
            # KernGDWD's documented callback contract.
            K = kernel(self._Xfit, X, **(kernel_kws or {}))
            K = check_array(K, dtype='numeric', accept_sparse='csr')
            if K.shape != (self._Xfit.shape[0], X.shape[0]):
                raise ValueError('A callable kernel must return training-by-query values.')
            return K

        elif isinstance(kernel, str):
            if (kernel == 'rbf' and
                    getattr(self, 'kernel_computation_', None) == 'direct_v1'):
                from ._direct_rbf import accurate_rbf
                gamma = (kernel_kws or {}).get('gamma')
                if isinstance(gamma, bool):
                    gamma = float(gamma)
                return accurate_rbf(self._Xfit, X,
                                    gamma=gamma)
            basis = self._Xfit
            if kernel == 'rbf':
                # Corrected fits own canonical features. Older norm/dot fits
                # with duplicate coordinates may encode an incorrect Gram;
                # normalizing their basis cannot repair fitted coefficients.
                if getattr(self, 'kernel_computation_', None) in (None, 'sklearn', 'norm_sum'):
                    basis = checked_prediction_basis(basis)
                else:
                    basis = canonical_sparse_features(basis)
                X = basis if X is self._Xfit else canonical_sparse_features(X)
            elif kernel == 'cosine':
                # Historical duplicate bases can encode an incorrect cosine
                # Gram matrix; query normalization cannot repair that fit.
                basis = checked_prediction_basis(basis, kernel_name='cosine')
                X = (basis if X is self._Xfit else
                     canonical_sparse_features(promote_cosine_query(X, basis)))
            elif kernel == 'laplacian':
                # sklearn's sparse Manhattan distance canonicalizes CSR in
                # place. Protect both operands while retaining its arithmetic.
                basis = prepare_laplacian_features(basis)
                X = (basis if X is self._Xfit else
                     prepare_laplacian_features(X))
            mode = getattr(self, 'kernel_computation_', None)
            if kernel == 'rbf' and mode in OWNED_MODES:
                return _fitted_guarded_rbf(mode, basis, X,
                                           gamma=(kernel_kws or {}).get('gamma'),
                                           self_kernel=X is basis)
            if kernel == 'rbf' and mode in _GUARDED_RBF_MODES:
                from ._prediction_norms import (guarded_imports_ok, norm_sum_kernel_sources_ok,
                                                sklearn_kernel_sources_ok)
                sources_ok = (norm_sum_kernel_sources_ok if mode in _GUARDED_NORM_SUM_MODES
                              else sklearn_kernel_sources_ok)
                if not guarded_imports_ok(mode):
                    raise _ambiguous_rbf_error()
                if sources_ok():
                    return _fitted_guarded_rbf(mode, basis, X,
                                              gamma=(kernel_kws or {}).get('gamma'),
                                              self_kernel=X is basis)
                if mode not in _GUARDED_NORM_SUM_MODES:
                    from ._prediction_norms import sklearn_replay_dependencies_ok
                    if not sklearn_replay_dependencies_ok():
                        raise _ambiguous_rbf_error()
                _warn_unguarded_rbf()
            if kernel == 'rbf' and (mode == 'norm_sum' or mode in _GUARDED_NORM_SUM_MODES):
                from ._rbf import norm_sum_rbf
                return norm_sum_rbf(
                    basis, X, gamma=(kernel_kws or {}).get('gamma'),
                    self_kernel=X is basis)
            return pairwise_kernels(X=basis,
                                    Y=X,
                                    metric=kernel,
                                    **_named_kernel_options(**(kernel_kws or {})))
        raise ValueError('kernel must be a named kernel, matrix callable, or precomputed.')

    def decision_function(self, X, *, prediction_batch_size=_PREDICTION_BATCH_DEFAULT,
                          prediction_jobs=_PREDICTION_JOBS_DEFAULT):
        """Predict confidence scores for samples.
        Return the functional decision value K(query, training) @ alpha + b.
        It is not divided by the RKHS norm to obtain a geometric distance.
        Parameters
        ----------
        X : array_like or sparse matrix, shape (n_samples, n_features)
            Samples.
        prediction_batch_size : positive int or None, optional
            Override the query batch limit for this call without changing the
            estimator. Omission uses its current setting; None disables batching.
        prediction_jobs : {1, 2}, optional
            Override the worker limit for this call. Two workers can score
            separate original batches of eligible dense Gaussian queries.
        Returns
        -------
        array, shape=(n_samples,) if n_classes == 2 else (n_samples, n_classes)
            Confidence scores per (sample, class) combination. In the binary
            case, confidence score for self.classes_[1] where >0 means this
            class would be predicted.
        """

        check_is_fitted(self, ['dual_coef_', 'intercept_', 'classes_', '_Xfit'])
        # Pair workers receive exact, unnamed arrays. This path needs no
        # metadata validator when training was also positional.
        if type(X) is not np.ndarray or getattr(self, 'feature_names_in_', None) is not None:
            _validate_feature_schema(self, X)
        original_X = X
        kernel = getattr(self, 'kernel_', self.kernel)
        plane = self._mean_prediction_plane() if hasattr(self, '_mean_difference') else None
        exact_query = None
        if plane is not None and issparse(X):
            from ._kernmd_sparse import exact_sparse_query
            exact_query = exact_sparse_query(X)
        if exact_query is None:
            if kernel == 'cosine':
                X = promote_cosine_query(X, self._Xfit)
            elif isinstance(kernel, str) and not callable(kernel) and kernel != 'precomputed':
                X = promote_kernel_query(X, self._Xfit)
            dtype = self._prediction_input_dtype
            X = promote_sparse_features(X, force_float64=dtype == np.float64)
            strings = dtype == 'numeric' and _string_features(self, X, kernel)
            X = check_array(X, dtype=dtype, accept_sparse='csr', ensure_all_finite=not strings)
        else:
            X = exact_query
        if getattr(self, 'kernel_', self.kernel) != 'precomputed':
            observed = X.shape[1]
            expected = self._Xfit.shape[1]
            if observed != expected:
                raise _feature_count_error(self, observed, expected)
        batch_size = (getattr(self, 'prediction_batch_size', None)
                      if prediction_batch_size is _PREDICTION_BATCH_DEFAULT
                      else prediction_batch_size)
        width = _prediction_batch_width(batch_size)
        jobs = self.prediction_jobs if prediction_jobs is _PREDICTION_JOBS_DEFAULT else prediction_jobs
        if type(jobs) is not int or jobs != 1:
            jobs = _validate_prediction_jobs(jobs)
        if plane is not None:
            from ._linear_dispatch import fixed_inline_batches, observed_centered_kernel
            exact_sparse = exact_query is not None
            multiple = width is not None and width < X.shape[0]
            if (multiple and type(X) in (np.ndarray, csr_array, csr_matrix)
                    and X.dtype.kind in 'biufMm' and fixed_inline_batches(self)):
                X, score = _centered_query_scorer(plane, X, exact_sparse)
            else:
                def score(rows, basis):
                    # Slicing caller-owned input can change its numerical
                    # evaluator, joblib configuration or named backend.
                    matrix = observed_centered_kernel(self, rows, exact_sparse=exact_sparse)
                    if matrix is None:
                        working, centered_score = _centered_query_scorer(plane, rows, exact_sparse)
                        return centered_score(working, basis)
                    values = self._kernel_decision_product(matrix).ravel()
                    if not np.isfinite(values).all():
                        raise FloatingPointError('Nonfinite kernel decision values.')
                    return values
            if not multiple:
                return score(X, self._Xfit)
            scores = np.empty(X.shape[0])
            for start in range(0, X.shape[0], width):
                stop = min(start + width, X.shape[0])
                scores[start:stop] = score(X[start:stop], self._Xfit)
            return scores
        linear_kernel = None
        linear_context = getattr(self, '_linear_kernel_context_', None)
        if linear_context is not None:
            from .gen_kern_dwd import _linear_prediction_kernel
            multiple = width is not None and width < X.shape[0]
            if multiple and linear_context[1]:
                from .gen_kern_dwd import _fixed_linear_prediction_batches
                if not _fixed_linear_prediction_batches(self, X):
                    def linear_kernel(rows):
                        # Slicing the query and scoring a previous batch can
                        # change the backend, registry or effective filter.
                        return (_linear_prediction_kernel(self) or self._compute_kernel)(rows)
            else:
                linear_kernel = _linear_prediction_kernel(self)
        if width is None or width >= X.shape[0]:
            K = (linear_kernel or self._compute_kernel)(X)
            scores = self._kernel_decision_product(K)
            if not np.isfinite(scores).all():
                raise FloatingPointError('Nonfinite kernel decision values.')
        else:
            # Bound the query kernel allocation; training coefficients stay fixed.
            scores = np.empty((X.shape[0], self.dual_coef_.shape[0]), dtype=float)
            direct_kernel = None
            if getattr(self, 'kernel_computation_', None) == 'direct_v1':
                # Imported only during prediction, after both classes exist.
                from .gen_kern_dwd import _direct_prediction_kernel
                direct_kernel = _direct_prediction_kernel(self)
            prepared_norm_kernel = None
            if direct_kernel is None:
                from ._prediction_norms import prepare_public_norm_kernel as prepare_norm_kernel
                prepared_norm_kernel = prepare_norm_kernel(self, X, original_X)
            starts = range(0, X.shape[0], width)
            if (jobs == 2 and prepared_norm_kernel is not None
                    and any(type(batch_size) is t for t in (int, np.int32, np.int64))):
                from ._aligned_prediction import score_batches
                options = ({'worker_limit': prediction_jobs}
                           if type(prediction_jobs) is _DelegatedPredictionJobs else {})
                if score_batches(self, X, original_X, prepared_norm_kernel, scores, starts,
                                 **options):
                    return scores.ravel()
            for start in starts:
                stop = min(start + starts.step, X.shape[0])
                query = X[start:stop]
                if direct_kernel is not None:
                    K = direct_kernel(query)
                elif prepared_norm_kernel is not None:
                    K = prepared_norm_kernel(query)
                else:
                    K = (linear_kernel or self._compute_kernel)(query)
                scores[start:stop] = self._kernel_decision_product(K)
                if not np.isfinite(scores[start:stop]).all():
                    raise FloatingPointError('Nonfinite kernel decision values.')
                del K
        return scores.ravel() if scores.shape[1] == 1 else scores

    def _kernel_decision_product(self, K):
        """Evaluate the training-by-query kernel using the fitted precision mode."""
        precision = getattr(self, 'prediction_precision_', 'ordinary')
        if getattr(self, 'affine_computation_', 'standard') == 'joint':
            from ._affine_scores import affine_scores
            query = K.T
            if issparse(query) and query.format != 'csr':
                query = query.tocsr()
            intercepts = np.broadcast_to(np.asarray(self.intercept_, dtype=float),
                                         (1, len(self.dual_coef_))).reshape(-1)
            policy = 'compensated' if precision == 'compensated' else 'adaptive'
            return np.column_stack([
                affine_scores(query, alpha, intercept, policy=policy)
                for alpha, intercept in zip(self.dual_coef_, intercepts)])
        if precision not in ('compensated', 'adaptive'):
            return safe_sparse_dot(K.T, self.dual_coef_.T,
                                   dense_output=True) + self.intercept_
        from ._kernel_scores import compensated_kernel_matvec, adaptive_kernel_matvec
        matvec = compensated_kernel_matvec if precision == 'compensated' else adaptive_kernel_matvec
        query = K.T
        if issparse(query) and query.format != 'csr':
            # A callable may return training-by-query CSR. Conversion stays
            # within the current query batch and is outside the row evaluator.
            query = query.tocsr()
        values = np.column_stack([matvec(query, alpha)
                                  for alpha in self.dual_coef_])
        with np.errstate(over='ignore', invalid='ignore'):
            values += self.intercept_
        if not np.isfinite(values).all():
            raise FloatingPointError('Nonfinite accurate kernel decision values.')
        return values

    def predict(self, X, *, prediction_jobs=_PREDICTION_JOBS_DEFAULT):
        """Predict one class label per query row.

        Parameters
        ----------
        X : array-like or sparse matrix
            Query features of shape (n_samples, n_features). For a precomputed
            kernel, supply kernel values of shape (n_samples, n_train), with
            columns in training-row order.
        prediction_jobs : {1, 2}, optional
            Maximum prediction workers for this call. Omission uses the
            estimator's current setting.

        Returns
        -------
        labels : ndarray of shape (n_samples,)
            Predicted class labels in query-row order.
        """
        score = self.decision_function
        method = score.__func__ if type(score) is MethodType and score.__self__ is self else None
        stock = method is _ORIGINAL_DECISION_FUNCTION
        if not stock:
            from .gen_kern_dwd import _ORIGINAL_CV_DECISION_FUNCTION
            stock = method is _ORIGINAL_CV_DECISION_FUNCTION
        if not stock:
            from .prediction import single_worker_prediction
            jobs = self.prediction_jobs if prediction_jobs is _PREDICTION_JOBS_DEFAULT else prediction_jobs
            _validate_prediction_jobs(jobs)
            _validate_feature_schema(self, X)
            with single_worker_prediction():
                scores = score(X)
        elif prediction_jobs is _PREDICTION_JOBS_DEFAULT:
            scores = score(X)
        else:
            scores = score(X, prediction_jobs=prediction_jobs)
        if len(scores.shape) == 1:
            indices = (scores > 0).astype(int)
        else:
            indices = scores.argmax(axis=1)
        return self.classes_[indices]

    _schema_checked_predict = predict


# Definition-time identities are intentionally independent of mutable class
# attributes, so class-level replacements cannot be mistaken for originals.
_ORIGINAL_COMPUTE_KERNEL = KernelClfMixin._compute_kernel
_ORIGINAL_KERNEL_DECISION_PRODUCT = KernelClfMixin._kernel_decision_product
_ORIGINAL_DECISION_FUNCTION = KernelClfMixin.decision_function
_ORIGINAL_PREDICT = KernelClfMixin.predict
_ORIGINAL_KERNEL_TAGS = KernelClfMixin.__sklearn_tags__
_ORIGINAL_FITTED_GUARDED_RBF = _fitted_guarded_rbf


class KernelScaler(TransformerMixin, BaseEstimator):
    """Legacy diagonal scaling of a square training kernel.

    Scales K_ij by n / sqrt(K_ii K_jj), so the resulting diagonal equals n.
    Both axes must index the training observations in their fitted order.
    With pandas DataFrames, fit records each axis and transform checks its labels.
    A held-out query would need its own self-kernel value for this scaling.
    This operation neither centers features nor performs featurewise variance
    standardization. The historical normalization factor n is preserved.
    """

    def __init__(self):
        # Needed for backported inspect.signature compatibility with PyPy
        pass

    @fit_with_cleanup
    def fit(self, K, y=None):
        """Record the positive diagonal of a square training kernel.
        Parameters
        ----------
        K : array-like of shape (n_samples, n_samples)
            Training kernel with both axes in the same observation order.
            A DataFrame may use different row and column naming conventions.
        Returns
        -------
        self : returns an instance of self.
        """
        values = check_array(K, dtype=FLOAT_DTYPES)
        if values.shape[0] != values.shape[1]:
            raise ValueError('KernelScaler requires a square training kernel.')
        self.K_diag_ = np.diag(values).copy()
        if np.any(self.K_diag_ <= 0):
            raise ValueError('KernelScaler requires a strictly positive diagonal.')
        axes = fitted_kernel_axes(K, values.shape)
        if axes is not None:
            self.training_axes_ = axes
        self.n_features_in_ = values.shape[1]
        return self

    def transform(self, K, copy=True):
        """Apply the fitted diagonal scaling to a square kernel matrix.
        Parameters
        ----------
        K : array-like of shape (n_samples, n_samples)
            Kernel matrix with the same square shape and training-row order as in fit.
            When fit and transform both receive DataFrames, their corresponding
            row and column labels must match in order. Arrays are positional.
        copy : boolean, optional, default True
            If True, compute on a copy and preserve the supplied array,
            including when scaling raises. If False, reuse compatible writable
            storage when possible; dtype conversion may still allocate.
            In-place scaling has no rollback: an error can leave K and arrays
            sharing its storage modified, possibly with nonfinite values.
            Use True when the original must survive a failed transform, for
            read-only input, or for internally overlapping array views.
        Returns
        -------
        K_new : numpy array of shape (n_samples, n_samples)
        """
        check_is_fitted(self, 'K_diag_')

        values = check_array(K, copy=copy, dtype=FLOAT_DTYPES)

        n = len(self.K_diag_)
        if values.shape != (n, n):
            raise ValueError('KernelScaler only supports kernels with the fitted square shape.')
        if hasattr(self, 'training_axes_'):
            check_kernel_axes(K, self.training_axes_)
        K = values
        with np.errstate(over='ignore', under='ignore', divide='ignore', invalid='ignore'):
            s = 1.0 / np.sqrt(self.K_diag_ / n)
            if not np.isfinite(s).all() or np.any(s == 0):
                # Preserve ordinary scaling arithmetic. Only retry when the
                # preliminary division loses a positive subnormal diagonal.
                s = np.sqrt(float(n)) / np.sqrt(self.K_diag_)
            if not np.isfinite(s).all() or np.any(s == 0):
                raise FloatingPointError('KernelScaler produced nonfinite or zero scaling factors.')
            K *= s[None, :]
            K *= s[:, None]
        if not np.isfinite(K).all():
            raise FloatingPointError('KernelScaler produced nonfinite transformed values.')
        return K
