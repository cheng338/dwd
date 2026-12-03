import numpy as np
import warnings
from types import MethodType
from joblib import parallel as _joblib_parallel
from sklearn.metrics import pairwise as _sklearn_pairwise
from sklearn.metrics.pairwise import pairwise_kernels

from sklearn.utils.extmath import safe_sparse_dot
from dwd._validation import ExactLabelClassifierMixin, _feature_count_error
from sklearn.utils.validation import FLOAT_DTYPES, check_is_fitted
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils import check_array
from dwd._fit_state import fit_with_cleanup
from dwd._guarded_rbf import OWNED_MODES
from dwd._sparse_features import (canonical_sparse_features, promote_sparse_features,
                                  checked_prediction_basis, promote_cosine_query,
                                  promote_kernel_query, prepare_laplacian_features)

_PREDICTION_BATCH_DEFAULT = object()
_PREDICTION_JOBS_DEFAULT = object()
_GETERR, _GETERRCALL, _ERRSTATE = np.geterr, np.geterrcall, np.errstate
_IMPORTED_PAIRWISE_KERNELS = pairwise_kernels
_IMPORTED_JOB_COUNT = _joblib_parallel.effective_n_jobs
_JOB_COUNTS = {cls: cls.effective_n_jobs for cls in
               (_joblib_parallel.SequentialBackend, _joblib_parallel.ThreadingBackend,
                _joblib_parallel.LokyBackend, _joblib_parallel.MultiprocessingBackend)}
_GUARDED_RBF_V2 = ('guarded_sklearn_rel_v2', 'guarded_norm_sum_rel_v2')
_GUARDED_RBF_MODES = ('guarded_sklearn_rel_v1', 'guarded_norm_sum_rel_v1') + _GUARDED_RBF_V2
_GUARDED_NORM_SUM_MODES = ('guarded_norm_sum_rel_v1', 'guarded_norm_sum_rel_v2')


def _validate_prediction_jobs(jobs):
    if (isinstance(jobs, (bool, np.bool_)) or not isinstance(jobs, (int, np.integer))
            or (isinstance(jobs, np.integer) and jobs.dtype.kind not in 'iu')
            or jobs not in (1, 2)):
        raise ValueError('prediction_jobs must be the integer 1 or 2.')
    return int(jobs)


def _stock_job_backend(backend):
    kind = type(backend)
    return (kind in _JOB_COUNTS and kind is getattr(_joblib_parallel, kind.__name__, None)
            and kind.effective_n_jobs is _JOB_COUNTS[kind]
            and 'effective_n_jobs' not in vars(backend))


def _stock_job_count(request, inherited):
    count = inherited if request is None else request
    if isinstance(count, np.integer) and type(count) is count.dtype.type and count.dtype.kind in 'iu':
        return int(count)
    return request


def _kernel_job_request(request):
    """Use Python integers for stock joblib CPU offsets and sklearn row indices."""
    if (pairwise_kernels is not _IMPORTED_PAIRWISE_KERNELS or
            (request is not None and not isinstance(request, np.integer))):
        return request
    if (getattr(_sklearn_pairwise, 'effective_n_jobs', None) is not _IMPORTED_JOB_COUNT
            or _joblib_parallel.effective_n_jobs is not _IMPORTED_JOB_COUNT):
        return request
    backend, inherited = _joblib_parallel.get_active_backend()
    if not _stock_job_backend(backend):
        return request
    return _stock_job_count(request, inherited)


def _named_kernel_options(**options):
    # Expand the user's mapping once using Python's ordinary keyword protocol.
    request = options.get('n_jobs')
    count = _kernel_job_request(request)
    if count is not request:
        options['n_jobs'] = count
    return options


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


class KernelClfMixin(ExactLabelClassifierMixin):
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
        original_X = X
        kernel = getattr(self, 'kernel_', self.kernel)
        if kernel == 'cosine':
            X = promote_cosine_query(X, self._Xfit)
        elif isinstance(kernel, str) and not callable(kernel) and kernel != 'precomputed':
            X = promote_kernel_query(X, self._Xfit)
        X = promote_sparse_features(X, force_float64=self._prediction_input_dtype == np.float64)
        X = check_array(X, dtype=self._prediction_input_dtype, accept_sparse='csr')
        if getattr(self, 'kernel_', self.kernel) != 'precomputed':
            observed = X.shape[1]
            expected = self._Xfit.shape[1]
            if observed != expected:
                raise _feature_count_error(self, observed, expected)
        batch_size = (getattr(self, 'prediction_batch_size', None)
                      if prediction_batch_size is _PREDICTION_BATCH_DEFAULT
                      else prediction_batch_size)
        if batch_size is not None and (isinstance(batch_size, (bool, np.bool_)) or
                not isinstance(batch_size, (int, np.integer)) or batch_size <= 0):
            raise ValueError('prediction_batch_size must be a positive integer or None.')
        jobs = self.prediction_jobs if prediction_jobs is _PREDICTION_JOBS_DEFAULT else prediction_jobs
        if type(jobs) is not int or jobs != 1:
            jobs = _validate_prediction_jobs(jobs)
        linear_kernel = None
        if getattr(self, '_linear_kernel_context_', None) is not None:
            from .gen_kern_dwd import _linear_prediction_kernel
            linear_kernel = _linear_prediction_kernel(self)
        if batch_size is None or batch_size >= X.shape[0]:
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
            starts = range(0, X.shape[0], batch_size)
            if (jobs == 2 and prepared_norm_kernel is not None
                    and type(batch_size) in (int, np.int32, np.int64)):
                from ._aligned_prediction import score_batches
                if score_batches(self, X, original_X, prepared_norm_kernel, scores, starts):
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
            from scipy.sparse import issparse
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
        from scipy.sparse import issparse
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
        method = score.__func__ if type(score) is MethodType else None
        stock = method is _ORIGINAL_DECISION_FUNCTION
        if not stock:
            from .gen_kern_dwd import _ORIGINAL_CV_DECISION_FUNCTION
            stock = method is _ORIGINAL_CV_DECISION_FUNCTION
        if not stock:
            from .prediction import single_worker_prediction
            jobs = self.prediction_jobs if prediction_jobs is _PREDICTION_JOBS_DEFAULT else prediction_jobs
            _validate_prediction_jobs(jobs)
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
        K : numpy array of shape [n_samples, n_samples]
            Kernel matrix.
        Returns
        -------
        self : returns an instance of self.
        """
        K = check_array(K, dtype=FLOAT_DTYPES)
        if K.shape[0] != K.shape[1]:
            raise ValueError('KernelScaler requires a square training kernel.')
        self.K_diag_ = np.diag(K).copy()
        if np.any(self.K_diag_ <= 0):
            raise ValueError('KernelScaler requires a strictly positive diagonal.')
        self.n_features_in_ = K.shape[1]
        return self

    def transform(self, K, copy=True):
        """Apply the fitted diagonal scaling to a square kernel matrix.
        Parameters
        ----------
        K : numpy array of shape (n_samples, n_samples)
            Kernel matrix with the same square shape and training-row order as in fit.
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

        K = check_array(K, copy=copy, dtype=FLOAT_DTYPES)

        n = len(self.K_diag_)
        if K.shape != (n, n):
            raise ValueError('KernelScaler only supports kernels with the fitted square shape.')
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
