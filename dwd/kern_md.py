from copy import deepcopy
from types import MethodType

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.utils import check_array
from . import kernel_utils
from dwd._validation import (_PLAIN_INTEGER_TYPES, _binary_class_error, _comparison_labels, _sorted_class_labels,
                             _validate_feature_schema, check_real_X_y,
                             exact_sparse_uint64_target, require_real)

from dwd.kernel_utils import (KernelClfMixin, _ORIGINAL_COMPUTE_KERNEL,
                              _ORIGINAL_KERNEL_DECISION_PRODUCT)
from dwd._fit_state import fit_with_cleanup


class KernMD(KernelClfMixin, BaseEstimator):
    """Binary RKHS mean-difference classifier with a midpoint intercept.

    ``naive_bayes=True`` is unsupported until a consistent transformation for
    both training and query kernels is specified. ``kernel_kws`` applies to
    named kernels or matrix-level callable kernels.
    """
    def __init__(self, kernel='linear', kernel_kws=None, naive_bayes=False):
        self.kernel = kernel
        self.kernel_kws = kernel_kws

        self.naive_bayes = naive_bayes

    @fit_with_cleanup
    def fit(self, X, y):
        _validate_feature_schema(self, X, reset=True)
        X, y = check_real_X_y(X, y, dtype='numeric',
                              ensure_all_finite=not kernel_utils._string_features(self, X, self.kernel))
        # A precomputed predictor needs only a shape-stable view. Other fits
        # own their training features, including those used for exact recovery.
        basis = X.view() if self.kernel == 'precomputed' else X.copy(order='K')
        return self._fit_basis(basis, y, kern_md)

    def _fit_basis(self, basis, y, solver):
        """Fit an owned public basis or a validated, immutable fold snapshot."""
        self.classes_ = _sorted_class_labels(y)
        self.n_features_in_ = basis.shape[1]
        self.kernel_ = self.kernel
        self.kernel_kws_ = deepcopy(self.kernel_kws)
        self._Xfit = basis
        matrix = None
        dispatch = (solver is _ORIGINAL_KERN_MD and type(self.naive_bayes) in (bool, np.bool_)
                and not self.naive_bayes and type(basis) in (np.ndarray, np.memmap)
                and self._standard_mean_kernel())
        if dispatch:
            from ._linear_dispatch import observed_centered_kernel
            matrix = observed_centered_kernel(self, basis)
            dispatch = matrix is None
        if dispatch:
            from ._linear_kernmd import fit_centered
            # Preserve the supplied basis for public kernel evaluation. Center
            # on the same binary64 coordinates the named kernel would use.
            working = basis
            if basis.dtype.kind in 'Mm':
                working = basis.astype(np.float64)
            elif basis.dtype.kind not in 'biuf':
                working = check_array(basis, dtype=np.float64)
            labels = _comparison_labels(y)
            positive, negative, n_pos, n_neg = _class_membership(labels, False)
            if n_pos and n_neg and np.array_equal(negative, ~positive):
                self.dual_coef_ = (positive / n_pos - negative / n_neg)[None, :]
                plane = fit_centered(working, positive)
                if working is not basis and not plane.constant and plane.plane is None:
                    plane.working_basis = working
                self.intercept_ = np.array([plane.intercept])
                self._mean_difference = (plane, self.dual_coef_.copy(), basis.dtype.isnative,
                                         basis.shape, basis.dtype)
                return self

        K = self._compute_kernel(basis) if matrix is None else matrix
        self.dual_coef_, self.intercept_ = solver(K, y, naive_bayes=self.naive_bayes)
        self.intercept_ = np.atleast_1d(self.intercept_)
        self.dual_coef_ = self.dual_coef_.reshape(1, -1)
        return self

    def _standard_mean_kernel(self):
        if (type(self.kernel_) not in (str, np.str_) or self.kernel_ != 'linear'
                or (self.kernel_kws_ is not None and type(self.kernel_kws_) is not dict)
                or self._prediction_input_dtype != 'numeric'
                or kernel_utils.safe_sparse_dot is not kernel_utils._IMPORTED_KERNEL_PRODUCT):
            return False
        options = self.kernel_kws_ or {}
        if options:
            if any(type(key) not in (str, np.str_) or key not in ('filter_params', 'n_jobs') for key in options):
                return False
            filtering = options.get('filter_params', False)
            jobs = options.get('n_jobs')
            if type(filtering) not in (bool, np.bool_):
                return False
            if jobs is not None:
                plain_integer = (type(jobs) is int or
                                 (isinstance(jobs, np.integer) and id(type(jobs)) in _PLAIN_INTEGER_TYPES))
                if not plain_integer or jobs != 1:
                    return False
        methods = ((self._compute_kernel, _ORIGINAL_COMPUTE_KERNEL),
                   (self._kernel_decision_product, _ORIGINAL_KERNEL_DECISION_PRODUCT))
        if not all(type(method) is MethodType and method.__self__ is self
                   and method.__func__ is original for method, original in methods):
            return False
        return True

    def __setstate__(self, state):
        super().__setstate__(state)
        if '_mean_difference' not in state:
            return
        plane, alpha, was_native, shape, dtype = self._mean_difference
        if isinstance(was_native, bytes):
            # Earlier centered fits stored the intercept in the writer's byte
            # order. A symmetric bit pattern gives no evidence of a foreign host.
            local = np.float64(plane.intercept).tobytes()
            foreign_writer = was_native != local and was_native == local[::-1]
            was_native = dtype.isnative != foreign_writer
        expected = dtype if dtype.isnative == was_native else dtype.newbyteorder()
        basis = self._Xfit
        # Pairwise kernels and sparse duplicate sums distinguish native float32
        # from swapped float32. Recover the fitted representation if the loader
        # normalized it. Leave genuine edits to the basis dtype alone.
        if (type(basis) in (np.ndarray, np.memmap) and expected.byteorder != '|'
                and basis.dtype != expected
                and basis.dtype == expected.newbyteorder()):
            restored = basis.astype(expected)
            restored.flags.writeable = basis.flags.writeable
            self._Xfit = restored
        self._mean_difference = (plane, alpha, was_native, shape, expected)

    def _mean_prediction_plane(self):
        plane, alpha, _, shape, dtype = self._mean_difference
        # Public fitted coefficients are writable. Replay the public kernel
        # expression when they, its options, or its evaluator have changed.
        # Array transports can change byte order without changing a coefficient.
        # Hex preserves the sign of a zero intercept across either byte order.
        if (type(self.dual_coef_) in (np.ndarray, np.memmap)
                and self.dual_coef_.dtype.type is alpha.dtype.type
                and type(self.intercept_) in (np.ndarray, np.memmap) and self.intercept_.shape == (1,)
                and self.intercept_.dtype.type is np.float64
                and self.intercept_.item().hex() == plane.intercept.hex()
                and type(self._Xfit) in (np.ndarray, np.memmap) and self._Xfit.shape == shape
                and (self._Xfit.dtype == dtype or self._Xfit.dtype.type is dtype.type)
                and np.array_equal(self.dual_coef_, alpha)
                and getattr(self, 'prediction_precision_', 'ordinary') == 'ordinary'
                and getattr(self, 'affine_computation_', 'standard') == 'standard'
                and self._standard_mean_kernel()):
            return plane
        return None


def _class_membership(y, naive_bayes):
    labels = np.unique(y)
    if len(labels) != 2:
        raise _binary_class_error('Kernel mean difference', labels, len(labels))
    if naive_bayes:
        raise NotImplementedError(
            'naive_bayes=True previously transformed only the training kernel '
            'and produced inconsistent query scores. Use naive_bayes=False '
            'until a train/query-consistent formulation is specified.')
    # One-element slices preserve object labels' scalar equality.
    positive, negative = y == labels[1:2], y == labels[:1]
    # Squared counts in the Gram intercept need 64 bits even on 32-bit int_.
    return (positive, negative, np.int64(np.count_nonzero(positive)),
            np.int64(np.count_nonzero(negative)))


def kern_md(K, y, naive_bayes=False):
    """
    Returns the coefficients for the kernel mean difference
    classifier.

    Parameters
    ----------
    K: array-like (n_samples, n_samples)
        Kernel matrix

    y: array-like (n_samples, )
        Vector of binary labels.

    naive_bayes : bool, default=False
        Must be False. A train/query-consistent naive Bayes transformation is
        not implemented; True raises NotImplementedError.

    Output
    ------
    alpha, intercept

    """
    K = check_array(K, dtype='numeric')
    y = np.asarray(exact_sparse_uint64_target(y))
    require_real(y, 'y', training_labels=True)
    y = _comparison_labels(y)
    if K.shape[0] != K.shape[1] or y.ndim != 1 or len(y) != K.shape[0]:
        raise ValueError('K must be square with one row per label.')
    pos_ind, neg_ind, n_pos, n_neg = _class_membership(y, naive_bayes)

    # The RKHS normal is mean(phi(X_pos)) - mean(phi(X_neg)). Multiplying
    # these coefficients by K again would erroneously square the kernel action.
    alpha = pos_ind / n_pos - neg_ind / n_neg

    intercept = (1.0 / n_pos ** 2) * pos_ind.T.dot(K.dot(pos_ind)) - \
        (1.0 / n_neg ** 2) * neg_ind.T.dot(K.dot(neg_ind))

    return alpha, -0.5 * intercept


_ORIGINAL_KERN_MD = kern_md
