from copy import deepcopy

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.utils import check_array
from dwd._validation import (_binary_class_error, _comparison_labels, _sorted_class_labels, check_real_X_y,
                             exact_sparse_uint64_target, require_real)

from dwd.kernel_utils import KernelClfMixin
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
        X, y = check_real_X_y(X, y, dtype='numeric')
        self.classes_ = _sorted_class_labels(y)
        self.n_features_in_ = X.shape[1]
        self.kernel_ = self.kernel
        self.kernel_kws_ = deepcopy(self.kernel_kws)
        # Precomputed prediction needs only a stable training row count.
        # Other kernels need an owned feature basis for later predictions.
        self._Xfit = (X.view() if self.kernel_ == 'precomputed'
                      else X.copy(order='K'))

        K = self._compute_kernel(self._Xfit)

        self.dual_coef_, self.intercept_ = \
            kern_md(K, y, naive_bayes=self.naive_bayes)

        self.intercept_ = np.atleast_1d(self.intercept_)
        self.dual_coef_ = self.dual_coef_.reshape(1, -1)

        return self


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
    labels = np.unique(y)
    if K.shape[0] != K.shape[1] or y.ndim != 1 or len(y) != K.shape[0]:
        raise ValueError('K must be square with one row per label.')
    class_count = len(labels)
    if class_count != 2:
        raise _binary_class_error('Kernel mean difference', labels, class_count)

    # Training-only normalization would give inconsistent query scores.
    if naive_bayes:
        raise NotImplementedError(
            'naive_bayes=True previously transformed only the training kernel '
            'and produced inconsistent query scores. Use naive_bayes=False '
            'until a train/query-consistent formulation is specified.')

    # A one-element slice keeps boxed class representatives in NumPy's
    # object comparison loop, including their custom scalar equality.
    pos_ind = y == labels[1:2]
    neg_ind = y == labels[:1]
    # Keep NumPy scalar promotion for the intercept, including float32 K.
    # Use 64-bit counts so their squares fit on platforms with 32-bit int_.
    n_pos = np.int64(np.count_nonzero(pos_ind))
    n_neg = np.int64(np.count_nonzero(neg_ind))

    y_tilde = (pos_ind / n_pos) - (neg_ind / n_neg)
    # The RKHS normal is mean(phi(X_pos)) - mean(phi(X_neg)). Multiplying
    # these coefficients by K again would erroneously square the kernel action.
    alpha = y_tilde

    intercept = (1.0 / n_pos ** 2) * pos_ind.T.dot(K.dot(pos_ind)) - \
        (1.0 / n_neg ** 2) * neg_ind.T.dot(K.dot(neg_ind))

    return alpha, -0.5 * intercept
