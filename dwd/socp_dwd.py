from numbers import Real

import numpy as np

from sklearn.base import BaseEstimator
from dwd._validation import (
    _binary_class_error, _comparison_labels, _sorted_class_labels, _validate_feature_schema, check_real_X_y,
)
from dwd._auto_penalty import penalty_from_cross_distances
from sklearn.utils.validation import check_array, check_is_fitted

from dwd.utils import pm1
from dwd.linear_model import LinearClassifierMixin
from dwd._fit_state import fit_with_cleanup
from dwd._conic_persistence import PersistentProblem
from dwd._sparse_features import canonical_sparse_features, promote_sparse_features, csr_is_canonical
from scipy.sparse import issparse

import cvxpy as cp

def _prepare_auto_C_features(X):
    """Coalesce in float64 and validate the represented float32 coordinates."""
    if issparse(X) and X.dtype == np.dtype(np.float32):
        if X.format == 'csr' and csr_is_canonical(X):
            return X
        # Float32 duplicate sums can lose a represented coordinate before
        # distance evaluation. Round the coalesced value once to float32;
        # the following public validation still rejects float32 overflow.
        promoted = promote_sparse_features(X, force_float64=True)
        with np.errstate(over='ignore', invalid='ignore', under='ignore'):
            return promoted.astype(np.float32)
    return promote_sparse_features(X)


def _check_auto_C_input(X, y):
    # A quick finite check may sum opposite finite extremes to NaN before
    # checking each coordinate. Keep that intermediate local to validation.
    with np.errstate(invalid='ignore'):
        return check_real_X_y(_prepare_auto_C_features(X), y,
                              accept_sparse='csr', dtype='numeric')


class DWD(LinearClassifierMixin, BaseEstimator):
    """Binary distance-weighted discrimination using optional CVXPY SOCP.

    C remains the conic slack-penalty parameter. For C='auto', the constructor
    value stays unchanged and the fitted value is ``C_``. ``solver_status_`` preserves
    the solver's distinction between optimal and optimal_inaccurate; acceptance
    of the latter is not a claim of an exact numerical certificate.
    """
    def __init__(self, C=1.0, solver_kws=None):
        """
        Parameters
        ----------

        C : Union[float, 'auto']
            Penalty term.
        """
        self.C = C
        self.solver_kws = solver_kws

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
        _validate_feature_schema(self, X, reset=True)
        if self.C == 'auto':
            X, y = _check_auto_C_input(X, y)
        else:
            X = promote_sparse_features(X, force_float64=True)
            X, y = check_real_X_y(X, y, accept_sparse='csr', dtype='numeric')
        self.classes_ = _sorted_class_labels(y)
        classes = self.classes_
        class_count = classes.size
        if class_count != 2:
            raise _binary_class_error('DWD', classes, class_count)
        self.n_features_in_ = X.shape[1]

        self.C_ = auto_dwd_C(X, y) if self.C == 'auto' else self.C

        # fit DWD
        self.coef_, self.intercept_, self.eta_, self.d_, self.problem_ = \
            solve_dwd_socp(X, y, C=self.C_,
                           solver_kws=self.solver_kws)

        self.coef_ = self.coef_.reshape(1, -1)
        self.intercept_ = np.atleast_1d(self.intercept_)
        self.solver_status_ = self.problem_.status

        return self

    @property
    def direction(self):
        """
        Return the separating direction and boundary threshold.

        The separating hyperplane satisfies x @ direction = threshold. Values
        above the threshold predict classes_[1]; values at or below it predict
        classes_[0]. The returned threshold is the negative of intercept_[0].

        Returns
        -------
        direction : ndarray of shape (n_features,)
            Normal vector of the separating hyperplane.
        intercept : float
            Boundary threshold, equal to -intercept_[0].
        """

        check_is_fitted(self, ['coef_', 'intercept_', 'classes_'])
        direction = self.coef_.reshape(-1)
        intercept = -self.intercept_.item()
        return direction, intercept


def solve_dwd_socp(X, y, C=1.0, *, solver_kws=None):
    """
    Solves distance weighted discrimination optimization problem.

    Solves problem (2.7) from https://arxiv.org/pdf/1508.05913.pdf

    Parameters
    ----------
    X: (n_samples, n_features)

    y: (n_samples, )

    C: float
        Strictly positive tuning parameter.

    solver_kws: dict
        Keyword arguments passed to cvxpy.Problem.solve.

    Returns
    ------
    beta: (n_features, )
        DWD normal vector.

    intercept: float
        DWD intercept.

    eta, d: float
        Optimization variables.

    problem: cp.Problem

    """

    if not isinstance(C, Real) or not np.isfinite(C) or C <= 0:
        raise ValueError("Penalty term must be positive; got (C={})".format(C))

    X = promote_sparse_features(X, force_float64=True)
    X, y = check_real_X_y(X, y, accept_sparse='csr', dtype='numeric')
    if _sorted_class_labels(y).size != 2:
        raise ValueError('DWD requires exactly two classes.')

    # convert y to +/- 1
    y = pm1(y)

    n_samples, n_features = X.shape

    # problem data
    X = cp.Constant(X)
    y = cp.Constant(y)
    C = cp.Constant(C)

    # optimization variables
    beta = cp.Variable(shape=n_features)
    intercept = cp.Variable()
    eta = cp.Variable(shape=n_samples, nonneg=True)

    rho = cp.Variable(shape=n_samples)
    sigma = cp.Variable(shape=n_samples)

    # Unweighted objective.
    v = np.ones(n_samples)
    objective = v.T @ (rho + sigma + C * eta)

    # setup constraints
    constraints = [rho - sigma == cp.multiply(y, X @ beta + intercept) + eta,
                   cp.SOC(cp.Parameter(value=1), beta)]  # ||beta||_2^2 <= 1

    # rho^2 - sigma^2 >= 1
    # A vectorized cone creates the same n independent constraints while
    # avoiding n Python constraint objects and a dense n-by-n label diagonal.
    constraints.append(cp.SOC(rho, cp.vstack([sigma, np.ones(n_samples)]), axis=0))

    # solve problem
    problem = PersistentProblem(cp.Minimize(objective),
                         constraints=constraints)

    problem.solve(**(solver_kws or {}))
    if problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
        raise RuntimeError(f'DWD conic solver failed with status {problem.status!r}.')
    if any(value is None or not np.isfinite(value).all()
           for value in (beta.value, intercept.value, eta.value, rho.value, sigma.value)):
        raise FloatingPointError('DWD conic solver returned non-finite coefficients.')

    # d = rho - sigma
    # rho = (1/d + d)/2, sigma = (1/d - d)/2
    d = rho.value - sigma.value

    return beta.value, intercept.value, eta.value, d, problem


def auto_dwd_C(X, y, const=100):
    """
    Choose C for SOCP DWD using the rule of Marron et al. (2007).

    C = const / d ** 2, where d is the exact median Euclidean distance over
    all pairs with one observation from each class. The distance matrix has
    one float64 entry per pair, including for sparse feature input. Distances
    use coordinate differences in float64 after feature validation and sparse
    duplicate coalescing. Even pair counts average the two middle distances.
    Distance and penalty arithmetic are subject to floating-point rounding.

    Parameters
    ----------
    X: array-like, (n_samples, n_features)
        The input data.

    y: array-like, (n_samples, )
        The vector of binary class labels.

    const: float
        Positive multiplier in the penalty rule. The suggested value is 100.

    """
    X, y = _check_auto_C_input(X, y)
    X = canonical_sparse_features(X)
    y = _comparison_labels(y)
    labels = np.unique(y)
    if len(labels) != 2:
        raise ValueError('Automatic DWD C requires exactly two classes.')
    if not isinstance(const, Real) or not np.isfinite(const) or const <= 0:
        raise ValueError('const must be finite and strictly positive.')

    if X.dtype.kind == 'f' and X.dtype.itemsize > 8:
        # A finite extended-precision input can overflow the working dtype.
        with np.errstate(over='ignore', invalid='ignore'):
            X = check_array(X, accept_sparse='csr', dtype=np.float64)
    else:
        X = X.astype(np.float64, copy=False)
    A, B = X[y == labels[:1], :], X[y == labels[1:2], :]
    return penalty_from_cross_distances(A, B, const)


def dwd_obj(X, y, C, beta, offset, eta):
    """
    Objective function for DWD.
    """
    d = y * (X.dot(beta) + offset) + eta

    return sum(1.0 / d) + C * sum(eta)
