import cvxpy as cp
import numpy as np
from numbers import Real

from sklearn.base import BaseEstimator  # , TransformerMixin, ClassifierMixin

from dwd.linear_model import LinearClassifierMixin
from dwd._fit_state import fit_with_cleanup
from dwd._conic_persistence import PersistentProblem
from dwd.utils import pm1
from dwd._validation import _binary_class_error, _sorted_class_labels, _validate_feature_schema, check_real_X_y
from dwd._sparse_features import promote_sparse_features


def solve_svm(X, y, C, *, solver_kws=None):
    """
    Solves soft-margin SVM problem.

    min_{beta, intercept}
    (1/n) * sum_{i=1}^n max(0, 1 - y_i * (x^T beta + intercept)) + C * ||beta||_1

    This is the package's L1-regularized mean-hinge model, not SVC's L2
    objective. Its parameter C is a regularization multiplier.

    Parameters
    ----------
    X: (n_samples, n_features)

    y: (n_samples, )

    C: float
        Strictly positive tuning parameter.

    solver_kws: dict
        Keyword arguments to cp.solve

    Output
    ------
    beta, intercept, problem

    beta: (n_features, )
        SVM normal vector.

    intercept: float
        SVM intercept.

    problem: cp.Problem

    y_hat = np.sign(x.dot(beta) + intercept)
    """
    if not isinstance(C, Real) or not np.isfinite(C) or C <= 0:
        raise ValueError('C must be finite and strictly positive.')
    X = promote_sparse_features(X, force_float64=True)
    X, y = check_real_X_y(X, y, accept_sparse='csr', dtype='numeric')
    classes = _sorted_class_labels(y)
    class_count = classes.size
    if class_count != 2:
        raise _binary_class_error('SVM', classes, class_count)
    y = pm1(y)

    n_samples, n_features = X.shape
    y = y.reshape(-1, 1)

    beta = cp.Variable((n_features, 1))
    intercept = cp.Variable()
    C = cp.Parameter(value=C, nonneg=True)

    # Apply the binary labels to constant data before the affine map.
    # This preserves the free intercept and mean-hinge objective while avoiding
    # incorrect inferred bounds on a product of labels and a variable expression.
    margin = cp.multiply(y, X) @ beta + cp.multiply(y, intercept)
    loss = cp.sum(cp.pos(1 - margin))
    reg = cp.norm(beta, 1)
    objective = loss / n_samples + C * reg

    problem = PersistentProblem(cp.Minimize(objective))
    problem.solve(**(solver_kws or {}))
    if problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
        raise RuntimeError(f'SVM conic solver failed with status {problem.status!r}.')
    if any(value is None or not np.isfinite(value).all()
           for value in (beta.value, intercept.value)):
        raise FloatingPointError('SVM conic solver returned non-finite coefficients.')

    return beta.value, intercept.value, problem


class SVM(LinearClassifierMixin, BaseEstimator):
    """Binary CVXPY model minimizing mean hinge loss plus C * ||coef||_1.

    The intercept is free. C is a penalty multiplier, with a different
    convention from sklearn.svm.SVC. Requires the optional ``socp`` extra.
    ``solver_status_`` distinguishes optimal from optimal_inaccurate outcomes.
    """

    def __init__(self, C=1.0, solver_kws=None):
        self.C = C
        self.solver_kws = solver_kws

    @fit_with_cleanup
    def fit(self, X, y):
        _validate_feature_schema(self, X, reset=True)
        X = promote_sparse_features(X, force_float64=True)
        X, y = check_real_X_y(X, y, accept_sparse='csr', dtype='numeric')
        self.classes_ = _sorted_class_labels(y)
        self.n_features_in_ = X.shape[1]

        self.coef_, self.intercept_, self.problem_ = \
            solve_svm(X, y, C=self.C,
                      solver_kws=self.solver_kws)

        self.coef_ = self.coef_.reshape(1, -1)
        self.intercept_ = np.atleast_1d(self.intercept_)
        self.solver_status_ = self.problem_.status

        return self
