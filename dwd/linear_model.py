from dwd._validation import _FeatureClassifierMixin, _feature_count_error, _validate_feature_schema
from sklearn.utils import check_array
from sklearn.utils.validation import check_is_fitted
from sklearn.utils.extmath import safe_sparse_dot
from types import MethodType

import numpy as np
from scipy.sparse import issparse
from ._integer_sparse import prepare_integer_linear_query

__all__ = ['LinearClassifierMixin']


class LinearClassifierMixin(_FeatureClassifierMixin):
    """
    Shared binary prediction methods for the package's linear classifiers.
    The mixin follows scikit-learn's estimator conventions and requires
    coef_, intercept_, and classes_.
    Positive scores select classes_[1]; zero scores select classes_[0].
    """

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.classifier_tags.multi_class = False
        tags.input_tags.sparse = True
        return tags

    def decision_function(self, X):
        check_is_fitted(self, ['coef_', 'intercept_', 'classes_'])
        _validate_feature_schema(self, X)

        if issparse(X) and X.dtype.kind in "iu":
            X = prepare_integer_linear_query(X)
        X = check_array(X, accept_sparse=['csr', 'csc', 'coo'])
        observed = X.shape[1]
        expected = self.coef_.shape[1]
        if observed != expected:
            raise _feature_count_error(self, observed, expected)
        with np.errstate(over='ignore', invalid='ignore'):
            scores = safe_sparse_dot(X, self.coef_.T, dense_output=True).flatten() + self.intercept_
        if not np.isfinite(scores).all():
            raise FloatingPointError('Nonfinite linear decision values.')
        return scores

    def predict(self, X):
        score = self.decision_function
        if (type(score) is not MethodType or score.__self__ is not self
                or score.__func__ is not _ORIGINAL_LINEAR_DECISION):
            _validate_feature_schema(self, X)
        scores = score(X)

        indices = (scores > 0).astype(int)

        return self.classes_[indices]

    _schema_checked_predict = predict


_ORIGINAL_LINEAR_DECISION = LinearClassifierMixin.decision_function
