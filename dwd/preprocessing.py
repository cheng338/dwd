"""DataFrame preprocessing for DWD and scikit-learn pipelines."""

import numpy as np
from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from ._validation import _validate_feature_schema, normalize_feature_frame

__all__ = ["NamedColumns", "check_feature_names", "normalize_feature_frame"]


def check_feature_names(estimator, X):
    """Compare query column names with the estimator's fitted feature names.

    Use before handing a query to a custom predictor that validates its own
    numerical input. This preserves scikit-learn's missing-name warnings and
    mismatched-name errors without converting the query to numeric values.
    """
    _validate_feature_schema(estimator, X)


class NamedColumns(OneToOneFeatureMixin, TransformerMixin, BaseEstimator):
    """Check a pandas DataFrame's ordered column labels before preprocessing.

    Parameters
    ----------
    labels : {"text", "integer"}, default="text"
        Require distinct Python or NumPy strings, or opt in to distinct Python
        or NumPy integer IDs. Booleans and timedeltas are excluded. Integer
        widths and signedness may differ between frames for equal integer IDs.

    Attributes
    ----------
    column_names_ : tuple
        Ordered labels from fit, stored as Python strings or integers.
    n_features_in_ : int
        Number of fitted columns.
    feature_names_in_ : ndarray of str
        Present when fitted with text labels.

    Notes
    -----
    Pandas is required to fit or transform. Default output preserves the checked
    column labels. In integer mode sklearn's `get_feature_names_out()` reports
    positional names such as `x0` and `x1`. Requesting sklearn's pandas output
    assigns these names to the result after the original integer IDs are checked.
    For a DataFrame subclass, the returned view forwards numerical conversion
    to the source frame and rechecks its axes when StandardScaler reads it.
    """

    def __init__(self, *, labels="text"):
        self.labels = labels

    def __setstate__(self, state):
        # The original example guard had no constructor parameters.
        state.setdefault("labels", "text")
        if "column_names_" in state:
            state.setdefault("labels_", "text")
        super().__setstate__(state)

    def fit(self, X, y=None):
        """Record the ordered labels of the training frame."""
        self.__dict__.pop("column_names_", None)
        self.__dict__.pop("labels_", None)
        if not isinstance(self.labels, str) or self.labels not in ("text", "integer"):
            raise ValueError("labels must be 'text' or 'integer'.")

        from ._named_frame import _column_names

        self.column_names_ = _column_names(X, self.labels)
        self.labels_ = self.labels
        return self

    @property
    def n_features_in_(self):
        return len(self.column_names_)

    @property
    def feature_names_in_(self):
        if self.labels_ != "text":
            raise AttributeError("feature_names_in_ is available for text labels only.")
        return np.asarray(self.column_names_, dtype=object)

    def transform(self, X):
        """Validate the feature axis and return the checked frame."""
        check_is_fitted(self, "column_names_")
        from ._named_frame import _checked_frame

        return _checked_frame(X, self.column_names_, self.labels_)
