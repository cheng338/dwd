"""Classification label preparation, comparison and accuracy scoring."""
import numpy as np
from sklearn.metrics import accuracy_score

from ._validation import (
    ExactLabelClassifierMixin,
    _accuracy_targets,
    _comparison_labels as comparison_labels,
    _discrete_training_labels,
    _label_source_and_target,
    _validate_prepared_X_y,
    exact_sparse_uint64_target,
)

__all__ = [
    "ExactLabelClassifierMixin", "classification_accuracy_targets", "comparison_labels",
    "label_accuracy_score", "prepare_classification_target", "validate_dense_classification_data",
]


def classification_accuracy_targets(y_true, y_pred):
    """Return paired operands for sklearn's accuracy_score on existing predictions.

    Targets that require exact scalar comparisons can produce boolean
    operands. Use these for accuracy or its unweighted row counts. Use the
    original labels for per-class reporting. Pass sample weights to the metric.
    """
    return _accuracy_targets(_label_source_and_target(y_true, 'score'), y_pred)


def label_accuracy_score(actual, predicted, *, sample_weight=None):
    """Return mean accuracy from predictions using the classifier's label semantics."""
    return accuracy_score(*classification_accuracy_targets(actual, predicted), sample_weight=sample_weight)


def prepare_classification_target(y):
    """Prepare labels from a single classification domain before dtype inference.

    Return the array-like target to use for the rest of fit validation. Its
    representation depends on the input, including for pandas sparse labels.
    Encode mixed numeric and text identifiers first if they must stay distinct.
    """
    return exact_sparse_uint64_target(y)


def validate_dense_classification_data(estimator, X, prepared_y):
    """Validate dense float64 features and a previously prepared discrete target.

    Bind feature metadata on the fitting estimator and return (X, y) with
    consistent row counts. The caller can check its own input restrictions
    between preparing the target and calling this function.
    """
    data = _validate_prepared_X_y(X, prepared_y, estimator=estimator,
                                  accept_sparse=False, dtype=np.float64)
    # sklearn returns a single array when an input is absent or skipped.
    # Unpacking a two-row array here would treat its second row as labels.
    if not isinstance(data, tuple):
        raise ValueError("Both a feature matrix and a target vector are required.")
    X, y = data
    return X, _discrete_training_labels(y)
