"""Classification label preparation, comparison and accuracy scoring."""
from abc import ABCMeta
from collections import namedtuple
from inspect import getattr_static
from types import FunctionType

import numpy as np
from sklearn.base import BaseEstimator, MetaEstimatorMixin
from sklearn.metrics import accuracy_score

from ._label_array import preserve_class_labels

from ._validation import (
    ExactLabelClassifierMixin,
    _accuracy_targets,
    _comparison_labels as comparison_labels,
    _discrete_training_labels,
    normalize_feature_frame,
    _label_source_and_target,
    _validate_prepared_X_y,
    exact_sparse_uint64_target,
)

__all__ = [
    "ExactLabelClassifierMixin", "classification_accuracy_targets", "comparison_labels",
    "label_accuracy_score", "prepare_classification_target", "preserve_class_labels", "single_estimator_fold_delegate",
    "validate_dense_classification_data",
]


_Declaration = namedtuple('_Declaration', 'owner mro methods')
_MISSING = object()
_DELEGATE_STORAGE = ('__new__', '__getattribute__', '__getattr__', '__setattr__', '__deepcopy__',
                     '__reduce__', '__reduce_ex__', '__getstate__', '__setstate__',
                     '__getnewargs__', '__getnewargs_ex__', '__getinitargs__')


def single_estimator_fold_delegate(cls):
    """Declare that fit clones `estimator` and predict uses its fitted `estimator_`.

    The concrete class must expose these two instance attributes and all its
    output class representatives must come from that predictor. Each subclass
    must declare its own contract. The normal sklearn clone and parameter
    interface still apply.
    """
    if ((type(cls) is not type and type(cls) is not ABCMeta)
            or not issubclass(cls, BaseEstimator) or not issubclass(cls, MetaEstimatorMixin)):
        raise TypeError('Declare a sklearn BaseEstimator and MetaEstimatorMixin with a single estimator.')
    stock_mro = BaseEstimator.__mro__
    tail = cls.__mro__[-len(stock_mro):]
    # BaseEstimator's state methods use super() to find the rest of the pickle protocol.
    if len(tail) != len(stock_mro) or any(actual is not expected for actual, expected in zip(tail, stock_mro)):
        raise TypeError('Place all application mixins before BaseEstimator to preserve its serialization order.')
    if any(getattr_static(cls, name) is not getattr_static(BaseEstimator, name)
           for name in ('get_params', 'set_params', '__sklearn_clone__')):
        raise TypeError('A single-estimator fold delegate must use the sklearn parameter and clone methods.')
    if (any(getattr_static(cls, name, _MISSING) is not getattr_static(BaseEstimator, name, _MISSING)
            for name in _DELEGATE_STORAGE)
            or any(getattr_static(cls, name, _MISSING) is not _MISSING for name in ('estimator', 'estimator_'))):
        raise TypeError('A single-estimator fold delegate must use ordinary instance storage and serialization.')
    names = {name for owner in cls.__mro__ for name, value in vars(owner).items()
             if any(type(value) is method for method in (FunctionType, staticmethod, classmethod, property))}
    names.update(('__init__', 'fit', 'predict', 'score', 'get_params', 'set_params', '__sklearn_clone__',
                  *_DELEGATE_STORAGE))
    methods = []
    for name in sorted(names):
        method = getattr_static(cls, name, _MISSING)
        methods.append((name, method, method.__code__ if type(method) is FunctionType else None))
    cls._dwd_fold_delegate = _Declaration(cls, cls.__mro__, tuple(methods))
    return cls


def _declared_fold_delegate(estimator):
    """Accept the concrete declared adapter with its original processing methods."""
    kind = type(estimator)
    if type(kind) is not type and type(kind) is not ABCMeta:
        return False
    declaration = getattr_static(kind, '_dwd_fold_delegate', None)
    return (type(declaration) is _Declaration and declaration.owner is kind and declaration.mro is kind.__mro__
            and all(getattr_static(kind, field, _MISSING) is _MISSING for field in ('estimator', 'estimator_'))
            and all(getattr_static(estimator, name, _MISSING) is method
                    and (code is None or method.__code__ is code)
                    for name, method, code in declaration.methods))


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

    Bind feature metadata, copy the fitted column names and return (X, y) with
    consistent row counts. The caller can check its own input restrictions
    between preparing the target and calling this function.
    """
    data = _validate_prepared_X_y(normalize_feature_frame(X), prepared_y, estimator=estimator,
                                  accept_sparse=False, dtype=np.float64)
    # sklearn returns a single array when an input is absent or skipped.
    # Unpacking a two-row array here would treat its second row as labels.
    if not isinstance(data, tuple):
        raise ValueError("Both a feature matrix and a target vector are required.")
    X, y = data
    # Some pandas/sklearn combinations return the caller's column-label array.
    if hasattr(estimator, "feature_names_in_"):
        estimator.feature_names_in_ = estimator.feature_names_in_.copy()
    return X, _discrete_training_labels(y)
