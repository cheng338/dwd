"""Preparation and comparison of classification labels for external evaluation."""
from datetime import date, datetime, timedelta
from decimal import Decimal
from functools import partial
from numbers import Real
import sys

import numpy as np

from ._validation import (
    _COMPARISONS, _PLAIN_REAL_TYPES, _TEXT_TYPES, _SelectedTemporalObservations,
    _SparseTextObservations, _comparison_labels, _custom_comparison_types,
    _discrete_training_labels, _infer_label_sequence, _is_boxed_nat,
    _is_temporal_nat, _label_source_and_target, _numeric_abc_instance, _original_label_vector,
    _pandas_target_array, _passive_scalar, _python_label, _sequence_kind, _sequence_representation,
    _sequence_source, _sparse_text_fill, _string_sequence_target, _temporal_label_key,
    _unbox_numeric_array, exact_label_matches,
)

__all__ = [
    'comparison_witnesses', 'exact_label_matches', 'exact_numeric_operands', 'has_sparse_text_domain',
    'is_numeric_label', 'reporting_label_views', 'snapshot_classification_target',
    'temporal_class_key', 'text_label_base', 'training_classes',
]


def snapshot_classification_target(y, *, mode='observations'):
    """Capture a target before copying it, inferring a dtype or selecting folds.

    The default observations mode retains the domain of paired sparse text
    comparisons. Use fit when passing a snapshot to a classifier, or score
    for a metric. The returned array-like can share storage with the input.
    """
    if mode not in ('observations', 'fit', 'score'):
        raise ValueError("mode must be 'observations', 'fit' or 'score'")
    if isinstance(y, np.ndarray):
        if isinstance(y, _SparseTextObservations) and mode != 'observations':
            return _label_source_and_target(y, mode)[1]
        return y
    pd = sys.modules.get('pandas')
    if pd is not None and isinstance(y, (pd.Series, pd.Index, pd.DataFrame, pd.api.extensions.ExtensionArray)):
        # Default pandas densification can round sparse integers or stringify
        # their stored values beside a text fill. Use the estimator's projection.
        _, target = _label_source_and_target(y, mode)
        return target if isinstance(target, np.ndarray) else np.asarray(target)
    kind = _sequence_kind(y)
    if kind is not None:
        # A sequence can supply its own array representation or provide rows by
        # iteration. Snapshot the selected representation before dtype inference.
        y = _sequence_representation(y, indexed=kind == 'indexed')
    else:
        # The estimator also honors array-only providers.
        y, _ = _label_source_and_target(y, 'normalize')
    if isinstance(y, (list, tuple)):
        y, _ = _sequence_source(y)
        inferred = _infer_label_sequence(y)
        if inferred.dtype.kind in 'UT':
            return _string_sequence_target(y, inferred)
    return y


def has_sparse_text_domain(target):
    """Identify a snapshot whose sparse text fill and numeric rows use paired equality.

    A copy used for prediction scoring must preserve this domain. Durable
    identities must distinguish it from an ordinary array with equal storage.
    """
    return isinstance(target, _SparseTextObservations)


def text_label_base(value):
    """Return the inherited text comparison type, or None for opaque scalars.

    For str and bytes subclasses this checks comparison and array dispatch
    without invoking user descriptors. Callers recording class identity can
    then read the base payload and record both the actual and base types.
    """
    cls = type(value)
    if id(cls) in _TEXT_TYPES:
        return cls
    fields = (*_COMPARISONS, '__array_ufunc__', '__array_priority__', '__getattr__', '__getattribute__')
    if issubclass(cls, bytes) and not issubclass(cls, np.bytes_):
        fields += ('__int__', '__index__', '__float__', '__complex__')
    if _passive_scalar(value, _TEXT_TYPES, fields, None):
        return next(t for t in type.__getattribute__(cls, '__mro__') if id(t) in _TEXT_TYPES)
    return None


def reporting_label_views(value):
    """Return a report array and a callable recovering its original scalar rows.

    Use the callable when comparing mixed families. It reads the selected
    representation, retaining original scalar comparison protocols even when
    common dtype inference would discard them.
    """
    source, target = _label_source_and_target(value, 'score')
    if isinstance(target, _SelectedTemporalObservations) and source is not target:
        # Scoring can replace boxed times with native ticks, even when no
        # shared unit exists and the result still has object dtype.
        pd = sys.modules.get('pandas')
        storage = _pandas_target_array(source)
        categorical = pd is not None and isinstance(storage, pd.Categorical)
        levels = storage.categories._values if categorical else storage
        if storage is None or isinstance(levels, pd.arrays.SparseArray) and levels.dtype.subtype.kind == 'O':
            # A custom projection has already supplied its selected source.
            # Ordinary sparse categories supply only their occupied levels.
            rows = _original_label_vector(source)
            if categorical:
                rows[storage._codes == -1] = pd.NaT
            target = rows.reshape(target.shape)
    return np.asarray(target), partial(_original_label_vector, source)


def is_numeric_label(value):
    """Recognize a real-valued class identifier, including registered numeric subclasses."""
    return isinstance(value, (np.bool_, Decimal)) or _numeric_abc_instance(value, Real)


def comparison_witnesses(rows, *, identify=None):
    """Return unboxed scalar operands and their comparison witnesses.

    Within one equality class, a repeated witness needs no additional
    symmetry or transitivity check. Witness identities are process-local.
    Supply identify when the domain defines its own comparison witnesses.
    """
    values = list(map(_unbox_numeric_array, rows))
    if identify is not None:
        return values, identify
    custom = _custom_comparison_types(values, ())
    text_cache = {}

    def witness(value):
        kind = id(type(value))
        return id(value) if kind in custom and not _sparse_text_fill(value, 'score', text_cache) else kind

    return values, witness


def temporal_class_key(value):
    """Return an exact (domain, ticks) key, None for NaT, or NotImplemented.

    Use scalar comparison for user-defined classes returning NotImplemented.
    A plain Python date denotes a civil day when compared with a native
    datetime. Python-to-Python comparisons retain their own equality.
    """
    pd = sys.modules.get('pandas')
    if _is_temporal_nat(value, pd):
        return None if _is_boxed_nat(value, pd) else NotImplemented
    cls = type(value)
    if cls is date:
        value = np.datetime64(value, 'D')
    elif not (cls is datetime or cls is timedelta or cls is np.datetime64 or cls is np.timedelta64
              or pd is not None and (cls is pd.Timestamp or cls is pd.Timedelta)):
        return NotImplemented
    return _temporal_label_key(value, pd)


def training_classes(target):
    """Return sorted distinct classes of a previously prepared, discrete training vector."""
    return np.unique(_comparison_labels(_discrete_training_labels(target)))


def exact_numeric_operands(values):
    """Return exact comparison operands for a vector of plain numeric scalars.

    Return None if any scalar supplies its own comparison protocol. Callers
    can then preserve that protocol when grouping classes or counting matches.
    """
    if all(id(type(v)) in _PLAIN_REAL_TYPES for v in values):
        return np.fromiter(map(_python_label, values), dtype=object, count=len(values))
    return None
