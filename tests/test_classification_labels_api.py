"""Contracts used by classifiers consuming the public DWD label helpers."""

import pickle

import numpy as np
import pytest
from scipy.sparse import csr_matrix
from sklearn.base import BaseEstimator
from sklearn.exceptions import DataConversionWarning

from dwd.labels import (
    ExactLabelClassifierMixin, classification_accuracy_targets, comparison_labels,
    label_accuracy_score, prepare_classification_target,
    validate_dense_classification_data,
)


def test_exact_mixin_keeps_legacy_pickle_and_weighted_score():
    legacy = b"cdwd._validation\nExactLabelClassifierMixin\n."
    assert pickle.loads(legacy) is ExactLabelClassifierMixin
    assert pickle.loads(pickle.dumps(ExactLabelClassifierMixin)) is ExactLabelClassifierMixin

    class Predictions(ExactLabelClassifierMixin):
        def predict(self, X):
            return np.array([2**53 + 1, 2**53], dtype=np.uint64)

    truth = np.array([2**53, 2**53], dtype=np.float64)
    assert Predictions().score(None, truth, sample_weight=[3, 1]) == 0.25


def test_prepared_column_retains_adjacent_ids_through_dense_validation():
    estimator = BaseEstimator()
    rows = np.array([np.float64(2**53), np.uint64(2**53 + 1)], dtype=object)[:, None]
    prepared = prepare_classification_target(rows)
    with pytest.warns(DataConversionWarning):
        X, y = validate_dense_classification_data(estimator, [[0, 1], [2, 3]], prepared)
    assert X.dtype == np.float64
    assert estimator.n_features_in_ == 2
    assert y.shape == (2,)
    assert list(map(int, comparison_labels(y))) == [2**53, 2**53 + 1]


def test_preparation_supplies_native_ids_for_a_nested_classifier():
    class Integer(np.int64):
        pass

    # A nested sklearn classifier needs native numeric IDs for this boxed
    # input, even though DWD estimators can fit the original representatives.
    rows = np.array([Integer(4), Integer(5)], dtype=object)
    prepared = prepare_classification_target(rows)
    _, checked = validate_dense_classification_data(BaseEstimator(), [[0], [1]], prepared)
    assert checked.dtype.kind in "iu"
    assert checked.tolist() == [4, 5]


def test_comparison_preserves_distinct_string_ids():
    names = ["id", "id\0", "id\0A", "id\0B", "id"]
    dtype = np.dtypes.StringDType() if hasattr(np.dtypes, "StringDType") else object
    rows = np.array(names, dtype=dtype)
    compared = comparison_labels(rows)
    assert compared.tolist() == names
    classes = np.unique(compared)
    assert classes.tolist() == names[:4]
    assert (compared == classes[1:2]).tolist() == [False, True, False, False, False]


@pytest.mark.parametrize("X, rows, error", [
    (csr_matrix([[0], [1]]), [0, 1], TypeError),
    ([[1, 2], [3, 4]], None, ValueError),
    ([[1, 2], [3, 4]], "no_validation", ValueError),
    ("no_validation", [0, 1], (ValueError, TypeError)),
    ([[0], [1]], [0], ValueError),
    ([[0], [1]], [0.25, 1.75], ValueError),
])
def test_dense_classification_validation_rejects_invalid_data(X, rows, error):
    with pytest.raises(error):
        validate_dense_classification_data(BaseEstimator(), X, prepare_classification_target(rows))



def test_exact_accuracy_domain_preserves_large_discrete_ids():
    integers = np.array([2**53, 2**53 + 1], dtype=np.uint64)
    rounded = integers.astype(float)
    boxed = np.array(integers.tolist(), dtype=object)
    for truth, guesses in ((integers, rounded), (rounded, integers),
                           (boxed, rounded), (rounded, boxed)):
        left, right = classification_accuracy_targets(truth, guesses)
        assert (left == right).tolist() == [True, False]
        assert label_accuracy_score(truth, guesses, sample_weight=[3, 1]) == .75
    with pytest.raises(ValueError):
        label_accuracy_score(integers, [0.5, 1.5])
    with pytest.raises(ValueError):
        label_accuracy_score(boxed, integers[:1])


def test_prediction_accuracy_respects_temporal_units_and_missing_rows():
    days = np.array(["2001-01-01", "2001-01-02", "NaT"], dtype="datetime64[D]")
    truth = np.array(list(days), dtype=object)
    guesses = days.astype("datetime64[ns]")
    left, right = classification_accuracy_targets(truth, guesses)
    assert (left == right).tolist() == [True, True, False]
    assert label_accuracy_score(truth, guesses, sample_weight=[1, 1, 2]) == .5
    with pytest.raises(ValueError, match="incompatible units"):
        label_accuracy_score(np.array([1], dtype="timedelta64[M]"),
                             np.array([30], dtype="timedelta64[D]"))


def test_snapshot_and_report_views_preserve_selected_text_rows():
    from dwd.label_reporting import reporting_label_views, snapshot_classification_target

    class SelectRows(list):
        def __iter__(self):
            calls.append("iter")
            return iter(["word", "word\0"])

    calls = []
    rows = SelectRows([1, 2])
    assert list(snapshot_classification_target(rows)) == ["word", "word\0"]
    assert calls == ["iter"]
    calls.clear()
    target, original = reporting_label_views(rows)
    assert list(target) == list(original()) == ["word", "word\0"]
    assert calls == ["iter"]
    with pytest.raises(ValueError, match="mode"):
        snapshot_classification_target(rows, mode="unknown")


def test_temporal_report_keys_and_native_missing_classes():
    from datetime import date
    from dwd.label_reporting import temporal_class_key

    first = np.datetime64("2000-01-01", "D")
    assert temporal_class_key(date(2000, 1, 1)) == temporal_class_key(first)
    assert temporal_class_key(first) == temporal_class_key(first.astype("datetime64[ns]"))
    assert temporal_class_key(np.timedelta64(1, "M")) != temporal_class_key(np.timedelta64(30, "D"))
    assert temporal_class_key(np.datetime64("NaT", "ns")) is None

    class CustomDate(date):
        pass

    assert temporal_class_key(CustomDate(2000, 1, 1)) is NotImplemented


def test_numeric_reporting_union_and_scalar_identity():
    from dwd.label_reporting import exact_numeric_operands, text_label_base, training_classes

    integers = np.array([2**53 + 1], dtype=np.uint64)
    joined = np.concatenate((integers, integers.astype(float)), dtype=object)
    assert exact_numeric_operands(joined).tolist() == [2**53 + 1, 2**53]
    assert exact_numeric_operands(["word"]) is None
    with pytest.raises(ValueError):
        training_classes(np.array([.5, 1.5]))

    class Inherited(bytes):
        pass

    class Active(bytes):
        def __eq__(self, other):
            raise AssertionError("identity must not run this comparator")

    assert text_label_base(Inherited(b"1")) is bytes
    assert text_label_base(Active(b"1")) is None


def test_exact_matches_check_alignment_and_project_custom_sources_once():
    from dwd.label_reporting import exact_label_matches

    class Rows:
        def __init__(self, rows):
            self.rows = rows
            self.reads = 0

        def __array__(self, dtype=None, copy=None):
            self.reads += 1
            assert self.reads == 1
            return np.array(self.rows, dtype=object if dtype is None else dtype)

    assert exact_label_matches([1, 2, 1], [1]).tolist() == [True, False, True]
    assert exact_label_matches([], []).tolist() == []
    assert exact_label_matches([], [1]).tolist() == []
    for values, labels in (([1], [1, 2]), ([1, 2, 3], [1, 2]), ([1], [])):
        with pytest.raises(ValueError, match="number of values"):
            exact_label_matches(values, labels)
    unused = Rows(["not consulted"])
    assert exact_label_matches([1, 2], [2, 2], value_source=unused).tolist() == [False, True]
    assert unused.reads == 0

    truth, guesses = Rows(["a", "b"]), Rows(["a", "c"])
    assert exact_label_matches(["x", "x"], ["y", "y"], value_source=truth,
                               label_source=guesses).tolist() == [True, False]
    assert truth.reads == guesses.reads == 1
    for name, values, labels, rows in (
            ("value", ["x", "y"], ["x"], ["x"]),
            ("label", ["x", "y"], ["x"], ["x", "y"]),
            ("label", ["x", "y"], ["x", "y"], ["x"])):
        source = Rows(rows)
        with pytest.raises(ValueError, match=name + " source"):
            exact_label_matches(values, labels, **{name + "_source": source})
        assert source.reads == 1


@pytest.mark.parametrize("base", [str, bytes, np.str_, np.bytes_])
def test_text_base_uses_the_actual_type_without_class_descriptor(base):
    from dwd.label_reporting import text_label_base

    class Text(base):
        @property
        def __class__(self):
            raise AssertionError("a label's __class__ descriptor was called")

    assert text_label_base(Text("id" if issubclass(base, str) else b"id")) is base
