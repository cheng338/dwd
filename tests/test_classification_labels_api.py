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


def test_projected_extreme_ids_preserve_direct_fits_and_saved_targets():
    pd = pytest.importorskip("pandas")
    from dwd.gen_dwd import GenDWD
    from dwd.kern_md import KernMD
    from dwd.label_reporting import snapshot_classification_target, training_classes

    maximum = np.finfo(float).max
    ordinary = np.array([0] * 6 + [1] * 2)
    values = np.where(ordinary, maximum, -maximum)
    X = np.array([[-3.], [-2.], [-1.5], [-1.], [-.75], [-.5], [1.], [2.]])

    class Projected(pd.Series):
        def __array__(self, dtype=None, copy=None):
            return values

    supplied = Projected(np.zeros(len(X)))
    classes = [-int(maximum), int(maximum)]
    with np.errstate(all="raise"):
        snapshot = snapshot_classification_target(supplied, mode="fit")
        assert all(type(v) is int for v in snapshot)
        assert training_classes(snapshot).tolist() == classes
        for rows in (supplied, snapshot):
            prepared = prepare_classification_target(rows)
            _, checked = validate_dense_classification_data(BaseEstimator(), X, prepared)
            assert checked.tolist() == [classes[j] for j in ordinary]
            for make in (KernMD, GenDWD):
                fit = make().fit(X, rows)
                assert fit.classes_.dtype == object
                assert all(type(v) is int for v in fit.classes_)
                assert fit.classes_.tolist() == classes
                predicted = make().fit(X, ordinary).predict(X)
                assert fit.predict(X).tolist() == [classes[j] for j in predicted]


def test_kernel_dwd_validation_uses_exact_extreme_training_and_held_labels():
    from dwd.gen_kern_dwd import KernGDWD

    X = np.array([[-3.], [-2.], [-1.5], [-1.], [-.75], [-.5], [1.], [2.]])
    classes = np.array([-np.finfo(float).max, np.finfo(float).max])
    codes = np.array([0] * 6 + [1] * 2)
    options = dict(stopping="validation", max_iter=5)
    with np.errstate(all="raise"):
        control = KernGDWD(**options).fit(X, codes, validation_data=(X, codes))
        fitted = KernGDWD(**options).fit(X, classes[codes], validation_data=(X, classes[codes]))
        assert fitted.returned_iteration_ == control.returned_iteration_
        np.testing.assert_array_equal(fitted.decision_function(X), control.decision_function(X))
        np.testing.assert_array_equal(fitted.predict(X), classes[control.predict(X)])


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


@pytest.mark.parametrize("scalar", [np.datetime64, np.timedelta64])
@pytest.mark.parametrize("representative", ["python", "pandas", "numpy"])
def test_public_accuracy_counts_refitted_temporal_predictions(scalar, representative):
    from dwd.kern_md import KernMD

    native = np.array([1, 3, 1, 3], dtype=scalar(0, "us").dtype)
    if representative == "python":
        training = native.astype(object)
    elif representative == "pandas":
        pd = pytest.importorskip("pandas")
        box = pd.Timestamp if scalar is np.datetime64 else pd.Timedelta
        training = np.fromiter(map(box, native), dtype=object)
    else:
        training = np.fromiter(native, dtype=object)
    X = np.array([[-1.], [1.]] * 2)
    predictions = KernMD().fit(X, training).predict(X)
    truth = native.astype(scalar(0, "ns").dtype)
    assert label_accuracy_score(truth, predictions) == 1.
    truth[1] += np.timedelta64(1, "ns")
    truth[-1] = scalar("NaT", "ns")
    left, right = classification_accuracy_targets(truth, predictions)
    assert (left == right).tolist() == [True, False, True, False]
    assert label_accuracy_score(truth, predictions, sample_weight=[1, 2, 4, 8]) == 5 / 15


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


def test_scoring_snapshot_owns_selected_pandas_values_and_original_scalar_types():
    import pandas as pd
    from dwd.label_reporting import reporting_label_views, snapshot_scoring_target

    supplied = np.fromiter([np.int32(6), 7], dtype=object)
    reads = []

    class Selected(pd.Series):
        def __array__(self, dtype=None, copy=None):
            reads.append(1)
            return supplied

    observed = snapshot_scoring_target(Selected([90, 91]))
    supplied[:] = 0
    assert label_accuracy_score(observed, [6, 7]) == 1.
    target, original = reporting_label_views(observed)
    assert target.tolist() == [6, 7]
    assert list(map(type, original())) == [np.int32, int]
    assert reads == [1]


@pytest.mark.parametrize("carrier", ["array", "series", "index", "frame"])
def test_scoring_snapshot_preserves_temporal_categorical_validation(carrier):
    import pandas as pd
    from dwd.label_reporting import snapshot_scoring_target

    dates = np.array(["2000-01-01", "2001-01-01"], dtype="datetime64[ns]")
    labels = pd.Categorical.from_codes([0, 1], categories=pd.DatetimeIndex(dates))
    truth = {"array": labels, "series": pd.Series(labels), "index": pd.CategoricalIndex(labels),
             "frame": pd.DataFrame({"observed": labels})}[carrier]
    stored = snapshot_scoring_target(truth)
    native = dates.astype("datetime64[D]")
    boxed = np.fromiter(native, dtype=object)
    assert label_accuracy_score(truth, native) == 1.
    assert label_accuracy_score(stored, native) == 1.
    for value in (truth, stored):
        with pytest.raises(ValueError):
            label_accuracy_score(value, boxed)
    dates[:] = np.datetime64("2005-01-01")
    assert label_accuracy_score(stored, native) == 1.


@pytest.mark.parametrize("column", [False, True])
@pytest.mark.parametrize("domain", ["numeric", "datetime", "duration"])
def test_sequence_snapshot_preserves_exact_class_values(domain, column):
    from dwd.label_reporting import snapshot_classification_target

    if domain == "numeric":
        rows = [float(2**53), 2**53 + 1]
        expected = np.array([2**53, 2**53 + 1], dtype=np.uint64)
    else:
        scalar = np.datetime64 if domain == "datetime" else np.timedelta64
        # Promoting the second observation to picoseconds overflows int64.
        rows = [scalar(1000, 'ps'), scalar(2**61 + 1, 'ns')]
        expected = np.array([1, 2**61 + 1], dtype=scalar(0, 'ns').dtype)
    if column:
        rows = [[value] for value in rows]
    for mode in ('observations', 'fit', 'score'):
        target = np.array(snapshot_classification_target(rows, mode=mode), copy=True)
        assert target.shape == ((2, 1) if column else (2,))
        assert label_accuracy_score(target, expected) == label_accuracy_score(rows, expected) == 1.
        assert label_accuracy_score(target, expected[::-1]) == 0.


def test_dense_snapshot_checks_the_selected_pandas_array_once():
    import pandas as pd
    from dwd.label_reporting import snapshot_classification_target

    class Projected(pd.Series):
        def __array__(self, dtype=None, copy=None):
            reads.append(1)
            return supplied

    reads = []
    original = Projected([0, 1, 0])
    for supplied in (np.array([0, 1, 0]), np.array([2**63, 2**63 + 4096], dtype=float),
                     np.array([np.uint64(2**53 + 1), 0], dtype=object)):
        normal = snapshot_classification_target(original)
        guarded = snapshot_classification_target(original, require_unmasked_pandas=True)
        assert reads == [1, 1]
        assert guarded.dtype == normal.dtype
        np.testing.assert_array_equal(guarded, normal)
        reads.clear()
    supplied = np.ma.array([0, 1, 0], mask=[0, 1, 0])
    np.testing.assert_array_equal(snapshot_classification_target(original), supplied.data)
    with pytest.raises(np.ma.MaskError, match='Masked pandas labels'):
        snapshot_classification_target(original, require_unmasked_pandas=True)
    assert reads == [1, 1]


def test_dense_snapshot_preserves_inherited_and_delegated_pandas_sparse_labels():
    import pandas as pd
    from dwd.label_reporting import snapshot_classification_target

    class Inherited(pd.Series):
        pass

    class Delegated(pd.Series):
        def __array__(self, dtype=None, copy=None):
            reads.append(1)
            return super().__array__(dtype)

    ids = [0, 2**53, 2**53 + 1] * 2
    sparse = pd.arrays.SparseArray(np.array(ids, dtype=np.uint64), fill_value=0.)
    # pandas validates category uniqueness before DWD sees the input.
    # Keep the two wide IDs distinct during this independent construction.
    levels = pd.arrays.SparseArray(np.array(ids[:3], dtype=np.uint64), fill_value=np.uint64(0))
    categorical = pd.Categorical.from_codes([0, 1, 2] * 2, categories=pd.Index(levels))
    for data in (sparse, categorical):
        for cls in (pd.Series, Inherited, Delegated):
            source = cls(data)
            reads = []
            normal = snapshot_classification_target(source)
            guarded = snapshot_classification_target(source, require_unmasked_pandas=True)
            assert guarded.dtype == normal.dtype
            np.testing.assert_array_equal(guarded, normal)
            if cls is Delegated:
                assert reads == [1, 1]


def test_snapshot_checks_selected_pandas_array_interface_validity_once():
    import pandas as pd
    from dwd.label_reporting import snapshot_classification_target

    class Readings(pd.Series):
        @property
        def __array_interface__(self):
            reads.append(1)
            return {**values.__array_interface__, 'mask': validity}

    values = np.array([0, 1, 1])
    source = Readings(values)
    for validity in (np.array([True, False, True]), np.array(True), None):
        reads = []
        np.testing.assert_array_equal(snapshot_classification_target(source), values)
        if validity is None:
            np.testing.assert_array_equal(snapshot_classification_target(source, require_unmasked_pandas=True), values)
        else:
            with pytest.raises(np.ma.MaskError, match='Masked pandas labels'):
                snapshot_classification_target(source, require_unmasked_pandas=True)
        assert reads == [1, 1]


def test_guarded_pandas_snapshot_follows_selected_extension_interface():
    import pandas as pd
    from dwd.label_reporting import snapshot_classification_target

    class InstrumentReadings(pd.arrays.IntegerArray):
        @property
        def __array_interface__(self):
            reads.append(1)
            return {**values.__array_interface__, 'mask': valid}

    class DenseControl(pd.Series):
        def __array__(self, dtype=None, copy=None):
            return values

    values = np.array([0, 1, 2])
    valid = np.array([True, False, True])
    data = InstrumentReadings(values, np.zeros(3, dtype=bool))
    reads = []
    for source in (data, pd.Series(data), pd.DataFrame({'reading': data}), DenseControl(data)):
        reads.clear()
        normal = snapshot_classification_target(source)
        # pandas' frame and Series paths vary by version. The guard must
        # follow the getter actually used by this public carrier.
        count = len(reads)
        if source is data:
            assert count == 1
        if isinstance(source, DenseControl):
            assert count == 0
        reads.clear()
        if count:
            with pytest.raises(np.ma.MaskError, match='Masked pandas labels'):
                snapshot_classification_target(source, require_unmasked_pandas=True)
        else:
            np.testing.assert_array_equal(snapshot_classification_target(source, require_unmasked_pandas=True), normal)
        assert len(reads) == count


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
