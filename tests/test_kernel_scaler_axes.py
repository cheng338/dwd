"""Observation labels on both axes of a square training kernel."""
from datetime import date, datetime, timezone
from decimal import Decimal
import pickle

import numpy as np
import pytest
from sklearn.exceptions import NotFittedError
from sklearn.pipeline import make_pipeline
from sklearn.utils.validation import FLOAT_DTYPES, check_array

from dwd.kern_md import KernMD
from dwd.kernel_utils import KernelScaler

pd = pytest.importorskip("pandas")


def _gram(rows, columns):
    n = len(rows)
    values = np.ones((n, n)) + np.diag(np.arange(2., n + 2.) ** 2)
    return pd.DataFrame(values, index=rows, columns=columns)


def _object_ids(values):
    boxed = np.empty(len(values), dtype=object)
    for i, value in enumerate(values):
        boxed[i] = value
    return pd.Index(boxed, dtype=object, tupleize_cols=False)


@pytest.mark.parametrize("axis", ["row", "column", "both"])
def test_pipeline_rejects_permuted_training_observations_before_scaling(axis):
    ids = pd.Index(["r1", "r2", "r3", "r4"])
    gram = _gram(ids, ids)
    y = np.array([-1, -1, 1, 1])
    model = make_pipeline(KernelScaler(), KernMD(kernel="precomputed")).fit(gram, y)
    np.testing.assert_array_equal(model.predict(gram), y)
    np.testing.assert_allclose(model[0].transform(gram).diagonal(), 4.)

    rows = slice(None, None, -1) if axis in ("row", "both") else slice(None)
    columns = slice(None, None, -1) if axis in ("column", "both") else slice(None)
    changed = gram.iloc[rows, columns]
    before = gram.to_numpy(copy=True)
    expected_axis = "column" if axis == "column" else "row"
    with pytest.raises(ValueError, match=expected_axis + " labels"):
        model.predict(changed)
    with pytest.raises(ValueError, match=expected_axis + " labels"):
        model[0].transform(changed, copy=False)
    np.testing.assert_array_equal(gram.to_numpy(), before)
    np.testing.assert_array_equal(model.predict(gram), y)


def test_independent_axis_conventions_and_positional_inputs():
    gram = _gram(pd.RangeIndex(10, 14), ["A", "B", "C", "D"])
    values = gram.to_numpy()
    expected = KernelScaler().fit_transform(values)
    scaler = KernelScaler().fit(gram)
    np.testing.assert_array_equal(scaler.transform(values), expected)
    np.testing.assert_array_equal(scaler.transform(gram.rename_axis("training ID")), expected)
    for changed, axis in ((gram.reset_index(drop=True), "row"),
                          (gram.rename(columns={"A": "other"}), "column")):
        with pytest.raises(ValueError, match=axis + " labels"):
            scaler.transform(changed)

    # Refit and historical models without snapshots both use positional input.
    scaler.fit(values)
    assert not hasattr(scaler, "training_axes_")
    np.testing.assert_array_equal(scaler.transform(gram.reset_index(drop=True)), expected)
    older = KernelScaler().fit(gram)
    del older.training_axes_
    loaded = pickle.loads(pickle.dumps(older))
    np.testing.assert_array_equal(loaded.transform(gram.rename(columns={"A": "other"})), expected)


def test_fixed_fit_axes_are_owned_and_preserve_exact_text_through_pickle():
    labels = np.array([np.str_("a"), np.str_("a\0"), "a\0b", "a\0c"], dtype=object)
    ids = pd.Index(labels, dtype=object, copy=False)
    gram = _gram(ids, ids)
    scaler = KernelScaler().fit(gram)
    names = pd.Index(["a", "a\0", "a\0b", "a\0c"], dtype=object)
    equivalent = gram.set_axis(names, axis=0).set_axis(names, axis=1)
    expected = scaler.transform(equivalent)
    labels[0] = "changed since fit"
    for fitted in (scaler, pickle.loads(pickle.dumps(scaler))):
        np.testing.assert_array_equal(fitted.transform(equivalent), expected)
        with pytest.raises(ValueError, match="row labels"):
            fitted.transform(equivalent.iloc[[1, 0, 2, 3]])
        with pytest.raises(ValueError, match="column labels"):
            fitted.transform(equivalent.iloc[:, [0, 1, 3, 2]])


@pytest.mark.parametrize("ids", [
    pd.RangeIndex(10, 14),
    pd.Index([2**53, 2**53 + 1, 2**53 + 2, 2**53 + 3], dtype="uint64"),
    pd.MultiIndex.from_tuples([("left", 1), ("left", 2), ("right", 1), ("right", 2)]),
])
def test_numeric_and_hierarchical_labels(ids):
    gram = _gram(ids, ids)
    scaler = KernelScaler().fit(gram)
    np.testing.assert_allclose(scaler.transform(gram).diagonal(), 4.)
    with pytest.raises(ValueError, match="row labels"):
        scaler.transform(gram.iloc[::-1])
    with pytest.raises(ValueError, match="column labels"):
        scaler.transform(gram.iloc[:, ::-1])
    # A positive diagonal alone cannot identify a one-axis permutation at fit.
    with pytest.raises(ValueError, match="same training order"):
        scaler.fit_transform(gram.iloc[:, ::-1])
    assert not hasattr(scaler, "training_axes_")
    with pytest.raises(NotFittedError):
        scaler.transform(gram)


@pytest.mark.parametrize("ids", [
    pd.Index(["A", "A", "B", "C"], dtype=object),
    pd.Index([["A"], ["B"], ["C"], ["D"]], dtype=object),
    pd.Index([{"id": "A"}, {"id": "B"}, {"id": "C"}, {"id": "D"}], dtype=object),
])
def test_repeated_or_unhashable_labels_with_active_validator(ids):
    gram = _gram(ids, pd.RangeIndex(4))
    scaler = KernelScaler().fit(gram)
    np.testing.assert_allclose(scaler.transform(gram).diagonal(), 4.)
    with pytest.raises(ValueError, match="row labels"):
        scaler.transform(gram.iloc[::-1])

    gram.columns = ids
    # Some sklearn versions reject duplicate or unhashable DataFrame columns
    # during numerical validation, before a diagonal can be fitted.
    try:
        check_array(gram, dtype=FLOAT_DTYPES)
    except (ValueError, TypeError) as exc:
        with pytest.raises(type(exc)):
            scaler.fit(gram)
    else:
        scaler.fit(gram)
        with pytest.raises(ValueError, match="column labels"):
            scaler.transform(gram.iloc[:, ::-1])
        with pytest.raises(ValueError, match="same training order"):
            scaler.fit(gram.iloc[::-1])
    assert not hasattr(scaler, "training_axes_")


def test_hierarchical_missing_level_does_not_round_large_integer_ids():
    def ids(large):
        return pd.MultiIndex(levels=[pd.Index([large], dtype="uint64"), ["a", "b"]],
                             codes=[[0, -1], [0, 1]])

    gram = _gram(ids(2**53 + 1), ["one", "two"])
    scaler = pickle.loads(pickle.dumps(KernelScaler().fit(gram)))
    np.testing.assert_allclose(scaler.transform(gram).diagonal(), 2.)
    with pytest.raises(ValueError, match="row labels"):
        scaler.transform(gram.set_axis(ids(2**53), axis=0))


@pytest.mark.parametrize("kind", ["datetime64", "timedelta64"])
def test_shared_temporal_axes_match_exact_instants_across_units(kind):
    days = np.arange(1, 5).astype(kind + "[D]")
    fine = days.astype(kind + "[h]")
    rows = pd.Index(list(days), dtype=object)
    columns = pd.Index(list(fine), dtype=object)
    gram = _gram(rows, columns)
    scaler = KernelScaler().fit(gram)
    expected = scaler.transform(gram)
    np.testing.assert_array_equal(scaler.transform(gram.set_axis(columns)), expected)
    with pytest.raises(ValueError, match="same training order"):
        scaler.fit_transform(gram.iloc[:, ::-1])


def test_distinct_civil_date_naive_and_aware_datetimes_remain_distinct_ids():
    ids = pd.Index([date(2020, 1, 1), datetime(2020, 1, 1),
                    datetime(2020, 1, 1, tzinfo=timezone.utc)], dtype=object)
    gram = _gram(ids, pd.RangeIndex(3))
    fitted = pickle.loads(pickle.dumps(KernelScaler().fit(gram)))
    np.testing.assert_allclose(fitted.transform(gram).diagonal(), 3.)
    for order in ([1, 0, 2], [0, 2, 1]):
        with pytest.raises(ValueError, match="row labels"):
            fitted.transform(gram.iloc[order])


@pytest.mark.parametrize("nested", [False, True])
def test_owned_array_valued_row_labels(nested):
    def frame(arrays):
        labels = np.empty(len(arrays), dtype=object)
        for i, array in enumerate(arrays):
            labels[i] = {"id": array, "name": np.str_("row\0")} if nested else array
        return _gram(pd.Index(labels, dtype=object), pd.RangeIndex(len(arrays)))

    arrays = [np.array([i, 11 - i]) for i in range(4)]
    gram = frame(arrays)
    pristine = frame([v.copy() for v in arrays])
    scaler = KernelScaler().fit(gram)
    expected = scaler.transform(gram)
    before = gram.to_numpy(copy=True)
    arrays[0][0] = 99
    reshaped = frame([np.array([i, 11 - i]).reshape(1, 2) for i in range(4)])
    for model in (scaler, pickle.loads(pickle.dumps(scaler))):
        np.testing.assert_array_equal(model.transform(pristine), expected)
        for changed in (gram, reshaped, pristine.iloc[::-1]):
            with pytest.raises(ValueError, match="row labels"):
                model.transform(changed, copy=False)
        np.testing.assert_array_equal(gram.to_numpy(), before)


@pytest.mark.parametrize("missing", ["real", "imaginary"])
def test_missing_complex_component_preserves_the_other_component(missing):
    labels = [complex(np.nan, i) if missing == "real" else complex(i, np.nan) for i in range(4)]
    gram = _gram(_object_ids(labels), pd.RangeIndex(4))
    y = np.array([-1, -1, 1, 1])
    model = make_pipeline(KernelScaler(), KernMD(kernel="precomputed")).fit(gram, y)
    for fitted in (model, pickle.loads(pickle.dumps(model))):
        np.testing.assert_array_equal(fitted.predict(gram), y)
        with pytest.raises(ValueError, match="row labels"):
            fitted.predict(gram.iloc[::-1])


def test_decimal_nan_sign_and_payload_identify_training_rows_and_columns():
    def ids():
        return _object_ids([Decimal(s) for s in ("NaN17", "-NaN29", "-NaN17", "NaN29")])

    y = np.array([-1, -1, 1, 1])
    model = make_pipeline(KernelScaler(), KernMD(kernel="precomputed")).fit(_gram(ids(), ids()), y)
    fitted = pickle.loads(pickle.dumps(model))
    gram = _gram(ids(), ids())
    np.testing.assert_array_equal(fitted.predict(gram), y)
    # The swapped rows differ only in sign, and the swapped columns only in payload.
    rows = gram.iloc[[2, 1, 0, 3]]
    columns = gram.iloc[:, [3, 1, 2, 0]]
    for changed, axis in ((rows, "row"), (columns, "column")):
        before = changed.to_numpy(copy=True)
        with pytest.raises(ValueError, match=axis + " labels"):
            fitted.predict(changed)
        with pytest.raises(ValueError, match=axis + " labels"):
            fitted[0].transform(changed, copy=False)
        np.testing.assert_array_equal(changed.to_numpy(), before)
    with pytest.raises(ValueError, match="same training order"):
        fitted[0].fit(columns)
    with pytest.raises(NotFittedError):
        fitted[0].transform(gram)


def test_signaling_decimal_row_ids_and_finite_decimal_equality():
    # DataFrame validation accepts signaling NaNs as row labels on both supported stacks.
    rows = _object_ids([Decimal(s) for s in ("NaN17", "sNaN17", "1.00", "2.0")])
    gram = _gram(rows, pd.RangeIndex(4))
    scaler = pickle.loads(pickle.dumps(KernelScaler().fit(gram)))
    equivalent = gram.set_axis(_object_ids([Decimal("NaN17"), Decimal("sNaN17"), 1, Decimal("2.00")]))
    np.testing.assert_allclose(scaler.transform(equivalent).diagonal(), 4.)
    switched = equivalent.set_axis(equivalent.index.take([1, 0, 2, 3]))
    with pytest.raises(ValueError, match="row labels"):
        scaler.transform(switched)


def test_old_missing_float_keys_require_a_labeled_refit():
    gram = _gram(pd.Index([-np.inf, np.inf], dtype=object), ["one", "two"])
    scaler = KernelScaler().fit(gram)
    # Older fits could record either NaNs or signed infinities under these keys.
    _, columns = scaler.training_axes_
    scaler.training_axes_ = ((("missing", float), ("missing", float)), columns)
    loaded = pickle.loads(pickle.dumps(scaler))
    renamed = gram.iloc[::-1].set_axis([np.nan, np.nan])
    for query in (gram, renamed):
        before = query.to_numpy(copy=True)
        with pytest.raises(ValueError, match="row labels"):
            loaded.transform(query, copy=False)
        np.testing.assert_array_equal(query.to_numpy(), before)
    loaded.fit(gram)
    np.testing.assert_allclose(loaded.transform(gram).diagonal(), 2.)
    with pytest.raises(ValueError, match="row labels"):
        loaded.transform(renamed)


@pytest.mark.parametrize("kind", ["index", "series", "nullable", "record"])
def test_vector_and_record_ids_own_and_compare_contents(kind):
    def item(i):
        values = [i, i + 11]
        if kind == "index":
            return pd.Index(values)
        if kind == "series":
            return pd.Series(values, index=["left", "right"], name="ID")
        if kind == "nullable":
            return pd.array(values, dtype="Int64")
        return np.array([(values, i)], dtype=[("vector", "i8", (2,)), ("n", "i8")])[0]

    labels = [item(i) for i in range(4)]
    gram = _gram(_object_ids(labels), pd.RangeIndex(4))
    fitted = pickle.loads(pickle.dumps(KernelScaler().fit(gram)))
    expected = fitted.transform(gram)
    before = gram.to_numpy(copy=True)
    with pytest.raises(ValueError, match="row labels"):
        fitted.transform(gram.iloc[::-1], copy=False)
    np.testing.assert_array_equal(gram.to_numpy(), before)
    if kind == "series":
        labels[0].iloc[0] = -1
    elif kind == "nullable":
        labels[0][0] = -1
    elif kind == "record":
        labels[0]["vector"][0] = -1
    changed = gram if kind != "index" else gram.set_axis(_object_ids([item(5), *labels[1:]]))
    with pytest.raises(ValueError, match="row labels"):
        fitted.transform(changed)
    np.testing.assert_array_equal(fitted.transform(gram.set_axis(_object_ids([item(i) for i in range(4)]))),
                                  expected)


def test_interval_endpoints_compare_without_rounding_and_include_closure():
    large = 2**53
    ids = pd.IntervalIndex.from_arrays(np.array([large + 1, large + 5], dtype="uint64"),
                                       np.array([large + 3, large + 7], dtype="uint64"))
    frame = _gram(ids, pd.RangeIndex(2))
    rounded = pd.IntervalIndex.from_arrays(ids.left.astype(float), ids.right.astype(float))
    scaler = KernelScaler().fit(frame)
    for changed in (rounded, ids.set_closed("left")):
        with pytest.raises(ValueError, match="row labels"):
            scaler.transform(frame.set_axis(changed))


def test_other_object_ids_require_scalar_boolean_equality():
    class ObjectLabel:
        def __init__(self, number):
            self.number = number

        def __eq__(self, other):
            if not isinstance(other, ObjectLabel):
                return False
            if self.number == other.number:
                return True
            return np.array([True])

    ids = _object_ids([ObjectLabel(1), ObjectLabel(2)])
    gram = _gram(ids, ["left", "right"])
    fitted = KernelScaler().fit(gram)
    np.testing.assert_allclose(fitted.transform(gram).diagonal(), 2.)
    with pytest.raises(ValueError, match="scalar boolean equality"):
        fitted.transform(gram.iloc[::-1], copy=False)


@pytest.mark.parametrize("kind", ["dictionary", "set"])
def test_collisions_within_unordered_label_raise_before_scaling(kind):
    left, right = float("nan"), float("nan")
    ambiguous = {left: 1, right: 2} if kind == "dictionary" else {left, right}
    assert len(ambiguous) == 2
    good = _gram(_object_ids(["one", "two"]), ["A", "B"])
    changed = good.set_axis(_object_ids([ambiguous, "two"]))
    model = KernelScaler().fit(good)
    before = changed.to_numpy(copy=True)
    with pytest.raises(ValueError, match=kind + " label contains indistinguishable"):
        model.transform(changed, copy=False)
    np.testing.assert_array_equal(changed.to_numpy(), before)
    with pytest.raises(ValueError, match=kind + " label contains indistinguishable"):
        model.fit(changed)
    with pytest.raises(NotFittedError):
        model.transform(good)


def test_civil_date_training_axis_correspondence_and_ambiguous_projection():
    days = np.arange(4).astype("datetime64[D]")
    rows = _object_ids(days.tolist())
    columns = _object_ids(days)
    gram = _gram(rows, columns)
    scaler = KernelScaler().fit(gram)
    np.testing.assert_allclose(scaler.transform(gram).diagonal(), 4.)
    with pytest.raises(ValueError, match="same training order"):
        scaler.fit(gram.iloc[:, ::-1])
    with pytest.raises(ValueError, match="row labels"):
        KernelScaler().fit(gram).transform(gram.set_axis(columns))
    # A civil date and the instant at its midnight are two exact IDs. An
    # all-instant axis cannot identify which one belongs in each position.
    mixed = _object_ids([rows[0], columns[0], rows[1], rows[2]])
    ambiguous = _object_ids([columns[0], columns[0], columns[1], columns[2]])
    with pytest.raises(ValueError, match="same training order"):
        scaler.fit(_gram(ambiguous, mixed))
    np.testing.assert_allclose(scaler.fit_transform(_gram(mixed, mixed)).diagonal(), 4.)


def test_frame_labels_must_describe_the_converted_square_matrix():
    class ConvertedFrame(pd.DataFrame):
        def __array__(self, dtype=None, copy=None):
            return np.asarray(values, dtype=dtype)

    values = np.array([[2., 1.], [1., 8.]])
    scaler = KernelScaler().fit(pd.DataFrame(values))
    wrong = ConvertedFrame(np.eye(3))
    before = values.copy()
    with pytest.raises(ValueError, match="row labels"):
        scaler.transform(wrong, copy=False)
    np.testing.assert_array_equal(values, before)
    with pytest.raises(ValueError, match="labels must match the converted"):
        scaler.fit(wrong)
    assert not hasattr(scaler, "training_axes_")
