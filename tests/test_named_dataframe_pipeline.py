"""Check the public DataFrame guard before scaling and after serialization."""
from contextlib import ExitStack
from decimal import Decimal
from pathlib import Path
import pickle
import subprocess
import sys
from tempfile import TemporaryDirectory
from textwrap import dedent
import warnings

import joblib
import numpy as np
import pytest
import sklearn
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dwd.kern_md import KernMD
from dwd.kernel_utils import KernelScaler

pd = pytest.importorskip("pandas")
from dwd.preprocessing import NamedColumns

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "named_dataframe_pipeline.py"


class CalibratedFrame(pd.DataFrame):
    _metadata = ["gain"]

    def __array__(self, *args, **kwargs):
        return super().__array__(*args, **kwargs) * self.gain


class IndexedFrame(pd.DataFrame):
    """A frame subclass with pandas' usual value conversion."""


class BucketedReading(np.int64):
    def item(self):
        return np.int64.item(self) // 10


@pytest.fixture
def guard():
    return NamedColumns()


@pytest.fixture(params=["dwd", "ensemble"])
def classifier(request):
    if request.param == "dwd":
        return KernMD(kernel="linear")
    ensemble = pytest.importorskip("ensemble_dwd")
    return ensemble.EnsembleKernelDWD(M=1, theta=1., sv_selection_ratio=1.,
                                      stopping="fixed", max_iter=3, random_state=7)


def test_canonical_labels_are_exact_and_independent_of_the_input(guard):
    names = np.array(["signal", np.str_("signal\0")], dtype=object)
    frame = pd.DataFrame({"a": pd.array([1, None], dtype="Int64"),
                          "b": pd.array([None, 0.5], dtype="Float64")}, index=["r2", "r1"])
    frame.columns = pd.Index(names, dtype=object, copy=False, name="measure")
    canonical = guard.fit_transform(frame)

    assert guard.column_names_ == ("signal", "signal\0")
    assert guard.n_features_in_ == 2
    guard.feature_names_in_[0] = "changed"
    assert list(guard.get_feature_names_out()) == ["signal", "signal\0"]
    assert list(canonical.columns) == ["signal", "signal\0"]
    assert all(type(name) is str for name in canonical.columns)
    assert type(frame.columns[1]) is np.str_
    assert canonical.columns.name == frame.columns.name
    pd.testing.assert_frame_equal(canonical, frame.set_axis(canonical.columns, axis=1))
    assert not np.shares_memory(canonical.columns.to_numpy(), names)
    names[:] = names[::-1].copy()
    assert list(canonical.columns) == ["signal", "signal\0"]
    with pytest.raises(ValueError):
        guard.transform(frame.set_axis(names, axis=1))


def test_fit_refit_and_invalid_queries(guard):
    frame = pd.DataFrame([[1., 2.]], columns=["one", "two"])
    with pytest.raises(NotFittedError):
        guard.transform(frame)
    guard.fit(frame)
    for columns in (["two", "one"], ["one", "renamed"], ["one"], ["one", "two", "three"]):
        with pytest.raises(ValueError):
            guard.transform(pd.DataFrame([range(len(columns))], columns=columns))
    for invalid, error in ((frame.to_numpy(), TypeError),
                           (frame.set_axis([np.str_("one"), 2], axis=1), TypeError),
                           (frame.set_axis(["one", np.str_("one")], axis=1), ValueError)):
        with pytest.raises(error):
            guard.transform(invalid)
        with pytest.raises(error):
            clone(guard).fit(invalid)
    guard.fit(frame.iloc[:, ::-1])
    assert guard.column_names_ == ("two", "one")
    with pytest.raises(ValueError):
        guard.transform(frame)
    with pytest.raises(NotFittedError):
        clone(guard).transform(frame)
    with pytest.raises(TypeError):
        guard.fit(frame.to_numpy())
    with pytest.raises(NotFittedError):
        guard.transform(frame)


@pytest.mark.parametrize("output", ["default", "pandas"])
def test_integer_ids_are_exact_independent_and_interchangeable_across_integer_types(output):
    # The first two IDs collapse to the same float. The last is too large for uint64.
    labels = np.array([np.uint64(2**63), np.uint64(2**63 + 1), np.int8(-5), 2**100], dtype=object)
    frame = pd.DataFrame([[1, 2, 3, 4]], columns=pd.Index(labels, dtype=object, copy=False, name="id"))
    guard = NamedColumns(labels="integer").set_output(transform=output)
    checked = guard.fit_transform(frame)
    expected = (2**63, 2**63 + 1, -5, 2**100)
    assert guard.column_names_ == expected
    assert guard.n_features_in_ == 4
    assert not hasattr(guard, "feature_names_in_")
    assert list(guard.get_feature_names_out()) == ["x0", "x1", "x2", "x3"]
    output_columns = tuple(guard.get_feature_names_out()) if output == "pandas" else expected
    assert tuple(checked.columns) == output_columns
    if output == "default":
        assert checked.columns.name == "id"
    assert list(map(type, frame.columns)) == [np.uint64, np.uint64, np.int8, int]
    assert not np.shares_memory(checked.columns.to_numpy(), labels)

    query = frame.set_axis(pd.Index(expected, dtype=object), axis=1)
    np.testing.assert_array_equal(guard.transform(query), frame)
    with pytest.raises(ValueError):
        guard.transform(query.iloc[:, [1, 0, 2, 3]])
    labels[0] = np.uint64(2**63 + 2)
    assert tuple(checked.columns) == output_columns
    assert guard.column_names_ == expected
    with pytest.raises(ValueError):
        guard.transform(query.set_axis(pd.Index(labels, dtype=object), axis=1))


@pytest.mark.parametrize("start", [2**63, -(2**80)])
def test_scaling_integer_range_ids_beyond_int64(start):
    ids = pd.RangeIndex(start, start + 2, name="channel")
    frame = pd.DataFrame([[1., 4.], [3., 2.]], columns=ids)
    pipe = make_pipeline(NamedColumns(labels="integer"), StandardScaler())
    np.testing.assert_array_equal(pipe.fit_transform(frame), StandardScaler().fit_transform(frame.to_numpy()))
    assert tuple(pipe[0].transform(frame).columns) == (start, start + 1)
    with pytest.raises(ValueError, match="same column names in the same order"):
        pipe.transform(frame.set_axis(ids[::-1], axis=1))


def test_integer_categorical_output_owns_the_checked_ids():
    backing = np.array([20, 10, 99], dtype=np.uint64)
    categories = pd.Index(backing, copy=False)
    columns = pd.CategoricalIndex(pd.Categorical.from_codes([0, 1], categories=categories))
    frame = pd.DataFrame([[1., 2.]], columns=columns)
    guard = NamedColumns(labels="integer")
    checked = guard.fit_transform(frame)
    backing[:2] = [10, 20]
    assert tuple(checked.columns) == guard.column_names_ == (20, 10)


@pytest.mark.parametrize("output", ["default", "pandas"])
def test_categorical_integer_ids_from_a_wide_range(output):
    categories = pd.RangeIndex(2**80, 2**80 + 3)
    columns = pd.CategoricalIndex(pd.Categorical.from_codes([2, 0], categories=categories))
    frame = pd.DataFrame([[1., 4.], [3., 2.]], columns=columns)
    pipe = make_pipeline(NamedColumns(labels="integer"), StandardScaler()).set_output(transform=output)
    np.testing.assert_array_equal(pipe.fit_transform(frame), StandardScaler().fit_transform(frame.to_numpy()))
    assert pipe[0].column_names_ == (2**80 + 2, 2**80)
    with pytest.raises(ValueError, match="same column names in the same order"):
        pipe.transform(frame.iloc[:, ::-1])


def test_categorical_integer_ids_cannot_wrap_across_the_signed_limit():
    boundary = 2**63
    categories = pd.RangeIndex(boundary - 2, boundary + 1)
    columns = pd.CategoricalIndex(pd.Categorical.from_codes([2, 0], categories=categories))
    frame = pd.DataFrame([[1., 2.]], columns=columns)
    guard = NamedColumns(labels="integer").fit(frame)
    exact = frame.set_axis(pd.Index([boundary, boundary - 2], dtype=object), axis=1)
    np.testing.assert_array_equal(guard.transform(exact), frame.to_numpy())
    wrapped = frame.set_axis(pd.Index([-boundary, boundary - 2], dtype=object), axis=1)
    with pytest.raises(ValueError, match="same column names in the same order"):
        guard.transform(wrapped)


@pytest.mark.parametrize("bad_labels,error", [
    ([0, True], TypeError),
    ([0, np.bool_(True)], TypeError),
    ([0, np.float64(1.)], TypeError),
    ([0, np.timedelta64(1, "D")], TypeError),
    ([0, "1"], TypeError),
    ([0, pd.NA], TypeError),
    ([0, np.uint64(0)], ValueError),
], ids=["bool", "numpy-bool", "float", "timedelta", "text", "missing-label", "duplicate"])
def test_integer_guard_rejects_invalid_labels_on_fit_and_transform(bad_labels, error):
    frame = pd.DataFrame([[2., 3.]], columns=[0, 1])
    # An explicit object Index keeps pandas from converting bad labels to integers.
    invalid = frame.set_axis(pd.Index(bad_labels, dtype=object), axis=1)
    guard = NamedColumns(labels="integer").fit(frame)
    with pytest.raises(error):
        guard.transform(invalid)
    with pytest.raises(error):
        guard.fit(invalid)
    with pytest.raises(NotFittedError):
        guard.transform(frame)


def test_integer_mode_is_opt_in_and_refits_replace_the_schema():
    frame = pd.DataFrame([[2., 3.]], columns=[10, 20])
    with pytest.raises(TypeError):
        NamedColumns().fit(frame)
    with pytest.raises(ValueError):
        NamedColumns(labels="unknown").fit(frame)
    guard = NamedColumns(labels="integer").fit(frame)
    copy = clone(guard)
    assert copy.labels == "integer"
    with pytest.raises(NotFittedError):
        copy.transform(frame)
    for changed in (frame.iloc[:, :1], frame.assign(extra=1).set_axis([10, 20, 30], axis=1),
                    frame.set_axis([10, 30], axis=1), frame.iloc[:, ::-1]):
        with pytest.raises(ValueError):
            guard.transform(changed)
    with pytest.raises(TypeError):
        guard.transform(frame.to_numpy())
    new = frame.set_axis([100, 200], axis=1)
    guard.fit(new)
    assert guard.column_names_ == (100, 200)
    with pytest.raises(ValueError):
        guard.transform(frame)


@pytest.mark.parametrize("output", ["default", "pandas"])
def test_integer_guard_preserves_ids_and_positional_column_selection(output):
    frame = pd.DataFrame([[2., 30.], [4., 50.]], columns=[1, 0], index=["s2", "s1"])
    guard = NamedColumns(labels="integer").set_output(transform=output)
    checked = guard.fit_transform(frame)
    assert list(checked.columns) == (["x0", "x1"] if output == "pandas" else [1, 0])
    pd.testing.assert_index_equal(checked.index, frame.index)
    np.testing.assert_array_equal(checked, frame)
    select_second = ColumnTransformer([("second", "passthrough", [1])])
    pipeline = make_pipeline(guard, select_second)
    np.testing.assert_array_equal(pipeline.fit_transform(frame), [[30.], [50.]])
    with pytest.raises(ValueError):
        pipeline.transform(frame.iloc[:, ::-1])


def test_integer_guard_rechecks_subclass_columns_before_scaling():
    frame = CalibratedFrame([[0., 1.], [2., 3.]], columns=[10, 20])
    frame.gain = 3.
    checked = NamedColumns(labels="integer").fit_transform(frame)
    scaler = StandardScaler().fit(checked)
    np.testing.assert_array_equal(scaler.mean_, frame.to_numpy().mean(axis=0) * frame.gain)
    frame.columns = [20, 10]
    with pytest.raises(ValueError, match="changed after validation"):
        scaler.transform(checked)


def test_pandas_scaler_output_retains_names_and_rejects_reversed_input(guard):
    frame = pd.DataFrame([[1., 4.], [2., 3.]], columns=pd.Index([np.str_("x"), "x\0"], dtype=object))
    scale = make_pipeline(guard, StandardScaler()).set_output(transform="pandas")
    scaled = scale.fit_transform(frame)
    assert list(scaled.columns) == ["x", "x\0"]
    with pytest.raises(ValueError, match="same column names in the same order"):
        scale.transform(frame.iloc[:, ::-1])


def test_cached_scaled_subclass_keeps_canonical_trailing_nul_names(guard, tmp_path):
    frame = CalibratedFrame([[1., 6.], [2., 5.], [5., 2.], [6., 1.]],
                            columns=pd.Index([np.str_("x\0"), "x"], dtype=object))
    frame.gain = 2.
    frame.columns = pd.Index([str.__str__(name) for name in frame.columns],
                             dtype=object, name=frame.columns.name)
    target = [-1, -1, 1, 1]
    model = make_pipeline(guard, StandardScaler(), KernMD(kernel="linear"), memory=str(tmp_path))
    for _ in range(2):
        model.fit(frame, target)
        np.testing.assert_array_equal(model.predict(frame), target)
        assert tuple(model.steps[0][1].feature_names_in_) == ("x\0", "x")
        np.testing.assert_array_equal(model.steps[1][1].mean_, frame.to_numpy().mean(axis=0) * frame.gain)
        with pytest.raises(ValueError, match="same column names in the same order"):
            model.predict(frame.iloc[:, ::-1])


def test_scaler_pandas_output_keeps_subclass_public_row_index(guard):
    class UtcMeasurements(pd.DataFrame):
        @property
        def index(self):
            return super().index.tz_localize("UTC")

    frame = UtcMeasurements({"one": [1., 3.], "two": [4., 2.]},
                            index=pd.date_range("2024-02-01", periods=2))
    control = StandardScaler().set_output(transform="pandas").fit_transform(frame)
    scale = make_pipeline(guard, StandardScaler()).set_output(transform="pandas")
    scaled = scale.fit_transform(frame)
    pd.testing.assert_frame_equal(scaled, control)


def test_scaler_accepts_reconstructed_decimal_row_ids(guard):
    class Measurements(pd.DataFrame):
        @property
        def index(self):
            return pd.Index([Decimal(label) for label in super().index], dtype=object)

    frame = Measurements({"value": [1., 4.]}, index=["sNaN11", "-sNaN12"])
    expected = StandardScaler().fit_transform(frame)
    actual = make_pipeline(guard, StandardScaler()).fit_transform(frame)
    np.testing.assert_array_equal(actual, expected)


@pytest.fixture(params=["default", "legacy-inf-as-na"])
def infinity_ids(request):
    with ExitStack() as stack:
        if request.param == "legacy-inf-as-na":
            stack.enter_context(warnings.catch_warnings())
            warnings.filterwarnings("ignore", "use_inf_as_na option is deprecated", FutureWarning)
            try:
                stack.enter_context(pd.option_context("mode.use_inf_as_na", True))
            except pd.errors.OptionError:
                pytest.skip("This pandas version removed mode.use_inf_as_na")
        yield [-np.inf, np.inf]


def test_precomputed_classifier_rejects_reversed_infinity_columns(infinity_ids):
    gram = pd.DataFrame([[5., 1.], [1., 5.]], columns=pd.Index(infinity_ids, dtype=object))
    model = make_pipeline(KernelScaler(), KernMD(kernel="precomputed")).fit(gram, [1, 2])
    np.testing.assert_array_equal(model.predict(gram), [1, 2])
    with pytest.raises(ValueError, match="column labels"):
        model.predict(gram.iloc[:, ::-1])


def test_scaler_rejects_reversed_infinity_rows(guard, infinity_ids):
    frame = IndexedFrame({"value": [1., 4.]}, index=pd.Index(infinity_ids, dtype="float64"))
    checked = guard.fit_transform(frame)
    scaler = StandardScaler().fit(checked)
    np.testing.assert_array_equal(scaler.transform(checked), scaler.transform(frame))
    frame.index = frame.index[::-1]
    with pytest.raises(ValueError, match="changed after validation"):
        scaler.transform(checked)


@pytest.mark.parametrize("labels", [
    pd.Index([Decimal("NaN11"), Decimal("NaN12")], dtype=object),
    pd.Index([Decimal("NaN11"), Decimal("-NaN11")], dtype=object),
    pd.Index([complex(np.nan, 1.), complex(np.nan, 2.)], dtype="complex128"),
    pd.Index([BucketedReading(12), BucketedReading(13)], dtype=object),
    pd.Index([np.timedelta64(1, "D"), 1], dtype=object),
], ids=["decimal-payload", "decimal-sign", "complex-imaginary-part", "scalar-subclass", "duration"])
@pytest.mark.parametrize("output", ["default", "pandas"])
def test_scaler_rejects_reordered_row_ids(guard, labels, output):
    frame = IndexedFrame({"value": [1., 4.]}, index=labels)
    checked = guard.fit_transform(frame)
    scaler = StandardScaler().set_output(transform=output).fit(checked)
    frame["value"] = [4., 1.]
    frame.index = labels[::-1]
    with pytest.raises(ValueError, match="changed after validation"):
        scaler.transform(checked)


@pytest.mark.parametrize("wrap", [
    lambda d: {"parts": [d]},
    lambda d: np.array([d], dtype=object),
], ids=["dict-of-list", "object-array"])
def test_scaler_compares_reconstructed_nested_row_ids_in_order(guard, wrap):
    def index():
        return pd.Index([wrap(Decimal(label)) for label in ("NaN11", "NaN12")], dtype=object)

    frame = IndexedFrame({"value": [1., 4.]}, index=index())
    checked = guard.fit_transform(frame)
    scaler = StandardScaler().fit(checked)
    frame.index = index()
    np.testing.assert_array_equal(scaler.transform(checked), scaler.transform(frame))
    frame["value"] = [4., 1.]
    frame.index = frame.index[::-1]
    with pytest.raises(ValueError, match="changed after validation"):
        scaler.transform(checked)


def test_scaler_accepts_unchanged_uncopyable_unhashable_row_ids(guard):
    class Opaque:
        __hash__ = None

        def __deepcopy__(self, memo):
            raise TypeError("Opaque row IDs cannot be copied")

    frame = IndexedFrame({"value": [1., 4.]}, index=pd.Index([Opaque(), Opaque()], dtype=object))
    checked = guard.fit_transform(frame)
    scaler = StandardScaler().fit(checked)
    frame.index = pd.Index(list(frame.index), dtype=object)
    np.testing.assert_array_equal(scaler.transform(checked), scaler.transform(frame))


@pytest.mark.parametrize("labels,rounded_dtype", [
    (pd.Index([2**53 + 1, 2**53 + 2], dtype="int64"), "float64"),
    (pd.Index([2**53 + 1, 2**53 + 2], dtype="uint64"), "float64"),
    (pd.IntervalIndex.from_breaks([2**53 + 1, 2**53 + 3, 2**53 + 7]), "interval[float64, right]"),
], ids=["int64", "uint64", "interval-endpoints"])
def test_scaler_rejects_rounded_integer_row_ids(guard, labels, rounded_dtype):
    frame = IndexedFrame({"value": [1., 4.]}, index=labels)
    checked = guard.fit_transform(frame)
    scaler = StandardScaler().fit(checked)
    frame.index = labels.astype(rounded_dtype)
    with pytest.raises(ValueError, match="changed after validation"):
        scaler.transform(checked)


def test_scaler_pandas_output_reflects_renamed_source_index(guard):
    frame = IndexedFrame({"value": [1., 4.]}, index=pd.Index([11, 12], name="old"))
    checked = guard.fit_transform(frame)
    scaler = StandardScaler().set_output(transform="pandas").fit(checked)
    frame.index = frame.index.rename("new")
    expected = scaler.transform(frame)
    assert expected.index.name == "new"
    pd.testing.assert_frame_equal(scaler.transform(checked), expected)


@pytest.mark.parametrize("labels,dtype", [
    (["signal", "offset"], np.float64),
    ([np.str_("signal\0"), "offset"], np.float32),
], ids=["python-float64", "mixed-float32"])
def test_subclass_conversion_reaches_scaler_and_classifier(guard, classifier, labels, dtype):
    conversions = []

    class SquaredFrame(pd.DataFrame):
        def __array__(self, *args, **kwargs):
            conversions.append(id(self))
            return super().__array__(*args, **kwargs) ** 2

    columns = pd.Index(labels, dtype=object)
    train = SquaredFrame([[0., 0.], [2., 0.]], columns=columns, dtype=dtype)
    query = SquaredFrame([[1.25, 0.]], columns=columns, dtype=dtype, index=["new"])
    y = [-1, 1]
    # StandardScaler accepts the original frame for built-in names. For mixed
    # names its positional input is the original subclass's array conversion.
    named = all(type(label) is str for label in labels)
    fit_control = train if named else np.asarray(train)
    query_control = query if named else np.asarray(query)
    control = make_pipeline(StandardScaler(), clone(classifier)).fit(fit_control, y)
    model = make_pipeline(guard, StandardScaler(), classifier).fit(train, y)
    scaled = model[:-1].transform(query)
    expected = control[:-1].transform(query_control)
    np.testing.assert_array_equal(model[-2].mean_, control[-2].mean_)
    np.testing.assert_array_equal(model[-2].scale_, control[-2].scale_)
    np.testing.assert_array_equal(scaled, expected)
    assert scaled.dtype == expected.dtype
    np.testing.assert_array_equal(model.predict(query), control.predict(query_control))
    pd.testing.assert_index_equal(guard.transform(query).index, query.index)
    assert list(model[-2].feature_names_in_) == [str.__str__(label) for label in labels]

    swapped = SquaredFrame([[0., 1.25]], columns=columns[::-1], dtype=dtype)
    conversions.clear()
    with pytest.raises(ValueError, match="same column names in the same order"):
        model.predict(swapped)
    assert not conversions


@pytest.mark.parametrize("declares_dtype", [False, True])
def test_scaler_keeps_nullable_subclass_values_and_precision(guard, declares_dtype):
    class Measurements(pd.DataFrame):
        pass

    class HomogeneousMeasurements(Measurements):
        @property
        def dtype(self):
            return np.dtype("float32")

    frame_type = HomogeneousMeasurements if declares_dtype else Measurements
    frame = frame_type({"one": pd.array([1.25, None, 3.5, 4.], dtype="Float32"),
                        "two": pd.array([0., 1., 3., 9.], dtype="Float32")})
    control = StandardScaler().fit_transform(frame)
    scaled = make_pipeline(guard, StandardScaler()).fit_transform(frame)
    assert scaled.dtype == control.dtype
    np.testing.assert_array_equal(scaled, control)


@pytest.mark.parametrize("first_label", ["count\0", np.str_("count\0")], ids=["python", "mixed"])
def test_scaler_handles_subclass_exporting_large_integer_counts(guard, first_label):
    class CountFrame(pd.DataFrame):
        def __array__(self, dtype=None, **kwargs):
            counts = super().__array__(**kwargs).astype(np.uint64) + np.uint64(2**53)
            return counts if dtype is None else counts.astype(dtype, copy=False)

    offsets = [[1., 2.], [3., 4.]]
    columns = pd.Index([first_label, "offset"], dtype=object)
    frame = CountFrame(offsets, columns=columns)
    # Keep the same subclass and backing data for the direct scaler control.
    # Only the mixed-name case needs a second frame with canonical names.
    control = (frame if type(first_label) is str else
               CountFrame(offsets, columns=pd.Index(["count\0", "offset"], dtype=object)))
    identity = StandardScaler(with_mean=False, with_std=False)
    expected = identity.fit_transform(control)
    scaled = make_pipeline(guard, clone(identity)).fit_transform(frame)
    assert scaled.dtype == expected.dtype == np.uint64
    counts = np.array([[1, 2], [3, 4]], dtype=np.uint64) + np.uint64(2**53)
    np.testing.assert_array_equal(expected, counts)
    np.testing.assert_array_equal(scaled, expected)

    # Follow the installed scaler's handling of in-place integer arithmetic.
    default = make_pipeline(guard, StandardScaler())
    try:
        expected = StandardScaler().fit_transform(control)
    except (TypeError, ValueError) as error:
        with pytest.raises(type(error)):
            default.fit_transform(frame)
    else:
        scaled = default.fit_transform(frame)
        assert scaled.dtype == expected.dtype
        np.testing.assert_array_equal(scaled, expected)


def test_sparse_subclass_keeps_scaler_sparse_output_and_centering_check(guard):
    class Measurements(pd.DataFrame):
        pass

    sparse = pd.SparseDtype("float32", fill_value=0)
    frame = Measurements({"one": pd.array([0., 2., 0.], dtype=sparse),
                          "two": pd.array([3., 0., 4.], dtype=sparse)})
    control = StandardScaler(with_mean=False).fit_transform(frame)
    scaled = make_pipeline(guard, StandardScaler(with_mean=False)).fit_transform(frame)
    assert scaled.format == control.format
    assert scaled.dtype == control.dtype
    np.testing.assert_array_equal(scaled.toarray(), control.toarray())
    with pytest.raises(ValueError, match="center sparse"):
        make_pipeline(guard, StandardScaler()).fit(frame)


def test_cached_pipeline_reloads_calibrated_subclass(guard, monkeypatch):
    frame = CalibratedFrame([[1., 2.], [3., 7.], [5., 4.]], columns=["x", "y"])
    frame.gain = 2.
    expected = StandardScaler().fit(frame)
    def unexpected_fit(*args, **kwargs):
        pytest.fail("The repeated fit should read the cached guard output.")

    # Joblib adds several subdirectories and a long temporary filename.
    with TemporaryDirectory() as cache:
        model = make_pipeline(guard, StandardScaler(), memory=cache)
        model.fit(frame)
        np.testing.assert_array_equal(model[-1].mean_, expected.mean_)
        monkeypatch.setattr(type(guard), "fit", unexpected_fit)
        model.fit(frame)
        np.testing.assert_array_equal(model[-1].mean_, expected.mean_)
        np.testing.assert_array_equal(model.transform(frame), expected.transform(frame))


@pytest.mark.parametrize("axis", ["columns", "index"])
def test_scaling_rejects_source_reordered_after_guard_check(guard, axis):
    frame = CalibratedFrame([[1., 10.], [2., 20.]], columns=["x", "y"])
    frame.gain = 2.
    checked = guard.fit_transform(frame)
    scaler = StandardScaler().fit(checked)
    if axis == "columns":
        frame["x"] = frame.pop("x")
        assert list(frame.columns) == ["y", "x"]
    else:
        frame.index = frame.index[::-1]
    with pytest.raises(ValueError, match="changed after validation"):
        scaler.transform(checked)


def test_classifier_without_guard_still_treats_integer_columns_positionally():
    frame = pd.DataFrame([[0., 3.], [1., 2.], [2., 1.], [3., 0.]], columns=[10, 20])
    model = KernMD(kernel="linear").fit(frame, [-1, -1, 1, 1])
    swapped = frame.iloc[:, ::-1]
    assert not hasattr(model, "feature_names_in_")
    np.testing.assert_array_equal(model.predict(swapped), model.predict(swapped.to_numpy()))


def test_legacy_example_pickle_without_labels_loads_as_a_text_guard(monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLE.parent))
    import named_dataframe_pipeline as legacy_module

    # Recreate the original pickle's module, class name and fitted instance state.
    previous_type = type("NamedColumns", (), {"__module__": legacy_module.__name__})
    previous = previous_type()
    previous.column_names_ = ("x", "x\0")
    with monkeypatch.context() as patch:
        patch.setattr(legacy_module, "NamedColumns", previous_type)
        saved = pickle.dumps(previous)

    restored = pickle.loads(saved)
    frame = pd.DataFrame([[1., 2.]], columns=["x", "x\0"])
    assert list(restored.transform(frame).columns) == ["x", "x\0"]
    with pytest.raises(ValueError):
        restored.transform(frame.iloc[:, ::-1])
    with pytest.raises(TypeError):
        clone(restored).fit(frame.set_axis([1, 2], axis=1))


@pytest.mark.parametrize("integer", [False, True], ids=["text", "integer"])
def test_pipeline_cv_and_reload_from_installed_package(classifier, tmp_path, integer):
    signal = np.r_[-np.arange(1, 9), np.arange(1, 9)]
    values = np.column_stack((signal, -signal))
    columns = [np.uint64(2**63), 2**63 + 1] if integer else ["x", np.str_("x\0")]
    frame = pd.DataFrame(values, columns=pd.Index(columns, dtype=object))
    y = np.sign(signal)
    guard = NamedColumns(labels="integer") if integer else NamedColumns()
    pipeline = make_pipeline(guard, StandardScaler(), classifier)
    baseline = make_pipeline(StandardScaler(), clone(classifier))
    scores = cross_val_score(pipeline, frame, y, cv=2, error_score="raise")
    np.testing.assert_array_equal(scores, cross_val_score(baseline, values, y, cv=2, error_score="raise"))
    pipeline.fit(frame, y)
    expected = baseline.fit(values, y).predict(values)
    np.testing.assert_array_equal(pipeline.predict(frame), expected)

    joblib.dump(pipeline, tmp_path / "pipeline.joblib")
    versions = (np.__version__, pd.__version__, sklearn.__version__)
    joblib.dump((values, expected, versions), tmp_path / "query.joblib")
    # A fresh process loads only installed packages, with no example on its path.
    script = dedent(r"""
        import sys
        import joblib
        import numpy as np
        import pandas as pd
        import pytest
        import sklearn
        from dwd.preprocessing import NamedColumns

        model = joblib.load("pipeline.joblib")
        assert type(model[0]) is NamedColumns
        assert "named_dataframe_pipeline" not in sys.modules
        values, expected, versions = joblib.load("query.joblib")
        names = [2**63, 2**63 + 1] if sys.argv[1] == "integer" else ["x", np.str_("x\0")]
        query = pd.DataFrame(values, columns=pd.Index(names, dtype=object))
        assert versions == (np.__version__, pd.__version__, sklearn.__version__)
        np.testing.assert_array_equal(model.predict(query), expected)
        with pytest.raises(ValueError):
            model.predict(query.iloc[:, ::-1])
        with pytest.raises(TypeError, match="Expected a pandas DataFrame"):
            model.predict(query.to_numpy())
    """)
    run = subprocess.run([sys.executable, "-IB", "-c", script, "integer" if integer else "text"],
                         cwd=tmp_path, capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stdout + run.stderr
