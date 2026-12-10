"""Public estimators validate named columns before converting data to numbers."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from sklearn.base import BaseEstimator, clone
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import NotFittedError
from sklearn.metrics.pairwise import rbf_kernel

from dwd.cv import run_cv
from dwd.gen_dwd import GenDWD, GenDWDCV
from dwd.gen_kern_dwd import KernGDWD, KernGDWDCV
from dwd.kern_md import KernMD
from dwd.labels import ExactLabelClassifierMixin, validate_dense_classification_data

pd = pytest.importorskip("pandas")
pytestmark = pytest.mark.filterwarnings("error:.*feature names.*:UserWarning")


@pytest.fixture
def data():
    X = pd.DataFrame({"signal": [-3., 3., -2., 2., -1., 1., -4., 4.],
                      "offset": [0., .2, .1, .4, -.3, -.1, .1, 0.]})
    X.columns = pd.Index([np.str_("signal"), "offset"], dtype=object)
    y = np.tile([-1, 1], len(X) // 2)
    return X, y


@pytest.fixture(params=["GenDWD", "KernGDWD", "KernMD", "GenDWDCV", "KernGDWDCV",
                        "DWD", "SVM"])
def estimator(request):
    if request.param in ("DWD", "SVM"):
        pytest.importorskip("cvxpy")
        from dwd.socp_dwd import DWD
        from dwd.svm import SVM
        return DWD(C="auto") if request.param == "DWD" else SVM(C=.1)
    cv = dict(lambd_vals=(1.,), q_vals=(1.,), cv=2, max_iter=5)
    return {"GenDWD": GenDWD(max_iter=5), "KernGDWD": KernGDWD(max_iter=5),
            "KernMD": KernMD(), "GenDWDCV": GenDWDCV(**cv),
            "KernGDWDCV": KernGDWDCV(**cv)}[request.param]


@pytest.mark.parametrize("columns, query_columns", [
    (["signal", "offset"], [np.str_("signal"), np.str_("offset")]),
    ([np.str_("signal"), np.str_("offset")], ["signal", "offset"]),
    (["signal", np.str_("signal\0")], [np.str_("signal"), "signal\0"]),
], ids=["python-to-numpy", "numpy-to-python", "mixed-trailing-nul"])
def test_named_methods_and_refit_winner(estimator, data, columns, query_columns):
    X, y = data
    X = X.set_axis(pd.Index(columns, dtype=object), axis=1)
    query = X.set_axis(pd.Index(query_columns, dtype=object), axis=1)
    estimator.fit(X, y)
    models = [estimator]
    if isinstance(estimator, (GenDWDCV, KernGDWDCV)):
        models.append(estimator.best_estimator_)
    for model in models:
        # A fixed-width NumPy Unicode comparison would erase trailing NULs.
        assert list(model.feature_names_in_) == query_columns
        assert model.n_features_in_ == X.shape[1]
        for method, args in ((model.predict, ()), (model.decision_function, ()),
                             (model.score, (y,))):
            expected = method(X, *args)
            assert_allclose(method(query, *args), expected)
            with pytest.warns(UserWarning, match="does not have valid feature names") as emitted:
                assert_allclose(method(X.to_numpy(), *args), expected)
            assert len(emitted) == 1
            with pytest.raises(ValueError, match="same order"):
                method(query.iloc[:, ::-1], *args)
            with pytest.raises(ValueError, match="feature names"):
                method(query.set_axis(["other", query_columns[1]], axis=1), *args)
    for frame, labels in ((X, columns), (query, query_columns)):
        assert list(frame.columns) == labels
        assert list(map(type, frame.columns)) == list(map(type, labels))


def test_string_subclass_names_are_checked_without_rewriting_input_columns(data):
    class ColumnName(str):
        def __str__(self):
            return "display name"

    query, y = data
    columns = pd.Index([ColumnName("signal"), ColumnName("offset")], dtype=object)
    train = query.set_axis(columns, axis=1)
    model = KernMD().fit(train, y)
    assert list(model.feature_names_in_) == ["signal", "offset"]
    assert_array_equal(model.predict(train), model.predict(query))
    with pytest.raises(ValueError, match="same order"):
        model.predict(query.iloc[:, ::-1])
    model.feature_names_in_[0] = "replacement"
    assert list(train.columns) == ["signal", "offset"]
    assert all(type(label) is ColumnName for label in train.columns)


@pytest.mark.parametrize("make_index", [pd.CategoricalIndex, lambda names: pd.Index(names, dtype="string[python]")])
def test_pandas_string_indexes_reject_reordered_names(make_index, data):
    X, y = data
    columns = make_index([np.str_("signal"), "offset\0"])
    named = X.set_axis(columns, axis=1)
    model = KernMD().fit(named, y)
    assert list(model.feature_names_in_) == ["signal", "offset\0"]
    with pytest.raises(ValueError, match="same order"):
        model.predict(named.iloc[:, ::-1])


def test_public_dense_validator_preserves_frame_conversion_and_exact_names(data):
    class ScaledFrame(pd.DataFrame):
        def __array__(self, *args, **kwargs):
            return 2 * super().__array__(*args, **kwargs)

    X, y = data
    frame = ScaledFrame(X)
    owner = BaseEstimator()
    values, labels = validate_dense_classification_data(owner, frame, y)
    assert_array_equal(values, X.to_numpy() * 2)
    assert_array_equal(labels, y)
    assert list(owner.feature_names_in_) == ["signal", "offset"]
    assert all(type(name) is str for name in owner.feature_names_in_)


def test_public_dense_validator_owns_its_training_column_names(data):
    X, y = data
    names = np.array(["signal", "offset"], dtype=object)
    frame = pd.DataFrame(X.to_numpy(), columns=names)
    owner = BaseEstimator()
    validate_dense_classification_data(owner, frame, y)
    names[:] = names[::-1].copy()
    assert list(owner.feature_names_in_) == ["signal", "offset"]


def test_refits_replace_or_clear_names_and_failed_fit_clears_state(estimator, data):
    X, y = data
    estimator.fit(X, y)
    renamed = X.set_axis(pd.Index([np.str_("one"), np.str_("two")], dtype=object), axis=1)
    estimator.fit(renamed, y)
    assert_array_equal(estimator.feature_names_in_, renamed.columns)
    with pytest.raises(ValueError, match="feature names"):
        estimator.predict(X)

    for unnamed in (X.to_numpy(), X.set_axis([10, 20], axis=1)):
        estimator.fit(unnamed, y)
        assert not hasattr(estimator, "feature_names_in_")
        expected = estimator.predict(unnamed)
        with pytest.warns(UserWarning, match="X has feature names"):
            assert_array_equal(estimator.predict(X), expected)

    estimator.fit(X, y)
    with pytest.raises(TypeError, match="(feature|column) names"):
        estimator.fit(X.set_axis([np.str_("signal"), 42], axis=1), y)
    assert not hasattr(estimator, "feature_names_in_")
    with pytest.raises(NotFittedError):
        estimator.predict(X)


def gram_frame(X):
    # Labels on the sample axis are deliberately unrelated to training references.
    references = [f"reference-{i}" for i in range(len(X))]
    references[0] = np.str_(references[0])
    return pd.DataFrame(rbf_kernel(X.to_numpy(), gamma=.25),
                        columns=pd.Index(references, dtype=object),
                        index=[f"row-{i}" for i in range(len(X))])


@pytest.mark.parametrize("estimator_cls", [KernGDWD, KernMD, KernGDWDCV])
def test_precomputed_query_checks_reference_columns_only(estimator_cls, data):
    X, y = data
    gram = gram_frame(X)
    params = dict(lambd_vals=(1.,), q_vals=(1.,), cv=2) if estimator_cls is KernGDWDCV else {}
    model = estimator_cls(kernel="precomputed", **params).fit(gram, y)
    assert_array_equal(model.feature_names_in_, gram.columns)
    query = gram.iloc[[5, 0]].set_axis(["query-A", "query-B"], axis=0)
    query = query.set_axis([str(label) for label in gram.columns], axis=1)
    assert_array_equal(model.predict(query), model.predict(gram)[[5, 0]])
    with pytest.raises(ValueError, match="same order"):
        model.decision_function(query.iloc[:, ::-1])
    if estimator_cls is KernGDWDCV:
        assert_array_equal(model.best_estimator_.feature_names_in_, gram.columns)
        with pytest.raises(ValueError, match="same order"):
            model.best_estimator_.predict(query.iloc[:, ::-1])


@pytest.mark.parametrize("precomputed", [False, True], ids=["features", "references"])
def test_validation_data_checks_columns_before_scoring(precomputed, data):
    X, y = data
    train = gram_frame(X) if precomputed else X
    query = train.iloc[[2, 0]].set_axis(["monitor-1", "monitor-2"], axis=0)
    query = query.set_axis([str(label) for label in train.columns], axis=1)
    model = KernGDWD(kernel="precomputed" if precomputed else "linear",
                     stopping="validation", max_iter=4)
    model.fit(train, y, validation_data=(query, y[[2, 0]]))
    assert len(model.validation_history_) > 0
    with pytest.raises(ValueError, match="same order"):
        model.fit(train, y, validation_data=(query.iloc[:, ::-1], y[[2, 0]]))
    assert not hasattr(model, "feature_names_in_")
    with pytest.raises(NotFittedError):
        model.predict(query)


@pytest.mark.parametrize("estimator,precomputed", [(GenDWD(), False), (KernGDWD(), False),
                                                  (KernGDWD(), True)])
def test_run_cv_refit_keeps_full_training_columns(estimator, precomputed, data):
    X, y = data
    train = gram_frame(X) if precomputed else X
    params = {"lambd": [1.]}
    if precomputed:
        params["kernel"] = ["precomputed"]
    _, _, best, _, _ = run_cv(estimator, train, y, params, cv=2)
    assert_array_equal(best.feature_names_in_, train.columns)
    assert best.predict(train.iloc[:2]).shape == (2,)
    with pytest.raises(ValueError, match="same order"):
        best.predict(train.iloc[:2, ::-1])


@pytest.mark.parametrize("base", [GenDWD, DummyClassifier], ids=["custom-dwd", "generic"])
def test_run_cv_respects_metadata_owned_by_custom_fit(base, data):
    X, y = data
    own_columns = ["local-A", "local-B"]
    fit_sizes = []

    class Delegating(base):
        @property
        def feature_names_in_(self):
            return self.delegate_.feature_names_in_

        def cv_init(self, values):
            assert type(values) is np.ndarray
            return self

        def fit(self, values, labels):
            assert type(values) is np.ndarray
            fit_sizes.append(len(values))
            self.delegate_ = GenDWD().fit(pd.DataFrame(values, columns=own_columns), labels)
            return self

    def scorer(model, values, labels):
        assert type(values) is np.ndarray
        return model.delegate_.score(pd.DataFrame(values, columns=own_columns), labels)

    _, _, best, _, _ = run_cv(Delegating(), X, y, {}, cv=2, scoring=scorer)
    assert fit_sizes == [4, 4, 8]
    assert_array_equal(best.feature_names_in_, own_columns)
    assert scorer(best, X.to_numpy(), y) == 1.


def test_kernel_cv_checks_columns_before_calling_custom_winner_score(monkeypatch, data):
    X, y = data
    model = KernGDWDCV(lambd_vals=(1.,), q_vals=(1.,), cv=2, max_iter=4).fit(X, y)
    calls = []

    def margin(query, *, prediction_batch_size):
        calls.append(query)
        return np.asarray(query)[:, 0]

    monkeypatch.setattr(model.best_estimator_, "decision_function", margin)
    for method, args, expected in ((model.decision_function, (), X["signal"]),
                                   (model.predict, (), y), (model.score, (y,), 1.)):
        calls.clear()
        with pytest.raises(ValueError, match="same order"):
            method(X.iloc[:, ::-1], *args)
        assert not calls
        assert_array_equal(method(X, *args), expected)
        assert len(calls) == 1 and calls[0] is X


@pytest.mark.parametrize("cls", [GenDWD, KernGDWD])
def test_direct_predict_and_score_check_columns_before_positional_hook(cls, monkeypatch, data):
    X, y = data
    model = cls().fit(X, y)
    calls = []

    def margin(self, query):
        calls.append(query)
        return np.asarray(query)[:, 0]

    monkeypatch.setattr(cls, "decision_function", margin)
    for method, args, expected in ((model.predict, (), y), (model.score, (y,), 1.)):
        calls.clear()
        with pytest.raises(ValueError, match="same order"):
            method(X.iloc[:, ::-1], *args)
        assert not calls
        assert_array_equal(method(X, *args), expected)
        assert len(calls) == 1 and calls[0] is X


def test_kernel_cv_keeps_wrapper_and_refitted_winner_column_contracts(data):
    X, y = data
    model = KernGDWDCV(lambd_vals=(1.,), q_vals=(1.,), cv=2, max_iter=4).fit(X, y)
    winner = model.best_estimator_
    winner.fit(X.to_numpy(), y)
    assert not hasattr(winner, "feature_names_in_")
    with pytest.raises(ValueError, match="same order"):
        model.predict(X.iloc[:, ::-1])
    with pytest.warns(UserWarning, match="X has feature names"):
        assert_array_equal(model.predict(X), winner.predict(X.to_numpy()))

    renamed = X.set_axis(["new-a", "new-b"], axis=1)
    winner.fit(renamed, y)
    assert_array_equal(model.feature_names_in_, X.columns)
    assert_array_equal(winner.feature_names_in_, renamed.columns)
    for query in (X, renamed):
        with pytest.raises(ValueError, match="feature names"):
            model.decision_function(query)


@pytest.mark.parametrize("named_fit", [False, True])
def test_kernel_cv_stock_wrapper_and_winner_emit_one_feature_warning(named_fit, data):
    X, y = data
    train, query = (X, X.to_numpy()) if named_fit else (X.to_numpy(), X)
    model = KernGDWDCV(lambd_vals=(1.,), q_vals=(1.,), cv=2, max_iter=4).fit(train, y)
    for method, args in ((model.predict, ()), (model.decision_function, ()), (model.score, (y,))):
        with pytest.warns(UserWarning, match="feature names") as emitted:
            result = method(query, *args)
        assert len(emitted) == 1
        assert_array_equal(result, method(train, *args))


def test_inherited_score_checks_columns_before_custom_or_borrowed_predict(estimator, monkeypatch, data):
    X, y = data
    estimator.fit(X, y)
    swapped = X.iloc[:, ::-1]
    calls = []

    def labels(query):
        calls.append(query)
        return np.sign(np.asarray(query)[:, 0])

    monkeypatch.setattr(estimator, "predict", labels)
    with pytest.raises(ValueError, match="same order"):
        estimator.score(swapped, y)
    assert not calls
    assert estimator.score(X, y) == 1.
    assert len(calls) == 1 and calls[0] is X

    donor = clone(estimator).fit(swapped, y)
    monkeypatch.setattr(estimator, "predict", donor.predict)
    with pytest.raises(ValueError, match="same order"):
        estimator.score(swapped, y)


def test_external_label_only_mixin_leaves_input_contract_to_predict(data):
    X, _ = data
    # These names are valid for this external estimator's positional inputs.
    query = X.iloc[:2].set_axis(["signal", 1], axis=1)
    truth = np.array([2**53, 2**53 + 1], dtype=np.uint64)

    class External(ExactLabelClassifierMixin):
        def predict(self, values):
            assert values is query
            return np.array([2**53, 2**53], dtype=np.uint64)

    assert External().score(query, truth, sample_weight=[1, 3]) == .25


def test_public_feature_checks_preserve_subclass_conversion_and_skip_it_for_names():
    from dwd.preprocessing import check_feature_names, normalize_feature_frame

    calls = []

    class ScaledFrame(pd.DataFrame):
        def __array__(self, dtype=None, copy=None):
            calls.append(self.shape)
            return 2 * np.asarray(self.to_numpy(), dtype=dtype)

    names = pd.Index([np.str_("x"), np.str_("x\0")], dtype=object)
    frame = ScaledFrame([[1., 2.], [3., 4.]], columns=names)
    fitted = BaseEstimator()
    values, _ = validate_dense_classification_data(fitted, frame, np.array([0, 1]))
    np.testing.assert_array_equal(values, [[2., 4.], [6., 8.]])
    assert list(fitted.feature_names_in_) == ["x", "x\0"]
    calls.clear()
    check_feature_names(fitted, frame)
    with pytest.raises(ValueError, match="same order"):
        check_feature_names(fitted, ScaledFrame(frame.to_numpy(), columns=names[::-1]))
    assert not calls
    np.testing.assert_array_equal(normalize_feature_frame(frame).to_numpy(), values)
    assert calls
