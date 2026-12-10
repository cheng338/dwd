"""Extreme discrete IDs preserve DWD fold membership, scores, and the selected fit."""
from fractions import Fraction
import warnings

import numpy as np
import pytest
from scipy.sparse import csr_matrix
from sklearn.exceptions import NotFittedError
from sklearn.metrics import accuracy_score, get_scorer, make_scorer
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold

from dwd.cv import get_path_scores, run_cv
from dwd.gen_dwd import GenDWD, GenDWDCV
from dwd.gen_kern_dwd import KernGDWD, KernGDWDCV


X = np.array([-3., -2., -1.5, -1., -.75, -.5, 1., 2., .1, .4, 1.5, -.2, 2.5])[:, None]
CODES = np.array([1, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0])
LIMIT = np.finfo(np.float64).max
OPTIONS = dict(stopping="fixed", max_iter=7)


@pytest.mark.parametrize("wrapper,base", [(GenDWDCV, GenDWD), (KernGDWDCV, KernGDWD)])
@pytest.mark.parametrize("split,policy", [("default", "raise"), ("integer", "warn"), ("explicit", "raise")])
def test_extreme_cv_accuracy_matches_manual_folds(wrapper, base, split, policy):
    classes = np.array([np.nextafter(LIMIT, 0.) if split == "explicit" else -LIMIT, LIMIT])
    y = classes[CODES]
    n_splits = {"default": 5, "integer": 2, "explicit": 3}[split]
    folds = list(StratifiedKFold(n_splits).split(X, CODES))
    cv = {"default": None, "integer": n_splits, "explicit": folds}[split]
    penalties = [5., .03]
    with np.errstate(all=policy), warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        model = wrapper(lambd_vals=penalties, q_vals=[1.], cv=cv, **OPTIONS).fit(X, y)
        held = [Fraction(0) for _ in penalties]
        for (train, test), result in zip(folds, model.all_cv_results_, strict=True):
            for i, penalty in enumerate(penalties):
                control = base(lambd=penalty, **OPTIONS).fit(X[train], CODES[train])
                for part, rows in (("train", train), ("test", test)):
                    correct = int(np.count_nonzero(control.predict(X[rows]) == CODES[rows]))
                    assert result[part + "_correct"][i] == correct
                    assert result[part + "_count"][i] == len(rows)
                    assert result[part + "_score"][i] == correct / len(rows)
                    if part == "test":
                        held[i] += Fraction(correct, len(rows))
        means = [total / len(folds) for total in held]
        winner = means.index(max(means))
        assert model.best_params_["lambd"] == penalties[winner]
        assert model.best_score_ == float(means[winner])
        assert model.agg_cv_results_["selected"] == [i == winner for i in range(len(means))]
        assert model.agg_cv_results_["tied_best"] == [value == max(means) for value in means]
        assert model.agg_cv_results_["mean_test_score_fraction"] == [
            [value.numerator, value.denominator] for value in means]
        expected = base(lambd=penalties[winner], **OPTIONS).fit(X, CODES)
        np.testing.assert_array_equal(model.best_estimator_.classes_, classes)
        np.testing.assert_array_equal(model.classes_, classes)
        np.testing.assert_array_equal(model.predict(X), classes[expected.predict(X)])
        np.testing.assert_array_equal(model.decision_function(X), expected.decision_function(X))


@pytest.mark.parametrize("scorer", [get_scorer("accuracy"),
                                    make_scorer(accuracy_score, normalize=False, greater_is_better=False)])
def test_accuracy_scorer_objects_keep_their_aggregation_and_arguments(scorer):
    from dwd.label_reporting import snapshot_classification_target
    pd = pytest.importorskip("pandas")
    y = np.array([-LIMIT, LIMIT])[CODES]

    class Projected(pd.Series):
        def __array__(self, dtype=None, copy=None):
            return y

    snapshot = snapshot_classification_target(Projected(CODES), mode="fit")
    assert snapshot.dtype == object and all(type(label) is int for label in snapshot)
    with np.errstate(all="raise"):
        def search(target):
            return run_cv(GenDWD(**OPTIONS), csr_matrix(X), target, {"lambd": [.03, 5.]},
                          scoring=scorer, cv=2, refit_best=False)

        expected, actual = search(CODES), search(snapshot)
        assert actual[:3] == expected[:3]
        assert actual[3]["selected"] == expected[3]["selected"]
        assert "mean_test_score_fraction" not in actual[3]
        for fold, control in zip(actual[4], expected[4], strict=True):
            assert "test_correct" not in fold
            assert fold["train_score"] == control["train_score"]
            assert fold["test_score"] == control["test_score"]


def test_splitter_and_custom_scorer_observe_original_ids_and_row_order():
    classes = np.array([np.nextafter(LIMIT, 0.), LIMIT])
    y = classes[CODES]
    rows_X = np.arange(len(y), dtype=float)[:, None]
    score_rows = []

    class InspectSplitter(StratifiedKFold):
        def split(self, X, labels, groups=None):
            np.testing.assert_array_equal(labels, y)
            yield from super().split(X, CODES, groups)

    def scorer(model, rows, labels):
        np.testing.assert_array_equal(model.classes_, classes)
        np.testing.assert_array_equal(labels, y[rows[:, 0].astype(int)])
        score_rows.append(len(labels))
        return np.mean(model.predict(rows) == labels)

    with np.errstate(all="raise"):
        _, _, refit, _, _ = run_cv(GenDWD(**OPTIONS), rows_X, y, {"lambd": [.03]},
                                   scoring=scorer, cv=InspectSplitter(2))
    np.testing.assert_array_equal(refit.classes_, classes)
    assert score_rows == [6, 7, 7, 6]


@pytest.mark.parametrize("wrapper", [GenDWDCV, KernGDWDCV])
def test_nonfinite_extreme_cv_refit_clears_fitted_state(wrapper):
    y = np.array([-LIMIT, LIMIT])[CODES]
    model = wrapper(lambd_vals=[.03], q_vals=[1.], cv=2, **OPTIONS)
    with np.errstate(all="raise"):
        model.fit(X, y)
        y[0] = np.inf
        with pytest.raises(ValueError):
            model.fit(X, y)
    with pytest.raises(NotFittedError):
        model.predict(X)


@pytest.mark.parametrize("response", [("predict", "decision_function"), ["predict_proba", "predict"]])
def test_accuracy_response_preferences_select_the_available_method(response):
    scorer = make_scorer(accuracy_score, response_method=response)
    with np.errstate(all="raise"):
        def scores(y):
            return run_cv(GenDWD(**OPTIONS), X, y, {}, scoring=scorer, cv=2)[4]

        for actual, normal in zip(scores(np.where(CODES, LIMIT, -LIMIT)), scores(CODES), strict=True):
            assert actual["test_score"] == normal["test_score"]
            assert actual["train_score"] == normal["train_score"]


@pytest.mark.parametrize("wrapper", [GenDWDCV, KernGDWDCV])
def test_object_float_labels_use_the_same_stratification_and_accuracy(wrapper):
    wide = np.where(CODES, LIMIT, -LIMIT).astype(object)
    args = dict(lambd_vals=[.03], q_vals=[1.], cv=2, **OPTIONS)
    with np.errstate(all="raise"):
        actual = wrapper(**args).fit(X, wide)
        normal = wrapper(**args).fit(X, CODES)
        assert actual.best_score_ == normal.best_score_
        for observed, ref in zip(actual.all_cv_results_, normal.all_cv_results_, strict=True):
            assert observed["test_correct"] == ref["test_correct"]
            assert observed["train_correct"] == ref["train_correct"]


@pytest.mark.parametrize("positive", [None, LIMIT, -LIMIT])
def test_custom_metric_receives_original_labels_and_options(positive):
    y = np.where(CODES, LIMIT, -LIMIT)
    seen = []

    def accuracy(actual, predicted, *, pos_label=None):
        assert pos_label == positive
        assert set(predicted) <= set(actual)
        assert set(actual) == {-LIMIT, LIMIT}
        seen.append(len(actual))
        return np.mean(actual == predicted)

    with np.errstate(all="raise"):
        run_cv(GenDWD(**OPTIONS), X, y, {}, scoring=make_scorer(accuracy, pos_label=positive), cv=2)
    assert seen == [6, 7, 7, 6]


def test_direct_path_scores_accept_list_class_metadata_and_independent_held_out_ids():
    class ListClasses(GenDWD):
        def fit(self, X, y):
            super().fit(X, y)
            self.classes_ = self.classes_.tolist()
            return self

        def predict(self, X):
            return np.asarray(self.classes_)[(self.decision_function(X) > 0).astype(int)]

    estimator = ListClasses(**OPTIONS)
    held_out = np.where(CODES, LIMIT, 0.).astype(object)
    with np.errstate(all="raise"):
        result = get_path_scores(estimator, X, CODES, X, held_out, get_scorer("accuracy"), {})
        assert result["train_score"] == [accuracy_score(CODES, estimator.predict(X))]
        expected = sum(int(v) == int(p) for v, p in zip(held_out, estimator.predict(X), strict=True))
        assert result["test_score"] == [expected / len(X)]


def test_repeated_splitter_preserves_labels_for_custom_inner_lookup(monkeypatch):
    y = np.where(CODES, LIMIT, -LIMIT)
    original = StratifiedKFold.split
    seen = []

    def lookup(self, name):
        if name == "split":
            def split(X, labels, groups=None):
                np.testing.assert_array_equal(labels, y)
                seen.append(len(labels))
                yield from original(self, X, CODES, groups)
            return split
        return object.__getattribute__(self, name)

    monkeypatch.setattr(StratifiedKFold, "__getattribute__", lookup)
    cv = RepeatedStratifiedKFold(n_splits=2, n_repeats=2, random_state=42)
    with np.errstate(all="raise"):
        run_cv(GenDWD(**OPTIONS), X, y, {}, cv=cv)
    assert seen == [len(y), len(y)]


def test_repeated_stratification_preserves_policy_in_inner_row_hook(monkeypatch):
    y = np.where(CODES, LIMIT, -LIMIT)
    stock_rows = StratifiedKFold._make_test_folds
    seen = []

    def rows(self, X, labels):
        assert np.geterr()["invalid"] == "raise"
        np.testing.assert_array_equal(labels, y)
        seen.append(len(labels))
        return stock_rows(self, X, CODES)

    monkeypatch.setattr(StratifiedKFold, "_make_test_folds", rows)
    cv = RepeatedStratifiedKFold(n_splits=2, n_repeats=2, random_state=42)
    with np.errstate(all="raise"):
        run_cv(GenDWD(**OPTIONS), X, y, {}, cv=cv)
    assert seen == [len(y), len(y)]


def test_named_accuracy_counts_float_predictions_against_exact_uint64_classes():
    class FloatPredictions(GenDWD):
        def predict(self, X):
            return super().predict(X).astype(np.float64)

    classes = np.array([2**63, 2**63 + 1], dtype=np.uint64)
    y = classes[CODES]
    folds = list(StratifiedKFold(2).split(X, CODES))
    with np.errstate(all="raise"):
        _, _, _, _, results = run_cv(FloatPredictions(**OPTIONS), X, y, {},
                                     scoring="accuracy", cv=folds, refit_best=False)
        for (train, test), result in zip(folds, results, strict=True):
            control = FloatPredictions(**OPTIONS).fit(X[train], y[train])
            np.testing.assert_array_equal(control.classes_, classes)
            for part, rows in (("train", train), ("test", test)):
                predicted = control.predict(X[rows])
                assert predicted.dtype == np.float64
                correct = sum(int(p) == int(t) for p, t in zip(predicted, y[rows], strict=True))
                assert 0 < correct < len(rows)
                assert result[part + "_correct"] == [correct]
                assert result[part + "_score"] == [control.score(X[rows], y[rows])] == [correct / len(rows)]


@pytest.mark.parametrize("inner_hook", [False, True])
def test_inherited_split_iteration_preserves_callback_arithmetic(monkeypatch, inner_hook):
    from functools import wraps

    codes = np.array([0] * 6 + [1] * 2)
    y = np.where(codes, LIMIT, -LIMIT)
    seen = []

    def observe(labels):
        np.testing.assert_array_equal(labels, y)
        seen.append(np.geterr()["invalid"])

    if inner_hook:
        init = StratifiedKFold.__init__
        stock_split = StratifiedKFold.split

        @wraps(init)
        def install(self, *args, **kwargs):
            init(self, *args, **kwargs)

            def split(rows, labels, groups=None):
                observe(labels)
                yield from stock_split(self, rows, codes, groups)

            self.split = split

        monkeypatch.setattr(StratifiedKFold, "__init__", install)
        cv = RepeatedStratifiedKFold(n_splits=2, n_repeats=2, random_state=4)
    else:
        class Observed(StratifiedKFold):
            def _make_test_folds(self, X, labels):
                observe(labels)
                return super()._make_test_folds(X, codes)

        cv = Observed(2)
    with np.errstate(all="raise"):
        run_cv(GenDWD(**OPTIONS), X[:len(y)], y, {}, cv=cv)
    assert seen == ["raise"] * (2 if inner_hook else 1)


@pytest.mark.parametrize("base", [float, int])
def test_grouped_tagged_extremes_stratify_like_ordinary_ids(base):
    class Tag(base):
        pass

    codes = np.repeat([0, 1], 4)
    labels = np.array([Tag(LIMIT if i else -LIMIT) for i in codes], dtype=object)
    options = dict(lambd_vals=[.03], q_vals=[1.], cv=2, **OPTIONS)
    with np.errstate(all="raise"):
        control = GenDWDCV(**options).fit(X[:len(codes)], codes)
        model = GenDWDCV(**options).fit(X[:len(codes)], labels)
    for fold, reference in zip(model.all_cv_results_, control.all_cv_results_, strict=True):
        assert fold["test_correct"] == reference["test_correct"]
        assert fold["train_correct"] == reference["train_correct"]
    assert model.best_score_ == control.best_score_


def test_direct_scorer_validates_pos_label_exactly_with_mixed_list_classes():
    high = 2**63
    classes = [float(high), high + 1]
    y = np.array([high, high + 1], dtype=np.uint64)[CODES]

    class ListClasses(GenDWD):
        def fit(self, rows, labels):
            super().fit(rows, labels)
            self.classes_ = classes.copy()
            return self

        def predict(self, rows):
            return np.asarray(self.classes_, dtype=object)[(self.decision_function(rows) > 0).astype(int)]

    def metric(actual, predicted, *, pos_label):
        assert pos_label == high + 1
        return sum(int(a) == int(p) for a, p in zip(actual, predicted, strict=True)) / len(actual)

    def score(positive):
        return get_path_scores(ListClasses(**OPTIONS), X, y, X, y, make_scorer(metric, pos_label=positive), {})

    with np.errstate(all="raise"):
        result = score(high + 1)
        assert result["train_score"] == result["test_score"]
        with pytest.raises(ValueError, match="pos_label"):
            score(high + 2)
