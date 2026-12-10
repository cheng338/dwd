"""Public accuracy scores preserve the exact membership of extreme class IDs."""
import warnings

import numpy as np
import pytest
from sklearn.metrics import accuracy_score

from dwd.labels import classification_accuracy_targets, label_accuracy_score


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('kind', ['auto', 'fixed', 'svm'])
def test_conic_score_with_extreme_class_ids(dtype, kind):
    pytest.importorskip('cvxpy', exc_type=ImportError)
    from dwd.socp_dwd import DWD
    from dwd.svm import SVM

    options = {'solver': 'CLARABEL'}
    model = (SVM(C=0.025, solver_kws=options) if kind == 'svm'
             else DWD(C='auto' if kind == 'auto' else 1., solver_kws=options))
    X = np.arange(8., dtype=float).reshape(-1, 1)
    labels = np.array([-1] * 6 + [1] * 2, dtype=dtype) * np.finfo(dtype).max
    model.fit(X, labels)
    predictions = model.predict(X)
    observations = predictions.copy()
    observations[[1, 5]] *= -1
    weights = np.arange(1, 9)
    for policy in ('raise', 'warn'):
        with warnings.catch_warnings(), np.errstate(all=policy):
            warnings.simplefilter('error', RuntimeWarning)
            assert model.score(X, predictions) == 1.
            assert model.score(X, observations) == 6 / 8
            assert model.score(X, observations, sample_weight=weights) == 28 / 36


@pytest.mark.parametrize('container', ['array', 'list', 'series', 'column'])
def test_distinct_nearby_extremes_count_as_distinct_classes(container):
    limit = np.finfo(np.float64).max
    adjacent = np.nextafter(limit, 0.)
    observed = np.array([limit, adjacent, -limit, -adjacent])
    predicted = np.array([limit, limit, -adjacent, -adjacent])
    if container == 'series':
        observed = pytest.importorskip('pandas').Series(observed)
    elif container == 'list':
        observed = observed.tolist()
    elif container == 'column':
        observed = observed[:, None]
    with np.errstate(all='raise'):
        for truth, guesses in ((observed, predicted), (predicted, observed)):
            left, right = classification_accuracy_targets(truth, guesses)
            assert accuracy_score(left, right, normalize=False) == 2
            assert label_accuracy_score(truth, guesses, sample_weight=[1, 2, 4, 8]) == 9 / 15


def test_extreme_float_and_adjacent_uint64_ids_do_not_round_together():
    exact = np.array([2**63, 2**63 + 1, 2**64 - 1, 0], dtype=np.uint64)
    floats = np.array([2.**63, 2.**63, 2.**64, 0.])
    with np.errstate(all='raise'):
        for truth, guesses in ((exact, floats), (floats, exact)):
            assert label_accuracy_score(truth, guesses) == .5


@pytest.mark.parametrize('invalid', [.5, np.nan, np.inf])
def test_extreme_ids_do_not_admit_invalid_classification_targets(invalid):
    limit = np.finfo(float).max
    with np.errstate(all='ignore'), pytest.raises(ValueError):
        label_accuracy_score([limit, invalid], np.array([limit, -limit]))


def test_accuracy_validation_and_multilabel_subset_semantics():
    limit = np.finfo(float).max
    with np.errstate(all='raise'):
        with pytest.raises(ValueError):
            label_accuracy_score(np.array([limit, -limit]), np.array([limit]))
        with pytest.raises(ValueError):
            label_accuracy_score(np.array([limit, -limit]), np.array([limit, -limit]), sample_weight=[1])
        truth = np.array([[0., 1.], [1., 1.], [0., 0.]])
        predictions = np.array([[1., 1.], [1., 1.], [0., 1.]])
        assert label_accuracy_score(truth, predictions, sample_weight=[1, 2, 3]) == 2 / 6
