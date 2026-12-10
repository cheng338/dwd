"""Conic fits depend on class membership, including at finite dtype limits."""
import warnings

import numpy as np
import pytest
from scipy.sparse import csr_matrix
from sklearn.exceptions import DataConversionWarning, NotFittedError

pytest.importorskip('cvxpy', exc_type=ImportError)
from dwd.socp_dwd import DWD, auto_dwd_C, solve_dwd_socp
from dwd.svm import SVM, solve_svm


def make_estimator(kind):
    solver = {'solver': 'CLARABEL'}
    if kind == 'svm':
        return SVM(C=0.025, solver_kws=solver)
    return DWD(C='auto' if kind == 'auto' else 1.0, solver_kws=solver)


@pytest.mark.parametrize('kind', ['auto', 'fixed', 'svm'])
@pytest.mark.parametrize('policy', ['raise', 'warn'])
@pytest.mark.parametrize('dtype,storage', [(np.float64, np.asarray), (np.float32, csr_matrix)])
def test_extreme_class_ids_preserve_fit(kind, policy, dtype, storage):
    X = storage(np.arange(8, dtype=float).reshape(-1, 1))
    signs = np.array([-1] * 6 + [1] * 2, dtype=dtype)
    y = signs * np.finfo(dtype).max
    with warnings.catch_warnings(), np.errstate(all=policy):
        warnings.simplefilter('error', RuntimeWarning)
        reference = make_estimator(kind).fit(X, signs)
        model = make_estimator(kind).fit(X, y)
        if kind == 'auto':
            assert auto_dwd_C(X, y) == model.C_ == reference.C_
        np.testing.assert_array_equal(model.classes_, [y[0], y[-1]])
        assert model.classes_.dtype == y.dtype
        np.testing.assert_array_equal(model.coef_, reference.coef_)
        np.testing.assert_array_equal(model.intercept_, reference.intercept_)
        np.testing.assert_array_equal(model.decision_function(X), reference.decision_function(X))
        predicted = model.predict(X)
        assert predicted.dtype == y.dtype
        np.testing.assert_array_equal(predicted, np.where(reference.predict(X) > 0, y[-1], y[0]))
        assert np.geterr()['invalid'] == policy


@pytest.mark.parametrize('kind', ['auto', 'fixed', 'svm'])
@pytest.mark.parametrize('container', ['list', 'series', 'column', 'subclass'])
def test_extreme_class_id_containers(kind, container):
    X = np.arange(8, dtype=float).reshape(-1, 1)
    limit = np.finfo(float).max
    labels = np.array([-limit] * 6 + [limit] * 2)
    if container == 'series':
        y = pytest.importorskip('pandas').Series(labels)
    elif container == 'subclass':
        class ReportedInteger(np.ndarray):
            @property
            def dtype(self):
                return np.dtype('int64')

        y = labels.view(ReportedInteger)
    elif container == 'column':
        y = labels[:, None]
    else:
        y = labels.tolist()
    with warnings.catch_warnings(record=True) as caught, np.errstate(all='raise'):
        warnings.simplefilter('always', DataConversionWarning)
        warnings.simplefilter('error', RuntimeWarning)
        model = make_estimator(kind).fit(X, y)
        assert model.classes_.dtype == labels.dtype
    np.testing.assert_array_equal(model.classes_, [-limit, limit])
    assert sum(issubclass(w.category, DataConversionWarning) for w in caught) == (container == 'column')


@pytest.mark.parametrize('kind', ['auto', 'fixed', 'svm'])
@pytest.mark.parametrize('bad', [np.nan, np.inf, -np.inf])
def test_nonfinite_label_refit_clears_model(kind, bad):
    X = np.arange(8, dtype=float).reshape(-1, 1)
    limit = np.finfo(float).max
    y = np.array([-limit] * 6 + [limit] * 2)
    with np.errstate(all='raise'):
        model = make_estimator(kind).fit(X, y)
        y[-1] = bad
        with pytest.raises(ValueError, match='NaN|infinity'):
            model.fit(X, y)
        with pytest.raises(NotFittedError):
            model.predict(X)


@pytest.mark.parametrize('kind', ['fixed', 'svm'])
def test_feature_conversion_keeps_callers_arithmetic_policy(kind):
    class Features:
        def __array__(self, dtype=None, copy=None):
            np.sqrt(-1.0)
            return np.arange(8.0).reshape(-1, 1)

    y = np.array([-1.0] * 6 + [1.0] * 2)
    with np.errstate(invalid='raise'), pytest.raises(FloatingPointError, match='sqrt'):
        make_estimator(kind).fit(Features(), y)


@pytest.mark.parametrize('solve', [solve_dwd_socp, solve_svm])
def test_direct_solver_accepts_extreme_ids_and_revalidates(solve):
    X = np.arange(8, dtype=float).reshape(-1, 1)
    signs = np.array([-1.] * 6 + [1.] * 2)
    y = signs * np.finfo(float).max
    kwargs = {'C': 0.025, 'solver_kws': {'solver': 'CLARABEL'}}
    with np.errstate(all='raise'):
        ordinary = solve(X, signs, **kwargs)
        extreme = solve(X, y, **kwargs)
        for actual, expected in zip(extreme[:-1], ordinary[:-1]):
            np.testing.assert_array_equal(actual, expected)
        assert extreme[-1].status == ordinary[-1].status
        y[-1] = np.inf
        with pytest.raises(ValueError, match='infinity'):
            solve(X, y, **kwargs)
