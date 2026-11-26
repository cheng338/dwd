"""Native CV reports the observed solver outcome beside each candidate score."""
import numpy as np
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin, clone

from dwd.cv import run_cv
from dwd.gen_dwd import GenDWD, GenDWDCV
from dwd.gen_kern_dwd import KernGDWD, KernGDWDCV


X = np.array([[-2., 1.], [-1., 0.], [1., 1.], [2., 0.],
              [-3., 2.], [-2., 2.], [3., 2.], [2., 3.]])
Y = np.array([-1, -1, 1, 1, -1, -1, 1, 1])
FOLDS = [(np.arange(4), np.arange(4, 8)), (np.arange(4, 8), np.arange(4))]


@pytest.mark.parametrize('estimator', [GenDWD, KernGDWD])
def test_each_returned_fold_assessment_is_captured_before_estimator_reuse(estimator):
    model = estimator(max_iter=1, stopping='optimality')
    _, _, refit, aggregate, folds = run_cv(model, X, Y, {'tol': [1e-14, 1e3]}, cv=FOLDS,
                                           scoring=lambda clf, X, y: .5)
    assert aggregate['tied_best'] == [True, True]
    assert aggregate['selected'] == [True, False]
    assert aggregate['stationarity'][0]['missed'] == 2
    assert aggregate['stationarity'][1]['met'] == 2
    for i, candidate in enumerate(aggregate['params']):
        controls = dict(stopping='optimality', max_iter=1, tol=candidate['tol'], obj_tol=1e-5)
        assert aggregate['solver_settings'][i] == controls
        reasons = {}
        for (train, _), fold in zip(FOLDS, folds, strict=True):
            expected = clone(model).set_params(**candidate).fit(X[train], Y[train])
            diagnostic = fold['diagnostics'][i]
            assert diagnostic['stationarity_checked'] is True
            assert diagnostic['converged'] is bool(expected.converged_)
            assert diagnostic['stationarity_residual'] == pytest.approx(expected.stationarity_residual_)
            assert diagnostic['n_iter'] == expected.n_iter_
            assert diagnostic['returned_iteration'] == expected.returned_iteration_
            reason = expected.termination_reason_
            assert diagnostic['termination_reason'] == reason
            reasons[reason] = reasons.get(reason, 0) + 1
        assert aggregate['stationarity'][i]['termination_reasons'] == reasons
        assert aggregate['stationarity'][i]['unknown'] == 0
    assert refit.tol == 1e-14 and refit.converged_ is False


@pytest.mark.parametrize('estimator', [GenDWDCV, KernGDWDCV])
def test_wrappers_expose_fold_outcomes_and_independent_refit(estimator):
    model = estimator(cv=FOLDS, lambd_vals=[.1, .1], q_vals=[1.], max_iter=0).fit(X, Y)
    assert model.agg_cv_results_['selected'] == [True, False]
    assert model.agg_cv_results_['tied_best'] == [True, True]
    assert model.agg_cv_results_['stationarity'] == [
        dict(met=0, missed=2, unknown=0, termination_reasons={'max_iter': 2})] * 2
    assert all(len(fold['diagnostics']) == 2 for fold in model.all_cv_results_)
    assert model.best_estimator_.termination_reason_ == 'max_iter'


class WithoutAssessment(ClassifierMixin, BaseEstimator):
    def cv_init(self, X):
        return self

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.converged_ = False
        return self

    @property
    def termination_reason_(self):
        raise AssertionError('CV must not evaluate custom diagnostic descriptors')


def test_custom_estimator_without_an_assessment_is_unknown():
    _, _, refit, aggregate, _ = run_cv(WithoutAssessment(), X, Y, {}, cv=FOLDS,
                                       scoring=lambda clf, X, y: 1, refit_best=False)
    assert refit is None
    assert aggregate['stationarity'] == [
        {'met': 0, 'missed': 0, 'unknown': 2, 'termination_reasons': {'unknown': 2}}]


def test_kernel_cv_reports_effective_zero_dimensional_tolerances():
    model = KernGDWD(max_iter=np.int64(1), obj_tol=np.array(3e-5))
    _, _, _, aggregate, folds = run_cv(
        model, X, Y, {'tol': [np.array(2e-6), np.float64(1e-7)]}, cv=FOLDS, refit_best=False)
    for index, tol in enumerate((2e-6, 1e-7)):
        controls = dict(stopping='objective', max_iter=1, obj_tol=3e-5, tol=tol)
        assert aggregate['solver_settings'][index] == controls
        for fold in folds:
            assert {k: fold['diagnostics'][index][k] for k in controls} == controls
