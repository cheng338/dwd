"""Worker-visible CV state after the selected splitter yields its last fold."""
import joblib
import numpy as np
import pytest
from joblib import parallel_config
from sklearn.dummy import DummyRegressor
from sklearn.model_selection import BaseCrossValidator, GridSearchCV, KFold, PredefinedSplit, check_cv

from dwd.model_selection import fit_shared_fold_search


@pytest.mark.parametrize('form', ['list', 'tuple', 'predefined', 'in-place-list', 'in-place-checked',
                                  'property-list', 'slot-list', 'forwarded-list', 'stateful-list'])
@pytest.mark.parametrize('mode', [None, 'r', 'c'], ids=['owning', 'read-only', 'private'])
def test_worker_scorer_reads_live_cv(tmp_path, form, mode):
    rows = np.arange(12)
    X, y = rows[:, None], rows % 2
    y[-1] = 0
    even, odd = rows[::2].copy(), rows[1::2].copy()
    path = tmp_path / 'cv.joblib'
    if form == 'predefined':
        assignments = rows % 2 if mode == 'c' else 1 - rows % 2
        joblib.dump(PredefinedSplit(assignments), path)
    else:
        joblib.dump(even if mode == 'c' else odd, path)

    class Choose(GridSearchCV):
        def _run_search(self, evaluate_candidates):
            if form.startswith('in-place'):
                selected = Redirect()
                selected.search = self
                evaluate_candidates([{'constant': 0}, {'constant': 1}], cv=selected)
            else:
                super()._run_search(evaluate_candidates)

    class Property(GridSearchCV):
        @property
        def cv(self):
            return self.fold_source

        @cv.setter
        def cv(self, value):
            self.fold_source = value

    class Forwarded(Property):
        def __getattribute__(self, name):
            if name == 'cv':
                name = 'fold_source'
            return super().__getattribute__(name)

    class Slot(Property):
        __slots__ = ('fold_source',)

        def __getstate__(self):
            return dict(vars(self), fold_source=self.fold_source)

        def __setstate__(self, state):
            self.fold_source = state.pop('fold_source')
            vars(self).update(state)

    class Stateful(Property):
        @property
        def cv(self):
            self.cv_reads = vars(self).get('cv_reads', 0) + 1
            return self.fold_source

        @cv.setter
        def cv(self, value):
            self.fold_source = value

    class Redirect(BaseCrossValidator):
        def get_n_splits(self, X=None, y=None, groups=None):
            return 2

        def split(self, X, y=None, groups=None):
            if form == 'stateful-list':
                self.search.reads_at_split = self.search.cv_reads
            yield even, odd
            yield odd, even
            held = joblib.load(path, mmap_mode=mode)
            if mode == 'c':
                held[:] = odd
            folds = [(even, held), (odd, even)]
            if form.startswith('in-place'):
                self.search.first_record[1] = held
            else:
                self.search.cv = tuple(folds) if form == 'tuple' else folds

    def grid(jobs):
        if form == 'predefined':
            cv = joblib.load(path, mmap_mode=mode)
            if mode == 'c':
                cv.test_fold[:] = 1 - cv.test_fold
        elif form.startswith('in-place'):
            first = [even, odd]
            cv = [first, (odd, even)]
            if form == 'in-place-checked':
                cv = check_cv(cv)
        else:
            cv = Redirect()
        if form.startswith('in-place'):
            cls = Choose
        else:
            cls = {'property-list': Property, 'slot-list': Slot, 'forwarded-list': Forwarded,
                   'stateful-list': Stateful}.get(form, GridSearchCV)
        search = cls(DummyRegressor(strategy='constant'), {'constant': [0, 1]}, cv=cv,
                     n_jobs=jobs, error_score='raise')
        if form.startswith('in-place'):
            search.first_record = first
        if isinstance(cv, Redirect):
            cv.search = search

        def score(estimator, X, y):
            live = search.cv
            test = next(live.split())[1] if hasattr(live, 'split') else live[0][1]
            weight = 3. if np.array_equal(X[:, 0], test) else 1.
            return -weight * np.mean(np.abs(y - estimator.predict(X)))

        search.scoring = score
        return search

    serial = grid(1).fit(X, y)
    np.testing.assert_array_equal(serial.cv_results_['mean_test_score'], [-1.25, -.75])
    search = grid(2)
    with parallel_config(backend='loky', inner_max_num_threads=1, max_nbytes=None):
        if form in ('forwarded-list', 'stateful-list'):
            with pytest.raises(ValueError, match='dynamically computed CV.*n_jobs=1'):
                fit_shared_fold_search(search, X, y)
            assert not search.shared_fold_info['completed']
            assert {'cv_results_', 'best_estimator_', 'best_params_'}.isdisjoint(vars(search))
            if form == 'stateful-list':
                # Only sklearn's own setup lookups can reach the getter.
                assert search.cv_reads == serial.reads_at_split
        elif mode == 'c':
            with pytest.raises(ValueError, match='n_jobs=1'):
                fit_shared_fold_search(search, X, y)
            assert not search.shared_fold_info['completed']
            assert {'cv_results_', 'best_estimator_', 'best_params_'}.isdisjoint(vars(search))
        else:
            fit_shared_fold_search(search, X, y)
            np.testing.assert_array_equal(search.cv_results_['mean_test_score'], serial.cv_results_['mean_test_score'])
            assert search.best_params_ == serial.best_params_ == {'constant': 1}
            np.testing.assert_array_equal(search.predict(X), serial.predict(X))


@pytest.mark.parametrize('form', ['kfold', 'predefined', 'records'])
def test_dynamic_public_cv_with_standard_splits(form):
    class Logged(GridSearchCV):
        @property
        def cv(self):
            self.reads = vars(self).get('reads', 0) + 1
            return self.stored

        @cv.setter
        def cv(self, value):
            self.stored = value

    rows = np.arange(12)
    X, y = rows[:, None], rows % 2

    def grid(jobs):
        cv = KFold(2)
        if form == 'predefined':
            cv = PredefinedSplit(rows % 2)
        elif form == 'records':
            cv = list(cv.split(X))
        return Logged(DummyRegressor(strategy='constant'), {'constant': [0, 1]}, cv=cv,
                      n_jobs=jobs, scoring='neg_mean_absolute_error', error_score='raise')

    stock = grid(1).fit(X, y)
    with parallel_config(backend='loky', inner_max_num_threads=1):
        trial = fit_shared_fold_search(grid(2), X, y)
    np.testing.assert_array_equal(trial.cv_results_['mean_test_score'], stock.cv_results_['mean_test_score'])
    assert trial.best_params_ == stock.best_params_
    np.testing.assert_array_equal(trial.predict(X), stock.predict(X))
