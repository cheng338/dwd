"""Exercise the public search helper when a dependency's private layout changes."""
import ast
from collections import OrderedDict, deque
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from functools import partial, wraps
from importlib import import_module
from importlib.util import module_from_spec, spec_from_file_location
from inspect import getsource, getsourcelines, unwrap
from io import BytesIO
from os import environ, getpid
from pathlib import Path
from pickle import HIGHEST_PROTOCOL, Pickler
import subprocess
import sys
from textwrap import dedent, indent
from types import CodeType, FunctionType, ModuleType, SimpleNamespace
from weakref import WeakKeyDictionary

import joblib
import numpy as np
import pytest
import sklearn
from joblib import parallel_config
from sklearn import base
from sklearn.dummy import DummyRegressor
from sklearn.model_selection import BaseCrossValidator, GridSearchCV, KFold, check_cv

from dwd import model_selection as selection
from dwd.kern_md import KernMD


if hasattr(GridSearchCV, 'set_callbacks'):
    from sklearn import callback as _callbacks

    FitCallback = _callbacks.FitCallback
    # In sklearn 1.9 max_propagation_depth alone satisfies the protocol.
    _AutoPropagation = getattr(_callbacks, 'AutoPropagatedCallbackMixin', object)
else:
    FitCallback = _AutoPropagation = object


@pytest.mark.parametrize('state', ['routing', 'record', 'annotated', 'private-request', 'private-record',
                                   'private-class-field', 'custom-reduction', 'registered-reduction'])
def test_splitter_group_alias_and_configuration(tmp_path, monkeypatch, state):
    from copyreg import dispatch_table
    from sklearn import config_context
    from sklearn.model_selection import GroupKFold
    from sklearn.utils.metadata_routing import MetadataRequest

    class SiteFolds(GroupKFold):
        pass

    class Config:
        __slots__ = ('rows', 'parent')

    class Custom(Config):
        def __getstate__(self):
            return {'rows': self.rows}

    class Annotated:
        order: int

    X = np.arange(12)[:, None]
    y = (X[:, 0] % 3 != 0).astype(int)
    sites = np.arange(len(y)) // 2
    path = tmp_path / 'site-order.npy'
    np.save(path, np.zeros_like(sites))
    private = np.load(path, mmap_mode='c')
    private[:] = sites
    try:
        with config_context(enable_metadata_routing=True), parallel_config(backend='loky', inner_max_num_threads=1):
            cv = SiteFolds(3).set_split_request(groups='site')
            request = next(value for value in vars(cv).values() if isinstance(value, MetadataRequest))
            if state == 'private-request':
                request.split.source = private
            elif state == 'annotated':
                cv.config = Annotated()
                cv.config.order = 1
            elif state != 'routing':
                config = Custom() if state == 'custom-reduction' else Config()
                config.rows = private if state == 'private-record' else sites
                config.parent = cv
                if state == 'private-class-field':
                    Config.source = private
                if state == 'registered-reduction':
                    monkeypatch.setitem(dispatch_table, Config, lambda value: (Config, ()))
                cv.config = config

            def grid(jobs):
                return GridSearchCV(DummyRegressor(strategy='constant'), {'constant': [0, 1]}, cv=cv,
                                    scoring='neg_mean_absolute_error', n_jobs=jobs, error_score='raise')

            expected = grid(1).fit(X, y, site=sites)
            trial = grid(2)
            if state in ('routing', 'record', 'annotated'):
                selection.fit_shared_fold_search(trial, X, y, site=sites)
                for key in ('split0_test_score', 'split1_test_score', 'split2_test_score',
                            'mean_test_score', 'rank_test_score'):
                    np.testing.assert_array_equal(trial.cv_results_[key], expected.cv_results_[key])
                assert trial.best_params_ == expected.best_params_ == {'constant': 1}
                np.testing.assert_array_equal(trial.predict(X), expected.predict(X))
            else:
                with pytest.raises(ValueError, match='stored records.*n_jobs=1'):
                    selection.fit_shared_fold_search(trial, X, y, site=sites)
                assert not trial.shared_fold_info['completed'] and not hasattr(trial, 'cv_results_')
                assert not hasattr(trial, 'best_estimator_')
    finally:
        private._mmap.close()


@pytest.mark.parametrize('access', ['getattr', 'getattribute'])
@pytest.mark.parametrize('private', [False, True], ids=['owning', 'private'])
@pytest.mark.parametrize('role', ['public', 'override', 'replacement'])
def test_delegated_splitter_scorer_reads_parent_indices(tmp_path, access, private, role):
    rows = np.arange(12)
    even, odd = rows[::2].copy(), rows[1::2].copy()
    X, y = rows[:, None], rows % 2
    y[-1] = 0
    path = tmp_path / 'indices.npy'
    np.save(path, even)
    test = np.load(path, mmap_mode='c') if private else odd.copy()
    test[:] = odd

    class Records:
        def __init__(self, pairs):
            self.pairs = pairs

        def split(self, X=None, y=None, groups=None):
            for train, test in self.pairs:
                yield np.array(train, copy=True), np.array(test, copy=True)

        def get_n_splits(self, X=None, y=None, groups=None):
            return len(self.pairs)

    class Delegate:
        def __init__(self, inner):
            self.inner = inner

        def __getattr__(self, name):
            if name in ('split', 'get_n_splits'):
                return getattr(self.inner, name)
            raise AttributeError(name)

    class Forward:
        def __init__(self, inner):
            self.inner = inner

        def __getattribute__(self, name):
            if name in ('split', 'get_n_splits'):
                return getattr(object.__getattribute__(self, 'inner'), name)
            return object.__getattribute__(self, name)

    class ChooseFolds(GridSearchCV):
        def _run_search(self, evaluate_candidates):
            if role == 'replacement':
                self.cv = self.delegate
            evaluate_candidates([{'constant': 0}, {'constant': 1}],
                                cv=self.delegate if role == 'override' else None)

    def grid(jobs):
        records = Records(((even, test), (odd, even)))
        outer = Delegate if access == 'getattr' else Forward
        delegate = outer(Delegate(records))
        cls = GridSearchCV if role == 'public' else ChooseFolds
        cv = delegate if role == 'public' else [(even, odd), (odd, even)]
        search = cls(DummyRegressor(strategy='constant'), {'constant': [0, 1]},
                     cv=cv, n_jobs=jobs, error_score='raise')
        if role != 'public':
            search.delegate = delegate

        def score(estimator, X, y):
            splitter = search.delegate if role == 'override' else search.cv
            reference = next(splitter.split())[1]
            weight = 3 if np.array_equal(X[:, 0], reference) else 1
            return -weight * np.mean(np.abs(y - estimator.predict(X)))

        search.scoring = score
        return search

    try:
        stock = grid(1).fit(X, y)
        np.testing.assert_array_equal(stock.cv_results_['mean_test_score'], [-1.25, -.75])
        trial = grid(2)
        with parallel_config(backend='loky', inner_max_num_threads=1, max_nbytes=None):
            if private:
                with pytest.raises(ValueError, match='n_jobs=1'):
                    selection.fit_shared_fold_search(trial, X, y)
                assert not trial.shared_fold_info['completed']
                assert {'cv_results_', 'best_index_', 'best_params_', 'best_estimator_'}.isdisjoint(vars(trial))
            else:
                selection.fit_shared_fold_search(trial, X, y)
                for key in ('split0_test_score', 'split1_test_score', 'mean_test_score', 'rank_test_score'):
                    np.testing.assert_array_equal(trial.cv_results_[key], stock.cv_results_[key])
                assert trial.best_params_ == stock.best_params_ == {'constant': 1}
                np.testing.assert_array_equal(trial.predict(X), stock.predict(X))
        np.testing.assert_array_equal(np.load(path), even)
    finally:
        if private:
            test._mmap.close()


def test_iterable_delegate_binds_split_as_often_as_sklearn():
    class IterableCV:
        def __init__(self):
            self.inner = KFold(3)
            self.split_lookups = 0

        def __getattr__(self, name):
            if name == 'split':
                self.split_lookups += 1
                return self.inner.split
            if name == 'get_n_splits':
                return self.inner.get_n_splits
            raise AttributeError(name)

        def __iter__(self):
            raise AssertionError('sklearn selected this CV as a splitter')

    def grid():
        return GridSearchCV(DummyRegressor(strategy='constant'), {'constant': [0, 1]},
                            cv=IterableCV(), n_jobs=2, scoring='neg_mean_absolute_error',
                            error_score='raise')

    X = np.arange(12)[:, None]
    y = X[:, 0] % 2
    with parallel_config(backend='loky', inner_max_num_threads=1):
        stock = grid().fit(X, y)
        trial = selection.fit_shared_fold_search(grid(), X, y)
    assert trial.cv.split_lookups == stock.cv.split_lookups
    np.testing.assert_array_equal(trial.cv_results_['mean_test_score'], stock.cv_results_['mean_test_score'])


def test_cold_import_and_search_when_empty_cv_is_rejected():
    # Start with the same package/dependency roots as pytest (also under
    # the installed-wheel and minimum-version environments).
    roots = [str(Path(module.__file__).resolve().parents[1]) for module in (selection, sklearn)]
    script = """
import sys
sys.path[:0] = sys.argv[1:]
import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.model_selection import GridSearchCV, check_cv
rows = np.arange(8)
folds = [(rows[::2], rows[1::2]), (rows[1::2], rows[::2])]
cls = type(check_cv(folds))
original = cls.__init__
calls = []
def nonempty(self, cv):
    original(self, cv)
    calls.append(self.get_n_splits())
    if not calls[-1]:
        raise ValueError('at least one split is required')
cls.__init__ = nonempty
from dwd.model_selection import fit_shared_fold_search
assert not calls, calls
def grid():
    return GridSearchCV(DummyRegressor(strategy='constant'), {'constant': [0, 1]},
                        cv=folds, n_jobs=1, scoring='neg_mean_absolute_error')
X, y = rows[:, None], np.ones(len(rows))
for search in (grid().fit(X, y), fit_shared_fold_search(grid(), X, y)):
    np.testing.assert_array_equal(search.cv_results_['mean_test_score'], [-1., 0.])
    assert search.best_params_ == {'constant': 1}
    np.testing.assert_array_equal(search.predict([[0]]), [1.])
"""
    result = subprocess.run([sys.executable, '-IB', '-c', script, *roots], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize('container', [list, tuple, iter], ids=['list', 'tuple', 'one-pass'])
@pytest.mark.parametrize('checked', [False, True], ids=['raw', 'prechecked'])
@pytest.mark.parametrize('private', [False, True], ids=['owning', 'copy-on-write'])
def test_checked_type_varies_with_iterable(monkeypatch, tmp_path, container, checked, private):
    rows = np.arange(12)
    X, y = rows[:, None], rows % 2
    even, odd = rows[::2].copy(), rows[1::2].copy()
    native = type(check_cv([(even, odd), (even, odd)]))

    class TupleWrapper(native):
        pass

    class IteratorWrapper(BaseCrossValidator):
        # A distinct implementation may use the same public splitter protocol.
        __init__ = native.__init__
        split = native.split
        get_n_splits = native.get_n_splits

    def by_container(cv, *args, **kwargs):
        if type(cv) is tuple:
            return TupleWrapper(cv)
        if isinstance(cv, Iterator):
            return IteratorWrapper(cv)
        return check_cv(cv, *args, **kwargs)

    monkeypatch.setattr(sys.modules[GridSearchCV.__module__], 'check_cv', by_container)
    test_rows = odd
    if private:
        path = tmp_path / 'holdout.npy'
        np.save(path, even)
        test_rows = np.load(path, mmap_mode='c')
        test_rows[:] = odd

    def make_grid(jobs, refits):
        # Each fit gets fresh source records, including a fresh one-pass iterator.
        folds = container([(even, test_rows), (even[:4].copy(), test_rows)])
        cv = by_container(folds) if checked else folds

        def refit(results):
            best = int(np.argmax(results['mean_test_score']))
            refits.append(best)
            return best

        return GridSearchCV(DummyRegressor(strategy='constant'), {'constant': [0, 1]},
                            cv=cv, scoring='neg_mean_absolute_error', n_jobs=jobs,
                            refit=refit, error_score='raise')

    serial_refits = []
    reference = make_grid(1, serial_refits).fit(X, y)
    assert serial_refits == [1] and reference.best_params_ == {'constant': 1}
    np.testing.assert_array_equal(reference.cv_results_['mean_test_score'], [-1., 0.])

    process_refits = []
    search = make_grid(2, process_refits)
    with parallel_config(backend='loky', inner_max_num_threads=1):
        try:
            selection.fit_shared_fold_search(search, X, y)
        except ValueError as error:
            if not private:
                raise
            assert 'n_jobs=1' in str(error) or 'threading' in str(error)
            assert not process_refits and not search.shared_fold_info['completed']
            assert {'cv_results_', 'best_index_', 'best_params_', 'best_estimator_'}.isdisjoint(vars(search))
        else:
            for key in ('split0_test_score', 'split1_test_score', 'mean_test_score', 'rank_test_score'):
                np.testing.assert_array_equal(search.cv_results_[key], reference.cv_results_[key])
            assert search.shared_fold_info['completed'] and process_refits == [1]
            assert search.best_index_ == 1 and search.best_params_ == reference.best_params_
            np.testing.assert_array_equal(search.predict(X), reference.predict(X))


@pytest.mark.parametrize('private', [False, True], ids=['owning', 'copy-on-write'])
@pytest.mark.parametrize('storage', ['emitted-only', 'emitted-index', 'emitted-series', 'retained-source'])
def test_external_prechecked_splitter_transport(tmp_path, monkeypatch, private, storage):
    rows = np.arange(12)
    X, y = rows[:, None], rows % 2
    even, odd = rows[::2].copy(), rows[1::2].copy()
    native = type(check_cv([(even, odd)]))
    path = tmp_path / 'heldout.npy'
    np.save(path, even)
    buffer = np.load(path, mmap_mode='c') if private else odd.copy()
    buffer[:] = odd
    test = buffer
    if storage in ('emitted-index', 'emitted-series'):
        pd = pytest.importorskip('pandas')
        constructor = pd.Index if storage == 'emitted-index' else pd.Series
        test = constructor(buffer, copy=False)
        assert np.shares_memory(test.to_numpy(copy=False), buffer)
    retained = storage == 'retained-source'

    class RetainedSource(BaseCrossValidator):
        # Its native count and split expose owning indices. A scorer that
        # receives the search also sees the old records retained by __init__.
        def __init__(self, folds):
            self.source = tuple(folds)
            self.cv = [(tr, np.array(te, copy=True)) for tr, te in self.source]

        split = native.split
        get_n_splits = native.get_n_splits

    class EmittedOnly(BaseCrossValidator):
        def __init__(self, folds):
            self.rows = tuple(folds)
            self.calls = 0

        def get_n_splits(self, X=None, y=None, groups=None):
            return len(self.rows)

        def split(self, X, y=None, groups=None):
            self.calls += 1
            assert self.calls == 1
            yield from self.rows

    def normalize(cv, *args, **kwargs):
        if type(cv) is list:
            return (RetainedSource if retained else EmittedOnly)(cv)
        return check_cv(cv, *args, **kwargs)

    monkeypatch.setattr(sys.modules[GridSearchCV.__module__], 'check_cv', normalize)

    def grid(jobs):
        cv = normalize([(even, test), (even[:4], test)])
        result = GridSearchCV(DummyRegressor(strategy='constant'), {'constant': [0, 1]},
                              cv=cv, n_jobs=jobs, error_score='raise')

        def score(estimator, X, y):
            target = bool(np.all(y == 1))
            if retained:
                target &= bool(result.cv.source[0][1][0] == 1)
            return -abs(estimator.constant - int(target))

        result.scoring = score
        return result

    try:
        stock = grid(1).fit(X, y)
        np.testing.assert_array_equal(stock.cv_results_['mean_test_score'], [-1., 0.])
        search = grid(2)
        with parallel_config(backend='loky', inner_max_num_threads=1, max_nbytes=None):
            if private:
                with pytest.raises(ValueError, match='n_jobs=1'):
                    selection.fit_shared_fold_search(search, X, y)
                assert not search.shared_fold_info['completed'] and not hasattr(search, 'cv_results_')
            else:
                selection.fit_shared_fold_search(search, X, y)
                np.testing.assert_array_equal(search.cv_results_['mean_test_score'],
                                              stock.cv_results_['mean_test_score'])
                assert search.best_params_ == stock.best_params_ == {'constant': 1}
        if not retained:
            assert search.cv.calls == 1
    finally:
        if private:
            buffer._mmap.close()


@pytest.mark.parametrize('role', ['checked', 'override', 'unused-public', 'unused-checked',
                                  'replacement-during-split', 'native-replacement-during-split'])
@pytest.mark.parametrize('storage', ['owning', 'private', 'retained-after-yield'])
def test_scored_public_split_uses_parent_records(tmp_path, role, storage):
    rows = np.arange(12)
    even, odd = rows[::2].copy(), rows[1::2].copy()
    X, y = rows[:, None], rows % 2
    y[-1] = 0
    path = tmp_path / 'holdout.npy'
    np.save(path, even)

    class Stored(BaseCrossValidator):
        def __init__(self):
            self.records = ((even, odd), (odd, even))
            if storage == 'private':
                self.retain()

        def retain(self):
            private = np.load(path, mmap_mode='c')
            private[:] = odd
            self.records = ((even, private), (odd, even))

        def get_n_splits(self, X=None, y=None, groups=None):
            return len(self.records)

        def split(self, X=None, y=None, groups=None):
            for train, test in self.records:
                yield np.array(train, copy=True), np.array(test, copy=True)
            if storage == 'retained-after-yield':
                self.retain()

    class ChooseFolds(GridSearchCV):
        def _run_search(self, evaluate_candidates):
            alternate = None
            if role == 'unused-public':
                self.cv = self.scoring_folds
            elif role == 'unused-checked':
                self.cv = alternate = check_cv([(even, odd), (odd, even)])
            elif role == 'override':
                alternate = self.scoring_folds
            evaluate_candidates([{'constant': 0}, {'constant': 1}], cv=alternate)

    class Redirect(BaseCrossValidator):
        def get_n_splits(self, X=None, y=None, groups=None):
            return 2

        def split(self, X, y=None, groups=None):
            yield even, odd
            yield odd, even
            retained = self.search.scoring_folds
            self.search.cv = check_cv(retained.records) if role == 'native-replacement-during-split' else retained

    def grid(jobs):
        stored = Stored()
        cv = stored if role in ('checked', 'unused-checked') else [(even, odd), (odd, even)]
        search = ChooseFolds(DummyRegressor(strategy='constant'), {}, cv=cv, n_jobs=jobs, error_score='raise')
        search.scoring_folds = stored
        if role.endswith('replacement-during-split'):
            search.cv = Redirect()
            search.cv.search = search

        def score(estimator, X, y):
            splitter = search.cv if role.endswith('replacement-during-split') else search.scoring_folds
            test = next(splitter.split())[1]
            weight = 3. if np.array_equal(X[:, 0], test) else 1.
            return -weight * np.mean(np.abs(y - estimator.predict(X)))

        search.scoring = score
        return search

    stock = grid(1).fit(X, y)
    np.testing.assert_array_equal(stock.cv_results_['mean_test_score'], [-1.25, -.75])
    search = grid(2)
    with parallel_config(backend='loky', inner_max_num_threads=1, max_nbytes=None):
        expect_private = storage == 'private' or storage == 'retained-after-yield' and role in ('checked', 'override')
        if expect_private:
            with pytest.raises(ValueError, match='n_jobs=1'):
                selection.fit_shared_fold_search(search, X, y)
            assert not search.shared_fold_info['completed']
            assert {'best_params_', 'cv_results_', 'best_estimator_'}.isdisjoint(vars(search))
        else:
            selection.fit_shared_fold_search(search, X, y)
            np.testing.assert_array_equal(search.cv_results_['mean_test_score'], stock.cv_results_['mean_test_score'])
            assert search.best_params_ == stock.best_params_ == {'constant': 1}
            np.testing.assert_array_equal(search.predict(X), stock.predict(X))


@pytest.mark.parametrize('delegated', [False, True])
def test_generated_splitter_with_random_state(delegated):
    class Inherited(KFold):
        pass

    class Delegated(BaseCrossValidator):
        def __init__(self, rng):
            self.inner = KFold(3, shuffle=True, random_state=rng)

        def split(self, X, y=None, groups=None):
            return self.inner.split(X, y)

        def get_n_splits(self, X=None, y=None, groups=None):
            return self.inner.get_n_splits(X, y)

    def grid(jobs):
        rng = np.random.RandomState(41)
        cv = Delegated(rng) if delegated else Inherited(3, shuffle=True, random_state=rng)
        return GridSearchCV(DummyRegressor(strategy='constant'), {'constant': [0, 1]}, cv=cv,
                            scoring='neg_mean_absolute_error', n_jobs=jobs, error_score='raise')

    X = np.arange(12)[:, None]
    y = X[:, 0] % 2
    stock = grid(1).fit(X, y)
    with parallel_config(backend='loky', inner_max_num_threads=1):
        fitted = selection.fit_shared_fold_search(grid(2), X, y)
    for key in ('split0_test_score', 'split1_test_score', 'split2_test_score', 'mean_test_score'):
        np.testing.assert_array_equal(fitted.cv_results_[key], stock.cv_results_[key])
    assert fitted.best_params_ == stock.best_params_


@pytest.mark.parametrize('config', ['frame', 'rng', 'seed-sequence', 'repeated', 'repeated-stratified'])
def test_splitter_ordinary_configuration_matches_serial(config):
    from sklearn.model_selection import RepeatedKFold, RepeatedStratifiedKFold

    X = np.arange(16)[:, None]
    y = (X[:, 0] >= 3).astype(int)

    class Configured(BaseCrossValidator):
        def __init__(self):
            if config == 'frame':
                pd = pytest.importorskip('pandas')
                self.config = pd.DataFrame({'row': np.arange(len(y))})
            elif config == 'rng':
                self.config = np.random.RandomState([41, 2])
            elif config == 'seed-sequence':
                self.config = np.random.RandomState(np.random.MT19937(np.array([41, 2], dtype=np.uint32)))
            else:
                cls = RepeatedKFold if config == 'repeated' else RepeatedStratifiedKFold
                self.config = cls(n_splits=2, n_repeats=2, random_state=41)

        def get_n_splits(self, X=None, y=None, groups=None):
            return self.config.get_n_splits() if config.startswith('repeated') else 2

        def split(self, X, y=None, groups=None):
            if config.startswith('repeated'):
                yield from self.config.split(X, y)
            else:
                rows = (self.config['row'].to_numpy(copy=True) if config == 'frame'
                        else self.config.permutation(len(X)))
                left, right = np.array_split(rows, 2)
                yield left, right
                yield right, left

    def search(jobs):
        return GridSearchCV(DummyRegressor(strategy='constant'), {'constant': [0, 1]}, cv=Configured(),
                            n_jobs=jobs, scoring='neg_mean_absolute_error', error_score='raise')

    stock = search(1).fit(X, y)
    with parallel_config(backend='loky', inner_max_num_threads=1):
        fitted = selection.fit_shared_fold_search(search(2), X, y)
    for i in range(stock.n_splits_):
        key = f'split{i}_test_score'
        np.testing.assert_array_equal(fitted.cv_results_[key], stock.cv_results_[key])
    assert fitted.best_params_ == stock.best_params_ == {'constant': 1}
    np.testing.assert_array_equal(fitted.predict(X), stock.predict(X))


@pytest.mark.parametrize('bit_type', [np.random.MT19937, np.random.PCG64, np.random.PCG64DXSM,
                                      np.random.Philox, np.random.SFC64])
@pytest.mark.parametrize('wrapper', ['generator', 'bit-generator', 'random-state'])
def test_splitter_native_rng_matches_serial(bit_type, wrapper):
    class RandomFolds(BaseCrossValidator):
        def __init__(self):
            bit = bit_type(41)
            if wrapper == 'generator':
                self.rng = np.random.default_rng(bit)
            elif wrapper == 'random-state':
                self.rng = np.random.RandomState(bit)
            else:
                self.rng = bit

        def get_n_splits(self, X=None, y=None, groups=None):
            return 2

        def split(self, X, y=None, groups=None):
            rng = np.random.Generator(self.rng) if wrapper == 'bit-generator' else self.rng
            left, right = np.array_split(rng.permutation(len(X)), 2)
            yield left.copy(), right.copy()
            yield right.copy(), left.copy()

    def grid(jobs):
        return GridSearchCV(DummyRegressor(strategy='constant'), {'constant': [0, 1]}, cv=RandomFolds(),
                            scoring='neg_mean_absolute_error', n_jobs=jobs, error_score='raise')

    X = np.arange(16)[:, None]
    y = (X[:, 0] >= 5).astype(int)
    stock = grid(1).fit(X, y)
    with parallel_config(backend='loky', inner_max_num_threads=1):
        fitted = selection.fit_shared_fold_search(grid(2), X, y)
    for key in ('split0_test_score', 'split1_test_score', 'mean_test_score', 'rank_test_score'):
        np.testing.assert_array_equal(fitted.cv_results_[key], stock.cv_results_[key])
    assert fitted.best_params_ == stock.best_params_ == {'constant': 1}
    np.testing.assert_array_equal(fitted.predict(X), stock.predict(X))


@pytest.mark.parametrize('member,wrapper', [
    *((member, None) for member in ('frame-data', 'frame-index', 'frame-attrs')),
    *((member, wrapper) for member in ('seed-entropy', 'seed-pool')
      for wrapper in ('random-state', 'generator', 'bit-generator', 'seed')),
])
def test_splitter_configuration_declines_external_private_state(tmp_path, member, wrapper):
    rows = np.arange(12)
    path = tmp_path / 'source.npy'
    np.save(path, np.zeros(4, dtype=np.uint32) if member == 'seed-pool' else np.zeros(len(rows), dtype=int))
    private = np.load(path, mmap_mode='c')
    try:
        private[:] = np.arange(len(private)) + 1
        if member.startswith('seed-'):
            seed = np.random.SeedSequence(41 if member == 'seed-pool' else private)
            if member == 'seed-pool':
                state = seed.__reduce__()[2]
                assert any(item is seed.pool for item in state)
                seed.__setstate__(tuple(private if item is seed.pool else item for item in state))
                assert np.shares_memory(seed.pool, private)
            else:
                assert seed.entropy is private
            if wrapper == 'random-state':
                config = np.random.RandomState(np.random.MT19937(seed))
            elif wrapper == 'generator':
                config = np.random.default_rng(seed)
            elif wrapper == 'bit-generator':
                config = np.random.PCG64(seed)
            else:
                config = seed

            # Older NumPy stores a generator name and the current RNG state.
            # Inspect the public pickle independently of DWD's traversal.
            class Observe(Pickler):
                sends_private = False

                def persistent_id(self, obj):
                    if type(obj) in (np.ndarray, np.memmap) and np.shares_memory(obj, private):
                        self.sends_private = True
                    return None

            observer = Observe(BytesIO(), protocol=HIGHEST_PROTOCOL)
            observer.dump(config)
            sends_private = observer.sends_private
        else:
            pd = pytest.importorskip('pandas')
            config = pd.DataFrame({'row': private if member == 'frame-data' else rows}, copy=False)
            if member == 'frame-data':
                assert np.shares_memory(config['row'].to_numpy(), private)
            elif member == 'frame-index':
                config.index = pd.Index(private, copy=False)
                assert np.shares_memory(config.index.to_numpy(), private)
            else:
                config.attrs['source'] = private
            sends_private = True

        class Configured(KFold):
            pass

        def grid(jobs):
            cv = Configured(2)
            cv.config = config
            return GridSearchCV(DummyRegressor(strategy='constant'), {'constant': [0, 1]}, cv=cv,
                                scoring='neg_mean_absolute_error', n_jobs=jobs, error_score='raise')

        X, y = rows[:, None], (rows >= 3).astype(int)
        trial = grid(2)
        with parallel_config(backend='loky', inner_max_num_threads=1, max_nbytes=None):
            if sends_private:
                with pytest.raises(ValueError, match='stored records.*n_jobs=1'):
                    selection.fit_shared_fold_search(trial, X, y)
                assert not trial.shared_fold_info['completed'] and not hasattr(trial, 'best_estimator_')
            else:
                stock = grid(1).fit(X, y)
                fitted = selection.fit_shared_fold_search(trial, X, y)
                for key in ('split0_test_score', 'split1_test_score', 'mean_test_score', 'rank_test_score'):
                    np.testing.assert_array_equal(fitted.cv_results_[key], stock.cv_results_[key])
                assert fitted.best_params_ == stock.best_params_ == {'constant': 1}
                np.testing.assert_array_equal(fitted.predict(X), stock.predict(X))
    finally:
        private._mmap.close()


def test_optional_joblib_and_sklearn_names_do_not_prevent_serial_search(monkeypatch):
    with monkeypatch.context() as changed:
        changed.delattr(base, '_fit_context', raising=False)
        changed.setattr(sklearn, 'base', object())
        changed.delattr(sys.modules.get('joblib.parallel'), 'BatchedCalls', raising=False)
        changed.delattr(joblib, 'parallel', raising=False)
        spec = spec_from_file_location('dwd._dependency_drift_search', selection.__file__)
        module = module_from_spec(spec)
        spec.loader.exec_module(module)

    rows = np.arange(8)
    folds = [(rows[:4], rows[4:]), (rows[4:], rows[:4])]
    grid = GridSearchCV(KernMD(), {}, cv=folds, n_jobs=1)
    module.fit_shared_fold_search(grid, rows[:, None].astype(float), rows % 2)
    assert grid.shared_fold_info['route'] == 'shared'
    assert grid.shared_fold_info['completed']


def _rename_search_binding(monkeypatch, binding, *, decoy=False):
    # Rename one binding in the actual fit and its nested functions. All
    # executable instructions, the public wrapper and the worker stay native.
    fit = GridSearchCV.fit.__wrapped__
    namespace = fit.__globals__
    # Older sklearn captures the splitter in a cell. Newer versions store it
    # on the search so the evaluator can read the currently selected splitter.
    checked = 'cv_orig' if 'cv_orig' in fit.__code__.co_cellvars else '_checked_cv_orig'
    old, new = {
        'scorer': ('_fit_and_score', '_evaluate_one_candidate_fold'),
        'evaluator': ('evaluate_candidates', 'compare_configs'),
        'candidate-parameter': ('candidate_params', 'configs'),
        'executor': ('parallel', 'pool'),
        'checked-cv': (checked, 'checked_splitter'),
    }[binding]
    assert new not in namespace

    def rename(code):
        fields = {field: tuple(new if name == old else name for name in getattr(code, field))
                  for field in ('co_names', 'co_varnames', 'co_cellvars', 'co_freevars')}
        return code.replace(**fields, co_name=new if code.co_name == old else code.co_name,
                            co_qualname='.'.join(new if part == old else part for part in code.co_qualname.split('.')),
                            co_consts=tuple(rename(item) if isinstance(item, CodeType) else item
                                            for item in code.co_consts))

    def obsolete(*args, **kwargs):
        raise AssertionError('the retired scorer binding was called')

    if binding == 'scorer':
        if old not in namespace:
            pytest.skip('this sklearn no longer exports the scorer binding being renamed')
        monkeypatch.setitem(namespace, new, namespace[old])
        if decoy:
            monkeypatch.setitem(namespace, old, obsolete)
        else:
            monkeypatch.delitem(namespace, old)
    else:
        scopes = (fit.__code__, *(item for item in fit.__code__.co_consts if isinstance(item, CodeType)))
        if not any(old in (*code.co_names, *code.co_varnames, *code.co_cellvars) for code in scopes):
            pytest.skip('this sklearn no longer uses the selected private binding')
    monkeypatch.setattr(fit, '__code__', rename(fit.__code__))


def _replace_fit_factory(monkeypatch, *, change_jobs=False):
    owner = next(cls for cls in GridSearchCV.__mro__ if 'fit' in vars(cls))
    original = owner.fit
    fit = original.__wrapped__
    name = original.__code__.co_qualname.partition('.<locals>.')[0]
    factory = getattr(base, name, None)
    if factory is None:
        pytest.skip('this sklearn fit wrapper has no module-level decorator factory to modify')
    lines, start = getsourcelines(factory)
    tree = ast.parse(''.join(lines))
    definition, = tree.body
    if change_jobs:
        # Preserve the wrapper's qualname, globals, cells and wrapped method,
        # but allow the wrapper itself to switch from serial to process jobs.
        wrapper, = (node for node in ast.walk(definition)
                    if isinstance(node, ast.FunctionDef) and node.name == original.__code__.co_name)
        estimator = wrapper.args.args[0].arg
        wrapper.body[:0] = ast.parse(f'if {estimator}.n_jobs == 1:\n    {estimator}.n_jobs = 2').body
    else:
        definition.name = '_renamed_estimator_context'
    scope = {}
    ast.increment_lineno(ast.fix_missing_locations(tree), start - 1)
    exec(compile(tree, base.__file__, 'exec'), vars(base), scope)
    updated_factory = scope[definition.name]
    monkeypatch.setattr(base, definition.name, updated_factory, raising=False)
    monkeypatch.setattr(base, name, updated_factory)
    updated = updated_factory(prefer_skip_nested_validation=False)(fit)
    assert updated.__globals__ is original.__globals__ and updated.__wrapped__ is fit
    paired_cells = zip(updated.__closure__, original.__closure__, strict=True)
    assert all(a.cell_contents is b.cell_contents for a, b in paired_cells)
    assert (updated.__code__.co_code != original.__code__.co_code) == change_jobs
    assert (updated.__code__.co_qualname == original.__code__.co_qualname) == change_jobs
    monkeypatch.setattr(owner, 'fit', updated)


def _use_indirect_fold_factory(monkeypatch, form):
    from sklearn.utils import parallel

    fit = GridSearchCV.fit.__wrapped__
    owner = fit.__qualname__.split('.')[0]
    tree = ast.parse(f'class {owner}:\n' + indent(dedent(getsource(fit)), '    '))
    namespace = fit.__globals__
    delayed = getattr(parallel, 'delayed', None)
    if delayed is None:
        pytest.skip('this sklearn no longer exports the delayed factory being exercised')
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
             and namespace.get(node.func.id) is delayed and len(node.args) == 1
             and isinstance(node.args[0], ast.Name)]
    if len(calls) != 1:
        pytest.skip('this sklearn fit no longer uses one direct delayed fold-task binding')
    call, = calls
    monkeypatch.setitem(namespace, '_test_parallel_provider', parallel)
    task, = call.args
    monkeypatch.setitem(namespace, '_test_score_fold', namespace[task.id])
    task.id = '_test_score_fold'
    factory = ('_test_parallel_provider.delayed' if form == 'attribute' else
               f'getattr(_test_parallel_provider, "delayed", {call.func.id})')
    call.func = ast.parse(factory, mode='eval').body
    code = compile(ast.fix_missing_locations(tree), fit.__code__.co_filename, 'exec')
    cls, = (item for item in code.co_consts if isinstance(item, CodeType) and item.co_name == owner)
    body, = (item for item in cls.co_consts if isinstance(item, CodeType) and item.co_name == fit.__name__)
    monkeypatch.setattr(fit, '__code__', body)


@pytest.mark.usefixtures('numerical_search_parent')
@pytest.mark.parametrize('jobs', [1, 2])
@pytest.mark.parametrize('binding,explicit', [
    pytest.param('scorer', False, id='scorer-integer-cv'), pytest.param('scorer', True, id='scorer-explicit-folds'),
    pytest.param('evaluator', False, id='evaluator'), pytest.param('executor', False, id='executor'),
    pytest.param('candidate-parameter', False, id='candidate-parameter'),
    pytest.param('checked-cv', False, id='checked-cv'), pytest.param('fit-decorator', False, id='fit-decorator'),
])
def test_renamed_search_binding_matches_native_search(monkeypatch, jobs, binding, explicit):
    if binding == 'fit-decorator':
        _replace_fit_factory(monkeypatch)
    else:
        _rename_search_binding(monkeypatch, binding)
    rows = np.arange(24)
    X, y = np.column_stack((rows // 3, rows % 3)).astype(float), rows % 2
    cv = [(rows[8:].copy(), rows[:8].copy()), (rows[:16].copy(), rows[16:].copy())] if explicit else 2

    def grid():
        return GridSearchCV(KernMD(), {'kernel': ['linear', 'rbf']}, cv=cv, scoring='accuracy',
                            n_jobs=jobs, error_score='raise')

    with parallel_config(backend='loky', inner_max_num_threads=1):
        native = grid().fit(X, y)
        trial = selection.fit_shared_fold_search(grid(), X, y)
    for key in ('split0_test_score', 'split1_test_score', 'mean_test_score', 'rank_test_score'):
        np.testing.assert_array_equal(trial.cv_results_[key], native.cv_results_[key])
    assert trial.best_params_ == native.best_params_ and trial.shared_fold_info['completed']
    np.testing.assert_array_equal(trial.predict(X), native.predict(X))


def test_renamed_fold_task_transports_private_frame(monkeypatch, tmp_path):
    pd = pytest.importorskip('pandas')
    _rename_search_binding(monkeypatch, 'scorer', decoy=True)
    path = tmp_path / 'features.npy'
    y = np.ones(12)
    np.save(path, np.zeros_like(y))
    values = np.load(path, mmap_mode='c')
    try:
        values[:] = y
        frame = pd.DataFrame({'signal': values}, copy=False)
        assert np.shares_memory(frame['signal'].to_numpy(copy=False), values)
        parent_pid = getpid()

        def score(estimator, X, y):
            assert getpid() != parent_pid
            return -np.mean(np.abs(estimator.predict(X) - X['signal'].to_numpy()))

        grid = GridSearchCV(DummyRegressor(strategy='constant'), {'constant': [0, 1]}, cv=2,
                            n_jobs=2, scoring=score, error_score='raise')
        with parallel_config(backend='loky', inner_max_num_threads=1, max_nbytes=None):
            selection.fit_shared_fold_search(grid, frame, y)
        for key in ('split0_test_score', 'split1_test_score', 'mean_test_score'):
            np.testing.assert_array_equal(grid.cv_results_[key], [-1., 0.])
        assert grid.best_params_ == {'constant': 1}
        np.testing.assert_array_equal(grid.predict(frame), y)
        np.testing.assert_array_equal(np.load(path), np.zeros_like(y))
    finally:
        values._mmap.close()


def test_renamed_fold_task_checks_emitted_private_indices(monkeypatch, tmp_path):
    _rename_search_binding(monkeypatch, 'scorer', decoy=True)
    rows = np.arange(12)
    X, y = rows[:, None], rows % 2
    path = tmp_path / 'heldout.npy'
    np.save(path, rows[::2])

    class PrivateHoldout(BaseCrossValidator):
        def get_n_splits(self, X=None, y=None, groups=None):
            return 1

        def split(self, X, y=None, groups=None):
            # The private rows first appear in the emitted pair. Inspecting
            # the splitter's stored configuration cannot detect this mapping.
            test = np.load(path, mmap_mode='c')
            test[:] = np.arange(1, len(X), 2)
            yield np.arange(0, len(X), 2), test

    def grid(jobs):
        return GridSearchCV(DummyRegressor(strategy='constant'), {'constant': [0, 1]}, cv=PrivateHoldout(),
                            n_jobs=jobs, scoring='neg_mean_absolute_error', error_score='raise')

    native = grid(1).fit(X, y)
    np.testing.assert_array_equal(native.cv_results_['mean_test_score'], [-1., 0.])
    trial = grid(2)
    with parallel_config(backend='loky', inner_max_num_threads=1, max_nbytes=None):
        with pytest.raises(ValueError, match='stored records.*n_jobs=1'):
            selection.fit_shared_fold_search(trial, X, y)
    assert not trial.shared_fold_info['completed']
    assert {'cv_results_', 'best_index_', 'best_params_', 'best_estimator_'}.isdisjoint(vars(trial))


def _check_constant_scores(grid, X, y, score_marker, *, may_refuse, backend='loky', **fit_params):
    with parallel_config(backend=backend, inner_max_num_threads=1, max_nbytes=None):
        try:
            selection.fit_shared_fold_search(grid, X, y, **fit_params)
        except ValueError as error:
            if not may_refuse:
                raise
            assert any(word in str(error) for word in ('owning', 'threading', 'n_jobs=1'))
            assert not score_marker.exists() and not grid.shared_fold_info['completed']
            assert {'cv_results_', 'best_index_', 'best_params_', 'best_estimator_'}.isdisjoint(vars(grid))
            return
    assert score_marker.exists() and grid.shared_fold_info['completed']
    for key in ('split0_test_score', 'split1_test_score', 'mean_test_score'):
        np.testing.assert_array_equal(grid.cv_results_[key], [-1., 0.])
    np.testing.assert_array_equal(grid.cv_results_['rank_test_score'], [2, 1])
    assert grid.best_params_ == {'constant': 1}
    np.testing.assert_array_equal(grid.predict(X), np.ones(len(y)))


@pytest.mark.parametrize('form', ['attribute', 'fallback-argument'])
@pytest.mark.parametrize('jobs,private', [(1, False), (2, False), (2, True)],
                         ids=['owning-serial', 'owning-workers', 'private-workers'])
def test_indirect_fold_factory_preserves_frame_scores(monkeypatch, tmp_path, form, jobs, private):
    pd = pytest.importorskip('pandas')
    _use_indirect_fold_factory(monkeypatch, form)
    path = tmp_path / 'signal.npy'
    y = np.ones(12)
    np.save(path, np.zeros_like(y))
    signal = np.load(path, mmap_mode='c') if private else y.copy()
    marker = tmp_path / 'scored'
    parent_pid = getpid()

    def score(estimator, X, y):
        assert (getpid() != parent_pid) == (jobs == 2)
        marker.touch()
        return -np.mean(np.abs(estimator.predict(X) - X['signal'].to_numpy()))

    try:
        signal[:] = 1.
        frame = pd.DataFrame({'signal': signal}, copy=False)
        assert np.shares_memory(frame['signal'].to_numpy(copy=False), signal)
        grid = GridSearchCV(DummyRegressor(strategy='constant'), {'constant': [0, 1]}, cv=2,
                            n_jobs=jobs, scoring=score, error_score='raise')
        _check_constant_scores(grid, frame, y, marker, may_refuse=private)
        np.testing.assert_array_equal(np.load(path), np.zeros_like(y))
    finally:
        if private:
            signal._mmap.close()


def test_changed_fit_factory_with_original_name_preserves_private_target(monkeypatch, tmp_path):
    _replace_fit_factory(monkeypatch, change_jobs=True)
    path = tmp_path / 'labels.npy'
    X = np.arange(12)[:, None]
    np.save(path, np.zeros(len(X)))
    y = np.load(path, mmap_mode='c')
    marker = tmp_path / 'scored'
    parent_pid = getpid()

    def score(estimator, X, y):
        assert getpid() != parent_pid
        marker.touch()
        return -np.mean(np.abs(estimator.predict(X) - y))

    try:
        y[:] = 1.
        grid = GridSearchCV(DummyRegressor(strategy='constant'), {'constant': [0, 1]}, cv=2,
                            n_jobs=1, scoring=score, error_score='raise')
        _check_constant_scores(grid, X, y, marker, may_refuse=True)
        if grid.shared_fold_info['completed']:
            assert grid.n_jobs == 2
        np.testing.assert_array_equal(np.load(path), np.zeros(len(X)))
    finally:
        y._mmap.close()


def _relocate_search_provider(monkeypatch, request, mode):
    owner = next(cls for cls in GridSearchCV.__mro__ if 'fit' in vars(cls))
    wrapper = owner.fit
    body = wrapper.__wrapped__
    name = wrapper.__code__.co_qualname.partition('.<locals>.')[0]
    factory = wrapper.__globals__.get(name)
    if factory is None:
        pytest.skip('this sklearn fit wrapper has no module-level factory to move')

    if mode == 'renamed-base':
        original, alias = owner.__qualname__, '_SearchCoordinator'

        def qualify(code):
            qualname = code.co_qualname
            if qualname.startswith(original + '.'):
                qualname = alias + qualname[len(original):]
            return code.replace(co_qualname=qualname, co_consts=tuple(
                qualify(item) if isinstance(item, CodeType) else item for item in code.co_consts))

        monkeypatch.setitem(body.__globals__, alias, owner)
        # Type stores these two names in slots, outside the class dictionary.
        request.addfinalizer(partial(setattr, owner, '__name__', owner.__name__))
        request.addfinalizer(partial(setattr, owner, '__qualname__', original))
        owner.__name__ = owner.__qualname__ = alias
        monkeypatch.setattr(body, '__code__', qualify(body.__code__))
        monkeypatch.setattr(body, '__qualname__', body.__code__.co_qualname)
    else:
        moving = factory if mode == 'moved-decorator' else body
        package = 'sklearn.utils' if mode == 'moved-decorator' else 'sklearn.model_selection'
        module = ModuleType(package + '._relocated_search_provider')
        module.__package__ = package
        pending = [moving.__code__]
        while pending:
            code = pending.pop()
            for key in code.co_names:
                if key in moving.__globals__ and not key.startswith('__'):
                    setattr(module, key, moving.__globals__[key])
            pending.extend(item for item in code.co_consts if isinstance(item, CodeType))
        monkeypatch.setitem(sys.modules, module.__name__, module)
        moved = FunctionType(moving.__code__, vars(module), moving.__name__, moving.__defaults__, moving.__closure__)
        moved.__kwdefaults__ = moving.__kwdefaults__
        moved.__qualname__ = moving.__qualname__
        if mode == 'moved-decorator':
            setattr(module, name, moved)
            monkeypatch.setitem(wrapper.__globals__, name, moved)
            factory = moved
        else:
            setattr(module, owner.__name__, owner)
            monkeypatch.setattr(owner, '__module__', module.__name__)
            body = moved
    monkeypatch.setattr(owner, 'fit', factory(prefer_skip_nested_validation=False)(body))


@pytest.mark.parametrize('mode,jobs', [
    ('installed', 1), ('installed', 2), ('renamed-fitted-check', 1), ('renamed-fitted-check', 2),
    ('get_config', 1), ('config_context', 2), ('receiver', 1), ('moved-decorator', 2),
    ('moved-base', 2), ('renamed-base', 1), ('renamed-delegate', 1), ('renamed-delegate', 2),
])
def test_public_search_validation_with_owning_inputs(monkeypatch, request, tmp_path, mode, jobs):
    wrapper = GridSearchCV.fit
    code, namespace = wrapper.__code__, wrapper.__globals__
    if mode in ('get_config', 'config_context', 'renamed-fitted-check'):
        old = '_is_fitted' if mode == 'renamed-fitted-check' else mode
        new = '_aliased_validation_dependency'
        if old not in code.co_names or old not in namespace:
            pytest.skip('this sklearn no longer uses the wrapper import being renamed')
        monkeypatch.setitem(namespace, new, namespace[old])
        if mode == 'renamed-fitted-check':
            monkeypatch.delitem(namespace, old)
        monkeypatch.setattr(wrapper, '__code__', code.replace(
            co_names=tuple(new if name == old else name for name in code.co_names)))
    elif mode == 'receiver':
        monkeypatch.setattr(wrapper, '__code__', code.replace(co_varnames=('model', *code.co_varnames[1:])))
    elif mode == 'renamed-delegate':
        monkeypatch.setattr(wrapper.__wrapped__, '__name__', '_fit_search_impl')
    elif mode != 'installed':
        _relocate_search_provider(monkeypatch, request, mode)

    X, y = np.arange(12)[:, None].copy(), np.ones(12)
    parent_pid = getpid()
    marker = tmp_path / 'scored'

    def score(estimator, X, y):
        assert (getpid() != parent_pid) == (jobs == 2)
        marker.touch()
        return -np.mean(np.abs(estimator.predict(X) - y))

    grid = GridSearchCV(DummyRegressor(strategy='constant'), {'constant': [0, 1]}, cv=2,
                        n_jobs=jobs, scoring=score, error_score='raise')
    _check_constant_scores(grid, X, y, marker, may_refuse=False)


def test_private_fit_delegate_with_incremental_validation_keeps_backend_guard(monkeypatch):
    monkeypatch.setattr(GridSearchCV.fit.__wrapped__, '__name__', 'partial_fit')
    X, y = np.arange(12)[:, None].copy(), np.ones(12)
    grid = GridSearchCV(DummyRegressor(strategy='constant'), {'constant': [0, 1]}, cv=2, n_jobs=1,
                        scoring='neg_mean_absolute_error', error_score='raise')
    with parallel_config(backend='loky'):
        with pytest.raises(ValueError, match='shared-memory backend'):
            selection.fit_shared_fold_search(grid, X, y)
    assert not grid.shared_fold_info['completed'] and not hasattr(grid, 'cv_results_')
    with parallel_config(backend='threading'):
        selection.fit_shared_fold_search(grid, X, y)
    np.testing.assert_array_equal(grid.cv_results_['mean_test_score'], [-1., 0.])
    assert grid.best_params_ == {'constant': 1}


class _RecordLifecycle(FitCallback):
    def __init__(self):
        self.events = []

    def setup(self, estimator, context):
        self.events.append('setup')

    def teardown(self, estimator, context):
        self.events.append('teardown')

    def on_fit_task_begin(self, estimator, context, **kwargs):
        pass

    def on_fit_task_end(self, estimator, context, **kwargs):
        pass


@pytest.mark.parametrize('jobs', [1, 2])
@pytest.mark.parametrize('binding', ['validation-method', 'callback-module'])
def test_renamed_validation_binding_preserves_fit_lifecycle(monkeypatch, jobs, binding):
    wrapper = GridSearchCV.fit
    code = wrapper.__code__
    if binding == 'validation-method':
        old, new = '_validate_params', '_validate_estimator_parameters'
        if old not in code.co_names or not hasattr(base.BaseEstimator, old):
            pytest.skip('this sklearn no longer calls the validation method being renamed')
        monkeypatch.setattr(base.BaseEstimator, new, getattr(base.BaseEstimator, old), raising=False)
    else:
        old, new = 'sklearn.callback._callback_support', 'sklearn.callback._fit_support'
        if old not in code.co_names or not hasattr(GridSearchCV, 'set_callbacks'):
            pytest.skip('this sklearn fit wrapper has no matching callback import')
        monkeypatch.setitem(sys.modules, new, import_module(old))
    monkeypatch.setattr(wrapper, '__code__', code.replace(
        co_names=tuple(new if name == old else name for name in code.co_names)))

    X, y = np.arange(12)[:, None].copy(), np.ones(12)

    def grid(**kwargs):
        return GridSearchCV(DummyRegressor(strategy='constant'), {'constant': [0, 1]}, cv=2,
                            n_jobs=jobs, scoring='neg_mean_absolute_error', error_score='raise', **kwargs)

    with parallel_config(backend='loky', inner_max_num_threads=1):
        for fit in (GridSearchCV.fit, selection.fit_shared_fold_search):
            search = grid()
            if binding == 'callback-module':
                callback = _RecordLifecycle()
                search.set_callbacks(callback)
            fit(search, X, y)
            for key in ('split0_test_score', 'split1_test_score', 'mean_test_score'):
                np.testing.assert_array_equal(search.cv_results_[key], [-1., 0.])
            np.testing.assert_array_equal(search.cv_results_['rank_test_score'], [2, 1])
            assert search.best_params_ == {'constant': 1}
            np.testing.assert_array_equal(search.predict(X), y)
            if binding == 'callback-module':
                assert callback.events == ['setup', 'teardown']
        if binding == 'validation-method':
            with pytest.raises(ValueError, match='return_train_score') as native:
                grid(return_train_score='invalid').fit(X, y)
            with pytest.raises(type(native.value)) as helper:
                selection.fit_shared_fold_search(grid(return_train_score='invalid'), X, y)
            assert str(helper.value) == str(native.value)


@pytest.mark.parametrize('schedule,carrier', [
    ('serial', 'target'),
    ('validation', 'owning'), ('validation', 'target'), ('validation', 'features'), ('validation', 'fit-parameter'),
    ('fixed-pool', 'owning'), ('fixed-pool', 'target'), ('fixed-pool', 'features'), ('fixed-pool', 'fit-parameter'),
])
def test_search_uses_effective_workers_for_transport(monkeypatch, tmp_path, schedule, carrier):
    class FixedPool(joblib.parallel.LokyBackend):
        def effective_n_jobs(self, n_jobs):
            return 2

    class SignalRegressor(DummyRegressor):
        def fit(self, X, y, signal):
            self.signal_ = np.mean(signal)
            return super().fit(X, y)

    if schedule == 'validation':
        validate = base.BaseEstimator._validate_params

        def select_workers(self):
            result = validate(self)
            if isinstance(self, GridSearchCV) and self.n_jobs == 1:
                self.n_jobs = 2
            return result

        monkeypatch.setattr(base.BaseEstimator, '_validate_params', select_workers)

    X, y = np.arange(12)[:, None].copy(), np.ones(12)
    path = tmp_path / 'signal.npy'
    np.save(path, np.zeros(len(y)))
    signal = y.copy() if carrier == 'owning' else np.load(path, mmap_mode='c')
    marker = tmp_path / 'scored'
    parent_pid = getpid()

    def score(estimator, X, y):
        assert (getpid() != parent_pid) == (schedule != 'serial')
        marker.touch()
        if carrier == 'features':
            expected = X[:, 0]
        elif carrier == 'fit-parameter':
            expected = estimator.signal_
        else:
            expected = y
        return -np.mean(np.abs(estimator.predict(X) - expected))

    try:
        signal[:] = 1.
        if carrier == 'features':
            X = signal[:, None]
        if carrier == 'target':
            y = signal
        estimator = SignalRegressor if carrier == 'fit-parameter' else DummyRegressor
        params = {'signal': signal} if carrier == 'fit-parameter' else {}
        grid = GridSearchCV(estimator(strategy='constant'), {'constant': [0, 1]}, cv=2,
                            n_jobs=1, scoring=score, error_score='raise')
        backend = FixedPool() if schedule == 'fixed-pool' else 'loky'
        _check_constant_scores(grid, X, y, marker, may_refuse=schedule != 'serial' and carrier != 'owning',
                               backend=backend, **params)
        if grid.shared_fold_info['completed']:
            assert grid.n_jobs == (2 if schedule == 'validation' else 1)
        np.testing.assert_array_equal(np.load(path), np.zeros(len(y)))
    finally:
        if carrier != 'owning':
            signal._mmap.close()


@pytest.mark.parametrize('schedule,storage', [
    ('serial', 'mapped-frame'), ('stable', 'mapped-frame'), ('stable', 'mapped-indices'),
    ('expanding', 'owning'), ('expanding', 'mapped-frame'), ('expanding', 'mapped-indices'),
])
def test_loky_worker_count_during_split(monkeypatch, tmp_path, schedule, storage):
    pd = pytest.importorskip('pandas')
    monkeypatch.setenv('LOKY_MAX_CPU_COUNT', '2')
    if schedule != 'serial' and joblib.cpu_count() < 2:
        pytest.skip('requires two available loky workers')
    rows = np.arange(12)
    file = tmp_path / 'rows.npy'
    np.save(file, rows[::2])

    class ReleaseAfterSplit(BaseCrossValidator):
        def __init__(self):
            self.frame_ids = []
            self.capacities = []

        def get_n_splits(self, X=None, y=None, groups=None):
            return 2

        def split(self, X, y=None, groups=None):
            self.frame_ids.append(id(X))
            self.capacities.append(joblib.effective_n_jobs(-1))
            even, odd = rows[::2].copy(), rows[1::2].copy()
            if storage == 'mapped-indices':
                test = np.load(file, mmap_mode='c')
                test[:] = odd
                yield even, test
                yield even, test
            else:
                yield even, odd
                yield odd, even
            environ['LOKY_MAX_CPU_COUNT'] = '2'
            self.capacities.append(joblib.effective_n_jobs(-1))

    class RecordFrame(DummyRegressor):
        def fit(self, X, y, sample_weight=None):
            self.frame_ = X
            return super().fit(X, y, sample_weight=sample_weight)

    class ThrottleSearch(_RecordLifecycle):
        def on_fit_task_begin(self, estimator, context, **kwargs):
            if context.task_name == 'search':
                environ['LOKY_MAX_CPU_COUNT'] = '1'

    # Search creation enters the two-worker stock loky pool. Limit it before
    # candidate evaluation, then release the second slot after the final fold.
    if schedule == 'expanding' and not hasattr(GridSearchCV, 'set_callbacks'):
        original = GridSearchCV._run_search

        def run(self, *args, **kwargs):
            environ['LOKY_MAX_CPU_COUNT'] = '1'
            return original(self, *args, **kwargs)

        monkeypatch.setattr(GridSearchCV, '_run_search', run)

    path = tmp_path / 'signal.npy'
    np.save(path, np.zeros(len(rows)))
    values = np.load(path, mmap_mode='c') if storage == 'mapped-frame' else np.ones(len(rows))
    marker = tmp_path / 'scored'
    parent_pid = getpid()

    def score(estimator, X, y):
        assert (getpid() != parent_pid) == (schedule != 'serial')
        marker.touch()
        signal = y if storage == 'mapped-indices' else X['signal'].to_numpy()
        return -np.mean(np.abs(estimator.predict(X) - signal))

    try:
        values[:] = 1.
        frame = pd.DataFrame({'signal': values}, copy=False)
        assert np.shares_memory(frame['signal'].to_numpy(copy=False), values)
        cv = ReleaseAfterSplit()
        y = rows % 2 if storage == 'mapped-indices' else np.ones(len(rows))
        grid = GridSearchCV(RecordFrame(strategy='constant'), {'constant': [0, 1]}, cv=cv,
                            n_jobs=1 if schedule == 'serial' else -1, scoring=score, error_score='raise')
        if schedule == 'expanding' and hasattr(grid, 'set_callbacks'):
            grid.set_callbacks(ThrottleSearch())
        may_refuse = storage == 'mapped-indices' or (schedule == 'expanding' and storage == 'mapped-frame')
        _check_constant_scores(grid, frame, y, marker, may_refuse=may_refuse)
        if grid.shared_fold_info['completed']:
            assert grid.best_estimator_.frame_ is frame and cv.frame_ids == [id(frame)]
            if schedule == 'expanding':
                assert cv.capacities == [1, 2]
        np.testing.assert_array_equal(np.load(path), np.zeros(len(rows)))
        np.testing.assert_array_equal(np.load(file), rows[::2])
    finally:
        if storage == 'mapped-frame':
            values._mmap.close()


def _move_callback_fields(monkeypatch, callbacks, *names, writers_only=False):
    aliases = {name: '_relocated' + name for name in names}

    def rename(code):
        constants = []
        for item in code.co_consts:
            if isinstance(item, CodeType):
                item = rename(item)
            elif type(item) is str:
                item = aliases.get(item, item)
            constants.append(item)
        return code.replace(co_names=tuple(aliases.get(name, name) for name in code.co_names),
                            co_consts=tuple(constants))

    context = callbacks.CallbackContext
    mixin = callbacks.CallbackSupportMixin
    writer = getattr(mixin, '_set_callbacks', mixin.set_callbacks)
    methods = [writer, unwrap(context.propagate_callback_context)]
    if not writers_only:
        methods.extend([mixin._init_callback_context, context._from_estimator.__func__])
    # The native clone also copies directly registered callbacks in the
    # releases with this storage layout.
    if hasattr(base, '_clone_parametrized'):
        methods.append(base._clone_parametrized)
    for name in names:
        if not any(name in fn.__code__.co_names or name in fn.__code__.co_consts for fn in methods):
            pytest.skip('this sklearn no longer uses the callback field being moved')
    for method in methods:
        monkeypatch.setattr(method, '__code__', rename(method.__code__))


def _stage_callback_fields(monkeypatch, callbacks, *names):
    # Keep sklearn's context readers unchanged. Its writers now store requests
    # separately, and its native fit activates those requests before setup.
    _move_callback_fields(monkeypatch, callbacks, *names, writers_only=True)
    fit = GridSearchCV.fit.__wrapped__
    owner = fit.__qualname__.split('.')[0]
    tree = ast.parse(f'class {owner}:\n' + indent(dedent(getsource(fit)), '    '))
    body, = tree.body[0].body
    statements = []
    if '_skl_callbacks' in names:
        statements += ast.parse("self._skl_callbacks = getattr(self, '_relocated_skl_callbacks', [])").body
    if '_parent_callback_ctx' in names:
        statements += ast.parse(
            "if hasattr(self, '_relocated_parent_callback_ctx'):\n"
            "    self._parent_callback_ctx = self._relocated_parent_callback_ctx\n"
            "elif hasattr(self, '_parent_callback_ctx'):\n"
            "    del self._parent_callback_ctx"
        ).body
    body.body[1:1] = statements
    compiled = compile(ast.fix_missing_locations(tree), fit.__code__.co_filename, 'exec', dont_inherit=True)
    cls, = (item for item in compiled.co_consts if isinstance(item, CodeType) and item.co_name == owner)
    revised, = (item for item in cls.co_consts if isinstance(item, CodeType) and item.co_name == fit.__name__)
    monkeypatch.setattr(fit, '__code__', revised)


def _external_callback_registry(monkeypatch, callbacks):
    mixin = callbacks.CallbackSupportMixin
    register, initialize = mixin.set_callbacks, mixin._init_callback_context
    registered = WeakKeyDictionary()

    @wraps(register)
    def set_callbacks(self, *items):
        register(self, *items)
        register(self)
        if items:
            registered[self] = items
        else:
            registered.pop(self, None)
        return self

    @wraps(initialize)
    def init_context(self, *args, **kwargs):
        register(self, *registered.get(self, ()))
        try:
            return initialize(self, *args, **kwargs)
        finally:
            register(self)

    monkeypatch.setattr(mixin, 'set_callbacks', set_callbacks)
    monkeypatch.setattr(mixin, '_init_callback_context', init_context)


def _hold_callbacks_until_scorer_setup(monkeypatch):
    support = pytest.importorskip('sklearn.callback._callback_support')
    manage = support.callback_management_context
    # Scorers are selected before the root context captures callbacks in
    # both sklearn 1.9 and 1.10. Metadata routing moved after it in 1.10.
    get_scorers = GridSearchCV._get_scorers
    pending = WeakKeyDictionary()

    @contextmanager
    def manage_fit(estimator):
        if isinstance(estimator, GridSearchCV) and '_skl_callbacks' in vars(estimator):
            pending[estimator] = vars(estimator).pop('_skl_callbacks')
        try:
            with manage(estimator):
                yield
        finally:
            if estimator in pending:
                estimator._skl_callbacks = pending.pop(estimator)

    def restore_callbacks(search):
        result = get_scorers(search)
        if search in pending:
            search._skl_callbacks = pending.pop(search)
        return result

    monkeypatch.setattr(support, 'callback_management_context', manage_fit)
    monkeypatch.setattr(GridSearchCV, '_get_scorers', restore_callbacks)


class _ObserveSearch(FitCallback):
    def __init__(self, constructor, X):
        self.constructor = constructor
        self.X = X
        self.lifecycle = []
        self.observations = []

    def setup(self, estimator, context):
        self.lifecycle.append(('setup', type(estimator)))

    def teardown(self, estimator, context):
        self.lifecycle.append(('teardown', type(estimator)))

    def on_fit_task_begin(self, estimator, context, *, X=None):
        if isinstance(estimator, GridSearchCV) and context.task_name == 'fit' and X is not None:
            self.observations.append((estimator.estimator is self.constructor, X is self.X,
                                      float(X.mean()) if X is self.X else None))
            self.constructor.set_params(kernel='rbf')

    def on_fit_task_end(self, estimator, context):
        pass


class _PropagatedObserver(_ObserveSearch, _AutoPropagation):
    max_propagation_depth = 1


def _callback_search(jobs):
    X = np.array([[-2., -2.], [-2., 2.], [2., -2.], [2., 2.]] * 2)
    y = np.array([0, 1, 1, 0] * 2)
    first, second = np.arange(4), np.arange(4, 8)
    search = GridSearchCV(KernMD(kernel='linear'), {}, cv=[(first, second), (second, first)],
                          n_jobs=jobs, scoring='accuracy', error_score='raise')
    return X, y, search


def _assert_callback_refit(search, X, y, kernel):
    assert search.best_estimator_.kernel_ == kernel
    score = 1. if kernel == 'rbf' else .5
    for key in ('split0_test_score', 'split1_test_score', 'mean_test_score'):
        np.testing.assert_array_equal(search.cv_results_[key], [score])
    np.testing.assert_array_equal(search.predict(X), y if kernel == 'rbf' else np.zeros_like(y))


@pytest.fixture(scope='module')
def callback_api():
    return pytest.importorskip('sklearn.callback')


@pytest.mark.usefixtures('numerical_search_parent')
@pytest.mark.parametrize('layout,jobs', [('installed', 1), ('renamed', 1), ('renamed', 2), ('external', 1),
                                         ('staged', 1), ('staged', 2), ('routed', 1), ('routed', 2)])
def test_registered_and_cleared_callbacks_on_reused_search(monkeypatch, callback_api, layout, jobs):
    if layout == 'renamed':
        _move_callback_fields(monkeypatch, callback_api, '_skl_callbacks')
    elif layout == 'external':
        _external_callback_registry(monkeypatch, callback_api)
    elif layout == 'staged':
        _stage_callback_fields(monkeypatch, callback_api, '_skl_callbacks')
    elif layout == 'routed':
        _hold_callbacks_until_scorer_setup(monkeypatch)
    with parallel_config(backend='loky', inner_max_num_threads=1):
        for fit in (GridSearchCV.fit, selection.fit_shared_fold_search):
            X, y, grid = _callback_search(jobs)
            original = grid.estimator
            observer = _ObserveSearch(original, X)
            routes = []
            for phase in ('fresh', 'registered', 'cleared'):
                if phase == 'registered':
                    grid.set_callbacks(observer)
                elif phase == 'cleared':
                    grid.set_callbacks()
                    original.set_params(kernel='linear')
                assert fit(grid, X, y) is grid and grid.estimator is original
                _assert_callback_refit(grid, X, y, 'rbf' if phase == 'registered' else 'linear')
                if fit is selection.fit_shared_fold_search:
                    assert grid.shared_fold_info['completed']
                    routes.append(grid.shared_fold_info['route'])
                if phase != 'fresh':
                    assert observer.lifecycle == [('setup', GridSearchCV), ('teardown', GridSearchCV)]
                    assert observer.observations == [(True, True, float(X.mean()))]
            if routes:
                if layout == 'external' or jobs == 2:
                    assert routes == ['stock', 'stock', 'stock']
                elif layout == 'installed':
                    assert routes == ['shared', 'stock', 'shared']
                else:
                    assert routes[1] == 'stock'


@pytest.mark.usefixtures('numerical_search_parent')
@pytest.mark.parametrize('layout,propagate', [
    ('renamed', False), ('renamed', True), ('staged', False), ('staged', True),
], ids=['parent-only', 'inherited-callback', 'staged-parent-only', 'staged-inherited'])
def test_renamed_parent_callback_context(monkeypatch, callback_api, layout, propagate):
    if layout == 'renamed':
        _move_callback_fields(monkeypatch, callback_api, '_parent_callback_ctx', '_skl_callbacks')

    class Parent(callback_api.CallbackSupportMixin):
        @callback_api.with_callbacks
        def run(self, search, fit, X, y):
            root = self._init_callback_context(task_name='outer fit', max_subtasks=1)
            with monkeypatch.context() as child:
                if layout == 'staged':
                    # The parent already owns its callback context. Change how
                    # pending registrations travel to the child, leaving the
                    # public setter entirely unchanged in the link-only case.
                    fields = ('_parent_callback_ctx', '_skl_callbacks') if propagate else ('_parent_callback_ctx',)
                    _stage_callback_fields(child, callback_api, *fields)
                with root.subcontext(task_name='child search').propagate_callback_context(search):
                    return fit(search, X, y)

    with parallel_config(backend='loky', inner_max_num_threads=1):
        for fit in (GridSearchCV.fit, selection.fit_shared_fold_search):
            X, y, grid = _callback_search(1)
            parent = Parent()
            observer = _PropagatedObserver(grid.estimator, X) if propagate else _ObserveSearch(grid.estimator, X)
            parent.set_callbacks(observer)
            assert parent.run(grid, fit, X, y) is grid
            _assert_callback_refit(grid, X, y, 'rbf' if propagate else 'linear')
            assert observer.lifecycle == [('setup', Parent), ('teardown', Parent)]
            assert observer.observations == ([(True, True, float(X.mean()))] if propagate else [])
            if fit is selection.fit_shared_fold_search:
                assert grid.shared_fold_info['completed'] and grid.shared_fold_info['route'] == 'stock'


@pytest.mark.usefixtures('numerical_search_parent')
@pytest.mark.parametrize('layout', ['renamed', 'staged', 'routed'])
def test_renamed_callback_storage_passes_original_features(monkeypatch, callback_api, layout):
    if layout == 'staged':
        _stage_callback_fields(monkeypatch, callback_api, '_skl_callbacks')
    elif layout == 'routed':
        _hold_callbacks_until_scorer_setup(monkeypatch)
    else:
        _move_callback_fields(monkeypatch, callback_api, '_skl_callbacks')

    class LogMean(_ObserveSearch):
        def on_fit_task_begin(self, estimator, context, *, X=None):
            if X is not None:
                self.observations.append((type(X), float(X.mean())))

    with parallel_config(backend='loky', inner_max_num_threads=1):
        for fit in (GridSearchCV.fit, selection.fit_shared_fold_search):
            X, y, grid = _callback_search(1)
            observer = LogMean(grid.estimator, X)
            grid.set_callbacks(observer)
            fit(grid, X, y)
            assert observer.observations and set(observer.observations) == {(np.ndarray, float(X.mean()))}
            _assert_callback_refit(grid, X, y, 'linear')


@pytest.mark.usefixtures('numerical_search_parent')
@pytest.mark.parametrize('timing,jobs', [('validation-and-routing', 1), ('validation-and-routing', 2),
                                         ('root-context', 1)])
@pytest.mark.parametrize('interrupt', [False, True], ids=['fit', 'interrupted'])
def test_late_callback_observes_native_fit_and_refit(monkeypatch, callback_api, timing, jobs, interrupt):
    # The callback is initially absent from the search. Queue it once for the
    # upstream provider to install while the particular public fit is underway.
    waiting = WeakKeyDictionary()
    if timing == 'validation-and-routing':
        _hold_callbacks_until_scorer_setup(monkeypatch)
        validate = base.BaseEstimator._validate_params

        def register_during_validation(estimator):
            result = validate(estimator)
            if isinstance(estimator, GridSearchCV) and estimator in waiting:
                estimator.set_callbacks(waiting.pop(estimator))
            return result

        monkeypatch.setattr(base.BaseEstimator, '_validate_params', register_during_validation)
    else:
        create = callback_api.CallbackContext._from_estimator.__func__

        def register_in_root_context(cls, estimator, *args, **kwargs):
            context = create(cls, estimator, *args, **kwargs)
            if estimator in waiting:
                observer = waiting.pop(estimator)
                estimator.set_callbacks(observer)
                context._callbacks = [observer]
            return context

        monkeypatch.setattr(callback_api.CallbackContext, '_from_estimator', classmethod(register_in_root_context))

    class Observer(_ObserveSearch):
        def setup(self, estimator, context):
            self.lifecycle.append(('setup', estimator.estimator is self.constructor))
            self.constructor.set_params(kernel='rbf')

        def on_fit_task_begin(self, estimator, context, *, X=None):
            if X is not None and isinstance(estimator, GridSearchCV):
                self.observations.append((context.task_name, X is self.X, estimator.estimator is self.constructor,
                                          type(X), tuple(np.mean(np.asarray(X), axis=0))))
                if interrupt and context.task_name == 'fit':
                    raise stop

        def teardown(self, estimator, context):
            self.lifecycle.append(('teardown', estimator.estimator is self.constructor))

    stop = ArithmeticError('callback requested interruption')
    observed = []
    with parallel_config(backend='loky', inner_max_num_threads=1):
        for fit in (GridSearchCV.fit, selection.fit_shared_fold_search):
            X, y, grid = _callback_search(jobs)
            original = grid.estimator
            observer = waiting[grid] = Observer(original, X)
            if interrupt:
                with pytest.raises(ArithmeticError) as error:
                    fit(grid, X, y)
                assert error.value is stop
                assert {'cv_results_', 'best_estimator_'}.isdisjoint(vars(grid))
            else:
                assert fit(grid, X, y) is grid
                _assert_callback_refit(grid, X, y, 'rbf')
            assert grid.estimator is original and grid not in waiting
            assert observer.lifecycle == [('setup', True), ('teardown', True)]
            root_input = (True, True, np.ndarray, tuple(X.mean(axis=0)))
            assert ('fit', *root_input) in observer.observations
            if not interrupt:
                assert ('refit-with-best-params', *root_input) in observer.observations
            observed.append(observer.observations.copy())

            grid.set_callbacks()
            original.set_params(kernel='linear')
            assert fit(grid, X, y) is grid and grid.estimator is original
            _assert_callback_refit(grid, X, y, 'linear')
            assert observer.observations == observed[-1] and len(observer.lifecycle) == 2
    assert observed[0] == observed[1]


@pytest.mark.usefixtures('numerical_search_parent')
@pytest.mark.parametrize('task_layout', ['wrapper', 'direct'])
@pytest.mark.parametrize('action', ['empty', 'observe', 'interrupt'])
def test_registered_callback_activated_inside_fold(monkeypatch, callback_api, task_layout, action):
    from sklearn.model_selection import _search, _validation

    waiting, delayed = {}, {}
    get_scorers = GridSearchCV._get_scorers
    run = GridSearchCV._run_search
    task = _validation._fit_and_score
    assert task is _search._fit_and_score

    def register(search):
        result = get_scorers(search)
        if search in waiting:
            search.set_callbacks(waiting.pop(search))
        return result

    def run_search(search, evaluate_candidates, *, callback_ctx):
        def evaluate(*args, **kwargs):
            context = kwargs['callback_ctx']
            root_callbacks = callback_ctx._callbacks
            delayed[context] = context._callbacks
            callback_ctx._callbacks, context._callbacks = [], []
            try:
                return evaluate_candidates(*args, **kwargs)
            finally:
                callback_ctx._callbacks, context._callbacks = root_callbacks, delayed.pop(context)
        return run(search, evaluate, callback_ctx=callback_ctx)

    # Both dependency layouts activate the public registration inside the
    # concrete task, after sklearn has constructed the child context.
    if task_layout == 'wrapper':
        @wraps(task)
        def activate(*args, **kwargs):
            context = kwargs['callback_ctx']
            context._callbacks = delayed[context.parent]
            return task(*args, **kwargs)
    else:
        source = getsource(task)
        before_hooks = '            with callback_ctx.propagate_callback_context(estimator):'
        if source.count(before_hooks) != 1:
            pytest.skip('sklearn fold task uses a different callback dispatch')
        assignment = '            callback_ctx._callbacks = _task_callbacks[callback_ctx.parent]\n'
        namespace = dict(vars(_validation), _task_callbacks=delayed)
        exec(compile(source.replace(before_hooks, assignment + before_hooks),
                     '<sklearn fold callback activation>', 'exec'), namespace)
        activate = namespace[task.__name__]

    monkeypatch.setattr(GridSearchCV, '_get_scorers', register)
    monkeypatch.setattr(GridSearchCV, '_run_search', run_search)
    monkeypatch.setattr(_search, '_fit_and_score', activate)
    monkeypatch.setattr(_validation, '_fit_and_score', activate)
    stop = ArithmeticError('observer stopped this candidate fold')

    class Observer(_ObserveSearch):
        def on_fit_task_begin(self, estimator, context, *, X=None):
            if context.task_name == 'candidate-split-evaluation':
                self.folds.append((type(X), X.tolist()))
                if action == 'interrupt':
                    raise stop
            else:
                super().on_fit_task_begin(estimator, context, X=X)

    for fit in (GridSearchCV.fit, selection.fit_shared_fold_search):
        X, y, grid = _callback_search(1)
        observer = Observer(grid.estimator, X)
        observer.folds = []
        if action != 'empty':
            waiting[grid] = observer
        if action == 'interrupt':
            with pytest.raises(ArithmeticError) as error:
                fit(grid, X, y)
            assert error.value is stop
            assert {'cv_results_', 'best_estimator_'}.isdisjoint(vars(grid))
        else:
            assert fit(grid, X, y) is grid
            _assert_callback_refit(grid, X, y, 'linear' if action == 'empty' else 'rbf')
        folds = [(np.ndarray, X[train].tolist()) for train, _ in grid.cv]
        assert observer.folds == {'empty': [], 'observe': folds, 'interrupt': folds[:1]}[action]
        assert grid.estimator is observer.constructor


@pytest.mark.usefixtures('numerical_search_parent')
@pytest.mark.parametrize('change', ['callback-default', 'metadata', 'metadata-get', 'fit-mapping',
                                    'score-weights', 'enumerate', 'hook-list', 'bunch'])
def test_changed_callback_inputs_keep_serial_folds_public(monkeypatch, callback_api, change):
    from sklearn.model_selection import _validation

    fold = _validation._fit_and_score
    if 'callback_params' not in fold.__kwdefaults__:
        pytest.skip('This sklearn version does not route callback metadata to folds')
    X, y, search = _callback_search(1)
    original = search.estimator
    if change == 'callback-default':
        monkeypatch.setitem(fold.__kwdefaults__, 'callback_params', {})
    elif change in ('metadata', 'metadata-get', 'fit-mapping', 'score-weights'):
        route = GridSearchCV._get_routed_params_for_fit

        def add_metadata(self, params):
            routed = route(self, params)
            weights = np.ones(len(X))
            if change == 'fit-mapping':
                routed.estimator.fit = OrderedDict()
            elif change == 'score-weights':
                routed.scorer.score['sample_weight'] = weights
            elif change == 'metadata':
                routed.callback.on_fit_task_begin['sample_weight'] = weights
            else:
                # _fit_and_score looks up both hooks via get, even when
                # every dictionary visible in the stored mapping is empty.
                vars(routed.callback)['get'] = lambda name: {'sample_weight': weights}
            return routed

        monkeypatch.setattr(GridSearchCV, '_get_routed_params_for_fit', add_metadata)
    elif change == 'enumerate':
        dispatch = callback_api.CallbackContext._call_hooks
        monkeypatch.setitem(dispatch.__globals__, 'enumerate', lambda values: enumerate(values))
    elif change == 'hook-list':
        monkeypatch.setattr(_validation, 'CALLBACK_METHODS', tuple(_validation.CALLBACK_METHODS))
    else:
        class Replacement(_validation.Bunch):
            pass

        monkeypatch.setattr(_validation, 'Bunch', Replacement)
    assert selection.fit_shared_fold_search(search, X, y) is search
    assert search.shared_fold_info['route'] == 'stock'
    assert search.shared_fold_info['completed']
    assert search.estimator is original
    _assert_callback_refit(search, X, y, 'linear')


@pytest.mark.usefixtures('numerical_search_parent')
@pytest.mark.parametrize('scoring', [None, 'accuracy', 'altered-accuracy'])
def test_serial_fold_checks_the_scorer_selected_by_sklearn(monkeypatch, scoring):
    from sklearn.metrics import get_scorer

    if not hasattr(GridSearchCV, '_get_scorers'):
        pytest.skip('This sklearn release builds scorers directly in fit')

    def public_inputs(estimator, X, y):
        return float(type(estimator) is KernMD and type(X) is np.ndarray)

    # The public setting still looks eligible, but the actual job contains a
    # scorer that can observe both the estimator and the held-out rows.
    if scoring == 'altered-accuracy':
        scoring = 'accuracy'
        scorer = get_scorer(scoring)
        scorer._score = lambda caller, estimator, X, y, **kwargs: public_inputs(estimator, X, y)
    else:
        scorer = public_inputs
    monkeypatch.setattr(GridSearchCV, '_get_scorers', lambda self: (scorer, 'score'))
    for fit in (GridSearchCV.fit, selection.fit_shared_fold_search):
        X, y, search = _callback_search(1)
        search.set_params(scoring=scoring)
        assert fit(search, X, y) is search
        for key in ('split0_test_score', 'split1_test_score', 'mean_test_score'):
            np.testing.assert_array_equal(search.cv_results_[key], [1.])
    assert search.shared_fold_info['route'] == 'stock'


@pytest.mark.parametrize('change', ['new-release', 'score-rows'])
def test_unfamiliar_sklearn_fold_uses_ordinary_arrays(monkeypatch, change):
    if change == 'new-release':
        monkeypatch.setattr(sklearn, '__version__', '99.0.0')
    else:
        validation = pytest.importorskip('sklearn.model_selection._validation')
        original_score = getattr(validation, '_score', None)
        if original_score is None:
            pytest.skip('sklearn uses a different fold scoring routine')

        @wraps(original_score)
        def score_rows(estimator, X_test, y_test, *args, **kwargs):
            return original_score(estimator, X_test[:], y_test[:], *args, **kwargs)

        monkeypatch.setattr(validation, '_score', score_rows)

    for fit in (GridSearchCV.fit, selection.fit_shared_fold_search):
        X, y, search = _callback_search(1)
        assert fit(search, X, y) is search
        _assert_callback_refit(search, X, y, 'linear')
    assert search.shared_fold_info['completed']
    assert search.shared_fold_info['route'] == 'stock'


@pytest.mark.parametrize('backend', [None, 'sequential', 'threading'])
def test_serial_search_with_extended_joblib_batch_signature(monkeypatch, backend):
    original = getattr(joblib.Parallel, '_dispatch', None)
    if original is None:
        pytest.skip('joblib uses a different batch submission routine')
    calls = []

    def dispatch(self, batch, *, priority=None):
        calls.append(priority)
        return original(self, batch)

    monkeypatch.setattr(joblib.Parallel, '_dispatch', dispatch)
    with parallel_config(backend=backend) if backend else nullcontext():
        X, y, native = _callback_search(1)
        native.set_params(param_grid={'kernel': ['linear', 'rbf']}).fit(X, y)
        X, y, search = _callback_search(1)
        search.set_params(param_grid={'kernel': ['linear', 'rbf']})
        assert selection.fit_shared_fold_search(search, X, y) is search
    for key in ('split0_test_score', 'split1_test_score', 'rank_test_score'):
        np.testing.assert_array_equal(search.cv_results_[key], native.cv_results_[key])
    np.testing.assert_array_equal(search.predict(X), y)
    assert search.best_params_ == native.best_params_ == {'kernel': 'rbf'}
    assert search.shared_fold_info['route'] == 'stock' and search.shared_fold_info['completed']
    assert calls == []


def _joblib_batch_sender():
    send = getattr(joblib.Parallel, 'dispatch_one_batch', None)
    try:
        return send, dedent(getsource(send))
    except (OSError, TypeError):
        pytest.skip('this joblib build does not expose the expected Python batch sender')


@pytest.mark.parametrize('layout,backend,jobs', [
    (layout, backend, jobs)
    for layout in ('optional', 'variadic', 'renamed-method')
    for backend, jobs in ((None, 1), ('sequential', 1), ('threading', 1), ('threading', 2))
] + [('renamed-method', 'loky', 2)])
def test_callback_with_changed_joblib_submission(monkeypatch, callback_api, backend, jobs, layout):
    original = getattr(joblib.Parallel, '_dispatch', None)
    if original is None and layout != 'renamed-method':
        pytest.skip('joblib uses a different batch submission routine')

    if layout == 'renamed-method' and original is not None:
        send, source = _joblib_batch_sender()
        if source.count('self._dispatch(') != 1:
            pytest.skip('joblib uses a different batch submission routine')
        namespace = {}
        exec(compile(source.replace('self._dispatch(', 'self._submit_batch('),
                     '<joblib batch submission>', 'exec'), send.__globals__, namespace)
        monkeypatch.setattr(joblib.Parallel, '_submit_batch', original, raising=False)
        monkeypatch.delattr(joblib.Parallel, '_dispatch')
        monkeypatch.setattr(joblib.Parallel, 'dispatch_one_batch', namespace[send.__name__])
    elif layout != 'renamed-method':
        def with_priority(self, batch, *, priority=None):
            return original(self, batch)

        def with_options(self, batch, **options):
            return original(self, batch)

        monkeypatch.setattr(joblib.Parallel, '_dispatch', with_priority if layout == 'optional' else with_options)
    options = {'inner_max_num_threads': 1} if backend == 'loky' else {}
    with parallel_config(backend=backend, **options) if backend else nullcontext():
        for fit in (GridSearchCV.fit, selection.fit_shared_fold_search):
            X, y, grid = _callback_search(jobs)
            observer = _ObserveSearch(grid.estimator, X)
            grid.set_callbacks(observer)
            assert fit(grid, X, y) is grid
            _assert_callback_refit(grid, X, y, 'rbf')
            assert observer.lifecycle == [('setup', GridSearchCV), ('teardown', GridSearchCV)]
            assert observer.observations == [(True, True, float(X.mean()))]


@pytest.mark.parametrize('submission', ['positional', 'keyword'])
def test_process_search_forwards_optional_batch_arguments(tmp_path, monkeypatch, submission):
    send, source = _joblib_batch_sender()
    call = 'self._dispatch(tasks)'
    if source.count(call) != 1:
        pytest.skip('joblib uses a different batch submission routine')
    namespace = {}
    arguments = "tasks, 42, priority='fold'" if submission == 'positional' else "items=tasks, lane=42, priority='fold'"
    exec(compile(source.replace(call, 'self._dispatch(' + arguments + ')'),
                 '<joblib batch options>', 'exec'), send.__globals__, namespace)
    original = joblib.Parallel._dispatch
    received = []

    def dispatch(self, items, lane=None, *, priority=None):
        received.append((lane, priority))
        return original(self, items)

    monkeypatch.setattr(joblib.Parallel, '_dispatch', dispatch)
    monkeypatch.setattr(joblib.Parallel, 'dispatch_one_batch', namespace[send.__name__])
    X, y, grid = _callback_search(2)
    train, test = grid.cv[0]
    path = tmp_path / 'rows.npy'
    np.save(path, train)
    private = np.load(path, mmap_mode='c')
    private[:] = test
    grid.cv[0] = (train, private)
    with parallel_config(backend='loky', inner_max_num_threads=1):
        assert selection.fit_shared_fold_search(grid, X, y) is grid
    _assert_callback_refit(grid, X, y, 'linear')
    assert received and set(received) == {(42, 'fold')}
    np.testing.assert_array_equal(np.load(path), train)


def test_unhashable_checked_splitter_matches_serial_search(monkeypatch):
    rows = np.arange(8)
    even, odd = rows[::2].copy(), rows[1::2].copy()
    cv = check_cv([(even, odd), (odd, even)])
    monkeypatch.setattr(type(cv), '__hash__', None)
    X, y = rows[:, None], np.ones(len(rows))

    def grid(jobs):
        return GridSearchCV(DummyRegressor(strategy='constant'), {'constant': [0, 1]}, cv=cv,
                            n_jobs=jobs, scoring='neg_mean_absolute_error', error_score='raise')

    stock = grid(1).fit(X, y)
    with parallel_config(backend='loky', inner_max_num_threads=1):
        fitted = selection.fit_shared_fold_search(grid(2), X, y)
    np.testing.assert_array_equal(fitted.cv_results_['mean_test_score'], stock.cv_results_['mean_test_score'])
    assert fitted.best_params_ == stock.best_params_ == {'constant': 1}
    np.testing.assert_array_equal(fitted.predict(X), stock.predict(X))


def test_equal_checked_and_public_splitters_keep_distinct_worker_folds(monkeypatch, tmp_path):
    rows = np.arange(8)
    even, odd = rows[::2].copy(), rows[1::2].copy()
    file = tmp_path / 'holdout.npy'
    np.save(file, even)
    private = np.load(file, mmap_mode='c')
    private[:] = odd
    checked = check_cv([(even, odd[1:]), (even, odd[1:])])
    public = check_cv([(even, private), (even, private)])
    cls = type(checked)
    monkeypatch.setattr(cls, '__eq__', lambda self, other: type(other) is type(self))
    monkeypatch.setattr(cls, '__hash__', lambda self: 0)
    assert checked is not public and checked == public

    class ReplacePublicCV(GridSearchCV):
        def _run_search(self, evaluate_candidates):
            # sklearn has already selected the checked instance for scoring.
            self.cv = self.replacement
            del self.replacement
            evaluate_candidates([{'constant': n} for n in self.param_grid['constant']])

    def grid(jobs):
        search = ReplacePublicCV(DummyRegressor(strategy='constant'), {'constant': [0, 1]},
                                 cv=checked, n_jobs=jobs, error_score='raise')
        search.replacement = public

        def score(estimator, X, y):
            public_test = next(search.cv.split())[1]
            target = int(public_test[0] == 1 and np.array_equal(X[:, 0], [3, 5, 7]))
            return -abs(estimator.constant - target)

        search.scoring = score
        return search

    try:
        X, y = rows[:, None], rows % 2
        stock = grid(1).fit(X, y)
        with parallel_config(backend='loky', inner_max_num_threads=1, max_nbytes=None):
            fitted = selection.fit_shared_fold_search(grid(2), X, y)
        np.testing.assert_array_equal(fitted.cv_results_['mean_test_score'], stock.cv_results_['mean_test_score'])
        assert fitted.best_params_ == stock.best_params_ == {'constant': 1}
        assert fitted.cv is public
    finally:
        private._mmap.close()


@pytest.mark.parametrize('specialized', [False, True], ids=['stock', 'tuple-wrapper'])
@pytest.mark.parametrize('matrix', [False, True], ids=['pair', 'matrix'])
def test_raw_fold_worker_keeps_checked_splitter_state(tmp_path, monkeypatch, specialized, matrix):
    rows = np.arange(12)
    even, odd = rows[::2].copy(), rows[1::2].copy()
    path = tmp_path / 'held.npy'
    np.save(path, np.stack((even, even)) if matrix else even)
    private = np.load(path, mmap_mode='c')
    if matrix:
        private[1] = odd
        record = private
    else:
        private[:] = odd
        record = (even, private)
    folds = (record, record)
    native = type(check_cv(folds))

    class TupleWrapper(native):
        weight = 1

    def by_container(cv, *args, **kwargs):
        return TupleWrapper(cv) if type(cv) is tuple else check_cv(cv, *args, **kwargs)

    if specialized:
        monkeypatch.setattr(sys.modules[GridSearchCV.__module__], 'check_cv', by_container)

    class AnnotateChecked(GridSearchCV):
        def _run_search(self, evaluate_candidates):
            if not hasattr(self, '_checked_cv_orig'):
                pytest.skip('this sklearn keeps the checked splitter local to fit')
            checked = self.scoring_folds = self._checked_cv_orig
            if not specialized:
                checked.weight = 1
            checked.first = self.cv[0]
            checked.records = checked.cv
            checked.metadata = SimpleNamespace(folds=deque([checked.cv, checked.first]))
            evaluate_candidates([{'constant': n} for n in self.param_grid['constant']])

    def grid(jobs):
        search = AnnotateChecked(DummyRegressor(strategy='constant'), {'constant': [0, 1]},
                                 cv=folds, n_jobs=jobs, error_score='raise')
        def score(estimator, X, y):
            checked = search.scoring_folds
            present = (checked is search._checked_cv_orig
                       and getattr(checked, 'records', None) is checked.cv
                       and getattr(checked, 'first', None) is checked.cv[0] is checked.cv[1] is search.cv[0]
                       and checked.metadata.folds[0] is checked.cv and checked.metadata.folds[1] is checked.first)
            target = int(present and getattr(checked, 'weight', 0) == 1 and np.array_equal(X[:, 0], odd))
            return -abs(estimator.constant - target)
        search.scoring = score
        return search

    try:
        X, y = rows[:, None], rows % 2
        reference = grid(1).fit(X, y)
        with parallel_config(backend='loky', inner_max_num_threads=1, max_nbytes=None):
            fitted = selection.fit_shared_fold_search(grid(2), X, y)
        for name in ('split0_test_score', 'split1_test_score', 'mean_test_score', 'rank_test_score'):
            np.testing.assert_array_equal(fitted.cv_results_[name], reference.cv_results_[name])
        assert fitted.shared_fold_info['completed'] and fitted.best_params_ == reference.best_params_ == {'constant': 1}
        np.testing.assert_array_equal(fitted.predict(X), reference.predict(X))
        assert fitted.cv is folds and fitted.scoring_folds.first is record
        np.testing.assert_array_equal(np.load(path), np.stack((even, even)) if matrix else even)
    finally:
        private._mmap.close()


@pytest.fixture
def wrapped_fit(monkeypatch, request):
    owner = next(cls for cls in GridSearchCV.__mro__ if 'fit' in vars(cls))
    original = owner.fit
    calls = []

    @wraps(original)
    def forwarded(self, *args, **kwargs):
        calls.append(self)
        return original(self, *args, **kwargs)

    class Descriptor:
        def __get__(self, instance, cls):
            return self if instance is None else partial(forwarded, instance)

    monkeypatch.setattr(owner, 'fit', Descriptor() if getattr(request, 'param', None) == 'descriptor'
                        else forwarded)
    return calls


@pytest.mark.parametrize('wrapped_fit', ['function', 'descriptor'], indirect=True)
@pytest.mark.parametrize('alias', [False, True], ids=['inherited', 'explicit-alias'])
def test_wrapped_search_requires_shared_memory_for_private_target(tmp_path, wrapped_fit, alias):
    class Alias(GridSearchCV):
        fit = GridSearchCV.fit

    rows = np.arange(20)
    path = tmp_path / 'target.npy'
    np.save(path, np.zeros(len(rows)))
    y = np.load(path, mmap_mode='c')
    y[:] = 1.
    folds = [(rows[:10], rows[10:]), (rows[10:], rows[:10])]
    search_cls = Alias if alias else GridSearchCV
    grid = search_cls(DummyRegressor(strategy='constant'), {'constant': [0., 1.]},
                      cv=folds, n_jobs=2, scoring='neg_mean_absolute_error', refit=False)
    with parallel_config(backend='loky', inner_max_num_threads=1):
        with pytest.raises(ValueError, match='shared-memory backend'):
            selection.fit_shared_fold_search(grid, rows[:, None], y)
    assert not wrapped_fit and not grid.shared_fold_info['completed']
    with parallel_config(backend='threading'):
        selection.fit_shared_fold_search(grid, rows[:, None], y)
    assert wrapped_fit == [grid]
    np.testing.assert_array_equal(grid.cv_results_['mean_test_score'], [-1., 0.])
    assert grid.best_params_ == {'constant': 1.}
    assert grid.cv is folds and not np.load(path).any()


@pytest.mark.parametrize('change', ['worker-count', 'folds'])
def test_opaque_public_fit_can_change_worker_inputs_after_entry(tmp_path, monkeypatch, change):
    rows = np.arange(12)
    X = rows[:, None]
    even, odd = rows[::2], rows[1::2]
    path = tmp_path / 'worker-input.npy'
    disk = even if change == 'folds' else np.zeros(len(rows))
    np.save(path, disk)
    private = np.load(path, mmap_mode='c')
    private[:] = odd if change == 'folds' else 1.
    y = rows % 2 if change == 'folds' else private
    jobs = 2 if change == 'folds' else 1
    grid = GridSearchCV(DummyRegressor(strategy='constant'), {'constant': [0., 1.]},
                        cv=2, n_jobs=jobs, scoring='neg_mean_absolute_error', refit=False)
    native_fit = GridSearchCV.fit
    calls = []

    @wraps(native_fit)
    def change_settings(self, features, target):
        assert self is grid and features is X and target is y
        calls.append(self)
        if change == 'folds':
            self.cv = [(even, private)]
        else:
            self.n_jobs = 2
        return native_fit(self, features, target)

    monkeypatch.setattr(GridSearchCV, 'fit', change_settings)
    with parallel_config(backend='loky', inner_max_num_threads=1):
        with pytest.raises(ValueError, match='shared-memory backend'):
            selection.fit_shared_fold_search(grid, X, y)
    assert not calls and grid.cv == 2 and grid.n_jobs == jobs
    assert not grid.shared_fold_info['completed'] and not hasattr(grid, 'best_params_')
    with parallel_config(backend='threading'):
        assert selection.fit_shared_fold_search(grid, X, y) is grid
    assert calls == [grid] and grid.shared_fold_info['completed']
    np.testing.assert_array_equal(grid.cv_results_['mean_test_score'], [-1., 0.])
    assert grid.best_params_ == {'constant': 1.}
    np.testing.assert_array_equal(np.load(path), disk)


def test_opaque_public_fit_receives_original_eligible_kernmd_arguments(monkeypatch):
    rows = np.arange(12)
    X, y = rows[:, None].astype(float), rows % 2
    folds = [(rows[:6], rows[6:]), (rows[6:], rows[:6])]
    estimator = KernMD()
    grid = GridSearchCV(estimator, {}, cv=folds, n_jobs=1)
    native_fit = GridSearchCV.fit
    calls = []

    def forwarded(self, features, target):
        assert self.estimator is estimator and features is X and target is y
        calls.append(self)
        return native_fit(self, features, target)

    monkeypatch.setattr(GridSearchCV, 'fit', forwarded)
    with parallel_config(backend='loky', inner_max_num_threads=1):
        with pytest.raises(ValueError, match='shared-memory backend'):
            selection.fit_shared_fold_search(grid, X, y)
    assert not calls and not grid.shared_fold_info['completed']
    with parallel_config(backend='sequential'):
        assert selection.fit_shared_fold_search(grid, X, y) is grid
    assert calls == [grid] and grid.shared_fold_info['route'] == 'stock'


@pytest.mark.parametrize('wrapped_fit', ['descriptor'], indirect=True)
def test_inherited_fit_descriptor_with_forwarding_lookup(tmp_path, wrapped_fit):
    class ForwardingSearch(GridSearchCV):
        def __getattribute__(self, name):
            return super().__getattribute__(name)

    rows = np.arange(20)
    path = tmp_path / 'target.npy'
    np.save(path, np.zeros(len(rows)))
    target = np.load(path, mmap_mode='c')
    target[:] = 1.
    grid = ForwardingSearch(DummyRegressor(strategy='constant'), {'constant': [0., 1.]},
                            cv=2, n_jobs=2, scoring='neg_mean_absolute_error', refit=False)
    with parallel_config(backend='loky', inner_max_num_threads=1):
        with pytest.raises(ValueError, match='shared-memory backend'):
            selection.fit_shared_fold_search(grid, rows[:, None], target)
    assert not wrapped_fit and not grid.shared_fold_info['completed']
    with parallel_config(backend='threading'):
        assert selection.fit_shared_fold_search(grid, rows[:, None], target) is grid
    assert wrapped_fit == [grid] and grid.shared_fold_info['completed']
    np.testing.assert_array_equal(grid.cv_results_['mean_test_score'], [-1., 0.])
    assert grid.best_params_ == {'constant': 1.} and not np.load(path).any()


@pytest.mark.parametrize('selected_name', ['cv', '_run_search'])
def test_wrapped_search_declines_dynamic_fold_lookup(tmp_path, wrapped_fit, selected_name):
    rows = np.arange(8)
    even, odd = rows[::2], rows[1::2]
    path = tmp_path / 'held-out.npy'
    np.save(path, even)
    held_out = np.load(path, mmap_mode='c')
    held_out[:] = odd
    folds = [(even, held_out), (even[::-1], held_out)]

    class SelectFolds(GridSearchCV):
        def __getattribute__(self, name):
            if name == selected_name:
                return folds if name == 'cv' else self.evaluate_fold
            return super().__getattribute__(name)

        def evaluate_fold(self, evaluate_candidates):
            return evaluate_candidates([{'constant': 0.}, {'constant': 1.}], cv=check_cv(folds))

    grid = SelectFolds(DummyRegressor(strategy='constant'), {'constant': [0., 1.]},
                       cv=2, n_jobs=2, scoring='neg_mean_absolute_error', refit=False)
    assert vars(grid)['cv'] == 2
    with parallel_config(backend='loky', inner_max_num_threads=1):
        with pytest.raises(ValueError, match='shared-memory backend'):
            selection.fit_shared_fold_search(grid, rows[:, None], rows % 2)
    assert not wrapped_fit and not grid.shared_fold_info['completed']
    with parallel_config(backend='threading'):
        selection.fit_shared_fold_search(grid, rows[:, None], rows % 2)
    np.testing.assert_array_equal(grid.cv_results_['mean_test_score'], [-1., 0.])
    assert grid.best_params_ == {'constant': 1.}
    np.testing.assert_array_equal(np.load(path), even)


def test_wrapped_search_declines_dynamic_worker_count(wrapped_fit):
    class ChangingWorkers(GridSearchCV):
        @property
        def n_jobs(self):
            jobs = self.jobs
            self.jobs = 2
            return jobs

        @n_jobs.setter
        def n_jobs(self, value):
            self.jobs = value

    rows = np.arange(8)
    grid = ChangingWorkers(DummyRegressor(), {}, cv=2, n_jobs=1)
    with parallel_config(backend='loky', inner_max_num_threads=1):
        with pytest.raises(ValueError, match='shared-memory backend'):
            selection.fit_shared_fold_search(grid, rows[:, None], rows)
    assert grid.jobs == 1 and not wrapped_fit and not grid.shared_fold_info['completed']


def test_wrapped_process_search_refuses_unsafe_explicit_folds(tmp_path, wrapped_fit):
    rows = np.arange(8)
    path = tmp_path / 'indices.npy'
    np.save(path, rows[::2])
    selected = np.load(path, mmap_mode='c')
    selected[:] = rows[1::2]
    grid = GridSearchCV(DummyRegressor(), {}, cv=[(rows[::2], selected)], n_jobs=2)
    with parallel_config(backend='loky', inner_max_num_threads=1):
        with pytest.raises(ValueError, match='shared-memory backend'):
            selection.fit_shared_fold_search(grid, rows[:, None], rows)
    assert not wrapped_fit and not grid.shared_fold_info['completed']


def test_wrapped_process_search_refuses_uninspected_splitter(wrapped_fit):
    class Splitter:
        def split(self, X, y=None, groups=None):
            raise AssertionError('should refuse before consuming a custom splitter')

    rows = np.arange(8)
    grid = GridSearchCV(DummyRegressor(), {}, cv=Splitter(), n_jobs=2)
    with parallel_config(backend='loky', inner_max_num_threads=1):
        with pytest.raises(ValueError, match='shared-memory backend'):
            selection.fit_shared_fold_search(grid, rows[:, None], rows)
    assert not wrapped_fit


def test_custom_fit_lookup_receives_original_mapped_target(tmp_path):
    rows = np.arange(8)
    path = tmp_path / 'targets.npy'
    np.save(path, np.zeros(len(rows)))
    target = np.load(path, mmap_mode='c')
    target[:] = 1.
    calls = []

    class CustomSearch(GridSearchCV):
        def __getattribute__(self, name):
            if name == 'fit':
                return self.user_fit
            return super().__getattribute__(name)

        def user_fit(self, X, y):
            assert y is target
            calls.append(self)
            return self

    grid = CustomSearch(DummyRegressor(), {}, cv=2, n_jobs=2)
    with parallel_config(backend='loky', inner_max_num_threads=1):
        assert selection.fit_shared_fold_search(grid, rows[:, None], target) is grid
    assert calls == [grid]


@pytest.mark.parametrize('override', ['instance-partial', 'instance-callable', 'subclass-descriptor'])
def test_explicit_custom_fit_receives_original_inputs(tmp_path, override):
    rows = np.arange(8)
    X = rows[:, None]
    path = tmp_path / 'target.npy'
    np.save(path, np.zeros(len(rows)))
    target = np.load(path, mmap_mode='c')
    target[:] = 1.
    calls = []

    def user_fit(search, features, labels, *, weights):
        assert features is X and labels is target and weights is target
        calls.append(search)
        return search

    class Descriptor:
        def __get__(self, instance, owner):
            return self if instance is None else partial(user_fit, instance)

    class CustomSearch(GridSearchCV):
        fit = Descriptor()

    class UserFit:
        def __call__(self, features, labels, **options):
            return user_fit(grid, features, labels, **options)

    search_cls = CustomSearch if override == 'subclass-descriptor' else GridSearchCV
    grid = search_cls(DummyRegressor(), {}, cv=2, n_jobs=2)
    if override == 'instance-partial':
        grid.fit = partial(user_fit, grid)
    elif override == 'instance-callable':
        grid.fit = UserFit()
    with parallel_config(backend='loky', inner_max_num_threads=1):
        assert selection.fit_shared_fold_search(grid, X, target, weights=target) is grid
    assert calls == [grid] and grid.shared_fold_info['completed']


@pytest.mark.skipif(not hasattr(GridSearchCV, 'set_callbacks'), reason='sklearn callback API')
def test_wrapped_serial_search_with_callback_selecting_mapped_folds(tmp_path, wrapped_fit):
    class SelectProcessWorkers(FitCallback):
        def setup(self, estimator, context):
            estimator.n_jobs = 2
            estimator.cv = [(rows[::2], selected)]

        def teardown(self, estimator, context):
            pass

        def on_fit_task_begin(self, estimator, context, **kwargs):
            pass

        def on_fit_task_end(self, estimator, context, **kwargs):
            pass

    rows = np.arange(8)
    path = tmp_path / 'indices.npy'
    np.save(path, rows[::2])
    selected = np.load(path, mmap_mode='c')
    selected[:] = rows[1::2]
    grid = GridSearchCV(DummyRegressor(strategy='constant', constant=0.), {}, cv=2, n_jobs=1,
                        scoring='neg_mean_absolute_error', refit=False)
    grid.set_callbacks(SelectProcessWorkers())
    with parallel_config(backend='loky', inner_max_num_threads=1):
        with pytest.raises(ValueError, match='shared-memory backend'):
            selection.fit_shared_fold_search(grid, rows[:, None], rows)
    assert not wrapped_fit
    with parallel_config(backend='threading'):
        selection.fit_shared_fold_search(grid, rows[:, None], rows)
    assert wrapped_fit == [grid] and grid.n_jobs == 2
    assert grid.best_score_ == -np.mean(rows[1::2])


@pytest.mark.parametrize('backend,module,name', [
    ('multiprocessing', 'joblib._utils', '_TracebackCapturingWrapper'),
    ('loky', 'joblib.externals.loky.process_executor', '_SafeQueue'),
    ('loky', 'joblib._memmapping_reducer', 'ArrayMemmapForwardReducer'),
])
def test_missing_worker_protocol_refuses_mapped_folds_before_fit(tmp_path, monkeypatch, backend, module, name):
    rows = np.arange(8)
    path = tmp_path / 'indices.npy'
    np.save(path, rows[::2])
    selected = np.load(path, mmap_mode='c')
    selected[:] = rows[1::2]
    grid = GridSearchCV(DummyRegressor(), {}, cv=[(rows[::2], selected)], n_jobs=2)
    with parallel_config(backend=backend):
        monkeypatch.delattr(sys.modules.get(module), name, raising=False)
        with pytest.raises(ValueError, match='owning numeric fold arrays'):
            selection.fit_shared_fold_search(grid, rows[:, None], rows)
    assert not grid.shared_fold_info['completed']


def test_unfamiliar_evaluator_signature_declines_adaptation():
    def future_fit():
        def evaluate_candidates(new_argument):
            return new_argument
        return evaluate_candidates

    assert selection._fit_with_local_evaluator(future_fit.__code__) is None


@pytest.fixture
def moved_records(monkeypatch, request):
    wrapper = type(check_cv([([0], [1]), ([1], [0])]))
    layout = request.param

    if layout == 'direct':
        for name in ('__init__', 'get_n_splits', 'split'):
            method = getattr(wrapper, name)
            code = method.__code__
            assert 'cv' in code.co_names
            monkeypatch.setattr(method, '__code__', code.replace(
                co_names=tuple('_records' if field == 'cv' else field for field in code.co_names)))
        return

    def initialize(self, records):
        if layout == 'stale':
            # This field exists and contains plausible, unrelated owning folds.
            self.cv = [(np.array([1]), np.array([0]))] * 2
        records = list(records)
        self._count = len(records)
        if layout in ('special', 'shadow') and len(records) == 1:
            self._single = records
        else:
            self._records = {'folds': records} if layout == 'nested' else records
            if layout == 'shadow':
                self._single = []

    def split(self, X=None, y=None, groups=None):
        if layout in ('special', 'shadow') and self._count == 1:
            records = self._single
        else:
            records = self._records['folds'] if layout == 'nested' else self._records
        for train, test in records:
            yield train, test

    monkeypatch.setattr(wrapper, '__init__', initialize)
    monkeypatch.setattr(wrapper, 'get_n_splits', lambda self, X=None, y=None, groups=None: self._count)
    monkeypatch.setattr(wrapper, 'split', split)


@pytest.mark.parametrize('moved_records', ['direct', 'stale', 'nested', 'special', 'shadow'], indirect=True)
@pytest.mark.parametrize('input_kind', ['explicit', 'checked', 'one-pass'])
def test_two_worker_owning_folds_follow_public_splitter(moved_records, input_kind):
    rows = np.arange(12)
    even, odd = rows[::2].copy(), rows[1::2].copy()
    folds = [(odd, even), (even, odd)]
    def make_cv():
        if input_kind == 'one-pass':
            return iter(folds)
        return check_cv(folds) if input_kind == 'checked' else folds

    options = dict(n_jobs=2, scoring='neg_mean_absolute_error', error_score='raise')
    X, y = rows[:, None], rows % 2
    with parallel_config(backend='loky', inner_max_num_threads=1):
        stock = GridSearchCV(DummyRegressor(strategy='constant'), {'constant': [0, 1]}, cv=make_cv(), **options)
        stock.fit(X, y)
        cv = make_cv()
        grid = GridSearchCV(DummyRegressor(strategy='constant'), {'constant': [0, 1]}, cv=cv, **options)
        selection.fit_shared_fold_search(grid, X, y)
    for key in ('split0_test_score', 'split1_test_score', 'mean_test_score'):
        np.testing.assert_array_equal(grid.cv_results_[key], stock.cv_results_[key])
    assert grid.cv is cv and grid.best_params_ == stock.best_params_ and grid.shared_fold_info['completed']
    np.testing.assert_array_equal(grid.predict(X), stock.predict(X))


@pytest.mark.parametrize('moved_records', ['direct'], indirect=True)
@pytest.mark.parametrize('path', ['checked', 'callback', 'missing-worker-protocol'])
def test_relocated_records_keep_private_rows(tmp_path, monkeypatch, moved_records, path):
    rows = np.arange(12)
    even, odd = rows[::2], rows[1::2]
    file = tmp_path / 'test-indices.npy'
    np.save(file, even)
    private = np.load(file, mmap_mode='c')
    private[:] = odd
    cv = check_cv([(even, private), (even[::-1], private)])
    grid = GridSearchCV(DummyRegressor(strategy='constant'), {'constant': [0, 1]}, cv=cv,
                        n_jobs=2, scoring='neg_mean_absolute_error', error_score='raise')
    if path == 'callback':
        if not hasattr(grid, 'set_callbacks'):
            pytest.skip('sklearn callback API')
        grid.n_jobs, grid.cv = 1, 2

        class SelectChecked(FitCallback):
            def setup(self, estimator, context):
                estimator.n_jobs, estimator.cv = 2, cv

            def on_fit_task_begin(self, estimator, context, **kwargs):
                pass

            def on_fit_task_end(self, estimator, context, **kwargs):
                pass

            def teardown(self, estimator, context):
                pass

        grid.set_callbacks(SelectChecked())
    X, y = rows[:, None], rows % 2
    with parallel_config(backend='loky', inner_max_num_threads=1):
        if path == 'missing-worker-protocol':
            monkeypatch.setattr(selection, '_joblib_fold_protocol_available', lambda callbacks: False)
            with pytest.raises(ValueError, match='owning numeric fold arrays'):
                selection.fit_shared_fold_search(grid, X, y)
            assert not grid.shared_fold_info['completed'] and not hasattr(grid, 'best_estimator_')
        else:
            selection.fit_shared_fold_search(grid, X, y)
            for key in ('split0_test_score', 'split1_test_score', 'mean_test_score'):
                np.testing.assert_array_equal(grid.cv_results_[key], [-1., 0.])
            assert grid.best_params_ == {'constant': 1} and grid.shared_fold_info['completed']
            np.testing.assert_array_equal(grid.predict(X), np.ones(len(rows)))
    assert grid.cv is cv and next(cv.split())[1] is private
    np.testing.assert_array_equal(np.load(file), even)


@pytest.mark.parametrize('moved_records', ['nested', 'special', 'shadow', 'stale'], indirect=True)
def test_unverified_splitter_storage_declines_private_rows(tmp_path, moved_records):
    rows = np.arange(8)
    file = tmp_path / 'test-indices.npy'
    np.save(file, rows[::2])
    private = np.load(file, mmap_mode='c')
    private[:] = rows[1::2]
    cv = check_cv([(rows[::2], private), (rows[1::2], rows[::2])])
    grid = GridSearchCV(DummyRegressor(), {}, cv=cv, n_jobs=2)
    with parallel_config(backend='loky', inner_max_num_threads=1):
        with pytest.raises(ValueError, match='stored records.*n_jobs=1'):
            selection.fit_shared_fold_search(grid, rows[:, None], rows % 2)
    assert grid.cv is cv and next(cv.split())[1] is private
    assert not hasattr(grid, 'cv_results_') and not hasattr(grid, 'best_estimator_')
    assert not grid.shared_fold_info['completed']


@pytest.mark.parametrize('moved_records', ['stale'], indirect=True)
def test_splitter_declines_private_rows_retained_in_obsolete_field(tmp_path, moved_records):
    rows = np.arange(8)
    even, odd = rows[::2], rows[1::2]
    file = tmp_path / 'obsolete-indices.npy'
    np.save(file, even)
    private = np.load(file, mmap_mode='c')
    private[:] = odd
    cv = check_cv([(even, odd), (odd, even)])
    cv.cv[0] = (even, private)

    def score(estimator, X, y):
        return float(np.mean(cv.cv[0][1]))

    grid = GridSearchCV(DummyRegressor(), {}, cv=cv, scoring=score, n_jobs=2)
    with parallel_config(backend='loky', inner_max_num_threads=1):
        with pytest.raises(ValueError, match='stored records.*n_jobs=1'):
            selection.fit_shared_fold_search(grid, rows[:, None], rows % 2)
    assert grid.cv is cv and cv.cv[0][1] is private
    assert not grid.shared_fold_info['completed'] and not hasattr(grid, 'cv_results_')
    assert not hasattr(grid, 'best_estimator_')


@pytest.mark.parametrize('storage,restore_init', [
    ('list', False), ('list', True), ('ordered', True), ('container-slot', True),
    ('container-attribute', True), ('mapping-key', True), ('opaque', True),
])
def test_splitter_retaining_source_only_for_mapped_rows(tmp_path, monkeypatch, storage, restore_init):
    wrapper = type(check_cv([([0], [1]), ([1], [0])]))
    native_init = wrapper.__init__

    class SlotList(list):
        __slots__ = ('retained',)

    class AttributeDeque(deque):
        pass

    class Opaque:
        def __init__(self, folds):
            self.folds = folds

    def retain(folds):
        if storage == 'ordered':
            return OrderedDict(folds=folds)
        if storage in ('container-slot', 'container-attribute'):
            shell = SlotList() if storage == 'container-slot' else AttributeDeque()
            shell.retained = folds
            return shell
        if storage == 'mapping-key':
            return {Opaque(folds): 'label'}
        if storage == 'opaque':
            return Opaque(folds)
        return folds

    def normalize(self, records):
        native_init(self, records)
        if any(type(row) is np.memmap for pair in self.cv for row in pair):
            self.source_folds = retain(self.cv)
            self.cv = [(np.array(train), np.array(test)) for train, test in self.cv]

    monkeypatch.setattr(wrapper, '__init__', normalize)
    rows = np.arange(8)
    even, odd = rows[::2], rows[1::2]
    file = tmp_path / 'source.npy'
    np.save(file, even)
    private = np.load(file, mmap_mode='c')
    private[:] = odd
    folds = [(even, private), (odd, even)]
    cv = check_cv(folds)
    if restore_init:
        monkeypatch.setattr(wrapper, '__init__', native_init)

    def score(estimator, X, y):
        return -abs(estimator.constant - int(folds[0][1][0]))

    def search(jobs):
        return GridSearchCV(DummyRegressor(strategy='constant'), {'constant': [0, 1]},
                            scoring=score, cv=cv, n_jobs=jobs, error_score='raise')

    with parallel_config(backend='loky', inner_max_num_threads=1, max_nbytes=None):
        serial = search(1).fit(rows[:, None], rows)
        for key in ('split0_test_score', 'split1_test_score', 'mean_test_score'):
            np.testing.assert_array_equal(serial.cv_results_[key], [-1., 0.])
        grid = search(2)
        with pytest.raises(ValueError, match='stored records.*n_jobs=1'):
            selection.fit_shared_fold_search(grid, rows[:, None], rows)
    assert folds[0][1] is private and not np.shares_memory(next(cv.split())[1], private)
    assert serial.best_params_ == {'constant': 1} and not grid.shared_fold_info['completed']
    assert not hasattr(grid, 'best_estimator_') and not hasattr(grid, 'cv_results_')


@pytest.mark.parametrize('order', ['C', 'F'])
def test_bound_metadata_aliases_and_native_subclass_storage(tmp_path, order):
    class Metadata(dict):
        __slots__ = ('slot', '__dict__')

    rows = np.arange(8)
    even = rows[::2]
    file = tmp_path / 'bound.npy'
    np.save(file, even)
    odd = np.load(file, mmap_mode='c')
    odd[:] = rows[1::2]
    cv = check_cv([(even, odd), (odd, even)])
    grid = GridSearchCV(DummyRegressor(strategy='constant'), {'constant': [0, 1]}, cv=cv,
                        scoring='neg_mean_absolute_error', n_jobs=2, error_score='raise')
    marker = object()
    meta = cv.metadata = Metadata({marker: OrderedDict(first=cv.cv[0])})
    meta.slot = deque([grid, meta, cv])
    meta.extra = np.array([1, 2])
    meta.objects = np.full((2, 2), marker, dtype=object, order=order)
    assert meta.objects.flags.owndata and meta.objects.base is None and meta.objects.flags.aligned
    assert meta.objects.flags.c_contiguous == (order == 'C')
    assert meta.objects.flags.f_contiguous == (order == 'F')

    def score(estimator, X, y):
        # Use the worker's search and retain the mapped-fold alias semantics
        # of a public splitter even in the presence of an independent graph.
        worker = grid.cv.metadata
        assert worker.slot[0] is grid and worker.slot[1] is worker and worker.slot[2] is grid.cv
        assert next(iter(worker.values()))['first'] is grid.cv.cv[0]
        return -abs(estimator.constant - int(grid.cv.cv[0][1][0]))

    grid.scoring = score
    with parallel_config(backend='loky', inner_max_num_threads=1):
        selection.fit_shared_fold_search(grid, rows[:, None], rows % 2)
    for key in ('split0_test_score', 'split1_test_score', 'mean_test_score'):
        np.testing.assert_array_equal(grid.cv_results_[key], [-1., 0.])
    assert grid.best_params_ == {'constant': 1} and grid.shared_fold_info['completed']


@pytest.mark.parametrize('storage', ['ordinary-view', 'empty-numeric-buffer', 'subclass-owner'])
def test_unverified_object_buffer_metadata_declines_before_scoring(storage):
    class CallerBuffer(np.ndarray):
        pass

    if storage == 'empty-numeric-buffer':
        # Zero length means there are no pointer slots to read.
        owner = np.empty(0, dtype=np.uintp)
        view = np.ndarray((0,), dtype=object, buffer=owner)
        assert not view.size
    else:
        cls = CallerBuffer if storage == 'subclass-owner' else np.ndarray
        owner = np.ndarray.__new__(cls, (1,), dtype=object)
        owner[0] = object()
        view = owner.view(np.ndarray)
    rows = np.arange(8)
    cv = check_cv([(rows[::2], rows[1::2])])
    cv.metadata = view
    assert view.base is owner and not view.flags.owndata
    grid = GridSearchCV(DummyRegressor(), {}, cv=cv, n_jobs=2)
    with parallel_config(backend='loky', inner_max_num_threads=1):
        with pytest.raises(ValueError, match='stored records.*n_jobs=1'):
            selection.fit_shared_fold_search(grid, rows[:, None], rows)
    assert not grid.shared_fold_info['completed'] and not hasattr(grid, 'cv_results_')
    assert not hasattr(grid, 'best_estimator_')


@pytest.mark.parametrize('private_slot', [False, True], ids=['owning', 'private'])
def test_native_slot_storage_and_worker_public_split(tmp_path, monkeypatch, private_slot):
    class SlotFolds:
        __slots__ = ('records', 'unused')

        def __init__(self, folds):
            self.records = list(folds)

        @property
        def metadata(self):
            raise AssertionError('unexpected descriptor access')

        def get_n_splits(self, X=None, y=None, groups=None):
            return len(self.records)

        def split(self, X=None, y=None, groups=None):
            yield from self.records

    monkeypatch.setattr(SlotFolds, '__module__', 'sklearn.model_selection._split')
    rows = np.arange(8)
    even, odd = rows[::2], rows[1::2]
    cv = SlotFolds([(even, odd), (odd, even)])
    if private_slot:
        file = tmp_path / 'slot.npy'
        np.save(file, even)
        cv.unused = np.load(file, mmap_mode='c')
        cv.unused[:] = odd

    def score(estimator, X, y):
        return -abs(estimator.constant - int(next(cv.split())[1][0]))

    grid = GridSearchCV(DummyRegressor(strategy='constant'), {'constant': [0, 1]}, cv=cv,
                        scoring=score, n_jobs=2, error_score='raise')
    with parallel_config(backend='loky', inner_max_num_threads=1):
        if private_slot:
            with pytest.raises(ValueError, match='stored records.*n_jobs=1'):
                selection.fit_shared_fold_search(grid, rows[:, None], rows)
            assert not hasattr(grid, 'best_estimator_') and not grid.shared_fold_info['completed']
        else:
            selection.fit_shared_fold_search(grid, rows[:, None], rows)
            for key in ('split0_test_score', 'split1_test_score', 'mean_test_score'):
                np.testing.assert_array_equal(grid.cv_results_[key], [-1., 0.])
            assert grid.best_params_ == {'constant': 1} and grid.shared_fold_info['completed']
