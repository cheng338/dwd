"""Exercise process search when a working executor changes its private API."""
from collections import deque
import copyreg
import os
from pickle import PicklingError
import sys

import numpy as np
import pytest
from joblib import parallel_config
from sklearn import config_context
from sklearn.dummy import DummyRegressor
from sklearn.model_selection import (GridSearchCV, GroupKFold, KFold, ParameterGrid, PredefinedSplit,
                                     RepeatedStratifiedKFold, StratifiedKFold, TimeSeriesSplit, check_cv)

from dwd.kern_md import KernMD
from dwd.model_selection import fit_shared_fold_search

try:
    from cloudpickle import CloudPickler
except ImportError:
    from joblib.externals.cloudpickle import CloudPickler


@pytest.fixture(params=['missing-dispatch', 'changed-dispatch', 'bypassed-dispatch'])
def changed_executor(monkeypatch, request):
    owner = sys.modules[GridSearchCV.__module__]
    stock = owner.Parallel
    calls = []

    class FutureParallel(stock):
        # Implement the public execution protocol through the real backend.
        # The old private methods below do not participate in evaluation.
        def __call__(self, tasks):
            calls.append(self)
            return stock(n_jobs=self.n_jobs)(tasks)

    if request.param == 'missing-dispatch':
        FutureParallel._dispatch = None
    elif request.param == 'changed-dispatch':
        FutureParallel._dispatch = lambda self, batch, *, policy: None
    else:
        FutureParallel.dispatch_one_batch = lambda self, iterator: None
    monkeypatch.setattr(owner, 'Parallel', FutureParallel)
    return calls


def test_unfamiliar_executor_checks_folds_and_preserves_target(tmp_path, changed_executor):
    rows = np.arange(8)
    path = tmp_path / 'private.npy'
    np.save(path, np.zeros(len(rows), dtype=int))
    private = np.load(path, mmap_mode='c')
    private[:] = 1
    search = GridSearchCV(DummyRegressor(strategy='constant'), {'constant': [0, 1]},
                          cv=[(rows[::2], private[:4])], n_jobs=2,
                          scoring='neg_mean_absolute_error', refit=False)
    with parallel_config(backend='loky', inner_max_num_threads=1):
        with pytest.raises(ValueError, match='owning numeric fold arrays'):
            fit_shared_fold_search(search, rows[:, None], private)
        assert not changed_executor and not search.shared_fold_info['completed']

        search.cv = [(rows[::2], rows[1::2]), (rows[1::2], rows[::2])]
        assert fit_shared_fold_search(search, rows[:, None], private) is search
    assert len(changed_executor) == 1 and search.shared_fold_info['completed']
    assert search.best_params_ == {'constant': 1}
    np.testing.assert_array_equal(search.cv_results_['mean_test_score'], [-1., 0.])
    assert not np.load(path).any()


@pytest.fixture
def opaque_executor(monkeypatch, request):
    owner = sys.modules[GridSearchCV.__module__]
    stock = owner.Parallel
    executions = []
    if getattr(request, 'param', None) == 'moved-loky-accessor':
        from joblib.externals.loky.backend import reduction

        # Loky's queue already holds the accessor it uses to submit a job.
        # Removing its old module name leaves ordinary Parallel usable.
        monkeypatch.delattr(reduction, 'get_loky_pickler_name')

        class CountingParallel(stock):
            def __call__(self, tasks):
                executions.append(True)
                return super().__call__(tasks)

        monkeypatch.setattr(owner, 'Parallel', CountingParallel)
        return executions

    class Executor:
        def __init__(self, **options):
            self.executor = stock(**options)

        def __enter__(self):
            self.executor.__enter__()
            return self

        def __exit__(self, *args):
            return self.executor.__exit__(*args)

        def __call__(self, tasks):
            executions.append(True)
            return self.executor(tasks)

    # The public factory can select its implementation after fit setup.
    provider = Executor if getattr(request, 'param', None) == 'class' else lambda **options: Executor(**options)
    monkeypatch.setattr(owner, 'Parallel', provider)
    return executions


def test_live_executor_without_backend_field_uses_verified_native_splits(tmp_path, opaque_executor):
    rows = np.arange(18)
    X, y = rows[:, None].astype(float), (rows % 3 == 1).astype(int)
    even, odd = rows[::2].copy(), rows[1::2].copy()
    folds = [(even, odd), (odd, even)]
    zeros, ones = rows[y == 0], rows[y == 1]
    unbalanced = [(zeros, ones), (ones, ones)]

    def grid(cv, kernel=False):
        estimator = KernMD() if kernel else DummyRegressor(strategy='constant')
        params = {'kernel': ['linear', 'rbf']} if kernel else {'constant': [0, 1]}
        return GridSearchCV(estimator, params, cv=cv, n_jobs=2, error_score='raise',
                            scoring='accuracy' if kernel else 'neg_mean_absolute_error')

    with parallel_config(backend='loky', inner_max_num_threads=1):
        for cv, kernel in [(2, False), (unbalanced, False), (check_cv(unbalanced), False),
                           (PredefinedSplit(rows % 2), False), (folds, True)]:
            expected = grid(cv, kernel).fit(X, y)
            trial = fit_shared_fold_search(grid(cv, kernel), X, y)
            for key in ('split0_test_score', 'split1_test_score', 'mean_test_score', 'rank_test_score'):
                np.testing.assert_array_equal(trial.cv_results_[key], expected.cv_results_[key])
            assert trial.best_params_ == expected.best_params_ and trial.shared_fold_info['completed']
            np.testing.assert_array_equal(trial.predict(X), expected.predict(X))
        assert len(opaque_executor) == 10
        path = tmp_path / 'indices.npy'
        np.save(path, zeros[:len(ones)])
        private = np.load(path, mmap_mode='c')
        private[:] = ones
        seen = []

        def once():
            for pair in folds:
                seen.append(pair)
                yield pair

        try:
            for cv in ([(zeros, private)], once()):
                trial = grid(cv)
                with pytest.raises(ValueError, match='n_jobs=1'):
                    fit_shared_fold_search(trial, X, y)
                assert not trial.shared_fold_info['completed'] and not hasattr(trial, 'best_estimator_')
                assert trial.cv is cv and len(opaque_executor) == 10
            assert len(seen) == len(folds)
            np.testing.assert_array_equal(np.load(path), zeros[:len(ones)])
        finally:
            private._mmap.close()


def test_live_unrecognized_executor_preserves_custom_reduction(monkeypatch, opaque_executor):
    rows = np.arange(8)
    folds = [(rows[::2], rows[1::2]), (rows[1::2], rows[::2])]
    # Workers observe the registered reduction of a search captured by its scorer.
    monkeypatch.setitem(copyreg.dispatch_table, GridSearchCV, lambda search: (int, (1,)))

    def grid():
        def score(estimator, X, y):
            return float(estimator.constant == search)
        search = GridSearchCV(DummyRegressor(strategy='constant'), {'constant': [0, 1]}, cv=folds,
                              n_jobs=2, scoring=score, error_score='raise')
        return search

    with parallel_config(backend='loky', inner_max_num_threads=1):
        for search in (grid().fit(rows[:, None], rows), fit_shared_fold_search(grid(), rows[:, None], rows)):
            np.testing.assert_array_equal(search.cv_results_['mean_test_score'], [0., 1.])
            assert search.best_params_ == {'constant': 1}
        assert len(opaque_executor) == 2


@pytest.mark.parametrize('opaque_executor', ['class', 'factory'], indirect=True)
def test_public_splitters_on_unrecognized_transport(tmp_path, opaque_executor):
    rows = np.arange(24)
    X, y = rows[:, None], (rows % 3 == 1).astype(int)
    splitters = (KFold(2), StratifiedKFold(2, shuffle=True, random_state=13),
                 RepeatedStratifiedKFold(n_splits=2, n_repeats=2, random_state=13),
                 TimeSeriesSplit(n_splits=2), GroupKFold(2), PredefinedSplit(rows % 2))
    def grid(cv):
        return GridSearchCV(DummyRegressor(strategy='constant'), {'constant': [0, 1]}, cv=cv,
                            n_jobs=2, scoring='neg_mean_absolute_error', error_score='raise')

    with parallel_config(backend='loky', inner_max_num_threads=1):
        for splitter in splitters:
            params = {'groups': rows // 4} if type(splitter) is GroupKFold else {}
            stock = grid(splitter).fit(X, y, **params)
            trial = fit_shared_fold_search(grid(splitter), X, y, **params)
            for key in stock.cv_results_:
                if key.endswith('_test_score'):
                    np.testing.assert_array_equal(trial.cv_results_[key], stock.cv_results_[key])
            assert trial.best_params_ == stock.best_params_ and trial.shared_fold_info['completed']
            np.testing.assert_array_equal(trial.predict(X), stock.predict(X))
        assert len(opaque_executor) == 2 * len(splitters)

        path = tmp_path / 'test-fold.npy'
        np.save(path, rows % 2)
        private = np.load(path, mmap_mode='c')
        try:
            private[:] = 1 - rows % 2
            for splitter in (KFold(2), PredefinedSplit(rows % 2)):
                # A scorer that captures its search could see this stored
                # mapping even when split() returns fresh numeric arrays.
                splitter.record = private
                trial = grid(splitter)
                with pytest.raises(ValueError, match='n_jobs=1'):
                    fit_shared_fold_search(trial, X, y)
                assert not trial.shared_fold_info['completed'] and not hasattr(trial, 'best_estimator_')
                assert len(opaque_executor) == 2 * len(splitters)
        finally:
            private._mmap.close()


@pytest.mark.parametrize('opaque_executor', ['class', 'factory', 'moved-loky-accessor'], indirect=True)
def test_generated_splitter_routes_alias_and_checks_ordinary_state(tmp_path, monkeypatch, opaque_executor):
    from joblib.externals.loky.backend import reduction
    from sklearn.utils.metadata_routing import MetadataRequest

    rows = np.arange(18)
    X, y, sites = rows[:, None], (rows % 3 == 1).astype(int), rows // 3
    path = tmp_path / 'site-order.npy'
    np.save(path, sites)
    readonly = np.load(path, mmap_mode='r')
    private = np.load(path, mmap_mode='c')

    class Config:
        __slots__ = ('order', 'parent')

    class Custom(Config):
        def __getstate__(self):
            return self.order

    def grid(case, jobs):
        cv = GroupKFold(3).set_split_request(groups='site')
        request = next(value for value in vars(cv).values() if isinstance(value, MetadataRequest))
        cv.config = Custom() if case == 'custom-state' else Config()
        cv.config.order = private if case == 'private-slot' else readonly
        cv.config.parent = cv
        if case == 'private-request':
            request.split.extra = private

        def score(estimator, X, y):
            # Read the same config from a worker reached through the scorer.
            return -abs(estimator.constant - int(np.array_equal(cv.config.order, sites)))

        return GridSearchCV(DummyRegressor(strategy='constant'), {'constant': [0, 1]}, cv=cv,
                            scoring=score, n_jobs=jobs, error_score='raise')

    try:
        with config_context(enable_metadata_routing=True):
            for case in ('safe', 'private-slot', 'private-request', 'private-class-data', 'custom-state',
                         'copyreg', 'loky', 'forward', 'request-reducer'):
                with monkeypatch.context() as local:
                    options = {}
                    def custom(value):
                        return value.__reduce_ex__(4)
                    if case == 'private-class-data':
                        local.setattr(Config, 'seed', private, raising=False)
                    elif case == 'copyreg':
                        local.setitem(copyreg.dispatch_table, Config, custom)
                    elif case == 'request-reducer':
                        local.setitem(copyreg.dispatch_table, MetadataRequest, custom)
                    elif case == 'loky':
                        local.setitem(reduction._dispatch_table, Config, custom)
                    elif case == 'forward':
                        options['forward_reducers'] = {Config: custom}
                    trial = grid(case, 2)
                    with parallel_config(backend='loky', inner_max_num_threads=1, **options):
                        if case == 'safe':
                            stock = grid(case, 2).fit(X, y, site=sites)
                            fit_shared_fold_search(trial, X, y, site=sites)
                            for name in stock.cv_results_:
                                if name.endswith('_test_score'):
                                    np.testing.assert_array_equal(trial.cv_results_[name], stock.cv_results_[name])
                            assert trial.best_params_ == stock.best_params_ == {'constant': 1}
                            np.testing.assert_array_equal(trial.predict(X), stock.predict(X))
                        else:
                            with pytest.raises(ValueError, match='stored records.*n_jobs=1'):
                                fit_shared_fold_search(trial, X, y, site=sites)
                            assert not trial.shared_fold_info['completed']
                            assert {'best_params_', 'best_estimator_', 'cv_results_'}.isdisjoint(vars(trial))
                    assert len(opaque_executor) == 2  # Only the two positive controls submitted jobs.
    finally:
        private._mmap.close()
        readonly._mmap.close()


@pytest.mark.skipif(not hasattr(GridSearchCV, 'set_callbacks'), reason='sklearn callback API')
def test_live_unrecognized_executor_declines_callback_worker_selection(opaque_executor):
    from sklearn.callback import FitCallback

    rows = np.arange(8)
    configured = []

    class SelectWorkers(FitCallback):
        def setup(self, estimator, context):
            estimator.n_jobs = 2
            configured.append(estimator)

        def teardown(self, estimator, context):
            pass

        def on_fit_task_begin(self, estimator, context, **kwargs):
            pass

        def on_fit_task_end(self, estimator, context, **kwargs):
            pass

    search = GridSearchCV(DummyRegressor(), {}, cv=2, n_jobs=1, error_score='raise')
    search.set_callbacks(SelectWorkers())
    with parallel_config(backend='loky', inner_max_num_threads=1):
        with pytest.raises(ValueError, match='executor.*n_jobs=1'):
            fit_shared_fold_search(search, rows[:, None], rows)
    assert configured == [search] and not opaque_executor
    assert not search.shared_fold_info['completed'] and not hasattr(search, 'best_estimator_')


@pytest.mark.parametrize('protocol', ['no-start-call', 'submit-descriptor'])
def test_backend_hook_drift_with_owning_and_mapped_folds(tmp_path, monkeypatch, protocol):
    from joblib.parallel import LokyBackend

    if protocol == 'no-start-call':
        # Parallel itself calls this optional lifecycle hook only if present.
        for owner in LokyBackend.__mro__:
            if 'start_call' in vars(owner):
                monkeypatch.delattr(owner, 'start_call')
    else:
        # Public execution still submits to the real pool, but the adapter
        # cannot determine the backend's submission policy statically.
        submit = LokyBackend.submit
        monkeypatch.setattr(LokyBackend, 'submit', property(lambda backend: submit.__get__(backend)))

    rows = np.arange(12)
    X, y = rows[:, None], rows % 2
    even, odd = rows[::2].copy(), rows[1::2].copy()
    path = tmp_path / 'validation.npy'
    np.save(path, even)
    mapped = np.load(path, mmap_mode='c')
    mapped[:] = odd
    owning = [(even, odd), (even[:4], odd)]

    def grid(folds):
        return GridSearchCV(DummyRegressor(strategy='constant'), {'constant': [0, 1]}, cv=folds,
                            n_jobs=2, scoring='neg_mean_absolute_error', error_score='raise')

    try:
        with parallel_config(backend='loky', inner_max_num_threads=1):
            stock = grid(iter(owning)).fit(X, y)
            np.testing.assert_array_equal(stock.cv_results_['mean_test_score'], [-1., 0.])
            for folds in (owning, iter(owning), [(even, mapped), (even[:4], mapped)]):
                search = grid(folds)
                if protocol == 'submit-descriptor' and folds is not owning:
                    with pytest.raises(ValueError, match='owning numeric fold arrays.*n_jobs=1'):
                        fit_shared_fold_search(search, X, y)
                    assert not search.shared_fold_info['completed'] and not hasattr(search, 'best_estimator_')
                    continue
                assert fit_shared_fold_search(search, X, y) is search
                for field in ('split0_test_score', 'split1_test_score', 'mean_test_score', 'rank_test_score'):
                    np.testing.assert_array_equal(search.cv_results_[field], stock.cv_results_[field])
                assert search.best_params_ == stock.best_params_ == {'constant': 1}
                assert search.shared_fold_info['completed'] and search.cv is folds
                np.testing.assert_array_equal(search.predict(X), stock.predict(X))
        np.testing.assert_array_equal(np.load(path), even)
    finally:
        mapped._mmap.close()


class _ReadFold:
    def __init__(self, cv, jobs):
        self.cv = cv
        self.parent = os.getpid()
        self.process = jobs > 1

    def __call__(self, estimator, X, y):
        assert (self.parent != os.getpid()) == self.process
        return -abs(estimator.constant - self.cv[0][1][0])


def _fold_grid(cv, jobs):
    return GridSearchCV(DummyRegressor(strategy='constant'), {'constant': [0, 1]},
                        cv=cv, n_jobs=jobs, scoring=_ReadFold(cv, jobs), refit=True,
                        error_score='raise')


@pytest.mark.parametrize('backend,provider,names', [
    ('loky', 'joblib.pool', ('CustomizablePicklingQueue', 'MemmappingPool', 'CustomizablePickler')),
    ('multiprocessing', 'joblib.externals.loky.backend.reduction',
     ('get_loky_pickler', 'get_loky_pickler_name', '_dispatch_table')),
])
def test_mapped_folds_need_only_the_selected_transport(tmp_path, monkeypatch, backend, provider, names):
    rows = np.arange(12)
    even, odd = rows[::2].copy(), rows[1::2].copy()
    path = tmp_path / 'test.npy'
    np.save(path, even)
    private = np.load(path, mmap_mode='c')
    options = {'inner_max_num_threads': 1} if backend == 'loky' else {}
    try:
        private[:] = odd
        folds = [(even, private), (odd, even)]
        for name in names:
            monkeypatch.delattr(sys.modules[provider], name, raising=False)
        with parallel_config(backend=backend, **options):
            stock = _fold_grid([(even, odd), (odd, even)], 2).fit(rows[:, None], rows)
            trial = fit_shared_fold_search(_fold_grid(folds, 2), rows[:, None], rows)
        for field in ('split0_test_score', 'split1_test_score', 'mean_test_score', 'rank_test_score'):
            np.testing.assert_array_equal(trial.cv_results_[field], stock.cv_results_[field])
        assert trial.shared_fold_info['completed'] and trial.best_params_ == stock.best_params_ == {'constant': 1}
        np.testing.assert_array_equal(trial.predict(rows[:, None]), stock.predict(rows[:, None]))
        np.testing.assert_array_equal(np.load(path), even)
    finally:
        private._mmap.close()


class _RecordRefit:
    def __call__(self, results):
        self.selected = int(np.argmax(results['mean_test_score']))
        return self.selected


@pytest.mark.parametrize('count', ['unchanged', 'removed', 'new-signature', 'stale'])
def test_bypassed_dispatch_cannot_publish_an_unprepared_scorer_result(tmp_path, monkeypatch, count):
    owner = sys.modules[GridSearchCV.__module__]
    stock = owner.Parallel
    executors = []

    class DelegatingParallel(stock):
        def __call__(self, tasks):
            executors.append(self)
            return stock(n_jobs=self.n_jobs)(tasks)

    if count == 'removed':
        DelegatingParallel._effective_n_jobs = None
    elif count == 'new-signature':
        DelegatingParallel._effective_n_jobs = lambda self, policy: 2
    elif count == 'stale':
        DelegatingParallel._effective_n_jobs = lambda self: 1

    rows = np.arange(8)
    path = tmp_path / 'indices.npy'
    np.save(path, np.zeros(4, dtype=int))
    indices = np.load(path, mmap_mode='c')
    indices[:] = 1
    folds = [(rows[::2], indices), (rows[1::2], rows[::2])]

    expected = _fold_grid(folds, 1).fit(rows[:, None], rows)
    assert expected.best_params_ == {'constant': 1}
    with parallel_config(backend='loky', inner_max_num_threads=1):
        native = fit_shared_fold_search(_fold_grid(folds, 2), rows[:, None], rows)
        np.testing.assert_array_equal(native.cv_results_['mean_test_score'],
                                      expected.cv_results_['mean_test_score'])
        monkeypatch.setattr(owner, 'Parallel', DelegatingParallel)
        search = _fold_grid(folds, 2)
        with pytest.raises(ValueError, match='verify every worker result'):
            fit_shared_fold_search(search, rows[:, None], rows)
        assert len(executors) == 1 and '_dispatch' not in vars(executors[0])
        assert not search.shared_fold_info['completed']
        assert {'cv_results_', 'best_params_', 'best_estimator_', '__getstate__'}.isdisjoint(vars(search))

        owned = [(a.copy(), np.array(b)) for a, b in folds]
        search.set_params(cv=owned, scoring=_ReadFold(owned, 2))
        fit_shared_fold_search(search, rows[:, None], rows)
    assert search.shared_fold_info['completed'] and search.best_params_ == expected.best_params_
    np.testing.assert_array_equal(search.cv_results_['mean_test_score'], expected.cv_results_['mean_test_score'])


def _relocate_queue_reducers(monkeypatch, backend, layout):
    from joblib.externals.loky.process_executor import _SafeQueue
    from joblib.pool import CustomizablePicklingQueue

    queue_type = _SafeQueue if backend == 'loky' else CustomizablePicklingQueue
    moved = []

    def store(queue, table):
        state = vars(queue)
        # Let monkeypatch restore the original field even on a reused loky pool.
        state['_reducers'] = table
        if layout == 'shadow':
            monkeypatch.setitem(state, '_reducers', table.copy())
        else:
            monkeypatch.delitem(state, '_reducers')
        monkeypatch.setitem(state, '_transport_reducers', table)
        moved.append(queue)

    def read(queue):
        state = vars(queue)
        return state['_transport_reducers'] if '_transport_reducers' in state else state['_reducers']

    field = property(read, store)
    if layout == 'feeder':
        original = queue_type._start_thread

        def start(queue):
            # The first batch has been submitted, but the feeder has not yet
            # constructed its pickler. Only one batch is needed to publish a score.
            table = queue._reducers
            monkeypatch.setattr(queue_type, '_reducers', field, raising=False)
            store(queue, table)
            return original(queue)

        monkeypatch.setattr(queue_type, '_start_thread', start)
    else:
        monkeypatch.setattr(queue_type, '_reducers', field, raising=False)
    return moved


def _wrap_default_array_reducers(monkeypatch):
    from joblib import executor

    factory = executor.get_memmapping_reducers
    def wrap_defaults(*args, **kwargs):
        forward, backward = factory(*args, **kwargs)
        for kind in (np.ndarray, np.memmap):
            original = forward[kind]
            forward[kind] = lambda value, original=original: original(value)
        return forward, backward

    monkeypatch.setattr(executor, 'get_memmapping_reducers', wrap_defaults)


class Pickler(CloudPickler):
    """Importable stand-in for a future loky default, including in workers."""


def _replace_loky_frontend(monkeypatch):
    from joblib.parallel import BACKENDS, LokyBackend

    class ProcessBackend:
        def __init__(self, **options):
            object.__setattr__(self, 'executor', LokyBackend(**options))

        def __getattr__(self, name):
            return getattr(self.executor, name)

        def __setattr__(self, name, value):
            setattr(self.executor, name, value)

    monkeypatch.setitem(BACKENDS, 'loky', ProcessBackend)


@pytest.mark.parametrize('backend,layout', [
    ('loky', 'relocated'), ('multiprocessing', 'shadow'), ('loky', 'feeder'), ('loky', 'pickler-name'),
    ('loky', 'empty-reducers'), ('loky', 'unrelated-reducer'), ('loky', 'default-pickler'),
    ('loky', 'process-frontend'),
])
def test_changed_transport_refuses_private_scorer_fold_before_refit(tmp_path, monkeypatch, request, backend, layout):
    rows = np.arange(8)
    X = rows[:, None]
    path = tmp_path / 'held-out.npy'
    np.save(path, rows[::2])
    held_out = np.load(path, mmap_mode='c')
    held_out[:] = rows[1::2]
    folds = [(rows[::2], held_out), (rows[1::2], rows[::2])]
    owned = [(np.array(a), np.array(b)) for a, b in folds]
    options = {'inner_max_num_threads': 1} if backend == 'loky' else {}

    def check_result(search):
        for key in ('split0_test_score', 'split1_test_score', 'mean_test_score'):
            np.testing.assert_array_equal(search.cv_results_[key], [-1., 0.])
        assert search.best_params_ == {'constant': 1}
        np.testing.assert_array_equal(search.predict(X), np.ones(len(rows)))

    with parallel_config(backend=backend, **options):
        check_result(_fold_grid(folds, 1).fit(X, rows))
        check_result(fit_shared_fold_search(_fold_grid(folds, 2), X, rows))

    # joblib adds its default array reducers even to a caller-supplied dict.
    # Supplying the dictionary is independent of choosing an array reducer.
    wrapped_defaults = layout in ('empty-reducers', 'unrelated-reducer')
    if wrapped_defaults:
        options['forward_reducers'] = ({} if layout == 'empty-reducers'
                                       else {frozenset: frozenset.__reduce__})
        _wrap_default_array_reducers(monkeypatch)
    if layout == 'process-frontend':
        _replace_loky_frontend(monkeypatch)
    # A different size threshold makes loky construct a fresh queue.
    with parallel_config(backend=backend, max_nbytes=None, **options):
        if layout in ('pickler-name', 'default-pickler'):
            from joblib.externals.loky.backend import reduction

            if layout == 'pickler-name':
                monkeypatch.setattr(reduction, 'get_loky_pickler_name', lambda: 'joblib_cloudpickle')
            else:
                original = reduction.get_loky_pickler_name()
                request.addfinalizer(lambda: reduction.set_loky_pickler(original))
                monkeypatch.delenv('LOKY_PICKLER', raising=False)
                monkeypatch.setattr(reduction, 'DEFAULT_ENV', __name__)
                monkeypatch.setattr(reduction, 'ENV_LOKY_PICKLER', __name__)
                reduction.set_loky_pickler()
        elif layout in ('relocated', 'shadow', 'feeder'):
            moved = _relocate_queue_reducers(monkeypatch, backend, layout)
        check_result(fit_shared_fold_search(_fold_grid(folds, 1), X, rows))
        search = _fold_grid(folds, 2)
        refit = _RecordRefit()
        search.set_params(refit=refit)
        if layout == 'feeder':
            search.set_params(cv=iter(folds[:1]), param_grid={'constant': [1]}, pre_dispatch=1)
        original_cv = search.cv
        with pytest.raises(PicklingError) as refusal:
            fit_shared_fold_search(search, X, rows)
        diagnostic = f'{refusal.value} {refusal.value.__cause__}'
        assert 'owning indices' in diagnostic and 'n_jobs=1' in diagnostic
        if layout in ('relocated', 'shadow', 'feeder'):
            assert moved
        assert search.cv is original_cv and not search.shared_fold_info['completed']
        assert not hasattr(refit, 'selected')
        assert {'__getstate__', 'cv_results_', 'best_params_', 'best_estimator_'}.isdisjoint(vars(search))

        search.set_params(cv=owned, scoring=_ReadFold(owned, 2), param_grid={'constant': [0, 1]})
        check_result(fit_shared_fold_search(search, X, rows))
        assert search.shared_fold_info['completed'] and refit.selected == 1
    np.testing.assert_array_equal(held_out, rows[1::2])
    np.testing.assert_array_equal(np.load(path), rows[::2])


@pytest.mark.parametrize('method', ['effective_n_jobs', 'submit'])
def test_cached_native_backend_method_preserves_scorer_fold(tmp_path, monkeypatch, method):
    from joblib.parallel import LokyBackend

    configure = LokyBackend.configure
    def cache_method(backend, *args, **kwargs):
        active = configure(backend, *args, **kwargs)
        setattr(backend, method, getattr(backend, method))
        return active

    monkeypatch.setattr(LokyBackend, 'configure', cache_method)
    rows = np.arange(8)
    path = tmp_path / 'rows.npy'
    np.save(path, rows[::2])
    held_out = np.load(path, mmap_mode='c')
    held_out[:] = rows[1::2]
    folds = [(rows[::2], held_out), (rows[1::2], rows[::2])]
    with parallel_config(backend='loky', inner_max_num_threads=1):
        search = fit_shared_fold_search(_fold_grid(folds, 2), rows[:, None], rows)
    assert search.shared_fold_info['completed'] and search.best_params_ == {'constant': 1}
    for score in ('split0_test_score', 'split1_test_score', 'mean_test_score'):
        np.testing.assert_array_equal(search.cv_results_[score], [-1., 0.])
    np.testing.assert_array_equal(search.predict(rows[:, None]), np.ones(len(rows)))
    np.testing.assert_array_equal(np.load(path), rows[::2])


def _restore_values(payload, dtype, shape):
    return np.frombuffer(payload, dtype=dtype).reshape(shape)


@pytest.mark.parametrize('recipe', ['list', 'readonly-bytes', 'numpy', 'newobj'])
def test_explicit_by_value_array_reducer_keeps_private_scorer_input(tmp_path, monkeypatch, recipe):
    rows = np.arange(8)
    path = tmp_path / 'held-out.npy'
    np.save(path, rows[::2])
    held_out = np.load(path, mmap_mode='c')
    if recipe in ('readonly-bytes', 'newobj'):
        held_out = np.asarray(held_out)
    held_out[:] = rows[1::2]
    folds = [(rows[::2], held_out), (rows[1::2], rows[::2])]
    reducers = {}
    seen = []

    def select_reducer(search, evaluate, **kwargs):
        original = reducers[type(held_out)]

        def by_value(value):
            if value is held_out:
                items = value.tolist()
                seen.append(items)
                if recipe == 'readonly-bytes':
                    return _restore_values, (value.tobytes(), value.dtype, value.shape)
                if recipe == 'numpy':
                    return np.asarray(value).copy().__reduce_ex__(4)
                if recipe == 'newobj':
                    state = value.copy().__reduce_ex__(4)[2]
                    return copyreg.__newobj__, (np.ndarray, value.shape, value.dtype), state
                return np.array, (items,)
            return original(value)

        reducers[type(held_out)] = by_value
        evaluate(ParameterGrid(search.param_grid))

    monkeypatch.setattr(GridSearchCV, '_run_search', select_reducer)
    search = _fold_grid(folds, 2)
    if recipe == 'readonly-bytes':
        def read_only_fold(estimator, X, y):
            return -abs(estimator.constant - int(held_out[0] == 1 and not held_out.flags.writeable))

        search.set_params(scoring=read_only_fold)
    with parallel_config(backend='loky', forward_reducers=reducers, inner_max_num_threads=1):
        fit_shared_fold_search(search, rows[:, None], rows)
    assert rows[1::2].tolist() in seen
    assert search.shared_fold_info['completed'] and search.best_params_ == {'constant': 1}
    np.testing.assert_array_equal(search.cv_results_['mean_test_score'], [-1., 0.])
    np.testing.assert_array_equal(search.predict(rows[:, None]), np.ones(len(rows)))
    np.testing.assert_array_equal(np.load(path), rows[::2])


@pytest.mark.parametrize('form,capture_first', [('tuples', 'array'), ('tuples', 'search'),
                                               ('pairs', 'search'), ('stack', 'array')])
def test_by_value_default_keeps_shared_search_index_or_refuses_before_refit(tmp_path, monkeypatch, form, capture_first):
    from joblib import executor

    rows = np.arange(8)
    path = tmp_path / 'held-out.npy'
    values = np.array([[rows[::2], rows[1::2]], [rows[1::2], rows[::2]]])
    np.save(path, 7 - values)
    mapped = np.load(path, mmap_mode='c')
    mapped[:] = values

    def as_folds(array):
        if form == 'stack':
            return array
        if form == 'pairs':
            return list(array)
        train, test = array[0]
        return [(train, test), (test, train)]

    def referenced_array(cv):
        if form == 'stack':
            return cv
        return cv[0] if form == 'pairs' else cv[0][1]

    def search_with_shared_index(cv, jobs):
        search = _fold_grid(cv, jobs)
        index = referenced_array(cv)
        references = ({'array': index, 'search': search} if capture_first == 'array'
                      else {'search': search, 'array': index})

        def score(estimator, X, y):
            index = references['array']
            cv = references['search'].cv
            matches = index is referenced_array(cv) and cv[0][1][0] == 1
            return -abs(estimator.constant - int(matches))

        search.set_params(scoring=score, refit=_RecordRefit())
        return search

    def check(search):
        for key in ('split0_test_score', 'split1_test_score', 'mean_test_score'):
            np.testing.assert_array_equal(search.cv_results_[key], [-1., 0.])
        assert search.refit.selected == 1 and search.best_params_ == {'constant': 1}
        np.testing.assert_array_equal(search.predict(rows[:, None]), np.ones(len(rows)))

    X = rows[:, None]
    folds = as_folds(mapped)
    with parallel_config(backend='loky', inner_max_num_threads=1):
        check(fit_shared_fold_search(search_with_shared_index(folds, 1), X, rows))
        check(fit_shared_fold_search(search_with_shared_index(folds, 2), X, rows))

    stock = executor.get_memmapping_reducers

    def upgraded(*args, **kwargs):
        forward, backward = stock(*args, **kwargs)
        forward[np.memmap] = lambda value: (np.array, (value.tolist(), value.dtype))
        return forward, backward

    monkeypatch.setattr(executor, 'get_memmapping_reducers', upgraded)
    # Give the simulated upgrade its own reducer table. A reusable worker
    # pool must not carry that test-only array policy into the next fit.
    with parallel_config(backend='loky', inner_max_num_threads=1, max_nbytes=None, forward_reducers={}):
        private = search_with_shared_index(folds, 2)
        try:
            fit_shared_fold_search(private, X, rows)
        except PicklingError as error:
            diagnostic = f'{error} {error.__cause__}'
            assert 'owning indices' in diagnostic and 'n_jobs=1' in diagnostic
            assert not private.shared_fold_info['completed'] and not hasattr(private.refit, 'selected')
            assert {'best_params_', 'cv_results_', 'best_estimator_'}.isdisjoint(vars(private))
        else:
            check(private)
        owned = as_folds(values.copy())
        check(fit_shared_fold_search(search_with_shared_index(owned, 2), X, rows))
    np.testing.assert_array_equal(np.load(path), 7 - values)


def test_late_reducer_of_prepared_index_keeps_alias_or_refuses_before_refit(tmp_path, monkeypatch):
    from joblib.externals.loky.backend.reduction import get_loky_pickler

    rows = np.arange(8)
    path = tmp_path / 'rows.npy'
    np.save(path, rows[::2])
    raw = np.load(path, mmap_mode='c')
    raw[:] = rows[1::2]
    folds = [(rows[::2], raw), (rows[1::2], rows[::2])]
    grid = _fold_grid(folds, 2)

    def score(estimator, X, y):
        return -abs(estimator.constant - int(grid.cv[0][1] is raw and raw[0] == 1))

    grid.set_params(scoring=score)
    pickler = get_loky_pickler()
    native = pickler.reducer_override
    visits = []

    def after_search(self, value):
        if value is grid:
            self.entered_search = True
        elif (getattr(self, 'entered_search', False) and type(value) is np.ndarray
              and value.flags.owndata and value.shape == (4,) and np.array_equal(value, rows[1::2])):
            visits.append(value.tolist())
            return np.array, (value.tolist(), value.dtype)
        return native(self, value)

    monkeypatch.setattr(pickler, 'reducer_override', after_search)
    with parallel_config(backend='loky', inner_max_num_threads=1, max_nbytes=None):
        try:
            fit_shared_fold_search(grid, rows[:, None], rows)
        except PicklingError as error:
            diagnostic = f'{error} {error.__cause__}'
            assert 'owning indices' in diagnostic and 'n_jobs=1' in diagnostic
            assert not grid.shared_fold_info['completed']
            assert {'best_index_', 'best_params_', 'cv_results_', 'best_estimator_'}.isdisjoint(vars(grid))
        else:
            for field in ('split0_test_score', 'split1_test_score', 'mean_test_score'):
                np.testing.assert_array_equal(grid.cv_results_[field], [-1., 0.])
            assert grid.best_params_ == {'constant': 1}
            np.testing.assert_array_equal(grid.predict(rows[:, None]), np.ones(len(rows)))
    assert visits
    np.testing.assert_array_equal(np.load(path), rows[::2])


@pytest.mark.parametrize('source', ['iterate-batch', 'buffered-jobs'])
def test_rebatched_process_results_are_checked_before_refit(tmp_path, monkeypatch, source):
    from joblib.parallel import BatchedCalls

    rows = np.arange(8)
    X = rows[:, None]
    path = tmp_path / 'held-out.npy'
    np.save(path, rows[::2])
    private = np.load(path, mmap_mode='c')
    private[:] = rows[1::2]
    folds = [(rows[::2], private), (rows[1::2], rows[::2])]
    owned = [(a.copy(), np.array(b)) for a, b in folds]
    owner = sys.modules[GridSearchCV.__module__]
    stock = owner.Parallel
    seen = []

    class RebatchingParallel(stock):
        def __call__(self, tasks):
            self.buffered = deque()

            def remember():
                for job in tasks:
                    self.buffered.append(job)
                    yield job

            return super().__call__(remember() if source == 'buffered-jobs' else tasks)

        def _dispatch(self, batch):
            seen.append(len(batch))
            items = (list(batch) if source == 'iterate-batch'
                     else [self.buffered.popleft() for _ in range(len(batch))])
            outgoing = BatchedCalls(items, self._backend.get_nested_backend(),
                                    self._reducer_callback, self._pickle_cache)
            return super()._dispatch(outgoing)

    def check(search):
        for key in ('split0_test_score', 'split1_test_score', 'mean_test_score'):
            np.testing.assert_array_equal(search.cv_results_[key], [-1., 0.])
        assert search.best_params_ == {'constant': 1}
        np.testing.assert_array_equal(search.predict(X), np.ones(len(rows)))

    with parallel_config(backend='loky', inner_max_num_threads=1, max_nbytes=None):
        check(_fold_grid(folds, 1).fit(X, rows))
        check(fit_shared_fold_search(_fold_grid(folds, 2), X, rows))
        monkeypatch.setattr(BatchedCalls, '__getitem__', lambda batch, index: batch.items[index], raising=False)
        monkeypatch.setattr(owner, 'Parallel', RebatchingParallel)
        check(fit_shared_fold_search(_fold_grid(owned, 2), X, rows))
        assert sum(seen) == 4
        seen.clear()
        refit = _RecordRefit()
        search = _fold_grid(folds, 2).set_params(refit=refit)
        with pytest.raises(ValueError, match='verify every worker result.*n_jobs=1'):
            fit_shared_fold_search(search, X, rows)
        assert seen and not hasattr(refit, 'selected')
        assert search.cv is folds and not search.shared_fold_info['completed']
        assert {'cv_results_', 'best_index_', 'best_params_', 'best_estimator_', '__getstate__'}.isdisjoint(vars(search))
        search.set_params(cv=owned, scoring=_ReadFold(owned, 2))
        check(fit_shared_fold_search(search, X, rows))
        assert refit.selected == 1 and search.shared_fold_info['completed']
    np.testing.assert_array_equal(private, rows[1::2])
    np.testing.assert_array_equal(np.load(path), rows[::2])
