"""Public search execution with joblib policies that own their calls."""

from os import getpid
from inspect import unwrap
from threading import Barrier, Lock, get_ident

import numpy as np
import pytest
from joblib import parallel, parallel_config, register_parallel_backend
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold

from dwd.kern_md import KernMD
from dwd.model_selection import fit_shared_fold_search


@pytest.mark.parametrize('pandas_target', [False, True])
def test_fold_metadata_at_backend_submission(tmp_path, pandas_target):
    from sklearn.model_selection import _validation

    class Observe(parallel.LokyBackend):
        def submit(self, batch, callback=None):
            for function, args, kwargs in batch.items:
                assert function.__name__ == _validation._fit_and_score.__name__
                assert function.__qualname__ == _validation._fit_and_score.__qualname__
                assert function.__module__ == _validation._fit_and_score.__module__
                assert unwrap(function) is unwrap(_validation._fit_and_score)
                if not pandas_target:
                    assert function.function is _validation._fit_and_score
                assert len(args) == 3 and 'train' in kwargs and 'test' in kwargs
                assert kwargs['scorer'] is score
                self.jobs += 1
            return super().submit(batch, callback=callback)

    def score(estimator, X, y):
        return float(np.mean(y))

    rows = np.arange(12)
    path = tmp_path / 'indices.npy'
    np.save(path, rows[::2])
    held = np.load(path, mmap_mode='c')
    try:
        held[:] = rows[1::2]
        y = pytest.importorskip('pandas').Series(rows) if pandas_target else rows
        grid = GridSearchCV(DummyRegressor(), {}, cv=[(rows[::2], held), (held, rows[::2])],
                            n_jobs=2, scoring=score, error_score='raise')
        backend = Observe()
        backend.jobs = 0
        with parallel_config(backend=backend, inner_max_num_threads=1):
            fit_shared_fold_search(grid, rows[:, None], y)
        assert backend.jobs == 2 and grid.best_score_ == 5.5
    finally:
        held._mmap.close()


class _ChangingLoky(parallel.LokyBackend):
    def __init__(self, configured, dispatched):
        super().__init__()
        self.configured = configured
        self.dispatched = dispatched
        self.requests = []
        self.ready = False

    def configure(self, *args, **kwargs):
        self.ready = False
        super().configure(*args, **kwargs)
        self.ready = True
        return self.configured

    def effective_n_jobs(self, n_jobs):
        self.requests.append(n_jobs)
        return self.dispatched if self.ready else 2


@pytest.mark.parametrize('second', ['sequential', 'error'])
def test_search_uses_actual_default_backend_once(monkeypatch, second):
    monkeypatch.setattr(parallel, 'BACKENDS', parallel.BACKENDS.copy())
    monkeypatch.setattr(parallel, 'DEFAULT_BACKEND', parallel.DEFAULT_BACKEND)
    X = np.arange(48.).reshape(-1, 2)
    y = np.arange(len(X)) % 2
    folds = list(StratifiedKFold(3).split(X, y))
    caller = get_ident()

    for fit in (GridSearchCV.fit, fit_shared_fold_search):
        activations, threads = [], []
        first_wave = Barrier(2, timeout=10)
        lock = Lock()

        def factory(**kwargs):
            activations.append(None)
            if len(activations) == 1:
                return parallel.ThreadingBackend(**kwargs)
            if second == 'error':
                raise RuntimeError('Only one backend activation is available.')
            return parallel.SequentialBackend(**kwargs)

        def scorer(estimator, X, y):
            worker = get_ident()
            with lock:
                threads.append(worker)
                wait = len(threads) <= 2 and worker != caller
            if wait:
                first_wave.wait()
            return float(worker != caller)

        register_parallel_backend('test-search-factory', factory, make_default=True)
        search = GridSearchCV(KernMD(kernel_kws={'n_jobs': 1}), {}, n_jobs=2, cv=folds,
                              scoring=scorer, error_score='raise')
        fit(search, X, y)
        assert len(activations) == 1 and len(threads) == 3 and len(set(threads)) == 2
        assert search.best_score_ == 1.


@pytest.mark.parametrize('jobs', [1, 2])
def test_search_preserves_backend_count_descriptor_calls(jobs):
    class CountedBackend(parallel.ThreadingBackend):
        @property
        def effective_n_jobs(self):
            self.lookups.append('lookup')
            return super().effective_n_jobs

    rows = np.arange(16)
    outcomes = []
    for fit in (GridSearchCV.fit, fit_shared_fold_search):
        backend = CountedBackend()
        backend.lookups = []
        search = GridSearchCV(DummyClassifier(), {}, cv=2, n_jobs=jobs, error_score='raise')
        with parallel_config(backend=backend):
            fit(search, rows[:, None], rows % 2)
        outcomes.append((backend.lookups, search.best_score_))
    assert outcomes[0][0] and outcomes[0] == outcomes[1]


@pytest.mark.parametrize('carrier', ['features', 'targets', 'fit-parameter'])
def test_registered_process_factory_preserves_private_numpy_values(tmp_path, monkeypatch, carrier):
    monkeypatch.setattr(parallel, 'BACKENDS', parallel.BACKENDS.copy())
    monkeypatch.setattr(parallel, 'DEFAULT_BACKEND', parallel.DEFAULT_BACKEND)
    calls = []

    def factory(**kwargs):
        calls.append(None)
        return parallel.LokyBackend(**kwargs)

    class SignalRegressor(DummyRegressor):
        def fit(self, X, y, signal):
            self.signal_ = np.mean(signal)
            return super().fit(X, y)

    caller = getpid()
    def score(estimator, X, y):
        assert getpid() != caller
        observed = X[:, 0] if carrier == 'features' else y if carrier == 'targets' else estimator.signal_
        return -float(np.mean(np.abs(estimator.predict(X) - observed)))

    path = tmp_path / 'signal.npy'
    np.save(path, np.zeros(12))
    private = np.load(path, mmap_mode='c')
    try:
        private[:] = 1.
        X = private[:, None] if carrier == 'features' else np.ones((12, 1))
        y = private if carrier == 'targets' else np.ones(12)
        signal = private if carrier == 'fit-parameter' else np.ones(12)
        register_parallel_backend('test-search-process', factory, make_default=True)
        grid = GridSearchCV(SignalRegressor(strategy='constant'), {'constant': [0., 1.]}, cv=2,
                            n_jobs=2, scoring=score, error_score='raise')
        fit_shared_fold_search(grid, X, y, signal=signal)
        assert calls == [None]
        np.testing.assert_array_equal(grid.cv_results_['mean_test_score'], [-1., 0.])
        np.testing.assert_array_equal(np.load(path), np.zeros(12))
    finally:
        private._mmap.close()


@pytest.mark.parametrize('configured,dispatched', [(1, 2), (2, 1)])
def test_process_transport_follows_submission_with_changing_count(tmp_path, configured, dispatched):
    class UpdateBeforeSubmission(KFold):
        def split(self, X, y=None, groups=None):
            X[:] = 100.
            return super().split(X, y, groups)

    caller = getpid()
    def score(estimator, X, y):
        assert (getpid() != caller) == (dispatched == 2)
        return float(np.mean(X[:, 0]))

    path = tmp_path / 'features.npy'
    np.save(path, np.zeros((12, 1)))
    X = np.load(path, mmap_mode='c')
    try:
        X[:] = 33.
        calls = []
        for fit in (GridSearchCV.fit, fit_shared_fold_search):
            backend = _ChangingLoky(configured, dispatched)
            grid = GridSearchCV(DummyRegressor(), {}, cv=UpdateBeforeSubmission(2), n_jobs=2,
                                scoring=score, error_score='raise')
            with parallel_config(backend=backend, inner_max_num_threads=1):
                fit(grid, X.copy() if fit is GridSearchCV.fit else X, np.ones(len(X)))
            assert grid.best_score_ == 100.
            calls.append(backend.requests)
        assert calls[0] and calls[0] == calls[1]
        np.testing.assert_array_equal(np.load(path), np.zeros_like(X))
    finally:
        X._mmap.close()


@pytest.mark.parametrize('kind', [parallel.ThreadingBackend, parallel.LokyBackend])
def test_registered_backend_object_mapping_follows_transport(tmp_path, monkeypatch, kind):
    monkeypatch.setattr(parallel, 'BACKENDS', parallel.BACKENDS.copy())
    monkeypatch.setattr(parallel, 'DEFAULT_BACKEND', parallel.DEFAULT_BACKEND)
    calls = []

    def factory(**kwargs):
        calls.append(None)
        return kind(**kwargs)

    X = np.memmap(tmp_path / 'objects', dtype=object, mode='w+', shape=(12, 1))
    try:
        X[:] = 21
        register_parallel_backend('test-mapped-objects', factory, make_default=True)
        grid = GridSearchCV(DummyClassifier(), {}, cv=2, n_jobs=2, error_score='raise')
        if kind is parallel.ThreadingBackend:
            fit_shared_fold_search(grid, X, np.arange(12) % 2)
            assert grid.best_score_ == .5
        else:
            with pytest.raises(ValueError, match='file-backed object'):
                fit_shared_fold_search(grid, X, np.arange(12) % 2)
        assert calls == [None]
    finally:
        X._mmap.close()


@pytest.mark.parametrize('change', [None, 'copied-results', 'other-rows'])
def test_inline_results_from_private_fold_indices(tmp_path, monkeypatch, change):
    from sklearn.model_selection import _search
    from sklearn.utils.parallel import Parallel

    if change:
        class ReplacingParallel(Parallel):
            def __call__(self, tasks):
                if change == 'other-rows':
                    tasks = ((fn, args, dict(kw, test=kw['test'].copy())) for fn, args, kw in tasks)
                results = super().__call__(tasks)
                return [result.copy() for result in results] if change == 'copied-results' else results

        monkeypatch.setattr(_search, 'Parallel', ReplacingParallel)

    rows = np.arange(12)
    path = tmp_path / 'fold.npy'
    np.save(path, rows[::2])
    private = np.load(path, mmap_mode='c')
    caller = getpid()
    try:
        private[:] = rows[1::2]
        folds = [(rows[::2], private), (private, rows[::2])]

        def score(estimator, X, y):
            assert getpid() == caller
            np.testing.assert_array_equal(private, rows[1::2])
            return float(np.mean(y))

        grid = GridSearchCV(DummyRegressor(), {}, cv=folds, n_jobs=2, scoring=score, error_score='raise')
        with parallel_config(backend=_ChangingLoky(2, 1), inner_max_num_threads=1):
            if change:
                with pytest.raises(ValueError, match='verify every worker result'):
                    fit_shared_fold_search(grid, rows[:, None], rows)
                assert not hasattr(grid, 'cv_results_')
            else:
                fit_shared_fold_search(grid, rows[:, None], rows)
                for i, (_, test) in enumerate(folds):
                    assert grid.cv_results_[f'split{i}_test_score'][0] == np.mean(rows[test])
        np.testing.assert_array_equal(np.load(path), rows[::2])
    finally:
        private._mmap.close()


@pytest.mark.parametrize('dispatched,bypass', [(1, False), (2, False), (2, True)])
def test_changing_process_backend_object_map_is_never_submitted(tmp_path, monkeypatch, dispatched, bypass):
    if bypass:
        from pickle import dumps
        from sklearn.model_selection import _search

        class SerializingParallel(_search.Parallel):
            def __call__(self, tasks):
                # Check the packet on the parent. Never send object slots to a worker.
                dumps(next(iter(tasks)))
                raise AssertionError('The guarded fold could be serialized')

        monkeypatch.setattr(_search, 'Parallel', SerializingParallel)

    class GuardedBackend(_ChangingLoky):
        def submit(self, *args, **kwargs):
            raise AssertionError('A nonshared backend received file-backed object pointers')

    X = np.memmap(tmp_path / 'object-slots', mode='w+', dtype=object, shape=(12, 1))
    caller = getpid()
    try:
        X[:, 0] = np.arange(len(X)).tolist()

        def score(estimator, X, y):
            assert getpid() == caller
            return float(np.mean(X[:, 0]))

        grid = GridSearchCV(DummyRegressor(), {}, cv=2, n_jobs=2, scoring=score, error_score='raise')
        with parallel_config(backend=GuardedBackend(2 if dispatched == 1 else 1, dispatched),
                             inner_max_num_threads=1):
            if dispatched == 1:
                fit_shared_fold_search(grid, X, np.arange(len(X)))
                assert grid.best_score_ == 5.5
            else:
                with pytest.raises(ValueError, match='file-backed object'):
                    fit_shared_fold_search(grid, X, np.arange(len(X)))
                assert not hasattr(grid, 'cv_results_')
    finally:
        X._mmap.close()


def test_threading_capability_property_preserves_shared_object_map(tmp_path):
    class ThreadBackend(parallel.ThreadingBackend):
        @property
        def supports_sharedmem(self):
            self.reads.append(None)
            return True

    class OtherTransport(ThreadBackend):
        def submit(self, *args, **kwargs):
            raise AssertionError('An unverified transport received object pointers')

    caller = get_ident()
    X = np.memmap(tmp_path / 'thread-objects', mode='w+', dtype=object, shape=(12, 1))
    try:
        X[:, 0] = np.arange(len(X)).tolist()

        def score(estimator, X, y):
            assert get_ident() != caller
            return float(np.mean(X[:, 0]))

        reads = []
        for fit, backend in ((GridSearchCV.fit, ThreadBackend()), (fit_shared_fold_search, ThreadBackend()),
                             (fit_shared_fold_search, OtherTransport())):
            backend.reads = []
            grid = GridSearchCV(DummyRegressor(), {}, cv=2, n_jobs=2, scoring=score, error_score='raise')
            with parallel_config(backend=backend, require='sharedmem'):
                if type(backend) is OtherTransport:
                    with pytest.raises(ValueError, match='file-backed object'):
                        fit(grid, X, np.arange(len(X)))
                else:
                    fit(grid, X, np.arange(len(X)))
                    assert grid.best_score_ == 5.5
                    reads.append(len(backend.reads))
        assert reads[0] and reads[0] == reads[1]
    finally:
        X._mmap.close()
