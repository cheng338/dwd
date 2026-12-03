"""Public worker controls, original batch order and serial fallback."""
from collections import defaultdict
import pickle
from threading import Barrier, current_thread, get_ident
import weakref

import numpy as np
import pytest
from sklearn.base import clone
from threadpoolctl import threadpool_limits

from dwd import _affine_scores, _aligned_prediction as scheduler, _guarded_rbf, _kernel_scores
from dwd.gen_kern_dwd import KernGDWD, KernGDWDCV
from dwd.prediction import single_worker_prediction, supports_threaded_prediction_v1


@pytest.fixture
def fitted():
    rng = np.random.default_rng(1022)
    train = rng.normal(size=(18, 4))
    model = KernGDWD(kernel='rbf', prediction_batch_size=4, max_iter=4,
                     stopping='fixed').fit(train, np.tile([-7, 21], 9))
    return model, rng.normal(size=(17, 4))


@pytest.fixture
def worker_context(monkeypatch):
    # Pytest records warnings and CI may reserve one CPU. Exercise real
    # workers and numerical libraries with otherwise ordinary admission.
    monkeypatch.setattr(scheduler, '_standard_warning_output', lambda: True)
    monkeypatch.setattr(scheduler, 'cpu_count', lambda: 2)
    monkeypatch.setattr(scheduler, '_arithmetic_ok', lambda: True)
    with threadpool_limits(limits=1):
        yield


@pytest.mark.parametrize('method', ['predict', 'decision_function'])
def test_worker_calls_use_original_blocks_and_override(fitted, method, worker_context, monkeypatch):
    model, query = fitted
    score = getattr(model, method)
    reference = score(query)
    original = scheduler._score_block
    blocks = defaultdict(list)
    together = Barrier(2, timeout=10)

    def observed(model, query, prepared, results, start, stop):
        entries = blocks[current_thread()]
        if not entries:
            together.wait()
        entries.append((start, stop))
        original(model, query, prepared, results, start, stop)

    monkeypatch.setattr(scheduler, '_score_block', observed)
    assert score(query, prediction_jobs=np.int64(2)).tobytes() == reference.tobytes()
    assert sorted(blocks.values()) == [[(0, 4), (4, 8)], [(8, 12), (12, 16), (16, 17)]]
    assert all(thread is not current_thread() and not thread.is_alive() for thread in blocks)
    assert model.prediction_jobs == 1
    blocks.clear()
    model.set_params(prediction_jobs=2)
    assert score(query, prediction_jobs=1).tobytes() == reference.tobytes()
    assert not blocks and model.prediction_jobs == 2


def test_nested_worker_limit_restored_after_exception(fitted, worker_context, monkeypatch):
    model, query = fitted
    original = scheduler._score_block
    events = []
    def observe(*args):
        events.append(get_ident())
        return original(*args)
    monkeypatch.setattr(scheduler, '_score_block', observe)
    expected = model.predict(query)
    model.set_params(prediction_jobs=2)
    with single_worker_prediction():
        with pytest.raises(LookupError), single_worker_prediction():
            assert np.array_equal(model.predict(query), expected)
            raise LookupError
        assert np.array_equal(model.predict(query), expected)
        assert model.prediction_jobs == 2 and not events
    assert np.array_equal(model.predict(query), expected)
    assert events and get_ident() not in events


def test_parallel_allocation_failure_joins_and_replays_all_batches(fitted, worker_context, monkeypatch):
    model, query = fitted
    reference = model.decision_function(query)
    together = Barrier(2, timeout=10)
    threads = set()
    buffers = []

    def partial(model, query, prepared, results, start, stop):
        threads.add(current_thread())
        if start in (0, 8):
            together.wait()
        results[start:stop] = np.nan
        if start == 4:
            kernel = prepared(query[start:stop])
            buffers.append(weakref.ref(kernel))
            raise MemoryError('two blocks do not fit')

    monkeypatch.setattr(scheduler, '_score_block', partial)
    assert model.decision_function(query, prediction_jobs=2).tobytes() == reference.tobytes()
    assert len(threads) == 2 and all(not thread.is_alive() for thread in threads)
    assert len(buffers) == 1 and buffers[0]() is None


@pytest.mark.parametrize('module,name,precision,affine', [
    (_guarded_rbf, '_owned_row_norms', 'ordinary', 'standard'),
    (_guarded_rbf, '_owned_dot', 'ordinary', 'standard'),
    (_guarded_rbf, '_packed_flags', 'ordinary', 'standard'),
    (_guarded_rbf, '_apply_pairs', 'ordinary', 'standard'),
    (_affine_scores, 'affine_scores', 'adaptive', 'joint'),
    (_kernel_scores, 'adaptive_kernel_matvec', 'adaptive', 'standard'),
    (_kernel_scores, 'compensated_kernel_matvec', 'compensated', 'standard'),
])
def test_replaced_worker_primitives_keep_serial_calls(fitted, worker_context, monkeypatch,
                                                       module, name, precision, affine):
    model, query = fitted
    model.affine_computation_, model.prediction_precision_ = affine, precision
    original = getattr(module, name)
    calls = []

    def record(*args, **kwargs):
        calls.append((get_ident(), args[1 if name == '_owned_dot' else 0].shape))
        return original(*args, **kwargs)

    monkeypatch.setattr(module, name, record)
    assert supports_threaded_prediction_v1(model) is False and not calls
    expected = model.decision_function(query)
    ordered = calls.copy()
    assert ordered and all(tid == get_ident() for tid, _ in ordered)
    calls.clear()
    monkeypatch.setattr(scheduler, 'ThreadPoolExecutor', lambda **kw: pytest.fail('pool started'))
    assert model.decision_function(query, prediction_jobs=2).tobytes() == expected.tobytes()
    assert calls == ordered


@pytest.mark.parametrize('cls', [KernGDWD, KernGDWDCV])
def test_worker_parameter_clone_and_historical_default(cls):
    estimator = cls(prediction_jobs=np.uint8(2))
    assert clone(estimator).get_params()['prediction_jobs'] == 2
    del estimator.prediction_jobs
    old = pickle.loads(pickle.dumps(estimator))
    assert clone(old).get_params()['prediction_jobs'] == 1
    assert old.set_params(prediction_jobs=2).get_params()['prediction_jobs'] == 2


def test_legacy_fit_and_single_batch_stay_serial(fitted, monkeypatch):
    model, query = fitted
    reference = model.decision_function(query)
    del model.prediction_jobs
    old = pickle.loads(pickle.dumps(model))
    monkeypatch.setattr(scheduler, 'score_batches', lambda *args: pytest.fail('scheduler used'))
    assert old.decision_function(query).tobytes() == reference.tobytes()
    for size in (None, len(query)):
        expected = old.decision_function(query, prediction_batch_size=size)
        assert old.decision_function(query, prediction_batch_size=size,
                                     prediction_jobs=2).tobytes() == expected.tobytes()


@pytest.mark.parametrize('invalid', [True, np.bool_(False), 0, 3, -1, 1.0, None, '2',
                                     np.timedelta64(2, 'ns'), np.timedelta64(2, 'D')])
def test_invalid_jobs_fail_for_fit_predict_and_overrides(fitted, invalid):
    model, query = fitted
    for cls in (KernGDWD, KernGDWDCV):
        with pytest.raises(ValueError, match='prediction_jobs'):
            cls(prediction_jobs=invalid).fit(query[:4], [-1, 1, -1, 1])
    for method in (model.decision_function, model.predict):
        with pytest.raises(ValueError, match='prediction_jobs'):
            method(query, prediction_jobs=invalid)
    model.set_params(prediction_jobs=invalid)
    assert supports_threaded_prediction_v1(model) is False
    with pytest.raises(ValueError, match='prediction_jobs'):
        model.predict(query)


def test_cv_uses_live_worker_limit_without_mutating_child(fitted, monkeypatch):
    model, query = fitted
    cv = KernGDWDCV(lambd_vals=[1], q_vals=[1], cv=2, kernel='rbf',
                    stopping='fixed', max_iter=3, prediction_batch_size=4, prediction_jobs=2)
    cv.fit(model._Xfit, np.tile([-7, 21], 9))
    child = cv.best_estimator_
    assert child.prediction_jobs == 2
    calls = []
    monkeypatch.setattr(scheduler, 'score_batches', lambda *args: calls.append(args[-1]) or False)
    cv.set_params(prediction_jobs=1)
    expected = cv.predict(query)
    assert not calls
    assert cv.predict(query, prediction_jobs=2).tobytes() == expected.tobytes()
    assert calls == [range(0, len(query), 4)]
    assert cv.prediction_jobs == 1 and child.prediction_jobs == 2


def test_custom_decision_hooks_keep_original_signatures(fitted, monkeypatch):
    model, query = fitted
    calls = []

    def legacy_score(X):
        calls.append((get_ident(), len(X)))
        return X[:, 0]

    monkeypatch.setattr(model, 'decision_function', legacy_score)
    expected = model.classes_[(query[:, 0] > 0).astype(int)]
    np.testing.assert_array_equal(model.predict(query, prediction_jobs=2), expected)
    assert calls == [(get_ident(), len(query))]

    def legacy_batch_score(X, *, prediction_batch_size):
        calls.append((get_ident(), prediction_batch_size))
        return X[:, 0]

    monkeypatch.setattr(model, 'decision_function', legacy_batch_score)
    cv = KernGDWDCV(prediction_batch_size=3, prediction_jobs=2)
    cv.best_estimator_ = model
    np.testing.assert_array_equal(cv.decision_function(query), query[:, 0])
    assert calls[-1] == (get_ident(), 3)


def test_serial_override_reaches_child_of_custom_cv(fitted, worker_context, monkeypatch):
    class DelegatingCV(KernGDWDCV):
        def decision_function(self, X):
            return super().decision_function(X)
    child, query = fitted
    wrapper = DelegatingCV(prediction_batch_size=4, prediction_jobs=2)
    wrapper.best_estimator_ = child
    wrapper.classes_ = child.classes_
    expected = child.predict(query)
    monkeypatch.setattr(scheduler, 'ThreadPoolExecutor', lambda **kw: pytest.fail('pool started'))
    np.testing.assert_array_equal(wrapper.predict(query, prediction_jobs=1), expected)
    assert wrapper.prediction_jobs == 2
    wrapper.set_params(prediction_jobs=1)
    child.set_params(prediction_jobs=2)
    np.testing.assert_array_equal(wrapper.predict(query), expected)
