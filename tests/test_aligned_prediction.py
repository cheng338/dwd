"""Public worker controls, original batch order and serial fallback."""
from collections import defaultdict
from concurrent.futures import Future, ThreadPoolExecutor
from contextvars import ContextVar
from pathlib import Path
import pickle
import subprocess
import sys
import threading
from threading import Barrier, Event, current_thread, get_ident
import weakref
import warnings

import numpy as np
import pytest
from sklearn import config_context, get_config, set_config
from sklearn.base import clone
from threadpoolctl import threadpool_limits

from dwd import _affine_scores, _aligned_prediction as scheduler, _guarded_rbf, _kernel_scores
from dwd import runtime
from dwd.gen_kern_dwd import KernGDWD, KernGDWDCV
from dwd.prediction import single_worker_prediction, supports_threaded_prediction_v1


def _fitted(features):
    rng = np.random.default_rng(1022)
    train = rng.normal(size=(18, features))
    model = KernGDWD(kernel='rbf', prediction_batch_size=4, max_iter=4,
                     stopping='fixed').fit(train, np.tile([-7, 21], 9))
    return model, rng.normal(size=(17, features))


@pytest.fixture
def fitted():
    return _fitted(4)


@pytest.fixture
def worker_fitted():
    # Even the eight-row, two-block query exceeds 131,072 feature coordinates.
    return _fitted(1024)


@pytest.fixture
def worker_context(monkeypatch):
    # Pytest records warnings and CI may reserve one CPU. Exercise real
    # workers and numerical libraries with otherwise ordinary admission.
    monkeypatch.setattr(scheduler, '_standard_warning_output', lambda: True)
    monkeypatch.setattr(scheduler, 'available_worker_cpus', lambda: 2)
    monkeypatch.setattr(scheduler, '_arithmetic_ok', lambda: True)
    with threadpool_limits(limits=1):
        yield


def test_prediction_admission_leaves_registered_default_factory_idle(worker_fitted, worker_context, monkeypatch):
    import joblib

    model, query = worker_fitted
    labels, margins = model.predict(query), model.decision_function(query)

    def factory(**kwargs):
        pytest.fail('Starting package-managed scoring activated a joblib backend')

    monkeypatch.setattr(joblib.parallel, 'BACKENDS', joblib.parallel.BACKENDS.copy())
    monkeypatch.setattr(joblib.parallel, 'DEFAULT_BACKEND', joblib.parallel.DEFAULT_BACKEND)
    joblib.register_parallel_backend('application-backend', factory, make_default=True)
    np.testing.assert_array_equal(model.predict(query, prediction_jobs=2), labels)
    np.testing.assert_array_equal(model.decision_function(query, prediction_jobs=2), margins)


@pytest.mark.parametrize('affinity', [1, 8], ids=['one-cpu', 'denied-by-provider'])
def test_prediction_with_restricted_cpu_access(worker_fitted, worker_context, monkeypatch, affinity):
    model, query = worker_fitted
    calls = []

    def joblib_count():
        assert affinity > 1
        raise PermissionError

    def affinity_count():
        calls.append(None)
        return affinity

    monkeypatch.setattr(runtime, '_affinity_cpu_count', affinity_count)
    monkeypatch.setattr(runtime, '_joblib_cpu_count', joblib_count)
    monkeypatch.setattr(scheduler, 'available_worker_cpus', runtime.available_worker_cpus)
    monkeypatch.setattr(scheduler, 'ThreadPoolExecutor', lambda **kw: pytest.fail('started a pool'))
    for method in (model.decision_function, model.predict):
        calls.clear()
        reference = method(query, prediction_jobs=1)
        assert not calls
        assert method(query, prediction_jobs=2).tobytes() == reference.tobytes()
        assert calls


@pytest.mark.parametrize('basis,features,width,tail,use_workers', [
    (32, 128, 15, 4, False),  # total fits, even with a tail above a quarter batch
    (32, 128, 64, 4, False),  # only the tail fits, at both inclusive bounds
    (43, 120, 40, 3, True),   # tail has 129 pairs but only 15,480 coordinates
    (128, 129, 16, 1, True),  # tail has 128 pairs but more than 16,384 coordinates
])
def test_small_second_batch_worker_limit(basis, features, width, tail, use_workers,
                                        worker_context, monkeypatch):
    rng = np.random.default_rng(2107)
    train = rng.normal(size=(basis, features))
    query = rng.normal(size=(width + tail, features))
    model = KernGDWD(kernel='rbf', stopping='fixed', max_iter=2, prediction_batch_size=width)
    model.fit(train, np.arange(basis) % 2)
    original = scheduler._score_block
    blocks = []

    def observe(model, query, prepared, scores, start, stop):
        blocks.append((start, stop, current_thread() is main))
        return original(model, query, prepared, scores, start, stop)

    main = current_thread()
    monkeypatch.setattr(scheduler, '_score_block', observe)
    if not use_workers:
        monkeypatch.setattr(scheduler, '_supports_threaded_kernel',
                            lambda model: pytest.fail('worker admission reached'))
    for score in (model.decision_function, model.predict):
        blocks.clear()
        reference = score(query, prediction_jobs=1)
        assert score(query, prediction_jobs=2).tobytes() == reference.tobytes()
        expected = [(0, width, True), (width, width + tail, False)] if use_workers else []
        assert sorted(blocks) == expected


@pytest.mark.parametrize('rows,features,use_workers', [
    (256, 4, False),  # 8,192 query/basis pairs
    (257, 4, True),   # one additional query row
    (128, 32, False), # 4,096 pairs with exactly 131,072 feature coordinates
    (128, 33, True),  # one additional feature
])
@pytest.mark.parametrize('two_batches', [False, True], ids=['several-batches', 'two-batches'])
def test_small_multibatch_worker_limit(rows, features, use_workers, two_batches,
                                      worker_context, monkeypatch):
    rng = np.random.default_rng(3198)
    basis = 32
    width = (rows + 1) // 2 if two_batches else 50
    train = rng.normal(size=(basis, features))
    query = rng.normal(size=(rows, features))
    model = KernGDWD(kernel='rbf', stopping='fixed', max_iter=2, prediction_batch_size=width)
    model.fit(train, np.where(train[:, 0] > 0, 21, -7))
    shapes = [(basis, min(width, rows - start)) for start in range(0, rows, width)]
    caller = current_thread()
    product = model._kernel_decision_product.__code__
    calls = []

    def observe(frame, event, arg):
        if event == 'call' and frame.f_code is product:
            calls.append((current_thread() is caller, frame.f_locals['K'].shape))

    if not use_workers:
        monkeypatch.setattr(scheduler, '_supports_threaded_kernel',
                            lambda model: pytest.fail('worker admission reached'))
    assert model.prediction_jobs == 1
    previous, previous_workers = sys.getprofile(), threading.getprofile()
    try:
        threading.setprofile(observe)
        sys.setprofile(observe)
        for score in (model.decision_function, model.predict):
            calls.clear()
            reference = score(query)
            assert calls == [(True, shape) for shape in shapes]
            calls.clear()
            actual = score(query, prediction_jobs=2)
            assert actual.shape == reference.shape and actual.dtype == reference.dtype
            assert actual.tobytes() == reference.tobytes()
            if use_workers:
                expected = [(two_batches and i == 0, shape) for i, shape in enumerate(shapes)]
                assert sorted(calls) == sorted(expected)
            else:
                assert calls == [(True, shape) for shape in shapes]
    finally:
        sys.setprofile(previous)
        threading.setprofile(previous_workers)


@pytest.mark.parametrize('fail_first', [True, False])
def test_two_batch_contexts_and_first_exception(worker_fitted, worker_context, monkeypatch, fail_first):
    model, query = worker_fitted
    query = query[:8]
    caller = current_thread()
    controller = scheduler.ThreadpoolController()
    marker = ContextVar('prediction_marker')
    token = marker.set('outer')
    seen = {}

    def fail_block(model, query, prepared, scores, start, stop):
        assert marker.get() == 'outer'
        assert get_config()['working_memory'] == 7
        assert np.geterr()['over'] == 'ignore'
        assert scheduler._native_one(controller) and scheduler._SINGLE_WORKER.get()
        marker.set(start)
        # A public nested prediction must remain within this block's budget.
        model.decision_function(query, prediction_jobs=2)
        set_config(working_memory=9)
        np.seterr(over='warn')
        seen[start] = current_thread()
        if start or fail_first:
            raise LookupError(f'block {start}')
        scores[start:stop] = 0.0

    monkeypatch.setattr(scheduler, '_score_block', fail_block)
    try:
        with np.errstate(over='ignore'), config_context(working_memory=7):
            first_error = 0 if fail_first else 4
            with pytest.raises(LookupError, match=f'^block {first_error}$'):
                model.decision_function(query, prediction_jobs=2)
            assert np.geterr()['over'] == 'ignore'
            assert get_config()['working_memory'] == 7
        assert marker.get() == 'outer' and not scheduler._SINGLE_WORKER.get()
    finally:
        marker.reset(token)
    assert seen[0] is caller and seen[4] is not caller and not seen[4].is_alive()


@pytest.mark.parametrize('failed_start', [0, 4])
def test_two_batch_allocation_retry_releases_buffers_before_rescoring(
        worker_fitted, worker_context, monkeypatch, failed_start):
    model, query = worker_fitted
    query = query[:8]
    expected = model.decision_function(query)
    caller = current_thread()
    threads, buffers, retry = {}, [], []

    def partial(model, query, prepared, scores, start, stop):
        threads[start] = current_thread()
        scores[start:stop] = np.nan
        if start == failed_start:
            kernel = prepared(query[start:stop])
            buffers.append(weakref.ref(kernel))
            raise MemoryError('two blocks do not fit')

    # Observe the serial replay without replacing a guarded numerical hook.
    product = model._kernel_decision_product.__code__
    def observe(frame, event, arg):
        if event == 'call' and frame.f_code is product:
            retry.append((buffers[0]() is None, not threads[4].is_alive()))

    monkeypatch.setattr(scheduler, '_score_block', partial)
    previous = sys.getprofile()
    try:
        sys.setprofile(observe)
        actual = model.decision_function(query, prediction_jobs=2)
    finally:
        sys.setprofile(previous)
    assert actual.tobytes() == expected.tobytes()
    assert threads[0] is caller and threads[4] is not caller
    assert retry == [(True, True), (True, True)]


@pytest.mark.parametrize('interrupt', [False, True])
@pytest.mark.parametrize('rows', [8, 17])
def test_nested_prediction_while_joining_workers(worker_fitted, worker_context, monkeypatch, interrupt, rows):
    model, query = worker_fitted
    query = query[:rows]
    nested_query = query.copy()
    expected = model.predict(query)
    started, release = Event(), Event()
    original = scheduler._score_block
    nested_blocks, observed = [], []
    starts = range(0, rows, model.prediction_batch_size)
    second_group = starts[len(starts) // 2]

    def block(model, block_query, prepared, scores, start, stop):
        if np.shares_memory(block_query, nested_query):
            nested_blocks.append(start)
        elif start == second_group:
            started.set()
            assert release.wait(timeout=10)
        elif start == 0 and interrupt:
            assert started.wait(timeout=10)
            raise KeyboardInterrupt
        original(model, block_query, prepared, scores, start, stop)

    wait_code = ThreadPoolExecutor.shutdown.__code__ if interrupt else Future.result.__code__
    def observe(frame, event, arg):
        if event == 'call' and frame.f_code is wait_code and not observed:
            if not interrupt and frame.f_back.f_code is not scheduler.score_batches.__code__:
                return  # Worker readiness also waits on futures.
            try:
                assert started.wait(timeout=10)
                observed.append(model.predict(nested_query, prediction_jobs=2).tobytes())
            finally:
                release.set()

    monkeypatch.setattr(scheduler, '_score_block', block)
    previous = sys.getprofile()
    try:
        sys.setprofile(observe)
        if interrupt:
            with pytest.raises(KeyboardInterrupt):
                model.predict(query, prediction_jobs=2)
        else:
            assert model.predict(query, prediction_jobs=2).tobytes() == expected.tobytes()
    finally:
        release.set()
        sys.setprofile(previous)
    assert observed == [expected.tobytes()] and not nested_blocks
    assert not scheduler._SINGLE_WORKER.get()


@pytest.mark.parametrize('method', ['predict', 'decision_function'])
def test_worker_calls_use_original_blocks_and_override(worker_fitted, method, worker_context, monkeypatch):
    model, query = worker_fitted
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


def test_named_fit_warns_on_caller_before_aligned_worker_scoring(worker_fitted, worker_context, monkeypatch):
    pd = pytest.importorskip("pandas")
    model, query = worker_fitted
    assert supports_threaded_prediction_v1(model)
    train = pd.DataFrame(model._Xfit, columns=[f"x{i}" for i in range(query.shape[1])])
    model.fit(train, np.tile([-7, 21], 9))
    assert not supports_threaded_prediction_v1(model)
    with pytest.warns(UserWarning, match="does not have valid feature names"):
        expected = model.decision_function(query, prediction_jobs=1)

    blocks, emitted = [], []
    original = scheduler._score_block

    def record(*args):
        blocks.append(current_thread())
        original(*args)

    def observe_warning(message, category, *args, **kwargs):
        emitted.append((str(message), category, current_thread()))

    monkeypatch.setattr(scheduler, "_score_block", record)
    with warnings.catch_warnings():
        warnings.simplefilter("always", UserWarning)
        monkeypatch.setattr(warnings, "showwarning", observe_warning)
        actual = model.decision_function(query, prediction_jobs=2)
    assert actual.tobytes() == expected.tobytes()
    assert blocks and all(thread is not current_thread() for thread in blocks)
    assert len(emitted) == 1
    message, category, thread = emitted[0]
    assert "does not have valid feature names" in message
    assert category is UserWarning and thread is current_thread()


def test_nested_worker_limit_restored_after_exception(worker_fitted, worker_context, monkeypatch):
    model, query = worker_fitted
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


def test_parallel_allocation_failure_joins_and_replays_all_batches(worker_fitted, worker_context, monkeypatch):
    model, query = worker_fitted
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
def test_replaced_worker_primitives_keep_serial_calls(worker_fitted, worker_context, monkeypatch,
                                                       module, name, precision, affine):
    model, query = worker_fitted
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


@pytest.mark.parametrize('method', ['decision_function', 'predict'])
def test_registered_einsum_replacement_keeps_query_callbacks_on_caller(
        worker_fitted, worker_context, monkeypatch, request, method):
    try:
        from numpy._core import einsumfunc, overrides
    except ImportError:  # NumPy 1.x
        from numpy.core import einsumfunc, overrides

    model, query = worker_fitted
    query = query[:12]
    model.set_params(prediction_batch_size=8)
    score = getattr(model, method)
    expected = score(query, prediction_jobs=1)
    caller = current_thread()
    calls = []

    def dispatch(*operands, out=None, optimize=None, **kwargs):
        operand = operands[1]
        if np.shares_memory(operand, query):
            calls.append((operand.ctypes.data, operand.shape, current_thread()))
        return ()

    wrapped = overrides.array_function_dispatch(dispatch, module='numpy')(np.einsum._implementation)
    request.addfinalizer(lambda: overrides.ARRAY_FUNCTIONS.discard(wrapped))
    with monkeypatch.context() as patch:
        patch.setattr(np, 'einsum', wrapped)
        patch.setattr(einsumfunc, 'einsum', wrapped)
        slices = [query[:8], query[8:]]
        for jobs in (1, 2):
            calls.clear()
            actual = score(query, prediction_jobs=jobs)
            assert calls == [(block.ctypes.data, block.shape, caller) for block in slices]
            assert (actual.shape, actual.dtype) == (expected.shape, expected.dtype)
            assert actual.tobytes() == expected.tobytes()
        assert not supports_threaded_prediction_v1(model)

    # Observe the real helper on a fresh top-level call with the original bindings.
    assert supports_threaded_prediction_v1(model)
    product = model._kernel_decision_product.__code__
    worker_blocks = []

    def observe(frame, event, arg):
        if event == 'call' and frame.f_code is product:
            worker_blocks.append(frame.f_locals['K'].shape)

    previous = threading.getprofile()
    try:
        threading.setprofile(observe)
        assert score(query, prediction_jobs=2).tobytes() == expected.tobytes()
    finally:
        threading.setprofile(previous)
    assert worker_blocks == [(len(model._Xfit), 4)]


def test_changed_einsum_operand_selector_keeps_serial_admission(fitted, monkeypatch):
    model, _ = fitted
    assert supports_threaded_prediction_v1(model)
    selector = np.einsum._implementation.__globals__['_einsum_dispatcher']

    def replacement(*args, **kwargs):
        return ()

    with monkeypatch.context() as patch:
        patch.setattr(selector, '__code__', replacement.__code__)
        assert not supports_threaded_prediction_v1(model)
    assert supports_threaded_prediction_v1(model)


def test_registered_einsum_replacement_before_dwd_import(fitted):
    # Send a stock fitted model so fit-time policy cannot explain the refusal.
    model, _ = fitted
    assert supports_threaded_prediction_v1(model)
    script = """
import pickle
import sys
sys.path[:0] = sys.argv[1:]
import numpy as np
try:
    from numpy._core import einsumfunc, overrides
except ImportError:
    from numpy.core import einsumfunc, overrides
def dispatch(*operands, out=None, optimize=None, **kwargs):
    return ()
wrapped = overrides.array_function_dispatch(dispatch, module='numpy')(np.einsum._implementation)
np.einsum = einsumfunc.einsum = wrapped
assert 'dwd' not in sys.modules
from dwd.prediction import supports_threaded_prediction_v1
assert not supports_threaded_prediction_v1(pickle.load(sys.stdin.buffer))
"""
    roots = [str(Path(module.__file__).resolve().parents[1]) for module in
             (scheduler, sys.modules['sklearn'], np)]
    check = subprocess.run([sys.executable, '-IB', '-c', script, *roots],
                           input=pickle.dumps(model), capture_output=True, timeout=90)
    assert check.returncode == 0, check.stderr.decode(errors='replace')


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


def test_serial_override_reaches_child_of_custom_cv(worker_fitted, worker_context, monkeypatch):
    class DelegatingCV(KernGDWDCV):
        def decision_function(self, X):
            return super().decision_function(X)
    child, query = worker_fitted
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
