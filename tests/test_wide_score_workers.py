"""Failure and worker-budget controls for the optional wide-score tiles."""
from concurrent.futures import ThreadPoolExecutor
import gc
import threading
import weakref
from unittest.mock import patch

import numpy as np
import pytest

from dwd import _wide_score_workers as wide


@pytest.fixture
def two_workers(monkeypatch):
    if wide.cleanup._qualified_startup() is None:
        pytest.skip('Runtime lacks the protected default-worker drain')
    monkeypatch.setattr(wide, '_worker_count', lambda *args: 2)


def test_budget_respects_outer_limits_cpu_work_and_scratch(monkeypatch):
    import threadpoolctl

    monkeypatch.setattr(wide, 'available_cpu_count', lambda: 24)
    for limit in (1, 2, 4, 16):
        monkeypatch.setattr(threadpoolctl, 'threadpool_info',
                            lambda: [{'user_api': 'blas', 'num_threads': limit}])
        assert wide._worker_count(8, 56, 6000) == 1
        assert wide._worker_count(16, 128, 6000) == min(limit, 8)
        assert wide._worker_count(64, 512, 6000) == limit
        assert wide._worker_count(64, 512, 1 << 20) == 1
    monkeypatch.setattr(wide, 'available_cpu_count', lambda: 2)
    assert wide._worker_count(64, 512, 6000) == 2


def test_interpreter_executor_shutdown_uses_caller_thread(two_workers, monkeypatch):
    monkeypatch.setattr(wide.cleanup.thread_impl, '_shutdown', True)
    seen = []

    def tile(i):
        seen.append((i, threading.get_ident()))
        return True

    assert wide.run_tiles(tile, 9, 72, 6000)
    assert seen == [(i, threading.get_ident()) for i in range(9)]


def test_unavailable_thread_limits_use_caller_thread(monkeypatch):
    def unavailable(*args):
        raise OSError('Cannot enumerate loaded numerical libraries')

    monkeypatch.setattr(wide, '_worker_count', unavailable)
    assert wide.run_tiles(lambda i: threading.current_thread() is threading.main_thread(),
                          9, 72, 6000)


@pytest.mark.parametrize('unknown', [None, 0, -1])
def test_unknown_blas_limit_selects_serial_even_with_another_provider(monkeypatch, unknown):
    import threadpoolctl

    monkeypatch.setattr(threadpoolctl, 'threadpool_info',
                        lambda: [{'user_api': 'blas', 'num_threads': 16},
                                 {'user_api': 'blas', 'num_threads': unknown}])
    assert wide._worker_count(32, 256, 4097) == 1


def test_controller_memory_error_after_submissions_permits_safe_replay(two_workers, monkeypatch):
    def unavailable(*args, **kwargs):
        raise MemoryError('optional wait bookkeeping')

    monkeypatch.setattr(wide, 'wait', unavailable)
    assert wide.run_tiles(lambda i: True, 9, 72, 6000) is False


@pytest.mark.parametrize('at', [1, 2])
def test_submit_retry_releases_tile_storage_before_cyclic_gc(two_workers, monkeypatch, at):
    original = ThreadPoolExecutor.submit
    submissions = 0

    def submit(pool, *args):
        nonlocal submissions
        submissions += 1
        if submissions == at:
            raise MemoryError('submit')
        return original(pool, *args)

    monkeypatch.setattr(ThreadPoolExecutor, 'submit', submit)
    was_enabled = gc.isenabled()
    try:
        gc.disable()
        def tile(i):
            return True
        ref = weakref.ref(tile)
        assert wide.run_tiles(tile, 9, 72, 6000) is False
        del tile
        assert ref() is None
    finally:
        if was_enabled:
            gc.enable()


@pytest.mark.parametrize('when,after_start,error', [
    (1, False, RuntimeError("can't start new thread")),
    (2, False, RuntimeError("can't start new thread")),
    (2, True, MemoryError('optional worker submission')),
    (2, True, KeyboardInterrupt('interrupt after submission')),
    (2, False, RuntimeError('unrelated submission failure')),
])
def test_failed_submit_replays_only_after_completion(two_workers, monkeypatch, when, after_start, error):
    original = ThreadPoolExecutor.submit
    calls = []
    original_threads = set(threading.enumerate())

    def submit(pool, fn, *args):
        calls.append(pool)
        if len(calls) == when:
            if after_start:
                original(pool, fn, *args)
            raise error
        return original(pool, fn, *args)

    monkeypatch.setattr(ThreadPoolExecutor, 'submit', submit)
    if type(error) is MemoryError or error.args == ("can't start new thread",):
        assert wide.run_tiles(lambda i: True, 9, 72, 6000) is False
    else:
        with pytest.raises(type(error)) as exc:
            wide.run_tiles(lambda i: True, 9, 72, 6000)
        assert exc.value is error
    assert len(calls) == when
    assert calls[0]._threads.isdisjoint(set(threading.enumerate()) - original_threads)


@pytest.mark.parametrize('exception', [MemoryError, RuntimeError, KeyboardInterrupt])
def test_tile_exception_propagates(two_workers, exception):
    primary = exception("can't start new thread")

    def tile(i):
        if i:
            raise primary
        return True

    with pytest.raises(exception) as exc:
        wide.run_tiles(tile, 9, 72, 6000)
    assert exc.value is primary


@pytest.mark.parametrize('drained,interrupt', [(False, False), (True, True)])
def test_resource_error_needs_uninterrupted_drain(two_workers, monkeypatch, drained, interrupt):
    primary = MemoryError('cannot submit')
    secondary = KeyboardInterrupt('cleanup interrupt')
    drain = wide.cleanup.drain_owned_executor

    def submit(self, fn, *args):
        raise primary

    def observed(*args, **kwargs):
        result, _ = drain(*args, **kwargs)
        assert result['drained']
        return {**result, 'drained': drained}, secondary if interrupt else None

    monkeypatch.setattr(ThreadPoolExecutor, 'submit', submit)
    monkeypatch.setattr(wide.cleanup, 'drain_owned_executor', observed)
    with pytest.raises(KeyboardInterrupt if interrupt else MemoryError) as exc:
        wide.run_tiles(lambda i: True, 9, 72, 6000)
    assert exc.value is (secondary if interrupt else primary)


def test_late_resource_error_preserves_worker_failure(two_workers, monkeypatch):
    primary = ValueError('earlier tile failure')
    failure = threading.Event()
    original = ThreadPoolExecutor.submit

    def tile(i):
        if i:
            failure.set()
            raise primary
        return True

    def submit(pool, fn, part):
        if part:
            assert failure.wait(10)
            raise RuntimeError("can't start new thread")
        return original(pool, fn, part)

    monkeypatch.setattr(ThreadPoolExecutor, 'submit', submit)
    with pytest.raises(ValueError) as exc:
        wide.run_tiles(tile, 9, 72, 6000)
    assert exc.value is primary


@pytest.mark.parametrize('hook,primary_type,diagnostic_type,fail_drain', [
    ('capture_exception_state', RuntimeError, MemoryError, False),
    ('capture_exception_state', RuntimeError, MemoryError, True),
    ('_resource_error', RuntimeError, MemoryError, False),
    ('capture_exception_state', KeyboardInterrupt, MemoryError, True),
    ('_resource_error', RuntimeError, KeyboardInterrupt, False),
    ('capture_exception_state', KeyboardInterrupt, KeyboardInterrupt, False),
])
def test_late_submit_survives_failed_diagnostics(
        two_workers, monkeypatch, hook, primary_type, diagnostic_type, fail_drain):
    primary = primary_type("can't start new thread")
    diagnostic = diagnostic_type('bookkeeping unavailable')
    expected = diagnostic if diagnostic_type is KeyboardInterrupt and primary_type is RuntimeError else primary
    cause = ValueError('original cause')
    original_submit = ThreadPoolExecutor.submit
    original_drain = wide.cleanup.drain_owned_executor
    pools = []

    def submit(pool, fn, part):
        if part:
            raise primary from cause
        pools.append(pool)
        return original_submit(pool, fn, part)

    def unavailable(*args):
        raise diagnostic

    def drain(*args, **kwargs):
        result = original_drain(*args, **kwargs)
        assert result[0]['drained']
        if fail_drain:
            raise OSError('cleanup result unavailable')
        return result

    monkeypatch.setattr(ThreadPoolExecutor, 'submit', submit)
    monkeypatch.setattr(wide, hook, unavailable)
    monkeypatch.setattr(wide.cleanup, 'drain_owned_executor', drain)
    try:
        with pytest.raises(type(expected)) as raised:
            wide.run_tiles(lambda i: True, 9, 72, 6000)
        assert pools[0]._threads and not any(t.is_alive() for t in pools[0]._threads)
        assert raised.value is expected
        assert primary.__cause__ is cause
        assert primary.__context__ is None
    finally:
        for pool in pools:
            original_drain(pool)


def test_stationarity_propagates_unproved_worker_drain(two_workers, monkeypatch):
    from dwd import _compiled_affine_scores, _kernel_solver as solver

    primary = MemoryError('cannot submit')
    drain = wide.cleanup.drain_owned_executor

    def submit(*args):
        raise primary

    def incomplete(*args, **kwargs):
        receipt, interrupt = drain(*args, **kwargs)
        return {**receipt, 'drained': False}, interrupt

    def score(*args):
        return wide.run_tiles(lambda i: True, 9, 72, 6000)

    monkeypatch.setattr(ThreadPoolExecutor, 'submit', submit)
    monkeypatch.setattr(wide.cleanup, 'drain_owned_executor', incomplete)
    monkeypatch.setattr(solver, '_stationarity_hooks_unchanged', lambda: True)
    monkeypatch.setattr(solver._stationarity_bounds, 'eligible_inputs', lambda *a: True)
    monkeypatch.setattr(solver, '_screened_stationarity_margins', score)
    n = solver._stationarity_bounds.MIN_ROWS
    with patch.object(solver, 'affine_scores', side_effect=AssertionError('unexpected replay')), \
            pytest.raises(MemoryError) as raised:
        solver._final_stationarity(np.zeros((n, n)), np.ones(n), np.ones(n), .125, .5, 1.)
    assert raised.value is primary
