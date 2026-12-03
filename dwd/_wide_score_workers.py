"""Schedule disjoint native score tiles and prove retirement before scalar retry."""
from concurrent.futures import CancelledError, ThreadPoolExecutor, wait
import errno
import sys
from types import ModuleType
from threading import Event

from . import _compiled_residual as compiled
from . import _residual_startup_cleanup as cleanup
from ._cleanup_diagnostics import (capture_exception_state, note_cleanup_failure,
                                   note_cleanup_receipt, restore_exception_state)
from ._residual_cpu import available_cpu_count
from ._residual_worker_scope import _drain_default_executor


def _worker_count(chunks, count, width, pool_info=None):
    # Small active subsets lack enough independent work to pay for a pool.
    if count < 64 or chunks < 3:
        return 1
    known_limit_required = pool_info is not None
    if pool_info is None:
        from threadpoolctl import threadpool_info as pool_info
    limits = [p.get('num_threads') for p in pool_info() if p['user_api'] == 'blas']
    if (known_limit_required and not limits) or any(type(limit) is not int or limit <= 0 for limit in limits):
        return 0 if known_limit_required else 1
    # Per worker allow eight gathered rows, two width-sized term arrays and
    # the small tile output. Borrowed rows cost less. A single row is indivisible.
    capacity = (16 << 20) // (80 * width + 72)
    return max(1, min(16 if count >= 256 else 8, chunks - 1, capacity,
                      min(limits, default=1), available_cpu_count()))


def _band_worker_count(chunks, count, width):
    # This optional band introduces a census at a formerly serial call site.
    # Recognize the public query, then honor its registered library controllers.
    from ._wide_scores import _definition
    ctl = sys.modules.get('threadpoolctl')
    if type(ctl) is not ModuleType:
        return 0
    names = ctl.__dict__
    info, controller = names.get('threadpool_info'), names.get('ThreadpoolController')
    try:
        if not _definition(info, ctl, 'threadpool_info'):
            return 0
        code, defaults = info.__code__, info.__defaults__
        normal_call = ((code.co_argcount == 0 and defaults is None)
                       or (code.co_argcount == 1 and code.co_varnames[0] == 'debugging_info'
                           and type(defaults) is tuple and len(defaults) == 1 and defaults[0] is False))
        if (not normal_call or code.co_kwonlyargcount or code.co_flags & 12
                or info.__kwdefaults__ is not None or code.co_names != ('ThreadpoolController', 'info')
                or type(controller) is not type
                or not _definition(controller.__dict__.get('__init__'), ctl, 'ThreadpoolController.__init__')
                or not _definition(controller.__dict__.get('info'), ctl, 'ThreadpoolController.info')):
            return 0
        return _worker_count(chunks, count, width, info)
    except (CancelledError, BaseExceptionGroup):
        # Cancellation and grouped failures belong to the caller. Preserve the
        # original exception, including any siblings of a grouped cancellation.
        raise
    except Exception:
        # Discovery is optional and no worker or speculative tile has started.
        # Interrupts and failures after admission retain the scheduler's rules.
        return 0


def _resource_error(error):
    return (type(error) is MemoryError
            or (type(error) is RuntimeError and error.args == ("can't start new thread",))
            or (type(error) is RuntimeError
                and error.args == ('cannot schedule new futures after interpreter shutdown',)
                and cleanup.thread_impl.__dict__.get('_shutdown') is True)
            or (isinstance(error, OSError) and error.errno in (errno.EAGAIN, errno.ENOMEM)))


def _unstarted(pool, error):
    """Distinguish CPython's native launch refusal from its post-launch wait."""
    if type(error) is not RuntimeError or error.args != ("can't start new thread",):
        return False
    tb = error.__traceback__
    pending = None
    while tb.tb_next is not None:
        if tb.tb_frame.f_code is cleanup._ADJUST.__code__ and tb.tb_frame.f_locals.get('self') is pool:
            pending = tb.tb_frame.f_locals.get('t')
        tb = tb.tb_next
    if tb.tb_frame.f_code is not cleanup._START.__code__ or cleanup._qualified_startup() is None:
        return False
    worker = tb.tb_frame.f_locals.get('self')
    if (worker is not pending or type(worker) is not cleanup.threading.Thread
            or worker in pool._threads or not cleanup._owned_worker_arguments(worker, pool)):
        return False
    lines, first = cleanup._cached_source(cleanup._START, 'lines')
    line = lines[tb.tb_lineno - first].lstrip()
    return line.startswith(('_start_new_thread(', '_start_joinable_thread('))


def run_tiles(apply_tile, chunks, count, width, *, pair_workers=None):
    """Return False for a safe row-wise replay. All speculative writes are private."""
    if pair_workers is None and not apply_tile(0):  # proves the caller's FP mode even if workers differ
        return False
    try:
        workers = _worker_count(chunks, count, width) if pair_workers is None else pair_workers
        if (workers == 1 or compiled.ThreadPoolExecutor is not compiled._DEFAULT_EXECUTOR
                or ThreadPoolExecutor is not compiled._DEFAULT_EXECUTOR
                or cleanup.thread_impl.__dict__.get('_shutdown') is not False
                or cleanup.thread_impl.ThreadPoolExecutor is not ThreadPoolExecutor
                or cleanup._qualified_startup() is None
                or ThreadPoolExecutor._adjust_thread_count is not cleanup._ADJUST
                or cleanup.thread_impl._worker is not cleanup._WORKER
                or ThreadPoolExecutor.shutdown is not cleanup._SHUTDOWN
                or any(getattr(f, '__code__', None) is not code for f, code in cleanup._CODE_BINDINGS)):
            workers = 1
    except (ImportError, MemoryError, OSError):
        # A missing thread limit or OS module census only rules out pooling.
        workers = 1
    if workers == 1:
        if pair_workers is not None:
            return False
        return all(apply_tile(i) for i in range(1, chunks))
    if pair_workers is not None and not apply_tile(0):
        return False

    # One exclusively owned pool per call. Until submit() a genuine default
    # executor has no workers, so resources failing in setup require no drain.
    try:
        stop = Event()
        failures = [None] * workers
        pool = cleanup.own_default_executor(ThreadPoolExecutor(max_workers=workers))
    except MemoryError:
        return False

    def group(part):
        first = 1 + (chunks - 1) * part // workers
        last = 1 + (chunks - 1) * (part + 1) // workers
        try:
            for i in range(first, last):
                if stop.is_set() or not apply_tile(i):
                    stop.set()
                    return False
            return True
        except BaseException as error:
            failures[part] = error
            cleanup.publish_cancellation(stop)
            raise

    submitting = True
    try:
        futures = [pool.submit(group, part) for part in range(workers)]
        submitting = False
        pending = set(futures)
        while pending:
            _, pending = wait(pending, timeout=.01)
        ok = all([f.result() for f in futures])
    except BaseException as error:
        state = receipt = None
        resource = False
        evidence = error
        try:
            state = capture_exception_state(error)
            resource = type(error) is MemoryError or (submitting and _resource_error(error))
            # The registered workers still require their historical completion
            # proof. Only a qualified prelaunch refusal excludes the failed
            # thread from the helper's possible-omitted-worker check.
            if resource and _unstarted(pool, error):
                evidence = None
        except BaseException as diagnostic:
            # Failed classification cannot authorize replay. A new interrupt
            # still unwinds through the drain unless the primary is an interrupt.
            if not isinstance(diagnostic, Exception) and isinstance(error, Exception):
                raise
            resource = False
        finally:
            try:
                receipt, interrupt = cleanup.drain_owned_executor(pool, evidence, cancelled=stop)
            except BaseException as secondary:
                if state is not None:
                    note_cleanup_failure(error, secondary, 'Wide score worker drain was not established.')
        if receipt is None:
            # Outside the secondary handler, bare raise keeps the original
            # chain even when its diagnostic snapshot could not be allocated.
            if state is not None:
                restore_exception_state(error, state)
            raise
        note_cleanup_receipt(error, receipt, source='owned_executor')
        if not receipt['drained'] or not resource:
            raise
        if interrupt is not None:
            raise interrupt
        # A recoverable submission failure must not hide an unrelated error
        # already raised by a worker, including a submitted, unreturned future.
        for failure in failures:
            if failure is not None:
                raise failure
        # A saved traceback points back into this frame and retains all tile
        # buffers until cyclic GC. Drop both aliases before the scalar retry.
        state = evidence = apply_tile = None
        return False

    interrupt = _drain_default_executor(pool)
    if interrupt is not None:
        raise interrupt
    return ok


_TILE_DISPATCH_CODE = run_tiles.__code__
