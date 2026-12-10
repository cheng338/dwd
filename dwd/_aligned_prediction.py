"""Score two disjoint groups of existing dense Gaussian prediction batches."""

from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from functools import cache
from inspect import getattr_static
from multiprocessing import parent_process
import sys
from threading import Barrier, current_thread, main_thread
import warnings

import numpy as np
from sklearn import config_context, get_config
from threadpoolctl import ThreadpoolController

from . import _prediction_norms as norms
from .kernel_utils import _ERRSTATE, _GETERR, _GETERRCALL
from .prediction import _SINGLE_WORKER, _supports_threaded_kernel, single_worker_prediction
from .runtime import available_worker_cpus, prediction_backend_allows_workers_v1


_SHOWWARNING = getattr(warnings, '_showwarning_orig', warnings.showwarning)
_FORMATWARNING = getattr(warnings, '_formatwarning_orig', warnings.formatwarning)


def _standard_warning_output():
    # catch_warnings(record=True) can replace the sink without changing showwarning.
    sink = getattr(warnings, '_showwarnmsg_impl', None)
    return (sys.stderr is sys.__stderr__ and not getattr(sys.flags, 'context_aware_warnings', False)
            and warnings.showwarning is _SHOWWARNING and warnings.formatwarning is _FORMATWARNING
            and getattr(sink, '__module__', None) == 'warnings'
            and getattr(sink, '__name__', None) == '_showwarnmsg_impl'
            and warnings.defaultaction != 'error'
            and all(type(rule) is tuple and len(rule) == 5 and type(rule[0]) is str
                    and rule[0] != 'error' for rule in warnings.filters))


def _native_one(controller):
    libs = controller.lib_controllers
    return (any(lib.user_api == 'blas' for lib in libs)
            and all(lib.user_api in ('blas', 'openmp') and lib.get_num_threads() == 1
                    for lib in libs))


@cache
def _windows_controlfp():
    import ctypes
    import sysconfig

    if sysconfig.get_platform() != 'win-amd64':
        return None
    try:
        read = ctypes.CDLL('ucrtbase.dll', winmode=0x800)._controlfp_s
    except (AttributeError, OSError):
        return None
    read.argtypes = [ctypes.POINTER(ctypes.c_uint), ctypes.c_uint, ctypes.c_uint]
    read.restype = ctypes.c_int
    return read


def _arithmetic_ok():
    if sys.platform == 'linux':
        # pthread_create inherits the creating thread's floating-point environment.
        return True
    if sys.platform != 'win32':
        return False
    import ctypes

    read = _windows_controlfp()
    if read is None:
        return False
    word = ctypes.c_uint()
    # Mask zero reads the x64 control word. Require masked exceptions, nearest
    # rounding and gradual underflow in the caller and both Windows workers.
    return read(ctypes.byref(word), 0, 0) == 0 and word.value == 0x0008001F


def _worker_ready(controller, barrier):
    barrier.wait()
    for lib in controller.lib_controllers:
        if lib.internal_api == 'openmp' and lib.get_num_threads() != 1:
            # OpenMP ICV is thread local. Never change a process-wide BLAS limit.
            lib.set_num_threads(1)
    return _native_one(controller) and _arithmetic_ok()


def _ready_pool(pool, controller, workers):
    barrier = Barrier(workers)
    try:
        probes = [pool.submit(_worker_ready, controller, barrier) for _ in range(workers)]
        return all(future.result() for future in probes)
    except (OSError, RuntimeError):
        return False
    finally:
        # A submission may fail after a worker has arrived at the barrier.
        barrier.abort()


def _score_block(model, query, prepared_kernel, scores, start, stop):
    kernel = prepared_kernel(query[start:stop])
    scores[start:stop] = model._kernel_decision_product(kernel)
    if not np.isfinite(scores[start:stop]).all():
        raise FloatingPointError('Nonfinite kernel decision values.')


def _bounded_readout(model):
    # Gaussian entries lie in [0,1]. Keep potential ordinary product or
    # intercept overflow and its warnings on the caller.
    weights = model.dual_coef_
    bound = sys.float_info.max / (8 * weights.size)
    return (np.max(weights) < bound and np.min(weights) > -bound
            and abs(float(model.intercept_[0])) < sys.float_info.max / 8)


def score_batches(model, query, original_query, prepared_kernel, scores, starts, *, worker_limit=None):
    """Return False to run the original serial loop with its prepared norms."""
    # Keep small multi-batch calls on the caller before worker admission.
    # Static lookup avoids invoking a fitted attribute's descriptor.
    basis = getattr_static(model, '_Xfit', None)
    if type(basis) is not np.ndarray or basis.ndim != 2:
        return False
    basis_rows, features = basis.shape
    pairs = starts.stop * basis_rows
    if pairs <= 8_192 and pairs * features <= 131_072:
        return False
    two_batches = len(starts) == 2
    if two_batches:
        tail = starts.stop - starts.step
        tail_pairs = tail * basis_rows
        # Even a short tail can require repairs against every training row.
        if 4 * tail <= starts.step and tail_pairs <= 128 and tail_pairs * features <= 16_384:
            return False
    scope = _SINGLE_WORKER.get()
    if ((scope and worker_limit is not scope)
            or current_thread() is not main_thread() or parent_process() is not None
            or type(query) is not np.ndarray or not query.flags.c_contiguous
            or not norms._same_dense_storage(query, original_query)
            or np.geterr is not _GETERR or np.geterrcall is not _GETERRCALL
            or np.errstate is not _ERRSTATE or np.geterrcall() is not None
            or not _standard_warning_output() or not _arithmetic_ok()
            or not _supports_threaded_kernel(model)):
        return False
    policy = np.geterr()
    if (policy['under'] != 'ignore' or any(v not in ('ignore', 'warn') for v in policy.values())
            or not prediction_backend_allows_workers_v1(require_single_job=True)
            or available_worker_cpus() < 2 or not _bounded_readout(model)):
        return False
    config = get_config()
    if config['assume_finite']:
        return False
    try:
        controller = ThreadpoolController()
        if not _native_one(controller):
            return False
        workers = 1 if two_batches else 2
        pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix='dwd-aligned-predict')
    except (OSError, RuntimeError, MemoryError):
        return False

    def group(block_starts):
        with np.errstate(call=None, **policy), config_context(**config):
            for start in block_starts:
                _score_block(model, query, prepared_kernel, scores, start,
                             min(start + starts.step, len(query)))

    split = len(starts) // 2
    first = second = None
    try:
        # A callback on the caller can reenter prediction while it waits.
        # Prevent a nested pool until every scoring thread has joined.
        with single_worker_prediction(), pool:
            if not _ready_pool(pool, controller, workers):
                return False
            if two_batches:
                second = pool.submit(copy_context().run, group, starts[split:])
                copy_context().run(group, starts[:split])
            else:
                first = pool.submit(copy_context().run, group, starts[:split])
                second = pool.submit(copy_context().run, group, starts[split:])
                first.result()
            # The first group has completed, so its exceptions take precedence.
            second.result()
    except MemoryError:
        # The pool has joined. Returning releases futures, tracebacks and
        # worker kernel buffers before the caller overwrites every score.
        return False
    finally:
        # Future.result() adds this frame to the exception traceback. Break
        # the frame -> future -> traceback cycle before a possible serial retry.
        first = second = None
    return True
