"""Score two disjoint groups of existing dense Gaussian prediction batches."""

from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from functools import cache
from multiprocessing import parent_process
import sys
from threading import Barrier, current_thread, main_thread
import warnings

from joblib import cpu_count
from joblib.parallel import BACKENDS, get_active_backend
import numpy as np
from sklearn import config_context, get_config
from threadpoolctl import ThreadpoolController

from . import _prediction_norms as norms
from .kernel_utils import _ERRSTATE, _GETERR, _GETERRCALL, _stock_job_backend
from .prediction import _SINGLE_WORKER, supports_threaded_prediction_v1


_SHOWWARNING = getattr(warnings, '_showwarning_orig', warnings.showwarning)
_FORMATWARNING = getattr(warnings, '_formatwarning_orig', warnings.formatwarning)
_BACKENDS = tuple(BACKENDS[name] for name in ('loky', 'threading') if name in BACKENDS)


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


def _ready_pool(pool, controller):
    barrier = Barrier(2)
    try:
        probes = [pool.submit(_worker_ready, controller, barrier) for _ in range(2)]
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


def score_batches(model, query, original_query, prepared_kernel, scores, starts):
    """Return False to run the original serial loop with its prepared norms."""
    if (_SINGLE_WORKER.get() or current_thread() is not main_thread() or parent_process() is not None
            or type(query) is not np.ndarray or not query.flags.c_contiguous
            or not norms._same_dense_storage(query, original_query)
            or np.geterr is not _GETERR or np.geterrcall is not _GETERRCALL
            or np.errstate is not _ERRSTATE or np.geterrcall() is not None
            or not _standard_warning_output() or not _arithmetic_ok()
            or not supports_threaded_prediction_v1(model)):
        return False
    policy = np.geterr()
    backend, jobs = get_active_backend()
    if (policy['under'] != 'ignore' or any(v not in ('ignore', 'warn') for v in policy.values())
            or type(backend) not in _BACKENDS or not _stock_job_backend(backend)
            or backend.nesting_level != 0
            or (jobs is not None and (type(jobs) is not int or jobs != 1))
            or cpu_count() < 2 or not _bounded_readout(model)):
        return False
    config = get_config()
    if config['assume_finite']:
        return False
    try:
        controller = ThreadpoolController()
        if not _native_one(controller):
            return False
        pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix='dwd-aligned-predict')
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
        with pool:
            if not _ready_pool(pool, controller):
                return False
            first = pool.submit(copy_context().run, group, starts[:split])
            second = pool.submit(copy_context().run, group, starts[split:])
            # Observe exceptions in original block order.
            first.result()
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
