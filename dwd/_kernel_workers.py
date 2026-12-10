"""Resolve relative widths for standard joblib named-kernel dispatch."""

import contextlib
from inspect import getattr_static
from threading import current_thread, main_thread
from types import FunctionType, GetSetDescriptorType

import joblib
from joblib import _parallel_backends, parallel
from joblib.externals import loky
from sklearn.metrics import pairwise
from sklearn.utils import parallel as sklearn_parallel

from .runtime import available_worker_cpus


def joblib_definition(function, module, name):
    return (type(function) is FunctionType and function.__globals__ is vars(module)
            and function.__code__.co_qualname == name)


def _stock_factory_name(name):
    if type(name) is not str or type(parallel.BACKENDS) is not dict:
        return None
    kind = parallel.BACKENDS.get(name)
    if not any(kind is stock for stock in _BACKEND_TYPES):
        return None
    # A replacement constructor can allocate or register application state.
    for cls in kind.__mro__[:-1]:
        fields = vars(cls)
        if '__new__' in fields or '__setattr__' in fields:
            return None
        if '__init__' in fields and not joblib_definition(
                fields['__init__'], _parallel_backends, cls.__qualname__ + '.__init__'):
            return None
    return kind


_BACKEND_TYPES = (parallel.SequentialBackend, parallel.ThreadingBackend,
                  parallel.LokyBackend, parallel.MultiprocessingBackend)


def _backend_fields(kind, instance):
    # Read each class dictionary once. Joblib reads these three values from
    # the selected instance. Only ordinary scalar attributes can be observed
    # without invoking an application's descriptor or attribute hooks.
    nesting, threads, shared = None, False, False
    for cls in reversed(kind.__mro__[:-1]):
        fields = vars(cls)
        dictionary = fields.get('__dict__')
        if ('__getattribute__' in fields or '__getattr__' in fields
                or '__dict__' in fields and (type(dictionary) is not GetSetDescriptorType
                                             or dictionary.__objclass__ is not cls)):
            return None
        nesting = fields.get('nesting_level', nesting)
        threads = fields.get('uses_threads', threads)
        shared = fields.get('supports_sharedmem', shared)
    if type(nesting) not in (int, type(None)) or type(threads) is not bool or type(shared) is not bool:
        return None
    if instance is not None:
        fields = vars(instance)
        if type(fields) is not dict:
            return None
        nesting = fields.get('nesting_level', nesting)
        threads = fields.get('uses_threads', threads)
        shared = fields.get('supports_sharedmem', shared)
        if type(nesting) not in (int, type(None)) or type(threads) is not bool or type(shared) is not bool:
            return None
    return threads, shared


def safe_backend_lookup(*, require_stock_count=False):
    # get_active_backend creates the registered default before applying prefer
    # or require. Never perform an extra construction or descriptor read on an
    # application backend just to decide whether its worker count is standard.
    if not (joblib_definition(getattr(parallel, 'get_active_backend', None), parallel, 'get_active_backend')
            and joblib_definition(getattr(parallel, '_get_active_backend', None), parallel, '_get_active_backend')
            and joblib_definition(getattr(parallel, '_get_config_param', None), parallel, '_get_config_param')):
        return False
    defaults = parallel.default_parallel_config
    config = getattr(parallel._backend, 'config', defaults)
    if type(defaults) is not dict or type(config) is not dict:
        return False
    backend = config.get('backend')
    implicit = backend is None or backend is defaults.get('backend')
    if implicit:
        backend = _stock_factory_name(parallel.DEFAULT_BACKEND)
        if backend is None:
            return False
    elif not any(type(backend) is kind for kind in _BACKEND_TYPES):
        return False
    kind = backend if implicit else type(backend)
    fields = _backend_fields(kind, None if implicit else backend)
    if fields is None:
        return False
    threads, shared = fields
    prefer, require = config.get('prefer'), config.get('require')
    if prefer is defaults.get('prefer'):
        prefer = None
    if require is defaults.get('require'):
        require = None
    if ((prefer is not None and type(prefer) is not str)
            or (require is not None and type(require) is not str)
            or prefer not in (None, 'threads', 'processes') or require not in (None, 'sharedmem')):
        return False
    original_kind = kind
    if (require == 'sharedmem' and not shared) or (implicit and prefer == 'threads' and not threads):
        verbose = config.get('verbose')
        # Joblib compares verbosity before deciding whether an explicit
        # backend should print. Even an implicit selection can run custom
        # comparison code, and inspecting it would spend an extra call.
        if verbose is not defaults.get('verbose') and (type(verbose) is not int or not implicit and verbose >= 10):
            return False
        kind = _stock_factory_name(parallel.DEFAULT_THREAD_BACKEND)
        implicit = True
    elif implicit and prefer == 'processes' and threads:
        kind = _stock_factory_name(parallel.DEFAULT_PROCESS_BACKEND)
    if kind is None or not require_stock_count:
        return kind is not None
    # Constructing a stock backend and querying its worker count are separate
    # operations. An instance override or class descriptor owns its calls,
    # even when it returns the ordinary width on the first invocation.
    return ((kind is original_kind or _backend_fields(kind, None) is not None)
            and (implicit or 'effective_n_jobs' not in vars(backend))
            and joblib_definition(parallel.effective_n_jobs, parallel, 'effective_n_jobs')
            and joblib.effective_n_jobs is parallel.effective_n_jobs
            and getattr(pairwise, 'effective_n_jobs', None) is parallel.effective_n_jobs
            and _stock_count_method(kind))


def _stock_count_method(kind):
    if kind is parallel.MultiprocessingBackend and not joblib_definition(
            getattr_static(_parallel_backends.PoolManagerMixin, 'effective_n_jobs'), _parallel_backends,
            'PoolManagerMixin.effective_n_jobs'):
        return False
    owner = 'PoolManagerMixin' if kind is parallel.ThreadingBackend else kind.__name__
    return joblib_definition(getattr_static(kind, 'effective_n_jobs'), _parallel_backends,
                             owner + '.effective_n_jobs')


def stock_cpu_offset(backend):
    kind = type(backend)
    return (kind in (parallel.ThreadingBackend, parallel.LokyBackend, parallel.MultiprocessingBackend)
            and 'effective_n_jobs' not in vars(backend) and _stock_count_method(kind))


def relative_width(request, capacity):
    return max(1, capacity() + 1 + request)


def _process_fallback(backend):
    # Preserve the source location, filters and exception behavior of joblib's
    # nested-process warnings by leaving their emission to the real evaluator.
    if type(backend) not in (parallel.LokyBackend, parallel.MultiprocessingBackend):
        return False
    if _parallel_backends.mp is None:
        return False
    method = getattr_static(type(backend), 'in_main_thread')
    return ('in_main_thread' in vars(backend) or type(method) is not staticmethod
            or not joblib_definition(method.__func__, _parallel_backends, 'ParallelBackendBase.in_main_thread')
            or _parallel_backends.mp.current_process().daemon
            or (current_thread() is not main_thread() and backend.nesting_level != 0)
            or (type(backend) is parallel.MultiprocessingBackend
                and _parallel_backends.process_executor._CURRENT_DEPTH > 0))


def standard_dispatch_class(kind, modules, *, skip_count=False):
    if not isinstance(kind, type):
        return False
    for cls in kind.__mro__[:-1]:
        module = modules.get(cls.__module__)
        if module is None or vars(module).get(cls.__name__) is not cls:
            return False
        for name, method in vars(cls).items():
            if name in ('__dict__', '__weakref__') or (skip_count and name == 'effective_n_jobs'):
                continue
            if type(method) in (classmethod, staticmethod):
                method = method.__func__
            elif type(method) is property:
                method = method.fget
            if type(method) is not FunctionType:
                if callable(method) or hasattr(type(method), '__get__'):
                    return False
                continue
            if joblib_definition(method, contextlib, 'contextmanager.<locals>.helper'):
                method = method.__closure__[0].cell_contents
            if not joblib_definition(method, module, cls.__qualname__ + '.' + name):
                return False
    return True


def standard_named_resolver(backend):
    from . import _prediction_norms as norms
    from . import kernel_utils as ku

    return ((stock_cpu_offset(backend) or type(backend) is parallel.SequentialBackend
             and joblib_definition(getattr_static(type(backend), 'effective_n_jobs'), _parallel_backends,
                                   'SequentialBackend.effective_n_jobs'))
            and joblib_definition(parallel.effective_n_jobs, parallel, 'effective_n_jobs')
            and joblib_definition(parallel.get_active_backend, parallel, 'get_active_backend')
            and getattr(pairwise, 'effective_n_jobs', None) is parallel.effective_n_jobs
            and ku.pairwise_kernels is norms._PAIRWISE and norms._PAIRWISE_IMPLEMENTATION is not None
            and norms._EXECUTOR_IMPL is not None
            and joblib_definition(norms._PAIRWISE_IMPLEMENTATION, pairwise, 'pairwise_kernels')
            and joblib_definition(norms._EXECUTOR_IMPL, pairwise, '_parallel_pairwise')
            and getattr(pairwise, '_parallel_pairwise', None) is norms._EXECUTOR_IMPL)


def standard_named_executor():
    from joblib import logger

    return (getattr(pairwise, 'Parallel', None) is sklearn_parallel.Parallel
            and standard_dispatch_class(pairwise.Parallel, {sklearn_parallel.__name__: sklearn_parallel,
                                                            parallel.__name__: parallel,
                                                            logger.__name__: logger}))


def standard_named_thread_dispatch(*, skip_backend_count=False):
    threading = parallel.ThreadingBackend
    return (parallel.BACKENDS.get('threading') is threading
            and getattr_static(threading, '_pool', None) is None
            and standard_dispatch_class(threading, {_parallel_backends.__name__: _parallel_backends},
                                        skip_count=skip_backend_count)
            and standard_named_executor())


def named_relative_width(backend, request):
    # A substituted dispatcher or backend can observe the signed argument,
    # including when its own CPU-count policy would start several workers.
    if (safe_backend_lookup() and standard_named_resolver(backend)
            and type(backend) is not parallel.SequentialBackend
            and getattr(_parallel_backends, 'cpu_count', None) is loky.cpu_count
            and not _process_fallback(backend) and standard_named_thread_dispatch()):
        return 1 if backend.effective_n_jobs(n_jobs=2) == 1 else relative_width(request, available_worker_cpus)
    return None


def named_kernel_worker_count(request):
    import numpy as np
    from .kernel_utils import _PLAIN_INTEGER_TYPES, _stock_job_backend

    if not safe_backend_lookup():
        return None
    backend, inherited = parallel.get_active_backend()
    count = inherited if request is None else request
    if isinstance(count, np.integer) and id(type(count)) in _PLAIN_INTEGER_TYPES:
        count = int(count)
    if count is not None and (type(count) is not int or count == 0):
        return None
    if not _stock_job_backend(backend) or not standard_named_resolver(backend):
        return None
    if type(backend) is parallel.SequentialBackend or _parallel_backends.mp is None:
        return 1
    if count not in (None, 1) and _process_fallback(backend):
        return None
    if count is not None and count < 0:
        if (getattr(_parallel_backends, 'cpu_count', None) is not loky.cpu_count
                or not standard_named_thread_dispatch()):
            return None
        return 1 if backend.effective_n_jobs(n_jobs=2) == 1 else relative_width(count, available_worker_cpus)
    width = 1 if count == 1 else int(backend.effective_n_jobs(n_jobs=count))
    return width if width == 1 or standard_named_thread_dispatch() else None
