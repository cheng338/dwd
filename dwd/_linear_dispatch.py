"""Qualify the ordinary named linear kernel for fitted DWD classifiers."""

import numpy as np
import sys
import threading
from dis import get_instructions
from functools import partial
from inspect import currentframe, getattr_static
from multiprocessing import pool as mp_pool
from queue import SimpleQueue
from types import BuiltinMethodType, CellType, CodeType, FunctionType, MethodType
from weakref import ref
from joblib import _parallel_backends, parallel as joblib_parallel
from sklearn import config_context
from sklearn.metrics import pairwise
from sklearn.utils import gen_even_slices, parallel as sklearn_parallel
from sklearn.utils.parallel import Parallel, delayed
from ._kernel_replay import (
    BlockReplay, KernelHandoff, _class_slot, _stored_value, has_active_executor, native_batch_call, plain_worker_record,
)
from ._kernel_workers import joblib_definition
from ._named_executor import _compiled_body, _same_body
from ._validation import _PLAIN_INTEGER_TYPES


def _linear_kernel_bindings(*, snapshot=False, evaluator=None):
    """Finite standard-linear construction boundary, not a library attestation."""
    import sklearn.metrics.pairwise as pairwise
    import sklearn.utils.extmath as extmath
    import sklearn.utils.validation as validation
    from . import kernel_utils as ku
    from ._prediction_norms import _registered_sklearn_kernel
    if evaluator is None:
        evaluator = getattr(pairwise, 'linear_kernel', None) if snapshot else _registered_sklearn_kernel('linear')
    return (
        (getattr(ku, 'pairwise_kernels', None), pairwise, 'pairwise_kernels'),
        (getattr(pairwise, 'pairwise_kernels', None), pairwise, 'pairwise_kernels'),
        (evaluator, pairwise, 'linear_kernel'),
        (getattr(pairwise, 'linear_kernel', None), pairwise, 'linear_kernel'),
        (getattr(pairwise, 'check_pairwise_arrays', None), pairwise, 'check_pairwise_arrays'),
        (getattr(pairwise, 'safe_sparse_dot', None), extmath, 'safe_sparse_dot'),
        (getattr(extmath, 'safe_sparse_dot', None), extmath, 'safe_sparse_dot'),
        (getattr(pairwise, 'check_array', None), validation, 'check_array'),
        (getattr(validation, 'check_array', None), validation, 'check_array'),
    )


def _unwrapped_linear_sources(bindings):
    from ._prediction_norms import _source_function
    resolved = {}
    # Only ordinary installed sources can use the identity shortcut. A
    # forwarding function can retain its identity while its target changes.
    return tuple(fn if _source_function(fn, module, name, _resolved=resolved) else None
                 for fn, module, name in bindings)


def _linear_sources_ok(bindings, originals):
    from ._prediction_norms import _source_function
    resolved = {}
    return all(fn is not None and (
        fn is original or _source_function(
            fn, module, name, _resolved=resolved, _allow_forward=True))
        for (fn, module, name), original in zip(bindings, originals))


# Snapshot expected definitions without invoking the live registry at import.
_LINEAR_KERNEL_SOURCES = _unwrapped_linear_sources(_linear_kernel_bindings(snapshot=True))
_SELECTOR_WRAPPER_CODE = getattr(_LINEAR_KERNEL_SOURCES[0], '__code__', None)
_LAST_OBSERVED_LAYOUT = None, None


def _replay_target(function, original):
    """Follow only unconditional argument forwarders to the known implementation."""
    from ._prediction_norms import _forward_target
    target = function
    seen = set()
    while target is not original and type(target) is FunctionType and target not in seen:
        seen.add(target)
        target = _forward_target(target)
    return original if target is original else function


def observed_selector(dispatcher):
    """Reuse immutable source checks while resolving the live selector on every call."""
    from ._prediction_norms import _PAIRWISE, _PAIRWISE_IMPLEMENTATION, _exact_dispatch_layout, _source_implementation

    if dispatcher is not _PAIRWISE:
        return None, None
    selector = _PAIRWISE_IMPLEMENTATION
    wrapped = (dispatcher is _LINEAR_KERNEL_SOURCES[0] and dispatcher.__code__ is _SELECTOR_WRAPPER_CODE
               and selector is not None and (dispatcher is selector or (
                   getattr(dispatcher, '__wrapped__', None) is selector and 'func' in dispatcher.__code__.co_freevars
                   and dispatcher.__closure__[dispatcher.__code__.co_freevars.index('func')].cell_contents is selector)))
    if not wrapped:
        selector = _source_implementation(dispatcher, pairwise, 'pairwise_kernels')
    if selector is None:
        return None, None
    global _LAST_OBSERVED_LAYOUT
    code, layout = _LAST_OBSERVED_LAYOUT
    if selector.__code__ is not code:
        code = selector.__code__
        layout = _exact_dispatch_layout(code)
        _LAST_OBSERVED_LAYOUT = code, layout
    return selector, layout


def _standard_linear_dispatch(n_jobs, forwarded=()):
    from ._prediction_norms import _sklearn_dispatch_helper_ok
    bindings = _linear_kernel_bindings()
    return (_linear_sources_ok(bindings, _LINEAR_KERNEL_SOURCES)
            and _sklearn_dispatch_helper_ok(bindings[0][0], 'linear', n_jobs=n_jobs, forwarded=forwarded))


def _inherited_thread_executor(factory, original):
    # Registering a name-only subclass leaves joblib's execution unchanged.
    # A factory function, metaclass or subclass override may change the work.
    if factory is original:
        return original is not None
    metadata = {'__module__', '__doc__', '__firstlineno__', '__static_attributes__',
                '__abstractmethods__', '_abc_impl'}
    while (type(factory) is type(original) and isinstance(factory, type)
           and len(factory.__bases__) == 1 and vars(factory).keys() <= metadata):
        factory, = factory.__bases__
        if factory is original:
            return True
    return False


def _check_partitions(partitions, rows, plain_count):
    """Check the slices the kernel would evaluate for this batch."""
    covered = 0
    error = 'The worker count must partition every row once in order, with no empty slices.'
    for part in partitions:
        start, stop, step = part.indices(rows)
        if start != covered or stop <= start or step != 1:
            raise ValueError(error)
        if plain_count:
            return
        covered = stop
    if covered != rows:
        raise ValueError(error)


def _validate_without_tasks(partitions, rows, plain_count):
    """Check kernel slices lazily, after joblib validates pre-dispatch."""
    # Custom integer arithmetic can also raise after the last nonempty slice.
    _check_partitions(partitions, rows, plain_count)
    yield from ()


class _InlineKernel(Exception):
    pass


class _KernelGlobals(dict):
    # Resolve later helpers against the live sklearn bindings, even when an
    # application backend changes one while selecting its width.
    def __init__(self, namespace, builtins, **overrides):
        super().__init__(__builtins__=builtins, **overrides)
        self.namespace = namespace

    def __missing__(self, name):
        return self.namespace[name]


def bind_observed_selector(public, selector, executor_name, executor):
    """Keep sklearn's public validation and selector, replacing one executor lookup."""
    bindings = _KernelGlobals(selector.__globals__, selector.__builtins__, **{executor_name: executor})
    # Relative imports in older sklearn selectors read the actual globals
    # dictionary directly, bypassing the lazy lookup used for kernel helpers.
    for name in ('__name__', '__package__', '__spec__'):
        if name in selector.__globals__:
            bindings[name] = selector.__globals__[name]
    selected = FunctionType(selector.__code__, bindings, selector.__name__, selector.__defaults__, selector.__closure__)
    selected.__kwdefaults__ = selector.__kwdefaults__
    if public is selector:
        return selected
    if (getattr(public, '__wrapped__', None) is selector and 'func' in public.__code__.co_freevars
            and public.__closure__[public.__code__.co_freevars.index('func')].cell_contents is selector):
        closure = tuple(CellType(selected) if name == 'func' else cell
                        for name, cell in zip(public.__code__.co_freevars, public.__closure__))
        wrapped = FunctionType(public.__code__, public.__globals__, public.__name__, public.__defaults__, closure)
        wrapped.__kwdefaults__ = public.__kwdefaults__
        return wrapped
    return None


_PARALLEL_CALL = Parallel.__call__
_PARALLEL_CALL_CODE = (_PARALLEL_CALL.__code__
                       if joblib_definition(_PARALLEL_CALL, sklearn_parallel, 'Parallel.__call__') else None)
_CONFIGURE_BLOCK = ('_with_config', '_with_config_and_warning_filters')
_SUBMIT_FIELD = '_dwd_named_linear_submission'
_CLASS_DISPATCH = object()
_DISPATCH = getattr(Parallel, '_dispatch', None)
_DISPATCH_CODE = getattr(_DISPATCH, '__code__', None)
_BASE_CALL = joblib_parallel.Parallel.__call__
_SUPER = super
_THREADING = _parallel_backends.ThreadingBackend
_BACKEND_DICT = getattr_static(_THREADING, '__dict__')
_SUBMIT = getattr_static(_THREADING, 'submit', None)
_POOL_SUBMISSION = _compiled_body("""\
def submit(self, func, callback=None):
    'Reference documentation.'
    return self._get_pool().apply_async(
        _TracebackCapturingWrapper(func),
        (),
        callback=callback,
        error_callback=callback,
    )
""")
_SUBMIT_CODE = (_SUBMIT.__code__ if joblib_definition(_SUBMIT, _parallel_backends, 'PoolManagerMixin.submit')
                and _same_body(_SUBMIT.__code__, _POOL_SUBMISSION) else None)
_GET_POOL = getattr_static(_THREADING, '_get_pool', None)
_GET_POOL_CODE = (_GET_POOL.__code__ if joblib_definition(_GET_POOL, _parallel_backends, 'ThreadingBackend._get_pool')
                  else None)
_THREAD_POOL = mp_pool.ThreadPool
_POOL_APPLY = getattr_static(mp_pool.Pool, 'apply_async', None)
_QUEUE_SUBMISSION = _compiled_body("""\
def apply_async(self, func, args=(), kwds={}, callback=None, error_callback=None):
    'Reference documentation.'
    self._check_running()
    result = ApplyResult(self, callback, error_callback)
    self._taskqueue.put(([(result._job, 0, func, args, kwds)], None))
    return result
""")
_POOL_APPLY_CODE = (_POOL_APPLY.__code__ if joblib_definition(_POOL_APPLY, mp_pool, 'Pool.apply_async')
                    and _same_body(_POOL_APPLY.__code__, _QUEUE_SUBMISSION) else None)
_JOBLIB_UTILS = sys.modules.get('joblib._utils')
_TRACEBACK_WRAPPER = getattr(_JOBLIB_UTILS, '_TracebackCapturingWrapper', None)


def _traceback_method_code(name):
    method = vars(_TRACEBACK_WRAPPER).get(name) if type(_TRACEBACK_WRAPPER) is type else None
    return (method.__code__ if joblib_definition(method, _JOBLIB_UTILS, '_TracebackCapturingWrapper.' + name)
            else None)


_TRACEBACK_INIT_CODE = _traceback_method_code('__init__')
_TRACEBACK_CALL_CODE = _traceback_method_code('__call__')


def _native_traceback_call(wrapper, batch):
    if (type(wrapper) is not _TRACEBACK_WRAPPER or _TRACEBACK_CALL_CODE is None
            or _TRACEBACK_INIT_CODE is None or not plain_worker_record(wrapper)):
        return None
    fields = vars(_TRACEBACK_WRAPPER)
    if (_traceback_method_code('__init__') is _TRACEBACK_INIT_CODE
            and _traceback_method_code('__call__') is _TRACEBACK_CALL_CODE
            and getattr_static(wrapper, 'func', None) is batch):
        return fields['__call__']
    return None


def _joblib_method_code(name):
    method = getattr(joblib_parallel.Parallel, name, None)
    return method.__code__ if joblib_definition(method, joblib_parallel, 'Parallel.' + name) else None


_BASE_CALL_CODE = _joblib_method_code('__call__')
_NATIVE_DISPATCH_CODE = _joblib_method_code('_dispatch')
_SERIAL_OUTPUT_CODE = _joblib_method_code('_get_sequential_output')
_SERIAL_BATCH_CODES = tuple(code for code in getattr(_SERIAL_OUTPUT_CODE, 'co_consts', ())
                            if type(code) is CodeType and code.co_name in ('<lambda>', '<genexpr>'))


def _submission_dispatch():
    """Redirect only the live backend.submit lookup in joblib's installed dispatch."""
    if not joblib_definition(_DISPATCH, joblib_parallel, 'Parallel._dispatch'):
        return None
    instructions = list(get_instructions(_DISPATCH))
    uses = [i for i, operation in enumerate(instructions) if operation.argval == '_backend']
    if len(uses) != 1 or uses[0] + 1 >= len(instructions):
        return None
    load, method = instructions[uses[0]:uses[0] + 2]
    if load.opname != 'LOAD_ATTR' or method.opname not in ('LOAD_ATTR', 'LOAD_METHOD') or method.argval != 'submit':
        return None
    names = tuple(_SUBMIT_FIELD if name == '_backend' else name for name in _DISPATCH_CODE.co_names)
    return FunctionType(_DISPATCH_CODE.replace(co_names=names), _DISPATCH.__globals__, _DISPATCH.__name__,
                        _DISPATCH.__defaults__, _DISPATCH.__closure__)


_SUBMISSION_DISPATCH = _submission_dispatch()


def _submit_call_offsets():
    """Find the actual submit CALL, including its interpreter cache offsets."""
    def reference(self, batch, batch_tracker):
        return self._backend.submit(batch, callback=batch_tracker)

    if _NATIVE_DISPATCH_CODE is None:
        return range(0)
    sample = list(get_instructions(reference))
    first = next(i for i, op in enumerate(sample) if op.argval == 'submit')
    # Match the compiler's argument loads and call convention for this version.
    pattern = [(op.opname, op.argval) for op in sample[first:-1]]
    ops = list(get_instructions(_NATIVE_DISPATCH_CODE))
    matches = [i + len(pattern) for i in range(len(ops) - len(pattern))
               if [(op.opname, op.argval) for op in ops[i:i + len(pattern)]] == pattern]
    if len(matches) != 1 or pattern[-1][0] not in ('CALL', 'CALL_KW'):
        return range(0)
    end = matches[0]
    return range(ops[end - 1].offset, ops[end].offset)


_SUBMIT_OFFSETS = _submit_call_offsets()


def _submission_owner(actual, executor):
    if actual is executor:
        return True
    owner = _stored_value(actual, joblib_parallel.Parallel, 'replay_owner')
    return owner is not None and owner is executor and not has_active_executor(actual)


def submitting_kernel_batch(executor, batch):
    """Recognize the actual batch passed to the active joblib submit call."""
    frame = None
    redirected = getattr(_SUBMISSION_DISPATCH, '__code__', None)
    try:
        frame = currentframe()
        while frame is not None:
            if (frame.f_globals is vars(joblib_parallel)
                    and (frame.f_code is _NATIVE_DISPATCH_CODE or frame.f_code is redirected)):
                # A nested dispatch owns its own batch, even on the same thread.
                return (frame.f_lasti in _SUBMIT_OFFSETS and frame.f_locals.get('batch') is batch
                        and _submission_owner(frame.f_locals.get('self'), executor))
            frame = frame.f_back
        return False
    except (RuntimeError, PermissionError):
        return False
    finally:
        del frame


def _native_dispatch(executor, binding):
    """Accept the original dispatch even when the executor has saved its bound method."""
    if _DISPATCH_CODE is None or _DISPATCH.__code__ is not _DISPATCH_CODE:
        return False
    if binding is not _CLASS_DISPATCH:
        if type(binding) is not MethodType or binding.__self__ is not executor:
            return False
        if binding.__func__ is not _replay_dispatch_batch:
            return binding.__func__ is _DISPATCH
    # A saved replay binding also delegates to the current class method.
    return _class_slot(type(executor), '_dispatch') is _DISPATCH


def _ordinary_replay_pool(executor):
    from joblib import logger
    from ._kernel_workers import standard_dispatch_class

    return (_inherited_thread_executor(type(executor), Parallel)
            and getattr(Parallel.__call__, '__code__', None) is _PARALLEL_CALL_CODE
            and _native_dispatch(executor, vars(executor).get('_dispatch', _CLASS_DISPATCH))
            and _thread_backend(executor._backend)
            and standard_dispatch_class(Parallel, {sklearn_parallel.__name__: sklearn_parallel,
                                                   joblib_parallel.__name__: joblib_parallel, logger.__name__: logger}))


def _native_backend_method(backend, name, method, code, pending):
    if code is None or method.__code__ is not code:
        return False
    # Configuration can remove an instance assignment before joblib submits.
    if pending and getattr_static(type(backend), name, None) is method:
        return True
    binding = getattr_static(backend, name, None)
    if type(binding) is MethodType:
        return binding.__self__ is backend and binding.__func__ is method
    return binding is method and name not in vars(backend)


def _thread_backend(backend):
    kind = type(backend)
    return (type(kind) is type(_THREADING) and _THREADING in kind.__mro__
            and getattr_static(kind, '__getattribute__') is object.__getattribute__
            and getattr_static(kind, '__getattr__', None) is None
            and getattr_static(kind, '__setattr__') is object.__setattr__
            and getattr_static(kind, '__dict__') is _BACKEND_DICT)


def _native_pool_width(backend):
    width = getattr_static(backend, '_n_jobs', None)
    kind = type(width)
    if id(kind) in _PLAIN_INTEGER_TYPES:
        return True
    if not issubclass(kind, int):
        return False
    # Read the instance's numeric slots without invoking its metaclass.
    mro = type.__dict__['__mro__'].__get__(kind)
    namespaces = tuple(type.__dict__['__dict__'].__get__(base) for base in mro)
    missing = object()

    def slot(name):
        return next((fields[name] for fields in namespaces if name in fields), missing)

    # Pool validates processes < 1, then starts range(processes - len(pool))
    # workers. Inherited int subtraction returns a plain int for that range.
    if slot('__lt__') is not int.__lt__ or slot('__sub__') is not int.__sub__:
        return False
    if getattr_static(type(backend), '_n_jobs', None) is width and slot('__get__') is not missing:
        # A class descriptor can supply a different value or change the pool.
        return '_n_jobs' in vars(backend) and slot('__set__') is missing and slot('__delete__') is missing
    return True


def _ordinary_backend(backend, *, pending=False):
    if (not _thread_backend(backend)
            or not _native_backend_method(backend, 'submit', _SUBMIT, _SUBMIT_CODE, pending)
            or not _native_backend_method(backend, '_get_pool', _GET_POOL, _GET_POOL_CODE, pending)):
        return False
    threading = _THREAD_POOL
    pool = getattr_static(backend, '_pool', None)
    if pool is not None and type(pool) is not threading:
        return False
    if pending or pool is not None:
        return True
    return getattr(_parallel_backends, 'ThreadPool', None) is threading and _native_pool_width(backend)


class _WorkerBatch:
    """Expose replay tasks only inside the stock batch's worker call."""

    def __init__(self, batch, replay):
        self.batch = batch
        self.replay = replay

    def __getattr__(self, name):
        return getattr(self.batch, name)

    @property
    def items(self):
        return self

    def __iter__(self):
        # Joblib opens the source inside its worker context. An error from
        # opening it must reach that caller with its original exception chain.
        return map(self.replay.worker_task, self.batch.items)

    def __call__(self):
        call = native_batch_call(self.batch)
        if call is not None:
            # All earlier observers saw the batch's original items. Read those
            # items after the stock worker enters its nested joblib context.
            return call(self)
        return self.batch()


class _TracebackCall:
    """Read live wrapper state while substituting its qualified worker call."""

    def __init__(self, wrapper, func):
        self.wrapper = wrapper
        self.func = func

    def __getattr__(self, name):
        return getattr(self.wrapper, name)


class _WorkerTraceback:
    """Keep the original batch on joblib's wrapper until its actual worker call."""

    def __init__(self, wrapper, batch, replay):
        self.wrapper = wrapper
        self.batch = ref(batch)
        self.replay = replay

    def __getattr__(self, name):
        return getattr(self.wrapper, name)

    @property
    def func(self):
        return self.wrapper.func

    @func.setter
    def func(self, value):
        self.wrapper.func = value

    @func.deleter
    def func(self):
        del self.wrapper.func

    def __call__(self, **options):
        batch = self.batch()
        if batch is not None:
            call = _native_traceback_call(self.wrapper, batch)
            if call is not None:
                return call(_TracebackCall(self.wrapper, _WorkerBatch(batch, self.replay)), **options)
            del batch
        return self.wrapper(**options)


def _executor_class_method(executor, name):
    value = _class_slot(type(executor), name)
    descriptor = getattr(type(value), '__get__', None)
    return descriptor(value, executor, type(executor)) if descriptor is not None else value


def _replay_dispatch_batch(executor, batch):
    # Keep the method function alive for WeakMethod users. Once the run
    # ends, a saved binding delegates to the executor's current class method.
    scope = vars(executor).get(_SUBMIT_FIELD)
    if type(scope) is _ReplaySubmission and scope.replay is not None:
        binding = scope.previous_dispatch
        if _native_dispatch(executor, binding):
            return _SUBMISSION_DISPATCH(executor, batch)
        if binding is not _CLASS_DISPATCH and binding.__func__ is _DISPATCH:
            return binding(batch)
    return _executor_class_method(executor, '_dispatch')(batch)


def _native_serial_input(executor, tasks):
    """Check who is pulling the configured input, independently of who reads the results."""
    code = _SERIAL_OUTPUT_CODE
    if code is None or not code.co_argcount or vars(executor).get('_original_iterator') is not tasks:
        return False
    frame = None
    try:
        frame = currentframe()
        # The first pull initializes configured_tasks. Later pulls can pass
        # through its map callback before reaching the same consumer.
        for _ in range(2):
            frame = frame.f_back if frame is not None else None
        if frame is not None and frame is tasks.gi_frame:
            frame = frame.f_back
        # With batch_size > 1 joblib's own lambda and generator can sit
        # between the input iterator and its native serial loop.
        while (frame is not None and frame.f_globals is vars(joblib_parallel)
               and any(frame.f_code is nested for nested in _SERIAL_BATCH_CODES)):
            frame = frame.f_back
        return (frame is not None and frame.f_code is code and frame.f_globals is vars(joblib_parallel)
                and frame.f_locals.get(code.co_varnames[0]) is executor)
    except (RuntimeError, PermissionError):
        return False
    finally:
        del frame


def _live_global(function, name):
    if name in function.__globals__:
        return function.__globals__[name]
    if name in function.__builtins__:
        return function.__builtins__[name]
    raise NameError(f"name '{name}' is not defined")


def _replay_binding(function, **overrides):
    bindings = _KernelGlobals(function.__globals__, function.__builtins__, **overrides)
    bound = FunctionType(function.__code__, bindings, function.__name__, function.__defaults__, function.__closure__)
    bound.__kwdefaults__ = function.__kwdefaults__
    return bound


def _stock_queue_method(method, queue, name):
    return (type(queue) is SimpleQueue and type(method) is BuiltinMethodType
            and method.__self__ is queue and method.__name__ == name)


def _stock_thread(thread, kind):
    if (type(thread) is not kind or getattr_static(kind, '__getattribute__') is not object.__getattribute__
            or getattr_static(kind, '__getattr__', None) is not None):
        return False
    # A worker can advertise the standard target and arguments while its run
    # or bootstrap method substitutes a different queue before invoking them.
    return all(joblib_definition(getattr_static(thread, name, None), threading, 'Thread.' + name)
               for name in ('run', '_bootstrap', '_bootstrap_inner'))


def _stock_queue_workers(pool, queue, put):
    # Pool starts a dispatcher thread which forwards work from the submission
    # queue to a second queue read by the workers. Qualify its actual target
    # and bound destination; a backend can install a tracer at either stage.
    if not _stock_queue_method(put, queue, 'put'):
        return False
    handler = getattr_static(pool, '_task_handler', None)
    workers = getattr_static(pool, '_pool', None)
    if not _stock_thread(handler, threading.Thread) or type(workers) is not list or not workers:
        return False
    target = getattr_static(handler, '_target', None)
    args = getattr_static(handler, '_args', None)
    incoming = getattr_static(pool, '_inqueue', None)
    if (not joblib_definition(target, mp_pool, 'Pool._handle_tasks')
            or type(args) is not tuple or len(args) < 2 or args[0] is not queue
            or not _stock_queue_method(args[1], incoming, 'put')):
        return False
    from multiprocessing.dummy import DummyProcess
    for worker in workers:
        if not _stock_thread(worker, DummyProcess):
            return False
        target = getattr_static(worker, '_target', None)
        args = getattr_static(worker, '_args', None)
        if (not joblib_definition(target, mp_pool, 'worker')
                or type(args) is not tuple or not args or args[0] is not incoming):
            return False
    return True


def _enqueue_worker(pool, batch, wrapped, callback, replay, options):
    # Preserve the verified Pool.apply_async order. Result construction can
    # select a different queue. Resolve its real put method exactly once.
    pool._check_running()
    result = _live_global(_POOL_APPLY, 'ApplyResult')(pool, callback, callback)
    queue = pool._taskqueue
    put = queue.put
    job = result._job
    if _stock_queue_workers(pool, queue, put):
        wrapped = _WorkerTraceback(wrapped, batch, replay)
    put(([(job, 0, wrapped, (), options)], None))
    return result


def _submit_worker(backend, batch, callback, submission):
    # Match the verified joblib expression's evaluation order. Either lookup
    # can run application code that changes a later binding.
    get_pool = backend._get_pool
    pool = get_pool()
    apply = pool.apply_async
    factory = _live_global(_SUBMIT, '_TracebackCapturingWrapper')
    wrapped = factory(batch)
    if (type(get_pool) is MethodType and get_pool.__self__ is backend and get_pool.__func__ is _GET_POOL
            and _GET_POOL.__code__ is _GET_POOL_CODE and type(pool) is _THREAD_POOL
            and type(apply) is MethodType and apply.__self__ is pool and apply.__func__ is _POOL_APPLY
            and _POOL_APPLY_CODE is not None and _POOL_APPLY.__code__ is _POOL_APPLY_CODE
            and factory is _TRACEBACK_WRAPPER and _native_traceback_call(wrapped, batch) is not None):
        submission.pool = pool
        defaults = _POOL_APPLY.__defaults__
        if type(defaults) is tuple and len(defaults) == 4:
            return _enqueue_worker(pool, batch, wrapped, callback, submission.replay, defaults[1])
    return apply(wrapped, (), callback=callback, error_callback=callback)


class _ReplaySubmission:
    """Resolve the real submitter after joblib creates and registers its tracker."""

    def __init__(self, executor, replay):
        self.executor = executor
        self.replay = replay
        self.pool = None
        self.dispatch_batch = MethodType(_replay_dispatch_batch, executor)
        self.previous_dispatch = _CLASS_DISPATCH

    @property
    def submit(self):
        backend = self.executor._backend
        submit = backend.submit
        if (self.replay is None or type(submit) is not MethodType or submit.__self__ is not backend
                or submit.__func__ is not _SUBMIT
                or not _ordinary_backend(backend)):
            return submit

        def native(batch, *args, **kwargs):
            # Configuration can provide an already running pool. Its workers
            # may have captured application callbacks that their current
            # attributes no longer reveal. Leave that pool its original jobs.
            existing = getattr_static(backend, '_pool', None)
            if existing is not None and existing is not self.pool:
                return submit(batch, *args, **kwargs)
            if (self.replay is not None and _SUBMIT.__code__ is _SUBMIT_CODE
                    and not args and kwargs.keys() == {'callback'} and native_batch_call(batch) is not None):
                items = getattr_static(batch, 'items', None)
                # Leave opaque records for joblib's worker to unpack once.
                # A writer or its options can change after queue admission.
                if ((type(items) is not list and type(items) is not tuple)
                        or any(type(task) is not tuple or len(task) != 3
                               or self.replay.owns(*task) for task in items)):
                    return _submit_worker(backend, batch, kwargs['callback'], self)
            result = submit(batch, *args, **kwargs)
            if existing is None:
                self.pool = getattr_static(backend, '_pool', None)
            return result
        return native

    def run(self, tasks, hooks):
        executor = self.executor
        fields = vars(executor)
        if _class_slot(type(executor), _SUBMIT_FIELD) is not None or _SUBMIT_FIELD in fields:
            return _replay_binding(Parallel.__call__, **hooks)(executor, tasks)
        dispatch = Parallel.__call__
        if '__class__' not in dispatch.__code__.co_freevars:
            return _replay_binding(dispatch, **hooks)(executor, tasks)
        owner = dispatch.__closure__[dispatch.__code__.co_freevars.index('__class__')]

        def parent(*args):
            provider = _live_global(dispatch, 'super')
            # Sklearn calls super().__call__ with the original configured
            # iterable. Preserve the real provider and the parent it selected.
            base = provider(owner.cell_contents, executor) if provider is _SUPER and not args else provider(*args)
            return partial(self._joblib_call, base.__call__)

        try:
            return _replay_binding(dispatch, super=parent, **hooks)(executor, tasks)
        finally:
            self.replay = None
            self.pool = None
            if fields.get('_dispatch') is self.dispatch_batch:
                if self.previous_dispatch is _CLASS_DISPATCH:
                    del fields['_dispatch']
                else:
                    fields['_dispatch'] = self.previous_dispatch
            if fields.get(_SUBMIT_FIELD) is self:
                del fields[_SUBMIT_FIELD]

    def _joblib_call(self, method, configured):
        executor = self.executor
        if (type(method) is not MethodType or method.__self__ is not executor or method.__func__ is not _BASE_CALL
                or _BASE_CALL.__code__ is not _BASE_CALL_CODE):
            return method(configured)

        def configured_tasks():
            fields = vars(executor)
            binding = fields.get('_dispatch', _CLASS_DISPATCH)
            if (fields.get('_calling') is True and self.replay is not None
                    and not _native_serial_input(executor, tasks)
                    and _native_dispatch(executor, binding)
                    and _ordinary_backend(executor._backend, pending=True)
                    and fields.setdefault(_SUBMIT_FIELD, self) is self):
                self.previous_dispatch = binding
                fields['_dispatch'] = self.dispatch_batch
            # A custom sequential consumer can delegate individual blocks to
            # joblib and pull the next configured task itself, in either order.
            def hand_over(task):
                if self.replay is not None and _native_serial_input(executor, tasks):
                    return self.replay.worker_task(task)
                return task

            # A map releases each return value to its consumer. A local held
            # across a yield would postpone a callback on the original task.
            yield from map(hand_over, configured)

        tasks = configured_tasks()
        return method(tasks)


class _ReplayWriterGlobals(_KernelGlobals):
    """Keep native delayed inputs and bind the selected worker at the chosen handoff."""

    def __init__(self, executor, threaded, restored, **overrides):
        from .prediction import _KERNEL_REPLAY
        super().__init__(executor.__globals__, executor.__builtins__, **overrides)
        self.replay = BlockReplay(threaded[0], restored)
        self.scoped = _KERNEL_REPLAY.get()
        self.handoff = None if self.scoped else KernelHandoff(self.replay)

    def __missing__(self, name):
        value = self.namespace[name]
        if name == 'Parallel':
            return partial(self._parallel, value)
        if name == 'delayed' and self.handoff is not None:
            return partial(self.handoff.delayed, value)
        return value

    def _parallel(self, constructor, /, *args, **options):
        executor = constructor(*args, **options)

        def run(tasks):
            call = _class_slot(type(executor), '__call__')
            if self.handoff is not None:
                self.handoff.executor = executor
            if (call is not _PARALLEL_CALL or _PARALLEL_CALL_CODE is None
                    or call.__code__ is not _PARALLEL_CALL_CODE):
                if self.scoped:
                    return executor(self.replay.unconfigured_tasks(tasks))
                self.handoff.capture_raw = True
                self.handoff.input_tasks = tasks
                with self.handoff:
                    return executor(tasks)

            after_configuration = self.replay.block if self.scoped else self.handoff.configured

            def bind(name):
                def configure(original, /, *args, **kwargs):
                    return after_configuration(_live_global(call, name)(original, *args, **kwargs))
                return configure

            hooks = {name: bind(name) for name in _CONFIGURE_BLOCK if name in call.__globals__}
            if self.scoped:
                return _replay_binding(call, **hooks)(executor, tasks)
            with self.handoff:
                tasks = self.handoff.observe_inputs(tasks)
                if _SUBMISSION_DISPATCH is not None and _ordinary_replay_pool(executor):
                    return _ReplaySubmission(executor, self.handoff).run(tasks, hooks)
                return _replay_binding(call, **hooks)(executor, tasks)

        return run


def _public_sparse_batch(estimator, query):
    from sklearn.utils import check_array
    from ._sparse_features import promote_kernel_query

    query = promote_kernel_query(query, estimator._Xfit)
    return check_array(query, dtype=estimator._prediction_input_dtype, accept_sparse='csr')


def _standard_threads():
    from joblib import _parallel_backends
    from . import kernel_utils as ku
    from ._kernel_workers import joblib_definition, standard_named_executor

    jobs = ku._joblib_parallel
    factories = getattr(jobs, 'BACKENDS', None)
    threading = getattr(jobs, 'ThreadingBackend', None)
    if (type(factories) is not dict or threading not in ku._JOB_COUNTS
            or not _inherited_thread_executor(factories.get('threading'), threading)
            or getattr(pairwise, 'Parallel', None) is not Parallel
            or getattr(pairwise, 'delayed', None) is not delayed
            or getattr(pairwise, 'gen_even_slices', None) is not gen_even_slices
            or not standard_named_executor()):
        return False
    # Registration may retain the original class and replace a method on it.
    # Task submission and execution must still implement ordinary joblib.
    for name in ('configure', 'submit', 'apply_async', 'effective_n_jobs'):
        for owner in threading.__mro__:
            if name in vars(owner):
                if not joblib_definition(vars(owner)[name], _parallel_backends, owner.__qualname__ + '.' + name):
                    return False
                break
    return True


def _check_threaded_batch(rows, request):
    # The first real lookup has selected the threaded branch. Sklearn now
    # constructs Parallel, then resolves the width again for slicing.
    executor = Parallel(backend='threading', n_jobs=request)
    count = pairwise.effective_n_jobs(request)
    _validate_threaded_batch(executor, rows, count, gen_even_slices(rows, count))


def _validate_threaded_batch(executor, rows, count, partitions):
    kind = type(count)
    if kind is np.ndarray and count.ndim == 0:
        kind = count.dtype.type
    plain_count = id(kind) in _PLAIN_INTEGER_TYPES
    # For ordinary widths, joblib's default pre-dispatch is small. Let
    # joblib itself validate all other counts and pre-dispatch limits.
    if plain_count and 1 <= executor.n_jobs <= 64:
        with executor:
            _check_partitions(partitions, rows, plain_count)
    else:
        executor.verbose = 0
        executor(_validate_without_tasks(partitions, rows, plain_count))


def _thread_selection():
    """Identify allocations where constructing Parallel cannot call application code."""
    from . import kernel_utils as ku
    from ._kernel_workers import safe_backend_lookup
    jobs = ku._joblib_parallel
    defaults = jobs.default_parallel_config
    config = getattr(jobs._backend, 'config', defaults)
    if type(config) is not dict or type(defaults) is not dict:
        return 'delegate'
    backend = config.get('backend')
    safe = safe_backend_lookup(require_stock_count=True)
    if not safe and (backend is None or backend is defaults.get('backend')):
        # A default factory can re-register the threading backend during
        # *any* activation, including the one inside Parallel.__init__.
        return 'delegate'
    if safe and all(type(key) is str and (key == 'backend' or value is defaults.get(key)
                    or type(value) in (int, str, bool, float, type(None))) for key, value in config.items()):
        return 'fixed'
    return 'observe'


def _observe_thread_tasks(bindings, namespace, evaluator, threaded, inline):
    # The installed executor evaluates its outer partition iterator before
    # calling Parallel. Observe the actual executor and iterator at that
    # boundary, after the application's second worker-count lookup.
    def slices(rows, count):
        nonlocal partition
        iterable = namespace['gen_even_slices'](rows, count)
        partition = rows, count, iterable
        return iterable

    def construct(*args, **kwargs):
        executor = namespace['Parallel'](*args, **kwargs)

        def run(tasks):
            from . import kernel_utils as ku
            from ._named_executor import _writer_ok
            if (partition is not None and type(executor) is Parallel and _standard_threads()
                    and _inherited_thread_executor(type(executor._backend), ku._joblib_parallel.ThreadingBackend)
                    and not vars(executor._backend).keys() & {'submit', 'apply_async', 'effective_n_jobs', 'configure'}
                    and _writer_ok(namespace, threaded[0], threaded[2], ())
                    and _linear_sources_ok(_linear_kernel_bindings(evaluator=evaluator), _LINEAR_KERNEL_SOURCES)):
                _validate_threaded_batch(executor, *partition)
                raise inline
            return executor(tasks)

        return run

    partition = None
    bindings.update(Parallel=construct, gen_even_slices=slices)


def _stock_resolver():
    from . import kernel_utils as ku
    from ._named_executor import stock_resolver
    resolver = getattr(pairwise, 'effective_n_jobs', None)
    return resolver is ku._IMPORTED_JOB_COUNT and stock_resolver(resolver)


def fixed_inline_batches(estimator):
    """Prove that ordinary query slices share one fixed serial dispatch."""
    import sys
    from . import kernel_utils as ku
    from ._kernel_workers import safe_backend_lookup, standard_named_resolver

    monitor = getattr(sys, 'monitoring', None)
    if (np.geterrcall() is not None or sys.gettrace() is not None or sys.getprofile() is not None
            or (monitor is not None and any(monitor.get_tool(i) is not None for i in range(6)))
            or not _stock_resolver() or not _standard_linear_dispatch(1)):
        return False
    if (estimator.kernel_kws_ or {}).get('n_jobs') is not None:
        return True
    if not safe_backend_lookup(require_stock_count=True):
        return False
    backend, inherited = ku._joblib_parallel.get_active_backend()
    return ((inherited is None or type(inherited) is int and inherited == 1)
            and ku._stock_job_backend(backend) and standard_named_resolver(backend)
            and backend.effective_n_jobs(n_jobs=inherited) == 1)


def observed_centered_kernel(estimator, query, *, exact_sparse=False):
    """Resolve this batch once; return None only for verified centered arithmetic."""
    from . import kernel_utils as ku
    from ._kernel_workers import named_kernel_worker_count, safe_backend_lookup
    from ._named_executor import cached_executor_layouts
    from ._prediction_norms import _EXECUTOR_IMPL, _registered_sklearn_kernel, _sklearn_dispatch_helper_ok

    executor = getattr(pairwise, '_parallel_pairwise', None)
    if estimator._standard_mean_kernel() and _stock_resolver():
        options = estimator.kernel_kws_ or {}
        explicit = options.get('n_jobs')
        if explicit is not None and _standard_linear_dispatch(1):
            return None
        request = ku._kernel_job_request(explicit)
        layout = (cached_executor_layouts(executor.__code__)
                  if executor is not None and executor is _EXECUTOR_IMPL else (None, None, False))
        if (layout[2] and _sklearn_dispatch_helper_ok(ku.pairwise_kernels, 'linear', n_jobs=1)):
            # Like sklearn, retain the selected evaluator before asking the
            # backend for its width. Verify its live numerical helpers after.
            evaluator = _registered_sklearn_kernel('linear')
            return _observe_installed_kernel(estimator, query, request, executor, evaluator, layout[1], exact_sparse)
        # A modified threaded branch can coexist with the installed serial
        # branch. Only a provable width may bypass that function.
        if (layout[0] is not None and safe_backend_lookup(require_stock_count=True)
                and named_kernel_worker_count(request) == 1 and _standard_linear_dispatch(1)):
            return None
    if exact_sparse:
        query = _public_sparse_batch(estimator, query)
    return estimator._compute_kernel(query)


def _observe_installed_kernel(estimator, query, request, executor, evaluator, threaded, exact_sparse):
    from ._named_executor import _writer_ok
    namespace = executor.__globals__
    code = executor.__code__
    # The installed normalizer only inspects the types/dtypes of these plain
    # numerical arrays. Avoid allocating a function and raising an exception
    # on the ordinary serial path. Caller arrays run its actual preamble.
    plain = type(query) is np.ndarray and query.dtype.kind in 'biufMm'
    observe_tasks = False

    def selected_width():
        nonlocal observe_tasks
        serial = namespace['effective_n_jobs'](request) == 1
        # Backend lookup can rebind the evaluator's helpers or replace the
        # named thread executor. Inspect what this selected path would use.
        if _linear_sources_ok(_linear_kernel_bindings(evaluator=evaluator), _LINEAR_KERNEL_SOURCES):
            if serial:
                return None
            if _standard_threads() and _writer_ok(namespace, threaded[0], threaded[2], ()):
                selection = _thread_selection()
                if selection == 'fixed':
                    _check_threaded_batch(query.shape[0], request)
                    return None
                observe_tasks = selection == 'observe'
        return 1 if serial else 2

    def first_width(request):
        del bindings['effective_n_jobs']
        actual = width if plain or exact_sparse else selected_width()
        if actual is None:
            raise inline
        if observe_tasks:
            _observe_thread_tasks(bindings, namespace, evaluator, threaded, inline)
        return actual

    # Exact sparse centering needs the original terms. A genuine kernel
    # batch receives its ordinary binary64 conversion after selecting width.
    with config_context(skip_parameter_validation=True):
        if plain or exact_sparse:
            width = selected_width()
            if width is None:
                return None
        if exact_sparse:
            query = _public_sparse_batch(estimator, query)
        inline = _InlineKernel()
        bindings = _KernelGlobals(namespace, executor.__builtins__, effective_n_jobs=first_width)
        run = FunctionType(code, bindings, executor.__name__, executor.__defaults__, executor.__closure__)
        try:
            return run(estimator._Xfit, query, evaluator, request)
        except _InlineKernel as error:
            if error is not inline:
                raise
            return None
