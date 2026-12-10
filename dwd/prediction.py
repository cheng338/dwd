"""Public fitted-model capabilities for prediction."""

from contextlib import contextmanager
from contextvars import ContextVar
from functools import cache
from inspect import getattr_static
from numbers import Integral
from types import BuiltinFunctionType, FunctionType, ModuleType
import math
import sys

import numpy as np

from . import _guarded_rbf, gen_kern_dwd, kernel_utils
from .gen_kern_dwd import _ORIGINAL_KERNGDWD_TYPE


_SINGLE_WORKER = ContextVar("dwd_single_prediction_worker", default=False)
_KERNEL_REPLAY = ContextVar("dwd_kernel_replay", default=False)


@contextmanager
def kernel_replay(*, enabled=True):
    """Allow adapted tasks when replaying a fitted threaded linear kernel.

    Use around a prediction when a custom backend can accept an adapted
    callable. Existing models with recorded kernel options can use this
    scope without refitting. An inner ``enabled=False`` scope restores the
    default dispatch policy. Each scope restores the previous policy on exit.
    """
    if type(enabled) is not bool:
        raise TypeError('enabled must be a bool.')
    token = _KERNEL_REPLAY.set(enabled)
    try:
        yield
    finally:
        _KERNEL_REPLAY.reset(token)


def kernel_replay_sources(tasks, /, *, executor):
    """Yield each original delayed record with its source for an explicit handoff.

    Pass the incoming iterable of a custom pairwise executor, or the original
    joblib batch received by a backend during its submit call. For a batch,
    collect the sources on the thread running ``submit`` before delegating
    to another thread. Save the source for each prediction job you identify. Supply
    ``None`` for any independent work in the batch. This works before the
    backend edits or unpacks even an opaque task. The source is ``None`` for unrelated
    iterables or when the executor has no identifiable active prediction.
    The source does not keep the record alive.
    """
    from ._kernel_replay import task_sources

    return task_sources(tasks, executor)


def prepare_kernel_replay(batch, /, *, executor, original_tasks=None):
    """Prepare a joblib batch for execution after its last original-task observer.

    A custom threading backend can call this in ``submit`` after inspecting
    and editing the original tasks. Supply the finished ``batch.items`` as a
    plain list or tuple. A backend using another collection controls when
    to materialize its jobs for handoff. Pass the executor created for DWD's
    pairwise call. This is ``self.parallel`` for a normal joblib backend.
    If a custom executor delegates to a separate Parallel instance, pass
    the outer executor here.
    If a callback rebuilds a task record or replaces its callable or
    arguments, pass the registered task's pre-edit triple or its source
    from ``kernel_replay_sources`` in ``original_tasks``. To capture sources
    for arbitrary task types, call ``kernel_replay_sources(batch, executor=self.parallel)``
    on entry to ``submit``. A backend can also
    explicitly identify its job by the original callable it inspected when
    that callable supports weak references and DWD observed it. This form
    works with one-shot positional arguments without unpacking them.
    An overriding executor that delegates configuration and replaces the
    original callable can carry the source from its input to submission.
    Supply one entry per final task, in submission order,
    with ``None`` for unrelated work. Submit the returned batch once with
    its original completion callback.
    Call this helper while the prediction is active.
    """
    from ._kernel_replay import prepare_batch

    return prepare_batch(batch, executor=executor, original_tasks=original_tasks)


def prepare_kernel_replay_callable(function, /, *, executor, source):
    """Hand off the final callable after a backend has inspected or rebuilt a job.

    Pass the source from ``kernel_replay_sources`` for this job and its active
    pairwise executor. A previously observed original callable may also identify
    the job, as in ``prepare_kernel_replay``. A missing, unrelated or expired
    source leaves the callable unchanged. Call the result with the final job's
    positional and keyword arguments. Preparation does not execute the job.
    """
    from ._kernel_replay import _task_replay

    policy = None if source is None else _task_replay(executor, source=source)
    return function if policy is None else policy.block(function)


def binary_prediction_jobs(value):
    """Validate a binary prediction worker limit, preserving scoped delegation."""
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral)
            or (isinstance(value, np.integer) and value.dtype.kind not in "iu")
            or value not in (1, 2)):
        raise ValueError("prediction_jobs must be the integer 1 or 2.")
    return value if type(value) is kernel_utils._DelegatedPredictionJobs else int(value)


def single_worker_prediction_active():
    """Return whether prediction is limited to the calling thread in this context."""
    return bool(_SINGLE_WORKER.get())


@contextmanager
def single_worker_prediction(*, delegate=False):
    """Score DWD batches on the calling thread inside an outer prediction loop.

    The limit is local to the current context and also follows copies of that
    context passed to workers. It leaves estimator settings and native-library
    thread counts intact. A top-level scheduler with one active child may
    set delegate=True and pass the yielded two-worker limit explicitly to that
    child's prediction_jobs argument. Other calls in the same scope still
    use the caller's thread. An enclosing single-worker scope yields None.
    """
    limit = kernel_utils._DelegatedPredictionJobs(2) if delegate and not _SINGLE_WORKER.get() else None
    token = _SINGLE_WORKER.set(True if limit is None else limit)
    try:
        yield limit
    finally:
        _SINGLE_WORKER.reset(token)


_PREDICTION_BINDINGS = (
    ("predict", kernel_utils._ORIGINAL_PREDICT),
    ("decision_function", kernel_utils._ORIGINAL_DECISION_FUNCTION),
    ("_compute_kernel", kernel_utils._ORIGINAL_COMPUTE_KERNEL),
    ("_kernel_decision_product", kernel_utils._ORIGINAL_KERNEL_DECISION_PRODUCT),
    ("_compute_training_kernel", gen_kern_dwd._ORIGINAL_TRAINING_KERNEL),
    ("_known_psd_kernel", gen_kern_dwd._ORIGINAL_KNOWN_PSD_KERNEL),
    ("_prediction_input_dtype", np.float64),
    ("__sklearn_tags__", gen_kern_dwd._ORIGINAL_PREDICTION_TAGS),
    ("__sklearn_is_fitted__", gen_kern_dwd._ORIGINAL_FITTED_CHECK),
)
_JOB_TYPES = (int, np.int8, np.uint8, np.int16, np.uint16, np.int32, np.uint32,
              np.int64, np.uint64, np.longlong, np.ulonglong)
_READOUT_FIELDS = frozenset(("dual_coef_", "intercept_", "prediction_precision_", "affine_computation_"))
_PUBLIC_FIELDS = frozenset(("_Xfit", "classes_", "kernel", "kernel_", "kernel_kws", "kernel_kws_",
                            "kernel_computation_", "prediction_batch_size", "_mean_difference",
                            "_linear_kernel_context_", "feature_names_in_", "n_features_in_"))


def _original_functions(module, bindings):
    return all(vars(module).get(name) is original and original.__code__ is code
               for name, original, code in bindings)


def _registered_einsum():
    # A replacement can wrap the genuine implementation and its provider can
    # export that same replacement. NumPy also retains the registered original.
    core = 'numpy._core' if 'numpy._core.overrides' in sys.modules else 'numpy.core'
    native = sys.modules.get(core + '._multiarray_umath')
    kind = getattr(native, '_ArrayFunctionDispatcher', None)
    registered = getattr(sys.modules.get(core + '.overrides'), 'ARRAY_FUNCTIONS', None)
    if type(registered) is not set or kind is None:
        return None
    matches = [fn for fn in registered.copy() if type(fn) is kind
               and getattr(fn, '__name__', None) == 'einsum'
               and getattr(fn, '__module__', None) == 'numpy']
    if len(matches) != 1:
        return None
    implementation = getattr(matches[0], '_implementation', None)
    native_einsum = getattr(native, 'c_einsum', None)
    if (type(implementation) is not FunctionType or implementation.__code__.co_name != 'einsum'
            or type(native_einsum) is not BuiltinFunctionType or native_einsum.__self__ is not native
            or native_einsum.__name__ != 'c_einsum'):
        return None
    selector = implementation.__globals__.get('_einsum_dispatcher')
    if (type(selector) is not FunctionType or selector.__globals__ is not implementation.__globals__
            or selector.__code__.co_name != '_einsum_dispatcher'
            or selector.__code__.co_filename != implementation.__code__.co_filename):
        return None
    return matches[0], implementation, implementation.__code__, selector, selector.__code__, native_einsum


_EINSUM_BINDINGS = _registered_einsum()


@cache
def _unique_einsum_selector(selector):
    # The compiled dispatcher keeps its selector even if the provider name is
    # rebound. Decline an ambiguous provider on the first request for workers.
    import gc

    namespace = selector.__globals__
    name = namespace.get('__name__')
    provider = sys.modules.get(name) if type(name) is str else None
    if (sys.implementation.name != 'cpython' or type(provider) is not ModuleType
            or vars(provider) is not namespace):
        return False
    try:
        references = gc.get_referrers(namespace)
        # A frozen generation can hide functions. The provider module predates
        # its selector and must itself be visible in this scan.
        if not any(item is provider for item in references):
            return False
        name = '_einsum_dispatcher'
        for function in references:
            if type(function) is FunctionType and function is not selector:
                if any(str.__eq__(value, name) is True for value in
                       (function.__name__, function.__qualname__, function.__code__.co_name)):
                    return False
    except Exception:
        # An audit policy may withhold references or function code.
        return False
    return True


def _einsum_defaults(function, optimize):
    try:
        defaults = function.__kwdefaults__
    except Exception:
        return False
    return (type(defaults) is dict and len(defaults) == 2 and all(type(k) is str for k in defaults)
            and defaults.get('out', True) is None and defaults.get('optimize', True) is optimize)


def _stock_einsum():
    if _EINSUM_BINDINGS is None:
        return False
    dispatcher, implementation, code, selector, selector_code, native = _EINSUM_BINDINGS
    return (_unique_einsum_selector(selector) and _guarded_rbf.np is np
            and getattr(np, 'einsum', None) is dispatcher and implementation.__code__ is code
            and selector.__code__ is selector_code and implementation.__globals__.get('c_einsum') is native
            and _einsum_defaults(implementation, False) and _einsum_defaults(selector, None))


def _threaded_evaluators_ok(norms, state):
    # Inspect the bindings actually used by the owned Gaussian and its fitted
    # readout. Replacing one must retain ordered execution on the caller.
    if (not _stock_einsum() or not _original_functions(_guarded_rbf, _guarded_rbf._THREADED_KERNEL_BINDINGS)
            or not norms._DOT_SOURCE_OK or kernel_utils.safe_sparse_dot is not norms._SPARSE_DOT
            or kernel_utils.safe_sparse_dot.__code__ is not norms._DOT_CODE):
        return False
    if state["affine_computation_"] == "joint":
        from . import _affine_scores as affine
        return _original_functions(affine, affine._THREADED_AFFINE_BINDINGS)
    if state["prediction_precision_"] != "ordinary":
        from . import _kernel_scores as scores
        return _original_functions(scores, scores._THREADED_MATVEC_BINDINGS)
    return True


def supports_threaded_prediction_v1(model):
    """Whether this fitted DWD model qualifies for shared-memory pair prediction.

    A scheduler may score distinct eligible binary models or disjoint batches
    of a single eligible model on separate threads
    with their original dense float64 query views and batch boundaries. It
    must preserve caller arithmetic, error and warning behavior, bound native
    threads and prevent concurrent mutation of models and inputs. Recheck at
    each prediction call. This query inspects the model and starts no workers.

    Version 1 recognizes stock dense Gaussian KernGDWD with ordinary integer
    labels. Other estimators, unfitted models, custom hooks and historical
    kernel representations may still be predicted on the calling thread.
    """
    # Pair workers pass positional arrays. Keep any named-input warning on
    # the caller, including when names are supplied by a class descriptor.
    return (_supports_threaded_kernel(model)
            and all(_PUBLIC_FIELDS.isdisjoint(vars(base)) for base in type(model).__mro__)
            and type(getattr_static(type(model), "prediction_jobs", None)) is int
            and "_mean_difference" not in vars(model)
            and getattr_static(model, 'feature_names_in_', None) is None)


def _supports_threaded_kernel(model):
    """Check the fitted kernel used by workers after caller-side validation."""
    kind = type(model)
    if (kind is not _ORIGINAL_KERNGDWD_TYPE or getattr_static(kind, '__getattr__', None) is not None
            or getattr_static(kind, '__getattribute__') is not object.__getattribute__
            # A data descriptor can take precedence over ordinary fitted state.
            or any(not _READOUT_FIELDS.isdisjoint(vars(base)) for base in kind.__mro__)):
        return False
    state = vars(model)
    if any(name in state or getattr_static(type(model), name, None) is not original
           for name, original in _PREDICTION_BINDINGS):
        return False

    for field, choices in (
            ("kernel_", ("rbf",)),
            ("kernel_computation_", _guarded_rbf.OWNED_MODES),
            ("prediction_precision_", ("ordinary", "adaptive", "compensated")),
            ("affine_computation_", ("standard", "joint"))):
        value = state.get(field)
        if type(value) is not str or value not in choices:
            return False
    if (type(state.get("kernel")) is not str or "kernel_kws" not in state
            or state.get("_linear_kernel_context_") is not None
            or getattr_static(kernel_utils.KernelClfMixin, "__sklearn_tags__", None)
            is not kernel_utils._ORIGINAL_KERNEL_TAGS):
        return False
    size = state.get("prediction_batch_size")
    if size is not None and (not any(type(size) is t for t in (int, np.int32, np.int64)) or size <= 0):
        return False
    jobs = state.get("prediction_jobs", 1)
    if type(jobs) not in _JOB_TYPES or jobs not in (1, 2):
        return False

    basis, coef, offset = (state.get(k) for k in ("_Xfit", "dual_coef_", "intercept_"))
    labels = state.get("classes_")
    if (not all(type(a) is np.ndarray and a.dtype == np.float64 and a.dtype.metadata is None
                for a in (basis, coef, offset))
            or basis.ndim != 2 or len(basis) < 2 or basis.shape[1] == 0 or coef.shape != (1, len(basis))
            or offset.shape != (1,) or type(labels) is not np.ndarray
            or labels.shape != (2,) or labels.dtype.kind not in "iu"):
        return False
    options = state.get("kernel_kws_")
    if "kernel_kws_" not in state:
        return False
    if options is not None:
        if type(options) is not dict or not all(type(k) is str and k in ("gamma", "n_jobs") for k in options):
            return False
        jobs, gamma = options.get("n_jobs"), options.get("gamma")
        if jobs is not None and (type(jobs) is not int or jobs != 1):
            return False
        if gamma is not None:
            if not any(type(gamma) is t for t in (int, float, np.float32, np.float64)):
                return False
            try:
                if not math.isfinite(gamma) or gamma < 0:
                    return False
            except OverflowError:
                return False
    from . import _prediction_norms as norms
    return (kernel_utils._fitted_guarded_rbf is kernel_utils._ORIGINAL_FITTED_GUARDED_RBF
            and _guarded_rbf.guarded_rbf is _guarded_rbf._ORIGINAL_GUARDED_RBF
            and norms.prepare_public_norm_kernel is norms._ORIGINAL_PUBLIC_PREPARE
            and norms.prepare_norm_kernel is norms._ORIGINAL_PREPARE_NORM_KERNEL
            and norms.prepare_norm_kernel.__code__ is norms._ORIGINAL_PREPARE_CODE
            # Pair workers run the child's public validation as well as its kernel.
            and norms._FITTED_CHECK_CODE is not None
            and kernel_utils.check_is_fitted is norms._FITTED_CHECK
            and norms._FITTED_CHECK.__code__ is norms._FITTED_CHECK_CODE
            and norms._validation_sources_unchanged(owned=True, allow_assume_finite=True)
            and _threaded_evaluators_ok(norms, state))
