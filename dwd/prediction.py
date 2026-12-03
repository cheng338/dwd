"""Public fitted-model capabilities for prediction."""

from contextlib import contextmanager
from contextvars import ContextVar
from inspect import getattr_static
import math

import numpy as np

from . import _guarded_rbf, gen_kern_dwd, kernel_utils
from .gen_kern_dwd import _ORIGINAL_KERNGDWD_TYPE


_SINGLE_WORKER = ContextVar("dwd_single_prediction_worker", default=False)


@contextmanager
def single_worker_prediction():
    """Score DWD batches on the calling thread inside an outer prediction loop.

    The limit is local to the current context and also follows copies of that
    context passed to workers. It leaves estimator settings and native-library
    thread counts intact.
    """
    token = _SINGLE_WORKER.set(True)
    try:
        yield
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


def _original_functions(module, bindings):
    return all(vars(module).get(name) is original and original.__code__ is code
               for name, original, code in bindings)


def _threaded_evaluators_ok(norms, state):
    # Inspect the bindings actually used by the owned Gaussian and its fitted
    # readout. Replacing one must retain ordered execution on the caller.
    if (not _original_functions(_guarded_rbf, _guarded_rbf._THREADED_KERNEL_BINDINGS)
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
    if type(model) is not _ORIGINAL_KERNGDWD_TYPE:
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
