"""CPU availability and runtime observations for DWD numerical work."""

import os
import sys
from types import ModuleType

from joblib import cpu_count as _joblib_cpu_count

from ._residual_cpu import available_cpu_count as _affinity_cpu_count


def available_worker_cpus():
    """Return a current CPU limit for package-managed workers.

    Honor joblib's quotas and the process affinity on Windows and Linux.
    An unreadable OS limit selects one CPU. This query leaves affinity and
    native thread counts unchanged.
    """
    affinity = _affinity_cpu_count()
    if affinity == 1:
        return 1
    try:
        return min(affinity, _joblib_cpu_count())
    except (OSError, getattr(sys.modules.get("psutil"), "AccessDenied", PermissionError)):
        # On Windows joblib may query psutil, an optional dependency.
        return 1


def named_kernel_worker_count_v1(n_jobs=None):
    """Return the current standard named-kernel worker count, or None for opaque dispatch.

    The count follows DWD's scikit-learn kernel execution, including inherited
    joblib requests and process CPU limits on relative requests. It describes
    the current calling thread. Recheck it after changing execution context.
    """
    from ._kernel_workers import named_kernel_worker_count
    return named_kernel_worker_count(n_jobs)


def prediction_backend_allows_workers_v1(*, require_single_job=False):
    """Check the joblib context before starting package-managed scoring threads.

    A custom backend factory owns its activations. If inspecting the context
    would invoke application code, the caller should score locally. Binary
    batch scoring also requires an unset or single-job outer allocation.
    """
    from joblib import parallel
    from ._kernel_workers import safe_backend_lookup
    from .kernel_utils import _stock_job_backend

    if not safe_backend_lookup():
        return False
    backend, jobs = parallel.get_active_backend()
    return (type(backend) in (parallel.ThreadingBackend, parallel.LokyBackend)
            and _stock_job_backend(backend) and backend.nesting_level == 0
            and (not require_single_job or jobs is None or type(jobs) is int and jobs == 1))


def residual_runtime_observation_v1():
    """Observe the current residual accelerator and native-screen capability.

    Return (artifact_path, native_screen_supported, binding_tokens). An absent
    accelerator has path None and an empty tuple. A loaded accelerator has a
    filesystem path and opaque process-local tokens. Retain those tokens and
    compare them pairwise by identity to detect replacement. Never serialize
    the tokens. A persistent cache must independently identify the artifact
    and its contents. Native screening can be supported without an extension.
    """
    from . import _compiled_residual, _native_residual

    module = _compiled_residual._ACCEL
    supported = _native_residual._native_supported()
    if type(supported) is not bool:
        raise ValueError("native residual screen capability is unavailable")
    if module is None:
        return None, supported, ()
    entry = getattr(module, "evaluate", None)
    if not isinstance(module, ModuleType) or not callable(entry):
        raise ValueError("loaded accelerator identity is unavailable")
    try:
        origin = os.fspath(getattr(module, "__file__", None))
    except TypeError as error:
        raise ValueError("loaded accelerator origin is unavailable") from error
    if type(origin) is not str or not origin or "\x00" in origin:
        raise ValueError("loaded accelerator origin is unavailable")
    return origin, supported, (module, entry)
