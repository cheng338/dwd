"""Runtime observations for provenance of DWD numerical work."""

import os
from types import ModuleType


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
