"""Optional dense expanded scores with the original Python arithmetic fallback.

This is a second entry in the existing optional extension, not a replacement
for residual evaluation. It preserves the ordered high/low products and fsum
used by dense accurate scoring. No solver or acceptance policy changes here.
"""
import math
import platform
import sys
import sysconfig
import types

import numpy as np

from . import _compiled_residual
from . import _compensated_residual as _arithmetic
try:
    from ._wide_scores import _WIDE_SCORER, pair_worker_plan, try_wide_rows as _try_wide_rows
except (ImportError, MemoryError):
    _WIDE_SCORER = _try_wide_rows = pair_worker_plan = None


_PRODUCTS = _arithmetic._products
_FSUM = _arithmetic._fsum
_GIL_DISABLED = sysconfig.get_config_var('Py_GIL_DISABLED')


def _supported(*, reporting=False):
    """Keep general scoring on Windows; also admit qualified Linux reporting.

    Linux opt-in covers reporting scores, including final stationarity K*w.
    Joint affine reporting uses the separate _compiled_affine_scores facade.
    Neither reporting route changes general prediction dispatch on Linux.
    """
    return (sys.implementation.name == 'cpython'
            and (sys.platform == 'win32' or (reporting is True and sys.platform == 'linux'))
            and sys.version_info[0] == 3 and sys.version_info[:2] >= (3, 11)
            and _GIL_DISABLED in (None, 0)
            and platform.machine().lower() in ('amd64', 'x86_64')
            and sys.maxsize > 2**32
            and sys.float_info.radix == 2 and sys.float_info.mant_dig == 53
            and sys.float_info.max_exp == 1024
            and isinstance(math.fsum, types.BuiltinFunctionType)
            and math.fsum.__module__ == 'math' and math.fsum.__name__ == 'fsum')


def _array(value, dtype, ndim, *, contiguous=True):
    return (type(value) is np.ndarray and value.dtype == dtype and value.ndim == ndim
            and value.flags.aligned and (not contiguous or value.flags.c_contiguous))


def try_expanded_dense_rows(K, alpha, indices, split_alpha, result, *, batch_enabled,
                            reporting=False):
    """Return the batching state on success, or None to use the Python helper.

    The original single-row/tail route is retained. A native refusal, unsupported
    layout, missing/older extension, custom arithmetic hook or active NumPy
    call/log handler declines. Scratch is released before the caller retries.
    """
    from . import _kernel_scores as scores

    accel = _compiled_residual._ACCEL
    entry = getattr(accel, 'score_rows', None)
    hooks = (_PRODUCTS, _FSUM)
    genuine_hooks = (scores._products is _PRODUCTS is _arithmetic._products
                     and scores._fsum is _FSUM is _arithmetic._fsum
                     and all(getattr(value, '__module__', None) == _arithmetic.__name__
                             and getattr(value, '__name__', None) == name
                             and not hasattr(value, '__wrapped__')
                             for value, name in zip(hooks, ('_products', '_fsum'))))
    compatible = (entry is not None and _supported(reporting=reporting) and batch_enabled and genuine_hooks
        and not any(mode in ('call', 'log') for mode in np.geterr().values())
        and _array(K, np.dtype('float64'), 2, contiguous=False)
        and (K.flags.c_contiguous or K.flags.f_contiguous)
        and _array(alpha, np.dtype('float64'), 1)
        and _array(result, np.dtype('float64'), 1) and result.flags.writeable
        and K.shape[1] == len(alpha) and result.shape == (K.shape[0],)
        and 0 < len(alpha) <= (1 << 20)
        and isinstance(split_alpha, tuple) and len(split_alpha) == 4
        and all(_array(value, np.dtype('int32') if i == 1 else np.dtype('float64'), 1)
                and value.shape == alpha.shape for i, value in enumerate(split_alpha))
        and (_array(indices, np.dtype(np.intp), 1) or type(indices) is range))
    if compatible:
        compatible = not any(np.may_share_memory(result, value)
                             for value in (K, alpha, *split_alpha))
        if type(indices) is np.ndarray:
            compatible = compatible and not np.may_share_memory(result, indices)
    if not compatible:
        return None
    if len(indices) == 0:
        return batch_enabled
    if type(indices) is range:
        good_indices = indices.step > 0 and indices[0] >= 0 and indices[-1] < len(K)
    else:
        good_indices = bool(np.all(indices >= 0) and np.all(indices < len(K)))
    if not good_indices:
        return None
    width = len(alpha)
    capacity = min(scores._SCORE_TILE_MAX_ROWS,
                   max(1, scores._SCORE_TILE_BYTES // (128 * width)))
    pairs = capacity == 2 and 2731 <= width <= 4096 and 256 <= len(indices) <= width
    scorer = _WIDE_SCORER
    staged = False
    if (reporting is True and batch_enabled is True and (pairs or (width > 4096 and capacity == 1))
            and scorer is not None and _try_wide_rows is scorer[0]):
        if pairs:
            workers = pair_worker_plan(scorer, scores, K, alpha, indices, result, split_alpha)
            if workers is None:
                # Discovery changed the inputs or arithmetic required by this facade.
                return None
            if workers >= 1 and _try_wide_rows is scorer[0] and _WIDE_SCORER is scorer:
                staged = scorer[0](scores, entry, K, alpha, indices, split_alpha, result,
                                        pair_workers=workers)
        elif scorer[0].__code__ is scorer[1] and scorer[0](scores, entry, K, alpha, indices, split_alpha, result):
            return batch_enabled
    # Allocate only when an eligible multi-row tile needs native arithmetic.
    scratch_tile = scratch_output = tile = output = None
    try:
        for start in range(0, len(indices), capacity):
            selected = indices[start:start + capacity]
            if len(selected) == 1:
                # Release native scratch before taking the original scalar path.
                staged = False
                scratch_tile = scratch_output = tile = output = None
                index = int(selected[0])
                result[index] = scores._expanded_row(K, alpha, False, index, _split_b=split_alpha)
                continue
            refused = False
            try:
                if staged is not False:
                    output = staged[start:start + len(selected)]
                    status = 0
                else:
                    if scratch_tile is None:
                        rows = min(capacity, len(indices))
                        scratch_tile = np.empty((rows, width), dtype=np.float64)
                        scratch_output = np.empty(rows, dtype=np.float64)
                    tile = scratch_tile[:len(selected)]
                    output = scratch_output[:len(selected)]
                    if type(selected) is range and selected.step == 1:
                        np.copyto(tile, K[selected.start:selected.stop])
                    else:
                        # Bounded row copies also avoid a whole-matrix temporary
                        # when gathering selected rows from an F-order kernel.
                        for local, index in enumerate(selected):
                            np.copyto(tile[local], K[int(index)])
                    status = entry(tile, alpha, *split_alpha, output)
                if status:
                    refused = True
                else:
                    result[selected] = output
            except (MemoryError, FloatingPointError, OverflowError):
                refused = True
            # Leave the exception scope before releasing scratch and retrying.
            tile = output = None
            if refused:
                scratch_tile = scratch_output = None
                return None
        return batch_enabled
    finally:
        staged = False
        scratch_tile = scratch_output = tile = output = None
