"""Refusing caller-supplied score buffers preserves scalar exception behavior."""
from array import array
import ctypes
import platform
import struct
import sys

import pytest

from dwd import _compiled_residual


@pytest.fixture
def score_flags():
    if platform.machine().lower() not in ('amd64', 'x86_64'):
        pytest.skip('Requires an audited x86-64 floating-point environment')
    if sys.platform == 'win32':
        runtime = ctypes.CDLL('ucrtbase')
        invalid, overflow, all_flags = 0x10, 0x04, 0x1f
    elif sys.platform == 'linux':
        runtime = ctypes.CDLL(None)
        invalid, overflow, all_flags = 0x01, 0x08, 0x3d
    else:
        pytest.skip('Requires the Windows or Linux x86-64 fenv ABI')
    if _compiled_residual._ACCEL is None:
        pytest.skip('Optional native scoring extension unavailable')

    # Aligned storage for fenv_t (8 bytes on UCRT, 32 on Linux x86-64).
    saved = (ctypes.c_uint64 * 8)()
    assert runtime.feholdexcept(ctypes.byref(saved)) == 0
    try:
        def evaluate(entry, args):
            assert runtime.feclearexcept(all_flags) == 0
            # A finite binary64 overflow seeds sticky flags without touching INVALID.
            assert sys.float_info.max * 2.0 == float('inf')
            seeded = runtime.fetestexcept(all_flags)
            assert seeded & overflow and not seeded & invalid
            status = entry(*args)
            flags = runtime.fetestexcept(all_flags)
            assert flags & seeded == seeded
            return status, flags

        yield evaluate, invalid
    finally:
        assert runtime.fesetenv(ctypes.byref(saved)) == 0


@pytest.mark.parametrize('entry_name', ['score_rows', 'score_affine_rows'])
@pytest.mark.parametrize('prior_bad_exponent', [False, True])
@pytest.mark.parametrize('nan_bits', [0x7ff0000000000001, 0x7ff8000000000001],
                         ids=['signaling_nan', 'quiet_nan'])
def test_refusal_matches_scalar_flags(score_flags, entry_name, prior_bad_exponent, nan_bits):
    evaluate, invalid = score_flags
    entry = getattr(_compiled_residual._ACCEL, entry_name)

    def refusal(width, operand):
        row = array('d', [0.5]) * width
        alpha = array('d', [0.5]) * width
        mantissa, high = alpha[:], alpha[:]
        low = array('d', [0.0]) * width
        exponent = array('i', [0]) * width
        if prior_bad_exponent:
            exponent[0] = 1025
        values = {'row': row, 'alpha': alpha, 'mantissa': mantissa, 'high': high, 'low': low}
        # Construct the signaling payload in storage without loading it as a float.
        struct.pack_into('=Q', values[operand], 8 * 7, nan_bits)
        matrix = memoryview(row).cast('B').cast('d', shape=(1, width))
        output = array('d', [-321.25])
        sentinel = output.tobytes()
        args = (matrix, alpha, mantissa, exponent, high, low, output)
        if entry_name == 'score_affine_rows':
            args += (0.5,)
        status, flags = evaluate(entry, args)
        assert status == 3  # NONFINITE; first row has not been published.
        assert output.tobytes() == sentinel
        return flags

    for operand in ('mantissa', 'high', 'low', 'alpha', 'row'):
        # Compilers may implement scalar isfinite differently for a signaling NaN.
        # An earlier bad exponent must refuse without inspecting the later value.
        scalar = refusal(2730, operand)
        if prior_bad_exponent:
            assert not scalar & invalid
        for width in (2731, 4000, 4096, 4097):
            assert refusal(width, operand) == scalar, (operand, width)
