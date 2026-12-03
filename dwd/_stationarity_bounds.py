"""Sufficient binary64 bounds for the two final stationarity reductions.

The caller checks that the report and arithmetic functions have their usual
bindings. Only the returned loss derivative and gradient maxima are screened.
The compensated calculation remains authoritative for every unresolved value.
"""
import math
import sys

import numpy as np

_EPS = sys.float_info.epsilon
_FLOAT64 = np.dtype('float64')
_BLOCK_BYTES = 256 * 1024
MIN_ROWS = 256


def eligible_inputs(K, y, alpha, offset, lambd, q):
    """Check this report's arithmetic domain, including all kernel entries."""
    try:
        if (any(type(x) is not np.ndarray or x.dtype.type is not np.float64 or x.dtype != _FLOAT64
                for x in (K, y, alpha))
                or any(type(v) not in (float, np.float64) for v in (offset, lambd, q))
                or alpha.ndim != 1 or y.shape != alpha.shape
                or K.shape != (alpha.size, alpha.size)
                or not (K.flags.c_contiguous or K.flags.f_contiguous)
                or not (y.flags.c_contiguous and alpha.flags.c_contiguous)
                or not (K.flags.aligned and y.flags.aligned and alpha.flags.aligned)
                # Small dense fits do little arithmetic relative to setup.
                or not MIN_ROWS <= alpha.size <= 2**20
                or not (abs(float(offset)) <= 2**20 and 0 < float(lambd) <= 2**20
                        and 0 < float(q) <= 2**20)
                or np.geterr() != dict(divide='warn', over='warn', under='ignore', invalid='warn')):
            return False
        with np.errstate(invalid='ignore'):
            # NaNs propagate through these reductions. Avoid a kernel-sized
            # isfinite/absolute-value temporary. The same range covers both
            # matrix actions, including arbitrary represented bounded kernels.
            return bool(((y == 1.) | (y == -1.)).all()
                        and -2**20 <= float(alpha.min()) and float(alpha.max()) <= 2**20
                        and -1. <= float(K.min()) and float(K.max()) <= 1.)
    except (MemoryError, FloatingPointError):
        return False


def _row_sums(K, vector):
    """Compute explicitly rounded binary64 products and sums in bounded blocks."""
    width = vector.size
    rows = max(1, min(K.shape[0], _BLOCK_BYTES // (8 * width)))
    products = np.empty((rows, width), dtype=np.float64)
    for start in range(0, K.shape[0], rows):
        stop = min(start + rows, K.shape[0])
        block = products[:stop - start]
        np.multiply(K[start:stop], vector, out=block)
        yield start, stop, block.sum(axis=1, dtype=np.float64)


def plateau_mask(K, y, alpha, offset, q):
    """Return rows proved to have V'_q = -1 after eligible_inputs, or None."""
    try:
        peak = max(1., abs(offset), abs(float(alpha.min())), abs(float(alpha.max())))
        # L >= n+1 and M = 2**exponent >= every operand magnitude except K,
        # whose elements have magnitude <= 1. Absolute row sums including b
        # are <= L*M. The usual gamma_(2n+1) bound is <= 4*eps*L for the
        # admitted lengths. The expanded sum adds <= 4*eps*L*M plus O(n*eta),
        # where eta is the minimum subnormal. The power-of-two envelope below
        # covers both errors and the separately rounded addition of b.
        length = 1 << alpha.size.bit_length()
        exponent = math.frexp(peak)[1]
        error = math.ldexp(32. * _EPS * length**2, exponent)
        cutoff = float(q) / (float(q) + 1.)
        separated = math.nextafter(cutoff - error, -math.inf)
        mask = np.empty(y.size, dtype=bool)
        for start, stop, scores in _row_sums(K, alpha):
            margins = (scores + offset) * y[start:stop]
            # Keep the historical exact-rational recovery for unresolved signs.
            # Beyond 2*error the compensated magnitude exceeds error, far above
            # its subnormal allowance (2*n+6)*eta and its relative 4*eps term.
            mask[start:stop] = (margins < separated) & (np.abs(margins) > 2. * error)
            if start == 0 and not mask[:stop].any():
                # A failed first block only declines the optimization. No
                # subsequent derivative is inferred from this sample.
                return None
        return mask
    except MemoryError:
        return None


def intercept_dominates(K, w, bias):
    """Prove the compensated intercept wins both maxima after eligible_inputs."""
    try:
        absolute_bias = abs(bias)
        if not 0. < absolute_bias <= 1.:
            return False
        peak = max(abs(float(w.min())), abs(float(w.max())))
        if not peak <= 2**20:
            return False
        length = 1 << w.size.bit_length()
        # As above, the discrepancy between each represented compensated row
        # and its ordinary estimate is bounded by e1 = 32*eps*L^2*M. The
        # floor on M keeps both error envelopes far above subnormal range.
        exponent = math.frexp(max(peak, 2.**-200))[1]
        row_error = math.ldexp(32. * _EPS * length**2, exponent)
        if row_error >= absolute_bias:
            return False
        estimate = np.empty(w.size, dtype=np.float64)
        for start, stop, scores in _row_sums(K, w):
            largest = max(abs(float(scores.min())), abs(float(scores.max())))
            if not math.nextafter(largest + row_error, math.inf) < absolute_bias:
                return False
            estimate[start:stop] = scores
        raw = float(np.multiply(w, estimate).sum(dtype=np.float64))
        # ||w||_1 <= L*M and max|estimate| <= 2*L*M. Propagating e1 to
        # the outer dot costs <= L*M*e1. Its ordinary reduction contributes
        # <= gamma_(2n) * 2*L^2*M^2 + O(n*eta); the reference product
        # expansion/fsum contributes <= 4*eps*2*L^2*M^2 + O(n*eta).
        error = math.ldexp(128. * _EPS * length**3, 2 * exponent)
        lower = math.nextafter(raw - error, -math.inf)
        upper = math.nextafter(raw + error, math.inf)
        # The reference refuses below -100*eps*max(1, scale). This stronger
        # lower bound suffices for every possible scale. An upper bound below
        # the downward neighbor of fl(bias^2) guarantees rounded sqrt <= |bias|.
        return (lower >= -100. * _EPS
                and upper < math.nextafter(absolute_bias * absolute_bias, -math.inf))
    except MemoryError:
        return False
