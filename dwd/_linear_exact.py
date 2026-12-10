"""Exact linear mean-difference scores from dyadic class sums."""
import math
import numpy as np


def _scaled_integers(values):
    ratios = [v.as_integer_ratio() if hasattr(v, "as_integer_ratio") else (int(v), 1)
              for v in values]
    precision = max((den.bit_length() - 1 for _, den in ratios), default=0)
    return [num << (precision - den.bit_length() + 1) for num, den in ratios], -precision


def _sums(x, pos):
    if x.dtype.kind in "bui":
        raw = x.astype(object)
        return raw[pos].sum(axis=0), raw[~pos].sum(axis=0), 0
    if x.dtype.itemsize > 8:
        integers, unit = _scaled_integers(x.flat)
        raw = np.asarray(integers, dtype=object).reshape(x.shape)
        return raw[pos].sum(axis=0), raw[~pos].sum(axis=0), unit
    residual = np.asarray(x, dtype=np.float64)
    plus = np.zeros(x.shape[1], dtype=object)
    minus = plus.copy()
    unit = 0
    initialized = False
    bits = max(1, 53 - (len(x) - 1).bit_length())
    while True:
        largest = max(float(residual.max()), -float(residual.min()))
        if not largest:
            return plus, minus, unit
        next_unit = max(-1074, math.frexp(largest)[1] - bits)
        # Each integer digit and every partial class sum are exact in binary64.
        with np.errstate(under="ignore"):
            digit = np.trunc(np.ldexp(residual, -next_unit))
            da = digit[pos].sum(axis=0).astype(np.int64).astype(object)
            db = digit[~pos].sum(axis=0).astype(np.int64).astype(object)
            residual = residual - np.ldexp(digit, next_unit)
        if initialized:
            factor = 1 << (unit - next_unit)
            plus = plus * factor + da
            minus = minus * factor + db
        else:
            plus, minus = da, db
            initialized = True
        unit = next_unit


def _ratio(num, denom):
    try:
        return num / denom
    except OverflowError as exc:
        raise FloatingPointError("Nonfinite linear mean-difference value.") from exc


class Plane:
    def __init__(self, a, b, unit, n_pos, n_neg):
        gcd = math.gcd(n_pos, n_neg)
        d = n_pos * (n_neg // gcd)
        plus = a if n_neg == gcd else a * (n_neg // gcd)
        minus = b if n_pos == gcd else b * (n_pos // gcd)
        diff, total = plus - minus, plus + minus
        if unit < 0:
            d <<= -unit
        else:
            diff <<= unit
            total <<= unit
        self.weights = diff.tolist()
        self.constant = not any(self.weights)
        self.twice_d = 2*d
        self.off = -int(diff @ total)
        self.den = 2*d*d
        self.intercept = _ratio(self.off, self.den)

    def score(self, row, columns=None):
        if not np.any(row):
            return self.intercept
        integers, unit = _scaled_integers(row)
        weights = self.weights if columns is None else (self.weights[k] for k in columns)
        dot = sum(a*b for a, b in zip(integers, weights))
        return _ratio((self.off << -unit) + self.twice_d*dot, self.den << -unit)


def exact_plane(x, positive):
    a, b, unit = _fast_sums(x, positive)
    n_pos = int(positive.sum())
    return Plane(a, b, unit, n_pos, len(x) - n_pos)


def _fast_sums(x, pos):
    # Split each value into a large fixed-point integer and a dyadic remainder.
    # Integers above 2**52 are already exactly on the chosen grid.
    if x.dtype.kind != 'f' or x.dtype.itemsize > 8:
        return _sums(x, pos)
    largest = max(float(x.max()), -float(x.min()))
    if largest == 0:
        z = np.zeros(x.shape[1], dtype=object)
        return z, z, 0
    if len(x) > 2**20:
        return _sums(x, pos)
    bits = 62
    unit = math.frexp(largest)[1] - bits
    if not (-900 < unit <= 0):
        return _sums(x, pos)
    scaled = np.multiply(x, math.ldexp(1., -unit), dtype=np.float64)
    high = scaled.astype(np.int64)
    def class_sum(rows):
        part = high[rows]
        # NumPy int64 reductions wrap modulo 2**64. Recover the missing
        # multiples using a nearby binary64 sum. With n <= 2**20 and
        # |h| < 2**62, even sequential binary64 summation has absolute
        # error below 2**52, including integer-to-float conversions.
        # Conversion of the low word and subtraction for the quotient add
        # less than 2**32, well below the half-word boundary at 2**63.
        low_word = part.sum(axis=0)
        estimate = part.sum(dtype=np.float64, axis=0)
        carry = np.rint((estimate-low_word)*2.**-64).astype(np.int64)
        return (carry.astype(object) << 64) + low_word.astype(object)
    a = class_sum(pos)
    b = class_sum(~pos)
    # Below 2**52 a binary64 may have a fractional part.
    threshold = 2**52
    i, j = np.nonzero((scaled > -threshold) & (scaled < threshold))
    if len(i) == 0:
        return a, b, unit
    residual = scaled[i, j] - high[i, j]
    low_bits = min(52, 62-(len(x)-1).bit_length())
    with np.errstate(under="ignore"):
        low_values = residual * (2.**low_bits)
    low = low_values.astype(np.int64)
    if np.any(low != low_values):
        return _sums(x, pos)
    # Work in integer units. Each low value has magnitude below 2**low_bits
    # and hence all per-column partial sums fit into int64.
    plus = np.zeros(x.shape[1], dtype=np.int64)
    minus = np.zeros_like(plus)
    rows = pos[i]
    np.add.at(plus, j[rows], low[rows])
    np.add.at(minus, j[~rows], low[~rows])
    return (a << low_bits) + plus.astype(object), (b << low_bits) + minus.astype(object), unit-low_bits
