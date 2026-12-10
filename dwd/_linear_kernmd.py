"""Centered arithmetic for a binary linear kernel mean-difference classifier."""
import sys

import numpy as np
from scipy.sparse import issparse
from sklearn import get_config

from ._linear_exact import exact_plane
from ._affine_scores import _round_to_nearest_now


# Bound the working magnitudes so products, partial sums and the error bound
# itself remain in range. The floor also dominates additive underflow errors.
_LOW = 2.0**-450
_HIGH = 2.0**450
_UNIT_ROUNDOFF = 2.0**-53


def check_arithmetic():
    # Runtime operands probe the executing thread without changing its mode.
    tiny = sys.float_info.min
    half = tiny * 0.5
    if half == 0.0 or half * 2.0 != tiny or not _round_to_nearest_now():
        raise FloatingPointError('Centered linear KernMD requires round-to-nearest and gradual underflow.')


def check_finite_values(array):
    # check_array normally performs this check. Exact sums require finite
    # inputs even when the caller asks scikit-learn to omit its scan.
    if get_config()['assume_finite'] and not np.isfinite(array).all():
        raise FloatingPointError('Nonfinite linear mean-difference values.')


def _max_abs(array):
    return max(float(array.max()), -float(array.min())) if array.size else 0.0


def _needs_exact_values(array):
    if array.dtype.kind in "iu":
        return array.size and (int(array.max()) > 2**53 or int(array.min()) < -2**53)
    return array.dtype.itemsize > 8


def _outside_rows(rows, limit):
    """Identify query rows outside the working range before rounding or dotting."""
    if not issparse(rows):
        return (rows.max(axis=1) > limit) | (rows.min(axis=1) < -limit)
    selected = np.flatnonzero((rows.data > limit) | (rows.data < -limit))
    outside = np.zeros(rows.shape[0], dtype=bool)
    outside[np.searchsorted(rows.indptr[1:], selected, side="right")] = True
    return outside


def _row_scales(rows):
    if not issparse(rows):
        return np.maximum(rows.max(axis=1), -rows.min(axis=1))
    nonempty = np.flatnonzero(np.diff(rows.indptr))
    scales = np.zeros(rows.shape[0])
    if nonempty.size:
        scales[nonempty] = np.maximum.reduceat(np.abs(rows.data), rows.indptr[nonempty])
    return scales


class LinearMeanDifference:
    def __init__(self, basis, positive):
        check_arithmetic()
        check_finite_values(basis)
        self.positive = positive
        self.plane = None
        self.direction = None
        self.constant = False
        n, p = basis.shape
        operation_count = n + p + 16
        if _needs_exact_values(basis) or operation_count > 2**45:
            self.intercept = self.exact_plane(basis).intercept
            return

        low = basis.min(axis=0).astype(float)
        high = basis.max(axis=0).astype(float)
        if max(float(high.max()), -float(low.min())) > _HIGH:
            self.intercept = self.exact_plane(basis).intercept
            return
        # Choose a shared endpoint for one-sided features and zero otherwise.
        # Subtracting this origin removes common translations before averaging.
        origin = np.maximum(low, 0.0) + np.minimum(high, 0.0)
        self.origin = origin if np.any(origin) else None
        x = np.asarray(basis, dtype=np.float64)
        with np.errstate(under="ignore"):
            z = x if self.origin is None else x - self.origin
            t = _max_abs(z)
            if t == 0:
                self.constant = True
                self.intercept = 0.0
                return
            plus, minus = z[positive].mean(axis=0), z[~positive].mean(axis=0)
            self.direction = plus - minus
            self.local_offset = float(-((0.5*plus + 0.5*minus) @ self.direction))
            self.intercept = float(self.local_offset - origin @ self.direction)

        self.train_scale = max(t, _LOW)
        self.origin_scale = _max_abs(origin)
        # gamma_k <= 2*k*u over the admitted range. For T=max(|z|,_LOW),
        # the class-mean, direction and midpoint errors are at most 4, 10
        # and 5 times k*u*T. Expanding both dot products, the optional
        # origin term and the final addition gives <128*k*u*p*T*R; R is
        # the largest of T and the operand scales. The factor 256 includes
        # rounding of the bound. A score within the bound needs exact data.
        self.error_factor = 256.0 * _UNIT_ROUNDOFF * operation_count * p * self.train_scale
        if abs(self.intercept) <= self.error_factor * max(self.train_scale, self.origin_scale):
            self.intercept = self.exact_plane(basis).intercept

    def exact_plane(self, basis):
        # A converted training basis is needed only until its exact class
        # sums exist. Take the reference before checking the shared cache.
        working = getattr(self, 'working_basis', basis)
        if self.plane is None:
            self.plane = exact_plane(working, self.positive)
            self.__dict__.pop('working_basis', None)
        return self.plane

    def score(self, rows, basis):
        """Score one validated dense or canonical CSR query batch."""
        count = rows.shape[0]
        if self.constant or (self.plane is not None and self.plane.constant):
            return np.zeros(count)
        sparse = issparse(rows)
        values = rows.data if sparse else rows
        if self.direction is None or values.dtype.itemsize > 8:
            return self._recover(np.empty(count), range(count), rows, basis)
        if values.dtype.kind in "iu" and _needs_exact_values(values):
            return self._mixed_range(rows, basis, _outside_rows(rows, 2**53))
        q = rows.astype(np.float64, copy=False)
        if not sparse and self.origin is not None:
            with np.errstate(over="ignore", under="ignore"):
                q = q - self.origin
        scale = _max_abs(q.data if sparse else q)
        if scale > _HIGH:
            return self._mixed_range(rows, basis, _outside_rows(q, _HIGH))

        floor = max(self.train_scale, self.origin_scale) if sparse else self.train_scale
        with np.errstate(under="ignore"):
            scores = q @ self.direction + (self.intercept if sparse else self.local_offset)
        bound = self.error_factor * max(floor, scale)
        uncertain = np.flatnonzero(np.abs(scores) <= bound)
        if uncertain.size and count > 1 and scale > floor:
            # A large companion can make the batch-wide bound uninformative.
            # Tighten it only for the rows that would otherwise need recovery.
            subset = q if len(uncertain) == count else q[uncertain]
            bounds = self.error_factor * np.maximum(floor, _row_scales(subset))
            uncertain = uncertain[np.abs(scores[uncertain]) <= bounds]
        if uncertain.size:
            return self._recover(scores, uncertain, rows, basis)
        return scores

    def _mixed_range(self, rows, basis, outside):
        scores = np.empty(rows.shape[0])
        if not outside.all():
            scores[~outside] = self.score(rows[~outside], basis)
        return self._recover(scores, np.flatnonzero(outside), rows, basis)

    def _recover(self, scores, indices, rows, basis):
        plane = self.exact_plane(basis)
        sparse = issparse(rows)
        for i in indices:
            if sparse:
                start, stop = rows.indptr[i:i+2]
                scores[i] = plane.score(rows.data[start:stop], rows.indices[start:stop])
            else:
                scores[i] = plane.score(rows[i])
        return scores


fit_centered = LinearMeanDifference
