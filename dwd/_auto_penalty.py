"""All-pairs Euclidean median for the automatic SOCP penalty."""

import numpy as np
from scipy.sparse import issparse
from scipy.spatial.distance import cdist
from sklearn.metrics import DistanceMetric
from sklearn.utils.extmath import row_norms


def _screened_middle(A, B, ranks):
    """Locate central pairs via Gram error bounds and evaluate them directly."""
    if B.shape[0] > A.shape[0]:
        A, B = B, A
    p = A.shape[1]
    n, m = A.shape[0], B.shape[0]
    count = n * m
    sparse = issparse(A)
    # One row must fit in the bounded sparse-product / selection scratch.
    if m > 131072:
        return None
    if sparse:
        if (count < 16384 or max(p, A.nnz, B.nnz) > np.iinfo(np.int32).max
                or p > max(262144, 16 * B.nnz)):
            return None
    elif count * p < 2_000_000 or count < 2048:
        return None
    eps = np.finfo(float).eps
    tiny = np.finfo(float).tiny
    if (p + 4) * eps >= 1/128:
        return None
    aa, bb = row_norms(A, squared=True), row_norms(B, squared=True)
    norm_sum = aa.max() + bb.max()
    if not (2.0**-800 < norm_sum < 2.0**800):
        return None

    # E bounds |computed Gram squared distance - (computed direct distance)**2|.
    # Sum-of-products and sums of squared differences have <= p terms for
    # dense input or for canonical CSR (the union of coordinates has <= p).
    # Sum |a*b| <= (||a||^2 + ||b||^2)/2 and ||a-b||^2 <= 2*norm_sum.
    # With (p+4)*eps < 1/128, gamma_(p+4) < 2*(p+4)*eps. The factor 64
    # covers both reductions, the rounded row norms, Gram assembly, rounded
    # coordinate differences and sqrt. Add a normal-minimum allowance for
    # each term (including hardware underflow to zero in a product).
    error = 64 * (p + 4) * (eps * norm_sum + tiny)
    other = B.T.tocsr() if sparse else B.T
    block_rows = max(1, 131072 // m)

    def fill(out, start, stop):
        left = A[start:stop]
        if sparse:
            (left @ other).toarray(out=out)
        else:
            np.matmul(left, other, out=out)
        out *= -2
        out += aa[start:stop, None]
        out += bb

    approx = np.empty((n, m))
    # Sparse Gram temporaries stay bounded by one block of row pairs.
    if sparse:
        for start in range(0, n, block_rows):
            stop = min(n, start + block_rows)
            fill(approx[start:stop], start, stop)
    else:
        fill(approx, 0, n)
    if approx.nbytes <= 8 * 1024**2:
        flat = approx.ravel().copy()
    else:
        flat = approx.ravel()
        del approx
        approx = None
    flat.partition(ranks)
    centers = flat[ranks]
    del flat
    if not np.isfinite(centers).all() or np.min(centers) <= 8 * error:
        return None
    # Both the first-pass rank and each retention-pass value are within E of
    # the direct squared distance or corresponding rank, even if BLAS tiles
    # change when replaying the second pass.
    low = np.nextafter(centers.min() - 2 * error, -np.inf)
    high = np.nextafter(centers.max() + 2 * error, np.inf)
    below, retained = 0, 0
    exact = []
    for start in range(0, n, block_rows):
        stop = min(n, start + block_rows)
        if approx is None:
            block = np.empty((stop - start, m))
            fill(block, start, stop)
        else:
            block = approx[start:stop]
        below += np.count_nonzero(block < low)
        mask = (block >= low) & (block <= high)
        retained += np.count_nonzero(mask)
        if retained > 64:
            return None
        for i, j in zip(*np.nonzero(mask)):
            row = start + i
            exact.append(_cross_distances(A[row:row + 1], B[j:j + 1])[0, 0])
    local = ranks - below
    if np.any(local < 0) or np.any(local >= len(exact)):
        return None
    return np.sort(exact)[local]


def _cross_distances(A, B, shift=0):
    """Direct distances multiplied by 2**shift, with a sparse feature path."""
    sparse = issparse(A)
    if shift < 0:
        # Scale before subtraction so opposite finite extremes cannot overflow.
        # This pass is used only to select a rank whose squared norm overflowed.
        for block in (A, B):
            values = block.data if sparse else block
            np.ldexp(values, shift, out=values)
    if shift <= 0:
        if not sparse:
            return cdist(A, B, metric="euclidean")
        if max(A.shape[1], A.nnz, B.nnz) <= np.iinfo(np.int32).max:
            return DistanceMetric.get_metric("euclidean").pairwise(A, B)

    # Upscale differences after subtraction. Scaling coordinates first could
    # turn a shared large offset into inf - inf and erase a tiny separation.
    # This path also avoids narrowing wide CSR indices in the compiled metric.
    distances = np.empty((A.shape[0], B.shape[0]))
    for i in range(A.shape[0]):
        if sparse:
            row = A[i:i + 1]
            for j in range(B.shape[0]):
                delta = (row - B[j:j + 1]).data
                if shift > 0:
                    np.ldexp(delta, shift, out=delta)
                distances[i, j] = np.sqrt(np.dot(delta, delta))
        else:
            block_size = max(1, 131072 // B.shape[1])
            for j in range(0, B.shape[0], block_size):
                block = B[j:j + block_size]
                delta = block - A[i]
                np.ldexp(delta, shift, out=delta)
                distances[i, j:j + len(block)] = np.sqrt(np.einsum("ij,ij->i", delta, delta))
    return distances


def _middle_distances(A, B, ranks, shift=0):
    if shift == 0:
        selected = _screened_middle(A, B, ranks)
        if selected is not None:
            return selected
    distances = _cross_distances(A, B, shift).ravel()
    distances.partition(ranks)
    return distances[ranks]


def penalty_from_cross_distances(A, B, const):
    """Compute the penalty from private, validated binary64 class slices."""
    count = A.shape[0] * B.shape[0]
    ranks = np.array([(count - 1) // 2, count // 2])
    with np.errstate(over='ignore', under='ignore', invalid='ignore'):
        middle = _middle_distances(A, B, ranks)
        exponents = np.zeros(2, dtype=int)
        # Subnormal squared differences can lose precision even when their
        # sum is positive. Only a potentially affected middle rank is retried.
        tiny = middle <= np.sqrt(np.finfo(float).tiny * A.shape[1])
        large = np.isinf(middle)
        if tiny.any():
            # Above this magnitude, adjacent binary64 coordinates differ
            # by at least 2**-503, so their squared gap is normal.
            values = (A.data, B.data) if issparse(A) else (A, B)
            if any(np.any((v != 0) & (np.abs(v) < 2.0**-450)) for v in values):
                middle[tiny] = _middle_distances(A, B, ranks[tiny], 600)
                exponents[tiny] = -600
        if large.any():
            middle[large] = _middle_distances(A, B, ranks[large], -600)
            exponents[large] = 600

        exponent = exponents.max()
        d = np.ldexp(middle, exponents - exponent).mean()
    if not np.isfinite(d) or d <= 0:
        raise ValueError('Automatic DWD C requires a positive median between-class distance.')
    # Normalize before squaring. A representable C can have an unrepresentable
    # intermediate d**2, or even an unrepresentable physical distance d.
    m, e = np.frexp(d)
    scale, power = np.frexp(const)
    with np.errstate(over='ignore', under='ignore'):
        return np.ldexp(scale / (m * m), power - 2 * (int(e) + exponent))
