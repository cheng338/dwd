"""Retain exceptional sparse values for linear mean-difference scoring."""
from operator import index

import numpy as np
from scipy.sparse import coo_array, csr_array
from sklearn.utils import check_array

from ._integer_sparse import _dtype_absolute_bound
from ._sparse_features import canonical_sparse_features, promote_kernel_query


def exact_sparse_query(X):
    """Group original terms by row if ordinary query promotion could lose precision."""
    integer = X.dtype.kind in 'iu'
    wide = X.dtype.kind == 'f' and X.dtype.itemsize > 8
    if X.ndim != 2 or not (integer or wide):
        return None
    if integer:
        count = int(X.nnz)
        if not count or _dtype_absolute_bound(X.dtype) <= (1 << 53) // count:
            return None
        if X.format in ('csr', 'csc', 'coo', 'bsr'):
            limit = (1 << 53) // count
            if int(X.data.min()) >= -limit and int(X.data.max()) <= limit:
                return None

    if wide and X.format == 'lil':
        # SciPy's LIL flattener can narrow extended precision via C double.
        rr, cc, vv = [], [], []
        if len(X.rows) != X.shape[0] or len(X.data) != X.shape[0]:
            raise ValueError('Sparse row storage does not match the input shape.')
        for i, (cols, values) in enumerate(zip(X.rows, X.data)):
            if len(cols) != len(values):
                raise ValueError('Sparse column indices and values have different lengths.')
            rr.extend([i] * len(cols))
            cc.extend(map(index, cols))
            vv.extend(values)
        raw = coo_array((np.asarray(vv, dtype=X.dtype), (rr, cc)), shape=X.shape)
    else:
        raw = X.tocoo(copy=False)
    if integer and raw.data.size:
        largest = max(abs(int(raw.data.min())), abs(int(raw.data.max())))
        if largest <= (1 << 53) // len(raw.data):
            return None
    raw = check_array(raw, accept_sparse='coo', dtype=None)
    if wide and not np.isfinite(raw.data).all():
        raise ValueError('Sparse floating-point features must be finite.')
    # COO-to-CSR conversion would sum duplicate entries in their input dtype.
    # Construct from the three arrays instead, without coalescing any entries.
    rows, cols = raw.row, raw.col
    if rows.size and (rows.min() < 0 or rows.max() >= raw.shape[0] or
                      cols.min() < 0 or cols.max() >= raw.shape[1]):
        raise ValueError('Sparse coordinate is outside the input shape.')
    order = np.argsort(rows, kind='stable')
    indptr = np.empty(raw.shape[0] + 1, dtype=np.intp)
    indptr[0] = 0
    np.cumsum(np.bincount(rows, minlength=raw.shape[0]), out=indptr[1:])
    return csr_array((raw.data[order], cols[order], indptr), shape=raw.shape)


def score_sparse_terms(state, basis, query):
    """Apply exact reduction only to rows whose stored terms require it."""
    count = query.shape[0]
    if state.constant:
        return np.zeros(count)
    exact = np.ones(count, dtype=bool)
    if query.dtype.kind in 'iu':
        lengths = np.diff(query.indptr)
        active = np.flatnonzero(lengths)
        exact[:] = False
        if active.size:
            # If nnz times the largest magnitude fits in 53 bits, every
            # partial duplicate sum is exactly representable in binary64.
            max_limit = min(1 << 53, int(np.iinfo(query.dtype).max))
            limits = np.minimum((1 << 53) // lengths[active].astype(np.int64),
                                max_limit).astype(query.dtype)
            starts = query.indptr[active]
            risky = np.maximum.reduceat(query.data, starts) > limits
            if query.dtype.kind == 'i':
                risky |= np.minimum.reduceat(query.data, starts) < -limits
            exact[active] = risky
    result = np.empty(count)
    if not np.all(exact):
        ordinary = promote_kernel_query(query[~exact], basis)
        result[~exact] = state.score(canonical_sparse_features(ordinary), basis)
    if np.any(exact):
        plane = state.exact_plane(basis)
        for i in np.flatnonzero(exact):
            lo, hi = query.indptr[i:i+2]
            result[i] = plane.score(query.data[lo:hi], query.indices[lo:hi])
    return result
