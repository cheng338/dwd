"""In-band pickle persistence for explicitly prepared kernel DWD estimators."""

import copyreg
import operator
import pickle

import numpy as np

from .gen_kern_dwd import KernGDWD


# Smaller caches showed slower individual writes or reads in paired file timings.
_MIN_CACHE_BYTES = 768 * 768 * 8


def _prepared_pair(estimator):
    if type(estimator) is not KernGDWD or np.ndarray in copyreg.dispatch_table:
        return None
    state = vars(estimator)
    for name in ('kernel', 'kernel_', '_cv_kernel'):
        value = state.get(name)
        if type(value) is not str or value != 'precomputed':
            return None
    basis = state.get('_cv_X')
    gram = state.get('_cv_K')
    if type(basis) is not np.ndarray or type(gram) is not np.ndarray:
        return None
    if (basis.ndim != 2 or basis.shape[0] != basis.shape[1] or basis.nbytes < _MIN_CACHE_BYTES
            or not (basis.flags.c_contiguous or basis.flags.f_contiguous)
            or not basis.flags.writeable or not gram.flags.writeable
            or basis.dtype != np.float64 or gram.dtype != np.float64
            or basis.dtype.metadata is not None or gram.dtype.metadata is not None):
        return None
    # The normal preparation owns the square matrix. Check the starting byte
    # as well as the owner: shifted slices can have the same shape and strides.
    owner = basis if basis.base is None else basis.base
    if (type(owner) is not np.ndarray or not owner.flags.owndata
            or gram.base is not owner or gram.shape != basis.shape[::-1]
            or gram.strides != basis.strides[::-1]
            or gram.__array_interface__['data'][0] != basis.__array_interface__['data'][0]):
        return None
    return basis, gram


class _OnLoad:
    """Write a standard pickle REDUCE instruction for a NumPy or built-in call."""

    def __init__(self, function, *args):
        self.call = function, args

    def __reduce__(self):
        return self.call


class _PreparedKernelPickler(pickle.Pickler):
    def __init__(self, file, protocol, basis, gram):
        super().__init__(file, protocol=protocol)
        self.basis = basis
        self.gram = gram
        # In-band protocol 5 materializes a writable PickleBuffer as a
        # bytearray. Memoize its independent copy in the same private tuple.
        # Both buffers are ready before an ndarray or user restore hook can
        # modify either. The original matrix data appears only once on disk.
        raw = pickle.PickleBuffer(basis.ravel(order='K'))
        self.buffers = raw, _OnLoad(bytearray, raw)

    def reducer_override(self, obj):
        if obj is self.basis:
            index = 0
        elif obj is self.gram:
            index = 1
        else:
            return NotImplemented

        # Reduce the actual ndarray so references to it use pickle's own memo.
        # Preserve all of NumPy's native dtype, shape and layout arguments.
        reduced = obj.__reduce_ex__(5)
        if len(reduced) != 2 or not isinstance(reduced[1][0], pickle.PickleBuffer):
            return reduced
        rebuild, args = reduced
        storage = _OnLoad(operator.getitem, self.buffers, index)
        return rebuild, (storage, *args[1:])


def dump_prepared_kernel(estimator, file, *, protocol=5):
    """Write an estimator to a binary file-like object for standard pickle.load.

    An explicitly prepared precomputed KernGDWD can hold its Gram cache as an
    exact transpose view of its input cache. Protocol 5 writes their data once
    for caches of at least 4.5 MiB and restores independent arrays with
    NumPy's ordinary in-band pickle layout. Other cache layouts, estimators
    and protocols use pickle.dump. Passing None selects ordinary pickle.dump
    with Python's default protocol.
    """
    if protocol is not None:
        protocol = operator.index(protocol)
        if protocol == 5 or (protocol < 0 and pickle.HIGHEST_PROTOCOL == 5):
            pair = _prepared_pair(estimator)
            if pair is not None:
                return _PreparedKernelPickler(file, protocol, *pair).dump(estimator)
    return pickle.dump(estimator, file, protocol=protocol)
