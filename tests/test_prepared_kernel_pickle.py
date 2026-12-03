"""The compact stream must load as the same full, reusable model as ordinary pickle."""
from copy import copy, deepcopy
import copyreg
from io import BytesIO
import pickle
from unittest.mock import patch

import joblib
import numpy as np
import pytest

from dwd.gen_kern_dwd import KernGDWD
from dwd.persistence import dump_prepared_kernel


# First eligible square float64 matrix at the documented 4.5 MiB cutoff.
PACKED_ROWS = 768


def _model(kernel='precomputed'):
    return KernGDWD(kernel=kernel, backend='auto', stopping='fixed', max_iter=3,
                    random_state=29)


def _stream(model, protocol, *, compact):
    destination = BytesIO()
    writer = dump_prepared_kernel if compact else pickle.dump
    writer(model, destination, protocol=protocol)
    return destination.getvalue()


def _same_array(actual, expected):
    assert type(actual) is type(expected)
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    assert actual.strides == expected.strides
    assert actual.flags.writeable == expected.flags.writeable
    assert actual.flags.owndata == expected.flags.owndata
    assert actual.tobytes() == expected.tobytes()


class _OldReader(pickle.Unpickler):
    def find_class(self, module, name):
        if module == 'dwd.persistence':
            raise AssertionError('compact pickle depended on a new package helper')
        return super().find_class(module, name)


@pytest.mark.parametrize('order', ['C', 'F'])
def test_transpose_roundtrip_size_layout_identity_and_mutation(order):
    # Preparation can store a non-symmetric matrix before a later fit validates
    # the proposed Gram. Unequal off-diagonal bytes expose a missed transpose.
    n = PACKED_ROWS
    input_matrix = np.arange(n * n, dtype=np.float64).reshape(n, n)
    input_matrix[1, 0] = -0.
    model = _model().cv_init(input_matrix)
    if order == 'F':
        basis = np.array(model._cv_X, order='F')
        model._Xfit = model._cv_X = basis
        model._cv_K = basis.T
    assert np.shares_memory(model._cv_K, model._cv_X)
    assert not np.shares_memory(model._cv_X, input_matrix)

    # Pickle visits the constructor field before the private cache and the new
    # attribute afterwards. Both references belong to the same object graph.
    model.kernel_kws = {'extra': [model._cv_K]}
    model.after_cache = (model, model._cv_K, model._cv_X)
    keys = tuple(vars(model))
    reference = _stream(model, 5, compact=False)
    packed = _stream(model, 5, compact=True)
    assert len(reference) - len(packed) >= model._cv_K.nbytes - 512
    assert tuple(vars(model)) == keys
    assert np.shares_memory(model._cv_K, model._cv_X)
    ordinary, loaded = pickle.loads(reference), _OldReader(BytesIO(packed)).load()
    for attr in ('_Xfit', '_cv_X', '_cv_K'):
        _same_array(getattr(loaded, attr), getattr(ordinary, attr))
    assert loaded._Xfit is loaded._cv_X
    assert loaded.kernel_kws['extra'][0] is loaded._cv_K
    assert loaded.after_cache[0] is loaded
    assert loaded.after_cache[1] is loaded._cv_K
    assert loaded.after_cache[2] is loaded._cv_X
    assert not np.shares_memory(ordinary._cv_X, ordinary._cv_K)
    assert not np.shares_memory(loaded._cv_X, loaded._cv_K)
    loaded._cv_K[0, 1] = 123.
    assert loaded._cv_X[1, 0].tobytes() == np.float64(-0.).tobytes()
    assert model._cv_K[0, 1].tobytes() == np.float64(-0.).tobytes()


class _NormalizedCoordinate:
    """A metadata entry that normalizes one named coordinate when restored."""
    def __init__(self, matrix, row, column):
        self.matrix = matrix
        self.row = row
        self.column = column

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.matrix[self.row, self.column] = -12.5


@pytest.mark.parametrize('first', ['basis', 'gram'])
@pytest.mark.parametrize('normalized', ['basis', 'gram'])
def test_custom_load_hook_changes_only_its_own_array(first, normalized):
    n = PACKED_ROWS
    values = np.arange(n * n, dtype=np.float64).reshape(n, n)
    model = _model()
    # This public attribute precedes the cache fields in the estimator state.
    model.user_metadata = []
    model.cv_init(values)
    names = {'basis': model._cv_X, 'gram': model._cv_K}
    second = 'gram' if first == 'basis' else 'basis'
    entry = _NormalizedCoordinate(names[normalized], 1, 2)
    model.user_metadata.extend([names[first], entry, names[second]])
    model.after_cache = (model._cv_X, model._cv_K)

    reference = _stream(model, 5, compact=False)
    packed = _stream(model, 5, compact=True)
    assert len(reference) - len(packed) >= values.nbytes - 512
    np.testing.assert_array_equal(model._cv_X, values)
    np.testing.assert_array_equal(model._cv_K, values.T)
    expected = {'basis': values.copy(), 'gram': values.T.copy()}
    expected[normalized][1, 2] = -12.5
    for stream in (reference, packed):
        loaded = _OldReader(BytesIO(stream)).load()
        caches = {'basis': loaded._cv_X, 'gram': loaded._cv_K}
        assert loaded.user_metadata[0] is caches[first]
        assert loaded.user_metadata[1].matrix is caches[normalized]
        assert loaded.user_metadata[2] is caches[second]
        assert loaded.after_cache[0] is loaded._cv_X
        assert loaded.after_cache[1] is loaded._cv_K
        assert not np.shares_memory(loaded._cv_X, loaded._cv_K)
        for name in caches:
            assert caches[name].tobytes() == expected[name].tobytes()


@pytest.mark.parametrize('protocol', [4, 5])
def test_prepared_fitted_predictions_and_warm_refit_use_preserved_cache(protocol):
    rng = np.random.default_rng(1481)
    features = rng.normal(size=(PACKED_ROWS, 6))
    gram = features @ features.T + np.eye(len(features))
    query = rng.normal(size=(7, 6)) @ features.T
    y = np.tile(['high', 'low'], len(features) // 2)
    model = _model().cv_init(gram).fit(gram, y)
    assert model._Xfit is not model._cv_X
    ordinary = pickle.loads(_stream(model, protocol, compact=False))
    loaded = pickle.loads(_stream(model, protocol, compact=True))
    assert loaded._Xfit is not loaded._cv_X
    np.testing.assert_array_equal(loaded.decision_function(query), model.decision_function(query))
    np.testing.assert_array_equal(loaded.predict(query), model.predict(query))
    assert loaded._cv_cache_matches(gram)
    changed = gram.copy()
    changed[0, 0] += 1.
    assert not loaded._cv_cache_matches(changed)
    with patch.object(KernGDWD, '_compute_training_kernel',
                      side_effect=AssertionError('warm fit reconstructed a cached matrix')):
        for estimator in (ordinary, loaded):
            estimator.set_params(lambd=.4).fit(gram, y)
    for attr in ('dual_coef_', 'intercept_', 'objective_history_'):
        np.testing.assert_array_equal(getattr(loaded, attr), getattr(ordinary, attr))
    np.testing.assert_array_equal(loaded.decision_function(query), ordinary.decision_function(query))
    np.testing.assert_array_equal(loaded.predict(query), ordinary.predict(query))


class _ArraySubclass(np.ndarray):
    pass


@pytest.mark.parametrize('protocol', [4, 5])
@pytest.mark.parametrize('case', ['separate', 'wrong-strides', 'shifted', 'readonly',
                                  'noncontiguous', 'array-subclass', 'dtype-metadata', 'missing-cache',
                                  'ordinary-fit', 'linear-preparation', 'unfitted'])
def test_other_storage_and_estimators_use_ordinary_pickle(case, protocol):
    n = PACKED_ROWS
    matrix = np.eye(n)
    model = _model()
    if case == 'ordinary-fit':
        model.fit(matrix, np.arange(n) % 2)
    elif case == 'linear-preparation':
        model = _model('linear').cv_init(matrix)
    elif case != 'unfitted':
        model.cv_init(matrix)
        if case == 'separate':
            model._cv_K = model._cv_K.copy(order='K')
        elif case == 'wrong-strides':
            model._cv_K = model._cv_X.view()
        elif case == 'shifted':
            padded = np.arange(n * n + 1, dtype=np.float64)
            model._Xfit = model._cv_X = padded[:-1].reshape(n, n)
            model._cv_K = padded[1:].reshape(n, n).T
        elif case == 'readonly':
            model._cv_K.flags.writeable = False
        elif case == 'noncontiguous':
            model._Xfit = model._cv_X = np.eye(2 * n)[::2, ::2]
            model._cv_K = model._cv_X.T
        elif case == 'array-subclass':
            model._cv_K = model._cv_K.view(_ArraySubclass)
        elif case == 'dtype-metadata':
            dtype = np.dtype(np.float64, metadata={'unit': 'custom'})
            model._cv_K = model._cv_K.view(dtype)
        else:
            del model._cv_K
    assert _stream(model, protocol, compact=True) == _stream(model, protocol, compact=False)


@pytest.mark.parametrize('requested,resolved', [(None, pickle.DEFAULT_PROTOCOL),
                                              (-1, pickle.HIGHEST_PROTOCOL)])
def test_protocol_selection_matches_pickle(requested, resolved):
    model = _model().cv_init(np.eye(PACKED_ROWS))
    stream = _stream(model, requested, compact=True)
    assert stream[:2] == bytes([0x80, resolved])
    regular = _stream(model, resolved, compact=False)
    if requested is not None and resolved == 5:
        assert len(regular) - len(stream) >= model._cv_K.nbytes - 512
    else:
        assert regular == stream
    np.testing.assert_array_equal(pickle.loads(stream)._cv_K, model._cv_K)


def test_omitted_protocol_packs_prepared_cache():
    model = _model().cv_init(np.eye(PACKED_ROWS))
    destination = BytesIO()
    dump_prepared_kernel(model, destination)
    packed = destination.getvalue()
    assert packed == _stream(model, 5, compact=True)
    assert len(_stream(model, 5, compact=False)) - len(packed) >= model._cv_K.nbytes - 512
    loaded = _OldReader(BytesIO(packed)).load()
    np.testing.assert_array_equal(loaded._cv_K, model._cv_K)
    assert _stream(loaded, 5, compact=True) == _stream(loaded, 5, compact=False)


@pytest.mark.parametrize('protocol', [0, 1, 2, 3, 4])
def test_earlier_protocols_write_unmodified_ordinary_streams(protocol):
    n = PACKED_ROWS
    values = np.arange(n * n, dtype=np.float64).reshape(n, n)
    model = _model().cv_init(values)
    assert model._cv_X.flags.writeable and model._cv_K.flags.writeable
    regular = _stream(model, protocol, compact=False)
    packed = _stream(model, protocol, compact=True)
    assert packed == regular
    loaded = _OldReader(BytesIO(packed)).load()
    np.testing.assert_array_equal(loaded._cv_X, values)
    np.testing.assert_array_equal(loaded._cv_K, values.T)
    assert not np.shares_memory(loaded._cv_X, loaded._cv_K)


def test_small_preparation_uses_ordinary_pickle():
    model = _model().cv_init(np.eye(PACKED_ROWS - 1))
    assert _stream(model, 5, compact=True) == _stream(model, 5, compact=False)


def test_custom_numpy_reducer_keeps_ordinary_pickle(monkeypatch):
    model = _model().cv_init(np.eye(PACKED_ROWS))
    monkeypatch.setitem(copyreg.dispatch_table, np.ndarray, lambda a: (np.zeros, (a.shape,)))
    assert _stream(model, 5, compact=True) == _stream(model, 5, compact=False)


def test_ordinary_full_state_can_be_reloaded_and_saved_again():
    # Representative full-state stream, with a field missing as in older
    # cache generations. Retain the ordinary loader's cache-admission decision.
    matrix = np.eye(12)
    model = _model().cv_init(matrix).fit(matrix, np.arange(len(matrix)) % 2)
    del model._cv_geometry
    full = pickle.loads(_stream(model, 4, compact=False))
    assert not full._cv_cache_matches(matrix)
    repack = pickle.loads(_stream(full, 5, compact=True))
    assert vars(full).keys() == vars(repack).keys()
    assert not repack._cv_cache_matches(matrix)
    np.testing.assert_array_equal(repack.decision_function(matrix), full.decision_function(matrix))


def test_native_pickle_copy_and_joblib_keep_their_own_behavior(tmp_path):
    model = _model().cv_init(np.eye(PACKED_ROWS))
    _stream(model, 5, compact=True)
    root, external = pickle.loads(pickle.dumps((model, model._cv_K), protocol=5))
    assert root._cv_K is external
    assert not np.shares_memory(root._cv_K, root._cv_X)
    shallow = copy(model)
    assert shallow._cv_K is model._cv_K
    assert shallow._cv_X is model._cv_X
    deep, external = deepcopy((model, model._cv_K))
    assert deep._cv_K is external
    assert not np.shares_memory(deep._cv_K, deep._cv_X)
    filename = tmp_path / 'prepared.joblib'
    joblib.dump(model, filename, compress=0)
    mapped = joblib.load(filename, mmap_mode='r')
    for attr in ('_cv_K', '_cv_X'):
        matrix = getattr(mapped, attr)
        assert isinstance(matrix, np.memmap)
        assert not matrix.flags.writeable
        np.testing.assert_array_equal(matrix, getattr(model, attr))
