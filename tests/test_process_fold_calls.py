"""Lossless arguments for independent loky fold calls."""
import os

from joblib import parallel_config
import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix
from sklearn.utils.parallel import Parallel

from dwd.model_selection import process_fold_calls


@pytest.mark.parametrize('scalar', [np.str_, np.bytes_])
@pytest.mark.parametrize('carrier', ['list', 'array', 'series', 'categories'])
def test_boxed_labels_and_axis_keep_their_exact_payloads(carrier, scalar):
    word = b'sample' if scalar is np.bytes_ else 'sample'
    end = b'\0' if scalar is np.bytes_ else '\0'
    left, right = scalar(word), scalar(word + end)
    values = np.array([left, right] * 4, dtype=object)
    ids = pd.Index(np.array([right] * len(values), dtype=object), name='patient', dtype=object)
    if carrier == 'list':
        labels = list(values)
    elif carrier == 'series':
        labels = pd.Series(values, index=ids, name='outcome', dtype=object)
    elif carrier == 'categories':
        cat = pd.Categorical.from_codes([1, 0] * 4, categories=pd.Index([right, left], dtype=object), ordered=True)
        labels = pd.Series(cat, index=ids, name='outcome')
    else:
        labels = values

    # A local callable and a separately supplied target reference cross the
    # same queue. Compare full payloads in the worker, before result transport.
    def inspect(X, y, again):
        base = bytes if scalar is np.bytes_ else str
        payload = lambda value: base.__getitem__(value, slice(None))
        assert y is again
        assert type(y[0] if isinstance(y, list) else np.asarray(y)[0]) is scalar
        if isinstance(y, pd.Series):
            assert y.name == 'outcome' and y.index.name == 'patient'
            assert payload(y.index[0]) == payload(right)
            if carrier == 'categories':
                assert y.cat.ordered and payload(y.cat.categories[0]) == payload(right)
        return [payload(item) for item in y]

    with parallel_config(backend='loky', inner_max_num_threads=1):
        result = Parallel(n_jobs=2)(process_fold_calls(inspect, np.arange(8), labels, [(labels,)]))
    assert result == [[word, word + end] * 4]


def test_private_maps_in_csr_and_local_estimator_keep_values_and_identical_references(tmp_path):
    data_file = tmp_path / 'data.npy'
    np.save(data_file, [-1., -1.])
    private = np.load(data_file, mmap_mode='c')
    private[:] = [9., 21.]
    matrix = csr_matrix((private, [0, 1], [0, 1, 2]), shape=(2, 2), copy=False)
    assert np.shares_memory(matrix.data, private)

    class Decoder:
        def __init__(self, coefficient):
            self.coefficient = coefficient

    def inspect(X, y, model, coefficient):
        assert model.coefficient is coefficient
        return os.getpid(), (X @ y).tolist(), coefficient.tolist()

    with parallel_config(backend='loky', inner_max_num_threads=1):
        answers = Parallel(n_jobs=2)(process_fold_calls(inspect, matrix, [1., 1.],
                                                        [(Decoder(private), private)] * 4))
    assert all(pid != os.getpid() and score == [9., 21.] and coefficient == [9., 21.]
               for pid, score, coefficient in answers)
    np.testing.assert_array_equal(np.load(data_file), [-1., -1.])


@pytest.mark.parametrize('dtype', ['S32', '>U32'])
@pytest.mark.parametrize('private', [False, True])
def test_fixed_width_text_buffers_keep_bytes_and_use_native_transfer(tmp_path, dtype, private):
    values = np.tile(np.array(['left\0channel', 'right'], dtype=dtype), 64)
    if private:
        path = tmp_path / 'labels.npy'
        np.save(path, np.zeros_like(values))
        target = np.load(path, mmap_mode='c')[::-1]
        target[:] = values
    else:
        target = values

    def inspect(X, y, again):
        return isinstance(y, np.memmap), y is again, y.dtype.str, y.tobytes()

    with parallel_config(backend='loky', inner_max_num_threads=1):
        answer, = Parallel(n_jobs=2, max_nbytes=1024)(
            process_fold_calls(inspect, None, target, [(target,)]))
    assert answer == (True, True, target.dtype.str, values.tobytes())
    if private:
        np.testing.assert_array_equal(np.load(path), np.zeros_like(values))


def test_numeric_scalar_and_dtype_arguments_keep_their_numpy_classes():
    # long double aliases double storage on Windows. C integer types can
    # share storage codes on both Windows and Linux.
    codes = 'iIlLqQdgDG'

    def signature(value):
        if value.dtype.kind in 'fc' and np.finfo(value.dtype).nmant == 63:
            # x87 storage has platform padding outside its 80-bit value.
            return tuple((bool(np.signbit(c)), c.as_integer_ratio()) for c in (value.real, value.imag))
        return value.tobytes()

    def inspect(X, y, code, scalar, dtype, described, boxed, again):
        from sklearn.base import clone

        assert type(scalar) is np.dtype(code).type
        assert scalar is boxed[0] is again
        assert dtype is boxed[1]
        assert described is boxed[2] and described.metadata['unit'] == 'Hz'
        assert described.byteorder == '>' and described.char == dtype.char == code
        assert clone({'value': scalar}, safe=False)['value'].dtype.char == code
        return signature(scalar), dtype.isbuiltin, described.isbuiltin

    tasks, expected = [], []
    for code in codes:
        dtype = np.dtype(code)
        described = np.dtype(dtype.newbyteorder('>'), metadata={'unit': 'Hz'})
        value = np.full((), 7, dtype=dtype)
        if dtype.kind in 'fc':
            value.real[...] = -0.
        if dtype.kind == 'c':
            real = value.real.dtype.type
            value.imag[...] = np.nextafter(real(1), real(2))
        scalar = value[()]
        boxed = np.empty(3, dtype=object)
        boxed[:] = [scalar, dtype, described]
        tasks.append((code, scalar, dtype, described, boxed, scalar))
        expected.append((signature(scalar), dtype.isbuiltin, described.isbuiltin))

    with parallel_config(backend='loky', inner_max_num_threads=1):
        answers = Parallel(n_jobs=2)(process_fold_calls(inspect, None, None, tasks))
    assert answers == expected


def test_fixed_text_and_time_dtype_parameters_keep_their_descriptors():
    def inspect(X, y, dtype):
        return dtype.str, dtype.char, dtype.isbuiltin

    dtypes = [np.dtype(code) for code in ('S', 'S16', 'U', '>U5', 'M', 'M8[ns]', 'm', 'm8[3D]')]
    with parallel_config(backend='loky', inner_max_num_threads=1):
        answers = Parallel(n_jobs=2)(process_fold_calls(inspect, None, None, [(dt,) for dt in dtypes]))
    assert answers == [(dt.str, dt.char, dt.isbuiltin) for dt in dtypes]


@pytest.mark.parametrize('byteorder', ['=', 'S'])
@pytest.mark.parametrize(('code', 'unit'), [('g', 'Hz'), ('h', 'sensor_count')])
def test_measurement_array_shares_its_dtype_and_scientific_metadata(byteorder, code, unit):
    calibration = {'gain': 1.25}
    dtype = np.dtype(np.dtype(code).newbyteorder(byteorder), metadata={'unit': unit, 'scale': calibration})
    full = np.zeros((8, 16), dtype=dtype)
    full[:] = np.arange(full.size).reshape(full.shape)
    measurement = full.T[:, ::2]
    assert not measurement.flags.c_contiguous and not measurement.flags.f_contiguous

    def inspect(X, y, dt, scale, again):
        assert X is again and X.dtype is dt
        assert dt.metadata['unit'] == unit and dt.metadata['scale'] is scale
        return dt.byteorder, dt.char, X.tobytes(), isinstance(X, np.memmap)

    with parallel_config(backend='loky', inner_max_num_threads=1):
        answer, = Parallel(n_jobs=2, max_nbytes=64)(
            process_fold_calls(inspect, measurement, None, [(dtype, calibration, measurement)]))
    assert answer == (dtype.byteorder, dtype.char, measurement.tobytes(), True)


@pytest.mark.parametrize('max_nbytes', [None, 128])
def test_numeric_arrays_keep_scalar_class_and_private_edits(tmp_path, max_nbytes):
    class FittedState:
        pass

    def inspect(X, y, estimator, code, expected):
        array = estimator.feature
        assert array is X is y['target']
        assert array.dtype is estimator.dtype
        assert array.dtype.char == code
        assert array.dtype.byteorder == '>'
        assert type(array[0]) is np.dtype(code).type
        assert array.tobytes() == expected
        return isinstance(array, np.memmap)

    codes = 'iIlLqQdgDG'
    tasks = []
    for code in codes:
        dtype = np.dtype(code).newbyteorder('>')
        path = tmp_path / (str(ord(code)) + '.dat')
        path.write_bytes(bytes(128 * dtype.itemsize))
        array = np.memmap(path, mode='c', shape=128, dtype=dtype)[::-1]
        array[:] = np.arange(len(array))
        state = FittedState()
        state.dtype, state.feature = array.dtype, array
        tasks.extend(process_fold_calls(inspect, array, {'target': array},
                                        [(state, code, array.tobytes())]))

    with parallel_config(backend='loky', inner_max_num_threads=1):
        answers = Parallel(n_jobs=2, max_nbytes=max_nbytes)(tasks)
    assert answers == [max_nbytes is not None] * len(codes)
    assert all(not any(path.read_bytes()) for path in tmp_path.iterdir())


@pytest.mark.parametrize('max_nbytes', [None, 64])
def test_masked_measurements_keep_data_mask_options_and_references(tmp_path, max_nbytes):
    unit = {'unit': 'sensor_count'}
    dtype = np.dtype('>i2', metadata=unit)
    path = tmp_path / 'sensor.dat'
    path.write_bytes(bytes(256 * dtype.itemsize))
    raw = np.memmap(path, mode='c', shape=(16, 16), dtype=dtype)[::2, ::-2]
    raw[:] = np.arange(raw.size).reshape(raw.shape)

    def inspect(X, y, mask, fill, attrs, owner, dt):
        assert type(X) is np.ma.MaskedArray and X is y is owner['parent']
        assert X.calibration is owner and vars(X) is attrs
        assert X.dtype is dt and X._mask is mask and X._fill_value is fill
        return (X.dtype.byteorder, X.dtype.metadata['unit'], np.asarray(X).tobytes(),
                mask is np.ma.nomask, np.ma.getmaskarray(X).tobytes(),
                X.hardmask, X.fill_value.item(), X.flags.writeable, mask.flags.writeable)

    tasks, expected = [], []
    for data, mask in ((raw, np.ma.nomask), (raw, False), (raw, True),
                       (raw, raw % 3 == 1), (raw[:1, :1].reshape(()), True)):
        target = np.ma.MaskedArray(data, mask=mask, hard_mask=True, fill_value=-29)
        target.setflags(write=False)
        if target._mask is not np.ma.nomask:
            target._mask.setflags(write=False)
        target.calibration = {'parent': target}
        args = target._mask, target._fill_value, vars(target), target.calibration, target.dtype
        tasks.extend(process_fold_calls(inspect, target, target, [args]))
        expected.append(inspect(target, target, *args))

    with parallel_config(backend='loky', inner_max_num_threads=1):
        assert Parallel(n_jobs=2, max_nbytes=max_nbytes)(tasks) == expected
    assert not any(path.read_bytes())


def test_standard_numpy_matrix_and_record_views_keep_dtypes_and_instance_state():
    from numpy.ma.mrecords import MaskedRecords

    data = np.arange(128, dtype='>i2').reshape(16, 8)[::2, ::-1]
    with pytest.warns(PendingDeprecationWarning):
        matrix = np.matrix(data, copy=False)
    scalar_records = data.view(np.recarray)
    records = np.zeros((12, 3), dtype=[('counts', '>i2'), ('scale', '>g')], order='F').view(np.recarray)
    records.counts[:] = np.arange(records.size).reshape(records.shape)
    masked_records = np.ma.MaskedArray(records, mask=False).view(MaskedRecords)
    assert masked_records.flags.f_contiguous
    masked_records._mask['counts'][1::2, 0] = True
    masked_records.harden_mask()
    masked_records._optinfo['wavelength'] = [560]

    def inspect(X, y, dt, attrs, calibration):
        assert X.dtype is dt and vars(X) is attrs and X.calibration is calibration
        assert calibration['source'] is X
        if type(X) is MaskedRecords:
            assert X.hardmask and X._optinfo['wavelength'] == [560]
            assert X.counts.mask[:, 0].tolist() == [False, True] * 6
            assert X.counts.mask[:, 1:].sum() == 0
            assert np.asarray(X.counts)[:, 0].tolist() == list(range(0, 36, 3))
        return type(X).__name__, X.dtype.str, np.asarray(X).tobytes()

    tasks, expected = [], []
    for array in (matrix, scalar_records, records, masked_records):
        array.calibration = {'source': array}
        args = array.dtype, vars(array), array.calibration
        tasks.extend(process_fold_calls(inspect, array, None, [args]))
        expected.append(inspect(array, None, *args))
    with parallel_config(backend='loky', inner_max_num_threads=1):
        assert Parallel(n_jobs=2)(tasks) == expected


@pytest.mark.parametrize('exact', [False, True])
def test_application_masked_reducer_takes_precedence(monkeypatch, exact):
    import copyreg

    class ApplicationMasked(np.ma.MaskedArray):
        def __reduce_ex__(self, protocol):
            return str, ('restored application value',)

    def inspect(X, y, again):
        return X, X is again

    if exact:
        monkeypatch.setitem(copyreg.dispatch_table, np.ma.MaskedArray,
                            lambda obj: (str, ('restored application value',)))
    value = np.arange(8).view(np.ma.MaskedArray if exact else ApplicationMasked)
    with parallel_config(backend='loky', inner_max_num_threads=1):
        answer, = Parallel(n_jobs=2)(process_fold_calls(inspect, value, None, [(value,)]))
    assert answer == ('restored application value', True)


@pytest.mark.parametrize('threshold', [None, 64])
def test_fold_arrays_keep_iteration_layout_and_numerical_reductions(threshold):
    raw = np.full((6, 1024), .1, dtype='f4')
    raw[:, 0], raw[:, -1] = 1e6, -1e6
    table = raw.T[:, ::2]
    cube = raw.reshape(2, 3, 1024).transpose(2, 0, 1)
    broadcast = np.broadcast_to(table[:4, 0, None], (4, 512))
    record = np.zeros((5, 24), dtype=[('channel', '>f4'), ('weight', 'i2')])
    record['channel'] = np.arange(record.size).reshape(record.shape)
    record = record.T[::-5, ::-2]
    samples = [table, table[::-1], table[::23, :], cube, broadcast, record]

    def observe(X, y, value, same):
        assert value is same
        channel = value['channel'] if value.dtype.fields else value
        return value.strides, value.tobytes(), np.sum(channel, axis=0).tobytes()

    with parallel_config(backend='loky', inner_max_num_threads=1):
        observed = Parallel(n_jobs=2, max_nbytes=threshold)(
            process_fold_calls(observe, None, None, [(a, a) for a in samples]))
    assert observed == [observe(None, None, a, a) for a in samples]


@pytest.mark.parametrize('mode', ['r', 'c'])
def test_widely_separated_mapped_measurements_keep_their_values(tmp_path, mode):
    path = tmp_path / 'measurements.npy'
    np.save(path, np.arange(65536, dtype='>i4'))
    source = np.load(path, mmap_mode=mode)
    sampled = source[::-8192]
    if mode == 'c':
        sampled[2] = -45

    def observe(X, y):
        return X.tolist(), X.strides, X.flags.writeable, isinstance(X, np.memmap)

    with parallel_config(backend='loky', inner_max_num_threads=1):
        result, = Parallel(n_jobs=2, max_nbytes=None)(process_fold_calls(observe, sampled, None, [()]))
    assert result == (sampled.tolist(), sampled.strides, sampled.flags.writeable, mode == 'r')
    assert np.load(path)[-1 - 2 * 8192] != -45
