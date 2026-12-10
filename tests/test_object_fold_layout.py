"""Exercise object reference and iteration semantics in real process fold calls."""
import copyreg

from joblib import parallel_config
import numpy as np
import pytest
from sklearn.utils.parallel import Parallel

from dwd.model_selection import process_fold_calls


def test_object_fold_views_keep_reference_graph_layout_and_selected_slots():
    class UnreadChannel:
        def __reduce__(self):
            raise AssertionError('An unselected instrument channel crossed the queue')

    readings = np.empty((4, 5, 6), dtype=object)
    readings.fill(UnreadChannel())
    selected = readings.transpose(1, 2, 0)[:, ::-2, :]
    shared = {'unit': 'mV'}
    selected.fill(shared)
    selected[0, 0, 0] = selected
    selected.setflags(write=False)
    broadcast = np.broadcast_to(selected[1:2, 1:, :], (8, 2, 4))

    def inspect(X, y, again, unit, repeated):
        assert X is again and X[0, 0, 0] is X
        assert X[0, 0, 1] is unit and repeated[7, 0, 0] is unit
        return X.strides, X.flags.writeable, repeated.strides, repeated.flags.writeable

    with parallel_config(backend='loky', inner_max_num_threads=1):
        actual, = Parallel(n_jobs=2)(process_fold_calls(inspect, selected, None,
                                                        [(selected, shared, broadcast)]))
    assert actual == (selected.strides, False, broadcast.strides, False)


def test_packed_structured_object_fields_keep_offsets_and_references():
    # One record has a leading status byte and two unaligned Python object
    # pointers. Stepping by two records and reversing the fields gives
    # strides that cannot both index an ordinary array of object slots.
    records = np.empty(13, dtype=[('code', 'u1'), ('channel', object, (2,))])
    unit = ['mV']
    records['code'] = np.arange(len(records))
    records['channel'].fill(unit)
    field = records['channel'][::-2, ::-1]
    selected = records[::3]
    field.setflags(write=False)
    # Keep exactly the same valid source addresses behind a stride-tricks
    # wrapper. The record pitch is opaque, so compact K order is sufficient.
    opaque = np.lib.stride_tricks.as_strided(field, shape=field.shape, strides=field.strides,
                                             writeable=False)

    def inspect(X, y, selected, unit):
        assert all(value is unit for value in X.flat)
        assert all(value is unit for value in selected['channel'].flat)
        return X.strides, X.flags.aligned, X.flags.writeable, selected.strides, selected['code'].tolist()

    with parallel_config(backend='loky', inner_max_num_threads=1):
        exact, compact = Parallel(n_jobs=2)(
            task for source in (field, opaque)
            for task in process_fold_calls(inspect, source, None, [(selected, unit)]))
    assert exact == inspect(field, None, selected, unit)
    expected = np.array(opaque, copy=True, order='K')
    assert compact == (expected.strides, expected.flags.aligned, False, *exact[3:])


def test_empty_and_scalar_readonly_object_tables():
    empty = np.ndarray((0, 4), dtype=object, buffer=np.empty(1, dtype=object), strides=(8, 1 << 36))
    scalar = np.empty((), dtype=object)
    scalar[()] = [scalar]
    for value in (empty, scalar):
        value.setflags(write=False)

    def inspect(X, y):
        assert y[()][0] is y
        return X.shape, X.strides, X.flags.writeable, y.flags.writeable

    with parallel_config(backend='loky', inner_max_num_threads=1):
        actual, = Parallel(n_jobs=2)(process_fold_calls(inspect, empty, scalar, [()]))
    assert actual == (empty.shape, empty.strides, False, False)


def test_application_registered_object_array_reducer_has_precedence(monkeypatch):
    value = np.empty((4, 5), dtype=object)[:, ::2]
    monkeypatch.setitem(copyreg.dispatch_table, np.ndarray, lambda obj: (str, ('application value',)))

    def inspect(X, y, again):
        return X, X is again

    with parallel_config(backend='loky', inner_max_num_threads=1):
        actual, = Parallel(n_jobs=2)(process_fold_calls(inspect, value, None, [(value,)]))
    assert actual == ('application value', True)


@pytest.mark.skipif(not hasattr(np.dtypes, 'StringDType'), reason='requires NumPy StringDType')
def test_variable_width_string_views_keep_missing_values_and_iteration_order():
    missing = object()
    dtype = np.dtypes.StringDType(na_object=missing, coerce=False)
    rows = np.array(['long text with a trailing NUL\0', missing, '', '\N{GREEK SMALL LETTER MU}V'], dtype=object)
    raw = np.array(np.resize(rows, (3, 4, 6)), dtype=dtype)
    reversed_table = raw.transpose(1, 2, 0)[::-1, ::2, :]
    reversed_table.setflags(write=False)
    repeated = np.broadcast_to(raw[:, :1, 1:2], (3, 16, 10))
    scalar = raw[0:1, 0:1, 1:2].reshape(())
    sources = (raw, np.asfortranarray(raw), reversed_table, repeated, scalar, raw[:0])

    def inspect(X, y, same, dtype, marker):
        assert X is same and X.dtype.na_object is marker and dtype.na_object is marker
        assert not X.dtype.coerce
        values = [None if value is marker else value for value in X.flat]
        active = [i for i, size in enumerate(X.shape) if size > 1 and X.size]
        order = sorted(active, key=lambda i: abs(X.strides[i]))
        directions = [int(np.sign(X.strides[i])) for i in active]
        return X.shape, order, directions, X.flags.writeable, values

    tasks = (task for source in sources for task in
             process_fold_calls(inspect, source, None, [(source, source.dtype, missing)]))
    with parallel_config(backend='loky', inner_max_num_threads=1):
        observed = Parallel(n_jobs=2)(tasks)
    assert observed == [inspect(source, None, source, source.dtype, missing) for source in sources]


@pytest.mark.skipif(not hasattr(np.dtypes, 'StringDType'), reason='requires NumPy StringDType')
@pytest.mark.parametrize('coerce', [True, False])
def test_string_fold_distinguishes_missing_slot_from_equal_text(coerce):
    import pandas as pd

    class MissingCode:
        def __eq__(self, other):
            return isinstance(other, str) and other == 'NA'

    def inspect(X, y, marker):
        if type(marker) is float:
            assert np.isnan(X.dtype.na_object) and np.isnan(marker)
        else:
            assert X.dtype.na_object is marker
        assert X[0] is X.dtype.na_object
        nullable = X.astype(np.dtypes.StringDType(na_object=None, coerce=False))
        return nullable.astype(object).tolist(), X.dtype.coerce

    tasks, expected = [], []
    for marker in ('NA', 'X', '', None, np.nan, pd.NA, MissingCode()):
        text = marker if isinstance(marker, str) else 'NA'
        array = np.empty(2, dtype=np.dtypes.StringDType(na_object=marker, coerce=coerce))
        array[0] = marker
        np.strings.add(np.array([text], dtype='T'), np.array([''], dtype='T'), out=array[1:])
        assert inspect(array, None, marker) == ([None, text], coerce)
        tasks.extend(process_fold_calls(inspect, array, None, [(marker,)]))
        expected.append(([None, text], coerce))
    with parallel_config(backend='loky', inner_max_num_threads=1):
        assert Parallel(n_jobs=2)(tasks) == expected
