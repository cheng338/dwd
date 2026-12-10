"""Check gradient assembly, NumPy dispatch and operand evaluation order."""
from functools import wraps
import importlib.util
import struct

import numpy as np
import pytest

import dwd.gen_dwd as gd


def _fresh_solver():
    spec = importlib.util.spec_from_file_location('_test_gradient_solver', gd.__file__)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize('implicit', [False, True])
@pytest.mark.parametrize('stopping', ['fixed', 'optimality'])
@pytest.mark.parametrize('before_import', [False, True])
def test_fit_calls_replaced_insert(implicit, stopping, before_import, monkeypatch):
    original = np.insert
    calls = []

    @wraps(original)
    def insert(vector, index, intercept):
        calls.append((type(vector), index, type(intercept)))
        if len(calls) == 2:
            raise ArithmeticError('second gradient')
        return original(vector, index, intercept)

    monkeypatch.setattr(np, 'insert', insert)
    module = _fresh_solver() if before_import else gd
    estimator = module.GenDWD(implicit_P=implicit, stopping=stopping, tol=0., max_iter=3)
    with pytest.raises(ArithmeticError, match='second gradient'):
        estimator.fit([[-1.], [-.25], [.5], [2.]], [0, 0, 1, 1])
    scalar_type = float if stopping == 'optimality' else np.float64
    assert calls == [(np.ndarray, 0, scalar_type)] * 2


@pytest.mark.parametrize('vectorized', [False, True])
def test_fit_with_numpy_functions_wrapped_together(monkeypatch, vectorized):
    @wraps(np.insert)
    def insert(*args, **kwargs):
        raise ArithmeticError('wrapped insert')

    @wraps(np.append)
    def append(*args, **kwargs):
        raise AssertionError('unexpected append')

    if vectorized:
        insert = np.vectorize(insert, signature='(n),(),()->(m)', otypes=[float])
        append = np.vectorize(append)
    monkeypatch.setattr(np, 'insert', insert)
    monkeypatch.setattr(np, 'append', append)
    module = _fresh_solver()
    with pytest.raises(ArithmeticError, match='wrapped insert'):
        module.GenDWD(max_iter=2, stopping='fixed').fit([[-1.], [-.25], [.5], [2.]], [0, 0, 1, 1])


def test_ambiguous_registered_insert_delegates(monkeypatch):
    from numpy.testing import overrides

    @wraps(np.insert)
    def insert(*args, **kwargs):
        raise ArithmeticError('second registered insert')

    monkeypatch.setattr(overrides, 'get_overridable_numpy_array_functions',
                        lambda: {np.insert, insert})
    module = _fresh_solver()
    assert module._GRADIENT_INSERT is not np.insert
    assert module._GRADIENT_INSERT is not insert
    with pytest.raises(ArithmeticError, match='second registered insert'):
        module._prepend_gradient(insert, np.array([1.]), 2.)


def test_noncallable_insert_before_import(monkeypatch):
    monkeypatch.setattr(np, 'insert', None)
    module = _fresh_solver()
    with pytest.raises(TypeError, match='not callable'):
        module._prepend_gradient(np.insert, np.array([1.]), 2.)


@pytest.mark.parametrize('bits', [
    0, 0x8000000000000000, 1, 0x7ff0000000000000, 0xfff0000000000000,
    0x7ff8123456789abc, 0x7ff0123456789abc,
])
@pytest.mark.parametrize('python_float', [False, True])
def test_plain_gradient_preserves_float_bits(bits, python_float):
    vector = np.array([0xfff0123456789abc, 0x8000000000000000, 1], dtype='u8').view('f8')
    intercept = (struct.unpack('=d', struct.pack('=Q', bits))[0] if python_float
                 else np.uint64(bits).view('f8'))
    with np.errstate(all='raise'):
        expected = np.insert(vector, 0, intercept)
        actual = gd._prepend_gradient(np.insert, vector, intercept)
    assert actual.tobytes() == expected.tobytes()
    assert actual.view('u8')[0] == bits


@pytest.mark.parametrize('vector', [
    np.arange(9., dtype='f8')[::-3], np.arange(3, dtype='f4'),
    np.arange(3, dtype=np.dtype('f8').newbyteorder('S')), np.arange(6).reshape(2, 3),
    np.array([1., 2.], dtype=np.dtype('f8', metadata={'unit': 'm'})),
    np.frombuffer(bytes(16), dtype='f8'), np.array([], dtype='f8'),
])
def test_result_dtype_shape_ownership_and_contents(vector):
    expected = np.insert(vector, 0, -0.)
    actual = gd._prepend_gradient(np.insert, vector, -0.)
    assert actual.shape == expected.shape
    assert actual.dtype is expected.dtype
    assert actual.tobytes() == expected.tobytes()
    assert actual.flags.owndata and actual.flags.writeable
    assert not np.shares_memory(vector, actual)


def test_delegates_array_function_dispatch():
    class CustomVector(np.ndarray):
        def __array_function__(self, func, types, args, kwargs):
            assert func is np.insert
            assert args[0] is self and args[1:] == (0, 1.)
            return 'custom gradient'

    vector = np.array([2., 3.]).view(CustomVector)
    assert gd._prepend_gradient(np.insert, vector, 1.) == 'custom gradient'


def test_delegates_nonordinary_operands(monkeypatch):
    class FloatSubclass(float):
        pass

    def insert(vector, index, intercept):
        return vector, index, intercept

    # Use the same callable as the guard to exercise the operand checks.
    monkeypatch.setattr(gd, '_GRADIENT_INSERT', insert)
    plain = np.array([2., 3.])
    metadata = np.dtype('f8', metadata={'unit': 'm'})
    for vector, intercept in [
        (plain.astype(metadata), 1.), (plain.reshape(2, 1), 1.),
        (plain.astype(np.dtype('f8').newbyteorder('S')), 1.),
        (plain.astype('f4'), 1.), (plain, np.float32(1)), (plain, FloatSubclass(1)),
        (plain, np.array([1.])), (plain, 1), ([2., 3.], 1.),
    ]:
        actual, index, offset = gd._prepend_gradient(insert, vector, intercept)
        assert actual is vector and index == 0 and offset is intercept


@pytest.mark.parametrize('implicit', [False, True])
def test_step_binds_insert_before_reading_gradient(implicit, monkeypatch):
    original = np.insert
    calls = []

    def insert(*args):
        calls.append(args[1])
        return original(*args)

    def late_insert(*args):
        pytest.fail('late lookup of np.insert')

    class Gradient:
        def __getitem__(self, index):
            monkeypatch.setattr(np, 'insert', late_insert)
            return np.array([2.]) if index else 1.

    monkeypatch.setattr(np, 'insert', insert)
    args = (np.array([[0.], [2.]]), np.array([-1., 1.]), np.zeros(1), 0., 1., 1.)
    if implicit:
        coef, offset = gd.get_step_implicit(*args, np.eye(2), np.zeros(2), 0., np.ones(2),
                                            _gradient=Gradient())
    else:
        coef, offset = gd.get_step_explicit(*args, np.eye(2), _gradient=Gradient())
    assert calls == [0]
    assert (coef[0], offset) == (1., .5)
