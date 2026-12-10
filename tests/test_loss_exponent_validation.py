"""Loss exponent validation at the unit exponent and at nearby domain edges."""
from unittest.mock import patch

import numpy as np
import pytest

import dwd.gen_dwd as linear
from dwd.gen_kern_dwd import KernGDWD


@pytest.mark.parametrize('q', [1, 1.0, np.int32(1), np.float32(1), np.float64(1)])
def test_unit_loss_gradient_and_curvature(q):
    margins = np.array([-1., 0., .5, 1., 2.])
    loss = [2., 1., .5, .25, .125]
    gradient = [-1., -1., -1., -.25, -.0625]
    with np.errstate(all='raise'):
        np.testing.assert_array_equal(linear.V(margins, q), loss)
        np.testing.assert_array_equal(linear.V_grad(margins, q), gradient)
        np.testing.assert_array_equal([linear.V_(u, q) for u in margins], loss)
        np.testing.assert_array_equal([linear.V_grad_(u, q) for u in margins], gradient)
        assert linear._majorization_constant(q) == 4.


@pytest.mark.parametrize('q', [1, 1.0, 2, 1.5, -1, 0.0])
def test_replaced_finiteness_check_receives_original_exponent(q):
    seen = []

    def reject(value):
        seen.append(value)
        return False

    with patch.object(np, 'isfinite', reject):
        with pytest.raises(ValueError, match='finite, strictly positive'):
            linear.V(0., q)
    assert len(seen) == 1 and seen[0] is q


def test_scalar_subclasses_keep_their_operator_calls():
    class Exponent(float):
        def __eq__(self, other):
            raise AssertionError('subclass exponent compared with unit')

        def __le__(self, other):
            assert other == 0
            raise ArithmeticError('subclass positivity check')

    with pytest.raises(ArithmeticError, match='subclass positivity check'):
        linear.V(0., Exponent(1.0))


@pytest.mark.parametrize('q', [True, np.bool_(True), 0., -1., np.inf, np.nan,
                               np.array(1.), 1 + 0j])
def test_unit_validation_keeps_the_existing_domain(q):
    with pytest.raises(ValueError, match='finite, strictly positive'):
        linear.V(0., q)


def test_kernel_fit_observes_the_shared_loss_finiteness_check():
    previous = linear._validate_q
    seen = []

    def reject(value):
        seen.append(value)
        return False

    def checked(q):
        with patch.object(np, 'isfinite', reject):
            previous(q)

    X = np.array([[-1.], [-.2], [.5], [1.5]])
    with patch.object(linear, '_validate_q', checked):
        with pytest.raises(ValueError, match='finite, strictly positive'):
            KernGDWD(kernel='rbf', q=np.float32(1), max_iter=2).fit(X, [0, 0, 1, 1])
    assert len(seen) == 1 and type(seen[0]) is float and seen[0] == 1.


def test_numpy_error_callback_on_unit_loss_with_underflow():
    signals = []
    margins = np.array([1e200])
    with np.errstate(all='call', call=lambda kind, flag: signals.append(kind)):
        loss = linear.V_grad(margins, 1)
    assert loss.shape == (1,) and loss[0] == 0.
    assert signals == ['underflow']
