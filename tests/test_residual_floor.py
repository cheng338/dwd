"""Constrained residual acceptance at the absolute RKHS tolerance floor."""
from contextlib import nullcontext
import math
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch
import warnings

import numpy as np
import pytest


def live_case(amplitude=.125, shift=.25):
    from dwd import _ordinary_residual_bounds as bounds
    K = np.eye(8)
    x = np.zeros(len(K))
    x[1:3] = amplitude, -amplitude
    product = K @ x
    rhs = product + shift*x
    return (bounds.OrdinaryResidualBounds(K, K.mean(axis=0)),
            (rhs, 0., x, shift, 0., product, rhs-product-shift*x, 0., 0.))


def full_calculation():
    # A replaced scorer is observable. Forward both original dots to obtain
    # the historical result, including the original refusal and error policy.
    from dwd import _ordinary_residual_bounds as bounds
    return patch.object(bounds, '_compensated_dot', wraps=bounds._compensated_dot)


def bits(measurement):
    accepted, maximum, error = measurement
    return accepted, maximum.hex(), error.hex()


def test_recognized_ordinary_arithmetic_admits_the_floor():
    from dwd import _ordinary_residual_bounds as bounds
    helper, args = live_case()
    if bounds._scale_dots_unobserved is None:
        pytest.skip('Unrecognized NumPy arithmetic layout')
    monitoring = getattr(sys, 'monitoring', None)
    if (sys.gettrace() or sys.getprofile()
            or (monitoring and any(monitoring.get_tool(i) is not None for i in range(6)))):
        pytest.skip('Python arithmetic is being observed')
    x, product = args[2], args[5]
    assert bounds._scale_dots_unobserved(x, product, np.zeros_like(x))
    with full_calculation() as dots:
        expected = bits(helper.measure(*args))
        assert dots.call_count == 2
    assert expected[0] and bits(helper.measure(*args)) == expected


def test_replaced_admission_helper_keeps_historical_result():
    from dwd import _ordinary_residual_bounds as bounds
    helper, args = live_case()
    with full_calculation():
        expected = bits(helper.measure(*args))
    with patch.object(bounds, '_scale_dots_unobserved', side_effect=AssertionError) as probe:
        assert bits(helper.measure(*args)) == expected
        probe.assert_not_called()


@pytest.mark.parametrize('amplitude', [.125, 2.], ids=['unit-scale', 'larger-scale'])
def test_adjacent_rkhs_acceptance_boundary(amplitude):
    helper, args = live_case(amplitude, 2.**-36)

    def measure(perturbation):
        rhs, target, x, shift, s, product, _, constraint, summed = args
        rhs = rhs.copy()
        rhs[0] = perturbation
        return helper.measure(rhs, target, x, shift, s, product,
                              rhs-product-shift*x-s, constraint, summed)

    with full_calculation() as dots:
        low, high = 0., 1.e-10
        assert measure(low)[0] and not measure(high)[0]
        while math.nextafter(low, high) < high:
            mid = (low+high)/2
            if measure(mid)[0]:
                low = mid
            else:
                high = mid
        reference = [bits(measure(p)) for p in (low, high)]
        assert dots.call_count >= 4
    assert [bits(measure(p)) for p in (low, high)] == reference
    assert [row[0] for row in reference] == [True, False]
    if amplitude == 2.:
        assert float.fromhex(reference[0][2]) > 5.e-7


def test_supplied_score_bounds_keep_both_dots():
    helper, args = live_case()
    with full_calculation() as dots:
        expected = helper.measure(*args, score_bounds=np.zeros(8))
        assert dots.call_count == 2
    assert bits(helper.measure(*args, score_bounds=np.zeros(8))) == bits(expected)


def test_incompatible_cache_keeps_shape_refusal():
    from dwd import _ordinary_residual_bounds as bounds
    _, args = live_case()
    cache = bounds.OrdinaryResidualBounds(np.ones((1, 1)), np.ones(1))
    with pytest.raises(ValueError, match='matching vectors'):
        cache.measure(*args)


def hook_owner(name):
    if name in ('sqrt', 'nextafter'):
        return math
    if name == '_make_extobj':
        enter = np.errstate.__enter__
        owner = sys.modules.get(enter.__module__)
        if owner is None or not hasattr(owner, name):
            pytest.skip('This NumPy errstate has a different implementation')
        return owner
    raise AssertionError(name)


def observe_measurement(helper, args, owner, name, complete, fail_at=None):
    original = getattr(owner, name)
    calls = []
    def observe(*values, **kw):
        calls.append((values, kw))
        if len(calls) == fail_at:
            raise ArithmeticError('arithmetic hook refusal')
        return original(*values, **kw)

    reference = full_calculation() if complete else nullcontext()
    with reference, patch.object(owner, name, observe):
        try:
            result = bits(helper.measure(*args))
        except ArithmeticError as exc:
            result = (type(exc), str(exc))
    return result, calls


@pytest.mark.parametrize('name', ['sqrt', 'nextafter', '_make_extobj'])
def test_replaced_arithmetic_preserves_call_order_and_exceptions(name):
    helper, args = live_case()
    owner = hook_owner(name)
    expected, calls = observe_measurement(helper, args, owner, name, True)
    assert calls and expected[0] is True
    if name == 'nextafter':
        # At scale one the original tolerance makes exactly one such call.
        # A speculative comparison ahead of the guard would add a second.
        assert sum(values == (5.e-7, 0.) for values, _ in calls) == 1
    assert observe_measurement(helper, args, owner, name, False) == (expected, calls)
    failure = observe_measurement(helper, args, owner, name, True, fail_at=len(calls))
    assert failure[0] == (ArithmeticError, 'arithmetic hook refusal')
    assert observe_measurement(helper, args, owner, name, False, fail_at=len(calls)) == failure


def test_zero_scale_keeps_historical_sqrt_refusal():
    helper, args = live_case(amplitude=0.)
    original = math.sqrt
    def refuse_zero(value):
        if value == 0.:
            raise ArithmeticError('zero quadratic scale')
        return original(value)
    with patch.object(math, 'sqrt', refuse_zero):
        with pytest.raises(ArithmeticError, match='zero quadratic scale'):
            helper.measure(*args)


def test_replaced_math_infinity_keeps_tail_negation():
    helper, args = live_case()
    original = math.inf
    calls = []

    class ObservedInfinity(float):
        def __neg__(self):
            calls.append(None)
            if len(calls) == 2:
                raise ArithmeticError('quadratic lower bound observed')
            return -original

    with patch.object(math, 'inf', ObservedInfinity(original)):
        for calculation in (full_calculation(), nullcontext()):
            calls.clear()
            with calculation, pytest.raises(ArithmeticError, match='quadratic lower bound observed'):
                helper.measure(*args)
            assert len(calls) == 2


@pytest.mark.parametrize('mode', ['ignore', 'warn', 'raise', 'call', 'print', 'log'])
def test_error_policy_and_replaced_getter(mode):
    helper, args = live_case()
    events = []
    class Handler:
        def __call__(self, error, flags):
            events.append((error, flags))
        def write(self, message):
            events.append(message)

    with np.errstate(all=mode), warnings.catch_warnings(record=True) as emitted:
        previous = np.seterrcall(Handler())
        try:
            with patch.object(np, 'geterr', side_effect=AssertionError('extra geterr call')):
                with full_calculation() as dots:
                    expected = bits(helper.measure(*args))
                    assert dots.call_count == 2
                assert bits(helper.measure(*args)) == expected
            assert not events and not emitted
        finally:
            np.seterrcall(previous)


def test_replaced_dot_refusal_is_observed():
    from dwd import _ordinary_residual_bounds as bounds
    helper, args = live_case()
    with patch.object(bounds, '_compensated_dot', side_effect=FloatingPointError('custom dot')) as dot:
        with pytest.raises(FloatingPointError, match='custom dot'):
            helper.measure(*args)
    assert dot.call_count == 1


def test_getter_delegate_and_optional_policy_are_not_called():
    from dwd import _quadratic_bounds as quadratic
    helper, args = live_case()
    with full_calculation():
        expected = bits(helper.measure(*args))
    getter_globals = getattr(np.geterr, '__globals__', {})
    def forbidden(*args):
        raise AssertionError('optimization called a replacement')
    with patch.object(quadratic, '_standard_feature_bound_bindings', forbidden):
        assert bits(helper.measure(*args)) == expected
    if '_get_extobj_dict' in getter_globals:
        with patch.dict(getter_globals, {'_get_extobj_dict': forbidden}):
            assert bits(helper.measure(*args)) == expected


def check_preimport_hooks(name):
    # Import originally owned helpers only after installing the hook. Test
    # registration while replaced independently from a live replacement.
    assert 'dwd._ordinary_residual_bounds' not in sys.modules
    owner = np if name == 'geterr' else hook_owner(name)
    original = getattr(owner, name)
    calls = []
    def hook(*values, **kw):
        calls.append((values, kw))
        return original(*values, **kw)
    with patch.object(owner, name, hook):
        helper, args = live_case()
        calls.clear()
        with full_calculation():
            expected = bits(helper.measure(*args))
        historical_calls = calls.copy()
        calls.clear()
        assert bits(helper.measure(*args)) == expected
        assert calls == historical_calls
        if name == 'geterr':
            assert not calls


@pytest.mark.parametrize('name', ['geterr', 'sqrt', '_make_extobj'])
def test_hooks_installed_before_arithmetic_import(name):
    import dwd
    if name == '_make_extobj':
        hook_owner(name)
    root = str(Path(dwd.__file__).resolve().parents[1])
    script = ("import runpy, sys\nsys.path.insert(0, sys.argv[1])\n"
              "runpy.run_path(sys.argv[2])['check_preimport_hooks'](sys.argv[3])")
    proc = subprocess.run([sys.executable, '-IB', '-c', script, root, __file__, name],
                          capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
