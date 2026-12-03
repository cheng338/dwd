"""Regression checks for skipping compensated work in final kernel reporting."""
import math
import os
import platform
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
from textwrap import dedent
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

import dwd
from dwd import _kernel_solver as solver
from dwd import _stationarity_bounds as bounds


def report_bits(report):
    return {key: np.float64(value).tobytes() for key, value in report.items()}


def binary_case():
    n = 256
    y = np.ones(n)
    y[0] = -1.
    return np.zeros((n, n)), y, y / n, .125, .5, 1.


@pytest.fixture
def qualified_native_case():
    """The designated native jobs require real, unforced admission."""
    args = binary_case()
    # Historical reporting loads the optional affine facade on its first use.
    solver.affine_scores(np.eye(2), np.ones(2), .125, policy='compensated', _reporting=True)
    if not (solver._stationarity_hooks_unchanged() and bounds.eligible_inputs(*args)):
        if os.environ.get('DWD_TEST_NATIVE_STATIONARITY') == '1':
            pytest.fail('Designated native reporting job did not admit ordinary binary64 input')
        pytest.skip('Outside the ordinary native reporting domain')
    return args


def test_ordinary_native_report_takes_both_proofs(qualified_native_case):
    args = qualified_native_case
    with patch.object(solver, '_stationarity_hooks_unchanged', return_value=False):
        expected = solver._final_stationarity(*args)
    proved_rows = []
    dominant_intercepts = []
    original_plateau = bounds.plateau_mask
    original_dominance = bounds.intercept_dominates

    def observe_plateau(*inputs):
        mask = original_plateau(*inputs)
        proved_rows.append(int(np.count_nonzero(mask)))
        return mask

    def observe_dominance(*inputs):
        dominates = original_dominance(*inputs)
        dominant_intercepts.append(dominates)
        return dominates

    with patch.object(bounds, 'plateau_mask', observe_plateau), \
            patch.object(bounds, 'intercept_dominates', observe_dominance):
        actual = solver._final_stationarity(*args)
    assert proved_rows == [len(args[1])]
    assert dominant_intercepts == [True]
    assert report_bits(actual) == report_bits(expected)


@pytest.mark.parametrize('mixed', [False, True], ids=['rounded-zero', 'mixed-nonzero'])
def test_subnormal_affine_margins_keep_exact_recovery(qualified_native_case, mixed):
    _, y, alpha, _, lam, q = qualified_native_case
    eta = np.finfo(float).smallest_subnormal
    n = len(y)
    if mixed:
        # The last row has the nonzero subnormal score eta. The other rows
        # have ordinary positive signed margins below the derivative cutoff.
        K = .25 * np.eye(n)
        K[-1, -1] = eta
        alpha[-1] = 1.
    else:
        # Each exact product here rounds to zero, requiring rational recovery.
        K = eta * np.eye(n)
    args = K, y, alpha, 0., lam, q
    with patch.object(solver, '_stationarity_hooks_unchanged', return_value=False):
        expected = solver._final_stationarity(*args)
    assert report_bits(solver._final_stationarity(*args)) == report_bits(expected)
    with patch.object(Fraction, 'from_float', side_effect=ArithmeticError('exact row refusal')):
        with patch.object(solver, '_stationarity_hooks_unchanged', return_value=False):
            with pytest.raises(ArithmeticError, match='exact row refusal'):
                solver._final_stationarity(*args)
        with pytest.raises(ArithmeticError, match='exact row refusal'):
            solver._final_stationarity(*args)


@pytest.mark.parametrize('operation', ['ravel', 'nonzero'])
def test_unresolved_rows_keep_their_margins_with_custom_numpy_indexing(qualified_native_case, operation):
    _, y, _, b, lam, q = qualified_native_case
    K = np.eye(len(y))
    alpha = np.zeros(len(y))
    alpha[1::4] = 1.
    args = K, y, alpha, b, lam, q
    empty = np.empty(0, dtype=np.intp)
    with patch.object(np, operation, return_value=(empty,) if operation == 'nonzero' else empty):
        with patch.object(solver, '_stationarity_hooks_unchanged', return_value=False):
            expected = solver._final_stationarity(*args)
        actual = solver._final_stationarity(*args)
    assert report_bits(actual) == report_bits(expected)


@pytest.mark.parametrize('facade,entry', [
    ('_compiled_affine_scores', 'score_affine_rows'), ('_compiled_scores', 'score_rows')])
def test_native_loader_replacement_preserves_refusal(qualified_native_case, facade, entry):
    def refuse(*args):
        raise RuntimeError('custom scoring refusal')

    loader = SimpleNamespace(_ACCEL=SimpleNamespace(**{entry: refuse}))
    with patch.object(getattr(dwd, facade), '_compiled_residual', loader):
        with patch.object(solver, '_stationarity_hooks_unchanged', return_value=False):
            with pytest.raises(RuntimeError, match='custom scoring refusal'):
                solver._final_stationarity(*qualified_native_case)
        with pytest.raises(RuntimeError, match='custom scoring refusal'):
            solver._final_stationarity(*qualified_native_case)


def test_cached_affine_facade_replacement_preserves_refusal(qualified_native_case):
    def refuse(*args, **kwargs):
        raise RuntimeError('custom affine facade')

    with patch.dict(sys.modules, {'dwd._compiled_affine_scores': SimpleNamespace(try_expanded_dense_rows=refuse)}):
        with patch.object(solver, '_stationarity_hooks_unchanged', return_value=False):
            with pytest.raises(RuntimeError, match='custom affine facade'):
                solver._final_stationarity(*qualified_native_case)
        with pytest.raises(RuntimeError, match='custom affine facade'):
            solver._final_stationarity(*qualified_native_case)


def test_replaced_platform_probe_keeps_historical_calls(qualified_native_case):
    with patch.object(platform, 'machine', wraps=platform.machine) as machine:
        with patch.object(solver, '_stationarity_hooks_unchanged', return_value=False):
            expected = solver._final_stationarity(*qualified_native_case)
        historical_calls = machine.call_args_list.copy()
        assert historical_calls
        machine.reset_mock()
        actual = solver._final_stationarity(*qualified_native_case)
    assert machine.call_args_list == historical_calls
    assert report_bits(actual) == report_bits(expected)


def test_mixed_rows_preserve_stateful_uname_probe(qualified_native_case):
    _, y, _, b, lam, q = qualified_native_case
    K = np.eye(len(y))
    alpha = np.zeros(len(y))
    alpha[1::4] = 1.
    args = K, y, alpha, b, lam, q
    original_uname = platform.uname
    calls = 0

    def uname():
        nonlocal calls
        calls += 1
        if calls == 3:
            raise RuntimeError('third platform probe')
        return original_uname()

    with patch.object(platform, 'uname', uname):
        with patch.object(solver, '_stationarity_hooks_unchanged', return_value=False):
            expected = solver._final_stationarity(*args)
        historical_calls = calls
        calls = 0
        actual = solver._final_stationarity(*args)
    assert calls == historical_calls
    assert report_bits(actual) == report_bits(expected)


def run_before_solver_import(script, *args):
    # Run against the same wheel or source overlay as the parent process.
    root = Path(dwd.__file__).resolve().parents[1]
    preamble = "import sys\nsys.path.insert(0, sys.argv[1])\n"
    result = subprocess.run([sys.executable, '-IB', '-c', preamble + dedent(script), str(root), *args],
                            text=True, capture_output=True)
    assert result.returncode == 0, result.stderr


def test_bounds_import_with_a_replaced_package_sibling(qualified_native_case):
    run_before_solver_import("""
        from types import SimpleNamespace
        from unittest.mock import patch
        import numpy as np
        import dwd
        from dwd import _feature_report_optimization, _compiled_affine_scores
        assert 'dwd._stationarity_bounds' not in sys.modules

        def refuse(*args, **kwargs):
            raise RuntimeError('substitute package sibling used during screening')

        with patch.object(dwd, '_compiled_scores', SimpleNamespace(_supported=refuse)):
            from dwd import _kernel_solver as solver
            n = 256
            y = np.ones(n)
            y[0] = -1.
            args = np.eye(n), y, y/n, .125, .5, 1.
            with patch.object(solver, '_stationarity_hooks_unchanged', return_value=False):
                expected = solver._final_stationarity(*args)
            actual = solver._final_stationarity(*args)
            assert {k: v.hex() for k, v in actual.items()} == {k: v.hex() for k, v in expected.items()}
    """)


@pytest.mark.parametrize('when', ['before', 'after'])
def test_replaced_support_policy_is_ignored(qualified_native_case, when):
    run_before_solver_import("""
        import numpy as np
        from dwd import _feature_report_optimization as support
        assert 'dwd._kernel_solver' not in sys.modules
        class UnknownPolicy:
            def __getattribute__(self, name):
                raise AssertionError('replaced policy was inspected')
            def __call__(self, *args):
                raise AssertionError('replaced policy was called')
        if sys.argv[2] == 'before':
            support._native_feature_reporting_available = UnknownPolicy()
        from dwd import _kernel_solver as solver
        if sys.argv[2] == 'after':
            support._native_feature_reporting_available = UnknownPolicy()
        n = 256
        y = np.ones(n)
        y[0] = -1.
        solver.affine_scores(np.eye(2), np.ones(2), .125, policy='compensated', _reporting=True)
        report = solver._final_stationarity(np.zeros((n, n)), y, y/n, .125, .5, 1.)
        assert report == {'rkhs_gradient_norm': .9921875, 'gradient_inf_norm': .9921875,
                          'intercept_gradient': -.9921875}
    """, when)


def test_cold_report_loads_affine_then_proves_intercept(qualified_native_case):
    run_before_solver_import("""
        from unittest.mock import patch
        import numpy as np
        from dwd import _kernel_solver as solver, _stationarity_bounds as bounds
        assert 'dwd._compiled_affine_scores' not in sys.modules
        n = 256
        y = np.ones(n)
        y[0] = -1.
        args = np.zeros((n, n)), y, y/n, .125, .5, 1.
        original = bounds.intercept_dominates
        verdicts = []
        def observe(*inputs):
            assert 'dwd._compiled_affine_scores' in sys.modules
            verdicts.append(original(*inputs))
            return verdicts[-1]
        with patch.object(bounds, 'intercept_dominates', observe), patch.object(bounds, 'plateau_mask') as plateau:
            actual = solver._final_stationarity(*args)
        plateau.assert_not_called()
        assert verdicts == [True]
        with patch.object(solver, '_stationarity_hooks_unchanged', return_value=False):
            reference = solver._final_stationarity(*args)
        assert reference.keys() == actual.keys()
        for key in reference:
            assert np.float64(actual[key]).tobytes() == np.float64(reference[key]).tobytes()
    """)


def test_machine_replaced_before_import_keeps_historical_reporting(qualified_native_case):
    run_before_solver_import("""
        import platform
        from unittest.mock import patch
        import numpy as np

        original_machine = platform.machine
        calls = 0
        armed = False
        def machine():
            global calls
            if armed:
                calls += 1
                if calls == 3:
                    raise RuntimeError('third platform probe')
            return original_machine()

        platform.machine = machine
        from dwd import _kernel_solver as solver
        n = 256
        y = np.ones(n)
        y[0] = -1.
        alpha = np.zeros(n)
        alpha[1::4] = 1.
        args = np.eye(n), y, alpha, .125, .5, 1.
        armed = True
        with patch.object(solver, '_stationarity_hooks_unchanged', return_value=False):
            expected = solver._final_stationarity(*args)
        historical_calls = calls
        calls = 0
        assert solver._final_stationarity(*args) == expected
        assert calls == historical_calls
    """)


def test_replaced_residual_loader_before_import_keeps_historical_report():
    run_before_solver_import("""
        from types import SimpleNamespace
        import numpy as np
        import dwd
        from dwd import _compiled_residual, _native_residual
        assert 'dwd._kernel_solver' not in sys.modules
        dwd._compiled_residual = SimpleNamespace(_ACCEL=_compiled_residual._ACCEL)
        from dwd import _kernel_solver
        n = 256
        y = np.ones(n)
        y[0] = -1.
        report = _kernel_solver._final_stationarity(np.zeros((n, n)), y, y/n, 0., .5, 1.)
        assert report == {'rkhs_gradient_norm': .9921875, 'gradient_inf_norm': .9921875,
                          'intercept_gradient': -.9921875}
    """)


def test_linear_fit_without_optional_compiled_affine_facade():
    run_before_solver_import("""
        import numpy as np
        from dwd.gen_kern_dwd import KernGDWD
        assert 'dwd._kernel_solver' not in sys.modules
        sys.modules['dwd._compiled_affine_scores'] = None
        X = np.array([[-2., 0.], [-1., 1.], [1., 0.], [2., -1.]])
        y = np.array([-1, -1, 1, 1])
        model = KernGDWD(kernel='linear', backend='lbfgs', max_iter=2).fit(X, y)
        assert model.diagnostics_['rkhs_geometry'] == 'linear_features'
        np.testing.assert_array_equal(model.predict(X), y)
    """)


@pytest.mark.parametrize('replacement', ['package_attribute', 'blocked_module'])
def test_public_rbf_fit_with_optional_support_replaced(replacement):
    run_before_solver_import("""
        from types import SimpleNamespace
        import numpy as np
        import dwd
        from dwd.gen_kern_dwd import KernGDWD
        from dwd import _feature_report_optimization
        assert 'dwd._kernel_solver' not in sys.modules
        if sys.argv[2] == 'package_attribute':
            dwd._feature_report_optimization = SimpleNamespace()
        else:
            sys.modules['dwd._feature_report_optimization'] = None
        X = np.array([[-2., 0.], [-1., 1.], [1., 0.], [2., -1.]])
        y = np.array([-1, -1, 1, 1])
        model = KernGDWD(kernel='rbf', max_iter=2, stopping='fixed', lambd=.125).fit(X, y)
        np.testing.assert_array_equal(model.predict(X), y)
        if sys.argv[2] == 'blocked_module':
            from dwd import _kernel_solver as solver
            n = 256
            labels = np.ones(n)
            labels[0] = -1.
            report = solver._final_stationarity(np.eye(n), labels, labels / n, .125, .5, 1.)
            assert report == dict(rkhs_gradient_norm=.9921875, gradient_inf_norm=.9921875,
                                  intercept_gradient=-.9921875)
    """, replacement)


@pytest.mark.parametrize('module_name', ['_affine_scores', '_kernel_scores'])
def test_native_scorer_package_attribute_replacement_is_observed(qualified_native_case, module_name):
    # The native facades look up these siblings on the package at call time.
    class Scorer:
        def __getattr__(self, name):
            raise RuntimeError('custom scorer lookup')

    with patch.object(dwd, module_name, Scorer()):
        with patch.object(solver, '_stationarity_hooks_unchanged', return_value=False):
            with pytest.raises(RuntimeError, match='custom scorer lookup'):
                solver._final_stationarity(*qualified_native_case)
        with pytest.raises(RuntimeError, match='custom scorer lookup'):
            solver._final_stationarity(*qualified_native_case)


@pytest.mark.parametrize('size', [2, 256])
def test_numpy_facade_needs_only_historical_report_operations(size):
    K = np.eye(size)
    y = np.ones(size)
    y[0] = -1.
    args = K, y, y / size, 0., .5, 1.
    with patch.object(solver, '_stationarity_hooks_unchanged', return_value=False):
        expected = solver._final_stationarity(*args)
    namespace = SimpleNamespace(**{name: getattr(np, name) for name in
                                   ('full', 'array', 'sqrt', 'isfinite', 'finfo', 'max', 'abs')})
    with patch.object(solver, 'np', namespace):
        got = solver._final_stationarity(*args)
    assert report_bits(got) == report_bits(expected)


def test_final_reporting_consumes_both_proofs_without_evaluating_full_actions():
    args = binary_case()
    with patch.object(solver, '_stationarity_hooks_unchanged', return_value=False):
        expected = solver._final_stationarity(*args)
    # Observe the calls with a qualified binary64 input even on portable CI.
    # The actual error bounds and the final report calculation run throughout.
    with patch.object(solver, '_stationarity_hooks_unchanged', return_value=True), \
            patch.object(bounds, 'eligible_inputs', return_value=True), \
            patch.object(solver, 'affine_scores', wraps=solver.affine_scores) as full_affine, \
            patch.object(solver, '_reporting_kernel_matvec', wraps=solver._reporting_kernel_matvec) as full_action:
        got = solver._final_stationarity(*args)
    full_affine.assert_not_called()
    full_action.assert_not_called()
    assert report_bits(got) == report_bits(expected)


@pytest.mark.parametrize('layout', ['C', 'F'])
@pytest.mark.parametrize('q', [.2, 1., 2.3])
def test_proved_plateau_and_unresolved_rows_preserve_loss_derivative(layout, q):
    n = 256
    K = np.eye(n, order=layout)
    y = np.tile([-1., 1.], n // 2)
    cutoff = q / (q + 1.)
    margins = np.resize([-.8, np.nextafter(cutoff, -np.inf), cutoff,
                         np.nextafter(cutoff, np.inf), cutoff + .1], n)
    alpha = y * margins
    mask = bounds.plateau_mask(K, y, alpha, 0., q)
    assert mask is not None
    np.testing.assert_array_equal(mask, margins == -.8)
    expected = solver.V_grad(y * solver.affine_scores(
        K, alpha, 0., policy='compensated', _reporting=True), q=q)
    actual = solver.V_grad(solver._screened_stationarity_margins(K, y, alpha, 0., q), q=q)
    assert expected.tobytes() == actual.tobytes()


def test_dominance_requires_both_maxima_and_preserves_negative_refusal():
    n = 256
    K = np.eye(n)
    # Infinity norm is .0625, the RKHS norm is 1. The intercept can win
    # either both or only the coordinate comparison, depending on its value.
    w = np.full(n, .0625)
    assert not bounds.intercept_dominates(K, w, .5)
    assert not bounds.intercept_dominates(K, w, 1.)
    assert bounds.intercept_dominates(K, w / 4, -.5)
    assert not bounds.intercept_dominates(K, w, -0.)
    guard = 100 * np.finfo(float).eps
    for factor in (.99, 1., 1.01):
        w = np.full(n, math.sqrt(guard / n) * factor)
        action = solver._reporting_kernel_matvec(-K, w)
        high, low = solver._products(w, action)
        raw = solver._fsum(high.tolist() + low.tolist())
        dominated = bounds.intercept_dominates(-K, w, .5)
        if raw < -guard:
            with pytest.raises(FloatingPointError, match='Negative'):
                solver._nonnegative_quadratic(raw, abs(raw), 'RKHS gradient norm squared')
            assert not dominated
        elif factor == .99:
            assert dominated


@pytest.mark.parametrize('site', ['eligible_inputs', 'plateau_mask', 'intercept_dominates',
                                  '_screened_stationarity_margins'])
def test_optional_scratch_failure_retries_historical_report(site):
    args = binary_case()
    with patch.object(solver, '_stationarity_hooks_unchanged', return_value=False):
        reference = solver._final_stationarity(*args)
    owner = solver if site.startswith('_') else bounds
    # Force eligibility for the failure injection also on portable builds.
    with patch.object(solver, '_stationarity_hooks_unchanged', return_value=True), \
            patch.object(bounds, 'eligible_inputs', return_value=True), \
            patch.object(owner, site, side_effect=MemoryError) as fail:
        actual = solver._final_stationarity(*args)
    fail.assert_called_once()
    assert report_bits(actual) == report_bits(reference)


def test_changed_sqrt_and_wider_labels_get_the_historical_result():
    K, y, alpha, b, lam, q = binary_case()
    sqrt = np.sqrt

    def changed_sqrt(value, *args, **kwargs):
        if np.isscalar(value) and value == 0.:
            return 2.
        return sqrt(value, *args, **kwargs)

    with patch.object(np, 'sqrt', changed_sqrt):
        result = solver._final_stationarity(K, y, alpha, b, lam, q)
        assert result['rkhs_gradient_norm'] == 2.
    # Replacing the solver's module binding leaves the real NumPy's public
    # sqrt untouched, while still changing the operation in the reference.
    proxy = SimpleNamespace(**vars(np))
    proxy.sqrt = changed_sqrt
    with patch.object(solver, 'np', proxy):
        result = solver._final_stationarity(K, y, alpha, b, lam, q)
        assert result['rkhs_gradient_norm'] == 2.
    wide = y.astype(np.longdouble)
    assert not bounds.eligible_inputs(K, wide, alpha, b, lam, q)
    assert not bounds.eligible_inputs(K, y, alpha, b, 2**2000, q)
    with np.errstate(under='raise'):
        assert not bounds.eligible_inputs(K, y, alpha, b, lam, q)
