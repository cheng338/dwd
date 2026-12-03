"""Wide reporting preserves the individual expanded-row calculation."""
from concurrent.futures import CancelledError, ThreadPoolExecutor
from contextlib import ExitStack, nullcontext
import os
from pathlib import Path
import platform
import subprocess
import sys
import threading
from types import FunctionType
from unittest.mock import Mock, patch

import numpy as np
import pytest
from threadpoolctl import ThreadpoolController, threadpool_limits

from dwd import _affine_scores as affine
from dwd import _kernel_scores as dot
from dwd import _wide_scores as wide


native_wide = pytest.mark.skipif(
    os.environ.get('DWD_TEST_NATIVE_WIDE_SCORES') != '1',
    reason='Requires a qualified native wide-scoring environment')


def inputs(width=4097, rows=19):
    rng = np.random.default_rng(6429)
    return rng.normal(size=(rows, width)), rng.normal(size=width)


def score(kind, K, alpha, indices, *, batched=True, context=nullcontext):
    split = dot._split_operand(alpha)
    output = np.full(len(K), -293.125)
    exact = np.zeros(len(K), dtype=bool)
    with context():
        try:
            if kind == 'dot':
                dot._expanded_dense_rows(K, alpha, indices, split, output,
                                         batch_enabled=batched, reporting=True)
            else:
                affine._expanded_dense_rows(K, alpha, .125, indices, split, output, exact,
                                            batch_enabled=batched, reporting=True)
        except (ArithmeticError, TypeError, ValueError, KeyError, IndexError) as exc:
            return output, exact, (type(exc), str(exc))
    return output, exact, None


def assert_same(actual, expected):
    assert actual[0].tobytes() == expected[0].tobytes()
    assert actual[1].tobytes() == expected[1].tobytes()
    assert actual[2] == expected[2]


@native_wide
@pytest.mark.parametrize('kind', ['dot', 'affine'])
def test_qualified_wide_report_uses_native_tiles(kind):
    K, alpha = inputs()
    original = wide.run_tiles
    completed = []

    def record(*args):
        accepted = original(*args)
        completed.append(accepted)
        return accepted

    expected = score(kind, K, alpha, range(len(K)), batched=False)
    with patch.object(wide, 'run_tiles', record):
        actual = score(kind, K, alpha, range(len(K)))
    assert completed == [True]
    assert_same(actual, expected)


@native_wide
@pytest.mark.parametrize('alias', ['ndarray', 'dtype'])
def test_missing_private_numpy_alias_replays_original_rows(alias, monkeypatch):
    core = sys.modules.get('numpy._core._multiarray_umath')
    if core is None or alias not in vars(core):
        pytest.skip('NumPy does not expose this native alias')
    if alias == 'ndarray':
        K, alpha = inputs()
    else:
        K, alpha = inputs(width=2731, rows=256)
    indices = range(len(K))
    expected = score('dot', K, alpha, indices, batched=False)
    assert expected[2] is None
    with monkeypatch.context() as hooks:
        if alias == 'ndarray':
            hooks.delattr(core, alias)
        else:
            # The worker-budget query can run Python between admission checks.
            def withdraw_alias(*args):
                hooks.delattr(core, alias)
                return 2
            hooks.setattr(wide, '_band_worker_count', withdraw_alias)
        actual = score('dot', K, alpha, indices)
        assert alias not in vars(core)
    assert_same(actual, expected)


@pytest.fixture
def paired_tiles(monkeypatch):
    calls = []
    run = wide.run_tiles

    def record(apply_tile, chunks, count, width, *, pair_workers):
        assert pair_workers == 2
        accepted = run(apply_tile, chunks, count, width, pair_workers=pair_workers)
        calls.append((count, accepted))
        return accepted

    monkeypatch.setattr(wide, 'run_tiles', record)
    return calls


@native_wide
@pytest.mark.parametrize('kind', ['dot', 'affine'])
@pytest.mark.parametrize('count,threads,calls', [
    (255, 2, []), (256, 1, []),
    (256, 2, [(256, True)]), (257, 2, [(256, True)]),
])
def test_capacity_two_reporting_admission(kind, count, threads, calls, paired_tiles):
    K, alpha = inputs(width=2731, rows=count)
    indices = np.arange(count, dtype=np.intp)[::-1].copy()
    indices[7] = indices[1]
    expected = score(kind, K, alpha, indices, batched=False)
    assert expected[2] is None
    with threadpool_limits(threads, user_api='blas'):
        assert_same(score(kind, K, alpha, indices), expected)
    assert paired_tiles == calls


@native_wide
@pytest.mark.parametrize('kind', ['dot', 'affine'])
def test_capacity_two_refusal_preserves_completed_prefix(kind, paired_tiles):
    K = np.zeros((257, 4096))
    alpha = np.ones(K.shape[1])
    K[:, 0] = 1.
    K[17, :2] = np.finfo(float).max
    K[99, 0] = np.nan
    indices = range(len(K))
    expected = score(kind, K, alpha, indices, batched=False)
    assert expected[2][0] is FloatingPointError
    assert np.all(expected[0][:17] != -293.125)
    assert np.all(expected[0][17:] == -293.125)
    with threadpool_limits(2, user_api='blas'):
        assert_same(score(kind, K, alpha, indices), expected)
    assert paired_tiles == [(256, False)]


@native_wide
def test_capacity_two_affine_postcheck_publishes_complete_pairs(monkeypatch):
    K = np.zeros((256, 2731))
    K[:, 0] = 1.
    alpha = np.ones(K.shape[1])
    output = np.full(len(K), -293.125)
    exact = np.ones(len(K), dtype=bool)
    failure = ArithmeticError('second score in the third pair')
    finish = affine._finish_score
    run = wide.run_tiles

    def finish_row(score, width, matrix, coef, b, sparse, index):
        if index == 5:
            raise failure
        return finish(score, width, matrix, coef, b, sparse, index)

    def fail_during_publication(*args, **kwargs):
        # Install the fault only after all real native tiles have succeeded.
        assert run(*args, **kwargs)
        monkeypatch.setattr(affine, '_finish_score', finish_row)
        return True

    monkeypatch.setattr(wide, 'run_tiles', fail_during_publication)
    with threadpool_limits(2, user_api='blas'), pytest.raises(ArithmeticError) as caught:
        affine._expanded_dense_rows(K, alpha, .125, range(len(K)),
                                    dot._split_operand(alpha), output, exact, reporting=True)
    assert caught.value is failure
    assert np.all(output[:4] == 1.125) and np.all(output[4:] == -293.125)
    assert not exact[:4].any() and exact[4:].all()


@native_wide
@pytest.mark.parametrize('kind', ['dot', 'affine'])
@pytest.mark.parametrize('error_type', [ValueError, CancelledError, KeyboardInterrupt, ExceptionGroup])
def test_capacity_two_controller_failure_before_tiles(kind, error_type, monkeypatch):
    K = np.zeros((256, 2731))
    K[:, 0] = 1.
    alpha = np.ones(K.shape[1])
    # Exercise the public threadpoolctl query with a failing registered BLAS provider.
    controller = next(p for p in ThreadpoolController().lib_controllers if p.user_api == 'blas')
    if error_type is ExceptionGroup:
        cancelled = ExceptionGroup('cancelled tasks', [CancelledError()])
        error = ExceptionGroup('worker count unavailable', [OSError(), cancelled])
    else:
        error = error_type('worker count unavailable')
    query = Mock(side_effect=error)
    monkeypatch.setattr(type(controller), 'get_num_threads', query)
    tile = Mock(side_effect=AssertionError('speculative tile before discovery completed'))
    run = wide.run_tiles

    def observe(apply_tile, *args, **kwargs):
        return run(tile, *args, **kwargs)

    monkeypatch.setattr(wide, 'run_tiles', observe)
    if error_type is ValueError:
        output, exact, failure = score(kind, K, alpha, range(len(K)))
        assert failure is None and not exact.any()
        assert np.all(output == (1. if kind == 'dot' else 1.125))
    else:
        with pytest.raises(error_type) as caught:
            score(kind, K, alpha, range(len(K)))
        assert caught.value is error
    query.assert_called()
    tile.assert_not_called()


@native_wide
@pytest.mark.parametrize('kind', ['dot', 'affine'])
@pytest.mark.parametrize('threads', [1, 2])
def test_capacity_two_controller_replaces_copyto(kind, threads, monkeypatch):
    K, alpha = inputs(width=2731, rows=256)
    indices = range(len(K))
    split = dot._split_operand(alpha)
    output = np.full(len(K), -293.125)
    exact = np.ones(len(K), dtype=bool)
    failure = RuntimeError('first row copy after discovery')
    copy = Mock(side_effect=failure)
    limits = []
    with threadpool_limits(threads, user_api='blas'), monkeypatch.context() as hooks:
        provider = next(p for p in ThreadpoolController().lib_controllers if p.user_api == 'blas')
        get_limit = type(provider).get_num_threads

        def change_copy(provider):
            limit = get_limit(provider)
            limits.append(limit)
            hooks.setattr(np, 'copyto', copy)
            return limit

        hooks.setattr(type(provider), 'get_num_threads', change_copy)
        with pytest.raises(RuntimeError) as caught:
            if kind == 'dot':
                dot._expanded_dense_rows(K, alpha, indices, split, output, reporting=True)
            else:
                affine._expanded_dense_rows(K, alpha, .125, indices, split, output, exact, reporting=True)
    assert limits and all(limit == threads for limit in limits)
    assert caught.value is failure
    copy.assert_called_once()
    assert np.all(output == -293.125) and exact.all()


@native_wide
@pytest.mark.parametrize('kind', ['dot', 'affine'])
def test_capacity_two_controller_changes_last_index(kind, monkeypatch, paired_tiles):
    K = np.zeros((257, 2731))
    K[:, 0] = 1.
    alpha = np.ones(K.shape[1])
    split = dot._split_operand(alpha)
    indices = np.arange(len(K), dtype=np.intp)

    def score_until_error():
        output = np.full(len(K), -293.125)
        exact = np.ones(len(K), dtype=bool)
        with pytest.raises(IndexError) as error:
            if kind == 'dot':
                dot._expanded_dense_rows(K, alpha, indices, split, output, reporting=True)
            else:
                affine._expanded_dense_rows(K, alpha, .125, indices, split, output, exact, reporting=True)
        return output, exact, (type(error.value), str(error.value))

    indices[-1] = len(K)
    with threadpool_limits(1, user_api='blas'):
        expected = score_until_error()
    assert np.all(expected[0][:-1] != -293.125) and expected[0][-1] == -293.125
    indices[-1] = len(K) - 1
    with threadpool_limits(2, user_api='blas'), monkeypatch.context() as hooks:
        provider = next(p for p in ThreadpoolController().lib_controllers if p.user_api == 'blas')
        get_limit = type(provider).get_num_threads

        def change_selection(provider):
            indices[-1] = len(K)
            return get_limit(provider)

        hooks.setattr(type(provider), 'get_num_threads', change_selection)
        actual = score_until_error()
    assert indices[-1] == len(K) and paired_tiles == []
    assert_same(actual, expected)


@native_wide
def test_capacity_two_controller_enables_caller_profiler(monkeypatch):
    K, alpha = inputs(width=2731, rows=256)
    indices = range(len(K))
    expected = score('dot', K, alpha, indices, batched=False)
    pool_starts = []
    observed = []
    pool_init = ThreadPoolExecutor.__init__.__code__

    def profile(frame, event, arg):
        if event == 'call' and frame.f_code is pool_init:
            pool_starts.append(True)

    previous = sys.getprofile()
    with threadpool_limits(2, user_api='blas'), monkeypatch.context() as hooks:
        provider = next(p for p in ThreadpoolController().lib_controllers if p.user_api == 'blas')
        get_limit = type(provider).get_num_threads

        def start_profile(provider):
            limit = get_limit(provider)
            observed.append(limit)
            sys.setprofile(profile)
            return limit

        hooks.setattr(type(provider), 'get_num_threads', start_profile)
        try:
            actual = score('dot', K, alpha, indices)
        finally:
            sys.setprofile(previous)
    assert observed and all(limit == 2 for limit in observed)
    assert not pool_starts
    assert_same(actual, expected)


@native_wide
@pytest.mark.parametrize('kind', ['dot', 'affine'])
@pytest.mark.parametrize('case', ['strided coefficients', 'missing dispatcher metadata'])
def test_capacity_two_ineligible_inputs_do_not_query_controllers(kind, case, monkeypatch):
    K, alpha = inputs(width=2731, rows=256)
    if case == 'strided coefficients':
        alpha = np.repeat(alpha, 2)[::2]
        assert not alpha.flags.c_contiguous
    indices = range(len(K))
    expected = score(kind, K, alpha, indices, batched=False)
    assert expected[2] is None
    provider = next(p for p in ThreadpoolController().lib_controllers if p.user_api == 'blas')
    query = Mock(return_value=2)
    monkeypatch.setattr(type(provider), 'get_num_threads', query)
    if case == 'missing dispatcher metadata':
        monkeypatch.delattr(np.may_share_memory, '__wrapped__')
        assert np.may_share_memory(K, K[0])
    assert_same(score(kind, K, alpha, indices), expected)
    query.assert_not_called()


@native_wide
@pytest.mark.parametrize('kind', ['dot', 'affine'])
@pytest.mark.parametrize('name', ['geterr', 'may_share_memory', 'all'])
def test_capacity_two_preserves_observed_validation_calls(kind, name, monkeypatch):
    K, alpha = inputs(width=2731, rows=256)
    indices = np.arange(len(K), dtype=np.intp)
    expected = score(kind, K, alpha, indices, batched=False)
    assert expected[2] is None
    provider = next(p for p in ThreadpoolController().lib_controllers if p.user_api == 'blas')
    query = Mock(return_value=2)
    observer = Mock(wraps=getattr(np, name))
    monkeypatch.setattr(type(provider), 'get_num_threads', query)
    monkeypatch.setattr(np, name, observer)
    # A 255-row selection uses the historical capacity-two validation.
    assert score(kind, K, alpha, indices[:-1])[2] is None
    historical_calls = observer.call_count
    assert historical_calls > 0
    observer.reset_mock()
    assert_same(score(kind, K, alpha, indices), expected)
    assert observer.call_count == historical_calls
    query.assert_not_called()


@native_wide
@pytest.mark.parametrize('kind', ['dot', 'affine'])
@pytest.mark.parametrize('delegate', ['machine', 'logical_and', 'reduction helper', 'in-place helper'])
def test_capacity_two_validates_with_original_delegates_once(kind, delegate, monkeypatch, paired_tiles):
    from dwd import _compiled_scores
    from numpy._core import fromnumeric

    K, alpha = inputs(width=2731, rows=256)
    indices = np.arange(len(K), dtype=np.intp)
    expected = score(kind, K, alpha, indices, batched=False)
    assert expected[2] is None
    calls = []
    census = []
    machine = platform.machine
    helper = fromnumeric._wrapreduction_any_all
    reduce = helper if delegate == 'reduction helper' else np.logical_and.reduce

    def observed_machine():
        if sys._getframe(1).f_code is _compiled_scores._supported.__code__:
            calls.append('machine')
            assert len(calls) == 1
        return machine()

    def observed_reduction(*args, **kwargs):
        calls.append('reduce')
        assert len(calls) <= 2
        if len(calls) == 2:
            limits.enter_context(threadpool_limits(1, user_api='blas'))
        return reduce(*args, **kwargs)

    with threadpool_limits(2, user_api='blas'), monkeypatch.context() as hooks:
        blas = ThreadpoolController().select(user_api='blas').lib_controllers
        assert {p.num_threads for p in blas} == {2}
        if delegate == 'machine':
            hooks.setattr(platform, 'machine', observed_machine)
        elif delegate == 'logical_and':
            hooks.setattr(np, 'logical_and', Mock(reduce=observed_reduction))
        elif delegate == 'reduction helper':
            hooks.setattr(fromnumeric, '_wrapreduction_any_all', observed_reduction)
        else:
            # Keep NumPy's function identity, globals, source filename and qualified name.
            code = helper.__code__
            reduce = FunctionType(code, helper.__globals__, helper.__name__, helper.__defaults__,
                                  helper.__closure__)

            def redirect(*args, **kwargs):
                return globals()['_dwd_test_observed_reduction'](*args, **kwargs)

            hooks.setattr(fromnumeric, '_dwd_test_observed_reduction', observed_reduction, raising=False)
            hooks.setattr(helper, '__code__', redirect.__code__.replace(
                co_filename=code.co_filename, co_name=code.co_name, co_qualname=code.co_qualname))
            discover = wide._band_worker_count

            def observe_census(*args):
                workers = discover(*args)
                census.append((len(calls), workers))
                return workers

            hooks.setattr(wide, '_band_worker_count', observe_census)
        with ExitStack() as limits:
            actual = score(kind, K, alpha, indices)
            assert {p.num_threads for p in blas} == ({2} if delegate == 'machine' else {1})
        assert {p.num_threads for p in blas} == {2}
    assert paired_tiles == []
    if delegate == 'in-place helper':
        assert census == [(2, 1)]
    assert calls == (['machine'] if delegate == 'machine' else ['reduce', 'reduce'])
    assert_same(actual, expected)


@native_wide
@pytest.mark.parametrize('kind', ['dot', 'affine'])
def test_capacity_two_controller_installs_mutating_validation(kind, monkeypatch, paired_tiles):
    K, alpha = inputs(width=2731, rows=256)
    all_values = np.all
    ordinary = score(kind, K, alpha, range(len(K)), batched=False)
    assert ordinary[2] is None

    def run(threads):
        indices = np.arange(len(K), dtype=np.intp)
        calls = []

        def change_after_bounds(mask, *args, **kwargs):
            result = all_values(mask, *args, **kwargs)
            calls.append(True)
            if len(calls) == 2:
                indices[129] = len(K)
            return result

        with threadpool_limits(threads, user_api='blas'), monkeypatch.context() as hooks:
            if threads == 1:
                hooks.setattr(np, 'all', change_after_bounds)
            else:
                provider = next(p for p in ThreadpoolController().lib_controllers if p.user_api == 'blas')
                get_limit = type(provider).get_num_threads

                def install_validation(provider):
                    hooks.setattr(np, 'all', change_after_bounds)
                    return get_limit(provider)

                hooks.setattr(type(provider), 'get_num_threads', install_validation)
                # Discovery follows validation. The newly installed hook first
                # participates when the caller makes a second reporting request.
                assert_same(score(kind, K, alpha, indices), ordinary)
                assert np.all is change_after_bounds and not calls
            actual = score(kind, K, alpha, indices)
        assert len(calls) == 2
        return actual

    expected = run(1)
    assert expected[2][0] is IndexError
    assert np.all(expected[0][:128] != -293.125) and np.all(expected[0][128:] == -293.125)
    assert_same(run(2), expected)
    assert paired_tiles == []


@native_wide
@pytest.mark.parametrize('kind', ['dot', 'affine'])
@pytest.mark.parametrize('change', ['binding', 'code'])
def test_controller_replacing_scorer_keeps_serial_pairs(kind, change, monkeypatch):
    from dwd import _compiled_affine_scores, _compiled_scores

    facade = _compiled_scores if kind == 'dot' else _compiled_affine_scores
    K, alpha = inputs(width=2731, rows=256)
    args = kind, K, alpha, range(len(K))
    expected = score(*args, batched=False)
    def unexpected(*args, **kwargs):
        raise AssertionError('a scorer changed during discovery was called')

    with threadpool_limits(2, user_api='blas'), monkeypatch.context() as hooks:
        provider = next(p for p in ThreadpoolController().lib_controllers if p.user_api == 'blas')
        def replace_scorer():
            if change == 'code':
                hooks.setattr(facade._try_wide_rows, '__code__', unexpected.__code__)
            else:
                hooks.setattr(facade, '_try_wide_rows', unexpected)
            return 2
        query = Mock(side_effect=replace_scorer)
        hooks.setattr(type(provider), 'get_num_threads', query)
        assert_same(score(*args), expected)
        query.assert_called()


@native_wide
def test_optional_code_inspection_can_be_denied():
    import dwd
    script = """
import runpy, sys
sys.path.insert(0, sys.argv[1])
tests = runpy.run_path(sys.argv[2])
target = tests['wide'].try_wide_rows
hits = []
def deny(event, args):
    if event == 'object.__getattr__' and args[0] is target and args[1] == '__code__':
        hits.append(True)
        raise PermissionError('code inspection unavailable')

cases = []
for width, count in [(64, 7), (2731, 256)]:
    K, alpha = tests['inputs'](width, count)
    for kind in ('dot', 'affine'):
        args = (kind, K, alpha, range(count))
        cases.append((args, tests['score'](*args, batched=False)))
sys.addaudithook(deny)
for args, expected in cases:
    tests['assert_same'](tests['score'](*args), expected)
    if len(args[-1]) == 7:
        assert not hits
assert len(hits) == 2
"""
    proc = subprocess.run([sys.executable, '-IB', '-c', script,
                           str(Path(dwd.__file__).resolve().parents[1]), __file__],
                          capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_wide_linear_feature_reporting_matches_both_scalar_sums():
    from dwd import _linear_feature_diagnostics as feature

    K, beta = inputs()
    selected = range(len(K))
    raw = score('dot', K, beta, selected, batched=False)
    joint = score('affine', K, beta, selected, batched=False)
    assert raw[2] is None and joint[2] is None
    scores, margins = feature._feature_scores_and_margins(K, beta, .125)
    assert scores.tobytes() == raw[0].tobytes()
    assert margins.tobytes() == joint[0].tobytes()


@pytest.mark.parametrize('kind', ['dot', 'affine'])
@pytest.mark.parametrize('width', [4096, 4097])
def test_selected_rows_at_wide_tile_boundary(kind, width):
    K, alpha = inputs(width)
    for indices in (range(len(K)), range(1, len(K), 2),
                    np.array([18, 3, 2, 0, 8, 8, 1, 7, 6], dtype=np.intp)):
        expected = score(kind, K, alpha, indices, batched=False)
        assert expected[2] is None
        assert_same(score(kind, K, alpha, indices), expected)


@pytest.mark.parametrize('kind', ['dot', 'affine'])
def test_first_failing_row_and_completed_prefix(kind):
    K, alpha = inputs()
    K.fill(0.)
    alpha.fill(1.)
    K[:, 0] = 1.
    K[9, :2] = np.finfo(float).max
    K[14, 0] = np.nan
    expected = score(kind, K, alpha, range(len(K)), batched=False)
    assert expected[2][0] is FloatingPointError
    assert np.all(expected[0][:9] != -293.125)
    assert np.all(expected[0][9:] == -293.125)
    assert_same(score(kind, K, alpha, range(len(K))), expected)


def test_affine_exact_recovery_after_overflowing_products():
    K, alpha = inputs()
    K.fill(0.)
    alpha.fill(0.)
    K[:, 0] = 1.
    K[12, :2] = np.finfo(float).max
    alpha[:2] = (2., -2.)
    expected = score('affine', K, alpha, range(len(K)), batched=False)
    assert expected[2] is None and np.flatnonzero(expected[1]).tolist() == [12]
    assert expected[0][12] == .125
    assert_same(score('affine', K, alpha, range(len(K))), expected)


@pytest.mark.parametrize('kind', ['dot', 'affine'])
@pytest.mark.parametrize('name', ['gettrace', 'getprofile'])
def test_wide_scoring_does_not_query_a_replaced_observer(kind, name):
    K, alpha = inputs()
    original = score(kind, K, alpha, range(len(K)), batched=False)
    def forbidden():
        raise AssertionError('replaced observer was called')
    assert_same(score(kind, K, alpha, range(len(K)),
                      context=lambda: patch.object(sys, name, forbidden)), original)


@pytest.mark.parametrize('kind', ['dot', 'affine'])
@pytest.mark.parametrize('setter,getter', [(threading.settrace, threading.gettrace),
                                           (threading.setprofile, threading.getprofile)])
def test_new_threads_with_observers_use_the_original_rows(kind, setter, getter):
    K, alpha = inputs(rows=65)
    indices = range(len(K))
    expected = score(kind, K, alpha, indices, batched=False)
    calls = []

    def observer(frame, event, arg):
        calls.append(event)
        return observer

    previous = getter()
    try:
        setter(observer)
        assert_same(score(kind, K, alpha, indices), expected)
    finally:
        setter(previous)
    assert not calls


@pytest.mark.parametrize('kind', ['dot', 'affine'])
def test_errstate_default_refusal_is_preserved(kind):
    defaults = getattr(np.errstate.__init__, '__kwdefaults__', None)
    if not isinstance(defaults, dict) or 'divide' not in defaults:
        pytest.skip('Different NumPy errstate implementation')
    K, alpha = inputs()
    def changed_default():
        return patch.dict(defaults, {'divide': 'invalid-mode'})
    expected = score(kind, K, alpha, range(len(K)), batched=False, context=changed_default)
    assert expected[2] is not None and np.all(expected[0] == -293.125)
    assert_same(score(kind, K, alpha, range(len(K)), context=changed_default), expected)


@pytest.mark.parametrize('kind', ['dot', 'affine'])
def test_errstate_slot_observes_the_original_rows(kind):
    slot = np.errstate.__dict__.get('_all')
    if slot is None:
        pytest.skip('Different NumPy errstate implementation')
    K, alpha = inputs()
    class ObservedSlot:
        def __init__(self):
            self.writes = 0
        def __get__(self, obj, owner):
            return slot.__get__(obj, owner)
        def __set__(self, obj, value):
            self.writes += 1
            if self.writes == 3:
                raise ArithmeticError('third errstate write')
            slot.__set__(obj, value)
    def observed():
        return patch.object(np.errstate, '_all', ObservedSlot())
    expected = score(kind, K, alpha, range(len(K)), batched=False, context=observed)
    assert expected[2] == (ArithmeticError, 'third errstate write')
    assert_same(score(kind, K, alpha, range(len(K)), context=observed), expected)


def test_observer_installed_before_first_package_import():
    import dwd
    code = """
import runpy, sys
from unittest.mock import patch
sys.path.insert(0, sys.argv[1])
with patch.object(sys, 'gettrace', wraps=sys.gettrace) as observer:
    tests = runpy.run_path(sys.argv[2])
    K, alpha = tests['inputs']()
    for kind in ('dot', 'affine'):
        expected = tests['score'](kind, K, alpha, range(len(K)), batched=False)
        observer.reset_mock()
        actual = tests['score'](kind, K, alpha, range(len(K)))
        tests['assert_same'](actual, expected)
        observer.assert_not_called()
"""
    source = Path(dwd.__file__).resolve().parents[1]
    proc = subprocess.run([sys.executable, '-IB', '-c', code, str(source), __file__],
                          capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


@pytest.mark.parametrize('when', ['before', 'after'])
@pytest.mark.parametrize('name', ['_make_extobj', 'umr_all'])
def test_numpy_code_redirect_preserves_first_scalar_failure(when, name):
    """The function, filename and qualified name can survive a code replacement."""
    methods = sys.modules.get('numpy._core._methods')
    fn = np.errstate.__enter__ if name == '_make_extobj' else getattr(methods, '_all', None)
    original = getattr(fn, '__code__', None)
    if original is None or name not in original.co_names:
        pytest.skip('Different NumPy implementation')
    import dwd
    code = """
import runpy, sys
import numpy as np
from numpy._core import _methods

sys.path.insert(0, sys.argv[1])
when, name = sys.argv[3:]
tests = runpy.run_path(sys.argv[2]) if when == 'after' else None
function = np.errstate.__enter__ if name == '_make_extobj' else _methods._all
code = function.__code__
delegate = function.__globals__[name]
active = False
def observed(*args, **kwargs):
    if active:
        raise ValueError('observed ' + name)
    return delegate(*args, **kwargs)
alias = '_observed_wide_delegate'
function.__globals__[alias] = observed
function.__code__ = code.replace(co_names=tuple(alias if n == name else n for n in code.co_names))
if tests is None:
    tests = runpy.run_path(sys.argv[2])
K, alpha = tests['inputs']()
active = True
for kind in ('dot', 'affine'):
    actual = tests['score'](kind, K, alpha, range(len(K)))
    expected = tests['score'](kind, K, alpha, range(len(K)), batched=False)
    assert expected[2] == (ValueError, 'observed ' + name), expected[2]
    tests['assert_same'](actual, expected)
active = False
"""
    source = Path(dwd.__file__).resolve().parents[1]
    proc = subprocess.run([sys.executable, '-IB', '-c', code, str(source), __file__, when, name],
                          capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
