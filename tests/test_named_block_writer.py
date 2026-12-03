"""Regression controls for positional calls and block writes in sklearn kernels."""
from textwrap import indent

from joblib import parallel_backend
import numpy as np
import pytest
from sklearn.metrics import pairwise

from dwd._named_dispatch import normalizer_layout, writer_matches
from dwd._named_executor import _compiled_body, _SPARSE_INPUT, _WRITER_CODE
from dwd._prediction_norms import _sklearn_dispatch_helper_ok
from dwd.gen_kern_dwd import KernGDWD, _linear_prediction_kernel


@pytest.mark.parametrize('family, target, value', [
    ('_dist_wrapper', 'matrix[:, rows]', 'block'),
    ('_transposed_dist_wrapper', 'matrix[rows, ...]', 'block.T'),
])
def test_writer_uses_one_evaluation_and_the_correct_block(family, target, value):
    signature = 'def write(kernel, matrix, rows, *arrays, **params):\n'
    call = 'kernel(*arrays, **params)'
    body = f'block = {call}\n{target} = {value}'
    reference = _WRITER_CODE[family]

    def matches(statements, header=signature):
        return writer_matches(_compiled_body(header + indent(statements, '    ')), reference)

    assert matches(body)
    assert matches(body.replace('rows', 'gamma'), signature.replace('rows', 'gamma'))
    assert not matches(body.replace(target, 'matrix[rows]'))
    assert not matches(f'block = {call}\n{target} = matrix')
    wrong_orientation = 'block.T' if value == 'block' else 'block'
    assert not matches(f'block = {call}\n{target} = {wrong_orientation}')
    assert not matches(body + f'\n{call}')
    assert not matches(body + '\nrows.stop')


def test_array_normalizer_keeps_the_namespace_keyword_binding():
    reference = _compiled_body(_SPARSE_INPUT)
    names = reference.co_varnames
    changed = reference.replace(co_varnames=('left', 'right', *names[2:]))
    assert normalizer_layout(changed, (reference,), array_api=True) == {
        '_return_float_dtype': '_return_float_dtype'}
    changed = reference.replace(co_varnames=(*names[:2], 'namespace', *names[3:]))
    assert normalizer_layout(changed, (reference,), array_api=True) is None


class InheritedKernGDWD(KernGDWD):
    pass


def _rename_argument(monkeypatch, function, slot, name, **changes):
    code = function.__code__
    names = list(code.co_varnames)
    names[slot] = name
    monkeypatch.setattr(function, '__code__', code.replace(co_varnames=tuple(names), **changes))


def _writer():
    return (getattr(pairwise, '_transposed_dist_wrapper', None)
            or pairwise._dist_wrapper)


@pytest.mark.parametrize('estimator', [KernGDWD, InheritedKernGDWD])
@pytest.mark.parametrize('options, allowed, collision', [
    ({'dense_output': True}, (), True),
    ({'dense_output': False}, (), True),
    ({'filter_params': True, 'dense_output': False}, ('dense_output',), True),
    ({'filter_params': True, 'dense_output': False, 'gamma': .125}, (), False),
    ({}, (), False),
])
def test_fitted_linear_writer_binds_only_forwarded_keywords(monkeypatch, estimator, options, allowed, collision):
    _rename_argument(monkeypatch, _writer(), 2, 'dense_output')
    monkeypatch.setitem(pairwise.KERNEL_PARAMS, 'linear', allowed)
    X = np.array([[-3., 1.], [-1., 2.], [2., -1.], [3., 1.]])
    Q = np.array([[-2., .5], [1.5, -1.], [3., 0.]])
    fit_jobs, predict_jobs = (1, 2) if collision else (2, 1)
    with parallel_backend('threading', n_jobs=fit_jobs):
        model = estimator(kernel='linear', kernel_kws=options, stopping='fixed', lambd=.03,
                          random_state=3, max_iter=8).fit(X, [-1, -1, 1, 1])
        expected = model.decision_function(Q)
        labels = model.predict(Q)
    with parallel_backend('threading', n_jobs=predict_jobs):
        assert (_linear_prediction_kernel(model) is not None) == collision
        np.testing.assert_allclose(model.decision_function(Q), expected, atol=1e-12, rtol=1e-12)
        np.testing.assert_array_equal(model.predict(Q), labels)


def test_executor_and_writer_check_only_keyword_bindable_slots(monkeypatch):
    def qualifies(keys):
        return _sklearn_dispatch_helper_ok(pairwise.pairwise_kernels, 'linear', forwarded=keys)

    with monkeypatch.context() as change:
        _rename_argument(change, pairwise._parallel_pairwise, 3, 'dense_output')
        for jobs in (1, 2):
            with parallel_backend('threading', n_jobs=jobs):
                assert qualifies(())
                assert not qualifies(('dense_output',))

    with parallel_backend('threading', n_jobs=2):
        for slot, changes in ((2, {'co_posonlyargcount': 3}), (4, {})):
            with monkeypatch.context() as change:
                _rename_argument(change, _writer(), slot, 'dense_output', **changes)
                assert qualifies(('dense_output',))


@pytest.mark.parametrize('predict_jobs', (1, 2, 3))
def test_replaying_a_removed_keyword_avoids_a_new_threaded_writer_collision(monkeypatch, predict_jobs):
    X = np.array([[-3., 1.], [-1., 2.], [2., -1.], [3., 1.]])
    Q = np.array([[-2., .5], [1.5, -1.], [3., 0.]])
    monkeypatch.setitem(pairwise.KERNEL_PARAMS, 'linear', ('dense_output',))
    with parallel_backend('threading', n_jobs=2):
        model = KernGDWD(kernel='linear', kernel_kws={'filter_params': True, 'dense_output': False},
                         stopping='fixed', max_iter=8, random_state=3).fit(X, [-1, -1, 1, 1])
        expected = model.decision_function(Q)
        labels = model.predict(Q)
    monkeypatch.setitem(pairwise.KERNEL_PARAMS, 'linear', ())
    _rename_argument(monkeypatch, _writer(), 2, 'dense_output')
    with parallel_backend('threading', n_jobs=predict_jobs):
        np.testing.assert_allclose(model.decision_function(Q, prediction_batch_size=2), expected)
        np.testing.assert_array_equal(model.predict(Q), labels)
