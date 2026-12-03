"""Prepared named-linear fits must use the operator active when they fit."""

import ast
import inspect
import pickle
from collections import OrderedDict
from types import CodeType, MappingProxyType

import joblib
import numpy as np
import pytest
from sklearn.metrics import pairwise
from scipy.sparse import csr_matrix
from _kernel_cache_observer import assert_no_training_kernel_calls

from dwd import kernel_utils
from dwd.cv import run_cv
from dwd.gen_kern_dwd import KernGDWD, get_K_eig


def _data():
    rng = np.random.default_rng(809)
    X = rng.integers(-7, 7, (30, 5)).astype(float)
    y = np.where(X[:, 0] - .2 * X[:, 2] > .3, 1, -1)
    return X, y, rng.normal(size=(100, 5))


def _estimator(backend, kernel='linear'):
    return KernGDWD(kernel=kernel, backend=backend, lambd=.03, max_iter=20,
                    stopping='fixed', random_state=4)


def _quarter_parallel(monkeypatch):
    # Alter only the parallel return. The same executor object still computes
    # the ordinary Gram under a single-job context.
    executor = getattr(pairwise, '_parallel_pairwise', None)
    if executor is None:
        pytest.skip('This sklearn version uses another executor.')
    tree = ast.parse(inspect.getsource(executor))
    tail = tree.body[0].body[-1]
    assert isinstance(tail, ast.Return)
    tail.value = ast.BinOp(tail.value, ast.Mult(), ast.Constant(.25))
    replacement = {}
    exec(compile(ast.fix_missing_locations(tree), executor.__code__.co_filename, 'exec'),
         executor.__globals__, replacement)
    monkeypatch.setattr(executor, '__code__', replacement[executor.__name__].__code__)


@pytest.mark.parametrize('backend', ('auto', 'cholesky', 'spectral', 'lbfgs'))
@pytest.mark.parametrize('before,after', ((1, 1), (1, 2), (2, 1), (2, 2)))
def test_prepared_fit_tracks_live_parallel_operator(monkeypatch, backend, before, after):
    _quarter_parallel(monkeypatch)
    X, y, query = _data()
    with joblib.parallel_backend('threading', n_jobs=before):
        prepared = pickle.loads(pickle.dumps(_estimator(backend).cv_init(X)))
        np.testing.assert_array_equal(prepared._cv_K, (1 if before == 1 else .25) * (X @ X.T))
    with joblib.parallel_backend('threading', n_jobs=after):
        assert prepared._cv_cache_matches(X) == (before == after)
        prepared.fit(X, y)
        if backend in ('spectral', 'lbfgs'):
            assert prepared.diagnostics_['eigendecomposition_supplied'] == (before == after)
        scale = 1 if after == 1 else .25
        reference_eig = None
        if backend == 'lbfgs' and before == after:
            # CV preparation orders eigenpairs differently from a fresh solve.
            # Match L-BFGS coordinates using the independently expected Gram.
            reference_eig = get_K_eig(scale * (X @ X.T))
        reference = _estimator(backend, lambda left, right: scale * (left @ right.T))
        reference.fit(X, y, K_eig=reference_eig)
        np.testing.assert_allclose(prepared.decision_function(query), reference.decision_function(query),
                                   rtol=2e-9, atol=2e-10)
        np.testing.assert_array_equal(prepared.predict(query), reference.predict(query))


@pytest.mark.parametrize('scale', (1., .25))
def test_historical_cache_checks_actual_gram_once_per_fit(monkeypatch, scale):
    X, y, _ = _data()
    prepared = _estimator('spectral').cv_init(X)
    del prepared._cv_linear_jobs
    calls = []
    original = kernel_utils.pairwise_kernels

    def builder(*args, **kwargs):
        calls.append(kwargs['X'] is kwargs['Y'])
        return scale * original(*args, **kwargs)

    monkeypatch.setattr(kernel_utils, 'pairwise_kernels', builder)
    assert prepared._cv_cache_matches(X) == (scale == 1.)
    calls.clear()
    prepared.fit(X, y)
    assert calls == [True]
    assert prepared.diagnostics_['eigendecomposition_supplied'] == (scale == 1.)
    calls.clear()
    prepared.fit(X, y, K=prepared._cv_K, K_eig=prepared._K_eig)
    assert calls == []
    assert prepared.diagnostics_['eigendecomposition_supplied']


def test_overridden_cache_match_cannot_select_a_stale_linear_operator(monkeypatch):
    X, y, query = _data()
    prepared = _estimator('spectral').cv_init(X)
    monkeypatch.setattr(prepared, '_cv_cache_matches', lambda data: True)
    original = kernel_utils.pairwise_kernels
    monkeypatch.setattr(kernel_utils, 'pairwise_kernels',
                        lambda *args, **kwargs: .25 * original(*args, **kwargs))
    prepared.fit(X, y)
    assert not prepared.diagnostics_['eigendecomposition_supplied']
    reference = _estimator('spectral', lambda left, right: .25 * (left @ right.T)).fit(X, y)
    np.testing.assert_allclose(prepared.decision_function(query), reference.decision_function(query))


def test_standard_context_reuses_prepared_operator_without_construction():
    X, y, _ = _data()
    prepared = _estimator('spectral').cv_init(X)
    if prepared._cv_linear_jobs is None:
        pytest.skip('This installed dispatch requires an operator comparison.')
    with assert_no_training_kernel_calls():
        assert prepared._cv_cache_matches(X.copy())
        prepared.fit(X, y)
    assert prepared.diagnostics_['eigendecomposition_supplied']


@pytest.mark.parametrize('sparse', (False, True))
def test_cache_separates_feature_layouts(sparse):
    X = np.random.default_rng(41).normal(size=(30, 5))
    if sparse:
        X = csr_matrix(X)
        shape = X.shape
        other = csr_matrix((X.data.reshape(shape)[:, ::-1].ravel(),
                            X.indices.reshape(shape)[:, ::-1].ravel(), X.indptr.copy()),
                           shape=shape)
        assert (X != other).nnz == 0
    else:
        other = np.asfortranarray(X)
    prepared = _estimator('spectral').cv_init(X)
    assert prepared._cv_cache_matches(X.copy())
    assert not prepared._cv_cache_matches(other)


def test_cv_reuses_equal_operator_with_explicit_dispatcher_options(monkeypatch):
    import dwd.gen_kern_dwd as module
    original = module.get_K_eig
    calls = []

    def record(K):
        calls.append(K.shape)
        return original(K)

    monkeypatch.setattr(module, 'get_K_eig', record)
    X, y, _ = _data()
    estimator = _estimator('spectral').set_params(kernel_kws={'n_jobs': 1})
    run_cv(estimator, X, y, {'lambd': [.1, .2]}, cv=2, refit_best=False)
    assert len(calls) == 2


@pytest.mark.parametrize('fit_jobs', (1, 2))
@pytest.mark.parametrize('use_cv', (False, True))
def test_changed_jobs_preserve_or_decline_fitted_operator(monkeypatch, fit_jobs, use_cv):
    _quarter_parallel(monkeypatch)
    X, y, query = _data()
    with joblib.parallel_backend('threading', n_jobs=fit_jobs):
        model = _estimator('auto')
        if use_cv:
            model = run_cv(model, X, y, {'lambd': [.03, .1]}, cv=2)[2]
        else:
            model.fit(X, y)
        reference = _estimator('auto', lambda a, b: (1 if fit_jobs == 1 else .25) * (a @ b.T))
        reference.set_params(lambd=model.lambd).fit(X, y)
        expected = reference.decision_function(query)
        restored = pickle.loads(pickle.dumps(model))
        for clf in (model, restored):
            np.testing.assert_allclose(clf.decision_function(query), expected)
            np.testing.assert_array_equal(clf.predict(query), reference.predict(query))
    with joblib.parallel_backend('threading', n_jobs=3-fit_jobs):
        for clf in (model, restored):
            for batch in (None, 7):
                if fit_jobs == 2:
                    with pytest.raises(ValueError, match='effective job count changed from 2 to 1'):
                        clf.decision_function(query, prediction_batch_size=batch)
                    with pytest.raises(ValueError, match='fitted job count'):
                        clf.predict(query)
                else:
                    np.testing.assert_allclose(clf.decision_function(query, prediction_batch_size=batch),
                                               expected)
                    np.testing.assert_array_equal(clf.predict(query), reference.predict(query))


@pytest.mark.parametrize('explicit', (1, 2))
def test_explicit_jobs_preserved_across_ambient_context_change(monkeypatch, explicit):
    _quarter_parallel(monkeypatch)
    X, y, query = _data()
    with joblib.parallel_backend('threading', n_jobs=1):
        model = _estimator('auto').set_params(kernel_kws={'n_jobs': explicit}).fit(X, y)
        assert model._linear_kernel_context_[0] == explicit
        expected = model.decision_function(query)
    with joblib.parallel_backend('threading', n_jobs=2):
        np.testing.assert_array_equal(model.decision_function(query), expected)
        assert model.kernel_kws_ == {'n_jobs': explicit}


@pytest.mark.parametrize('overridden', ('get', 'keys'))
def test_custom_ordered_keywords_follow_actual_named_linear_evaluation(overridden):
    X, y, query = _data()
    options = OrderedDict(n_jobs=1)
    if overridden == 'get':
        def no_metadata_lookup(key, default=None):
            if key == 'n_jobs':
                raise AssertionError('The mapping cannot describe kernel worker metadata')
            return OrderedDict.get(options, key, default)
        options.get = no_metadata_lookup
    else:
        # Keyword expansion is the authoritative consumer of these keys.
        options.keys = lambda: ('n_jobs',)
    with joblib.parallel_config(backend='threading', n_jobs=2):
        expected = _estimator('auto').set_params(kernel_kws={'n_jobs': 1}).fit(X, y)
        model = _estimator('auto').set_params(kernel_kws=options).fit(X, y)
        assert not hasattr(model, '_linear_kernel_context_')
        np.testing.assert_array_equal(model.decision_function(query), expected.decision_function(query))
    with joblib.parallel_config(backend='sequential', n_jobs=1):
        np.testing.assert_array_equal(model.predict(query), expected.predict(query))


def test_standard_changed_jobs_use_current_dispatch_and_historical_models_still_score(monkeypatch):
    from dwd import gen_kern_dwd as module
    X, y, query = _data()
    with joblib.parallel_backend('threading', n_jobs=2):
        model = _estimator('auto').fit(X, y)
        expected = model.decision_function(query)
    with joblib.parallel_backend('threading', n_jobs=1):
        assert module._linear_prediction_kernel(model) is None
        np.testing.assert_allclose(model.decision_function(query), expected)
        del model._linear_kernel_context_
        def unexpected(*args):
            pytest.fail('Historical predictors have no recorded linear context.')
        monkeypatch.setattr(module, '_linear_prediction_kernel', unexpected)
        np.testing.assert_allclose(pickle.loads(pickle.dumps(model)).decision_function(query), expected)
    model.fit(X, y)
    assert hasattr(model, '_linear_kernel_context_')
    model.cv_init(X)
    assert not hasattr(model, '_linear_kernel_context_')
    model.fit(X, y)
    model.set_params(kernel=lambda a, b: a @ b.T).fit(X, y)
    assert not hasattr(model, '_linear_kernel_context_')


class _InheritedLinearEstimator(KernGDWD):
    pass


class _CustomLinearEstimator(KernGDWD):
    def _compute_kernel(self, X):
        return super()._compute_kernel(X)


@pytest.mark.parametrize('cls,kws', (
    (_InheritedLinearEstimator, None),
    (KernGDWD, {'filter_params': True}),
    (KernGDWD, {'filter_params': True, 'gamma': .5}),
    (KernGDWD, {'dense_output': True, 'filter_params': False}),
    (_CustomLinearEstimator, None),
))
def test_stock_job_changes_with_inherited_methods_and_explicit_options(cls, kws):
    X, y, query = _data()
    with joblib.parallel_backend('threading', n_jobs=1):
        model = cls(kernel='linear', kernel_kws=kws, stopping='fixed', max_iter=2).fit(X, y)
        expected = model.decision_function(query)
        if cls is _CustomLinearEstimator:
            assert not hasattr(model, '_linear_kernel_context_')
        elif hasattr(model, '_linear_kernel_context_'):
            assert model._linear_kernel_context_[:2] == (1, True)
    with joblib.parallel_backend('threading', n_jobs=2):
        np.testing.assert_allclose(model.decision_function(query), expected)


def test_empty_filter_does_not_consult_custom_allowlist(monkeypatch):
    class CustomAllowlist(set):
        def __contains__(self, key):
            pytest.fail('An empty keyword filter has no membership checks.')

    monkeypatch.setitem(pairwise.KERNEL_PARAMS, 'linear', CustomAllowlist(pairwise.KERNEL_PARAMS['linear']))
    X, y, query = _data()
    with joblib.parallel_backend('threading', n_jobs=1):
        model = _estimator('auto').set_params(kernel_kws={'filter_params': True}).fit(X, y)
        assert model._linear_kernel_context_ == (1, True)
        expected = model.decision_function(query)
    with joblib.parallel_backend('threading', n_jobs=2):
        np.testing.assert_allclose(model.decision_function(query), expected)


def _relocate_filter_table(monkeypatch):
    selector = inspect.unwrap(pairwise.pairwise_kernels)
    old, new = 'KERNEL_PARAMS', '_relocated_kernel_parameters'
    monkeypatch.setitem(selector.__globals__, new, selector.__globals__[old])

    def relocate(code):
        # Python 3.11 compiles the dictionary comprehension independently.
        return code.replace(co_names=tuple(new if s == old else s for s in code.co_names),
                            co_consts=tuple(relocate(c) if type(c) is CodeType else c
                                            for c in code.co_consts))

    monkeypatch.setattr(selector, '__code__', relocate(selector.__code__))
    # Using this stale spelling would wrongly forward gamma to linear_kernel.
    monkeypatch.setitem(selector.__globals__, old, {'linear': ('gamma',)})


@pytest.mark.parametrize('cls', (KernGDWD, _InheritedLinearEstimator))
@pytest.mark.parametrize('fit_jobs', (1, 2))
@pytest.mark.parametrize('relocated', (True, False))
def test_filtered_job_changes_preserve_or_decline_the_fitted_operator(monkeypatch, cls, fit_jobs, relocated):
    _quarter_parallel(monkeypatch)
    if relocated:
        _relocate_filter_table(monkeypatch)
    else:
        # The public evaluator still filters normally through a read-only table.
        monkeypatch.setattr(pairwise, 'KERNEL_PARAMS', MappingProxyType(dict(pairwise.KERNEL_PARAMS)))
    X, y, query = _data()
    model = cls(kernel='linear', kernel_kws={'filter_params': True, 'gamma': .5},
                stopping='fixed', max_iter=12, lambd=.03, random_state=4)
    with joblib.parallel_backend('threading', n_jobs=fit_jobs):
        model = pickle.loads(pickle.dumps(model.cv_init(X))).fit(X, y)
        expected = model.decision_function(query)
        labels = model.predict(query)
        reference = _estimator('auto', 'precomputed').set_params(max_iter=12)
        scale = 1 if fit_jobs == 1 else .25
        reference.fit(scale * (X @ X.T), y)
        np.testing.assert_allclose(expected, reference.decision_function(scale * (query @ X.T)))
        restored = pickle.loads(pickle.dumps(model))
        np.testing.assert_array_equal(restored.predict(query), labels)
    with joblib.parallel_backend('threading', n_jobs=3 - fit_jobs):
        for active in (model, restored):
            if relocated and fit_jobs == 1:
                np.testing.assert_allclose(active.decision_function(query, prediction_batch_size=5), expected)
                np.testing.assert_array_equal(active.predict(query), labels)
            else:
                with pytest.raises(ValueError, match='effective job count changed'):
                    active.decision_function(query, prediction_batch_size=5)
                with pytest.raises(ValueError, match='fitted job count'):
                    active.predict(query)


@pytest.mark.parametrize('fit_jobs,predict_jobs', ((1, 1), (2, 2), (1, 2), (2, 1)))
@pytest.mark.parametrize('readonly', (False, True))
@pytest.mark.parametrize('key,value', (('dense_output', False), ('gamma', .125)))
def test_changed_filter_replays_effective_fitted_keywords_on_sparse_rows(monkeypatch, fit_jobs, predict_jobs,
                                                                        readonly, key, value):
    X, y, query = _data()
    X, query = csr_matrix(X), csr_matrix(query)
    monkeypatch.setitem(pairwise.KERNEL_PARAMS, 'linear', ())
    with joblib.parallel_backend('threading', n_jobs=fit_jobs):
        model = _estimator('auto').set_params(kernel_kws={'filter_params': True, key: value})
        model.fit(X, y)
        expected = model.decision_function(query)
        labels = model.predict(query)
    # The new filter either forwards gamma to an evaluator that cannot bind
    # it or requests sparse output that cannot be assigned to a dense block.
    table = dict(pairwise.KERNEL_PARAMS, linear=(key,))
    monkeypatch.setattr(pairwise, 'KERNEL_PARAMS', MappingProxyType(table) if readonly else table)
    with joblib.parallel_backend('threading', n_jobs=predict_jobs):
        for active in (model, pickle.loads(pickle.dumps(model))):
            np.testing.assert_allclose(active.decision_function(query, prediction_batch_size=7), expected)
            np.testing.assert_array_equal(active.predict(query), labels)


@pytest.mark.parametrize('jobs', (1, 2))
@pytest.mark.parametrize('readonly', (False, True))
@pytest.mark.parametrize('key,value', (('dense_output', False), ('gamma', .25)))
def test_custom_registered_evaluator_keeps_its_fitted_keyword_at_original_count(monkeypatch, jobs, readonly,
                                                                              key, value):
    X, y, query = _data()
    calls = []

    def evaluator(left, right, **options):
        calls.append(options)
        return (.25 if key in options else 1.) * (left @ right.T)

    monkeypatch.setitem(pairwise.kernel_metrics(), 'linear', evaluator)
    monkeypatch.setitem(pairwise.KERNEL_PARAMS, 'linear', (key,))
    with joblib.parallel_backend('threading', n_jobs=jobs):
        model = _estimator('auto').set_params(kernel_kws={'filter_params': True, key: value})
        model.fit(X, y)
        expected = model.decision_function(query)
        labels = model.predict(query)
        table = dict(pairwise.KERNEL_PARAMS, linear=())
        monkeypatch.setattr(pairwise, 'KERNEL_PARAMS', MappingProxyType(table) if readonly else table)
        calls.clear()
        for active in (model, pickle.loads(pickle.dumps(model))):
            np.testing.assert_allclose(active.decision_function(query, prediction_batch_size=7), expected)
            np.testing.assert_array_equal(active.predict(query), labels)
        assert calls and all(options == {key: value} for options in calls)
    with joblib.parallel_backend('threading', n_jobs=3 - jobs):
        with pytest.raises(ValueError, match='effective job count changed'):
            model.predict(query)


@pytest.mark.parametrize('workers', (1, 2))
def test_filtered_replay_preserves_keyword_order(monkeypatch, workers):
    X, y, query = _data()
    observed = []

    def evaluator(left, right, **options):
        observed.append(tuple(options))
        left, right = left.copy(), right.copy()
        for name in options:
            if name == 'scale':
                left[:, 0] *= .25
                right[:, 0] *= .25
            else:
                left, right = left[:, ::-1], right[:, ::-1]
        return left @ right.T

    monkeypatch.setitem(pairwise.kernel_metrics(), 'linear', evaluator)
    with joblib.parallel_backend('threading', n_jobs=workers):
        for order in (('scale', 'reverse'), ('reverse', 'scale')):
            monkeypatch.setitem(pairwise.KERNEL_PARAMS, 'linear', order)
            options = dict.fromkeys(order, True)
            model = _estimator('auto').set_params(kernel_kws=dict(filter_params=True, **options)).fit(X, y)
            expected = model.decision_function(query)
            labels = model.predict(query)
            monkeypatch.setitem(pairwise.KERNEL_PARAMS, 'linear', ())
            observed.clear()
            for fitted in (model, pickle.loads(pickle.dumps(model))):
                np.testing.assert_allclose(fitted.decision_function(query, prediction_batch_size=7), expected)
                np.testing.assert_array_equal(fitted.predict(query), labels)
            assert observed and all(actual == order for actual in observed)


def test_old_two_field_filtered_state_preserves_its_public_path_and_count_guard(monkeypatch):
    X, y, query = _data()
    monkeypatch.setitem(pairwise.KERNEL_PARAMS, 'linear', ())
    with joblib.parallel_backend('threading', n_jobs=1):
        model = _estimator('auto').set_params(kernel_kws={'filter_params': True, 'gamma': .125}).fit(X, y)
        expected = model.decision_function(query)
        model._linear_kernel_context_ = model._linear_kernel_context_[:2]
        restored = pickle.loads(pickle.dumps(model))
        monkeypatch.setitem(pairwise.KERNEL_PARAMS, 'linear', ('unrelated',))
        np.testing.assert_array_equal(restored.decision_function(query), expected)
    with joblib.parallel_backend('threading', n_jobs=2):
        with pytest.raises(ValueError, match='effective job count changed'):
            restored.predict(query)
