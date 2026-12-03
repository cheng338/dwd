"""Named Gaussian construction across dependency changes and cache generations."""
import pickle
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import sklearn
from scipy.sparse import csr_matrix
from sklearn.metrics import pairwise

import dwd
from dwd import kernel_utils
from dwd.gen_kern_dwd import KernGDWD, KernGDWDCV


class InheritedGaussian(KernGDWD):
    pass


def run_in_fresh_interpreter(script):
    roots = [str(Path(module.__file__).resolve().parents[1]) for module in (dwd, sklearn)]
    setup = "import sys\nsys.path[:0] = sys.argv[1:]\n"
    result = subprocess.run([sys.executable, '-IB', '-c', setup + script, *roots],
                            capture_output=True, text=True, timeout=90)
    assert result.returncode == 0, result.stderr


def model(cls=KernGDWD, kernel='rbf'):
    return cls(kernel=kernel, kernel_kws={'gamma': .5}, lambd=.01,
               stopping='fixed', max_iter=20, random_state=7)


@pytest.mark.parametrize('cls,family', [(KernGDWD, 'norm_sum'), (InheritedGaussian, 'sklearn')])
@pytest.mark.parametrize('sparse', [False, True])
def test_refit_rebuilds_old_preparation_and_keeps_gaussian_scores(monkeypatch, cls, family, sparse):
    rows = np.array([0., 1., 4., 5., 6., 9., 10., 11.])[:, None]
    query = np.array([2., 3., 7., 8.])[:, None]
    y = np.array([-1, -1, 1, 1, 1, -1, -1, -1])
    gram = np.exp(-.5 * (rows - rows.T) ** 2)
    cross = np.exp(-.5 * (query - rows.T) ** 2)
    reference = model(kernel='precomputed').fit(gram, y)
    expected = reference.decision_function(cross)
    train = float(2 ** 40) + rows
    shifted = float(2 ** 40) + query
    if sparse:
        train, shifted = csr_matrix(train), csr_matrix(shifted)

    old = model(cls).cv_init(train).fit(train, y)
    old.kernel_computation_ = f'guarded_{family}_rel_v2'
    old._cv_kernel_computation = old.kernel_computation_
    old._cv_rbf_generation = ('relative_guard_v2', old.kernel_computation_)
    old = pickle.loads(pickle.dumps(old))
    assert not old._cv_cache_matches(train)
    # Positive definite, dimensionally valid, and intentionally distinguishable
    # from the Gaussian. Consuming the stale cache would change the fit.
    old._cv_K = np.eye(len(y))
    registry_kernel = Mock(side_effect=AssertionError('used upstream RBF registry'))
    monkeypatch.setitem(pairwise.kernel_metrics(), 'rbf', registry_kernel)
    fitted = old.fit(train, y)
    prepared = model(cls).cv_init(train)
    assert prepared._cv_cache_matches(train)
    mode = f'owned_guarded_{family}_v1'
    assert prepared._cv_rbf_generation == ('owned_guarded_v1', mode)
    np.testing.assert_allclose(prepared._cv_K, gram, atol=1e-15, rtol=1e-14)
    cached = prepared.fit(train, y)
    for actual in (fitted, cached, pickle.loads(pickle.dumps(cached))):
        assert actual.kernel_computation_ == mode
        for batch in (None, 1, 3):
            np.testing.assert_allclose(actual.decision_function(shifted, prediction_batch_size=batch),
                                       expected, atol=5e-12, rtol=1e-12)
        np.testing.assert_array_equal(actual.predict(shifted), reference.predict(cross))
    registry_kernel.assert_not_called()


def test_cv_candidates_and_refit_keep_gaussian_under_registry_drift(monkeypatch):
    rows = np.array([0., .5, 1., 1.5, 4., 4.5, 5., 5.5])[:, None]
    X = float(2 ** 40) + rows
    y = np.repeat([-1, 1], 4)
    folds = [(np.array([1, 3, 5, 7]), np.array([0, 2, 4, 6])),
             (np.array([0, 2, 4, 6]), np.array([1, 3, 5, 7]))]
    settings = dict(lambd_vals=[.01, .05], q_vals=[1], cv=folds,
                    kernel_kws_vals=[{'gamma': .5}], stopping='fixed', max_iter=20, random_state=7)
    reference = KernGDWDCV(kernel='precomputed', **settings)
    gram = np.exp(-.5 * (rows - rows.T) ** 2)
    reference.fit(gram, y)
    upstream = Mock(side_effect=AssertionError('used upstream RBF registry'))
    monkeypatch.setitem(pairwise.kernel_metrics(), 'rbf', upstream)
    search = KernGDWDCV(kernel='rbf', **settings).fit(X, y)
    for actual, expected in zip(search.all_cv_results_, reference.all_cv_results_, strict=True):
        for key in ('train_score', 'test_score'):
            np.testing.assert_array_equal(actual[key], expected[key])
    assert search.best_params_ == reference.best_params_
    assert search.best_estimator_.kernel_computation_ == 'owned_guarded_norm_sum_v1'
    np.testing.assert_allclose(search.decision_function(X), reference.decision_function(gram),
                               rtol=1e-12, atol=1e-12)
    upstream.assert_not_called()


def test_explicit_dwd_dispatch_hook_controls_the_fit_and_batched_predictions(monkeypatch):
    train = np.array([0., 1., 4., 5.])[:, None]
    query = np.array([2., 3.])[:, None]
    y = [-1, -1, 1, 1]
    gram = np.exp(-.5 * (train - train.T) ** 2)
    cross = np.exp(-.5 * (query - train.T) ** 2)
    reference = model(kernel='precomputed').fit(.25 * gram, y)
    expected = reference.decision_function(.25 * cross)
    gaussian = model().fit(train, y).decision_function(query)
    assert np.max(np.abs(gaussian - expected)) > 1e-4

    original = kernel_utils.pairwise_kernels
    hook = Mock(side_effect=lambda *args, **kw: .25 * original(*args, **kw))
    monkeypatch.setattr(kernel_utils, 'pairwise_kernels', hook)
    actual = model().fit(train, y)
    assert actual.kernel_computation_ == 'sklearn'
    assert hook.called
    for batch in (None, 1):
        hook.reset_mock()
        np.testing.assert_allclose(actual.decision_function(query, prediction_batch_size=batch),
                                   expected, atol=1e-13, rtol=1e-12)
        assert hook.called


def test_dependency_dispatcher_replaced_before_import_and_rebound_after_fitting():
    script = """
import pickle
import numpy as np
from sklearn.metrics import pairwise
original = pairwise.pairwise_kernels
calls = []
def quarter(*args, **kwargs):
    calls.append('quarter')
    return .25 * original(*args, **kwargs)
def forbidden(*args, **kwargs):
    raise AssertionError('DWD called the rebound upstream dispatcher')
target = quarter
def forward(*args, **kwargs):
    return target(*args, **kwargs)
pairwise.pairwise_kernels = forward
rows = np.array([0., 1., 4., 5.])[:, None]
query = np.array([2., 3.])[:, None]
gram = np.exp(-.5 * (rows - rows.T) ** 2)
cross = np.exp(-.5 * (query - rows.T) ** 2)
np.testing.assert_allclose(forward(rows, metric='rbf', gamma=.5), .25 * gram)
assert calls == ['quarter'] and 'dwd' not in sys.modules
from dwd.gen_kern_dwd import KernGDWD
settings = dict(lambd=.01, stopping='fixed', max_iter=20, random_state=7)
labels = [-1, -1, 1, 1]
reference = KernGDWD(kernel='precomputed', **settings).fit(gram, labels)
scores = reference.decision_function(cross)
assert np.min(np.abs(scores)) > .001
class Child(KernGDWD):
    pass
X, Q = 2. ** 40 + rows, 2. ** 40 + query
for cls in (KernGDWD, Child):
    target = quarter
    def make():
        return cls(kernel='rbf', kernel_kws={'gamma': .5}, **settings)
    fresh = make().fit(X, labels)
    prepared = make().cv_init(X)
    target = forbidden
    cached = prepared.fit(X, labels)
    for active in (fresh, cached, pickle.loads(pickle.dumps(cached)), make().fit(X, labels)):
        for batch in (None, 1):
            np.testing.assert_allclose(active.decision_function(Q, prediction_batch_size=batch),
                                       scores, rtol=1e-12, atol=1e-13)
        np.testing.assert_array_equal(active.predict(Q), reference.predict(cross))
assert calls == ['quarter']
"""
    run_in_fresh_interpreter(script)


def test_cold_gaussian_without_optional_sparse_arithmetic_helpers():
    _check_cold_sparse_gaussian("""
for owner, name in ((sparsefuncs_fast, 'csr_row_norms'), (sparsefuncs, 'sparse_matmul_to_dense')):
    if hasattr(owner, name):
        delattr(owner, name)
""")


def test_cold_gaussian_with_changed_sparse_arithmetic_helpers():
    _check_cold_sparse_gaussian("""
def norm(X, *, squared=False):
    values = extmath.row_norms(X, squared=True)
    return values if squared else np.sqrt(values)

def dot(*, A, B):
    return (A @ B).toarray()

sparsefuncs_fast.csr_row_norms = norm
sparsefuncs.sparse_matmul_to_dense = dot
""")


def _check_cold_sparse_gaussian(dependency_change):
    run_in_fresh_interpreter("""
import numpy as np
from scipy.sparse import csr_array, csr_matrix
from sklearn.metrics import pairwise
from sklearn.utils import extmath, sparsefuncs, sparsefuncs_fast
assert 'dwd' not in sys.modules
""" + dependency_change + """
from dwd import _guarded_rbf
from dwd.gen_kern_dwd import KernGDWD
class Child(KernGDWD):
    pass
train = np.array([[0., 0.], [1., 0.], [1., 1.], [0., 2.], [3., 1.], [3., 2.]])
query = np.array([[0., 0.], [2.5, -1.], [3., 1.]])
labels = [-1, -1, -1, -1, 1, 1]
settings = dict(lambd=.01, stopping='fixed', max_iter=20, random_state=7)
def gaussian(left, right):
    return np.exp(-.5 * np.sum((left[:, None] - right) ** 2, axis=2))
gram, cross = gaussian(train, train), gaussian(query, train)
expected = KernGDWD(kernel='precomputed', **settings).fit(gram, labels)
for offset in (0., 2.**40):
    for representation in (np.asarray, csr_matrix, csr_array):
        X = representation(train + offset)
        for cls, family in ((KernGDWD, 'norm_sum'), (Child, 'sklearn')):
            actual = cls(kernel='rbf', kernel_kws={'gamma': .5}, **settings).cv_init(X)
            np.testing.assert_allclose(actual._cv_K, gram, rtol=2e-15, atol=1e-15)
            actual.fit(X, labels)
            assert actual.kernel_computation_ == 'owned_guarded_' + family + '_v1'
            for Q in (query + offset, csr_matrix(query + offset)):
                for batch in (None, 1):
                    np.testing.assert_allclose(actual.decision_function(Q, prediction_batch_size=batch),
                                               expected.decision_function(cross), rtol=1e-12, atol=1e-12)
                np.testing.assert_array_equal(actual.predict(Q), expected.predict(cross))

# The compiled row loop adds each square in CSR order. Each small square
# disappears when added after one, although their exact sum exceeds one ulp.
values = np.zeros((7, 17))
values[1] = [1.] + [2.**-27] * 16
values[3, 0], values[5, 0] = 1e155, 1e-200
with np.errstate(all='raise'):
    for constructor in (csr_matrix, csr_array):
        np.testing.assert_array_equal(_guarded_rbf._owned_row_norms(constructor(values)),
                                      [0., 1., 0., np.inf, 0., 0., 0.])
        np.testing.assert_array_equal(_guarded_rbf._owned_row_norms(constructor((3, 2))), np.zeros(3))
    # Overflowed/underflowed row-norm intermediates above are quiet, while
    # genuine exponent underflow still follows the caller's NumPy policy.
    X = csr_matrix([[0.], [1.]])
    for mode in _guarded_rbf.OWNED_MODES:
        with np.testing.assert_raises_regex(FloatingPointError, 'underflow'):
            _guarded_rbf.guarded_rbf(X, X, gamma=1e4, mode=mode, preserve_errors=True)
""")


def test_new_fits_import_without_historical_pair_validation_and_norm_helpers():
    run_in_fresh_interpreter("""
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.metrics import pairwise
from sklearn.utils import extmath
from sklearn import model_selection, svm

# Leave sklearn's own imports in place and retire the two aliases before
# importing any DWD code. Eligible fits have no need for either evaluator.
assert 'dwd' not in sys.modules
for owner, name in ((pairwise, 'check_pairwise_arrays'), (extmath, 'row_norms')):
    if hasattr(owner, name):
        delattr(owner, name)

from dwd.gen_kern_dwd import KernGDWD
train = np.array([0., 1., 4., 5., 8., 9.])[:, None]
query = np.array([.5, 3., 7.])[:, None]
labels = [-1, -1, 1, 1, -1, -1]
def gaussian(left, right):
    return np.exp(-.5 * (left - right.T)**2)
opts = dict(lambd=.04, stopping='fixed', max_iter=15, random_state=6)
reference = KernGDWD(kernel='precomputed', **opts).fit(gaussian(train, train), labels)
scores = reference.decision_function(gaussian(query, train))
callable_fit = KernGDWD(kernel=gaussian, **opts).fit(train, labels)
np.testing.assert_allclose(callable_fit.decision_function(query), scores, atol=1e-12)
for cast in (np.asarray, csr_matrix):
    X, Q = cast(train + 2.**40), cast(query + 2.**40)
    est = KernGDWD(kernel='rbf', kernel_kws={'gamma': .5}, **opts).cv_init(X).fit(X, labels)
    assert est.kernel_computation_ == 'owned_guarded_norm_sum_v1'
    for batch in (None, 1):
        np.testing.assert_allclose(est.decision_function(Q, prediction_batch_size=batch), scores, atol=1e-12)
    for historical in ('guarded_norm_sum_rel_v2', 'guarded_sklearn_rel_v1', 'norm_sum'):
        est.kernel_computation_ = historical
        for batch in (None, 1):
            with np.testing.assert_raises_regex(ValueError, 'Cannot verify.*RBF'):
                est.decision_function(Q, prediction_batch_size=batch)
""")
