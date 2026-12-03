"""Selective RBF distance repair, fitted-policy and cache regressions."""
import ast
import hashlib
import importlib
import math
import pickle
import subprocess
import sys
import types
import unittest
from fractions import Fraction
from contextlib import ExitStack
from collections import OrderedDict, UserDict
from functools import wraps
from inspect import getsource, unwrap
from pathlib import Path
from types import SimpleNamespace
from decimal import Decimal, localcontext
from unittest.mock import Mock, patch

import numpy as np
from scipy.sparse import csr_matrix, csr_array
import sklearn
import sklearn.metrics.pairwise as pw
import sklearn.utils.extmath as extmath
from threadpoolctl import threadpool_limits
from sklearn.utils.extmath import row_norms
from dwd.gen_kern_dwd import KernGDWD
from dwd import _rbf, kernel_utils as ku
from dwd import _prediction_norms as pn
from dwd import _guarded_rbf as guarded_module
from dwd._guarded_rbf import guarded_rbf, _packed_flags
from dwd._rbf import norm_sum_rbf
from dwd._direct_rbf import accurate_rbf

def oracle(X,Y,gamma):
    X=X.toarray() if hasattr(X,'toarray') else X
    Y=Y.toarray() if hasattr(Y,'toarray') else Y
    out=np.empty((len(X),len(Y)))
    with localcontext() as c:
        c.prec=100
        for i,x in enumerate(X):
            for j,y in enumerate(Y):
                squared=sum(((Fraction(float(a))-Fraction(float(b)))**2 for a,b in zip(x,y)),Fraction())
                exponent=squared*Fraction(float(gamma))
                out[i,j]=float((-(Decimal(exponent.numerator)/Decimal(exponent.denominator))).exp())
    return out

def hashes(a):
    arrays=(a.data,a.indices,a.indptr) if hasattr(a,'indptr') else (a,)
    return [hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest() for v in arrays]

def fit(X,y,**kwargs):
    return KernGDWD(kernel='rbf',kernel_kws={'gamma':.3},lambd=1e-3,
                    initialization='zero',stopping='fixed',max_iter=5,random_state=7,**kwargs).fit(X,y)


class InheritedKernGDWD(KernGDWD):
    """Exercise inherited construction and prediction without overrides."""


def legacy_fitted(model, family='sklearn', version='v2'):
    """Simulate fitted/prepared provenance written before DWD owned named RBF."""
    saved = pickle.loads(pickle.dumps(model))
    mode = f'guarded_{family}_rel_{version}'
    saved.kernel_computation_ = mode
    if hasattr(saved, '_cv_kernel_computation'):
        saved._cv_kernel_computation = mode
        saved._cv_rbf_generation = (f'relative_guard_{version}', mode)
    return saved


def shifted_model_and_query(estimator=KernGDWD, *, prepare=False):
    origin = float(2**40)
    train = (origin + np.array([0., 1., 4., 5.]))[:, None]
    query = (origin + np.array([2., 3.]))[:, None]
    model = estimator(kernel='rbf', kernel_kws={'gamma': .5}, lambd=.01,
                      stopping='fixed', max_iter=20, random_state=7)
    if prepare:
        model.cv_init(train)
    return model.fit(train, [-1, -1, 1, 1]), query


def assert_shifted_predictions(model, query, expected):
    for batch in (None, 1):
        scores = model.decision_function(query, prediction_batch_size=batch)
        np.testing.assert_allclose(scores, expected, rtol=1e-13, atol=1e-14)
    np.testing.assert_array_equal(model.predict(query), [-1, 1])


def compiled_function(impl, tree):
    function, = tree.body
    function.decorator_list = []
    namespace = {}
    exec(compile(ast.fix_missing_locations(tree), impl.__code__.co_filename, 'exec'), impl.__globals__, namespace)
    return namespace[function.name].__code__


def assert_named_linear_scale(factor):
    train = np.array([[-2., 1.], [-1., -2.], [1., 0.], [2., 1.], [3., 2.], [-3., -1.]])
    labels = np.where(train[:, 0] > 0, 1, -1)
    query = train + [.25, -.25]
    options = dict(backend='lbfgs', lambd=.05, stopping='fixed', max_iter=30, random_state=2)
    gram = factor * (train @ train.T)
    np.testing.assert_array_equal(pw.pairwise_kernels(train, metric='linear'), gram)
    reference = KernGDWD(kernel='precomputed', **options).fit(gram, labels)
    actual = KernGDWD(kernel='linear', **options).fit(train, labels)
    cross = factor * (query @ train.T)
    np.testing.assert_allclose(actual.decision_function(query), reference.decision_function(cross),
                               rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(actual.predict(query), reference.predict(cross))


def test_dispatcher_local_return_preserves_guarded_rbf(monkeypatch):
    impl = unwrap(pw.pairwise_kernels)
    tree = ast.parse(getsource(impl))
    function, = tree.body
    function.decorator_list = []
    tail = function.body[-1]
    if not isinstance(tail, ast.Return):
        raise unittest.SkipTest('dispatcher has no final return to rewrite')
    # Rewrite the actual installed call. A release that already returns a
    # local needs only that assignment and return replaced.
    count, call = 1, tail.value
    if isinstance(call, ast.Name) and isinstance(function.body[-2], ast.Assign):
        store = function.body[-2]
        if len(store.targets) == 1 and isinstance(store.targets[0], ast.Name) and store.targets[0].id == call.id:
            count, call = 2, store.value
    if not isinstance(call, ast.Call):
        raise unittest.SkipTest('dispatcher has no final call to rewrite')
    stock, query = shifted_model_and_query(prepare=True)
    expected = stock.decision_function(query)
    child, _ = shifted_model_and_query(InheritedKernGDWD)
    historical = legacy_fitted(child)
    raw = pw.pairwise_kernels(stock._Xfit, query, metric='rbf', gamma=.5)
    for result, equivalent in [('gram_matrix', True), ('0.5 * gram_matrix', False)]:
        ending = ast.parse('gram_matrix = None\nreturn ' + result).body
        ending[0].value = call
        function.body[-count:] = ending
        count = 2
        with monkeypatch.context() as change:
            change.setattr(impl, '__code__', compiled_function(impl, tree))
            observed = pw.pairwise_kernels(stock._Xfit, query, metric='rbf', gamma=.5)
            np.testing.assert_array_equal(observed, raw if equivalent else .5 * raw)
            for estimator, family in ((KernGDWD, 'norm_sum'), (InheritedKernGDWD, 'sklearn')):
                model, _ = shifted_model_and_query(estimator, prepare=True)
                assert_shifted_predictions(pickle.loads(pickle.dumps(model)), query, expected)
                assert model.kernel_computation_ == f'owned_guarded_{family}_v1'
            if equivalent:
                assert_shifted_predictions(historical, query, expected)
            else:
                with np.testing.assert_raises_regex(ValueError, 'matrix-level callable'):
                    historical.decision_function(query)
    assert_shifted_predictions(stock, query, expected)


def test_dispatcher_checks_the_kernel_import_level_and_module():
    impl = unwrap(pw.pairwise_kernels)
    tree = ast.parse(getsource(impl))
    function, = tree.body
    function.decorator_list = []
    imports = [node for node in ast.walk(function) if isinstance(node, ast.ImportFrom)
               and node.module in ('gaussian_process.kernels', 'sklearn.gaussian_process.kernels')]
    if len(imports) != 1:
        raise unittest.SkipTest('dispatcher uses a different Gaussian-process import')
    kernel_import, = imports
    for module in ('gaussian_process.kernels', 'sklearn.gaussian_process.kernels'):
        for level in (0, 1, 2, 3):
            kernel_import.module, kernel_import.level = module, level
            accepted = pn._dispatch_layout(compiled_function(impl, tree)) is not None
            assert accepted == (level == (0 if module.startswith('sklearn.') else 2))


def test_dispatcher_keeps_the_comprehension_cleanup_handler():
    code = unwrap(pw.pairwise_kernels).__code__
    if not code.co_exceptiontable:
        raise unittest.SkipTest('dispatcher has no inline comprehension cleanup')
    assert pn._dispatch_layout(code) is not None
    # Inspect descriptors only. This control never executes modified bytecode.
    assert not pn._dispatch_handlers_match(SimpleNamespace(co_exceptiontable=b''), code)


def test_named_fit_ignores_changes_to_unused_dispatch_branches(monkeypatch):
    impl = unwrap(pw.pairwise_kernels)
    tree = ast.parse(getsource(impl))
    branches = [node for node in ast.walk(tree) if isinstance(node, ast.If) and isinstance(node.test, ast.Compare)
                and any(isinstance(value, ast.Constant) and value.value == 'precomputed' for value in node.test.comparators)]
    if len(branches) != 1:
        raise unittest.SkipTest('dispatcher has no separate precomputed branch')
    branch, = branches
    branch.body = ast.parse('return check_pairwise_arrays(X, Y, precomputed=True)[0]').body
    tail = branch
    while len(tail.orelse) == 1 and isinstance(tail.orelse[0], ast.If):
        tail = tail.orelse[0]
    if not tail.orelse:
        tail.orelse = ast.parse("raise ValueError('unknown kernel')").body
    expected, query = shifted_model_and_query()
    scores = expected.decision_function(query)
    historical = legacy_fitted(shifted_model_and_query(InheritedKernGDWD)[0])
    monkeypatch.setattr(impl, '__code__', compiled_function(impl, tree))
    for estimator in (KernGDWD, InheritedKernGDWD):
        model, _ = shifted_model_and_query(estimator, prepare=True)
        assert_shifted_predictions(model, query, scores)
    # The old selector recognized the whole dispatch function, including the
    # unused precomputed branch. Retain that restriction for its saved marker.
    with np.testing.assert_raises_regex(ValueError, 'matrix-level callable'):
        historical.decision_function(query)


def test_named_executor_checks_the_returned_operator(monkeypatch):
    from joblib import parallel_backend
    executor = pn._EXECUTOR_IMPL
    if executor is None:
        raise unittest.SkipTest('no recognized sklearn pairwise executor')
    original, shifted = shifted_model_and_query(InheritedKernGDWD)
    historical = legacy_fitted(original)
    scores = original.decision_function(shifted)
    for scale in (False, True):
        tree = ast.parse(getsource(executor))

        class ReturnThroughLocal(ast.NodeTransformer):
            def visit_Return(self, node):
                ending = ast.parse('computed = None\nreturn ' + ('.25 * computed' if scale else 'computed')).body
                ending[0].value = node.value
                return ending

        ReturnThroughLocal().visit(tree)
        with monkeypatch.context() as change, parallel_backend('threading', n_jobs=2):
            change.setattr(executor, '__code__', compiled_function(executor, tree))
            assert_named_linear_scale(.25 if scale else 1.)
            model, _ = shifted_model_and_query(prepare=True)
            assert_shifted_predictions(model, shifted, scores)
            # Older fitted state recognizes the captured executor by identity.
            # Its guarded evaluator then computes Gaussian distances itself.
            assert_shifted_predictions(historical, shifted, scores)


def test_serial_executor_qualification_follows_the_active_joblib_context(monkeypatch):
    from joblib import parallel_backend
    executor = pn._EXECUTOR_IMPL
    if executor is None:
        raise unittest.SkipTest('no recognized sklearn pairwise executor')
    tree = ast.parse(getsource(executor))
    function, = tree.body
    parallel_return = function.body[-1]
    if not isinstance(parallel_return, ast.Return):
        raise unittest.SkipTest('executor has a different parallel return')
    parallel_return.value = ast.BinOp(parallel_return.value, ast.Mult(), ast.Constant(.25))
    original, query = shifted_model_and_query(InheritedKernGDWD)
    historical = legacy_fitted(original)
    scores = original.decision_function(query)
    monkeypatch.setattr(executor, '__code__', compiled_function(executor, tree))
    for workers in (1, 2, 1):
        with parallel_backend('threading', n_jobs=workers):
            model, _ = shifted_model_and_query(prepare=True)
            assert_shifted_predictions(model, query, scores)
            assert_named_linear_scale(1. if workers == 1 else .25)
            assert_shifted_predictions(historical, query, scores)


def test_parallel_writer_is_rechecked_after_a_successful_fit(monkeypatch):
    from joblib import parallel_backend
    executor = pn._EXECUTOR_IMPL
    if executor is None:
        raise unittest.SkipTest('no recognized sklearn pairwise executor')
    writers = [name for name in executor.__code__.co_names if name in ('_dist_wrapper', '_transposed_dist_wrapper')]
    if len(writers) != 1:
        raise unittest.SkipTest('different sklearn parallel assembly')
    writer = executor.__globals__[writers[0]]
    tree = ast.parse(getsource(writer))
    stores = [node for node in ast.walk(tree) if isinstance(node, ast.Assign)
              and any(isinstance(target, ast.Subscript) for target in node.targets)]
    if len(stores) != 1:
        raise unittest.SkipTest('different sklearn block writer')
    store, = stores
    store.value = ast.BinOp(store.value, ast.Mult(), ast.Constant(.25))
    with parallel_backend('threading', n_jobs=2):
        model, query = shifted_model_and_query(InheritedKernGDWD)
        historical = legacy_fitted(model)
        expected = model.decision_function(query)
        with monkeypatch.context() as change:
            change.setattr(writer, '__code__', compiled_function(writer, tree))
            assert_named_linear_scale(.25)
            assert_shifted_predictions(model, query, expected)
            assert_shifted_predictions(historical, query, expected)
        assert_shifted_predictions(model, query, expected)


def test_named_parallel_fit_ignores_euclidean_only_diagonal_code(monkeypatch):
    from joblib import parallel_backend
    executor = pn._EXECUTOR_IMPL
    if executor is None:
        raise unittest.SkipTest('no recognized sklearn pairwise executor')
    tree = ast.parse(getsource(executor))
    branches = [node for node in ast.walk(tree) if isinstance(node, ast.If)
                and any(isinstance(name, ast.Name) and name.id == 'euclidean_distances'
                        for name in ast.walk(node.test))]
    if len(branches) != 1:
        raise unittest.SkipTest('executor has no separate Euclidean diagonal branch')
    branch, = branches
    repair = ast.unparse(branch.body[0])
    if '(ret,' not in repair:
        raise unittest.SkipTest('executor has a different diagonal repair')
    branch.body = ast.parse('matrix = ret\n' + repair.replace('(ret,', '(matrix,', 1)).body
    with parallel_backend('threading', n_jobs=2):
        expected, query = shifted_model_and_query(InheritedKernGDWD)
        scores = expected.decision_function(query)
        historical = legacy_fitted(expected)
        monkeypatch.setattr(executor, '__code__', compiled_function(executor, tree))
        model, _ = shifted_model_and_query(InheritedKernGDWD, prepare=True)
        assert_shifted_predictions(model, query, scores)
        assert_shifted_predictions(historical, query, scores)


def test_named_fit_accepts_renamed_block_writer_and_normalizer(monkeypatch):
    from joblib import parallel_backend
    executor = pn._EXECUTOR_IMPL
    if executor is None:
        raise unittest.SkipTest('no sklearn pairwise executor')
    tree = ast.parse(getsource(executor))
    names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    writer = names.intersection(('_dist_wrapper', '_transposed_dist_wrapper'))
    normalizer = names.intersection(('_find_floating_dtype_allow_sparse', '_return_float_dtype'))
    if len(writer) != 1 or len(normalizer) != 1:
        raise unittest.SkipTest('different sklearn executor layout')
    renames = {writer.pop(): '_write_kernel_block', normalizer.pop(): '_prepare_kernel_input',
               'ret': 'blocks'}
    for name, alias in renames.items():
        if name in executor.__globals__:
            monkeypatch.setitem(executor.__globals__, alias, executor.__globals__[name])
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            node.id = renames.get(node.id, node.id)
    expected, query = shifted_model_and_query()
    scores = expected.decision_function(query)
    historical = legacy_fitted(shifted_model_and_query(InheritedKernGDWD)[0])
    monkeypatch.setattr(executor, '__code__', compiled_function(executor, tree))
    for workers in (1, 2):
        with parallel_backend('threading', n_jobs=workers):
            fitted, _ = shifted_model_and_query(prepare=True)
            assert_shifted_predictions(fitted, query, scores)
            assert_shifted_predictions(historical, query, scores)


def test_named_fit_accepts_input_normalizer_returned_through_local(monkeypatch):
    from joblib import parallel_backend
    normalize = getattr(pw, '_return_float_dtype', None)
    if normalize is None:
        raise unittest.SkipTest('different sklearn input normalization')
    tree = ast.parse(getsource(normalize))
    result = tree.body[0].body[-1]
    if not isinstance(result, ast.Return):
        raise unittest.SkipTest('different sklearn input normalization return')
    assignment, returned = ast.parse('normalized = None\nreturn normalized').body
    assignment.value = result.value
    tree.body[0].body[-1:] = [assignment, returned]
    expected, query = shifted_model_and_query()
    scores = expected.decision_function(query)
    historical = legacy_fitted(shifted_model_and_query(InheritedKernGDWD)[0])
    monkeypatch.setattr(normalize, '__code__', compiled_function(normalize, tree))
    for workers in (1, 2):
        with parallel_backend('threading', n_jobs=workers):
            fitted, _ = shifted_model_and_query(prepare=True)
            assert_shifted_predictions(fitted, query, scores)
            assert_shifted_predictions(historical, query, scores)


def test_named_geometry_rechecks_the_input_normalizer(monkeypatch):
    normalize = getattr(pw, '_return_float_dtype', None)
    if normalize is None:
        raise unittest.SkipTest('different sklearn input normalization')
    tree = ast.parse(getsource(normalize))
    result = tree.body[0].body[-1]
    if not (isinstance(result, ast.Return) and isinstance(result.value, ast.Tuple) and len(result.value.elts) == 3):
        raise unittest.SkipTest('different sklearn input normalization result')
    left, right, _ = result.value.elts
    result.value.elts[:2] = [ast.BinOp(left, ast.Mult(), ast.Constant(.5)),
                            ast.IfExp(ast.Compare(right, [ast.Is()], [ast.Constant(None)]), right,
                                      ast.BinOp(right, ast.Mult(), ast.Constant(.5)))]
    X = np.array([[-2., 1.], [-1., -2.], [1., 0.], [2., 1.], [3., 2.], [-3., -1.]])
    labels = np.where(X[:, 0] > 0, 1, -1)
    options = dict(backend='lbfgs', stopping='fixed', max_iter=30, lambd=.05)
    baseline, query = shifted_model_and_query()
    expected = baseline.decision_function(query)
    with monkeypatch.context() as change:
        change.setattr(normalize, '__code__', compiled_function(normalize, tree))
        assert not np.array_equal(pw.pairwise_kernels(X, metric='linear'), X @ X.T)
        for estimator in (KernGDWD, InheritedKernGDWD):
            fitted, _ = shifted_model_and_query(estimator, prepare=True)
            assert_shifted_predictions(fitted, query, expected)
        named = KernGDWD(kernel='linear', **options).fit(X, labels)
        custom = KernGDWD(kernel=lambda a, b: pw.pairwise_kernels(a, b, metric='linear'), **options).fit(X, labels)
        np.testing.assert_allclose(named.decision_function(X), custom.decision_function(X), rtol=1e-12, atol=1e-12)
    restored, _ = shifted_model_and_query()
    assert_shifted_predictions(restored, query, expected)


class GuardedRBFTests(unittest.TestCase):
    def test_public_registry_containers_keep_fresh_cached_and_restored_rbf(self):
        entries = pw.kernel_metrics()
        reference, query = shifted_model_and_query()
        train = reference._Xfit
        public = pw.pairwise_kernels(train, query, metric='rbf', gamma=.5)
        expected = reference.decision_function(query)
        for factory in (OrderedDict, UserDict, types.MappingProxyType):
            with self.subTest(factory=factory), patch.object(pw, 'PAIRWISE_KERNEL_FUNCTIONS', factory(entries)):
                self.assertIs(pw.kernel_metrics()['rbf'], pw.rbf_kernel)
                np.testing.assert_array_equal(pw.pairwise_kernels(train, query, metric='rbf', gamma=.5), public)
                for estimator, mode in ((KernGDWD, 'norm_sum'), (InheritedKernGDWD, 'sklearn')):
                    for prepare in (False, True):
                        fitted, _ = shifted_model_and_query(estimator, prepare=prepare)
                        self.assertEqual(fitted.kernel_computation_, f'owned_guarded_{mode}_v1')
                        assert_shifted_predictions(fitted, query, expected)
                        assert_shifted_predictions(pickle.loads(pickle.dumps(fitted)), query, expected)

    def test_registry_lookup_follows_subscription_and_rechecks_changed_entries(self):
        # dict.get bypasses an overridden __getitem__; sklearn dispatch uses
        # subscription. Keep the stored value unchanged while changing dispatch.
        class Registry(dict):
            def __getitem__(self, key):
                if key == 'rbf' and self.replacement is not None:
                    return self.replacement
                return super().__getitem__(key)

        registry = Registry(pw.kernel_metrics())
        registry.replacement = None
        with patch.object(pw, 'PAIRWISE_KERNEL_FUNCTIONS', registry):
            fresh, query = shifted_model_and_query(InheritedKernGDWD, prepare=True)
            replay = pickle.loads(pickle.dumps(fresh))
            historical = legacy_fitted(fresh)
            expected = fresh.decision_function(query)
            registry.replacement = Mock(side_effect=lambda *args, **kwargs: .25 * pw.rbf_kernel(*args, **kwargs))
            self.assertIs(registry.get('rbf'), pw.rbf_kernel)
            train = fresh._Xfit
            np.testing.assert_array_equal(pw.pairwise_kernels(train, query, metric='rbf', gamma=.5),
                                          .25 * pw.rbf_kernel(train, query, gamma=.5))
            registry.replacement.reset_mock()
            assert_shifted_predictions(replay, query, expected)
            assert fresh._cv_cache_matches(train)
            assert_shifted_predictions(fresh.fit(train, [-1, -1, 1, 1]), query, expected)
            model, _ = shifted_model_and_query()
            assert_shifted_predictions(model, query, expected)
            for options in ({}, {'prediction_batch_size': 1}):
                with self.assertRaisesRegex(ValueError, 'matrix-level callable'):
                    historical.decision_function(query, **options)
            self.assertFalse(historical._cv_cache_matches(train))
            # A separate accessor that advertises the old entry cannot vouch
            # for the live evaluator used by the actual sklearn dispatcher.
            with patch.object(pw, 'kernel_metrics', lambda: dict(registry)):
                with self.assertRaisesRegex(ValueError, 'matrix-level callable'):
                    historical.predict(query)
                assert_shifted_predictions(replay, query, expected)
            registry.replacement.assert_not_called()
            registry.replacement = None
            assert_shifted_predictions(replay, query, expected)

    def test_zero_argument_registry_forwarders_recheck_their_actual_target(self):
        original = pw.kernel_metrics
        target = original
        @wraps(original)
        def closed():
            return target()
        namespace = {'target': original}
        exec('def public(): return target()', namespace)
        for forward in (closed, namespace['public']):
            target = namespace['target'] = original
            try:
                with patch.object(pw, 'kernel_metrics', forward):
                    importlib.reload(pn)
                    fresh, query = shifted_model_and_query(InheritedKernGDWD, prepare=True)
                    historical = legacy_fitted(fresh)
                    expected = fresh.decision_function(query)
                    target = namespace['target'] = lambda: dict(original())
                    assert_shifted_predictions(fresh, query, expected)
                    with self.assertRaisesRegex(ValueError, 'matrix-level callable'):
                        historical.predict(query)
                    target = namespace['target'] = original
                    assert_shifted_predictions(fresh, query, expected)
            finally:
                importlib.reload(pn)

    def test_relocated_registry_before_import_uses_both_public_sklearn_apis(self):
        # Preserve sklearn's implementations and change their registry global
        # in a fresh interpreter, so importing DWD cannot capture the old name.
        script = '''
from collections import OrderedDict
from inspect import unwrap
import sys
sys.path[:0] = sys.argv[1:]
import numpy as np
from sklearn.metrics import pairwise
X = np.array([[0.], [1.], [4.], [5.]])
expected = pairwise.pairwise_kernels(X, metric='rbf', gamma=.5)
registry, executor = '_renamed_registry', '_renamed_executor'
renamed = {'PAIRWISE_KERNEL_FUNCTIONS': registry, '_parallel_pairwise': executor}
setattr(pairwise, registry, OrderedDict(pairwise.kernel_metrics()))
setattr(pairwise, executor, pairwise._parallel_pairwise)
for api in (pairwise.kernel_metrics, pairwise.pairwise_kernels):
    implementation = unwrap(api)
    code = implementation.__code__
    assert 'PAIRWISE_KERNEL_FUNCTIONS' in code.co_names
    implementation.__code__ = code.replace(co_names=tuple(renamed.get(n, n) for n in code.co_names))
delattr(pairwise, 'PAIRWISE_KERNEL_FUNCTIONS')
assert pairwise.kernel_metrics()['rbf'] is pairwise.rbf_kernel
np.testing.assert_array_equal(pairwise.pairwise_kernels(X, metric='rbf', gamma=.5), expected)
assert 'dwd' not in sys.modules
from dwd.gen_kern_dwd import KernGDWD
class Child(KernGDWD):
    pass
X += float(2**40)
query = float(2**40) + np.array([[2.], [3.]])
labels = [-1, -1, 1, 1]
params = dict(kernel='rbf', kernel_kws={'gamma': .5}, lambd=.01, stopping='fixed', max_iter=20, random_state=7)
model = KernGDWD(**params).cv_init(X).fit(X, labels)
assert model.kernel_computation_ == 'owned_guarded_norm_sum_v1'
np.testing.assert_array_equal(model.predict(query), [-1, 1])
child = Child(**params).cv_init(X).fit(X, labels)
assert child.kernel_computation_ == 'owned_guarded_sklearn_v1'
expected = child.decision_function(query)
import pickle
historical = pickle.loads(pickle.dumps(child))
historical.kernel_computation_ = 'guarded_sklearn_rel_v2'
historical._cv_kernel_computation = historical.kernel_computation_
historical._cv_rbf_generation = ('relative_guard_v2', historical.kernel_computation_)
# The old helper spelling still points to the genuine installed implementation.
# Only the renamed binding is active in public sklearn dispatch.
def scaled(*args, **kwargs):
    return .5 * pairwise._parallel_pairwise(*args, **kwargs)
setattr(pairwise, executor, scaled)
np.testing.assert_array_equal(pairwise.pairwise_kernels(X, query, metric='rbf', gamma=.5),
                              .5 * pairwise.rbf_kernel(X, query, gamma=.5))
for new in (KernGDWD(**params).fit(X, labels), pickle.loads(pickle.dumps(child)), child.fit(X, labels)):
    np.testing.assert_allclose(new.decision_function(query), expected, atol=1e-14)
try:
    historical.predict(query)
except ValueError as exc:
    assert 'matrix-level callable' in str(exc)
else:
    raise AssertionError('historical replay accepted changed dispatch through the renamed binding')
direct = KernGDWD(**params, rbf_computation='direct').fit(X, labels)
np.testing.assert_array_equal(direct.predict(query), [-1, 1])
matrix = lambda A, B, **kw: pairwise.pairwise_kernels(A, B, metric='rbf', **kw)
custom = KernGDWD(**dict(params, kernel=matrix)).fit(X, labels)
np.testing.assert_array_equal(custom._compute_kernel(query), .5 * pairwise.rbf_kernel(X, query, gamma=.5))
setattr(pairwise, executor, pairwise._parallel_pairwise)
np.testing.assert_array_equal(Child(**params).fit(X, labels).decision_function(query), expected)
'''
        import dwd
        roots = [str(Path(module.__file__).resolve().parents[1]) for module in (dwd, sklearn)]
        run = subprocess.run([sys.executable, '-IB', '-X', 'no_debug_ranges', '-c', script, *roots],
                             capture_output=True, text=True, timeout=60)
        self.assertEqual(run.returncode, 0, run.stderr)

    def test_active_parallel_helper_forwarding_scaled_and_restoration(self):
        original = pw._parallel_pairwise
        target = original
        def forward(*args, **kwargs):
            return target(*args, **kwargs)
        def scaled(*args, **kwargs):
            return .5 * original(*args, **kwargs)

        for at_import in (False, True):
            try:
                target = original
                with self.subTest(at_import=at_import), patch.object(pw, '_parallel_pairwise', forward):
                    if at_import:
                        importlib.reload(pn)
                    fresh, query = shifted_model_and_query(InheritedKernGDWD, prepare=True)
                    norm_first, _ = shifted_model_and_query()
                    replay = pickle.loads(pickle.dumps(fresh))
                    historical = legacy_fitted(fresh)
                    expected = replay.decision_function(query)
                    target = scaled
                    train = fresh._Xfit
                    np.testing.assert_array_equal(pw.pairwise_kernels(train, query, metric='rbf', gamma=.5),
                                                  .5 * pw.rbf_kernel(train, query, gamma=.5))
                    model, _ = shifted_model_and_query()
                    assert_shifted_predictions(model, query, expected)
                    assert_shifted_predictions(fresh.fit(train, [-1, -1, 1, 1]), query, expected)
                    assert_shifted_predictions(replay, query, expected)
                    for batch in (1, None):
                        with self.assertRaisesRegex(ValueError, 'matrix-level callable'):
                            historical.decision_function(query, prediction_batch_size=batch)
                    assert_shifted_predictions(norm_first, query, expected)
                    target = original
                    assert_shifted_predictions(replay, query, expected)
            finally:
                importlib.reload(pn)

    def test_alternate_named_dispatch_branch_only_affects_historical_replay(self):
        impl = unwrap(pw.pairwise_kernels)
        source = '''
def pairwise_kernels(X, Y=None, metric='linear', *, filter_params=False, n_jobs=None, **kwds):
    func = PAIRWISE_KERNEL_FUNCTIONS[metric]
    if metric == 'rbf':
        return 2 * _parallel_pairwise(X, Y, func, n_jobs, **kwds)
    return _parallel_pairwise(X, Y, func, n_jobs, **kwds)
'''
        namespace = {}
        exec(compile(source, pw.__file__, 'exec'), vars(pw), namespace)
        child, query = shifted_model_and_query(InheritedKernGDWD, prepare=True)
        train = child._Xfit
        expected = child.decision_function(query)
        historical = legacy_fitted(child)
        original = impl.__code__
        try:
            impl.__code__ = namespace['pairwise_kernels'].__code__
            public = pw.pairwise_kernels(train, query, metric='rbf', gamma=.5)
            np.testing.assert_array_equal(public, 2 * pw.rbf_kernel(train, query, gamma=.5))
            for prepare in (False, True):
                model, _ = shifted_model_and_query(prepare=prepare)
                assert_shifted_predictions(model, query, expected)
            assert_shifted_predictions(child, query, expected)
            with self.assertRaisesRegex(ValueError, 'matrix-level callable'):
                historical.predict(query)
        finally:
            impl.__code__ = original
        assert_shifted_predictions(child, query, expected)

    def test_explicit_evaluator_forwarders_preserve_default_and_recheck_changes(self):
        for hook in ('rbf_kernel', 'safe_sparse_dot'):
            original = getattr(pw, hook)
            target = original
            if hook == 'rbf_kernel':
                @wraps(original)
                def forward(X, Y=None, gamma=None):
                    return target(X, Y, gamma=gamma)
            else:
                @wraps(original)
                def forward(a, b, *, dense_output=False):
                    return target(a, b, dense_output=dense_output)
            try:
                with self.subTest(hook=hook), ExitStack() as scope:
                    scope.enter_context(patch.object(pw, hook, forward))
                    if hook == 'rbf_kernel':
                        scope.enter_context(patch.dict(pw.kernel_metrics(), rbf=forward))
                    else:
                        scope.enter_context(patch.object(extmath, hook, forward))
                    importlib.reload(pn)
                    fresh, query = shifted_model_and_query(prepare=True)
                    self.assertEqual(fresh.kernel_computation_, 'owned_guarded_norm_sum_v1')
                    np.testing.assert_array_equal(fresh.predict(query), [-1, 1])
                    saved, query = shifted_model_and_query(InheritedKernGDWD)
                    expected = saved.decision_function(query)
                    historical = legacy_fitted(saved)
                    if hook == 'rbf_kernel':
                        forward.__defaults__ = (None, 5.)
                    else:
                        forward.__kwdefaults__['dense_output'] = True
                    new, _ = shifted_model_and_query()
                    assert_shifted_predictions(new, query, expected)
                    assert_shifted_predictions(saved, query, expected)
                    with self.assertRaisesRegex(ValueError, 'matrix-level callable'):
                        historical.predict(query)
                    if hook == 'rbf_kernel':
                        forward.__defaults__ = (None, None)
                    else:
                        forward.__kwdefaults__['dense_output'] = False
                    target = lambda *args, **kwargs: .5 * original(*args, **kwargs)
                    assert_shifted_predictions(saved, query, expected)
                    with self.assertRaisesRegex(ValueError, 'matrix-level callable'):
                        historical.predict(query)
                    target = original
                    assert_shifted_predictions(saved, query, expected)
            finally:
                importlib.reload(pn)

    def test_relocated_sklearn_validation_decorator_keeps_cancellation_repair(self):
        # Model an sklearn module rename with exactly the installed decorator.
        # Keep the closure, wrapped implementation and validation globals.
        original = pw.rbf_kernel
        if (type(original) is not types.FunctionType or '__wrapped__' not in vars(original)
                or original.__code__.co_qualname != 'validate_params.<locals>.decorator.<locals>.wrapper'):
            self.skipTest('The installed sklearn RBF has no such validation decorator to relocate.')
        provider = types.ModuleType('sklearn._moved_test_validation')
        provider.__dict__.update(original.__globals__)
        provider.__name__ = 'sklearn._moved_test_validation'
        provider.__file__ = str(Path(sklearn.__file__).with_name('_moved_test_validation.py'))
        code = original.__code__.replace(co_filename=provider.__file__)
        relocated = wraps(original.__wrapped__)(types.FunctionType(
            code, provider.__dict__, argdefs=original.__defaults__, closure=original.__closure__))
        relocated.__kwdefaults__ = original.__kwdefaults__
        self.assertNotIn(provider.__name__, sys.modules)
        sys.modules[provider.__name__] = provider
        try:
            with (patch.object(pw, 'rbf_kernel', relocated),
                  patch.dict(pw.PAIRWISE_KERNEL_FUNCTIONS, rbf=relocated)):
                importlib.reload(pn)
                model, query = shifted_model_and_query()
                self.assertEqual(model.kernel_computation_, 'owned_guarded_norm_sum_v1')
                np.testing.assert_allclose(model._compute_kernel(query), oracle(model._Xfit, query, .5))
                np.testing.assert_array_equal(model.predict(query), [-1, 1])
        finally:
            del sys.modules[provider.__name__]
            importlib.reload(pn)

    def test_missing_private_validation_keeps_checked_shifted_predictions(self):
        import sklearn.utils

        validation = sklearn.utils.validation
        for missing in ('_assert_all_finite', '_get_config'):
            view = SimpleNamespace(**{name: value for name, value in vars(validation).items()
                                      if name != missing})
            with self.subTest(missing=missing):
                try:
                    with patch.object(sklearn.utils, 'validation', view):
                        importlib.reload(pn)
                        self.assertFalse(pn._validation_sources_unchanged())
                        model, query = shifted_model_and_query()
                        self.assertEqual(model.kernel_computation_, 'owned_guarded_norm_sum_v1')
                        np.testing.assert_array_equal(
                            np.sign(model.decision_function(query, prediction_batch_size=1)), [-1, 1])
                finally:
                    importlib.reload(pn)

    def test_named_and_direct_gaussian_ignore_an_opaque_sklearn_rbf_but_callable_uses_it(self):
        original = pw.PAIRWISE_KERNEL_FUNCTIONS['rbf']
        for multiplier in (1., .5):
            calls = []

            @wraps(original)
            def replaced(*args, **kwargs):
                calls.append(1)
                return multiplier * original(*args, **kwargs)

            if multiplier == .5:
                # A new dependency decorator can have exactly the evaluator's
                # source file and module globals but change its kernel values.
                replaced = wraps(original)(types.FunctionType(
                    replaced.__code__.replace(co_filename=pw.__file__), vars(pw),
                    closure=replaced.__closure__))
            with self.subTest(multiplier=multiplier):
                try:
                    with (patch.object(pw, 'rbf_kernel', replaced),
                          patch.dict(pw.PAIRWISE_KERNEL_FUNCTIONS, rbf=replaced)):
                        importlib.reload(pn)
                        owned, shifted = shifted_model_and_query()
                        np.testing.assert_allclose(owned._compute_kernel(shifted), oracle(owned._Xfit, shifted, .5))
                        np.testing.assert_array_equal(owned.predict(shifted), [-1, 1])
                        self.assertEqual(calls, [])
                        relative_train = np.array([[0.], [1.], [4.], [5.]])
                        relative_query = np.array([[2.], [3.]])
                        train = float(2**40) + relative_train
                        query = float(2**40) + relative_query
                        def make_model(**params):
                            return KernGDWD(kernel_kws={'gamma': .5}, lambd=.01, stopping='fixed',
                                            max_iter=20, random_state=7, **params)
                        custom = make_model(kernel=replaced).fit(train, [-1, -1, 1, 1])
                        cross = multiplier * original(train, query, gamma=.5)
                        np.testing.assert_array_equal(custom._compute_kernel(query), cross)
                        # The unrepaired hook can collapse the shifted Gram to a constant.
                        # Compare independent fits on distinct rows with margins on both sides of zero.
                        custom = make_model(kernel=replaced).fit(relative_train, [-1, -1, 1, 1])
                        cross = multiplier * original(relative_train, relative_query, gamma=.5)
                        np.testing.assert_array_equal(custom._compute_kernel(relative_query), cross)
                        precomputed = make_model(kernel='precomputed').fit(
                            multiplier * original(relative_train, relative_train, gamma=.5), [-1, -1, 1, 1])
                        expected = precomputed.decision_function(cross.T)
                        self.assertLess(expected[0], -1e-3)
                        self.assertGreater(expected[1], 1e-3)
                        np.testing.assert_allclose(custom.decision_function(relative_query), expected)
                        np.testing.assert_array_equal(custom.predict(relative_query), precomputed.predict(cross.T))
                        self.assertTrue(calls)
                        direct = make_model(kernel='rbf', rbf_computation='direct').fit(train, [-1, -1, 1, 1])
                        np.testing.assert_allclose(direct._compute_kernel(query), oracle(direct._Xfit, query, .5))
                        np.testing.assert_array_equal(direct.predict(query), [-1, 1])
                finally:
                    importlib.reload(pn)

    def test_only_legacy_guarded_prediction_refuses_opaque_sklearn_evaluator(self):
        model, query = shifted_model_and_query(InheritedKernGDWD)
        self.assertEqual(model.kernel_computation_, 'owned_guarded_sklearn_v1')
        expected = model.decision_function(query)
        historical = legacy_fitted(model)
        with patch.dict(pw.PAIRWISE_KERNEL_FUNCTIONS, rbf=Mock(wraps=pw.rbf_kernel)):
            assert_shifted_predictions(model, query, expected)
            with self.assertRaisesRegex(ValueError, 'matrix-level callable'):
                historical.decision_function(query, prediction_batch_size=1)

    def test_guarded_sklearn_rechecks_the_dot_used_by_euclidean_distances(self):
        rng = np.random.default_rng(124)
        train, query = rng.normal(size=(16, 7)), rng.normal(size=(13, 7))
        y = np.arange(16) % 2
        original = extmath.safe_sparse_dot
        calls = []
        @wraps(original)
        def scaled(*args, **kwargs):
            calls.append(1)
            return .5 * original(*args, **kwargs)

        for at_import in (False, True):
            target = original
            def forward(*args, **kwargs):
                return target(*args, **kwargs)
            new = InheritedKernGDWD(kernel='rbf', kernel_kws={'gamma': .15},
                lambd=.1, stopping='fixed', max_iter=5, initialization='zero',
                prediction_batch_size=4).cv_init(train).fit(train, y)
            historical = legacy_fitted(new)
            expected = historical.predict(query)
            try:
                with ExitStack() as scope:
                    if at_import:
                        for owner in (pw, extmath, _rbf, guarded_module):
                            scope.enter_context(patch.object(owner, 'safe_sparse_dot', forward))
                        importlib.reload(pn)
                    if at_import:
                        target = scaled
                    else:
                        scope.enter_context(patch.object(pw, 'safe_sparse_dot', scaled))
                    for version in ('v1', 'v2'):
                        historical.kernel_computation_ = 'guarded_sklearn_rel_' + version
                        for active in (historical, pickle.loads(pickle.dumps(historical))):
                            with self.subTest(version=version, at_import=at_import):
                                for options in ({}, {'prediction_batch_size': None}):
                                    with self.assertRaisesRegex(ValueError, 'matrix-level callable'):
                                        active.decision_function(query, **options)
                                with self.assertRaisesRegex(ValueError, 'matrix-level callable'):
                                    active.predict(query)
                    self.assertFalse(historical._cv_cache_matches(train))
                    if not at_import:
                        # Only an upstream alias changed in this branch.
                        self.assertTrue(new._cv_cache_matches(train))
                        np.testing.assert_array_equal(new.fit(train, y).predict(query), expected)
                # Restoring sklearn's helper restores guarded replay.
                target = original
                np.testing.assert_array_equal(active.predict(query), expected)
            finally:
                importlib.reload(pn)
        self.assertEqual(calls, [])

    def test_fitted_guarded_replay_ignores_unrelated_hooks(self):
        cases = (
            (KernGDWD, 'norm_sum', ((ku, 'pairwise_kernels'),)),
            (InheritedKernGDWD, 'sklearn',
             ((_rbf, 'norm_sum_rbf'), (_rbf, '_norm_sum_rbf_with_norms'), (_rbf, 'row_norms'),
              (pw, 'pairwise_kernels'), (pw, 'rbf_kernel'), (extmath, 'row_norms'))),
        )
        for estimator, family, hooks in cases:
            owned, query = shifted_model_and_query(estimator)
            model = legacy_fitted(owned, family)
            expected = model.decision_function(query)
            for version in ('v1', 'v2'):
                model.kernel_computation_ = f'guarded_{family}_rel_{version}'
                restored = pickle.loads(pickle.dumps(model))
                for owner, name in hooks:
                    with self.subTest(mode=model.kernel_computation_, owner=owner.__name__, hook=name):
                        try:
                            with patch.object(owner, name, wraps=getattr(owner, name)) as unused:
                                assert_shifted_predictions(restored, query, expected)
                                importlib.reload(pn)
                                assert_shifted_predictions(restored, query, expected)
                                unused.assert_not_called()
                        finally:
                            importlib.reload(pn)

    def test_restoring_fallback_hooks_restores_guarded_predictions(self):
        cases = (
            (KernGDWD, (ku, 'pairwise_kernels'),
             ((_rbf, 'row_norms'), (_rbf, 'norm_sum_rbf'), (_rbf, '_norm_sum_rbf_with_norms'))),
            (InheritedKernGDWD, (_rbf, 'norm_sum_rbf'),
             ((ku, 'pairwise_kernels'), (pw, 'row_norms'), (pw, 'euclidean_distances'),
              (pw, 'check_pairwise_arrays'), (pw.PAIRWISE_KERNEL_FUNCTIONS, 'rbf'))),
        )
        for estimator, (other, other_name), hooks in cases:
            owned, query = shifted_model_and_query(estimator)
            model = legacy_fitted(owned, 'norm_sum' if estimator is KernGDWD else 'sklearn')
            expected = model.decision_function(query)
            for owner, name in hooks:
                with self.subTest(estimator=estimator.__name__, hook=name):
                    try:
                        with patch.object(other, other_name, wraps=getattr(other, other_name)) as unused:
                            if isinstance(owner, dict):
                                used = Mock(wraps=owner[name])
                                replacement = patch.dict(owner, {name: used})
                            else:
                                used = Mock(wraps=getattr(owner, name))
                                replacement = patch.object(owner, name, used)
                            with replacement:
                                importlib.reload(pn)
                                if owner is pw or owner is pw.PAIRWISE_KERNEL_FUNCTIONS:
                                    with self.assertRaisesRegex(ValueError, 'matrix-level callable'):
                                        model.decision_function(query, prediction_batch_size=None)
                                    used.assert_not_called()
                                else:
                                    model.decision_function(query, prediction_batch_size=None)
                                    used.assert_called()
                            assert_shifted_predictions(model, query, expected)
                            unused.assert_not_called()
                    finally:
                        importlib.reload(pn)

    def test_integrated_fitted_cache_hook_and_error_policy_lifecycle(self):
        records=[]
        def record(case,**data):
            records.append({'case':case,**data})
        with threadpool_limits(1):
            rng=np.random.default_rng(912)
            for n,p,m in [(32,16,17),(8,4096,5),(65,7,71),(1,7,1)]:
                X=rng.normal(size=(n,p));Y=rng.normal(size=(m,p))
                for mode in ('sklearn','norm_sum'):
                    expected=pw.rbf_kernel(X,Y,gamma=.1) if mode=='sklearn' else norm_sum_rbf(X,Y,gamma=.1)
                    actual=guarded_rbf(X,Y,gamma=.1,mode=mode)
                    assert np.array_equal(expected,actual),(n,p,m,mode,np.max(np.abs(expected-actual)))
                    norms=row_norms(X,squared=True)
                    assert np.array_equal(actual,guarded_rbf(X,Y,gamma=.1,mode=mode,x_norm=norms))
                    owned = f'owned_guarded_{mode}_v1'
                    np.testing.assert_array_equal(guarded_rbf(X, Y, gamma=.1, mode=owned,
                                                              preserve_errors=True), expected)
                    record('ordinary-unflagged',n=n,p=p,m=m,mode=mode,bitwise_equal=True)
            delta=np.array([[0,0,0],[.125,.25,-.5],[1,-1,2],[0,0,0],[-2,4,-8]],dtype=float)
            cases=[('small-offset',delta,.125),('large-offset',delta+2**40,.125),
                   ('one-ulp',np.array([[2**40,0],[np.nextafter(float(2**40),np.inf),0]]),2**20),
                   ('overflow',np.array([[0.],[1e155],[2e155]]),1e-308),
                   ('subnormal-gamma',np.array([[0.],[1e161]]),5e-324),
                   ('underflow-distance',np.array([[0.],[1e-160],[2e-160]]),1e308),
                   ('zero-gamma',np.array([[-1e308],[1e308]]),0.)]
            for name,X,gamma in cases:
                ref=oracle(X,X,gamma)
                for mode in ('sklearn','norm_sum'):
                    K=guarded_rbf(X,X,gamma=gamma,mode=mode,self_kernel=True)
                    cross=guarded_rbf(X,X.copy(),gamma=gamma,mode=mode)
                    assert np.allclose(K,ref,rtol=4e-15,atol=1e-15),(name,mode,K,ref)
                    assert np.array_equal(K,cross),(name,mode)
                    owned = f'owned_guarded_{mode}_v1'
                    for right in (X, X.copy()):
                        candidate = guarded_rbf(X, right, gamma=gamma, mode=owned, preserve_errors=True)
                        np.testing.assert_allclose(candidate, ref, rtol=4e-15, atol=1e-15)
                    record(name,mode=mode,max_oracle_error=float(np.max(np.abs(K-ref))),self_cross_equal=True)
            X=delta+2**40
            for left,right in [(X,csr_matrix(X)),(csr_matrix(X),X),(csr_array(X),csr_array(X))]:
                before=(hashes(left),hashes(right))
                K=guarded_rbf(left,right,gamma=.125)
                assert np.allclose(K,oracle(X,X,.125),rtol=4e-15,atol=1e-15)
                for mode in ('owned_guarded_norm_sum_v1', 'owned_guarded_sklearn_v1'):
                    candidate = guarded_rbf(left, right, gamma=.125, mode=mode, preserve_errors=True)
                    np.testing.assert_allclose(candidate, oracle(X,X,.125), rtol=4e-15, atol=1e-15)
                assert before==(hashes(left),hashes(right))
                record('mixed-and-sparse',left=type(left).__name__,right=type(right).__name__)
            rng=np.random.default_rng(20260908);rng.normal(size=(120,5))
            X=np.repeat(rng.normal(size=(4,3)),20,axis=0);y=np.tile([-1,1],40)
            model=KernGDWD(kernel='rbf',kernel_kws={'gamma':.3},q=1,lambd=1e-12,max_iter=20,
                           stopping='fixed',initialization='zero',random_state=7,backend='auto').fit(X,y)
            assert model.kernel_computation_=='owned_guarded_norm_sum_v1'
            K=model._compute_kernel(model._Xfit)
            scores=[model.decision_function(X.copy(),prediction_batch_size=b) for b in (1,7,80,None)]
            assert all(np.array_equal(scores[0],s) for s in scores)
            assert np.array_equal(K,model._compute_kernel(X.copy()))
            for i in range(0,80,20):assert (K[i:i+20,i:i+20]==1).all()
            restored=pickle.loads(pickle.dumps(model))
            assert np.array_equal(scores[0],restored.decision_function(X,prediction_batch_size=7))
            record('duplicate-fitted-and-serialized',mode=model.kernel_computation_,batches_equal=True,
                   min_eigenvalue=float(np.linalg.eigvalsh(K).min()))
            assert pn.prepare_norm_kernel(model,X,X) is not None
            query=pn.prepare_norm_kernel(model,X,X)
            assert np.array_equal(query(X[:7]),model._compute_kernel(X[:7]))
            record('norm-cache-active',active=True)
            legacy=pickle.loads(pickle.dumps(model));legacy.kernel_computation_='sklearn'
            assert np.array_equal(legacy._compute_kernel(X.copy()),pw.rbf_kernel(legacy._Xfit,X.copy(),gamma=.3))
            record('legacy-serialized-policy',unchanged=True)
            small=X[::4].copy();ys=y[::4].copy();ys[::2]=1;ys[1::2]=-1
            cached=KernGDWD(kernel='rbf',kernel_kws={'gamma':.3},lambd=1e-3,max_iter=5,stopping='fixed',initialization='zero').cv_init(small)
            assert cached._cv_cache_matches(small)
            cached_policy=cached._cv_kernel_computation
            cached._cv_kernel_computation='sklearn'
            assert not cached._cv_cache_matches(small)
            record('old-cache-rejected',rejected=True)
            cached._cv_kernel_computation=cached_policy
            old=ku.pairwise_kernels
            calls=[]
            def wrapper(*args,**kwargs):
                calls.append(True);return old(*args,**kwargs)
            ku.pairwise_kernels=wrapper
            try:
                assert cached._cv_cache_matches(small)
                hooked=fit(small,ys)
                assert hooked.kernel_computation_=='sklearn'
                # A historical sklearn-mode predictor still observes this hook.
                historical=pickle.loads(pickle.dumps(model))
                historical.kernel_computation_='guarded_sklearn_rel_v2'
                before=len(calls);historical._compute_kernel(X[:3]);assert len(calls)>before
                # The saved norm-first model owns its evaluator. The older
                # sklearn-order route still declines batching under this hook.
                query = pn.prepare_norm_kernel(model,X,X)
                assert query is not None
                assert np.array_equal(query(X[:7]),model._compute_kernel(X[:7]))
                assert pn.prepare_norm_kernel(historical,X,X) is None
            finally:ku.pairwise_kernels=old
            record('post-import-hook',preserved=True,guarded_owned_cache_preserved=True)
            for owner,name in ((ku.KernelClfMixin,'_compute_kernel'),
                               (KernGDWD,'_compute_training_kernel'),
                               (KernGDWD,'_known_psd_kernel')):
                original=getattr(owner,name)
                def patched(self,*a,_original=original,**k):return _original(self,*a,**k)
                setattr(owner,name,patched)
                try:
                    hooked=fit(small,ys)
                    assert hooked.kernel_computation_=='sklearn',(owner,name,hooked.kernel_computation_)
                    assert cached._cv_cache_matches(small)
                finally:setattr(owner,name,original)
                record('class-level-hook',method=name,preserved=True)
            import types
            inst=KernGDWD(kernel='rbf',kernel_kws={'gamma':.3},max_iter=2,stopping='fixed')
            original=inst._compute_kernel
            inst._compute_kernel=types.MethodType(lambda self,Q:original(Q),inst)
            inst.fit(small,ys);assert inst.kernel_computation_=='sklearn'
            record('instance-hook',preserved=True)
            class Custom(KernGDWD):
                def _compute_kernel(self,X):return super()._compute_kernel(X)
            custom=Custom(kernel='rbf',kernel_kws={'gamma':.3},max_iter=2,stopping='fixed',initialization='zero').fit(small,ys)
            assert custom.kernel_computation_=='sklearn'
            record('subclass-hook',preserved=True)
            direct=fit(small,ys,rbf_computation='direct');assert direct.kernel_computation_=='direct_v1'
            assert np.array_equal(direct._compute_kernel(small),accurate_rbf(direct._Xfit,small,gamma=.3))
            record('explicit-direct',unchanged=True)
            fn=lambda A,B:pw.rbf_kernel(A,B,gamma=.3)
            custom=KernGDWD(kernel=fn,max_iter=2,stopping='fixed',initialization='zero').fit(small,ys)
            assert custom.kernel_computation_=='sklearn'
            record('callable',unchanged=True)
            for mode in ('norm_sum','guarded_norm_sum_rel_v1'):
                model.kernel_computation_=mode
                expected=norm_sum_rbf(model._Xfit,X,gamma=.3) if mode=='norm_sum' else guarded_rbf(model._Xfit,X,gamma=.3,mode='norm_sum')
                assert np.array_equal(model._compute_kernel(X),expected)
                assert pn.prepare_norm_kernel(model,X,X) is not None
                record('explicit-fitted-mode',mode=mode)
            for order in ('F','C'):
                A=np.array(delta,order=order);A.flags.writeable=False
                guard=guarded_rbf(A,A,gamma=.125,self_kernel=True)
                assert np.array_equal(guard,guarded_rbf(A,A.copy(),gamma=.125))
                record('layout',order=order,readonly=True)
            guard=guarded_rbf(delta[:,::-1],delta[:,::-1].copy(),gamma=.125)
            assert np.allclose(guard,oracle(delta,delta,.125),atol=1e-15)
            record('negative-stride',passed=True)
            model.kernel_computation_='guarded_sklearn_rel_v1'
            for policy in ('raise','ignore','warn'):
                with np.errstate(all=policy):
                    a=model.decision_function(X,prediction_batch_size=None)
                    b=model.decision_function(X,prediction_batch_size=7)
                    assert np.array_equal(a,b)
                    if policy=='raise':assert model._guarded_rbf_eligible()
                record('fitted-error-policy',policy=policy,batches_equal=True)
            # A fitted mode must retain its corrected construction if callers later
            # alter np.seterr. Use a synthetic fitted coefficient state here so the
            # probe isolates prediction arithmetic, without claiming solver success
            # for an overflowing feature norm or extreme regularization case.
            for name,A,gamma in cases:
                artificial=pickle.loads(pickle.dumps(model))
                artificial._Xfit=A.copy();artificial.kernel_kws_={'gamma':gamma}
                artificial.n_features_in_=A.shape[1]
                artificial.dual_coef_=np.arange(1,len(A)+1,dtype=float)[None,:]/len(A)
                artificial.intercept_=0.;artificial.prediction_precision_='ordinary'
                artificial.affine_computation_='standard'
                for policy in ('raise','ignore','warn'):
                    with np.errstate(all=policy):
                        one=artificial.decision_function(A.copy(),prediction_batch_size=1)
                        allrows=artificial.decision_function(A.copy(),prediction_batch_size=None)
                    assert np.allclose(one,allrows,rtol=4e-15,atol=1e-15),(name,policy)
                    assert np.isfinite(one).all()
                    record('pathological-fitted-error-policy',fixture=name,policy=policy,synthetic_coefficients=True)

    def test_all_clear_matches_forced_full_scan(self):
        rng = np.random.default_rng(1938)
        with threadpool_limits(1):
            for p in (1, 3, 32, 4096):
                for n, m in ((1, 1), (8, 7), (65, 71)):
                    for sparse in (False, True):
                        A, B = rng.normal(size=(n, p)), rng.normal(size=(m, p))
                        if sparse:
                            A, B = csr_matrix(A), csr_matrix(B)
                        for mode in ('sklearn', 'norm_sum'):
                            with self.subTest(p=p, shape=(n,m), sparse=sparse, mode=mode):
                                normal = guarded_rbf(A, B, gamma=1/p, mode=mode)
                                with patch.object(guarded_module, '_all_clear', return_value=False):
                                    forced = guarded_rbf(A, B, gamma=1/p, mode=mode)
                                np.testing.assert_array_equal(normal, forced)

    def test_all_clear_declines_nonfinite_distances_and_bounds(self):
        for distance in (np.array([[1., np.inf]]), np.array([[1., np.nan]])):
            self.assertFalse(guarded_module._all_clear(distance, np.array([1.]), np.array([1.,1.]), 1))
        for norm in (np.array([np.inf]), np.array([np.nan])):
            self.assertFalse(guarded_module._all_clear(np.array([[100.]]), norm, np.array([1.]), 1))

    def test_zero_gamma_still_validates_features_but_skips_distances(self):
        A = np.array([[-1e308], [1e308]])
        with patch.object(guarded_module, '_all_clear', side_effect=AssertionError('Distance scan')):
            np.testing.assert_array_equal(guarded_rbf(A, A, gamma=0), np.ones((2,2)))
        for A in (np.array([[np.nan]]), np.array([[np.inf]])):
            with self.assertRaises(ValueError):
                guarded_rbf(A, A, gamma=0)

    def test_relative_trigger_catches_positive_but_ill_conditioned_distance(self):
        # The sign-only trigger would leave this positive distance unflagged.
        X = np.array([[2.**40, 2.**40, 2.**40]])
        Y = X + np.array([[2.**20, -2.**20, 2.**19]])
        expected = oracle(X, Y, 2.**-40)
        np.testing.assert_allclose(guarded_rbf(X, Y, gamma=2.**-40), expected, rtol=4e-15, atol=1e-15)
        norms_x, norms_y = row_norms(X,squared=True), row_norms(Y,squared=True)
        represented = pw.euclidean_distances(X,Y,squared=True)
        flags = guarded_module._packed_flags(represented,norms_x,norms_y,3)
        self.assertIsNotNone(flags)
        self.assertTrue(bool(np.unpackbits(flags,axis=1,count=1)[0,0]))

    def test_actual_self_identity_does_not_scan_or_recompute_diagonal_pairs(self):
        X = np.random.default_rng(512034).normal(size=(65,32))
        for A in (X,csr_matrix(X)):
            with (patch.object(guarded_module,'_equal',side_effect=AssertionError('Identity scan')),
                  patch.object(guarded_module,'_rbf_from_validated_features',side_effect=AssertionError('Identity repair'))):
                K=guarded_rbf(A,A,gamma=.1)
            np.testing.assert_array_equal(np.diag(K),np.ones(len(X)))

    def test_diagonal_identity_does_not_follow_shape_or_self_kernel_flag(self):
        X=np.array([[0.,0.],[1.,0.],[0.,1.]])
        Y=X+np.array([.25,.125])
        for sparse in (False,True):
            A,B=(csr_matrix(X),csr_matrix(Y)) if sparse else (X,Y)
            actual=guarded_rbf(A,B,gamma=.5,mode='sklearn',self_kernel=True)
            np.testing.assert_allclose(actual,oracle(X,Y,.5),rtol=4e-15,atol=1e-15)
            self.assertTrue((np.diag(actual)<1).all())

    def test_packed_diagonal_boundaries_preserve_offdiagonal_duplicate_repairs(self):
        rng=np.random.default_rng(15203)
        for n in (1,7,8,9,63,64,65,129):
            X=rng.normal(size=(n,3))
            if n>1:
                X[-1]=X[0]
            for sparse in (False,True):
                A=csr_matrix(X) if sparse else X
                for mode in ('sklearn','norm_sum'):
                    with self.subTest(n=n,sparse=sparse,mode=mode):
                        self_kernel=guarded_rbf(A,A,gamma=.3,mode=mode,self_kernel=True)
                        cross_kernel=guarded_rbf(A,A.copy(),gamma=.3,mode=mode)
                        np.testing.assert_allclose(self_kernel,cross_kernel,rtol=4e-15,atol=1e-15)
                        np.testing.assert_array_equal(np.diag(self_kernel),np.ones(n))
                        self.assertEqual(self_kernel[0,-1],1. if n>1 else self_kernel[0,0])

    def test_packed_flags_have_independent_values_across_256_boundaries(self):
        # The expected mask is defined by below/equal/above-threshold cases,
        # then packed explicitly by bit position rather than np.packbits.
        eps, tiny = np.finfo(float).eps, np.finfo(float).tiny
        p = 127
        operation_bound = (2 * p + 3) * eps
        gamma_bound = operation_bound / (1 - operation_bound)
        factor = (2 * gamma_bound / (1 - gamma_bound)) / math.sqrt(eps)
        for n, m in ((9, 255), (9, 256), (9, 257), (255, 9), (256, 9),
                     (257, 9), (257, 513)):
            x_norm = np.arange(1, n + 1, dtype=float) / 8
            y_norm = np.arange(1, m + 1, dtype=float) / 16
            envelope = factor * (x_norm[:, None] + y_norm[None, :])
            envelope += (2 * p + 3) * tiny / math.sqrt(eps)
            category = (np.arange(n)[:, None] + np.arange(m)[None, :]) % 3
            distances = envelope.copy()
            distances[category == 0] = np.nextafter(distances[category == 0], -np.inf)
            distances[category == 1] = np.nextafter(distances[category == 1], np.inf)
            flags = category != 1
            distances[0, :3] = [np.nan, np.inf, -np.inf]
            flags[0, :3] = True
            x_norm[-1] = np.inf
            flags[-1, :] = True
            expected = np.zeros((n, (m + 7) // 8), dtype=np.uint8)
            for j in range(m):
                expected[:, j // 8] |= flags[:, j].astype(np.uint8) << (7 - j % 8)
            before = (hashes(distances), hashes(x_norm), hashes(y_norm))
            with self.subTest(shape=(n, m)):
                actual = _packed_flags(distances, x_norm, y_norm, p)
                np.testing.assert_array_equal(actual, expected)
                # Strided storage must have the same bit positions and values.
                wider = np.zeros((n, 2 * m))
                wider[:, ::2] = distances
                np.testing.assert_array_equal(_packed_flags(wider[:, ::2], x_norm, y_norm, p), expected)
                self.assertEqual(before, (hashes(distances), hashes(x_norm), hashes(y_norm)))

    def test_active_rows_preserve_ascending_repair_order_and_feature_chunks(self):
        for p in (7, 2048):
            X = np.zeros((9, p))
            Y = np.zeros((513, p))
            X[:, 0] = np.arange(9)
            Y[:, 0] = 1000 + np.arange(513)
            flags = np.zeros((9, 513), dtype=bool)
            active_rows = [1, 4, 8]
            flags[active_rows, :] = True
            flags[4, ::3] = False
            packed = np.packbits(flags, axis=1)
            before = (hashes(X), hashes(Y), hashes(packed))
            expected_calls = []
            limit = min(256, 262144 // p)
            for i in active_rows:
                columns = [j for j in range(513) if flags[i, j]]
                for start in range(0, len(columns), limit):
                    expected_calls.append((i, columns[start:start + limit], .3, 256))
            for sparse in (False, True):
                A, B = (csr_matrix(X), csr_matrix(Y)) if sparse else (X, Y)
                calls = []
                def direct(left, right, gamma, batch_size):
                    row = int(left[0, 0])
                    column = right[:, 0].toarray().ravel() if sparse else right[:, 0]
                    calls.append((row, (column - 1000).astype(int).tolist(), gamma, batch_size))
                    return np.full((1, right.shape[0]), .125)
                K = np.full(flags.shape, .5)
                with self.subTest(p=p, sparse=sparse):
                    with patch.object(guarded_module, '_rbf_from_validated_features', side_effect=direct):
                        returned = guarded_module._apply_pairs(K, packed, A, B, .3)
                    self.assertIs(returned, K)
                    self.assertEqual(calls, expected_calls)
                    np.testing.assert_array_equal(K, np.where(flags, .125, .5))
                    self.assertEqual(before, (hashes(X), hashes(Y), hashes(packed)))

    def test_active_rows_are_selected_after_identity_diagonal_is_cleared(self):
        X = np.arange(513, dtype=float)[:, None]
        flags = np.eye(513, dtype=bool)
        pairs = [(1, 0), (256, 255), (256, 512), (512, 1)]
        for i, j in pairs:
            flags[i, j] = True
        packed = np.packbits(flags, axis=1)
        calls = []
        def direct(left, right, gamma, batch_size):
            calls.append((int(left[0, 0]), right[:, 0].astype(int).tolist()))
            return np.full((1, len(right)), .125)
        K = np.full((513, 513), .5)
        with patch.object(guarded_module, '_rbf_from_validated_features', side_effect=direct):
            guarded_module._apply_pairs(K, packed, X, X, .3)
        self.assertEqual(calls, [(1, [0]), (256, [255, 512]), (512, [1])])
        expected_flags = np.zeros_like(flags)
        for i, j in pairs:
            expected_flags[i, j] = True
            self.assertEqual(K[i, j], .125)
        np.testing.assert_array_equal(packed, np.packbits(expected_flags, axis=1))
        np.testing.assert_array_equal(np.diag(K), np.ones(513))


if __name__ == '__main__':
    unittest.main()
