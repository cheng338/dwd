"""Fitted predictors own their basis and use the kernel that produced it."""
import pickle
import unittest
from collections import defaultdict
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_array_equal, assert_allclose
from scipy.sparse import csr_matrix
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.metrics.pairwise import rbf_kernel

from dwd.gen_kern_dwd import KernGDWD, KernGDWDCV


def weighted_kernel(train, query, *, weights):
    return (np.asarray(train) * weights) @ np.asarray(query).T


class _KernelFixture(unittest.TestCase):
    def setUp(self):
        rng = np.random.RandomState(17)
        self.X = rng.normal(size=(12, 3))
        self.y = np.tile([-1, 1], 6)
        self.query = rng.normal(size=(7, 3))

    def estimator(self, **kwargs):
        options = dict(kernel='rbf', kernel_kws={'gamma': .3}, lambd=.1,
                       stopping='fixed', max_iter=12)
        options.update(kwargs)
        return KernGDWD(**options)


class FittedKernelOwnershipTests(_KernelFixture):
    def test_relative_named_kernel_uses_current_capacity_for_fit_and_prediction(self):
        import sys
        import threading
        from inspect import unwrap
        from joblib import parallel_config
        from sklearn.metrics import pairwise
        from dwd import _kernel_workers, runtime
        from dwd._named_executor import _effective_jobs

        expected = self.estimator(kernel='laplacian', kernel_kws={'n_jobs': 1}).fit(self.X, self.y)
        scores = expected.decision_function(self.query)
        laplacian = unwrap(pairwise.laplacian_kernel).__code__
        for explicit in (None, -1, np.int8(-1)):
            options = {} if explicit is None else {'n_jobs': explicit}
            with self.subTest(explicit=explicit), parallel_config(backend='threading', n_jobs=-1), \
                    patch.object(_kernel_workers, 'available_worker_cpus', return_value=1) as cpus:
                self.assertEqual(runtime.named_kernel_worker_count_v1(explicit), 1)
                self.assertEqual(_effective_jobs(vars(pairwise), explicit), 1)
                callers = []
                def observe(frame, event, arg):
                    if event == 'call' and frame.f_code is laplacian:
                        callers.append(threading.get_ident())
                previous = sys.getprofile()
                sys.setprofile(observe)
                try:
                    model = self.estimator(kernel='laplacian', kernel_kws=options).fit(self.X, self.y)
                    assert_array_equal(model.decision_function(self.query), scores)
                finally:
                    sys.setprofile(previous)
                self.assertGreaterEqual(len(callers), 2)
                self.assertEqual(set(callers), {threading.get_ident()})
                self.assertEqual(model.kernel_kws_, options)
                cpus.return_value = 2
                self.assertEqual(runtime.named_kernel_worker_count_v1(explicit), 2)
                self.assertEqual(runtime.named_kernel_worker_count_v1(np.int8(-2)), 1)
                self.assertEqual(_effective_jobs(vars(pairwise), explicit), 2)

    def test_named_kernel_worker_count_keeps_custom_dispatch_and_explicit_widths(self):
        from joblib import parallel_config
        from joblib.parallel import BACKENDS, ThreadingBackend
        from sklearn.metrics import pairwise
        from dwd import _kernel_workers, kernel_utils, runtime

        class CustomBackend(ThreadingBackend):
            pass

        with parallel_config(backend='threading'), \
                patch.object(_kernel_workers, 'available_worker_cpus', side_effect=AssertionError):
            self.assertEqual(runtime.named_kernel_worker_count_v1(7), 7)
            self.assertIsNone(runtime.named_kernel_worker_count_v1(True))
            self.assertIsNone(runtime.named_kernel_worker_count_v1(0))
            with patch.object(pairwise, '_parallel_pairwise', wraps=pairwise._parallel_pairwise):
                self.assertIsNone(runtime.named_kernel_worker_count_v1(-1))
                self.assertEqual(kernel_utils._kernel_job_request(-1), -1)
        with parallel_config(backend=CustomBackend(), n_jobs=-1):
            self.assertIsNone(runtime.named_kernel_worker_count_v1())
            self.assertIsNone(kernel_utils._kernel_job_request(None))
        with parallel_config(backend='sequential'), \
                patch.object(_kernel_workers, 'available_worker_cpus', side_effect=AssertionError), \
                patch.dict(BACKENDS, threading=CustomBackend), \
                patch.object(ThreadingBackend, 'start_call', side_effect=AssertionError):
            self.assertEqual(runtime.named_kernel_worker_count_v1(-1), 1)
            self.assertEqual(runtime.named_kernel_worker_count_v1(2), 1)

    def test_named_kernel_preserves_dispatch_hook_installed_before_dwd_import(self):
        import json
        import subprocess
        import sys

        program = """
import json, sys
sys.path[:] = json.loads(sys.argv[1])
import numpy as np
from joblib import parallel_config
from sklearn.metrics import pairwise
from unittest.mock import patch

original = pairwise._parallel_pairwise
requests = []
def hooked(X, Y, func, n_jobs, **kwargs):
    requests.append(n_jobs)
    return original(X, Y, func, 1, **kwargs)
with patch.object(pairwise, '_parallel_pairwise', hooked):
    from dwd.gen_kern_dwd import KernGDWD
    from dwd.runtime import named_kernel_worker_count_v1
    X = np.arange(24.).reshape(12, 2)
    with parallel_config(backend='threading', n_jobs=-1):
        for option in ({'n_jobs': -1}, {}):
            requests.clear()
            count = option.get('n_jobs')
            assert named_kernel_worker_count_v1(count) is None
            model = KernGDWD(kernel='laplacian', kernel_kws=option, stopping='fixed', max_iter=2)
            model.fit(X, np.tile([-1,1], 6)).predict(X)
            assert len(requests) >= 2 and all(item == count for item in requests), requests
"""
        subprocess.run([sys.executable, '-IB', '-c', program, json.dumps(sys.path)], check=True)

    def test_relative_named_kernel_leaves_lazy_application_backend_to_sklearn(self):
        from joblib import parallel, parallel_config, register_parallel_backend
        from joblib.parallel import ThreadingBackend
        from sklearn.metrics.pairwise import pairwise_kernels
        from dwd import _kernel_workers, runtime

        activations = []
        class BudgetBackend(ThreadingBackend):
            def __init__(self, **kwargs):
                super().__init__(**kwargs)
                activations.append(self)
                self.width = len(activations)

            def effective_n_jobs(self, n_jobs):
                return self.width

        requests = ({'n_jobs': -1}, {'n_jobs': np.int8(-1)}, {})
        with parallel_config(backend='sequential'):
            models = [self.estimator(kernel='laplacian', kernel_kws=options).fit(self.X, self.y)
                      for options in requests]
        distant = self.query + 1.e7
        with (patch.dict(parallel.BACKENDS), patch.object(parallel, 'DEFAULT_BACKEND', parallel.DEFAULT_BACKEND),
              parallel_config(n_jobs=-1), np.errstate(under='raise')):
            register_parallel_backend('budget', BudgetBackend, make_default=True)
            for options, model in zip(requests, models):
                with self.subTest(request=options):
                    activations.clear()
                    self.assertIsNone(runtime.named_kernel_worker_count_v1(options.get('n_jobs')))
                    self.assertFalse(activations)
                    with self.assertRaisesRegex(FloatingPointError, 'underflow') as expected:
                        pairwise_kernels(self.X, distant, metric='laplacian', **options)
                    expected_activations = len(activations)
                    self.assertEqual(expected_activations, 1)
                    activations.clear()
                    with self.assertRaises(FloatingPointError) as actual:
                        model.decision_function(distant)
                    self.assertEqual(str(actual.exception), str(expected.exception))
                    self.assertEqual(len(activations), expected_activations)
            with parallel_config(backend='threading'), \
                    patch.object(_kernel_workers, 'available_worker_cpus', return_value=1):
                self.assertEqual(runtime.named_kernel_worker_count_v1(-1), 1)
            self.assertEqual(len(activations), 1)

        for hint in ({'prefer': 'threads'}, {'require': 'sharedmem'}):
            with self.subTest(hint=hint), parallel_config(**hint), \
                    patch.dict(parallel.BACKENDS, threading=BudgetBackend):
                self.assertIsNone(runtime.named_kernel_worker_count_v1(-1))
            self.assertEqual(len(activations), 1)

    def test_lazy_default_backend_keeps_linear_predictions_inline(self):
        from joblib import parallel, parallel_config, register_parallel_backend
        from joblib.parallel import SequentialBackend, ThreadingBackend
        from sklearn.metrics.pairwise import pairwise_kernels
        from dwd.kern_md import KernMD

        activations = []
        def factory(**kwargs):
            kind = SequentialBackend if not activations else ThreadingBackend
            activations.append(kind)
            return kind(**kwargs)

        requests = ({'n_jobs': -1}, {'n_jobs': np.int8(-1)}, {})
        offset = np.array([[1.e8], [1.e8 + 1.]])
        with parallel_config(backend='sequential'):
            models = [self.estimator(kernel='linear', kernel_kws=options).fit(self.X, self.y)
                      for options in requests]
            reference = [model.decision_function(self.query) for model in models]
            centered = KernMD().fit(offset, [0, 1])

        with (patch.dict(parallel.BACKENDS), patch.object(parallel, 'DEFAULT_BACKEND', parallel.DEFAULT_BACKEND),
              parallel_config(n_jobs=-1, max_nbytes='bad')):
            register_parallel_backend('budget', factory, make_default=True)
            for options, model, expected in zip(requests, models, reference):
                with self.subTest(request=options):
                    activations.clear()
                    pairwise_kernels(self.X, self.query, metric='linear', **options)
                    self.assertEqual(activations, [SequentialBackend])
                    activations.clear()
                    assert_array_equal(model.decision_function(self.query), expected)
                    self.assertEqual(activations, [SequentialBackend])
                    activations.clear()
                    fresh = self.estimator(kernel='linear', kernel_kws=options).fit(self.X, self.y)
                    self.assertEqual(activations, [SequentialBackend])
                    self.assertEqual(fresh._linear_kernel_context_, (None, True))
                    for fitted in (fresh, pickle.loads(pickle.dumps(fresh))):
                        activations.clear()
                        assert_array_equal(fitted.decision_function(self.query), expected)
                        self.assertEqual(activations, [SequentialBackend])
            activations.clear()
            for one in (1, np.int8(1), np.uint32(1)):
                with self.subTest(one=type(one)):
                    single = self.estimator(kernel='linear', kernel_kws={'n_jobs': one}).fit(self.X, self.y)
                    self.assertEqual(single._linear_kernel_context_, (1, True))
                    with patch.dict(parallel.BACKENDS):
                        register_parallel_backend('threading', lambda **kw: self.fail('Unexpected thread pool'))
                        for fitted in (single, pickle.loads(pickle.dumps(single))):
                            assert_array_equal(fitted.decision_function(self.query), reference[0])
            self.assertFalse(activations)
            activations.clear()
            fresh = KernMD().fit(offset, [0, 1])
            self.assertEqual(activations, [SequentialBackend])
            for model in (centered, fresh):
                activations.clear()
                assert_array_equal(model.decision_function(offset), [-.5, .5])
                self.assertEqual(activations, [SequentialBackend])

    def test_unobserved_linear_width_replays_saved_filter_and_checks_evaluator(self):
        from joblib import parallel, parallel_config, register_parallel_backend
        from joblib.parallel import SequentialBackend
        from sklearn.metrics import pairwise

        options = {'filter_params': True, 'gamma': .25}
        with patch.dict(parallel.BACKENDS), patch.object(parallel, 'DEFAULT_BACKEND', parallel.DEFAULT_BACKEND):
            register_parallel_backend('lazy', lambda **kwargs: SequentialBackend(**kwargs), make_default=True)
            model = self.estimator(kernel='linear', kernel_kws=options).fit(self.X, self.y)
            self.assertEqual(model._linear_kernel_context_, (None, True, frozenset()))
            expected = model.decision_function(self.query)
        for fitted in (model, pickle.loads(pickle.dumps(model))):
            with patch.dict(pairwise.KERNEL_PARAMS, linear={'gamma'}):
                assert_array_equal(fitted.decision_function(self.query), expected)
            with parallel_config(backend=SequentialBackend()), patch.dict(parallel.BACKENDS):
                register_parallel_backend('threading', lambda **kwargs: self.fail('Inline replay opened a pool.'))
                assert_array_equal(fitted.decision_function(self.query), expected)
            with patch.dict(pairwise.kernel_metrics(), linear=weighted_kernel):
                with self.assertRaisesRegex(ValueError, 'unobserved worker count'):
                    fitted.decision_function(self.query)

    def test_linear_uses_default_threading_factory_once_per_serial_kernel(self):
        from joblib import parallel, register_parallel_backend
        from joblib.parallel import SequentialBackend

        activations = []
        def factory(**kwargs):
            if activations:
                self.fail('Kernel width inspection consumed a second backend')
            activations.append(True)
            return SequentialBackend(**kwargs)

        options = {'n_jobs': -1}
        reference = self.estimator(kernel='linear', kernel_kws={'n_jobs': 1}).fit(self.X, self.y)
        expected = reference.decision_function(self.query)
        with patch.dict(parallel.BACKENDS), patch.object(parallel, 'DEFAULT_BACKEND', parallel.DEFAULT_BACKEND):
            register_parallel_backend('threading', factory, make_default=True)
            model = self.estimator(kernel='linear', kernel_kws=options).fit(self.X, self.y)
            self.assertEqual(activations, [True])
            for fitted in (model, pickle.loads(pickle.dumps(model))):
                activations.clear()
                assert_array_equal(fitted.decision_function(self.query), expected)
                self.assertEqual(activations, [True])

    def test_linear_fit_and_prediction_leave_active_count_to_the_kernel(self):
        from joblib import parallel_config
        from joblib.parallel import SequentialBackend, ThreadingBackend
        from sklearn.metrics.pairwise import pairwise_kernels

        model = self.estimator(kernel='linear', kernel_kws={}).fit(self.X, self.y)
        expected = model.decision_function(self.query)
        calls = []

        def once(n_jobs):
            calls.append(n_jobs)
            if len(calls) > 1:
                raise RuntimeError('second worker-count query')
            return 1

        for kind in (SequentialBackend, ThreadingBackend):
            for location in ('instance', 'class'):
                backend = kind()
                owner, hook = (backend, once) if location == 'instance' else (kind, lambda self, n_jobs: once(n_jobs))
                with (self.subTest(kind=kind, location=location), parallel_config(backend=backend, n_jobs=-1),
                      patch.object(owner, 'effective_n_jobs', hook)):
                    calls.clear()
                    pairwise_kernels(self.X, self.query, metric='linear')
                    self.assertEqual(calls, [-1])
                    calls.clear()
                    fresh = self.estimator(kernel='linear', kernel_kws={}).fit(self.X, self.y)
                    self.assertEqual(calls, [-1])
                    self.assertEqual(fresh._linear_kernel_context_, (None, True))
                    for fitted in (model, fresh, pickle.loads(pickle.dumps(fresh))):
                        calls.clear()
                        assert_array_equal(fitted.decision_function(self.query), expected)
                        self.assertEqual(calls, [-1])
                        with self.assertRaisesRegex(RuntimeError, 'second worker-count query'):
                            fitted.decision_function(self.query)
                        self.assertEqual(calls, [-1, -1])

    def test_linear_count_lookup_respects_the_selected_fallback_class(self):
        from joblib import parallel_config
        from joblib.parallel import ThreadingBackend
        from sklearn.metrics.pairwise import pairwise_kernels

        model = self.estimator(kernel='linear', kernel_kws={}).fit(self.X, self.y)
        expected = model.decision_function(self.query)
        reads = []

        def lookup(backend, name):
            if name == 'effective_n_jobs':
                reads.append(name)
                if len(reads) > 1:
                    raise RuntimeError('second fallback count lookup')
            return object.__getattribute__(backend, name)

        with parallel_config(prefer='threads'), patch.object(ThreadingBackend, '__getattribute__', lookup):
            pairwise_kernels(self.X, self.query, metric='linear')
            self.assertEqual(reads, ['effective_n_jobs'])
            reads.clear()
            fresh = self.estimator(kernel='linear', kernel_kws={}).fit(self.X, self.y)
            self.assertEqual(reads, ['effective_n_jobs'])
            for fitted in (fresh, model):
                reads.clear()
                assert_array_equal(fitted.decision_function(self.query), expected)
                self.assertEqual(reads, ['effective_n_jobs'])

    def test_linear_count_method_installed_before_import_is_opaque(self):
        import json
        import subprocess
        import sys

        program = """
import json, sys
sys.path[:] = json.loads(sys.argv[1])
import numpy as np
from joblib import parallel_config
from joblib.parallel import SequentialBackend
from unittest.mock import patch
calls = []
def once(self, n_jobs):
    calls.append(n_jobs)
    assert len(calls) == 1, calls
    return 1
with patch.object(SequentialBackend, 'effective_n_jobs', once):
    from dwd.gen_kern_dwd import KernGDWD
    with parallel_config(backend='sequential', n_jobs=-2):
        X = np.arange(24.).reshape(12, 2)
        m = KernGDWD(kernel='linear', stopping='fixed', max_iter=2).fit(X, np.tile([-1, 1], 6))
        assert calls == [-2] and m._linear_kernel_context_ == (None, True)
        calls.clear()
        m.predict(X)
        assert calls == [-2]
"""
        subprocess.run([sys.executable, '-IB', '-c', program, json.dumps(sys.path)], check=True)

    def test_implicit_thread_preference_preserves_verbosity_comparisons(self):
        from joblib import parallel_config
        from sklearn.metrics.pairwise import pairwise_kernels
        from dwd.kern_md import KernMD

        calls = []
        class LimitedVerbosity(int):
            def __ge__(self, other):
                calls.append(other)
                if len(calls) > 1:
                    raise RuntimeError('Verbosity was compared twice')
                return super().__ge__(other)

        centered = KernMD().fit(self.X, self.y)
        with parallel_config(prefer='threads', verbose=LimitedVerbosity(0)):
            pairwise_kernels(self.X, self.X, metric='linear')
            expected = calls.copy()
            self.assertEqual(expected, [10])
            calls.clear()
            self.estimator(kernel='linear', kernel_kws={}).fit(self.X, self.y)
            self.assertEqual(calls, expected)
            calls.clear()
            with self.assertRaisesRegex(RuntimeError, 'Verbosity was compared twice'):
                centered.decision_function(self.query, prediction_batch_size=1)
            self.assertEqual(calls, [10, 10])

    def test_registered_default_factory_retains_its_relative_kernel_width(self):
        from joblib import parallel, parallel_config, register_parallel_backend
        from joblib.parallel import ThreadingBackend
        from sklearn.metrics.pairwise import pairwise_kernels
        from dwd import _kernel_workers, runtime

        activations = []
        def factory(**kwargs):
            backend = ThreadingBackend(**kwargs)
            activations.append(backend)
            return backend

        def underflows(call):
            try:
                call()
            except FloatingPointError as error:
                self.assertIn('underflow', str(error))
                return True
            return False

        requests = ({'n_jobs': -1}, {'n_jobs': np.int8(-1)}, {})
        with parallel_config(backend='sequential'):
            models = [self.estimator(kernel='laplacian', kernel_kws=options).fit(self.X, self.y)
                      for options in requests]
        distant = self.query + 1.e7
        with (patch.dict(parallel.BACKENDS), patch.object(parallel, 'DEFAULT_BACKEND', parallel.DEFAULT_BACKEND),
              patch.dict('os.environ', LOKY_MAX_CPU_COUNT='2'), parallel_config(n_jobs=-1), np.errstate(under='raise'),
              patch.object(_kernel_workers, 'available_worker_cpus', return_value=1) as capacity):
            register_parallel_backend('forwarding', factory, make_default=True)
            self.assertTrue(underflows(lambda: pairwise_kernels(self.X, distant, metric='laplacian', n_jobs=1)))
            for options, model in zip(requests, models):
                with self.subTest(options=options):
                    activations.clear()
                    self.assertIsNone(runtime.named_kernel_worker_count_v1(options.get('n_jobs')))
                    self.assertFalse(activations)
                    expected = underflows(lambda: pairwise_kernels(self.X, distant, metric='laplacian', **options))
                    activations.clear()
                    self.assertEqual(underflows(lambda: model.decision_function(distant)), expected)
                    self.assertTrue(activations)
                    capacity.assert_not_called()

    def test_relative_named_kernel_preserves_nested_process_warning_filters(self):
        import warnings
        from joblib import Parallel, delayed, parallel_config
        from dwd import runtime

        with parallel_config(backend='sequential'):
            model = self.estimator(kernel='laplacian', kernel_kws={'n_jobs': -1}).fit(self.X, self.y)
        def check():
            with parallel_config(backend='loky'), warnings.catch_warnings():
                warnings.filterwarnings('error', message='Loky-backed parallel loops cannot be nested below threads',
                                        category=UserWarning, module=r'sklearn\.metrics\.pairwise')
                self.assertIsNone(runtime.named_kernel_worker_count_v1(-1))
                with self.assertRaisesRegex(UserWarning, 'Loky-backed parallel loops cannot be nested'):
                    model.decision_function(self.query)
        Parallel(n_jobs=2, backend='threading')([delayed(check)()])

    def test_named_kernel_width_with_joblib_multiprocessing_disabled(self):
        import json
        import os
        import subprocess
        import sys

        program = """
import json, sys
sys.path[:] = json.loads(sys.argv[1])
from joblib import _parallel_backends, parallel_config
from dwd.runtime import named_kernel_worker_count_v1
assert _parallel_backends.mp is None
with parallel_config(backend='threading', n_jobs=-1):
    assert all(named_kernel_worker_count_v1(n) == 1 for n in (None, -1, -2, 2))
"""
        subprocess.run([sys.executable, '-IB', '-c', program, json.dumps(sys.path)],
                       env=dict(os.environ, JOBLIB_MULTIPROCESSING='0'), check=True)

    def test_delegated_kernel_workers_use_python_row_indices(self):
        from joblib import parallel_config
        X = np.arange(190, dtype=float)[:, None] / 190
        y = np.arange(len(X)) % 2
        query = np.arange(260, dtype=float)[:, None] / 260

        def fit(workers):
            return self.estimator(kernel='laplacian', kernel_kws=defaultdict(list, gamma=1., n_jobs=workers),
                                  max_iter=2).fit(X, y)

        with parallel_config(backend='threading', n_jobs=2):
            expected = fit(2)
            for narrow in (np.int8(2), np.uint8(2)):
                with self.subTest(count=type(narrow)):
                    model = fit(narrow)
                    assert_array_equal(model.dual_coef_, expected.dual_coef_)
                    assert_array_equal(model.decision_function(query), expected.decision_function(query))
                    self.assertIs(type(model.kernel_kws_['n_jobs']), type(narrow))
                    self.assertIs(type(model.kernel_kws['n_jobs']), type(narrow))

    def test_narrow_relative_jobs_resolve_before_cpu_and_row_arithmetic(self):
        from joblib import parallel_config
        from sklearn.metrics import pairwise
        from dwd._named_executor import _effective_jobs
        X = np.arange(190, dtype=float)[:, None] / 190
        y = np.arange(len(X)) % 2
        with patch('joblib._parallel_backends.cpu_count', return_value=129):
            for kernel in ('linear', 'laplacian'):
                with self.subTest(kernel=kernel), parallel_config(backend='threading', n_jobs=1):
                    kwargs = dict(kernel=kernel, max_iter=2)
                    expected = self.estimator(**kwargs, kernel_kws={'n_jobs': -128}).fit(X, y)
                    expected_scores = expected.decision_function(X)
                    narrow = np.int8(-128)
                    self.assertEqual(_effective_jobs(vars(pairwise), narrow), 2)
                    model = self.estimator(**kwargs, kernel_kws={'n_jobs': narrow}).fit(X, y)
                    assert_array_equal(model.decision_function(X), expected_scores)
                    with parallel_config(backend='threading', n_jobs=narrow):
                        self.assertEqual(_effective_jobs(vars(pairwise)), 2)
                        implicit = self.estimator(**kwargs, kernel_kws={}).fit(X, y)
                        assert_array_equal(implicit.decision_function(X), expected_scores)

    def test_custom_kernel_backend_receives_original_worker_scalar(self):
        from joblib import parallel_config
        from joblib.parallel import ThreadingBackend
        seen = []

        class CappedBackend(ThreadingBackend):
            def effective_n_jobs(self, n_jobs):
                seen.append(n_jobs)
                return 1

        with parallel_config(backend=CappedBackend()):
            model = self.estimator(kernel='laplacian', kernel_kws={'n_jobs': np.int8(2)})
            model.fit(self.X, self.y).predict(self.query)
        self.assertTrue(any(type(count) is np.int8 for count in seen))

    def test_replacement_pairwise_kernel_receives_original_worker_option(self):
        from dwd import kernel_utils
        original = kernel_utils.pairwise_kernels
        received = []

        def replacement(*args, n_jobs, **kwargs):
            received.append(type(n_jobs))
            return original(*args, n_jobs=int(n_jobs), **kwargs)

        with patch.object(kernel_utils, 'pairwise_kernels', replacement):
            model = self.estimator(kernel='laplacian', kernel_kws={'n_jobs': np.int8(2)})
            model.fit(self.X, self.y).predict(self.query)
        self.assertTrue(received)
        self.assertEqual(set(received), {np.int8})

    def test_dense_and_sparse_caller_mutation_cannot_change_fitted_scores(self):
        for layout in ('C', 'F', 'csr'):
            for cached in (False, True):
                with self.subTest(layout=layout, cached=cached):
                    X = (csr_matrix(self.X) if layout == 'csr'
                         else np.array(self.X, order=layout))
                    model = self.estimator()
                    if cached:
                        model.cv_init(X)
                        self.assertTrue(model._cv_cache_matches(X))
                    model.fit(X, self.y)
                    before = model.decision_function(self.query)
                    coefficients = model.dual_coef_.copy()
                    if layout == 'csr':
                        X.data[:] = -17
                    else:
                        self.assertEqual(model._Xfit.flags.f_contiguous,
                                         X.flags.f_contiguous)
                        X[:] = -17
                    assert_array_equal(model.decision_function(self.query), before)
                    assert_array_equal(model.dual_coef_, coefficients)
                    assert_allclose(model._Xfit.toarray() if layout == 'csr'
                                    else model._Xfit, self.X)
                    assert_array_equal(pickle.loads(pickle.dumps(model)).predict(self.query),
                                       model.predict(self.query))

    def test_fitted_kernel_parameters_are_independent_and_refit_uses_new_ones(self):
        kws = {'gamma': .3}
        model = self.estimator(kernel_kws=kws).fit(self.X, self.y)
        before = model.decision_function(self.query)
        kws['gamma'] = 9.
        model.set_params(kernel='linear')
        assert_array_equal(model.decision_function(self.query), before)
        self.assertEqual(model.kernel_, 'rbf')
        self.assertEqual(model.kernel_kws_, {'gamma': .3})
        model.set_params(kernel='rbf').fit(self.X, self.y)
        reference = clone(model).fit(self.X, self.y)
        assert_array_equal(model.decision_function(self.query),
                           reference.decision_function(self.query))
        self.assertGreater(np.max(np.abs(model.decision_function(self.query) - before)), 1e-4)

    def test_nested_callable_keywords_are_copied(self):
        weights = np.array([.5, 1., 2.])
        model = self.estimator(kernel=weighted_kernel,
                               kernel_kws={'weights': weights}).fit(self.X, self.y)
        before = model.decision_function(self.query)
        weights[:] = 99
        assert_array_equal(model.decision_function(self.query), before)
        assert_array_equal(model.kernel_kws_['weights'], [.5, 1., 2.])

    def test_cv_preparation_keeps_cache_valid_only_for_original_inputs(self):
        X = self.X.copy()
        kws = {'gamma': .3}
        model = self.estimator(kernel_kws=kws).cv_init(X)
        X[:] = 8
        kws['gamma'] = .6
        assert_array_equal(model._Xfit, self.X)
        self.assertFalse(model._cv_cache_matches(X))
        model.fit(X, self.y)
        fresh = clone(model).fit(X, self.y)
        assert_array_equal(model.decision_function(self.query), fresh.decision_function(self.query))

    def test_failed_refit_removes_fitted_kernel_specification(self):
        model = self.estimator().fit(self.X, self.y)
        with self.assertRaises(ValueError):
            model.fit(self.X, np.ones(len(self.y)))
        for attr in ('kernel_', 'kernel_kws_', '_Xfit', 'dual_coef_'):
            self.assertFalse(hasattr(model, attr), attr)
        with self.assertRaises(NotFittedError):
            model.decision_function(self.query)

    def test_precomputed_fit_does_not_duplicate_gram_and_keeps_row_shape(self):
        K = rbf_kernel(self.X, gamma=.3)
        query = rbf_kernel(self.query, self.X, gamma=.3)
        model = self.estimator(kernel='precomputed', kernel_kws=None).fit(K, self.y)
        before = model.decision_function(query)
        self.assertTrue(np.shares_memory(K, model._Xfit))
        K[:] = -999
        K.shape = (K.size, 1)
        self.assertEqual(model._Xfit.shape, (12, 12))
        assert_array_equal(model.decision_function(query), before)

    def test_direct_rbf_and_cached_fit_match_ordinary_fresh_fit(self):
        for policy in ('standard', 'direct'):
            with self.subTest(policy=policy):
                model = self.estimator(rbf_computation=policy).cv_init(self.X)
                model.fit(self.X, self.y)
                fresh = self.estimator(rbf_computation=policy).fit(self.X, self.y)
                assert_array_equal(model.dual_coef_, fresh.dual_coef_)
                assert_array_equal(model.decision_function(self.query), fresh.decision_function(self.query))

    def test_precomputed_cv_cache_owns_reused_values(self):
        K = rbf_kernel(self.X, gamma=.3)
        original = K.copy()
        query = rbf_kernel(self.query, self.X, gamma=.3)
        model = self.estimator(kernel='precomputed', kernel_kws=None).cv_init(K)
        self.assertFalse(np.shares_memory(K, model._cv_K))
        K[:] = 0
        self.assertTrue(model._cv_cache_matches(original))
        model.fit(original, self.y)
        fresh = self.estimator(kernel='precomputed', kernel_kws=None).fit(original, self.y)
        assert_array_equal(model.dual_coef_, fresh.dual_coef_)
        assert_array_equal(model.decision_function(query), fresh.decision_function(query))


class WrapperBatchControlTests(_KernelFixture):
    def test_numpy_integer_size_preserves_all_batch_boundaries(self):
        model = self.estimator().fit(self.X, self.y)
        query = np.tile(self.query, (43, 1))[:300]
        expected = model.decision_function(query, prediction_batch_size=64)
        for size in (np.int8(64), np.uint8(64)):
            with self.subTest(dtype=size.dtype):
                with patch.object(model, '_compute_kernel', wraps=model._compute_kernel) as compute:
                    scores = model.decision_function(query, prediction_batch_size=size)
                self.assertEqual([len(call.args[0]) for call in compute.call_args_list],
                                 [64, 64, 64, 64, 44])
                assert_allclose(scores, expected, rtol=1e-13, atol=1e-13)

    def test_cv_current_batch_limit_and_per_call_override_do_not_mutate_child(self):
        model = KernGDWDCV(kernel='rbf', kernel_kws_vals=[{'gamma': .3}],
                          lambd_vals=[.1], q_vals=[1.], cv=2, stopping='fixed',
                          max_iter=12, prediction_batch_size=6).fit(self.X, self.y)
        child = model.best_estimator_
        before = child.decision_function(self.query)
        original = child._compute_kernel
        for setting, override, expected in ((2, {}, [2, 2, 2, 1]),
                                            (2, {'prediction_batch_size': None}, [7]),
                                            (None, {}, [7]),
                                            (None, {'prediction_batch_size': 3}, [3, 3, 1])):
            model.set_params(prediction_batch_size=setting)
            with patch.object(child, '_compute_kernel', wraps=original) as compute:
                scores = model.decision_function(self.query, **override)
                self.assertEqual([len(call.args[0]) for call in compute.call_args_list], expected)
            assert_allclose(scores, before, rtol=1e-13, atol=1e-13)
            self.assertEqual(child.prediction_batch_size, 6)
        for invalid in (0, -1, True, np.bool_(False), 1.5):
            model.set_params(prediction_batch_size=invalid)
            with patch.object(child, '_compute_kernel', side_effect=AssertionError('must validate first')):
                with self.assertRaisesRegex(ValueError, 'prediction_batch_size'):
                    model.decision_function(self.query)
            self.assertEqual(child.prediction_batch_size, 6)

    def test_old_pickle_without_fitted_kernel_specification_still_scores(self):
        model = self.estimator().fit(self.X, self.y)
        before = model.decision_function(self.query)
        del model.kernel_
        del model.kernel_kws_
        assert_array_equal(pickle.loads(pickle.dumps(model)).decision_function(self.query), before)


if __name__ == '__main__':
    unittest.main()
