"""Regression controls for positional calls and block writes in sklearn kernels."""
from abc import ABC
from collections import defaultdict, deque, namedtuple, OrderedDict, UserDict, UserList
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from copy import copy
from enum import IntEnum, StrEnum
from functools import partial
from gc import collect
from inspect import unwrap
from multiprocessing.pool import Pool, ThreadPool
import pickle
from threading import Barrier, Event
from textwrap import indent
from types import CodeType, FunctionType, MappingProxyType, SimpleNamespace
from uuid import UUID
from weakref import WeakMethod
import warnings

from joblib import hash as joblib_hash, parallel, parallel_backend, parallel_config
from joblib.parallel import ThreadingBackend
import numpy as np
import pytest
from sklearn import get_config
from sklearn.metrics import pairwise
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils import parallel as sklearn_parallel

from dwd import kernel_utils
from dwd._named_dispatch import normalizer_layout, writer_matches
from dwd._named_executor import _compiled_body, _SPARSE_INPUT, _WRITER_CODE
from dwd._prediction_norms import _sklearn_dispatch_helper_ok
from dwd.gen_kern_dwd import KernGDWD, _linear_prediction_kernel
from dwd.prediction import (
    kernel_replay, kernel_replay_sources, prepare_kernel_replay, prepare_kernel_replay_callable,
)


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


@pytest.mark.parametrize('install', ('before', 'after'))
@pytest.mark.parametrize('owner', ('batch', 'batch_attribute', 'batch_descriptor',
                                   'wrapper_factory', 'wrapper_init', 'wrapper_call', 'pool_attribute'))
def test_application_batch_method_gets_original_tasks_across_import_order(install, owner):
    import json
    import subprocess
    import sys
    from textwrap import dedent
    import dwd

    # Run against the same package paths as this process, including a source
    # checkout or an isolated wheel. Import DWD only after installing an early hook.
    script = dedent("""
        import json
        import sys
        from multiprocessing.pool import ThreadPool
        from types import FunctionType
        sys.path[:], package_paths, install, owner = json.loads(sys.argv[1])
        from joblib import _parallel_backends, parallel, parallel_backend

        batch_type = parallel.BatchedCalls
        construct, execute = batch_type.__init__, batch_type.__call__
        wrapper_type = _parallel_backends._TracebackCapturingWrapper
        wrap_init, wrap_call = wrapper_type.__init__, wrapper_type.__call__
        allocated, repaired = set(), []
        good_writer = None

        def register(batch, *args, **options):
            construct(batch, *args, **options)
            allocated.add(batch)

        def inspect_batch(batch):
            if good_writer is not None:
                assert batch in allocated
                if owner == 'batch':
                    assert prepare_kernel_replay(batch, executor=None) is batch
                for index in range(len(batch)):
                    task = batch.items[index][0]
                    assert type(task) is sklearn_parallel._FuncWrapper and task.function is writer
                    repaired.append(task)
                    task.function = good_writer
        def inspect_execution(batch):
            inspect_batch(batch)
            return execute(batch)

        def inspect_factory(batch):
            inspect_batch(batch)
            return wrapper_type(batch)

        def inspect_init(wrapper, batch):
            inspect_batch(batch)
            wrap_init(wrapper, batch)

        def inspect_wrapper(wrapper, **kwargs):
            inspect_batch(wrapper.func)
            return wrap_call(wrapper, **kwargs)

        def pool_attribute(pool, name):
            bound = object.__getattribute__(pool, name)
            if name != 'apply_async' or good_writer is None:
                return bound

            def traced(wrapper, *args, **options):
                assert type(wrapper) is wrapper_type
                inspect_batch(wrapper.func)
                return bound(wrapper, *args, **options)

            return traced

        def read_attribute(batch, name):
            if name == '_backend':
                inspect_batch(batch)
            return object.__getattribute__(batch, name)

        class BackendField:
            def __init__(self):
                self.values = {}

            def __set__(self, batch, backend):
                self.values[batch] = backend

            def __get__(self, batch, owner=None):
                if batch is None:
                    return self
                inspect_batch(batch)
                return self.values[batch]

        def install_owner():
            if owner == 'batch':
                batch_type.__call__ = inspect_execution
            elif owner == 'batch_attribute':
                batch_type.__getattribute__ = read_attribute
            elif owner == 'batch_descriptor':
                batch_type._backend = BackendField()
            elif owner == 'wrapper_factory':
                _parallel_backends._TracebackCapturingWrapper = inspect_factory
            elif owner == 'wrapper_init':
                wrapper_type.__init__ = inspect_init
            elif owner == 'wrapper_call':
                wrapper_type.__call__ = inspect_wrapper
            else:
                ThreadPool.__getattribute__ = pool_attribute

        batch_type.__init__ = register
        if install == 'before':
            install_owner()
        import dwd
        dwd.__path__[:] = package_paths
        from dwd import _linear_dispatch
        from dwd.gen_kern_dwd import KernGDWD
        from dwd.prediction import prepare_kernel_replay
        from sklearn.metrics import pairwise
        from sklearn.utils import parallel as sklearn_parallel
        import numpy as np
        if install == 'after':
            install_owner()

        X = np.array([[-3., 1.], [-1., 2.], [2., -1.], [3., 1.]])
        evaluations = []
        def metric(left, right, *, scale):
            evaluations.append((tuple(left[:, 0]), tuple(right[:, 0]), scale))
            return scale * (left @ right.T)

        pairwise.kernel_metrics()['linear'] = metric
        pairwise.KERNEL_PARAMS['linear'] = ('scale',)
        with parallel_backend('threading', n_jobs=2):
            model = KernGDWD(kernel='linear', kernel_kws={'filter_params': True, 'scale': 2},
                             stopping='fixed', max_iter=8, random_state=3).fit(X, [-1, -1, 1, 1])
            evaluations.clear()
            scores = model.decision_function(X)
            blocks = sorted(evaluations)
            assert len(blocks) == 2 and blocks[0] != blocks[1]
            labels = model.predict(X)
            pairwise.KERNEL_PARAMS['linear'] = ()
            writer = getattr(pairwise, '_transposed_dist_wrapper', None) or pairwise._dist_wrapper
            good_writer = FunctionType(writer.__code__, writer.__globals__)
            names = list(writer.__code__.co_varnames)
            names[2] = 'scale'
            writer.__code__ = writer.__code__.replace(co_varnames=tuple(names))
            for method, expected in ((model.decision_function, scores), (model.predict, labels)):
                evaluations.clear()
                np.testing.assert_array_equal(method(X), expected)
                assert sorted(evaluations) == blocks
        assert len(repaired) == len(set(map(id, repaired))) == 4
    """)
    paths = json.dumps((sys.path, list(dwd.__path__), install, owner))
    subprocess.run([sys.executable, '-IB', '-c', script, paths], check=True)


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


@pytest.mark.parametrize('predict_jobs, progress', ((1, False), (2, False), (3, False), (2, True)))
def test_replaying_a_removed_keyword_avoids_a_new_threaded_writer_collision(monkeypatch, predict_jobs, progress):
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
    completed = []
    if progress:
        class ProgressBackend(ThreadingBackend):
            def batch_completed(self, batch_size, duration):
                completed.append(batch_size)
                return super().batch_completed(batch_size, duration)

        monkeypatch.setattr(parallel, 'BACKENDS', parallel.BACKENDS.copy())
        parallel.register_parallel_backend('threading', ProgressBackend)
    with parallel_backend('threading', n_jobs=predict_jobs):
        np.testing.assert_allclose(model.decision_function(Q, prediction_batch_size=2), expected)
        np.testing.assert_array_equal(model.predict(Q), labels)
    if progress:
        assert completed and all(size == 1 for size in completed)


@pytest.fixture
def threaded_metric_model(monkeypatch, request):
    calls = []

    def metric(left, right, **options):
        calls.append((len(right), tuple(options.items())))
        scale = .5 if options.get('dense_output') is False else 2.
        return scale * (left @ right.T)

    X = np.array([[-3., 1.], [-1., 2.], [2., -1.], [3., 1.]])
    Q = np.array([[-2., .5], [1.5, -1.], [3., 0.], [1., 2.]])
    options = {'filter_params': True, 'alpha': 1, 'dense_output': False}
    monkeypatch.setitem(pairwise.kernel_metrics(), 'linear', metric)
    monkeypatch.setitem(pairwise.KERNEL_PARAMS, 'linear', getattr(request, 'param', ('alpha', 'dense_output')))
    with parallel_backend('threading', n_jobs=2):
        model = KernGDWD(kernel='linear', kernel_kws=options, stopping='fixed',
                         max_iter=8, random_state=3).fit(X, [-1, -1, 1, 1])
        expected = model.decision_function(Q)
        labels = model.predict(Q)
        calls.clear()
        yield model, Q, expected, labels, calls


def test_saved_threaded_kernel_after_joblib_wrapper_has_been_pickled(monkeypatch, threaded_metric_model):
    from joblib._utils import _TracebackCapturingWrapper

    model, query, scores, labels, calls = threaded_metric_model
    model = pickle.loads(pickle.dumps(model))
    # Restore the original class state after exercising Python's first pickle.
    monkeypatch.setattr(_TracebackCapturingWrapper, '__slotnames__', None, raising=False)
    del _TracebackCapturingWrapper.__slotnames__
    worker = pickle.loads(pickle.dumps(_TracebackCapturingWrapper(partial(abs, -2))))
    assert worker() == 2
    writer = _replay_bindings(monkeypatch, 'installed')
    _rename_argument(monkeypatch, writer, 2, 'dense_output')
    with parallel_backend('threading', n_jobs=2):
        for method, reference in (('decision_function', scores), ('predict', labels)):
            calls.clear()
            np.testing.assert_array_equal(getattr(model, method)(query), reference)
            assert calls == [(2, (('alpha', 1), ('dense_output', False)))] * 2


@pytest.mark.parametrize('value', (['other'], None))
def test_unexpected_worker_slot_metadata_keeps_native_execution(monkeypatch, value):
    from joblib._utils import _TracebackCapturingWrapper
    from dwd._kernel_replay import plain_worker_record

    wrapper = _TracebackCapturingWrapper(int)
    monkeypatch.setattr(_TracebackCapturingWrapper, '__slotnames__', value, raising=False)
    assert not plain_worker_record(wrapper)


def _renamed_global(code, original, alias):
    # On Python 3.11 the selector's filter table is loaded by a nested comprehension.
    return code.replace(co_names=tuple(alias if name == original else name for name in code.co_names),
                        co_consts=tuple(_renamed_global(value, original, alias) if type(value) is CodeType
                                        else value for value in code.co_consts))


def _unexpected_writer(*args, **kwargs):
    raise RuntimeError('the selected block writer ran')


def _replay_bindings(monkeypatch, dispatch, allowed=('alpha',)):
    writer = _writer()
    if dispatch == 'relocated_filter':
        selector = unwrap(pairwise.pairwise_kernels)
        alias = '_test_linear_filter'
        monkeypatch.setitem(selector.__globals__, alias, {'linear': allowed})
        monkeypatch.setattr(selector, '__code__', _renamed_global(selector.__code__, 'KERNEL_PARAMS', alias))
    else:
        monkeypatch.setitem(pairwise.KERNEL_PARAMS, 'linear', allowed)
    if dispatch in ('public_forwarder', 'executor_forwarder'):
        owner, name = ((kernel_utils, 'pairwise_kernels') if dispatch == 'public_forwarder'
                       else (pairwise, '_parallel_pairwise'))
        target = getattr(owner, name)

        def forward(*args, **kwargs):
            return target(*args, **kwargs)

        monkeypatch.setattr(owner, name, forward)
    if dispatch == 'writer_alias':
        executor = pairwise._parallel_pairwise
        alias = '_test_linear_writer'
        monkeypatch.setitem(executor.__globals__, alias, writer)
        monkeypatch.setattr(executor, '__code__', _renamed_global(executor.__code__, writer.__name__, alias))
        monkeypatch.setattr(pairwise, writer.__name__, _unexpected_writer)
    return writer


@pytest.mark.parametrize('dispatch', ('installed', 'relocated_filter', 'public_forwarder', 'writer_alias'))
def test_replayed_keyword_reaches_metric_in_the_fitted_threaded_blocks(monkeypatch, threaded_metric_model, dispatch):
    model, Q, expected, labels, calls = threaded_metric_model
    writer = _replay_bindings(monkeypatch, dispatch)
    _rename_argument(monkeypatch, writer, 2, 'dense_output')
    np.testing.assert_array_equal(model.decision_function(Q), expected)
    np.testing.assert_array_equal(model.predict(Q), labels)
    assert calls == [(2, (('alpha', 1), ('dense_output', False)))] * 4


class _TraceMeta(type):
    __hash__ = None

    def __getattribute__(cls, name):
        if name == '__dict__':
            raise AssertionError('native task dispatch does not inspect the tracing class dictionary')
        return super().__getattribute__(name)


@pytest.mark.parametrize('traced', ('carrier', 'executor'))
def test_original_prediction_tasks_bypass_metaclass_hooks(monkeypatch, threaded_metric_model, traced):
    model, query, scores, labels, calls = threaded_metric_model
    model = pickle.loads(pickle.dumps(model))
    writer = _writer()
    selected = FunctionType(writer.__code__, writer.__globals__)
    emitted = []

    class Carrier(sklearn_parallel._FuncWrapper, metaclass=_TraceMeta if traced == 'carrier' else type):
        pass

    def delayed(function):
        def build(*args, **options):
            carrier = Carrier(function)
            emitted.append(carrier)
            return carrier, args, options
        return build

    class Executor(pairwise.Parallel, metaclass=_TraceMeta if traced == 'executor' else type):
        def __call__(self, jobs):
            results = []
            for carrier, args, options in jobs:
                assert carrier is emitted.pop()
                carrier.function = selected
                results.append(carrier.function(*args, **options))
            return results

    monkeypatch.setattr(pairwise, 'Parallel', Executor)
    monkeypatch.setattr(pairwise, 'delayed', delayed)
    for drift in (False, True):
        if drift:
            _replay_bindings(monkeypatch, 'installed')
            _rename_argument(monkeypatch, writer, 2, 'dense_output')
        calls.clear()
        np.testing.assert_array_equal(model.decision_function(query), scores)
        np.testing.assert_array_equal(model.predict(query), labels)
        assert not emitted and calls == [(2, (('alpha', 1), ('dense_output', False)))] * 4


def test_stock_replay_keeps_saved_filter_and_observes_both_backend_widths(monkeypatch):
    events = []

    class StatefulWidth(ThreadingBackend):
        def effective_n_jobs(self, n_jobs):
            events.append(('width', n_jobs))
            return 2

    class RemovedKeyword:
        def __contains__(self, key):
            events.append(('filter', key))
            return False

    X = np.array([[-3., 1.], [-1., 2.], [2., -1.], [3., 1.]])
    options = {'filter_params': True, 'dense_output': False}
    monkeypatch.setitem(pairwise.KERNEL_PARAMS, 'linear', ('dense_output',))
    with parallel_backend('threading', n_jobs=2):
        model = KernGDWD(kernel='linear', kernel_kws=options, stopping='fixed',
                         max_iter=8, random_state=3).fit(X, [-1, -1, 1, 1])
        expected = model.decision_function(X)
    monkeypatch.setitem(pairwise.KERNEL_PARAMS, 'linear', RemovedKeyword())
    _rename_argument(monkeypatch, _writer(), 2, 'dense_output')
    with parallel_config(backend=StatefulWidth(), n_jobs=2):
        np.testing.assert_array_equal(model.decision_function(X), expected)
    assert events == [('width', 2), ('width', 2)]


@pytest.mark.parametrize('width', (np.int64(2), np.array(2, dtype=np.int64)), ids=('scalar', 'zero_dimensional'))
def test_stock_replay_accepts_numpy_partition_width(monkeypatch, threaded_metric_model, width):
    model, Q, scores, labels, calls = threaded_metric_model

    class NumpyWidth(ThreadingBackend):
        def effective_n_jobs(self, n_jobs):
            return width

    writer = _replay_bindings(monkeypatch, 'installed')
    _rename_argument(monkeypatch, writer, 2, 'dense_output')
    with parallel_config(backend=NumpyWidth(), n_jobs=2):
        for method, expected in ((model.decision_function, scores), (model.predict, labels)):
            calls.clear()
            np.testing.assert_array_equal(method(Q), expected)
            assert calls == [(2, (('alpha', 1), ('dense_output', False)))] * 2


@pytest.mark.parametrize('lookup', (1, 2))
@pytest.mark.parametrize('change', ('introduce_collision', 'install_error'))
def test_width_callback_changes_the_code_of_the_selected_writer(monkeypatch, threaded_metric_model, lookup, change):
    model, Q, expected, _, calls = threaded_metric_model
    writer = _writer()
    monkeypatch.setitem(pairwise.KERNEL_PARAMS, 'linear', ('alpha',))
    if change == 'install_error':
        _rename_argument(monkeypatch, writer, 2, 'dense_output')
    original_count = pairwise.effective_n_jobs
    requests = []

    def count(request):
        requests.append(request)
        if len(requests) == lookup:
            if change == 'install_error':
                monkeypatch.setattr(writer, '__code__', _unexpected_writer.__code__)
            else:
                _rename_argument(monkeypatch, writer, 2, 'dense_output')
        return original_count(request)

    monkeypatch.setattr(pairwise, 'effective_n_jobs', count)
    if change == 'install_error':
        with pytest.raises(RuntimeError, match='the selected block writer ran'):
            model.decision_function(Q)
        assert calls == []
    else:
        np.testing.assert_array_equal(model.decision_function(Q), expected)
        assert calls == [(2, (('alpha', 1), ('dense_output', False)))] * 2
    assert requests == [None, None]


@pytest.mark.parametrize('handoff', (False, True))
def test_replay_does_not_enumerate_application_batch_state(monkeypatch, threaded_metric_model, handoff):
    model, Q, scores, labels, calls = threaded_metric_model
    writer = _replay_bindings(monkeypatch, 'installed')
    _rename_argument(monkeypatch, writer, 2, 'dense_output')
    construct = parallel.BatchedCalls.__init__

    class AuditedState(dict):
        def __iter__(self):
            raise AssertionError('batch state iterated')

        def keys(self):
            raise AssertionError('batch state enumerated')

        def __getitem__(self, key):
            raise AssertionError('batch state indexed')

    def register(batch, *args, **kwargs):
        construct(batch, *args, **kwargs)
        batch.__dict__ = AuditedState(vars(batch))

    class Inspect(ThreadingBackend):
        def submit(self, batch, callback=None):
            assert type(vars(batch)) is AuditedState
            prepared = prepare_kernel_replay(batch, executor=self.parallel)
            assert prepared is not batch
            return super().submit(prepared, callback=callback)

    monkeypatch.setattr(parallel.BatchedCalls, '__init__', register)
    if handoff:
        monkeypatch.setitem(parallel.BACKENDS, 'threading', Inspect)
    np.testing.assert_array_equal(model.decision_function(Q), scores)
    np.testing.assert_array_equal(model.predict(Q), labels)
    assert calls == [(2, (('alpha', 1), ('dense_output', False)))] * 4


@pytest.mark.parametrize('stage', ('registered_queue', 'queue_lookup', 'result_factory', 'worker_queue'))
def test_application_pool_queue_receives_editable_joblib_wrappers(monkeypatch, threaded_metric_model, stage):
    from joblib import _parallel_backends
    from multiprocessing import pool as mp_pool

    model, Q, scores, labels, calls = threaded_metric_model
    writer = _replay_bindings(monkeypatch, 'installed')
    original = FunctionType(writer.__code__, writer.__globals__)
    _rename_argument(monkeypatch, writer, 2, 'dense_output')
    observed, executed = [], []

    def inspect_task(record):
        wrapped = record[2]
        assert type(wrapped) is _parallel_backends._TracebackCapturingWrapper
        batch = wrapped.func
        assert type(batch) is parallel.BatchedCalls
        observed.append(batch)

        def audited():
            executed.append(batch)
            for task, _, _ in batch.items:
                assert task.function is writer
                task.function = original
            return batch()
        wrapped.func = audited

    class AuditQueue:
        def __init__(self, queue):
            self.queue = queue

        def __getattr__(self, name):
            return getattr(self.queue, name)

        def put(self, packet):
            if packet is not None:
                for record in packet[0]:
                    inspect_task(record)
            return self.queue.put(packet)

    if stage == 'registered_queue':
        class Backend(ThreadingBackend):
            def configure(self, *args, **kwargs):
                count = super().configure(*args, **kwargs)
                pool = self._get_pool()
                pool._taskqueue = AuditQueue(pool._taskqueue)
                return count
        monkeypatch.setitem(parallel.BACKENDS, 'threading', Backend)
    elif stage == 'queue_lookup':
        def get(pool, name):
            value = object.__getattribute__(pool, name)
            return AuditQueue(value) if name == '_taskqueue' else value
        monkeypatch.setattr(ThreadPool, '__getattribute__', get)
    elif stage == 'result_factory':
        factory = mp_pool.ApplyResult

        def result(pool, *callbacks):
            if type(pool._taskqueue) is not AuditQueue:
                pool._taskqueue = AuditQueue(pool._taskqueue)
            return factory(pool, *callbacks)
        monkeypatch.setattr(mp_pool, 'ApplyResult', result)
    else:
        setup = ThreadPool._setup_queues

        def setup_queues(pool):
            setup(pool)
            put = pool._quick_put
            def forward(record):
                if record is not None:
                    inspect_task(record)
                return put(record)
            pool._quick_put = forward
        monkeypatch.setattr(ThreadPool, '_setup_queues', setup_queues)

    np.testing.assert_array_equal(model.decision_function(Q), scores)
    np.testing.assert_array_equal(model.predict(Q), labels)
    assert len(observed) == len(executed) == len(set(executed)) == 4
    assert set(observed) == set(executed)
    assert calls == [(2, (('alpha', 1), ('dense_output', False)))] * 4


def test_replay_preserves_a_collision_on_a_keyword_still_forwarded(monkeypatch, threaded_metric_model):
    model, Q, _, _, calls = threaded_metric_model
    monkeypatch.setitem(pairwise.KERNEL_PARAMS, 'linear', ('alpha',))
    _rename_argument(monkeypatch, _writer(), 1, 'alpha')
    _rename_argument(monkeypatch, _writer(), 2, 'dense_output')
    with pytest.raises(TypeError, match="multiple values for argument 'alpha'"):
        model.decision_function(Q)
    assert calls == []


@pytest.mark.parametrize('dispatch', ('public_forwarder', 'executor_forwarder', 'relocated_filter', 'writer_alias'))
@pytest.mark.parametrize('threaded_metric_model', (('alpha', 'dense_output'), ()), indirect=True,
                         ids=('fitted_keywords', 'empty_fit'))
def test_replay_checks_partition_width_after_backend_construction(monkeypatch, threaded_metric_model, dispatch):
    model, Q, _, _, calls = threaded_metric_model
    writer = _replay_bindings(monkeypatch, dispatch)
    _rename_argument(monkeypatch, writer, 2, 'dense_output')
    with ExitStack() as contexts:
        def factory(**kwargs):
            # The threaded branch has already been selected at width two.
            contexts.enter_context(parallel_config(n_jobs=3))
            return ThreadingBackend(**kwargs)

        monkeypatch.setitem(parallel.BACKENDS, 'threading', factory)
        with pytest.raises(ValueError, match='effective job count changed from 2 to 3'):
            model.decision_function(Q)
    assert calls == []


@pytest.mark.parametrize('dispatch', ('public_forwarder', 'relocated_filter'))
def test_replay_observes_which_keywords_a_custom_filter_keeps(monkeypatch, threaded_metric_model, dispatch):
    model, Q, _, _, calls = threaded_metric_model
    checked = []

    class KeepAlpha:
        def __contains__(self, key):
            checked.append(key)
            return key == 'alpha'

    writer = _replay_bindings(monkeypatch, dispatch, KeepAlpha())
    _rename_argument(monkeypatch, writer, 1, 'alpha')
    _rename_argument(monkeypatch, writer, 2, 'dense_output')
    with pytest.raises(TypeError, match="multiple values for argument 'alpha'"):
        model.decision_function(Q)
    assert checked == ['alpha', 'dense_output']
    assert calls == []


@pytest.mark.parametrize('collision', (False, True))
def test_custom_delayed_receives_the_selected_writer(monkeypatch, threaded_metric_model, collision):
    model, Q, expected, _, calls = threaded_metric_model
    writer = _replay_bindings(monkeypatch, 'installed')
    delayed = pairwise.delayed
    selected = []
    if collision:
        _rename_argument(monkeypatch, writer, 2, 'dense_output')

    def select(function):
        selected.append(function)
        if collision and function is writer:
            raise RuntimeError('application declined the selected writer')
        return delayed(function)

    monkeypatch.setattr(pairwise, 'delayed', select)
    if collision:
        with pytest.raises(RuntimeError, match='application declined the selected writer'):
            model.decision_function(Q)
        assert calls == []
    else:
        np.testing.assert_array_equal(model.decision_function(Q), expected)
        assert calls == [(2, (('alpha', 1), ('dense_output', False)))] * 2
    assert selected == [writer]


@pytest.mark.parametrize('jobs', (1, 2))
@pytest.mark.parametrize('hook', ('logging_factory', 'copied_configuration', 'copied_writer'))
def test_replay_follows_the_configured_sklearn_carrier(monkeypatch, threaded_metric_model, hook, jobs):
    model, Q, expected, _, calls = threaded_metric_model
    writer = _replay_bindings(monkeypatch, 'installed')
    _rename_argument(monkeypatch, writer, 2, 'dense_output')
    target = FunctionType(writer.__code__, writer.__globals__) if hook == 'copied_writer' else writer
    selected = []
    if hook == 'logging_factory':
        delayed = pairwise.delayed

        def register(function):
            factory = delayed(function)

            def build(*args, **options):
                task = factory(*args, **options)
                selected.append(task[0].function)
                return task
            return build

        monkeypatch.setattr(pairwise, 'delayed', register)
    else:
        name = ('_with_config_and_warning_filters' if hasattr(sklearn_parallel, '_with_config_and_warning_filters')
                else '_with_config')
        configure = getattr(sklearn_parallel, name)

        def configure_copy(carrier, *config):
            configured = copy(configure(carrier, *config))
            configured.function = target
            selected.append(configured.function)
            return configured

        monkeypatch.setattr(sklearn_parallel, name, configure_copy)

    # Keep sklearn's two fitted blocks when joblib executes them serially.
    if jobs == 1:
        monkeypatch.setattr(pairwise, 'effective_n_jobs', lambda request: 2)
    with parallel_config(n_jobs=jobs):
        np.testing.assert_array_equal(model.decision_function(Q), expected)
    assert selected == [target, target]
    assert calls == [(2, (('alpha', 1), ('dense_output', False)))] * 2


@pytest.mark.parametrize('backend', ('fallback', 'returns_one'))
@pytest.mark.parametrize('task_kind', ('tuple', 'list', 'generator', 'failing_generator'))
def test_replay_keeps_fitted_blocks_when_joblib_runs_them_serially(monkeypatch, threaded_metric_model,
                                                                  backend, task_kind):
    model, Q, expected, _, calls = threaded_metric_model
    writer = _replay_bindings(monkeypatch, 'installed')
    _rename_argument(monkeypatch, writer, 2, 'dense_output')
    if backend == 'fallback':
        monkeypatch.setattr(pairwise, 'effective_n_jobs', lambda request: 2)
        jobs = 1
    else:
        jobs = 2

        def factory(**kwargs):
            pool = ThreadingBackend(**kwargs)
            configure = pool.configure

            def one_worker(*args, **options):
                assert configure(*args, **options) == 2
                assert options['parallel']._backend is pool
                return 1

            pool.configure = one_worker
            return pool

        monkeypatch.setitem(parallel.BACKENDS, 'threading', factory)

    delayed = pairwise.delayed
    iterations = []

    def register(function):
        native = delayed(function)

        def build(*args, **options):
            task = native(*args, **options)
            if task_kind == 'tuple':
                return task
            if task_kind == 'list':
                return list(task)

            def values():
                for index, value in enumerate(task):
                    iterations.append(index)
                    if task_kind == 'failing_generator' and index == 1:
                        raise LookupError('task iterator failed')
                    yield value

            return values()
        return build

    def unused_pool(*args, **kwargs):
        pytest.fail('Joblib submitted a serial task to a thread pool')

    monkeypatch.setattr(pairwise, 'delayed', register)
    monkeypatch.setattr(ThreadPool, 'apply_async', unused_pool)
    with parallel_config(n_jobs=jobs):
        if task_kind == 'failing_generator':
            with pytest.raises(LookupError, match='task iterator failed'):
                model.decision_function(Q)
            assert iterations == [0, 1]
            assert calls == []
            return
        np.testing.assert_array_equal(model.decision_function(Q), expected)
    if task_kind == 'generator':
        assert iterations == [0, 1, 2] * 2
    assert calls == [(2, (('alpha', 1), ('dense_output', False)))] * 2


@pytest.mark.parametrize('change', ('introduce_collision', 'replace_eligible_writer'))
def test_worker_context_retains_late_writer_changes(monkeypatch, threaded_metric_model, change):
    model, Q, scores, labels, calls = threaded_metric_model
    writer = _replay_bindings(monkeypatch, 'installed')
    original = writer.__code__
    _rename_argument(monkeypatch, writer, 2, 'dense_output')
    if change == 'introduce_collision':
        replacement = writer.__code__
        writer.__code__ = original
    else:
        replacement = _unexpected_writer.__code__

    context = sklearn_parallel.config_context

    def worker_context(**settings):
        writer.__code__ = replacement
        return context(**settings)

    monkeypatch.setattr(sklearn_parallel, 'config_context', worker_context)
    for method, expected in ((model.decision_function, scores), (model.predict, labels)):
        calls.clear()
        if change == 'introduce_collision':
            writer.__code__ = original
            np.testing.assert_array_equal(method(Q), expected)
            assert calls == [(2, (('alpha', 1), ('dense_output', False)))] * 2
        else:
            with pytest.raises(RuntimeError, match='the selected block writer ran'):
                method(Q)
            assert not calls


@pytest.mark.parametrize('change', ('factory_code', 'writer_cell', 'carrier'))
def test_partition_count_callback_can_change_delayed_tasks(monkeypatch, threaded_metric_model, change):
    model, Q, expected, _, calls = threaded_metric_model
    writer = _replay_bindings(monkeypatch, 'installed')
    factory = pairwise.delayed(writer)
    carrier = sklearn_parallel._FuncWrapper
    operands = []

    def select(function):
        assert function is writer
        return factory

    def changed_factory(*args, **kwargs):
        # sklearn's factory has one closure cell holding the selected writer.
        raise LookupError('changed factory code for ' + writer.__name__)

    def changed_writer(*args, **kwargs):
        raise LookupError('changed writer cell')

    def checked_carrier(function):
        operands.append(function)
        assert function is writer
        return carrier(function)

    resolve = pairwise.effective_n_jobs
    requests = []

    def count(request):
        requests.append(request)
        if len(requests) == 2:
            if change == 'factory_code':
                factory.__code__ = changed_factory.__code__
            elif change == 'writer_cell':
                factory.__closure__[0].cell_contents = changed_writer
            else:
                monkeypatch.setattr(sklearn_parallel, '_FuncWrapper', checked_carrier)
        return resolve(request)

    monkeypatch.setattr(pairwise, 'delayed', select)
    monkeypatch.setattr(pairwise, 'effective_n_jobs', count)
    if change == 'carrier':
        np.testing.assert_array_equal(model.decision_function(Q), expected)
        assert operands == [writer, writer]
        assert calls == [(2, (('alpha', 1), ('dense_output', False)))] * 2
    else:
        message = 'changed factory code' if change == 'factory_code' else 'changed writer cell'
        with pytest.raises(LookupError, match=message):
            model.decision_function(Q)
        assert calls == []
    assert requests == [None, None]


@pytest.mark.parametrize('inherited', (False, True))
def test_replay_uses_the_thread_pool_already_constructed(monkeypatch, threaded_metric_model, inherited):
    model, Q, expected, _, calls = threaded_metric_model
    writer = _replay_bindings(monkeypatch, 'installed')
    _rename_argument(monkeypatch, writer, 2, 'dense_output')
    requests = []

    def future_backend(**kwargs):
        pytest.fail('A later backend registration supplied the current pool')

    if inherited:
        class InheritedThreadingBackend(ThreadingBackend):
            pass

        monkeypatch.setitem(parallel.BACKENDS, 'threading', InheritedThreadingBackend)

    class RegisterAfterConstruction(ThreadingBackend):
        def effective_n_jobs(self, n_jobs):
            requests.append(n_jobs)
            if len(requests) == 2:
                monkeypatch.setitem(parallel.BACKENDS, 'threading', future_backend)
            return 2

    with parallel_config(backend=RegisterAfterConstruction(), n_jobs=2):
        np.testing.assert_array_equal(model.decision_function(Q), expected)
    assert requests == [2, 2]
    assert calls == [(2, (('alpha', 1), ('dense_output', False)))] * 2


@pytest.mark.parametrize('repair', (False, True))
@pytest.mark.parametrize('install_at', ('effective_count', 'second_configuration', 'tracker', 'restore_native'))
def test_replay_keeps_configured_task_identity_for_late_submit(monkeypatch, threaded_metric_model, install_at, repair):
    model, Q, expected, _, calls = threaded_metric_model
    writer = _replay_bindings(monkeypatch, 'installed')
    original = FunctionType(writer.__code__, writer.__globals__)
    if repair:
        _rename_argument(monkeypatch, writer, 2, 'dense_output')
    configured, submitted, backends = {}, [], []
    hook = ('_with_config_and_warning_filters' if hasattr(sklearn_parallel, '_with_config_and_warning_filters')
            else '_with_config')
    configure_task = getattr(sklearn_parallel, hook)

    def remember(carrier, *settings):
        carrier = configure_task(carrier, *settings)
        configured[carrier] = original
        if install_at == 'second_configuration' and len(configured) == 2:
            install_submit(backends[-1])
        elif install_at == 'restore_native' and len(configured) == 2:
            del backends[-1].submit
        return carrier

    def install_submit(backend):
        submit = backend.submit

        def checked_submit(batch, *args, **options):
            for task, _, _ in batch.items:
                assert task in configured
                if repair:
                    task.function = configured[task]
                submitted.append(task)
            return submit(batch, *args, **options)

        backend.submit = checked_submit

    def factory(**kwargs):
        backend = ThreadingBackend(**kwargs)
        backends.append(backend)
        if install_at == 'effective_count':
            resolve = backend.effective_n_jobs

            def effective(request):
                install_submit(backend)
                return resolve(request)

            backend.effective_n_jobs = effective
        elif install_at == 'restore_native':
            install_submit(backend)
        return backend

    monkeypatch.setattr(sklearn_parallel, hook, remember)
    monkeypatch.setitem(parallel.BACKENDS, 'threading', factory)
    if install_at == 'tracker':
        class InstallOnDispatch(parallel.BatchCompletionCallBack):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                backend = self.parallel._backend
                if 'submit' not in vars(backend):
                    install_submit(backend)

        monkeypatch.setattr(parallel, 'BatchCompletionCallBack', InstallOnDispatch)
    np.testing.assert_array_equal(model.decision_function(Q), expected)
    assert len(configured) == 2
    assert len(submitted) == (0 if install_at == 'restore_native' else 2)
    assert calls == [(2, (('alpha', 1), ('dense_output', False)))] * 2


@pytest.mark.parametrize('owner', ('submit', '_get_pool', 'submit_descriptor'))
def test_registered_backend_owns_its_submission(monkeypatch, threaded_metric_model, owner):
    model, Q, expected, _, calls = threaded_metric_model
    writer = _replay_bindings(monkeypatch, 'installed')
    original = FunctionType(writer.__code__, writer.__globals__)
    _rename_argument(monkeypatch, writer, 2, 'dense_output')
    submitted = []

    def repair(backend, batch):
        assert backend.parallel._dispatch.__func__ is parallel.Parallel._dispatch
        assert type(batch) is parallel.BatchedCalls
        for task, _, _ in batch.items:
            assert type(task) is sklearn_parallel._FuncWrapper
            submitted.append(task.function)
            task.function = original

    class OwnSubmit(ThreadingBackend):
        def submit(self, batch, *args, **kwargs):
            repair(self, batch)
            return super().submit(batch, *args, **kwargs)

    class OwnPool(ThreadingBackend):
        def _get_pool(self):
            pool = super()._get_pool()

            def apply_async(wrapped, *args, **kwargs):
                repair(self, wrapped.func)
                return pool.apply_async(wrapped, *args, **kwargs)

            return SimpleNamespace(apply_async=apply_async)

    class OwnDescriptor(OwnSubmit):
        @property
        def submit(self):
            return super().submit

    monkeypatch.setattr(parallel, 'BACKENDS', parallel.BACKENDS.copy())
    parallel.register_parallel_backend('threading', {'submit': OwnSubmit, '_get_pool': OwnPool,
                                                     'submit_descriptor': OwnDescriptor}[owner])
    np.testing.assert_array_equal(model.decision_function(Q), expected)
    assert submitted == [writer, writer]
    assert calls == [(2, (('alpha', 1), ('dense_output', False)))] * 2


@pytest.mark.parametrize('kind', ('enum', 'int_subclass', '__lt__', '__sub__', 'class_descriptor', 'instance_value'))
def test_registered_width_preserves_native_pool_construction(monkeypatch, threaded_metric_model, kind):
    model, Q, expected, _, calls = threaded_metric_model
    writer = _replay_bindings(monkeypatch, 'installed')
    original = FunctionType(writer.__code__, writer.__globals__)
    _rename_argument(monkeypatch, writer, 2, 'dense_output')
    apply = ThreadPool.apply_async
    submitted = []

    def traced(pool, wrapped, *args, **kwargs):
        batch = wrapped.func
        assert type(batch) is parallel.BatchedCalls
        for carrier, _, _ in batch.items:
            assert type(carrier) is sklearn_parallel._FuncWrapper
            submitted.append(carrier.function)
            carrier.function = original
        return apply(pool, wrapped, *args, **kwargs)

    class Width(IntEnum):
        TWO = 2

    class IntWidth(int):
        pass

    class DescriptorWidth(int):
        def __get__(self, instance, owner):
            monkeypatch.setattr(ThreadPool, 'apply_async', traced)
            return int(self)

        def __set__(self, instance, value):
            pass

    width = Width.TWO if kind == 'enum' else IntWidth(2)
    backend_class = ThreadingBackend
    if kind in ('__lt__', '__sub__'):
        operation = getattr(int, kind)

        def change_submission(self, other):
            monkeypatch.setattr(ThreadPool, 'apply_async', traced)
            return operation(self, other)

        monkeypatch.setattr(IntWidth, kind, change_submission)
    elif kind in ('class_descriptor', 'instance_value'):
        width = DescriptorWidth(2)
        if kind == 'class_descriptor':
            class DescriptorBackend(ThreadingBackend):
                _n_jobs = width

            backend_class = DescriptorBackend

    def factory(**kwargs):
        backend = backend_class(**kwargs)
        backend.effective_n_jobs = lambda n_jobs: width
        return backend

    monkeypatch.setattr(parallel, 'BACKENDS', parallel.BACKENDS.copy())
    parallel.register_parallel_backend('threading', factory)
    np.testing.assert_array_equal(model.decision_function(Q), expected)
    assert submitted == ([writer, writer] if kind in ('__lt__', '__sub__', 'class_descriptor') else [])
    assert calls == [(2, (('alpha', 1), ('dense_output', False)))] * 2


@pytest.mark.parametrize('fail', (False, True))
@pytest.mark.parametrize('assignment', ('inherited', 'constructor', 'configure', 'changed_late'))
def test_replay_releases_the_executor_after_success_or_error(monkeypatch, threaded_metric_model, fail, assignment):
    model, Q, expected, _, _ = threaded_metric_model
    writer = _replay_bindings(monkeypatch, 'installed')
    _rename_argument(monkeypatch, writer, 2, 'dense_output')
    instances, saved, assigned = [], [], []
    constructor = pairwise.Parallel
    hook = ('_with_config_and_warning_filters' if hasattr(sklearn_parallel, '_with_config_and_warning_filters')
            else '_with_config')
    configure = getattr(sklearn_parallel, hook)

    def pin_dispatch(executor):
        bound = executor._dispatch
        assert bound.__self__ is executor and bound.__func__ is parallel.Parallel._dispatch
        executor._dispatch = bound
        assigned.append(bound)

    def construct(*args, **kwargs):
        executor = constructor(*args, **kwargs)
        instances.append(executor)
        if assignment == 'constructor':
            pin_dispatch(executor)
        elif assignment == 'configure':
            backend = executor._backend
            setup = backend.configure

            def keep_bound_dispatch(*args, **settings):
                if not assigned:
                    pin_dispatch(settings['parallel'])
                return setup(*args, **settings)

            backend.configure = keep_bound_dispatch
        return executor

    def observe(carrier, *config):
        executor = instances[-1]
        if not saved:
            saved.append((WeakMethod(executor._dispatch), WeakMethod(executor._get_sequential_output)))
        if assignment == 'changed_late' and not assigned:
            current = executor._dispatch

            def forward(batch):
                return current(batch)

            executor._dispatch = forward
            assigned.append(forward)
        if fail:
            raise LookupError('configuration failed')
        return configure(carrier, *config)

    with monkeypatch.context() as change:
        change.setattr(pairwise, 'Parallel', construct)
        change.setattr(sklearn_parallel, hook, observe)
        if fail:
            with pytest.raises(LookupError, match='configuration failed'):
                model.decision_function(Q)
        else:
            np.testing.assert_array_equal(model.decision_function(Q), expected)
    executor, = instances
    assert not {'_get_sequential_output', '_dwd_named_linear_submission'}.intersection(vars(executor))
    if assigned:
        assert vars(executor)['_dispatch'] is assigned[0]
    else:
        assert '_dispatch' not in vars(executor)
    collect()
    dispatch, sequential = (reference() for reference in saved[0])
    assert dispatch.__self__ is sequential.__self__ is executor
    executor._dispatch = dispatch
    executor._get_sequential_output = sequential
    assert executor(sklearn_parallel.delayed(abs)(n) for n in (-2, -3)) == [2, 3]
    monkeypatch.setattr(pairwise, 'Parallel', lambda *args, **kwargs: executor)
    np.testing.assert_array_equal(model.decision_function(Q), expected)
    assert vars(executor)['_dispatch'] is dispatch


def test_backend_configuration_can_keep_both_native_executor_methods(monkeypatch, threaded_metric_model):
    model, Q, expected, _, _ = threaded_metric_model
    _replay_bindings(monkeypatch, 'installed')
    saved = []

    def factory(**kwargs):
        backend = ThreadingBackend(**kwargs)
        configure = backend.configure

        def configure_and_remember(*args, **options):
            executor = options['parallel']
            dispatch = executor._dispatch
            sequential = executor._get_sequential_output
            assert dispatch.__func__ is parallel.Parallel._dispatch
            assert sequential.__func__ is parallel.Parallel._get_sequential_output
            assert not {'_dispatch', '_get_sequential_output', '_dwd_named_linear_submission'}.intersection(vars(executor))
            saved.append((executor, WeakMethod(dispatch), WeakMethod(sequential)))
            return configure(*args, **options)

        backend.configure = configure_and_remember
        return backend

    monkeypatch.setitem(parallel.BACKENDS, 'threading', factory)
    np.testing.assert_array_equal(model.decision_function(Q), expected)
    collect()
    executor, dispatch, sequential = saved[0]
    assert dispatch() == executor._dispatch
    assert sequential() == executor._get_sequential_output
    assert executor(sklearn_parallel.delayed(abs)(n) for n in (-2, -3)) == [2, 3]


@pytest.mark.parametrize('custom', (False, True))
def test_backend_can_select_its_sequential_consumer(monkeypatch, threaded_metric_model, custom):
    model, Q, expected, _, calls = threaded_metric_model
    writer = _replay_bindings(monkeypatch, 'installed')
    original = FunctionType(writer.__code__, writer.__globals__)
    _rename_argument(monkeypatch, writer, 2, 'dense_output')
    seen = []

    def factory(**kwargs):
        backend = ThreadingBackend(**kwargs)
        configure = backend.configure

        def select_consumer(*args, **options):
            executor = options['parallel']
            consume = executor._get_sequential_output

            def repair(tasks):
                for carrier, args, options in tasks:
                    assert type(carrier) is sklearn_parallel._FuncWrapper
                    seen.append(carrier.function)
                    carrier.function = original
                    yield carrier, args, options

            if custom:
                executor._get_sequential_output = lambda tasks: consume(repair(tasks))
            else:
                executor._get_sequential_output = consume
            return configure(*args, **options)

        backend.configure = select_consumer
        return backend

    monkeypatch.setitem(parallel.BACKENDS, 'threading', factory)
    monkeypatch.setattr(pairwise, 'effective_n_jobs', lambda request: 2)
    with parallel_config(n_jobs=1):
        np.testing.assert_array_equal(model.decision_function(Q), expected)
    assert seen == ([writer, writer] if custom else [])
    assert calls == [(2, (('alpha', 1), ('dense_output', False)))] * 2


@pytest.mark.parametrize('custom', (False, True), ids=('native_then_replace', 'custom_then_restore'))
def test_running_serial_consumer_survives_future_rebinding(monkeypatch, threaded_metric_model, custom):
    model, Q, expected, _, calls = threaded_metric_model
    writer = _replay_bindings(monkeypatch, 'installed')
    original = FunctionType(writer.__code__, writer.__globals__)
    _rename_argument(monkeypatch, writer, 2, 'dense_output')
    configured, repaired = [], []

    def future_consumer(tasks):
        pytest.fail('Joblib called the consumer installed for a future prediction')

    def repair(tasks):
        for carrier, args, options in tasks:
            assert type(carrier) is sklearn_parallel._FuncWrapper
            repaired.append(carrier.function)
            carrier.function = original
            yield carrier, args, options

    def factory(**kwargs):
        pool = ThreadingBackend(**kwargs)
        configure, batch_size = pool.configure, pool.compute_batch_size

        def one_worker(*args, **options):
            assert configure(*args, **options) == 2
            executor = options['parallel']
            native = executor._get_sequential_output
            if custom:
                executor._get_sequential_output = lambda tasks: native(repair(tasks))

            def change_future_consumer():
                # The active output generator has already been entered.
                executor._get_sequential_output = native if custom else future_consumer
                configured.append(executor)
                return batch_size()

            pool.compute_batch_size = change_future_consumer
            return 1

        pool.configure = one_worker
        return pool

    monkeypatch.setitem(parallel.BACKENDS, 'threading', factory)
    np.testing.assert_array_equal(model.decision_function(Q), expected)
    assert len(configured) == 1
    assert repaired == ([writer, writer] if custom else [])
    assert calls == [(2, (('alpha', 1), ('dense_output', False)))] * 2


@pytest.mark.parametrize('jobs', (1, 2))
@pytest.mark.parametrize('batch_size', (1, 2))
@pytest.mark.parametrize('hook', ('observe_results', 'transform_inputs', 'log_next', 'log_super'))
def test_replay_preserves_consumers_of_tasks_and_results(monkeypatch, threaded_metric_model, jobs, batch_size, hook):
    model, Q, expected, _, calls = threaded_metric_model
    writer = _replay_bindings(monkeypatch, 'installed')
    original = FunctionType(writer.__code__, writer.__globals__)
    _rename_argument(monkeypatch, writer, 2, 'dense_output')
    results, repaired, advances = [], [], []

    def repair(tasks):
        for carrier, args, options in tasks:
            assert type(carrier) is sklearn_parallel._FuncWrapper
            repaired.append(carrier.function)
            carrier.function = original
            yield carrier, args, options

    def factory(**kwargs):
        pool = ThreadingBackend(**kwargs)
        configure = pool.configure

        def select_consumer(*args, **options):
            assert configure(*args, **options) == 2
            executor = options['parallel']
            executor.batch_size = batch_size
            if hook in ('log_next', 'log_super'):
                return jobs
            name = '_get_sequential_output' if jobs == 1 else '_get_outputs'
            consume = getattr(executor, name)

            def observe(tasks, *settings):
                source = repair(tasks) if hook == 'transform_inputs' else tasks
                for result in consume(source, *settings):
                    results.append(result)
                    yield result

            setattr(executor, name, observe)
            return jobs

        pool.configure = select_consumer
        return pool

    if hook == 'log_next':
        def logged_next(iterator, *default):
            advances.append(iterator)
            return next(iterator, *default)

        monkeypatch.setattr(parallel, 'next', logged_next, raising=False)
    elif hook == 'log_super':
        constructor = pairwise.Parallel
        executors = []

        def construct(*args, **kwargs):
            executor = constructor(*args, **kwargs)
            executors.append(executor)
            return executor

        def logged_super(*args):
            advances.append(args)
            return super(*args) if args else super(constructor, executors[-1])

        monkeypatch.setattr(pairwise, 'Parallel', construct)
        monkeypatch.setattr(sklearn_parallel, 'super', logged_super, raising=False)
    monkeypatch.setitem(parallel.BACKENDS, 'threading', factory)
    np.testing.assert_array_equal(model.decision_function(Q), expected)
    if hook in ('log_next', 'log_super'):
        assert advances
    else:
        assert results == [None, None, None]
    assert repaired == ([writer, writer] if hook == 'transform_inputs' else [])
    assert calls == [(2, (('alpha', 1), ('dense_output', False)))] * 2


@pytest.mark.parametrize('owner', (Pool, ThreadPool))
@pytest.mark.parametrize('late', (False, True))
def test_thread_pool_tracer_receives_native_batches(monkeypatch, threaded_metric_model, owner, late):
    model, Q, expected, _, calls = threaded_metric_model
    writer = _replay_bindings(monkeypatch, 'installed')
    original = FunctionType(writer.__code__, writer.__globals__)
    _rename_argument(monkeypatch, writer, 2, 'dense_output')
    apply = owner.apply_async
    sizes = []

    def traced(pool, wrapped, *args, **kwargs):
        batch = wrapped.func
        assert type(batch) is parallel.BatchedCalls
        assert len(batch) == len(batch.items)
        sizes.append(len(batch))
        for carrier, _, _ in batch.items:
            carrier.function = original
        return apply(pool, wrapped, *args, **kwargs)

    if late:
        class TraceAtSubmission(parallel.BatchCompletionCallBack):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                if owner.apply_async is apply:
                    monkeypatch.setattr(owner, 'apply_async', traced)

        monkeypatch.setattr(parallel, 'BatchCompletionCallBack', TraceAtSubmission)
    else:
        monkeypatch.setattr(owner, 'apply_async', traced)
    np.testing.assert_array_equal(model.decision_function(Q), expected)
    assert sizes == [1, 1]
    assert calls == [(2, (('alpha', 1), ('dense_output', False)))] * 2


@pytest.mark.parametrize('inherited', (False, True))
def test_replay_through_a_delegating_parallel_constructor(monkeypatch, threaded_metric_model, inherited):
    model, Q, expected, _, calls = threaded_metric_model
    writer = _replay_bindings(monkeypatch, 'installed')
    _rename_argument(monkeypatch, writer, 2, 'dense_output')
    constructor = pairwise.Parallel

    if inherited:
        class InheritedParallel(constructor):
            pass

        constructor = InheritedParallel

    def forward(*args, **kwargs):
        return constructor(*args, **kwargs)

    monkeypatch.setattr(pairwise, 'Parallel', forward)
    np.testing.assert_array_equal(model.decision_function(Q), expected)
    assert calls == [(2, (('alpha', 1), ('dense_output', False)))] * 2


def test_saved_pipeline_replays_through_an_unchanged_logging_backend(monkeypatch, tmp_path):
    X = np.array([[-3., 1.], [-1., 2.], [2., -1.], [3., 1.]])
    Q = np.array([[-2., .5], [1.5, -1.], [3., 0.], [1., 2.]])
    submitted, evaluated = [], []

    class LoggingBackend(ThreadingBackend):
        def submit(self, batch, callback=None):
            submitted.append(len(batch))
            return super().submit(batch, callback=callback)

    def metric(left, right, *, dense_output=True):
        evaluated.append((len(right), dense_output))
        return (.5 if dense_output is False else 2.) * (left @ right.T)

    monkeypatch.setitem(parallel.BACKENDS, 'threading', LoggingBackend)
    monkeypatch.setitem(pairwise.kernel_metrics(), 'linear', metric)
    monkeypatch.setitem(pairwise.KERNEL_PARAMS, 'linear', ('dense_output',))
    kws = {'filter_params': True, 'dense_output': False}
    path = tmp_path / 'fitted-pipeline.pkl'
    with parallel_backend('threading', n_jobs=2):
        pipeline = make_pipeline(StandardScaler(), KernGDWD(kernel='linear', kernel_kws=kws,
                                 stopping='fixed', max_iter=8, random_state=3)).fit(X, [-1, -1, 1, 1])
        scores = pipeline.decision_function(Q)
        labels = pipeline.predict(Q)
        path.write_bytes(pickle.dumps(pipeline))
        monkeypatch.setitem(pairwise.KERNEL_PARAMS, 'linear', ())
        _rename_argument(monkeypatch, _writer(), 2, 'dense_output')
        loaded = pickle.loads(path.read_bytes())
        submitted.clear()
        evaluated.clear()
        with kernel_replay():
            np.testing.assert_array_equal(loaded.decision_function(Q), scores)
            np.testing.assert_array_equal(loaded.predict(Q), labels)
            path.write_bytes(pickle.dumps(loaded))
        assert submitted == [1] * 4
        assert evaluated == [(2, False)] * 4
        evaluated.clear()
        with pytest.raises(TypeError, match="multiple values for argument 'dense_output'"):
            pickle.loads(path.read_bytes()).predict(Q)
        assert evaluated == []


def test_replay_scope_is_nested_and_local_to_each_prediction(monkeypatch, threaded_metric_model):
    model, Q, scores, labels, calls = threaded_metric_model
    writer = _replay_bindings(monkeypatch, 'installed')
    _rename_argument(monkeypatch, writer, 2, 'dense_output')

    class LoggingBackend(ThreadingBackend):
        def submit(self, batch, callback=None):
            return super().submit(batch, callback=callback)

    monkeypatch.setitem(parallel.BACKENDS, 'threading', LoggingBackend)

    def native_collision():
        with pytest.raises(TypeError, match="multiple values for argument 'dense_output'"):
            model.decision_function(Q)

    started, inside_scope = Event(), Event()

    def independent_prediction():
        with parallel_backend('threading', n_jobs=2):
            started.set()
            assert inside_scope.wait(timeout=30)
            native_collision()

    with ThreadPoolExecutor(max_workers=1) as pool:
        concurrent = pool.submit(independent_prediction)
        assert started.wait(timeout=30)
        with kernel_replay():
            inside_scope.set()
            concurrent.result(timeout=30)
            with kernel_replay(enabled=False):
                with kernel_replay():
                    np.testing.assert_array_equal(model.predict(Q), labels)
                native_collision()
            np.testing.assert_array_equal(model.decision_function(Q), scores)
    native_collision()
    assert calls == [(2, (('alpha', 1), ('dense_output', False)))] * 4


def test_final_backend_handoff_uses_original_task_edits_after_configuration(monkeypatch):
    X = np.array([[-3., 1.], [-1., 2.], [2., -1.], [3., 1.]])
    Q = np.array([[-2., .5], [1.5, -1.], [3., 0.], [1., 2.]])
    uses_warning_filters = hasattr(sklearn_parallel, '_with_config_and_warning_filters')
    hook = '_with_config_and_warning_filters' if uses_warning_filters else '_with_config'
    configure = getattr(sklearn_parallel, hook)
    configured, submitted, evaluated = {}, [], []

    class BlockWarning(UserWarning):
        pass

    def metric(left, right, *, scale, dense_output):
        rejects_warning = False
        if uses_warning_filters and get_config()['assume_finite']:
            try:
                warnings.warn('worker filter probe', BlockWarning)
            except BlockWarning:
                rejects_warning = True
        evaluated.append((get_config()['assume_finite'], rejects_warning, scale, dense_output))
        sign = 1 if get_config()['assume_finite'] else -1
        return sign * scale * (left @ right.T)

    def remember(carrier, *settings):
        result = configure(carrier, *settings)
        configured[result] = result.function
        result.function = _unexpected_writer
        return result

    writer = _writer()
    selected = FunctionType(writer.__code__, writer.__globals__)

    class FinalSubmit(ThreadingBackend):
        def configure(self, *args, **kwargs):
            jobs = super().configure(*args, **kwargs)
            # Run one block at a time so Python's worker warning contexts do not overlap.
            self.parallel.pre_dispatch = 1
            return jobs

        def submit(self, batch, callback=None):
            for task, _, options in batch.items:
                assert configured.pop(task) is writer
                assert task.function is _unexpected_writer
                submitted.append(options['scale'])
                options['scale'] *= 3
                task.config = dict(task.config, assume_finite=True)
                if uses_warning_filters:
                    task.warning_filters = [('error', None, BlockWarning, None, 0), *task.warning_filters]
                task.function = selected
            return super().submit(prepare_kernel_replay(batch, executor=self.parallel), callback=callback)

    monkeypatch.setitem(pairwise.kernel_metrics(), 'linear', metric)
    monkeypatch.setitem(pairwise.KERNEL_PARAMS, 'linear', ('scale', 'dense_output'))
    kws = {'filter_params': True, 'scale': 2, 'dense_output': False}
    with parallel_backend('threading', n_jobs=2):
        monkeypatch.setattr(sklearn_parallel, hook, remember)
        monkeypatch.setitem(parallel.BACKENDS, 'threading', FinalSubmit)
        model = KernGDWD(kernel='linear', kernel_kws=kws, stopping='fixed', max_iter=8,
                         random_state=3).fit(X, [-1, -1, 1, 1])
        submitted.clear()
        evaluated.clear()
        expected, labels = model.decision_function(Q), model.predict(Q)
        assert submitted == [2] * 4
        assert evaluated == [(True, uses_warning_filters, 6, False)] * 4
        submitted.clear()
        evaluated.clear()
        monkeypatch.setitem(pairwise.KERNEL_PARAMS, 'linear', ())
        _rename_argument(monkeypatch, selected, 2, 'dense_output')
        np.testing.assert_array_equal(model.decision_function(Q), expected)
        np.testing.assert_array_equal(model.predict(Q), labels)
    assert configured == {}
    assert submitted == [2] * 4
    assert evaluated == [(True, uses_warning_filters, 6, False)] * 4


@pytest.fixture
def cooperating_replay():
    with kernel_replay():
        yield


@pytest.mark.parametrize('decline', (False, True), ids=('return_writer', 'configuration_error'))
def test_stock_joblib_executes_the_bare_writer_returned_by_configuration(monkeypatch, threaded_metric_model, decline):
    model, Q, scores, labels, calls = threaded_metric_model
    writer = _replay_bindings(monkeypatch, 'installed')
    _rename_argument(monkeypatch, writer, 2, 'dense_output')
    hook = ('_with_config_and_warning_filters' if hasattr(sklearn_parallel, '_with_config_and_warning_filters')
            else '_with_config')
    configure = getattr(sklearn_parallel, hook)
    selected = []
    error = LookupError('configuration declined the block')

    def select_writer(carrier, *settings):
        original = configure(carrier, *settings).function
        selected.append(original)
        if decline:
            raise error
        return original

    monkeypatch.setattr(sklearn_parallel, hook, select_writer)
    for method, expected in ((model.decision_function, scores), (model.predict, labels)):
        selected.clear()
        calls.clear()
        if decline:
            with pytest.raises(LookupError) as raised:
                method(Q)
            assert raised.value is error
            assert selected == [writer]
            assert calls == []
        else:
            np.testing.assert_array_equal(method(Q), expected)
            assert selected == [writer, writer]
            assert calls == [(2, (('alpha', 1), ('dense_output', False)))] * 2


@pytest.mark.usefixtures('cooperating_replay')
def test_sklearn_configuration_can_select_a_colliding_writer(monkeypatch, threaded_metric_model):
    model, Q, expected, labels, calls = threaded_metric_model
    writer = _replay_bindings(monkeypatch, 'installed')
    _rename_argument(monkeypatch, writer, 2, 'dense_output')
    monkeypatch.setattr(pairwise, writer.__name__, _unexpected_writer)
    hook = ('_with_config_and_warning_filters' if hasattr(sklearn_parallel, '_with_config_and_warning_filters')
            else '_with_config')
    configure = getattr(sklearn_parallel, hook)
    selected = []

    def configure_writer(carrier, *settings):
        result = configure(carrier, *settings)
        selected.append(result.function)
        result.function = writer
        return result

    monkeypatch.setattr(sklearn_parallel, hook, configure_writer)
    np.testing.assert_array_equal(model.decision_function(Q), expected)
    np.testing.assert_array_equal(model.predict(Q), labels)
    assert selected == [_unexpected_writer] * 4
    assert calls == [(2, (('alpha', 1), ('dense_output', False)))] * 4


@pytest.mark.usefixtures('cooperating_replay')
def test_sklearn_configured_writer_can_use_fitted_option_to_choose_sign(monkeypatch, threaded_metric_model):
    model, Q, expected, labels, calls = threaded_metric_model
    writer = _writer()
    original = FunctionType(writer.__code__, writer.__globals__)
    hook = ('_with_config_and_warning_filters' if hasattr(sklearn_parallel, '_with_config_and_warning_filters')
            else '_with_config')
    configure = getattr(sklearn_parallel, hook)
    received = []
    ignore_option = True

    def signed_writer(metric, dest, rows, *arrays, **options):
        received.append(tuple(options.items()))
        sign = 1 if not ignore_option and options.get('dense_output') is False else -1

        def signed_metric(*args, **kwargs):
            return sign * metric(*args, **kwargs)

        return original(signed_metric, dest, rows, *arrays, **options)

    def configure_writer(carrier, *settings):
        result = configure(carrier, *settings)
        assert result.function is writer
        result.function = signed_writer
        return result

    monkeypatch.setattr(sklearn_parallel, hook, configure_writer)
    assert np.any(model.predict(Q) != labels)
    ignore_option = False
    received.clear()
    calls.clear()
    _replay_bindings(monkeypatch, 'installed')
    _rename_argument(monkeypatch, writer, 2, 'dense_output')
    np.testing.assert_array_equal(model.decision_function(Q), expected)
    np.testing.assert_array_equal(model.predict(Q), labels)
    options = (('alpha', 1), ('dense_output', False))
    assert received == [options] * 4
    assert calls == [(2, options)] * 4


@pytest.mark.parametrize('kind', ('user_list', 'reiterable', 'tuple_subclass', 'no_index', 'no_rebuild', 'args_subclass'))
@pytest.mark.usefixtures('cooperating_replay')
def test_stock_sklearn_unpacks_factory_tasks(monkeypatch, threaded_metric_model, kind):
    model, Q, expected, labels, calls = threaded_metric_model
    writer = _replay_bindings(monkeypatch, 'installed')
    _rename_argument(monkeypatch, writer, 2, 'dense_output')
    delayed = pairwise.delayed

    class Reiterable:
        def __init__(self, values):
            self.values = values

        def __iter__(self):
            return iter(self.values)

    class TupleRecord(tuple):
        pass

    class NoIndex(namedtuple('Task', 'function arguments options')):
        def __getitem__(self, index):
            raise AssertionError('the task must be unpacked')

    class NoRebuild(namedtuple('Task', 'function arguments options')):
        @classmethod
        def _make(cls, values):
            raise AssertionError('the task must keep its factory representation')

    def select(writer):
        build = delayed(writer)

        def block(*args, **kwargs):
            task = build(*args, **kwargs)
            if kind == 'args_subclass':
                carrier, args, options = task
                return carrier, TupleRecord(args), options
            if kind == 'no_index':
                return NoIndex(*task)
            if kind == 'no_rebuild':
                return NoRebuild(*task)
            return {'user_list': UserList, 'reiterable': Reiterable, 'tuple_subclass': TupleRecord}[kind](task)

        return block

    monkeypatch.setattr(pairwise, 'delayed', select)
    np.testing.assert_array_equal(model.decision_function(Q), expected)
    np.testing.assert_array_equal(model.predict(Q), labels)
    assert calls == [(2, (('alpha', 1), ('dense_output', False)))] * 4


@pytest.mark.parametrize('change', ('introduce_collision', 'replace_eligible_writer'))
@pytest.mark.usefixtures('cooperating_replay')
def test_scoped_replay_observes_late_worker_writer_changes(monkeypatch, threaded_metric_model, change):
    model, Q, expected, _, calls = threaded_metric_model
    writer = _replay_bindings(monkeypatch, 'installed')
    original = writer.__code__
    _rename_argument(monkeypatch, writer, 2, 'dense_output')
    if change == 'introduce_collision':
        replacement = writer.__code__
        writer.__code__ = original
    else:
        replacement = _unexpected_writer.__code__

    context = sklearn_parallel.config_context

    def worker_context(**settings):
        writer.__code__ = replacement
        return context(**settings)

    monkeypatch.setattr(sklearn_parallel, 'config_context', worker_context)
    if change == 'introduce_collision':
        np.testing.assert_array_equal(model.decision_function(Q), expected)
        assert calls == [(2, (('alpha', 1), ('dense_output', False)))] * 2
    else:
        with pytest.raises(RuntimeError, match='the selected block writer ran'):
            model.decision_function(Q)
        assert not calls


@pytest.mark.parametrize('hook', ('submit', 'pool'))
@pytest.mark.usefixtures('cooperating_replay')
def test_passive_backend_replays_scores_and_labels(monkeypatch, threaded_metric_model, hook):
    model, Q, _, labels, calls = threaded_metric_model
    expected = model.decision_function(Q, prediction_batch_size=3)
    calls.clear()
    model = pickle.loads(pickle.dumps(model))
    writer = _replay_bindings(monkeypatch, 'installed')
    _rename_argument(monkeypatch, writer, 2, 'dense_output')
    batches = []

    def observe(batch):
        assert type(batch) is parallel.BatchedCalls
        batches.append(len(batch))

    class TraceSubmit(ThreadingBackend):
        def submit(self, batch, callback=None):
            observe(batch)
            return super().submit(batch, callback=callback)

    if hook == 'submit':
        monkeypatch.setattr(parallel, 'BACKENDS', parallel.BACKENDS.copy())
        parallel.register_parallel_backend('threading', TraceSubmit)
    else:
        apply = ThreadPool.apply_async

        def trace_pool(pool, wrapped, *args, **kwargs):
            observe(wrapped.func)
            return apply(pool, wrapped, *args, **kwargs)

        monkeypatch.setattr(ThreadPool, 'apply_async', trace_pool)

    np.testing.assert_array_equal(model.decision_function(Q, prediction_batch_size=3), expected)
    np.testing.assert_array_equal(model.predict(Q), labels)
    options = (('alpha', 1), ('dense_output', False))
    assert sorted(calls) == [(1, options)] * 2 + [(2, options)] * 3
    assert sum(batches) == len(calls)


@pytest.mark.usefixtures('cooperating_replay')
def test_replay_metric_receives_edited_block_options(monkeypatch, threaded_metric_model):
    model, Q, expected, _, calls = threaded_metric_model
    writer = _replay_bindings(monkeypatch, 'installed')
    _rename_argument(monkeypatch, writer, 2, 'dense_output')

    class EditOptions(ThreadingBackend):
        def submit(self, batch, callback=None):
            for _, _, options in batch.items:
                options.update(alpha=3, extra=4)
            return super().submit(batch, callback=callback)

    monkeypatch.setattr(parallel, 'BACKENDS', parallel.BACKENDS.copy())
    parallel.register_parallel_backend('threading', EditOptions)
    np.testing.assert_array_equal(model.decision_function(Q), expected)
    assert calls == [(2, (('alpha', 3), ('dense_output', False), ('extra', 4)))] * 2


@pytest.mark.parametrize('collision', (False, True), ids=('no_collision', 'other_key_collides'))
@pytest.mark.usefixtures('cooperating_replay')
def test_submitted_blocks_keep_a_restored_scale_editable(monkeypatch, collision):
    X = np.array([[-3., 1.], [-1., 2.], [2., -1.], [3., 1.]])
    Q = np.array([[-2., .5], [1.5, -1.], [3., 0.], [1., 2.]])
    submitted, evaluated = [], []

    class MultiplyScale(ThreadingBackend):
        def submit(self, batch, callback=None):
            for _, _, options in batch.items:
                submitted.append(options.get('scale'))
                if 'scale' in options:
                    options['scale'] *= 3
            return super().submit(batch, callback=callback)

    def metric(left, right, *, scale=1, dense_output=True):
        evaluated.append((scale, dense_output))
        return scale * (left @ right.T)

    monkeypatch.setitem(parallel.BACKENDS, 'threading', MultiplyScale)
    monkeypatch.setitem(pairwise.kernel_metrics(), 'linear', metric)
    monkeypatch.setitem(pairwise.KERNEL_PARAMS, 'linear', ('scale', 'dense_output'))
    kws = {'filter_params': True, 'scale': 2, 'dense_output': False}
    with parallel_backend('threading', n_jobs=2):
        model = KernGDWD(kernel='linear', kernel_kws=kws, stopping='fixed',
                         max_iter=8, random_state=3).fit(X, [-1, -1, 1, 1])
        assert submitted and submitted == [2] * len(submitted)
        assert evaluated == [(6, False)] * len(submitted)
        expected = model.decision_function(Q)
        labels = model.predict(Q)
        submitted.clear()
        evaluated.clear()

        monkeypatch.setitem(pairwise.KERNEL_PARAMS, 'linear', ())
        if collision:
            _rename_argument(monkeypatch, _writer(), 2, 'dense_output')
        np.testing.assert_array_equal(model.decision_function(Q), expected)
        np.testing.assert_array_equal(model.predict(Q), labels)
    assert submitted == [2] * 4
    assert evaluated == [(6, False)] * 4


@pytest.mark.parametrize('task_iterator', (False, True))
@pytest.mark.usefixtures('cooperating_replay')
def test_replay_tasks_support_fingerprinting_and_a_delegating_executor(monkeypatch, task_iterator):
    X = np.array([[-3., 1.], [-1., 2.], [2., -1.], [3., 1.]])
    Q = np.array([[-2., .5], [1.5, -1.], [3., 0.]])
    monkeypatch.setitem(pairwise.KERNEL_PARAMS, 'linear', ('dense_output',))
    with parallel_backend('threading', n_jobs=2):
        model = KernGDWD(kernel='linear', kernel_kws={'filter_params': True, 'dense_output': False},
                         stopping='fixed', max_iter=8, random_state=3).fit(X, [-1, -1, 1, 1])
        scores = model.decision_function(Q)
        labels = model.predict(Q)
    writer = _replay_bindings(monkeypatch, 'installed', allowed=())
    _rename_argument(monkeypatch, writer, 2, 'dense_output')
    submitted, executed = [], []
    metric_name = pairwise.kernel_metrics()['linear'].__qualname__

    class FingerprintBackend(ThreadingBackend):
        def start_call(self):
            assert WeakMethod(self.parallel._get_outputs)() == self.parallel._get_outputs
            super().start_call()

        def submit(self, batch, callback=None):
            assert pickle.dumps(batch)
            assert all(args[0].__qualname__ == metric_name for _, args, _ in batch.items)
            submitted.append(joblib_hash(batch))
            return super().submit(batch, callback=callback)

    class TracingParallel(pairwise.Parallel):
        def __call__(self, tasks):
            executed.append(self.n_jobs)
            return super().__call__(tasks)

    monkeypatch.setattr(parallel, 'BACKENDS', parallel.BACKENDS.copy())
    parallel.register_parallel_backend('threading', FingerprintBackend)
    monkeypatch.setattr(pairwise, 'Parallel', TracingParallel)
    if task_iterator:
        delayed = pairwise.delayed

        def iterable_task(function):
            build = delayed(function)
            return lambda *args, **options: iter(build(*args, **options))

        monkeypatch.setattr(pairwise, 'delayed', iterable_task)
    with parallel_backend('threading', n_jobs=2):
        np.testing.assert_array_equal(model.decision_function(Q), scores)
        np.testing.assert_array_equal(model.predict(Q), labels)
    assert len(executed) == 2 and len(submitted) == 4


@pytest.mark.parametrize('reject', (False, True))
@pytest.mark.usefixtures('cooperating_replay')
def test_delayed_factory_observes_original_block_before_binding(monkeypatch, threaded_metric_model, reject):
    model, Q, expected, _, calls = threaded_metric_model
    writer = _replay_bindings(monkeypatch, 'installed')
    _rename_argument(monkeypatch, writer, 2, 'dense_output')
    original_metric = pairwise.kernel_metrics()['linear']
    delayed = pairwise.delayed
    seen = []

    def observe(function):
        build = delayed(function)

        def block(metric, *args, **options):
            assert metric is original_metric
            seen.append(tuple(options.items()))
            if reject and 'dense_output' in options:
                raise LookupError('factory declined the block')
            return build(metric, *args, **options)

        return block

    monkeypatch.setattr(pairwise, 'delayed', observe)
    if reject:
        with pytest.raises(LookupError, match='factory declined the block'):
            model.decision_function(Q)
        assert not calls
    else:
        np.testing.assert_array_equal(model.decision_function(Q), expected)
    assert seen == [(('alpha', 1), ('dense_output', False))] * (1 if reject else 2)


@pytest.mark.usefixtures('cooperating_replay')
def test_factory_supplied_writer_receives_its_own_operands(monkeypatch, threaded_metric_model):
    model, Q, _, _, calls = threaded_metric_model
    writer = _replay_bindings(monkeypatch, 'installed')
    _rename_argument(monkeypatch, writer, 2, 'dense_output')
    delayed = pairwise.delayed

    def substitute(*args, **options):
        assert args[0] is pairwise.kernel_metrics()['linear']
        assert tuple(options.items()) == (('alpha', 1), ('dense_output', False))
        raise LookupError('application writer received its block')

    monkeypatch.setattr(pairwise, 'delayed', lambda selected: delayed(substitute))
    with pytest.raises(LookupError, match='application writer received its block'):
        model.decision_function(Q)
    assert not calls


@pytest.mark.parametrize('drift, collision', ((False, False), (True, False), (True, True)))
@pytest.mark.usefixtures('cooperating_replay')
def test_tracing_executor_keeps_named_task_fields(monkeypatch, threaded_metric_model, drift, collision):
    model, Q, expected, labels, calls = threaded_metric_model
    writer = _replay_bindings(monkeypatch, 'installed', allowed=('alpha',) if drift else ('alpha', 'dense_output'))
    if collision:
        _rename_argument(monkeypatch, writer, 2, 'dense_output')
    Task = namedtuple('Task', ('worker', 'arguments', 'options'))
    delayed = pairwise.delayed
    records = []
    observed = []

    def record(function):
        build = delayed(function)

        def block(*args, **options):
            item = Task(*build(*args, **options))
            records.append(item)
            return item
        return block

    class TraceRecords(pairwise.Parallel):
        def __call__(self, tasks):
            def observe():
                for task in tasks:
                    if not drift:
                        assert type(task) is Task
                    assert task.worker.function is writer
                    assert task.arguments is task[1] and task.options is task[2]
                    observed.append(task)
                    yield task
            return super().__call__(observe())

    monkeypatch.setattr(pairwise, 'delayed', record)
    monkeypatch.setattr(pairwise, 'Parallel', TraceRecords)
    np.testing.assert_array_equal(model.decision_function(Q), expected)
    np.testing.assert_array_equal(model.predict(Q), labels)
    assert len(records) == len(observed) == len(calls) == 4
    if not drift:
        assert all(a is b for a, b in zip(records, observed))


@pytest.mark.parametrize('mapping', (OrderedDict, UserDict, MappingProxyType,
                                    pytest.param(lambda values: defaultdict(int, values), id='defaultdict')))
@pytest.mark.parametrize('scoped', (False, True))
def test_replay_uses_block_keyword_mapping(monkeypatch, threaded_metric_model, mapping, scoped):
    model, Q, scores, labels, calls = threaded_metric_model
    writer = _replay_bindings(monkeypatch, 'installed')
    _rename_argument(monkeypatch, writer, 2, 'dense_output')
    delayed = pairwise.delayed

    def wrap(function):
        build = delayed(function)

        def block(*args, **options):
            carrier, args, options = build(*args, **options)
            return carrier, args, mapping(options)
        return block

    monkeypatch.setattr(pairwise, 'delayed', wrap)
    with kernel_replay(enabled=scoped):
        np.testing.assert_array_equal(model.decision_function(Q), scores)
        np.testing.assert_array_equal(model.predict(Q), labels)
    assert calls == [(2, (('alpha', 1), ('dense_output', False)))] * 4


@pytest.mark.usefixtures('cooperating_replay')
def test_worker_can_switch_between_restored_positional_names(monkeypatch, threaded_metric_model):
    model, Q, expected, _, calls = threaded_metric_model
    writer = _replay_bindings(monkeypatch, 'installed', allowed=())
    _rename_argument(monkeypatch, writer, 2, 'dense_output')
    code = writer.__code__
    names = list(code.co_varnames)
    names[2] = 'alpha'
    replacement = code.replace(co_varnames=tuple(names))
    context = sklearn_parallel.config_context

    def worker_context(**settings):
        writer.__code__ = replacement
        return context(**settings)

    monkeypatch.setattr(sklearn_parallel, 'config_context', worker_context)
    np.testing.assert_array_equal(model.decision_function(Q), expected)
    assert calls == [(2, (('alpha', 1), ('dense_output', False)))] * 2


@pytest.mark.parametrize('delegate', ('super', 'helper'))
@pytest.mark.parametrize('actual_jobs', (1, 2))
@pytest.mark.usefixtures('cooperating_replay')
def test_delegating_executor_uses_configured_writer(monkeypatch, threaded_metric_model, delegate, actual_jobs):
    model, Q, expected, labels, calls = threaded_metric_model
    writer = _replay_bindings(monkeypatch, 'installed')
    selected = FunctionType(writer.__code__, writer.__globals__)
    _rename_argument(monkeypatch, selected, 2, 'dense_output')
    hook = ('_with_config_and_warning_filters' if hasattr(sklearn_parallel, '_with_config_and_warning_filters')
            else '_with_config')
    configure = getattr(sklearn_parallel, hook)

    def configure_copy(carrier, *settings):
        configured = copy(configure(carrier, *settings))
        configured.function = selected
        return configured

    monkeypatch.setitem(globals(), '_executor_traces', 0)

    def recorded_calls():
        return _executor_traces

    base_call = pairwise.Parallel.__call__

    def through_helper(executor, tasks):
        return base_call(executor, tasks)

    class TraceParallel(pairwise.Parallel):
        def __call__(self, tasks):
            global _executor_traces
            _executor_traces += 1
            assert recorded_calls() == _executor_traces
            assert WeakMethod(self._effective_n_jobs)() == self._effective_n_jobs
            self.pre_dispatch = 1
            if delegate == 'helper':
                return through_helper(self, tasks)
            return super().__call__(tasks)

    monkeypatch.setattr(sklearn_parallel, hook, configure_copy)
    monkeypatch.setattr(pairwise, 'Parallel', TraceParallel)
    if actual_jobs == 1:
        class OneJob(ThreadingBackend):
            def configure(self, *args, **kwargs):
                assert super().configure(*args, **kwargs) == 2
                return 1

        monkeypatch.setattr(parallel, 'BACKENDS', parallel.BACKENDS.copy())
        parallel.register_parallel_backend('threading', OneJob)
    np.testing.assert_array_equal(model.decision_function(Q), expected)
    np.testing.assert_array_equal(model.predict(Q), labels)
    assert calls == [(2, (('alpha', 1), ('dense_output', False)))] * 4
    assert recorded_calls() == 2


@pytest.mark.parametrize('direct', (False, True))
@pytest.mark.usefixtures('cooperating_replay')
def test_executor_can_choose_how_to_run_each_call(monkeypatch, threaded_metric_model, direct):
    model, Q, expected, _, calls = threaded_metric_model
    writer = _replay_bindings(monkeypatch, 'installed')
    _rename_argument(monkeypatch, writer, 2, 'dense_output')

    class SelectExecution(pairwise.Parallel):
        def __call__(self, tasks):
            if direct:
                return [operation(*args, **options) for operation, args, options in tasks]
            return super().__call__(tasks)

    monkeypatch.setattr(pairwise, 'Parallel', SelectExecution)
    np.testing.assert_array_equal(model.decision_function(Q), expected)
    assert calls == [(2, (('alpha', 1), ('dense_output', False)))] * 2


@pytest.mark.usefixtures('cooperating_replay')
def test_tracing_executor_can_be_reused_after_configuration_error(monkeypatch, threaded_metric_model):
    model, Q, expected, _, _ = threaded_metric_model
    writer = _replay_bindings(monkeypatch, 'installed')
    _rename_argument(monkeypatch, writer, 2, 'dense_output')
    base_call = pairwise.Parallel.__call__

    class TracingParallel(pairwise.Parallel):
        def __call__(self, tasks):
            return base_call(self, tasks)

    executor = TracingParallel(backend='threading', n_jobs=2, pre_dispatch=1)
    methods = ('_initialize_backend', '_effective_n_jobs', '_get_outputs', '_get_sequential_output')
    original = {name: getattr(executor, name) for name in methods}
    monkeypatch.setattr(pairwise, 'Parallel', lambda *args, **options: executor)
    hook = ('_with_config_and_warning_filters' if hasattr(sklearn_parallel, '_with_config_and_warning_filters')
            else '_with_config')

    def reject(*_):
        raise LookupError('declined during configuration')

    with monkeypatch.context() as change:
        change.setattr(sklearn_parallel, hook, reject)
        with pytest.raises(LookupError, match='declined during configuration'):
            model.decision_function(Q)
    for name, method in original.items():
        assert getattr(executor, name) == method
        assert name not in vars(executor)
    np.testing.assert_array_equal(model.decision_function(Q), expected)
    assert all(name not in vars(executor) for name in methods)


@pytest.mark.parametrize('mode', ('scope', 'handoff'))
def test_replay_leaves_unchanged_calls_in_their_configured_carriers(monkeypatch, threaded_metric_model, mode):
    model, Q, scores, labels, calls = threaded_metric_model
    name = ('_with_config_and_warning_filters' if hasattr(sklearn_parallel, '_with_config_and_warning_filters')
            else '_with_config')
    configure = getattr(sklearn_parallel, name)
    configured, observed = {}, []

    def record(carrier, *settings):
        task = configure(carrier, *settings)
        configured[task] = task.function
        return task

    class Observe(ThreadingBackend):
        def submit(self, batch, callback=None):
            for task, _, _ in batch.items:
                observed.append(configured.pop(task))
            if mode == 'handoff':
                assert prepare_kernel_replay(batch, executor=self.parallel) is batch
            return super().submit(batch, callback=callback)

    monkeypatch.setattr(sklearn_parallel, name, record)
    monkeypatch.setitem(parallel.BACKENDS, 'threading', Observe)
    with kernel_replay(enabled=mode == 'scope'):
        np.testing.assert_array_equal(model.decision_function(Q), scores)
        np.testing.assert_array_equal(model.predict(Q), labels)
    assert configured == {}
    assert observed == [_writer()] * 4
    assert calls == [(2, (('alpha', 1), ('dense_output', False)))] * 4


@pytest.mark.parametrize('mode', ('scope', 'handoff'))
@pytest.mark.parametrize('error', ('submit', 'writer', 'metric', 'forwarded_collision'))
def test_replay_propagates_a_genuine_error_once(monkeypatch, threaded_metric_model, mode, error):
    model, Q, _, _, calls = threaded_metric_model
    writer = _replay_bindings(monkeypatch, 'installed')
    _rename_argument(monkeypatch, writer, 2, 'dense_output')
    events = []

    def failing_writer(*args, **kwargs):
        events.append('writer')
        raise RuntimeError('writer declined the block')

    def failing_metric(*args, **kwargs):
        events.append('metric')
        raise TypeError("metric got multiple values for argument 'dense_output'")

    class CheckSubmission(ThreadingBackend):
        def configure(self, *args, **kwargs):
            jobs = super().configure(*args, **kwargs)
            self.parallel.pre_dispatch = 1
            return jobs

        def submit(self, batch, callback=None):
            events.append('submit')
            if error == 'submit':
                raise LookupError('submission declined the block')
            if error == 'writer':
                for task, _, _ in batch.items:
                    task.function = failing_writer
            if mode == 'handoff':
                batch = prepare_kernel_replay(batch, executor=self.parallel)
            return super().submit(batch, callback=callback)

    if error == 'forwarded_collision':
        _rename_argument(monkeypatch, writer, 1, 'alpha')
    elif error == 'metric':
        monkeypatch.setitem(pairwise.kernel_metrics(), 'linear', failing_metric)
    monkeypatch.setitem(parallel.BACKENDS, 'threading', CheckSubmission)
    errors = {'submit': (LookupError, 'submission declined the block'),
              'writer': (RuntimeError, 'writer declined the block'),
              'metric': (TypeError, "metric got multiple values for argument 'dense_output'"),
              'forwarded_collision': (TypeError, "multiple values for argument 'alpha'")}
    exception, message = errors[error]
    with kernel_replay(enabled=mode == 'scope'), pytest.raises(exception, match=message):
        model.decision_function(Q)
    assert events == (['submit', error] if error in ('metric', 'writer') else ['submit'])
    assert calls == []


@pytest.mark.parametrize('unrelated_collides', (False, True), ids=('success', 'native_error'))
def test_handoff_leaves_unrelated_joblib_work_native(monkeypatch, threaded_metric_model, unrelated_collides):
    model, Q, scores, _, calls = threaded_metric_model
    writer = _replay_bindings(monkeypatch, 'installed')
    _rename_argument(monkeypatch, writer, 2, 'dense_output')
    other_calls, submissions = [], []

    def other_metric(left, right, **options):
        other_calls.append(tuple(options.items()))
        return left @ right.T

    # Use the very same writer and sklearn carrier type for unrelated work.
    # Only the estimator's own blocks have the fitted keyword metadata.
    other_output = np.zeros((1, 1))
    X = np.array([[3.]])
    opts = {'dense_output': False} if unrelated_collides else {'alpha': 7}
    other = sklearn_parallel.delayed(writer)(other_metric, other_output, slice(None), X, X, **opts)
    other[0].config = get_config()
    if hasattr(sklearn_parallel, '_with_config_and_warning_filters'):
        other[0].warning_filters = list(warnings.filters)
    foreign_batch = parallel.BatchedCalls([other], (ThreadingBackend(), 1))

    class MixedSubmission(ThreadingBackend):
        def configure(self, *args, **kwargs):
            jobs = super().configure(*args, **kwargs)
            self.parallel.pre_dispatch = 1
            return jobs

        def submit(self, batch, callback=None):
            assert prepare_kernel_replay(foreign_batch, executor=self.parallel) is foreign_batch
            submissions.append(len(batch))
            mixed = parallel.BatchedCalls([*batch.items, other], (batch._backend, batch._n_jobs))
            prepared = prepare_kernel_replay(mixed, executor=self.parallel)

            def run():
                # Joblib's tracker expects only the results of the original batch.
                return prepared()[:-1]

            return super().submit(run, callback=callback)

    monkeypatch.setitem(parallel.BACKENDS, 'threading', MixedSubmission)
    assert prepare_kernel_replay(foreign_batch, executor=None) is foreign_batch
    if unrelated_collides:
        with pytest.raises(TypeError, match="multiple values for argument 'dense_output'"):
            model.decision_function(Q)
        assert submissions == [1]
        assert other_calls == []
        assert other_output[0, 0] == 0
    else:
        np.testing.assert_array_equal(model.decision_function(Q), scores)
        assert submissions == [1, 1]
        assert other_calls == [(('alpha', 7),)] * 2
        assert other_output[0, 0] == 9
    assert calls == [(2, (('alpha', 1), ('dense_output', False)))] * len(submissions)
    assert prepare_kernel_replay(foreign_batch, executor=None) is foreign_batch


def test_handoff_after_delegating_parallel_copies_configured_tasks(monkeypatch, threaded_metric_model):
    model, Q, scores, labels, calls = threaded_metric_model
    writer = _replay_bindings(monkeypatch, 'installed')
    selected = FunctionType(writer.__code__, writer.__globals__)
    _rename_argument(monkeypatch, selected, 2, 'dense_output')
    name = ('_with_config_and_warning_filters' if hasattr(sklearn_parallel, '_with_config_and_warning_filters')
            else '_with_config')
    configure = getattr(sklearn_parallel, name)
    configured, submissions, traces = {}, [], []

    def configure_copy(carrier, *settings):
        configured_copy = copy(configure(carrier, *settings))
        configured[configured_copy] = configured_copy.function
        configured_copy.function = _unexpected_writer
        return configured_copy

    class TracingParallel(pairwise.Parallel):
        def __call__(self, tasks):
            traces.append(self.n_jobs)
            self.sources = {}
            def originals():
                for record, source in kernel_replay_sources(tasks, executor=self):
                    _, args, options = record
                    self.sources[id(args), id(options)] = source
                    yield record
            return super().__call__(originals())

    class FinalSubmit(ThreadingBackend):
        def submit(self, batch, callback=None):
            for task, _, _ in batch.items:
                assert configured.pop(task) is writer
                assert task.function is _unexpected_writer
                task.function = selected
            submissions.append(len(batch))
            # This executor replaced the registered callable before submission.
            assert prepare_kernel_replay(batch, executor=self.parallel) is batch
            sources = [self.parallel.sources[id(args), id(options)] for _, args, options in batch.items]
            prepared = prepare_kernel_replay(batch, executor=self.parallel, original_tasks=sources)
            return super().submit(prepared, callback=callback)

    monkeypatch.setattr(sklearn_parallel, name, configure_copy)
    monkeypatch.setattr(pairwise, 'Parallel', TracingParallel)
    monkeypatch.setitem(parallel.BACKENDS, 'threading', FinalSubmit)
    np.testing.assert_array_equal(model.decision_function(Q), scores)
    np.testing.assert_array_equal(model.predict(Q), labels)
    assert configured == {}
    assert len(traces) == 2
    assert submissions == [1] * 4
    assert calls == [(2, (('alpha', 1), ('dense_output', False)))] * 4


@pytest.mark.parametrize('kind', ('tuple', 'list', 'one_shot'))
def test_backend_alone_can_hand_off_the_original_positional_operands(monkeypatch, threaded_metric_model, kind):
    model, Q, scores, labels, calls = threaded_metric_model
    writer = _replay_bindings(monkeypatch, 'installed')
    _rename_argument(monkeypatch, writer, 2, 'dense_output')
    delayed = pairwise.delayed
    hook = ('_with_config_and_warning_filters' if hasattr(sklearn_parallel, '_with_config_and_warning_filters')
            else '_with_config')
    configure = getattr(sklearn_parallel, hook)
    registered, inspected, unpacked = {}, [], []

    class OneShotArgs:
        __slots__ = ('values',)

        def __init__(self, values):
            self.values = values

        def __iter__(self):
            assert self.values is not None
            values, self.values = self.values, None
            unpacked.append(self)
            return iter(values)

    def make_record(function):
        build = delayed(function)

        def make(*args, **options):
            carrier, positional, keywords = build(*args, **options)
            if kind == 'list':
                positional = list(positional)
            elif kind == 'one_shot':
                positional = OneShotArgs(positional)
            return carrier, positional, keywords

        return make

    def remember(*args, **settings):
        carrier = configure(*args, **settings)
        registered[carrier] = carrier.function
        return carrier

    class Submit(ThreadingBackend):
        def submit(self, batch, callback=None):
            originals = list(batch.items)
            for carrier, _, _ in originals:
                assert registered.pop(carrier) is writer
                inspected.append(carrier)
            if kind == 'one_shot':
                sources = [carrier for carrier, _, _ in originals]
            else:
                assert prepare_kernel_replay(batch, executor=self.parallel) is not batch
                sources = originals
            prepared = prepare_kernel_replay(batch, executor=self.parallel, original_tasks=sources)
            assert prepared is not batch
            if kind == 'one_shot':
                assert all(args.values is not None for _, args, _ in originals)
            return super().submit(prepared, callback=callback)

    monkeypatch.setattr(pairwise, 'delayed', make_record)
    monkeypatch.setattr(sklearn_parallel, hook, remember)
    monkeypatch.setitem(parallel.BACKENDS, 'threading', Submit)
    np.testing.assert_array_equal(model.decision_function(Q), scores)
    np.testing.assert_array_equal(model.predict(Q), labels)
    assert not registered and len(set(inspected)) == 4
    assert len(unpacked) == (4 if kind == 'one_shot' else 0)
    assert calls == [(2, (('alpha', 1), ('dense_output', False)))] * 4


@pytest.mark.parametrize('composed', (False, 'dictionary', 'slot', 'traced_slot'),
                         ids=('direct', 'composed', 'slotted_owner', 'traced_slotted_owner'))
def test_backend_captures_sources_for_nonweak_configured_tasks(monkeypatch, threaded_metric_model, composed):
    model, Q, scores, labels, calls = threaded_metric_model
    writer = _replay_bindings(monkeypatch, 'installed')
    _rename_argument(monkeypatch, writer, 2, 'dense_output')
    delayed = pairwise.delayed
    hook = ('_with_config_and_warning_filters' if hasattr(sklearn_parallel, '_with_config_and_warning_filters')
            else '_with_config')
    configure = getattr(sklearn_parallel, hook)
    registered, inspected, unpacked = {}, [], []

    class OneShotArgs:
        __slots__ = ('values',)

        def __init__(self, values):
            self.values = values

        def __iter__(self):
            assert self.values is not None
            values, self.values = self.values, None
            unpacked.append(self)
            return iter(values)

    class ConfiguredTask:
        __slots__ = ('inner',)

        def __init__(self, inner):
            self.inner = inner

        def __call__(self, *args, **options):
            return self.inner(*args, **options)

    def build_record(function):
        build = delayed(function)

        def make(*args, **options):
            carrier, args, options = build(*args, **options)
            return carrier, OneShotArgs(args), options

        return make

    def remember(*args, **settings):
        carrier = ConfiguredTask(configure(*args, **settings))
        registered[carrier] = carrier.inner.function
        return carrier

    original_parallel = pairwise.Parallel

    class SlottedOwner(original_parallel, metaclass=_TraceMeta if composed == 'traced_slot' else type):
        __slots__ = ('replay_owner',)

    class ComposingExecutor:
        def __init__(self, *args, **options):
            inner = SlottedOwner if composed in ('slot', 'traced_slot') else original_parallel
            self.inner = inner(*args, **options)
            self.inner.replay_owner = self

        def __call__(self, tasks):
            return self.inner(tasks)

    class Submit(ThreadingBackend):
        def submit(self, batch, callback=None):
            owner = self.parallel.replay_owner if composed else self.parallel
            unrelated = (batch.items[0][0], (), {})
            foreign = parallel.BatchedCalls([unrelated], (batch._backend, batch._n_jobs))
            for actual, wrong_owner in ((batch, object()), (foreign, owner)):
                rejected = list(kernel_replay_sources(actual, executor=wrong_owner))
                assert len(rejected) == len(actual.items)
                assert all(record is item and source is None
                           for (record, source), item in zip(rejected, actual.items))

            observed = list(kernel_replay_sources(batch, executor=owner))
            assert len(observed) == len(batch.items)
            replacements, sources = [], []
            for (record, source), original in zip(reversed(observed), reversed(batch.items)):
                assert record is original and source is not None
                carrier, positional, options = record
                assert registered.pop(carrier) is writer
                assert positional.values is not None
                inspected.append(carrier)
                replacements.append((copy(carrier.inner), tuple(positional), dict(options)))
                sources.append(source)
            batch.items[:] = replacements
            assert prepare_kernel_replay(batch, executor=owner, original_tasks=[None] * len(sources)) is batch
            prepared = prepare_kernel_replay(batch, executor=owner, original_tasks=sources)
            assert prepared is not batch
            return super().submit(prepared, callback=callback)

    monkeypatch.setattr(pairwise, 'delayed', build_record)
    monkeypatch.setattr(sklearn_parallel, hook, remember)
    monkeypatch.setitem(parallel.BACKENDS, 'threading', Submit)
    if composed:
        monkeypatch.setattr(pairwise, 'Parallel', ComposingExecutor)
    np.testing.assert_array_equal(model.decision_function(Q), scores)
    np.testing.assert_array_equal(model.predict(Q), labels)
    assert not registered and len(set(inspected)) == len(set(unpacked)) == 4
    assert calls == [(2, (('alpha', 1), ('dense_output', False)))] * 4


@pytest.mark.parametrize('kind', ('one_shot', 'inherited_tuple'))
def test_stock_joblib_unpacks_original_positional_arguments_once(monkeypatch, threaded_metric_model, kind):
    model, Q, scores, labels, calls = threaded_metric_model
    writer = _replay_bindings(monkeypatch, 'installed')
    _rename_argument(monkeypatch, writer, 2, 'dense_output')
    delayed = pairwise.delayed
    unpacked = []

    class OneShotArgs:
        __slots__ = ('values',)

        def __init__(self, values):
            self.values = values

        def __iter__(self):
            assert self.values is not None
            values, self.values = self.values, None
            unpacked.append(self)
            return iter(values)

    class InheritedTuple(tuple):
        # Star expansion uses the native tuple iterator and requests a length hint.
        def __len__(self):
            unpacked.append(self)
            return tuple.__len__(self)

    arguments = OneShotArgs if kind == 'one_shot' else InheritedTuple

    def build_record(function):
        build = delayed(function)

        def make(*args, **options):
            carrier, positional, keywords = build(*args, **options)
            return carrier, arguments(positional), keywords

        return make

    monkeypatch.setattr(pairwise, 'delayed', build_record)
    for method, expected in ((model.decision_function, scores), (model.predict, labels)):
        calls.clear()
        unpacked.clear()
        np.testing.assert_array_equal(method(Q), expected)
        assert len(unpacked) == 2 and unpacked[0] is not unpacked[1]
        assert calls == [(2, (('alpha', 1), ('dense_output', False)))] * 2


def test_backend_sources_expire_when_submit_returns(monkeypatch, threaded_metric_model):
    model, Q, scores, labels, calls = threaded_metric_model
    writer = _replay_bindings(monkeypatch, 'installed')
    _rename_argument(monkeypatch, writer, 2, 'dense_output')
    pending, observed = {}, []
    register_job = parallel.BatchCompletionCallBack.register_job

    class Submit(ThreadingBackend):
        def submit(self, batch, callback=None):
            pending[callback] = batch, kernel_replay_sources(batch, executor=self.parallel)
            current = list(kernel_replay_sources(batch, executor=self.parallel))
            sources = [source for _, source in current]
            assert all(source is not None for source in sources)
            prepared = prepare_kernel_replay(batch, executor=self.parallel, original_tasks=sources)
            return super().submit(prepared, callback=callback)

    def after_submit(tracker, job):
        batch, saved = pending.pop(tracker)
        # Joblib's _dispatch is still active while its tracker registers the
        # returned job. Neither a saved iterator nor a new query can mint tokens.
        for entries in (saved, kernel_replay_sources(batch, executor=tracker.parallel)):
            pairs = list(entries)
            assert len(pairs) == len(batch.items)
            assert all(task is original and source is None
                       for (task, source), original in zip(pairs, batch.items))
        observed.append(len(batch.items))
        return register_job(tracker, job)

    monkeypatch.setitem(parallel.BACKENDS, 'threading', Submit)
    monkeypatch.setattr(parallel.BatchCompletionCallBack, 'register_job', after_submit)
    np.testing.assert_array_equal(model.decision_function(Q), scores)
    np.testing.assert_array_equal(model.predict(Q), labels)
    assert not pending and sum(observed) == len(calls) == 4


@pytest.mark.parametrize('edit', ('argument_sequence', 'destination_view', 'options', 'both_containers'))
def test_handoff_applies_the_original_task_to_replaced_operands(monkeypatch, threaded_metric_model, edit):
    model, Q, scores, _, calls = threaded_metric_model
    writer = _replay_bindings(monkeypatch, 'installed')
    _rename_argument(monkeypatch, writer, 2, 'dense_output')
    observed = []

    def recording_metric(*args, **options):
        observed.append(options['alpha'])
        return pairwise.kernel_metrics()['linear'](*args, **options)

    class EditOperand(ThreadingBackend):
        def submit(self, batch, callback=None):
            originals = tuple(batch.items)
            for index, (task, args, options) in enumerate(batch.items):
                if edit in ('destination_view', 'both_containers'):
                    args = (recording_metric, args[1].view(), *args[2:])
                elif edit == 'argument_sequence':
                    args = UserList(args)
                    args[0] = recording_metric
                if edit in ('options', 'both_containers'):
                    options = dict(options, alpha=9)
                batch.items[index] = task, args, options
            assert prepare_kernel_replay(batch, executor=self.parallel) is batch
            prepared = prepare_kernel_replay(batch, executor=self.parallel, original_tasks=originals)
            return super().submit(prepared, callback=callback)

    monkeypatch.setitem(parallel.BACKENDS, 'threading', EditOperand)
    np.testing.assert_array_equal(model.decision_function(Q), scores)
    expected_alpha = 9 if edit in ('options', 'both_containers') else 1
    assert calls == [(2, (('alpha', expected_alpha), ('dense_output', False)))] * 2
    assert observed == ([] if edit == 'options' else [expected_alpha] * 2)


@pytest.mark.parametrize('reuse_options', (False, True), ids=('fresh_options', 'shared_options'))
def test_handoff_keeps_foreign_operands_native_when_reusing_a_carrier(monkeypatch, threaded_metric_model, reuse_options):
    model, Q, scores, _, calls = threaded_metric_model
    writer = _replay_bindings(monkeypatch, 'installed')
    _rename_argument(monkeypatch, writer, 2, 'dense_output')
    submitted, foreign_calls = [], []

    def foreign_metric(*arrays, **options):
        foreign_calls.append(options)
        return arrays[0] @ arrays[1].T

    class ReuseTask(ThreadingBackend):
        def configure(self, *args, **options):
            jobs = super().configure(*args, **options)
            self.parallel.pre_dispatch = 1
            return jobs

        def submit(self, batch, callback=None):
            prepared = prepare_kernel_replay(batch, executor=self.parallel)
            if submitted:
                task, args, options = submitted[0]
                foreign = (task, (foreign_metric, *args[1:]), options if reuse_options else dict(options))
                foreign_batch = parallel.BatchedCalls([foreign], (batch._backend, batch._n_jobs))
                foreign_prepared = prepare_kernel_replay(foreign_batch, executor=self.parallel)

                def run():
                    assert len(calls) == 1
                    assert foreign_prepared is foreign_batch
                    with pytest.raises(TypeError, match="multiple values for argument 'dense_output'"):
                        foreign_prepared()
                    return prepared()
            else:
                run = prepared
            submitted.extend(batch.items)
            return super().submit(run, callback=callback)

    monkeypatch.setitem(parallel.BACKENDS, 'threading', ReuseTask)
    np.testing.assert_array_equal(model.decision_function(Q), scores)
    assert len(submitted) == 2
    assert foreign_calls == []
    assert calls == [(2, (('alpha', 1), ('dense_output', False)))] * 2


def test_scoped_custom_executor_keeps_namedtuple_instance_metadata(monkeypatch, threaded_metric_model):
    model, Q, scores, _, calls = threaded_metric_model
    writer = _replay_bindings(monkeypatch, 'installed')
    _rename_argument(monkeypatch, writer, 2, 'dense_output')
    delayed = pairwise.delayed
    recorded, observed = [], []

    class TracedTask(namedtuple('Task', 'worker arguments options')):
        pass

    def traced_delayed(function):
        build = delayed(function)

        def block(*args, **options):
            task = TracedTask(*build(*args, **options))
            task.trace_id = object()
            recorded.append(task.trace_id)
            return task

        return block

    class TraceRecords(pairwise.Parallel):
        def __call__(self, tasks):
            def inspect():
                for task in tasks:
                    observed.append(task.trace_id)
                    yield task
            return super().__call__(inspect())

    monkeypatch.setattr(pairwise, 'Parallel', TraceRecords)
    monkeypatch.setattr(pairwise, 'delayed', traced_delayed)
    with kernel_replay():
        np.testing.assert_array_equal(model.decision_function(Q), scores)
    assert recorded == observed and len(observed) == 2
    assert calls == [(2, (('alpha', 1), ('dense_output', False)))] * 2


def test_handoff_checks_each_original_task_at_its_batch_position(monkeypatch, threaded_metric_model):
    model, Q, scores, _, calls = threaded_metric_model
    writer = _replay_bindings(monkeypatch, 'installed')
    _rename_argument(monkeypatch, writer, 2, 'dense_output')

    class CheckSources(ThreadingBackend):
        def submit(self, batch, callback=None):
            originals = tuple(batch.items)
            assert prepare_kernel_replay(batch, executor=self.parallel, original_tasks=None) is not batch
            for wrong_count in (originals[:-1], (*originals, originals[0])):
                with pytest.raises(ValueError):
                    prepare_kernel_replay(batch, executor=self.parallel, original_tasks=wrong_count)
            with pytest.raises(TypeError):
                prepare_kernel_replay(batch, executor=self.parallel, original_tasks=1)
            assert prepare_kernel_replay(batch, executor=self.parallel, original_tasks=[None] * len(batch)) is batch
            wrong_sources = [(task, tuple(list(args)), options) for task, args, options in originals]
            assert prepare_kernel_replay(batch, executor=self.parallel, original_tasks=wrong_sources) is batch

            # Run each genuine item once. The extra copy has an explicit None
            # source, so calling its writer still raises the native binding error.
            mixed = parallel.BatchedCalls([*originals, originals[-1]], (batch._backend, batch._n_jobs))
            prepared = prepare_kernel_replay(mixed, executor=self.parallel, original_tasks=iter((*originals, None)))

            def run():
                with pytest.raises(TypeError, match="multiple values for argument 'dense_output'"):
                    prepared()
                return [None] * len(batch)

            return super().submit(run, callback=callback)

    monkeypatch.setitem(parallel.BACKENDS, 'threading', CheckSources)
    np.testing.assert_array_equal(model.decision_function(Q), scores)
    assert calls == [(2, (('alpha', 1), ('dense_output', False)))] * 2


@pytest.mark.parametrize('first_fails', (False, True), ids=('after_success', 'after_exception'))
def test_handoff_expires_original_tasks_at_prediction_exit(monkeypatch, threaded_metric_model, first_fails):
    model, Q, scores, _, calls = threaded_metric_model
    writer = _replay_bindings(monkeypatch, 'installed')
    _rename_argument(monkeypatch, writer, 2, 'dense_output')
    retained = []
    next_prediction = False

    class RetainSources(ThreadingBackend):
        def submit(self, batch, callback=None):
            originals = tuple(batch.items)
            if not retained:
                retained.append((batch, originals, self.parallel))
            if next_prediction:
                old_batch, old_sources, old_executor = retained[0]
                assert prepare_kernel_replay(old_batch, executor=old_executor, original_tasks=old_sources) is old_batch
                assert prepare_kernel_replay(batch, executor=self.parallel, original_tasks=old_sources) is batch
            elif first_fails:
                raise LookupError('backend declined this prediction')
            prepared = prepare_kernel_replay(batch, executor=self.parallel, original_tasks=originals)
            return super().submit(prepared, callback=callback)

    monkeypatch.setitem(parallel.BACKENDS, 'threading', RetainSources)
    if first_fails:
        with pytest.raises(LookupError, match='backend declined this prediction'):
            model.decision_function(Q)
        assert calls == []
    else:
        np.testing.assert_array_equal(model.decision_function(Q), scores)
        assert calls == [(2, (('alpha', 1), ('dense_output', False)))] * 2
    old_batch, old_sources, old_executor = retained[0]
    assert prepare_kernel_replay(old_batch, executor=old_executor, original_tasks=old_sources) is old_batch
    next_prediction = True
    calls.clear()
    np.testing.assert_array_equal(model.decision_function(Q), scores)
    assert calls == [(2, (('alpha', 1), ('dense_output', False)))] * 2


@pytest.mark.parametrize('mode', ('scope', 'handoff'))
@pytest.mark.parametrize('key_kind', ('enum', 'numpy'))
@pytest.mark.parametrize('collision', ('dense_output', 'audit_scale'))
def test_replay_preserves_a_backend_string_keyword(monkeypatch, threaded_metric_model, mode, key_kind, collision):
    model, Q, scores, labels, calls = threaded_metric_model

    class Option(StrEnum):
        AUDIT = 'audit_scale'

    audit = Option.AUDIT if key_kind == 'enum' else np.str_('audit_scale')

    class EditOptions(ThreadingBackend):
        def submit(self, batch, callback=None):
            for _, _, options in batch.items:
                options[audit] = 2
            if mode == 'handoff':
                batch = prepare_kernel_replay(batch, executor=self.parallel)
            return super().submit(batch, callback=callback)

    monkeypatch.setitem(parallel.BACKENDS, 'threading', EditOptions)
    writer = _replay_bindings(monkeypatch, 'installed')
    _rename_argument(monkeypatch, writer, 2, collision)
    with kernel_replay(enabled=mode == 'scope'):
        if collision == 'audit_scale':
            for method in (model.decision_function, model.predict):
                with pytest.raises(TypeError, match="multiple values for argument 'audit_scale'"):
                    method(Q)
            assert calls == []
            return
        np.testing.assert_array_equal(model.decision_function(Q), scores)
        np.testing.assert_array_equal(model.predict(Q), labels)
    assert len(calls) == 4
    for _, options in calls:
        assert options == (('alpha', 1), ('dense_output', False), (audit, 2))
        assert options[-1][0] is audit


@pytest.mark.parametrize('record', (tuple, UserList, iter), ids=('tuple', 'sequence', 'iterator'))
def test_handoff_after_configuration_selects_a_bare_writer(monkeypatch, threaded_metric_model, record):
    model, Q, scores, labels, calls = threaded_metric_model
    writer = _replay_bindings(monkeypatch, 'installed')
    _rename_argument(monkeypatch, writer, 2, 'dense_output')
    name = ('_with_config_and_warning_filters' if hasattr(sklearn_parallel, '_with_config_and_warning_filters')
            else '_with_config')

    class Delegate(pairwise.Parallel):
        def __call__(self, tasks):
            return super().__call__(tasks)

    class EditBatch(ThreadingBackend):
        def submit(self, batch, callback=None):
            originals = tuple(batch.items)
            for index, (task, args, options) in enumerate(originals):
                assert task is writer
                batch.items[index] = record((task, args, dict(options)))
            prepared = prepare_kernel_replay(batch, executor=self.parallel, original_tasks=originals)
            return super().submit(prepared, callback=callback)

    monkeypatch.setattr(pairwise, 'Parallel', Delegate)
    monkeypatch.setattr(sklearn_parallel, name, lambda carrier, *settings: carrier.function)
    monkeypatch.setitem(parallel.BACKENDS, 'threading', EditBatch)
    np.testing.assert_array_equal(model.decision_function(Q), scores)
    np.testing.assert_array_equal(model.predict(Q), labels)
    assert calls == [(2, (('alpha', 1), ('dense_output', False)))] * 4


def test_scoped_executor_obtains_a_one_shot_task_iterator_once(monkeypatch, threaded_metric_model):
    model, Q, scores, _, calls = threaded_metric_model
    writer = _replay_bindings(monkeypatch, 'installed')
    _rename_argument(monkeypatch, writer, 2, 'dense_output')
    delayed = pairwise.delayed
    opened = []

    class Once:
        def __init__(self, task):
            self.values = iter(task)
            self.opened = False

        def __iter__(self):
            assert not self.opened
            self.opened = True
            opened.append(self)
            return self

        def __next__(self):
            return next(self.values)

    class Delegate(pairwise.Parallel):
        def __call__(self, tasks):
            return super().__call__(tasks)

    def iterator_task(function):
        build = delayed(function)
        return lambda *args, **options: Once(build(*args, **options))

    monkeypatch.setattr(pairwise, 'delayed', iterator_task)
    monkeypatch.setattr(pairwise, 'Parallel', Delegate)
    with kernel_replay():
        np.testing.assert_array_equal(model.decision_function(Q), scores)
    assert len(opened) == len(calls) == 2


@pytest.mark.parametrize('method', ('predict', 'decision_function'))
@pytest.mark.parametrize('both_restore', (True, False))
def test_concurrent_handoffs_disambiguate_zero_argument_tasks(monkeypatch, threaded_metric_model, method, both_restore):
    model, Q, _, _, calls = threaded_metric_model
    other = KernGDWD(kernel='linear', kernel_kws={'filter_params': True, 'alpha': 2},
                     stopping='fixed', max_iter=8, random_state=3).fit(model._Xfit, [-1, -1, 1, 1])
    expected = getattr(model, method)(Q), getattr(other, method)(Q[::-1])
    calls.clear()
    writer = _replay_bindings(monkeypatch, 'installed', allowed=() if both_restore else ('alpha',))
    if both_restore:
        _rename_argument(monkeypatch, writer, 1, 'alpha')
    _rename_argument(monkeypatch, writer, 2, 'dense_output')
    delayed = pairwise.delayed
    shared_options = {}
    overlap = Barrier(2, timeout=30)
    destinations = []

    def pack(function):
        def build(*args, **options):
            task, empty, _ = delayed(partial(function, *args, **options))()
            return task, empty, shared_options
        return build

    class Unpack(ThreadingBackend):
        def configure(self, *args, **kwargs):
            jobs = super().configure(*args, **kwargs)
            self.parallel.pre_dispatch = 1
            self.first_batch = True
            return jobs

        def submit(self, batch, callback=None):
            originals = tuple(batch.items)
            for index, (task, args, options) in enumerate(originals):
                assert args == () and options is shared_options
                bound = task.function
                task.function = bound.func
                if not both_restore and bound.keywords['alpha'] == 2:
                    # This unaffected prediction must keep its own genuine error
                    # even while the other one restores this very option.
                    bound.keywords['dense_output'] = False
                batch.items[index] = task, bound.args, bound.keywords
            first = self.first_batch
            self.first_batch = False
            if first:
                destinations.append(bound.args[1])
                overlap.wait()
            prepared = prepare_kernel_replay(batch, executor=self.parallel, original_tasks=originals)
            if first:
                overlap.wait()
            return super().submit(prepared, callback=callback)

    name = ('_with_config_and_warning_filters' if hasattr(sklearn_parallel, '_with_config_and_warning_filters')
            else '_with_config')
    configure = getattr(sklearn_parallel, name)
    monkeypatch.setattr(sklearn_parallel, name, lambda *args: copy(configure(*args)))
    monkeypatch.setattr(pairwise, 'delayed', pack)
    monkeypatch.setitem(parallel.BACKENDS, 'threading', Unpack)

    def evaluate(estimator, query):
        with parallel_backend('threading', n_jobs=2):
            return getattr(estimator, method)(query)

    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(evaluate, model, Q)
        second = pool.submit(evaluate, other, Q[::-1])
        np.testing.assert_array_equal(first.result(), expected[0])
        if both_restore:
            np.testing.assert_array_equal(second.result(), expected[1])
        else:
            with pytest.raises(TypeError, match="multiple values for argument 'dense_output'"):
                second.result()
    assert len(destinations) == 2 and not np.shares_memory(*destinations)
    assert len(calls) == (4 if both_restore else 2)


def test_configure_hook_can_extract_raw_writer_and_backend_can_handoff(monkeypatch, threaded_metric_model):
    model, Q, scores, labels, calls = threaded_metric_model
    writer = _replay_bindings(monkeypatch, 'installed')
    _rename_argument(monkeypatch, writer, 2, 'dense_output')
    name = ('_with_config_and_warning_filters' if hasattr(sklearn_parallel, '_with_config_and_warning_filters')
            else '_with_config')
    configure = getattr(sklearn_parallel, name)
    extracted, submitted = [], []
    handoff = False

    def extract_writer(carrier, *settings):
        raw = configure(carrier, *settings).function
        extracted.append(raw)
        return raw

    class Delegate(pairwise.Parallel):
        def __call__(self, tasks):
            self.pre_dispatch = 1
            return super().__call__(tasks)

    class SubmitWriter(ThreadingBackend):
        def submit(self, batch, callback=None):
            submitted.extend(fn for fn, _, _ in batch.items)
            if handoff:
                batch = prepare_kernel_replay(batch, executor=self.parallel)
            return super().submit(batch, callback=callback)

    monkeypatch.setattr(pairwise, 'Parallel', Delegate)
    monkeypatch.setattr(sklearn_parallel, name, extract_writer)
    monkeypatch.setitem(parallel.BACKENDS, 'threading', SubmitWriter)
    with kernel_replay(), pytest.raises(TypeError, match="multiple values for argument 'dense_output'"):
        model.decision_function(Q)
    assert extracted == submitted == [writer]
    assert calls == []

    handoff = True
    extracted.clear()
    submitted.clear()
    np.testing.assert_array_equal(model.decision_function(Q), scores)
    np.testing.assert_array_equal(model.predict(Q), labels)
    assert extracted == submitted == [writer] * 4
    assert calls == [(2, (('alpha', 1), ('dense_output', False)))] * 4


@pytest.mark.parametrize(('record_kind', 'mode'), [
    ('user_list', 'scope'), ('user_list', 'handoff'), ('tuple_subclass', 'scope'),
    ('tuple_subclass', 'handoff'), ('list_subclass', 'handoff'),
])
def test_tracing_executor_indexes_task_records_and_reads_metadata(monkeypatch, threaded_metric_model, record_kind, mode):
    model, Q, scores, labels, calls = threaded_metric_model
    writer = _replay_bindings(monkeypatch, 'installed')
    _rename_argument(monkeypatch, writer, 2, 'dense_output')
    delayed = pairwise.delayed
    records, observed, submissions = {}, [], []

    class TupleRecord(tuple):
        pass

    class ListRecord(list):
        pass

    record_type = {'user_list': UserList, 'tuple_subclass': TupleRecord, 'list_subclass': ListRecord}[record_kind]

    def make_record(function):
        build = delayed(function)

        def record(*args, **options):
            task = record_type(build(*args, **options))
            task.trace_id = object()
            records[task.trace_id] = task
            return task
        return record

    class TraceRecords(pairwise.Parallel):
        def __call__(self, tasks):
            def observe():
                for task in tasks:
                    assert task[0].function is writer
                    original = records[task.trace_id]
                    if mode == 'handoff':
                        assert type(task) is record_type and task is original
                    observed.append(task.trace_id)
                    yield task
            return super().__call__(observe())

    class TraceSubmission(ThreadingBackend):
        def submit(self, batch, callback=None):
            submissions.append(len(batch))
            if mode == 'handoff':
                batch = prepare_kernel_replay(batch, executor=self.parallel)
            return super().submit(batch, callback=callback)

    monkeypatch.setattr(pairwise, 'delayed', make_record)
    monkeypatch.setattr(pairwise, 'Parallel', TraceRecords)
    monkeypatch.setitem(parallel.BACKENDS, 'threading', TraceSubmission)
    with kernel_replay(enabled=mode == 'scope'):
        np.testing.assert_array_equal(model.decision_function(Q), scores)
        np.testing.assert_array_equal(model.predict(Q), labels)
    assert observed == list(records) and len(observed) == 4
    assert submissions == [1] * 4
    assert calls == [(2, (('alpha', 1), ('dense_output', False)))] * 4


@pytest.mark.parametrize('mode', ('scope', 'handoff'))
@pytest.mark.parametrize('case', ('one_positional', 'two_positional', 'restored_slice', 'missing_slice', 'duplicate_metric'))
def test_replay_binds_mixed_writer_operands(monkeypatch, threaded_metric_model, mode, case):
    model, Q, scores, labels, calls = threaded_metric_model
    writer = _replay_bindings(monkeypatch, 'installed', allowed=())
    npos = 1 if case == 'one_positional' else 2
    _rename_argument(monkeypatch, writer, npos - 1, 'dense_output')
    if case == 'restored_slice':
        _rename_argument(monkeypatch, writer, 2, 'alpha')
    metric_name, output_name, slice_name = writer.__code__.co_varnames[:3]

    class Option(StrEnum):
        ALPHA = 'alpha'
        DENSE = 'dense_output'
        AUDIT = 'audit'

    class MixedWriterCall(ThreadingBackend):
        def submit(self, batch, callback=None):
            originals = tuple(batch.items)
            for index, (task, args, options) in enumerate(originals):
                metric, output, rows, *arrays = args
                positional = (partial(metric, *arrays),)
                keywords = {Option.AUDIT: 2}
                if npos == 1:
                    keywords[output_name] = output
                else:
                    positional += (output,)
                keywords[Option.DENSE] = options['dense_output']
                keywords[Option.ALPHA] = options['alpha']
                if case != 'missing_slice':
                    keywords[slice_name] = rows
                if case == 'duplicate_metric':
                    keywords[metric_name] = metric
                batch.items[index] = task, positional, keywords
            if mode == 'handoff':
                batch = prepare_kernel_replay(batch, executor=self.parallel, original_tasks=originals)
            return super().submit(batch, callback=callback)

    monkeypatch.setitem(parallel.BACKENDS, 'threading', MixedWriterCall)
    with kernel_replay(enabled=mode == 'scope'):
        if case in ('missing_slice', 'duplicate_metric'):
            message = (f"required positional argument: '{slice_name}'" if case == 'missing_slice' else
                       f"multiple values for argument '{metric_name}'")
            with pytest.raises(TypeError, match=message):
                model.decision_function(Q)
            assert calls == []
            return
        np.testing.assert_array_equal(model.decision_function(Q), scores)
        np.testing.assert_array_equal(model.predict(Q), labels)
    expected = [(Option.AUDIT, 2), (Option.DENSE, False)]
    if case != 'restored_slice':
        expected.append((Option.ALPHA, 1))
    assert len(calls) == 4
    for width, options in calls:
        assert width == 2 and options == tuple(expected)
        assert all(actual[0] is original[0] for actual, original in zip(options, expected))


def test_backend_prepares_original_user_list_sent_directly_to_joblib(monkeypatch, threaded_metric_model):
    model, Q, scores, labels, calls = threaded_metric_model
    writer = _replay_bindings(monkeypatch, 'installed')
    _rename_argument(monkeypatch, writer, 2, 'dense_output')
    delayed = pairwise.delayed

    def make_record(function):
        build = delayed(function)
        return lambda *args, **options: UserList(build(*args, **options))

    class Direct(pairwise.Parallel):
        def __call__(self, tasks):
            def configure():
                for record in tasks:
                    record[0].config = get_config()
                    record[0].warning_filters = list(warnings.filters)
                    yield record
            return parallel.Parallel.__call__(self, configure())

    class Submit(ThreadingBackend):
        def submit(self, batch, callback=None):
            assert all(type(record) is UserList for record in batch.items)
            prepared = prepare_kernel_replay(batch, executor=self.parallel)
            return super().submit(prepared, callback=callback)

    monkeypatch.setattr(pairwise, 'Parallel', Direct)
    monkeypatch.setattr(pairwise, 'delayed', make_record)
    monkeypatch.setitem(parallel.BACKENDS, 'threading', Submit)
    np.testing.assert_array_equal(model.decision_function(Q), scores)
    np.testing.assert_array_equal(model.predict(Q), labels)
    assert len(calls) == 4


def test_composing_executor_hands_off_its_original_configured_tasks(monkeypatch, threaded_metric_model):
    model, Q, scores, labels, calls = threaded_metric_model
    writer = _replay_bindings(monkeypatch, 'installed')
    _rename_argument(monkeypatch, writer, 2, 'dense_output')
    original_parallel = pairwise.Parallel
    configured = {}

    class ComposingExecutor:
        def __init__(self, *args, **options):
            self.inner = original_parallel(*args, **options)
            self.inner.replay_owner = self

        def __call__(self, tasks):
            return self.inner(tasks)

    name = ('_with_config_and_warning_filters' if hasattr(sklearn_parallel, '_with_config_and_warning_filters')
            else '_with_config')
    configure = getattr(sklearn_parallel, name)

    def register(*args):
        task = configure(*args)
        configured[task] = task.function
        return task

    class Inspect(ThreadingBackend):
        def submit(self, batch, callback=None):
            for task, _, options in batch.items:
                assert configured.pop(task) is writer
                options['audit'] = 3
            assert prepare_kernel_replay(batch, executor=self.parallel) is batch
            prepared = prepare_kernel_replay(batch, executor=self.parallel.replay_owner)
            return super().submit(prepared, callback=callback)

    monkeypatch.setattr(pairwise, 'Parallel', ComposingExecutor)
    monkeypatch.setattr(sklearn_parallel, name, register)
    monkeypatch.setitem(parallel.BACKENDS, 'threading', Inspect)
    np.testing.assert_array_equal(model.decision_function(Q), scores)
    np.testing.assert_array_equal(model.predict(Q), labels)
    assert not configured
    assert calls == [(2, (('alpha', 1), ('dense_output', False), ('audit', 3)))] * 4


@pytest.mark.parametrize('valid', (True, False), ids=('iterable_task', 'invalid_keyword'))
def test_replay_preserves_native_type_checks_without_reading_instance_class(monkeypatch, threaded_metric_model, valid):
    model, Q, scores, _, calls = threaded_metric_model
    writer = _replay_bindings(monkeypatch, 'installed')
    _rename_argument(monkeypatch, writer, 2, 'dense_output')
    delayed = pairwise.delayed

    class Record:
        @property
        def __class__(self):
            raise AssertionError('unexpected application callback')

        def __iter__(self):
            return iter(self.triple)

    def make_record(function):
        build = delayed(function)

        def build_record(*args, **options):
            triple = build(*args, **options)
            record = Record()
            if valid:
                record.triple = triple
                return record
            triple[2][record] = 2
            return triple
        return build_record

    class Delegate(pairwise.Parallel):
        def __call__(self, tasks):
            return super().__call__(tasks)

    monkeypatch.setattr(pairwise, 'delayed', make_record)
    if valid:
        monkeypatch.setattr(pairwise, 'Parallel', Delegate)
        with kernel_replay():
            np.testing.assert_array_equal(model.decision_function(Q), scores)
        assert len(calls) == 2
    else:
        with pytest.raises(TypeError, match='keywords must be strings'):
            model.decision_function(Q)
        assert calls == []


@pytest.mark.parametrize('mode', ('default', 'scope', 'handoff'))
def test_worker_config_lookup_receives_the_original_carrier(monkeypatch, threaded_metric_model, mode):
    model, Q, scores, labels, calls = threaded_metric_model
    writer = _replay_bindings(monkeypatch, 'installed')
    original = FunctionType(writer.__code__, writer.__globals__)
    _rename_argument(monkeypatch, writer, 2, 'dense_output')
    hook = ('_with_config_and_warning_filters' if hasattr(sklearn_parallel, '_with_config_and_warning_filters')
            else '_with_config')
    configure = getattr(sklearn_parallel, hook)
    registered, selected = {}, []

    def register(*args):
        carrier = configure(*args)
        registered[carrier] = original
        return carrier

    def worker_getattr(carrier, name, *defaults):
        if name == 'config':
            carrier.function = registered.pop(carrier)
            selected.append(carrier)
        return getattr(carrier, name, *defaults)

    class Cooperating(ThreadingBackend):
        def submit(self, batch, callback=None):
            prepared = prepare_kernel_replay(batch, executor=self.parallel) if mode == 'handoff' else batch
            return super().submit(prepared, callback=callback)

    monkeypatch.setattr(sklearn_parallel, hook, register)
    monkeypatch.setattr(sklearn_parallel, 'getattr', worker_getattr, raising=False)
    if mode != 'default':
        monkeypatch.setitem(parallel.BACKENDS, 'threading', Cooperating)
    with kernel_replay(enabled=mode == 'scope'):
        np.testing.assert_array_equal(model.decision_function(Q), scores)
        np.testing.assert_array_equal(model.predict(Q), labels)
    assert not registered and len(set(selected)) == 4
    assert calls == [(2, (('alpha', 1), ('dense_output', False)))] * 4


def test_stock_worker_configuration_can_select_a_colliding_writer(monkeypatch, threaded_metric_model):
    model, Q, scores, labels, calls = threaded_metric_model
    writer = _replay_bindings(monkeypatch, 'installed')
    ordinary = FunctionType(writer.__code__, writer.__globals__)
    _rename_argument(monkeypatch, writer, 2, 'dense_output')
    hook = ('_with_config_and_warning_filters' if hasattr(sklearn_parallel, '_with_config_and_warning_filters')
            else '_with_config')
    configure = getattr(sklearn_parallel, hook)
    registered, selected = {}, []

    def register(*args, **settings):
        carrier = configure(*args, **settings)
        assert carrier.function is writer
        registered[carrier] = writer
        carrier.function = ordinary
        return carrier

    def worker_getattr(carrier, name, *defaults):
        if name == 'config':
            assert carrier.function is ordinary
            carrier.function = registered.pop(carrier)
            selected.append(carrier)
        return getattr(carrier, name, *defaults)

    monkeypatch.setattr(sklearn_parallel, hook, register)
    monkeypatch.setattr(sklearn_parallel, 'getattr', worker_getattr, raising=False)
    np.testing.assert_array_equal(model.decision_function(Q), scores)
    np.testing.assert_array_equal(model.predict(Q), labels)
    assert not registered and len(set(selected)) == 4
    assert calls == [(2, (('alpha', 1), ('dense_output', False)))] * 4


@pytest.mark.parametrize('action', ('edit', 'cancel'))
def test_custom_pool_worker_receives_the_original_callable(monkeypatch, threaded_metric_model, action):
    from joblib import _parallel_backends
    from multiprocessing.dummy import DummyProcess

    model, Q, _, _, calls = threaded_metric_model
    writer = _writer()
    original = FunctionType(writer.__code__, writer.__globals__)
    seen = []

    class ObservedQueue:
        def __init__(self, queue):
            self.queue = queue

        def get(self):
            record = self.queue.get()
            if record is not None:
                wrapped = record[2]
                batch = wrapped.func

                def execute():
                    assert type(wrapped) is _parallel_backends._TracebackCapturingWrapper
                    seen.append(batch)
                    if action == 'cancel':
                        raise LookupError('cancelled by the worker')
                    for task, _, options in batch.items:
                        task.function = original
                        options['dense_output'] = True
                    return batch()
                wrapped.func = execute
            return record

    class ObservingWorker(DummyProcess):
        def run(self):
            queue, *other = self._args
            self._target(ObservedQueue(queue), *other, **self._kwargs)

    class Backend(ThreadingBackend):
        def configure(self, *args, **kwargs):
            count = super().configure(*args, **kwargs)
            self.parallel.pre_dispatch = 1
            pool = object.__new__(ThreadPool)
            pool.Process = lambda ctx, **settings: ObservingWorker(**settings)
            ThreadPool.__init__(pool, count)
            self._pool = pool
            return count

    monkeypatch.setitem(parallel.BACKENDS, 'threading', Backend)
    expected = []
    for drift in (False, True):
        if drift:
            _replay_bindings(monkeypatch, 'installed')
            _rename_argument(monkeypatch, writer, 2, 'dense_output')
        for index, method in enumerate((model.decision_function, model.predict)):
            seen.clear()
            calls.clear()
            if action == 'cancel':
                with pytest.raises(LookupError, match='cancelled by the worker'):
                    method(Q)
                assert len(seen) == 1 and calls == []
            else:
                result = method(Q)
                if drift:
                    np.testing.assert_array_equal(result, expected[index])
                else:
                    expected.append(result)
                assert len(set(seen)) == 2
                assert calls == [(2, (('alpha', 1), ('dense_output', True)))] * 2


@pytest.mark.parametrize('mode', ('default', 'scope', 'handoff', 'batch_sources'))
def test_joblib_batch_can_include_an_unrelated_colliding_writer(monkeypatch, threaded_metric_model, mode):
    model, Q, _, _, calls = threaded_metric_model
    writer = _replay_bindings(monkeypatch, 'installed')
    _rename_argument(monkeypatch, writer, 2, 'dense_output')
    foreign_calls = []
    destination = np.full((1, 1), -7.)
    X = np.array([[3.]])

    def metric(left, right, **options):
        foreign_calls.append(options)
        return left @ right.T

    foreign = pairwise.delayed(writer)(metric, destination, slice(None), X, X, dense_output=False)
    foreign[0].config = get_config()
    foreign[0].warning_filters = list(warnings.filters)
    construct = parallel.BatchedCalls.__init__

    def append_job(batch, *args, **options):
        construct(batch, *args, **options)
        batch.items.append(foreign)

    class Handoff(ThreadingBackend):
        def submit(self, batch, callback=None):
            sources = None
            if mode == 'batch_sources':
                sources = [None if job is foreign else source
                           for job, source in kernel_replay_sources(batch, executor=self.parallel)]
                assert any(source is not None for source in sources)
            prepared = prepare_kernel_replay(batch, executor=self.parallel, original_tasks=sources)
            return super().submit(prepared, callback=callback)

    monkeypatch.setattr(parallel.BatchedCalls, '__init__', append_job)
    if mode in ('handoff', 'batch_sources'):
        monkeypatch.setitem(parallel.BACKENDS, 'threading', Handoff)
    with kernel_replay(enabled=mode == 'scope'):
        for method in (model.decision_function, model.predict):
            calls.clear()
            with pytest.raises(TypeError, match="multiple values for argument 'dense_output'"):
                method(Q)
            assert 1 <= len(calls) <= 2
            assert foreign_calls == [] and destination.item() == -7.


@pytest.mark.parametrize('scoped', (False, True))
@pytest.mark.parametrize('record_kind', ('list_subclass', 'custom_user_list', 'indexed_user_list'))
def test_overriding_executor_owns_opaque_delayed_records(monkeypatch, threaded_metric_model, scoped, record_kind):
    model, Q, scores, labels, calls = threaded_metric_model
    writer = _replay_bindings(monkeypatch, 'installed')
    _rename_argument(monkeypatch, writer, 2, 'dense_output')
    delayed = pairwise.delayed
    consumed, handed_off = [], []

    class Record(list):
        def __iter__(self):
            consumed.append(self)
            return super().__iter__()

    record_type = Record
    if record_kind == 'custom_user_list':
        iterate = UserList.__iter__
        def observe(record):
            consumed.append(record)
            return iterate(record)
        monkeypatch.setattr(UserList, '__iter__', observe)
        record_type = UserList
    elif record_kind == 'indexed_user_list':
        class Storage(list):
            def __getitem__(self, index):
                if index == 0:
                    consumed.append(self)
                return self.logical[index]

        def record_type(triple):
            record = UserList()
            record.data = Storage([None, (), {}])
            record.data.logical = triple
            return record

    def delayed_record(function):
        build = delayed(function)
        return lambda *args, **options: record_type(build(*args, **options))

    class Delegate(pairwise.Parallel):
        def __call__(self, tasks):
            return super().__call__(tasks)

    class Submit(ThreadingBackend):
        def submit(self, batch, callback=None):
            if not scoped:
                snapshots = [tuple(item) for item in batch.items]
                prepared = prepare_kernel_replay(batch, executor=self.parallel, original_tasks=snapshots)
                assert prepared is batch
                handed_off.append(batch)
            return super().submit(batch, callback=callback)

    monkeypatch.setattr(pairwise, 'Parallel', Delegate)
    monkeypatch.setattr(pairwise, 'delayed', delayed_record)
    monkeypatch.setitem(parallel.BACKENDS, 'threading', Submit)
    with kernel_replay(enabled=scoped):
        for method, expected in ((model.decision_function, scores), (model.predict, labels)):
            if scoped:
                np.testing.assert_array_equal(method(Q), expected)
            else:
                with pytest.raises(TypeError, match="multiple values for argument 'dense_output'"):
                    method(Q)
    assert consumed and len(consumed) == len(set(map(id, consumed)))
    if scoped:
        assert len(calls) == 4
    else:
        assert handed_off and calls == []


@pytest.mark.parametrize(('owner', 'component'), [
    ('executor', 'carrier'), ('executor', 'slotted_carrier'),
    ('executor', 'args'), ('executor', 'options'),
    ('configuration', 'carrier'), ('configuration', 'slotted_carrier'),
])
def test_replacing_a_task_component_releases_its_original(monkeypatch, threaded_metric_model, owner, component):
    from weakref import finalize

    model, Q, scores, labels, calls = threaded_metric_model
    delayed = pairwise.delayed
    original_metric = pairwise.kernel_metrics()['linear']
    released, releases_at_execution = [], []

    def release(final_options):
        released.append(id(final_options))
        final_options['dense_output'] = True

    def signed_metric(left, right, **options):
        releases_at_execution.append(len(released))
        result = original_metric(left, right, **options)
        return -result if options['dense_output'] else result

    class Args(list):
        pass

    class Options(dict):
        pass

    class SlottedCarrier:
        __slots__ = ('inner', 'options')

        def __init__(self, inner, options):
            self.inner = inner
            self.options = options

        def __del__(self):
            release(self.options)

    def build_record(writer):
        build = delayed(writer)

        def make(*args, **options):
            carrier, args, options = build(*args, **options)
            if component == 'slotted_carrier':
                carrier = SlottedCarrier(carrier, options)
            elif component == 'carrier':
                finalize(carrier, release, options)
            elif component == 'args':
                args = Args(args)
                finalize(args, release, options)
            else:
                original = Options(options)
                original.replacement = options
                finalize(original, release, options)
                options = original
            return carrier, args, options

        return make

    if owner == 'executor':
        class ReplaceComponent(pairwise.Parallel):
            def __call__(self, tasks):
                jobs = []
                for carrier, args, options in tasks:
                    if component == 'carrier':
                        carrier = copy(carrier)
                    elif component == 'slotted_carrier':
                        carrier = carrier.inner
                    elif component == 'args':
                        args = tuple(args)
                    else:
                        options = options.replacement
                    jobs.append((carrier, args, options))
                collect()
                return super().__call__(jobs)

        monkeypatch.setattr(pairwise, 'Parallel', ReplaceComponent)
    else:
        name = ('_with_config_and_warning_filters' if hasattr(sklearn_parallel, '_with_config_and_warning_filters')
                else '_with_config')
        configure = getattr(sklearn_parallel, name)

        def configure_copy(carrier, *settings):
            if component == 'slotted_carrier':
                carrier = carrier.inner
            return copy(configure(carrier, *settings))

        # Exhaust both inputs before the first worker can observe an option.
        monkeypatch.setattr(pairwise, 'Parallel', partial(pairwise.Parallel, batch_size=2, pre_dispatch='all'))
        monkeypatch.setattr(sklearn_parallel, name, configure_copy)

    monkeypatch.setattr(pairwise, 'delayed', build_record)
    monkeypatch.setitem(pairwise.kernel_metrics(), 'linear', signed_metric)
    for method, unedited in ((model.decision_function, scores), (model.predict, labels)):
        for allowed in (('alpha', 'dense_output'), ('alpha',)):
            monkeypatch.setitem(pairwise.KERNEL_PARAMS, 'linear', allowed)
            released.clear()
            releases_at_execution.clear()
            calls.clear()
            result = method(Q)
            assert releases_at_execution == [2, 2]
            assert len(set(released)) == 2
            assert calls == [(2, (('alpha', 1), ('dense_output', True)))] * 2
            if 'dense_output' in allowed:
                expected = result
                np.testing.assert_array_equal(np.sign(expected), -np.sign(unedited))
            else:
                np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize('record_kind', ('weak_finalizer', 'slotted_destructor'))
@pytest.mark.parametrize('method', ('decision_function', 'predict'))
@pytest.mark.parametrize('with_sources', (False, True))
def test_executor_releases_consumed_records_before_submission(
        monkeypatch, threaded_metric_model, record_kind, method, with_sources):
    from weakref import finalize

    model, Q, scores, labels, calls = threaded_metric_model
    delayed = pairwise.delayed
    original_metric = pairwise.kernel_metrics()['linear']
    released, before_submission = [], []

    def signed_metric(left, right, **options):
        result = original_metric(left, right, **options)
        return -result if options['dense_output'] else result

    def release(options):
        released.append(id(options))
        options['dense_output'] = True

    class Record:
        __slots__ = ('triple',)

        def __init__(self, triple):
            self.triple = triple

        def __iter__(self):
            return iter(self.triple)

    class WeakRecord(Record):
        __slots__ = ('__weakref__',)

        def __init__(self, triple):
            super().__init__(triple)
            finalize(self, release, triple[2])

    class SlottedRecord(Record):
        __slots__ = ()

        def __del__(self):
            release(self.triple[2])

    record_type = WeakRecord if record_kind == 'weak_finalizer' else SlottedRecord

    def make_record(writer):
        build = delayed(writer)
        return lambda *args, **options: record_type(build(*args, **options))

    class Delegate(pairwise.Parallel):
        def __call__(self, tasks):
            triples = []
            if with_sources:
                sources = []
                for raw, source in kernel_replay_sources(tasks, executor=self):
                    sources.append(source)
                    triples.append(tuple(raw))
                    del raw
            else:
                for raw in tasks:
                    triples.append(tuple(raw))
                    del raw
            collect()
            before_submission.extend(released)
            return super().__call__(triples)

    monkeypatch.setitem(pairwise.kernel_metrics(), 'linear', signed_metric)
    monkeypatch.setattr(pairwise, 'delayed', make_record)
    monkeypatch.setattr(pairwise, 'Parallel', Delegate)
    for allowed in (('alpha', 'dense_output'), ('alpha',)):
        monkeypatch.setitem(pairwise.KERNEL_PARAMS, 'linear', allowed)
        released.clear()
        before_submission.clear()
        calls.clear()
        result = getattr(model, method)(Q)
        assert len(released) == len(set(released)) == 2
        assert before_submission == released
        assert calls == [(2, (('alpha', 1), ('dense_output', True)))] * 2
        if 'dense_output' in allowed:
            expected = result
            original = scores if method == 'decision_function' else labels
            np.testing.assert_array_equal(np.sign(result), -np.sign(original))
        else:
            np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize('weakrefable', (True, False))
def test_executor_can_hand_off_exact_one_shot_record_after_observing_it(monkeypatch, threaded_metric_model, weakrefable):
    model, Q, scores, labels, calls = threaded_metric_model
    writer = _replay_bindings(monkeypatch, 'installed')
    _rename_argument(monkeypatch, writer, 2, 'dense_output')
    delayed = pairwise.delayed
    created, submitted = {}, []

    class Record:
        __slots__ = ('triple', 'consumed')

        def __init__(self, triple):
            self.triple = triple
            self.consumed = False

        def __iter__(self):
            assert not self.consumed
            self.consumed = True
            return iter(self.triple)

        def __hash__(self):
            raise AssertionError('hashed an application record')

        def __eq__(self, other):
            raise AssertionError('compared application records')

    class WeakRecord(Record):
        __slots__ = ('__weakref__',)

    record_type = WeakRecord if weakrefable else Record

    def delayed_record(function):
        build = delayed(function)
        def create(*args, **options):
            raw = record_type(build(*args, **options))
            created[id(raw)] = raw
            return raw
        return create

    class Delegate(pairwise.Parallel):
        def __call__(self, tasks):
            self.originals = {}
            def observe():
                for raw, source in kernel_replay_sources(tasks, executor=self):
                    assert source is not None
                    assert created[id(raw)] is raw
                    carrier, args, options = raw
                    self.originals[id(args), id(options)] = (raw, source)
                    yield carrier, args, options
            return super().__call__(observe())

    class Submit(ThreadingBackend):
        def submit(self, batch, callback=None):
            owner = self.parallel
            pairs = [owner.originals[id(args), id(options)] for _, args, options in batch.items]
            originals = [source for _, source in pairs]
            for i, (carrier, args, options) in enumerate(batch.items):
                assert carrier.function is writer
                # Replace both containers after the executor's identity check.
                batch.items[i] = carrier, tuple(list(args)), dict(options)
            copies = [record_type(raw.triple) for raw, _ in pairs]
            unrelated = list(kernel_replay_sources(copies, executor=owner))
            assert all(raw is copy and source is None for (raw, source), copy in zip(unrelated, copies))
            for sources in (copies, [None] * len(originals)):
                assert prepare_kernel_replay(batch, executor=owner, original_tasks=sources) is batch
            assert prepare_kernel_replay(batch, executor=object(), original_tasks=originals) is batch
            prepared = prepare_kernel_replay(batch, executor=owner, original_tasks=originals)
            assert prepared is not batch and all(not raw.consumed for raw in copies)
            submitted.append((batch, owner, originals))
            return super().submit(prepared, callback=callback)

    monkeypatch.setattr(pairwise, 'Parallel', Delegate)
    monkeypatch.setattr(pairwise, 'delayed', delayed_record)
    monkeypatch.setitem(parallel.BACKENDS, 'threading', Submit)
    np.testing.assert_array_equal(model.decision_function(Q), scores)
    np.testing.assert_array_equal(model.predict(Q), labels)
    assert len(created) == 4 and all(raw.consumed for raw in created.values())
    assert calls == [(2, (('alpha', 1), ('dense_output', False)))] * 4
    for batch, owner, originals in submitted:
        assert prepare_kernel_replay(batch, executor=owner, original_tasks=originals) is batch


@pytest.mark.parametrize('base', (tuple, list))
@pytest.mark.parametrize('mode', ('default', 'scope', 'handoff'))
def test_record_iteration_does_not_consult_its_metaclass(monkeypatch, threaded_metric_model, base, mode):
    model, Q, scores, labels, calls = threaded_metric_model
    writer = _replay_bindings(monkeypatch, 'installed')
    if mode != 'default':
        _rename_argument(monkeypatch, writer, 2, 'dense_output')
    delayed = pairwise.delayed

    class Meta(type):
        def __getattribute__(cls, name):
            if name in ('__dict__', '__mro__', '__bases__'):
                raise AssertionError('application metaclass invoked')
            return super().__getattribute__(name)

    class Record(base, metaclass=Meta):
        pass

    created, received = [], []
    def make_record(function):
        build = delayed(function)
        def record(*args, **options):
            task = Record(build(*args, **options))
            created.append(task)
            return task
        return record

    class Delegate(pairwise.Parallel):
        def __call__(self, tasks):
            def observe():
                for task in tasks:
                    received.append(task)
                    yield task
            return super().__call__(observe())

    class Submit(ThreadingBackend):
        def submit(self, batch, callback=None):
            return super().submit(prepare_kernel_replay(batch, executor=self.parallel), callback=callback)

    monkeypatch.setattr(pairwise, 'delayed', make_record)
    monkeypatch.setattr(pairwise, 'Parallel', Delegate)
    if mode == 'handoff':
        monkeypatch.setitem(parallel.BACKENDS, 'threading', Submit)
    with kernel_replay(enabled=mode == 'scope'):
        np.testing.assert_array_equal(model.decision_function(Q), scores)
        np.testing.assert_array_equal(model.predict(Q), labels)
    if mode != 'scope':
        assert len(created) == len(received) == 4
        assert all(raw is observed for raw, observed in zip(created, received))
    assert calls == [(2, (('alpha', 1), ('dense_output', False)))] * 4


@pytest.mark.parametrize('native_first', (True, False), ids=('native_then_custom', 'custom_then_native'))
def test_sequential_replay_checks_each_input_consumer(monkeypatch, threaded_metric_model, native_first):
    model, Q, scores, labels, calls = threaded_metric_model
    writer = _writer()
    original = FunctionType(writer.__code__, writer.__globals__)
    registered, edited = {}, []
    hook = ('_with_config_and_warning_filters' if hasattr(sklearn_parallel, '_with_config_and_warning_filters')
            else '_with_config')
    configure_carrier = getattr(sklearn_parallel, hook)

    def remember(*args, **settings):
        carrier = configure_carrier(*args, **settings)
        registered[carrier] = carrier.function
        return carrier

    def factory(**backend_options):
        backend = ThreadingBackend(**backend_options)
        configure = backend.configure

        def select_consumer(*args, **settings):
            assert configure(*args, **settings) == 2
            executor = settings['parallel']
            executor.batch_size = 1
            native = executor._get_sequential_output

            def mixed(tasks):
                output = native(tasks)
                yield next(output)  # joblib's initial setup acknowledgment
                if native_first:
                    yield next(output)
                carrier, args, options = next(tasks)
                # The application owns this block and looks it up before
                # replacing the writer. Joblib owns the other block.
                assert registered[carrier] is writer
                carrier.function = original
                edited.append(carrier)
                yield carrier(*args, **options)
                yield from output

            executor._get_sequential_output = mixed
            return 1

        backend.configure = select_consumer
        return backend

    monkeypatch.setattr(sklearn_parallel, hook, remember)
    monkeypatch.setitem(parallel.BACKENDS, 'threading', factory)
    for drift in (False, True):
        if drift:
            _replay_bindings(monkeypatch, 'installed')
            _rename_argument(monkeypatch, writer, 2, 'dense_output')
        edited.clear()
        calls.clear()
        np.testing.assert_array_equal(model.decision_function(Q), scores)
        np.testing.assert_array_equal(model.predict(Q), labels)
        assert len(set(edited)) == 2
        assert calls == [(2, (('alpha', 1), ('dense_output', False)))] * 4


def test_sequential_consumer_can_release_a_configured_carrier(monkeypatch, threaded_metric_model):
    from weakref import finalize

    model, query, _, _, calls = threaded_metric_model
    metric = pairwise.kernel_metrics()['linear']

    def signed(left, right, **options):
        result = metric(left, right, **options)
        return -result if options['dense_output'] else result

    hook = ('_with_config_and_warning_filters' if hasattr(sklearn_parallel, '_with_config_and_warning_filters')
            else '_with_config')
    configure = getattr(sklearn_parallel, hook)

    def select_copy(*args, **settings):
        return copy(configure(*args, **settings))

    def backend_factory(**options):
        backend = ThreadingBackend(**options)
        configure_backend = backend.configure

        def serial(*args, **settings):
            assert configure_backend(*args, **settings) == 2

            def consume(tasks):
                yield None  # joblib acknowledges setup before yielding results
                for carrier, args, options in tasks:
                    finalize(carrier, options.__setitem__, 'dense_output', True)
                    replacement = copy(carrier)
                    del carrier
                    yield replacement(*args, **options)

            settings['parallel']._get_sequential_output = consume
            return 1

        backend.configure = serial
        return backend

    monkeypatch.setitem(pairwise.kernel_metrics(), 'linear', signed)
    monkeypatch.setattr(sklearn_parallel, hook, select_copy)
    monkeypatch.setitem(parallel.BACKENDS, 'threading', backend_factory)
    for method in (model.decision_function, model.predict):
        for allowed in (('alpha', 'dense_output'), ('alpha',)):
            monkeypatch.setitem(pairwise.KERNEL_PARAMS, 'linear', allowed)
            calls.clear()
            result = method(query)
            assert calls == [(2, (('alpha', 1), ('dense_output', True)))] * 2
            if 'dense_output' in allowed:
                expected = result
            else:
                np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize('method', ('decision_function', 'predict'))
@pytest.mark.parametrize('record_kind', ('tuple_destructor', 'user_list_finalizer', 'user_list_metadata'))
@pytest.mark.parametrize('retained', (False, True))
def test_scoped_executor_releases_each_source_record_before_its_metric(
        monkeypatch, threaded_metric_model, record_kind, method, retained):
    from weakref import finalize

    model, query, _, _, calls = threaded_metric_model
    predict = getattr(pickle.loads(pickle.dumps(model)), method)
    metric = pairwise.kernel_metrics()['linear']
    events = []

    def release(options):
        events.append('release')
        options['dense_output'] = True

    class FinalizedTuple(tuple):
        def __del__(self):
            release(self[2])

    class TraceMetadata(dict):
        pass

    def make_delayed(writer):
        def make_record(*args, **options):
            task = writer, args, options
            if record_kind == 'tuple_destructor':
                return FinalizedTuple(task)
            record = UserList(task)
            if record_kind == 'user_list_metadata':
                record.__dict__ = TraceMetadata(vars(record))
                finalize(vars(record), release, options)
            else:
                finalize(record, release, options)
            return record

        return make_record

    class DirectExecutor(pairwise.Parallel):
        def __call__(self, tasks):
            if retained:
                tasks = list(tasks)
            return [carrier(*args, **options) for carrier, args, options in tasks]

    def signed_metric(left, right, **options):
        events.append('metric')
        result = metric(left, right, **options)
        return -result if options['dense_output'] else result

    monkeypatch.setattr(pairwise, 'Parallel', DirectExecutor)
    monkeypatch.setattr(pairwise, 'delayed', make_delayed)
    monkeypatch.setitem(pairwise.kernel_metrics(), 'linear', signed_metric)
    expected_calls = [(2, (('alpha', 1), ('dense_output', not retained)))] * 2
    expected_events = ['metric', 'metric', 'release', 'release'] if retained else ['release', 'metric'] * 2
    reference = predict(query)
    assert events == expected_events
    assert calls == expected_calls

    events.clear()
    calls.clear()
    writer = _replay_bindings(monkeypatch, 'installed')
    _rename_argument(monkeypatch, writer, 2, 'dense_output')
    with kernel_replay():
        result = predict(query)
    np.testing.assert_array_equal(result, reference)
    assert events == expected_events
    assert calls == expected_calls


@pytest.mark.parametrize('method', ('decision_function', 'predict'))
def test_scoped_executor_retains_exhausted_one_shot_records(monkeypatch, threaded_metric_model, method):
    from weakref import finalize

    model, query, _, _, calls = threaded_metric_model
    predict = getattr(pickle.loads(pickle.dumps(model)), method)
    metric = pairwise.kernel_metrics()['linear']
    events = []
    created = []

    def release(index, options):
        events.append(('release', index))
        options['dense_output'] = True

    class OneShot:
        def __init__(self, index, task):
            self.index = index
            self.values = iter(task)
            self.opened = False
            finalize(self, release, index, task[2])

        def __iter__(self):
            assert not self.opened
            self.opened = True
            events.append(('open', self.index))
            return self

        def __next__(self):
            try:
                return next(self.values)
            except StopIteration:
                events.append(('exhaust', self.index))
                raise

    def delayed(writer):
        def make_record(*args, **options):
            index = len(created)
            created.append(index)
            return OneShot(index, (writer, args, options))

        return make_record

    class RetainingExecutor(pairwise.Parallel):
        def __call__(self, tasks):
            retained = list(tasks)
            result = []
            for record in retained:
                carrier, args, options = record
                result.append(carrier(*args, **options))
            del record
            # The executor still owns both records after exhausting them. Drop
            # those references in submission order so the release order is explicit.
            while retained:
                retained.pop(0)
            return result

    def signed_metric(left, right, **options):
        events.append(('metric', len(calls)))
        output = metric(left, right, **options)
        return -output if options['dense_output'] else output

    monkeypatch.setattr(pairwise, 'delayed', delayed)
    monkeypatch.setattr(pairwise, 'Parallel', RetainingExecutor)
    monkeypatch.setitem(pairwise.kernel_metrics(), 'linear', signed_metric)
    expected_calls = [(2, (('alpha', 1), ('dense_output', False)))] * 2
    expected_events = [('open', 0), ('exhaust', 0), ('metric', 0),
                       ('open', 1), ('exhaust', 1), ('metric', 1),
                       ('release', 0), ('release', 1)]
    expected = predict(query)
    assert created == [0, 1]
    assert calls == expected_calls
    assert events == expected_events

    created.clear()
    calls.clear()
    events.clear()
    writer = _replay_bindings(monkeypatch, 'installed')
    _rename_argument(monkeypatch, writer, 2, 'dense_output')
    with kernel_replay():
        result = predict(query)
    assert created == [0, 1]
    assert events == expected_events
    assert calls == expected_calls
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize('mode', ('stock', 'scope', 'handoff'))
@pytest.mark.parametrize('storage', ('dict', 'slot', 'class_default', 'descriptor', 'failure'))
def test_inherited_sklearn_carrier_keeps_its_original_receiver(monkeypatch, threaded_metric_model, mode, storage):
    model, query, scores, labels, calls = threaded_metric_model
    model = pickle.loads(pickle.dumps(model))

    reads = []

    def lookup(carrier):
        reads.append(carrier)
        if storage == 'failure':
            raise AttributeError('application writer unavailable')
        return carrier.saved_writer

    def assign(carrier, value):
        carrier.saved_writer = value

    namespace = {}
    if storage == 'slot':
        namespace['__slots__'] = ('function',)
    elif storage == 'class_default':
        namespace['function'] = staticmethod(lambda *a, **k: None)
    elif storage in ('descriptor', 'failure'):
        namespace['function'] = property(lookup, assign)
    TracedCarrier = type('TracedCarrier', (sklearn_parallel._FuncWrapper,), namespace)

    hook = ('_with_config_and_warning_filters' if hasattr(sklearn_parallel, '_with_config_and_warning_filters')
            else '_with_config')
    configure = getattr(sklearn_parallel, hook)
    configured, observed = [], []

    def trace(*args, **settings):
        original = configure(*args, **settings)
        carrier = object.__new__(TracedCarrier)
        vars(carrier).update(vars(original))
        carrier.function = original.function
        configured.append(carrier)
        return carrier

    def record_lookup(carrier, name, *default):
        if name == 'config':
            observed.append(carrier)
        return getattr(carrier, name, *default)

    class TraceBackend(ThreadingBackend):
        def submit(self, batch, callback=None):
            if mode == 'handoff':
                assert all(job in configured for job, _, _ in batch.items)
                batch = prepare_kernel_replay(batch, executor=self.parallel)
            return super().submit(batch, callback=callback)

    monkeypatch.setattr(sklearn_parallel, hook, trace)
    monkeypatch.setattr(sklearn_parallel, 'getattr', record_lookup, raising=False)
    if mode != 'stock':
        monkeypatch.setitem(parallel.BACKENDS, 'threading', TraceBackend)
    writer = _replay_bindings(monkeypatch, 'installed')
    _rename_argument(monkeypatch, writer, 2, 'dense_output')
    with kernel_replay(enabled=mode == 'scope'):
        if storage == 'failure':
            for method in (model.decision_function, model.predict):
                with pytest.raises(AttributeError, match='application writer unavailable'):
                    method(query)
            assert reads and len(set(reads)) == len(reads) and calls == []
            return
        np.testing.assert_array_equal(model.decision_function(query), scores)
        np.testing.assert_array_equal(model.predict(query), labels)
    assert set(configured) == set(observed) and len(observed) == 4
    if storage == 'descriptor':
        assert set(configured) == set(reads) and len(reads) == 4
    assert calls == [(2, (('alpha', 1), ('dense_output', False)))] * 4


@pytest.mark.parametrize('method', ('predict', 'decision_function'))
@pytest.mark.parametrize('form', ('frozen', 'one_shot_input', 'backend_worker_stream'))
def test_backend_hands_off_final_frozen_or_streamed_jobs(monkeypatch, threaded_metric_model, method, form):
    from threading import get_ident

    model, query, scores, labels, calls = threaded_metric_model
    model = pickle.loads(pickle.dumps(model))
    writer = _replay_bindings(monkeypatch, 'installed')
    _rename_argument(monkeypatch, writer, 2, 'dense_output')
    events = []

    class Backend(ThreadingBackend):
        def submit(self, batch, callback=None):
            executor = self.parallel
            submit_thread = get_ident()
            if form == 'one_shot_input':
                batch.items = iter(batch.items)
                originals, tokens = zip(*kernel_replay_sources(batch, executor=executor))
                assert list(batch.items) == []
                sources = list(tokens)
            else:
                originals = tuple(batch.items)
                sources = [token for _, token in kernel_replay_sources(batch, executor=executor)]
            assert all(source is not None for source in sources)
            independent = (lambda: None), (), {}
            entries = (*originals, independent)
            sources.append(None)
            if form == 'backend_worker_stream':
                # The backend chooses the final worker record after the
                # preceding job has actually executed. Never prefetch it.
                def final_items():
                    baseline = len(calls)
                    for index, (job, source) in enumerate(zip(entries, sources, strict=True)):
                        assert get_ident() != submit_thread
                        # Each consumed prediction job has already called its metric.
                        assert len(calls) >= baseline + index
                        single = parallel.BatchedCalls([job], (batch._backend, batch._n_jobs))
                        prepared = prepare_kernel_replay(single, executor=executor, original_tasks=[source])
                        if source is None:
                            assert prepared is single and prepared.items[0] is independent
                        yield prepared.items[0]
                batch.items = final_items()
                prepared = batch
            else:
                batch.items = entries
                for malformed in (sources[:-1], [*sources, None]):
                    with pytest.raises(ValueError, match='one entry per batch item'):
                        prepare_kernel_replay(batch, executor=executor, original_tasks=iter(malformed))
                assert prepare_kernel_replay(batch, executor=executor,
                                             original_tasks=[None] * len(entries)) is batch
                prepared = prepare_kernel_replay(batch, executor=executor, original_tasks=iter(sources))
                assert prepared is not batch and batch.items is entries
                assert type(prepared.items) is tuple and prepared.items[-1] is independent
                assert copy(prepared).items[-1] is independent

            def run():
                results = prepared()
                events.append(len(results) - 1)
                return results[:-1]
            return super().submit(run, callback=callback)

    monkeypatch.setitem(parallel.BACKENDS, 'threading', Backend)
    output = getattr(model, method)(query)
    np.testing.assert_array_equal(output, labels if method == 'predict' else scores)
    assert sum(events) == len(calls) == 2


@pytest.mark.parametrize('method', ('decision_function', 'predict'))
def test_backend_can_hand_off_just_the_final_callable(monkeypatch, threaded_metric_model, method):
    model, query, scores, labels, calls = threaded_metric_model
    model = pickle.loads(pickle.dumps(model))
    saved = []
    opened = []
    failure = ValueError('backend selected a failing writer')

    class Record:
        def __init__(self, function, args, options):
            self.parts = dict(function=function, args=args, options=options)

        def finish(self):
            opened.append(True)
            return self.parts.pop('function'), self.parts.pop('args'), self.parts.pop('options')

    def delayed(writer):
        return lambda *args, **options: Record(writer, args, options)

    def failing_writer(*args, **options):
        raise failure

    class Executor(pairwise.Parallel):
        def __call__(self, tasks):
            results = []
            for record, source in kernel_replay_sources(tasks, executor=self):
                assert type(record) is Record and (source is not None) == drift
                fn, args, options = record.finish()
                if reject:
                    fn = failing_writer
                assert prepare_kernel_replay_callable(fn, executor=object(), source=source) is fn
                assert prepare_kernel_replay_callable(fn, executor=self, source=None) is fn
                assert prepare_kernel_replay_callable(fn, executor=self, source=object()) is fn
                saved.append((self, fn, source))
                execute = prepare_kernel_replay_callable(fn, executor=self, source=source)
                results.append(execute(*args, **options))
            return results

    monkeypatch.setattr(pairwise, 'Parallel', Executor)
    monkeypatch.setattr(pairwise, 'delayed', delayed)
    for drift in (False, True):
        if drift:
            writer = _replay_bindings(monkeypatch, 'installed')
            _rename_argument(monkeypatch, writer, 2, 'dense_output')
        for reject in (False, True):
            opened.clear()
            calls.clear()
            saved.clear()
            if reject:
                with pytest.raises(ValueError) as error:
                    getattr(model, method)(query)
                assert error.value is failure and calls == [] and opened == [True]
            else:
                actual = getattr(model, method)(query)
                np.testing.assert_array_equal(actual, scores if method == 'decision_function' else labels)
                assert len(calls) == 2 and opened == [True, True]
            for executor, fn, source in saved:
                assert prepare_kernel_replay_callable(fn, executor=executor, source=source) is fn


def test_stock_traceback_wrapper_uses_live_state_and_releases_replaced_batch():
    from weakref import finalize, ref
    from joblib._utils import _TracebackCapturingWrapper
    from dwd._linear_dispatch import _WorkerTraceback

    class Audit:
        pass

    releases = []
    batch = parallel.BatchedCalls([], (ThreadingBackend(), 2))
    wrapper = _TracebackCapturingWrapper(batch)
    wrapper.audit = Audit()
    finalize(wrapper.audit, releases.append, True)

    class Jobs:
        def __iter__(self):
            del wrapper.audit
            return iter([(lambda: list(releases), (), {})])

    batch.items = Jobs()
    worker = _WorkerTraceback(wrapper, batch, SimpleNamespace(worker_task=lambda job: job))
    assert worker() == [[True]]
    original = ref(batch)
    del batch
    wrapper.func = lambda: 'replacement'
    assert original() is None
    assert worker() == 'replacement'


@pytest.mark.parametrize('method', ('decision_function', 'predict'))
def test_stock_worker_releases_original_batch_state_before_scoring(monkeypatch, threaded_metric_model, method):
    from weakref import finalize, ref

    model, query, _, _, calls = threaded_metric_model
    model = pickle.loads(pickle.dumps(model))
    initialize = parallel.BatchedCalls.__init__
    metric = pairwise.kernel_metrics()['linear']
    releases = []

    class Audit:
        pass

    def release(options):
        for kwargs in options:
            kwargs['dense_output'] = True
        releases.append(True)

    class Jobs:
        def __init__(self, batch):
            self.batch = ref(batch)
            self.entries = batch.items

        def __iter__(self):
            del self.batch().audit
            return iter(self.entries)

    def register(batch, *args, **kwargs):
        initialize(batch, *args, **kwargs)
        batch.audit = Audit()
        finalize(batch.audit, release, [options for _, _, options in batch.items])
        batch.items = Jobs(batch)

    def signed(left, right, **options):
        result = metric(left, right, **options)
        return -result if options['dense_output'] else result

    monkeypatch.setattr(parallel.BatchedCalls, '__init__', register)
    monkeypatch.setitem(pairwise.kernel_metrics(), 'linear', signed)
    for drift in (False, True):
        if drift:
            writer = _replay_bindings(monkeypatch, 'installed')
            _rename_argument(monkeypatch, writer, 2, 'dense_output')
        releases.clear()
        calls.clear()
        actual = getattr(model, method)(query)
        assert releases == [True, True]
        assert len(calls) == 2 and all(dict(options)['dense_output'] for _, options in calls)
        if drift:
            np.testing.assert_array_equal(actual, reference)
        else:
            reference = actual


@pytest.mark.parametrize('method', ('decision_function', 'predict'))
def test_stock_worker_preserves_job_collection_open_error(monkeypatch, threaded_metric_model, method):
    model, query, _, _, calls = threaded_metric_model
    initialize = parallel.BatchedCalls.__init__
    openings = []

    class RejectedJobs:
        def __iter__(self):
            openings.append(True)
            raise StopIteration('job collection unavailable')

    def reject_jobs(batch, *args, **kwargs):
        initialize(batch, *args, **kwargs)
        batch.items = RejectedJobs()

    monkeypatch.setattr(parallel.BatchedCalls, '__init__', reject_jobs)
    monkeypatch.setattr(pairwise, 'Parallel', partial(pairwise.Parallel, pre_dispatch=1))
    errors = []
    for drift in (False, True):
        if drift:
            writer = _replay_bindings(monkeypatch, 'installed')
            _rename_argument(monkeypatch, writer, 2, 'dense_output')
        openings.clear()
        with pytest.raises((StopIteration, RuntimeError)) as failure:
            getattr(model, method)(query)
        error = failure.value
        errors.append((type(error), str(error), type(error.__cause__)))
        assert openings == [True] and calls == []
    assert errors[0] == errors[1]


@pytest.mark.parametrize('container', (tuple, iter), ids=('frozen', 'one_shot'))
def test_stock_worker_executes_its_final_job_collection(monkeypatch, threaded_metric_model, container):
    model, query, scores, labels, calls = threaded_metric_model
    initialize = parallel.BatchedCalls.__init__

    def store_jobs(batch, *args, **options):
        initialize(batch, *args, **options)
        batch.items = container(batch.items)

    monkeypatch.setattr(parallel.BatchedCalls, '__init__', store_jobs)
    writer = _replay_bindings(monkeypatch, 'installed')
    _rename_argument(monkeypatch, writer, 2, 'dense_output')
    np.testing.assert_array_equal(model.decision_function(query), scores)
    np.testing.assert_array_equal(model.predict(query), labels)
    assert calls == [(2, (('alpha', 1), ('dense_output', False)))] * 4


@pytest.mark.parametrize('method', ('decision_function', 'predict'))
def test_stock_worker_propagates_stopiteration_from_record_unpacking(monkeypatch, threaded_metric_model, method):
    model, query, scores, labels, calls = threaded_metric_model
    predict = getattr(model, method)
    initialize = parallel.BatchedCalls.__init__
    unpacked = []

    class RejectedRecord:
        def __iter__(self):
            unpacked.append(self)
            raise StopIteration('record unavailable')

    def stream_jobs(batch, *args, **kwargs):
        initialize(batch, *args, **kwargs)
        if reject:
            batch.items.insert(0, RejectedRecord())
        batch.items = iter(batch.items)

    monkeypatch.setattr(parallel.BatchedCalls, '__init__', stream_jobs)
    monkeypatch.setattr(pairwise, 'Parallel', partial(pairwise.Parallel, pre_dispatch=1))
    errors = []
    for replay in (False, True):
        if replay:
            writer = _replay_bindings(monkeypatch, 'installed')
            _rename_argument(monkeypatch, writer, 2, 'dense_output')
        reject = True
        calls.clear()
        unpacked.clear()
        with pytest.raises((StopIteration, RuntimeError)) as error:
            predict(query)
        errors.append((type(error.value), str(error.value)))
        assert len(unpacked) == 1 and calls == []

        # Exhausting the job stream after both real blocks must still succeed.
        reject = False
        np.testing.assert_array_equal(predict(query), labels if method == 'predict' else scores)
        assert len(calls) == 2
    assert errors[0] == errors[1]


@pytest.mark.parametrize('method', ('decision_function', 'predict'))
@pytest.mark.parametrize('kind', ('late_userlist', 'buffered_list', 'length', 'fallback_hint'))
def test_scoped_record_view_observes_its_live_source(monkeypatch, threaded_metric_model, method, kind):
    from weakref import finalize

    model, query, _, _, calls = threaded_metric_model
    predict = getattr(pickle.loads(pickle.dumps(model)), method)
    metric = pairwise.kernel_metrics()['linear']
    pending, events = [], []

    def release(options):
        events.append('release')
        options['dense_output'] = True

    class Sized:
        def __init__(self, entries):
            self.entries = entries

        def __iter__(self):
            return iter(self.entries)

        def __len__(self):
            events.append('length')
            if kind == 'fallback_hint':
                raise TypeError('use the iterator hint')
            self.entries[2]['dense_output'] = True
            return 3

        def __length_hint__(self):
            events.append('hint')
            self.entries[2]['dense_output'] = True
            return 3

    def delayed(writer):
        def make(*args, **options):
            if kind in ('length', 'fallback_hint'):
                return Sized((writer, args, options))
            record = UserList((writer, args, options)) if kind == 'late_userlist' else [writer, args, options]
            pending.append(record)
            return record
        return make

    def finish_records():
        while pending:
            record = pending.pop()
            if kind == 'late_userlist':
                finalize(record, release, record[2])
            else:
                record[2] = dict(record[2], dense_output=True)

    class Executor(pairwise.Parallel):
        def __call__(self, tasks):
            retained = list(tasks)
            finish_records()
            result = []
            for record in retained:
                if kind == 'buffered_list':
                    assert record[-1] is record[2] and record[2]['dense_output'] is True
                    # Submit a slice in reverse, then restore the original slot order.
                    options, args, operation = record[::-1]
                else:
                    operation, args, options = tuple(record)
                result.append(operation(*args, **options))
            return result

    def signed(left, right, **options):
        events.append('metric')
        product = metric(left, right, **options)
        return -product if options['dense_output'] else product

    monkeypatch.setattr(pairwise, 'delayed', delayed)
    monkeypatch.setattr(pairwise, 'Parallel', Executor)
    monkeypatch.setitem(pairwise.kernel_metrics(), 'linear', signed)
    expected_events = {
        'late_userlist': ['metric', 'metric', 'release', 'release'],
        'buffered_list': ['metric', 'metric'],
        'length': ['length', 'metric'] * 2,
        'fallback_hint': ['length', 'hint', 'metric'] * 2,
    }[kind]
    for drift in (False, True):
        if drift:
            writer = _replay_bindings(monkeypatch, 'installed')
            _rename_argument(monkeypatch, writer, 2, 'dense_output')
        calls.clear()
        events.clear()
        with kernel_replay(enabled=drift):
            result = predict(query)
        assert events == expected_events
        assert calls == [(2, (('alpha', 1), ('dense_output', kind != 'late_userlist')))] * 2
        if drift:
            np.testing.assert_array_equal(result, reference)
        else:
            reference = result


@pytest.mark.parametrize('method', ('decision_function', 'predict'))
def test_handoff_retains_mutable_final_records_until_execution(monkeypatch, threaded_metric_model, method):
    from weakref import finalize, ref

    model, query, _, _, calls = threaded_metric_model
    predict = getattr(pickle.loads(pickle.dumps(model)), method)
    metric = pairwise.kernel_metrics()['linear']

    class FinalJob(list):
        pass

    class Backend(ThreadingBackend):
        def submit(self, batch, callback=None):
            sources = list(batch.items)
            records = [FinalJob(job) for job in batch.items]
            observers = []
            for record in records:
                options = record[2]
                finalize(record, options.__setitem__, 'dense_output', True)
                observers.append(ref(record))
            del record
            final = parallel.BatchedCalls(records, (batch._backend, batch._n_jobs))
            prepared = prepare_kernel_replay(final, executor=self.parallel, original_tasks=sources)
            del final, records
            assert all(observer() is not None for observer in observers)
            for observer in observers:
                # A later owner finishes the record while the executable batch holds it.
                original = observer()
                original[2] = dict(original[2], audit_scale=2)
            del original
            return super().submit(prepared, callback=callback)

    def signed(left, right, **options):
        product = metric(left, right, **options)
        return -product if options['dense_output'] else product

    monkeypatch.setitem(parallel.BACKENDS, 'threading', Backend)
    monkeypatch.setitem(pairwise.kernel_metrics(), 'linear', signed)
    for drift in (False, True):
        if drift:
            writer = _replay_bindings(monkeypatch, 'installed')
            _rename_argument(monkeypatch, writer, 2, 'dense_output')
        calls.clear()
        result = predict(query)
        assert calls == [(2, (('alpha', 1), ('dense_output', False), ('audit_scale', 2)))] * 2
        if drift:
            np.testing.assert_array_equal(result, reference)
        else:
            reference = result


@pytest.mark.parametrize('one_shot', (False, True))
def test_scoped_unsized_records_keep_their_native_index_keys(monkeypatch, threaded_metric_model, one_shot):
    from collections.abc import Sized

    model, query, scores, _, calls = threaded_metric_model
    events = []

    class TraceKey:
        def __index__(self):
            raise AssertionError('the task treats this key as metadata')

    token = TraceKey()

    class Record:
        def __init__(self, entries):
            self.contents = iter(entries) if one_shot else entries

        def __getitem__(self, key):
            assert key is token
            events.append('metadata')
            return token

        def __iter__(self):
            return iter(self.contents)

    class Iterator(Record):
        def __iter__(self):
            return self

        def __next__(self):
            return next(self.contents)

    def delayed(writer):
        def build(*args, **options):
            return (Iterator if one_shot else Record)((writer, args, options))
        return build

    class Executor(pairwise.Parallel):
        def __call__(self, jobs):
            result = []
            for job in jobs:
                assert not isinstance(job, Sized)
                assert job[token] is token
                fn, args, options = tuple(job)
                result.append(fn(*args, **options))
            return result

    monkeypatch.setattr(pairwise, 'Parallel', Executor)
    monkeypatch.setattr(pairwise, 'delayed', delayed)
    writer = _replay_bindings(monkeypatch, 'installed')
    _rename_argument(monkeypatch, writer, 2, 'dense_output')
    with kernel_replay():
        actual = pickle.loads(pickle.dumps(model)).decision_function(query)
    np.testing.assert_array_equal(actual, scores)
    assert events == ['metadata', 'metadata'] and len(calls) == 2


class _SlottedUserList(UserList):
    __slots__ = ('data', 'trace_id')


@pytest.mark.parametrize('mode', ('scope', 'handoff'))
@pytest.mark.parametrize(('base', 'copy_kind'), [
    (list, 'copy'), (list, 'shallow'), (UserList, 'copy'), (UserList, 'shallow'),
    (UserList, 'slice'), (UserList, 'reverse'), (_SlottedUserList, 'copy'),
    (_SlottedUserList, 'slice'), (deque, 'copy'),
])
def test_copied_delayed_records_select_the_snapshot(monkeypatch, threaded_metric_model, mode, base, copy_kind):
    from weakref import finalize

    model, query, scores, labels, calls = threaded_metric_model
    model = pickle.loads(pickle.dumps(model))
    events = []

    class TracedRecord(base):
        pass

    Record = deque if base is deque else TracedRecord

    def delayed(writer):
        def make(*args, **options):
            record = Record((writer, args, options))
            finalize(record, events.append, 'released')
            return record
        return make

    class Executor(pairwise.Parallel):
        def selected(self, jobs):
            if mode == 'scope':
                return list(jobs)
            sources = []
            def originals():
                for job, source in kernel_replay_sources(jobs, executor=self):
                    sources.append(source)
                    yield job
            batch = parallel.BatchedCalls(originals(), (ThreadingBackend(), 2))
            return prepare_kernel_replay(batch, executor=self, original_tasks=sources).items

        def __call__(self, jobs):
            selected = self.selected(jobs)
            if copy_kind == 'copy':
                snapshots = [job.copy() for job in selected]
            elif copy_kind == 'shallow':
                snapshots = [copy(job) for job in selected]
            elif copy_kind == 'slice':
                snapshots = [job[:] for job in selected]
            else:
                snapshots = [job[::-1] for job in selected]
            for job in selected:
                # Mutate only the slot in the source, then drop its last owner.
                job[0] = _unexpected_writer
            del selected, job
            assert events == ['released', 'released']
            if copy_kind == 'reverse':
                return [fn(*args, **options) for options, args, fn in snapshots]
            return [fn(*args, **options) for fn, args, options in snapshots]

    monkeypatch.setattr(pairwise, 'Parallel', Executor)
    monkeypatch.setattr(pairwise, 'delayed', delayed)
    for drift in (False, True):
        if drift:
            writer = _replay_bindings(monkeypatch, 'installed')
            _rename_argument(monkeypatch, writer, 2, 'dense_output')
        for method, reference in (('decision_function', scores), ('predict', labels)):
            events.clear()
            calls.clear()
            with kernel_replay(enabled=drift and mode == 'scope'):
                values = getattr(model, method)(query)
            np.testing.assert_array_equal(values, reference)
            assert calls == [(2, (('alpha', 1), ('dense_output', False)))] * 2


@pytest.mark.parametrize('hide_dict', (False, True))
@pytest.mark.parametrize('protocol', ('__reduce__', '__reduce_ex__'))
def test_shallow_copy_reducer_can_return_another_backends_record(protocol, hide_dict):
    from dwd._kernel_replay import _iterable_task

    class Record(list):
        if hide_dict:
            __dict__ = None

    foreign = Record(['original writer', (), {}])
    source = Record(foreign)
    calls = []

    def borrow(*args):
        calls.append(args)
        return lambda: foreign, ()

    if protocol == '__reduce__':
        source.__reduce_ex__ = None
    setattr(source, protocol, borrow)
    native = copy(source)
    assert native is foreign
    expected_calls = list(calls)
    calls.clear()
    view = _iterable_task(source, SimpleNamespace(block=lambda fn: ('prepared', fn)))
    snapshot = copy(view)
    assert list(snapshot) == [('prepared', 'original writer'), (), {}]
    assert calls == expected_calls
    assert native[0] == 'original writer'


def test_copy_dispatch_can_select_an_application_copy_method():
    from dwd._kernel_replay import _iterable_task

    class Meta(type(UserList)):
        def __hash__(cls):
            if select:
                cls.__copy__ = lambda self: foreign
            return type.__hash__(cls)

    select = False

    class Record(UserList, metaclass=Meta):
        pass

    foreign = Record(['original writer', (), {}])
    source = Record(foreign)
    view = _iterable_task(source, SimpleNamespace(block=lambda fn: ('prepared', fn)))
    select = True
    snapshot = copy(view)
    assert copy(source) is foreign
    assert list(snapshot) == [('prepared', 'original writer'), (), {}]
    assert foreign[0] == 'original writer'


@pytest.mark.parametrize('mode', ('scope', 'handoff'))
@pytest.mark.parametrize('base,kind', [
    (base, kind) for base in (list, UserList, deque)
    for kind in ('property', 'disabled_set', 'disabled_delete')
] + [(list, 'registered_alias')])
def test_shallow_copy_selected_by_a_metaclass_preserves_its_owner(monkeypatch, threaded_metric_model, base, mode, kind):
    model, query, scores, labels, calls = threaded_metric_model
    model = pickle.loads(pickle.dumps(model))
    owners = []

    class SelectedCopy:
        def __get__(self, instance, owner):
            return lambda source: source.owner

    if kind == 'property':
        copy_method = property(lambda cls: lambda source: source.owner)
    else:
        setattr(SelectedCopy, '__set__' if kind == 'disabled_set' else '__delete__', None)
        copy_method = SelectedCopy()

    class Meta(type(base)):
        if kind != 'registered_alias':
            __copy__ = copy_method

    class Record(base, metaclass=Meta):
        pass

    if kind == 'registered_alias':
        from copyreg import dispatch_table
        from dwd._kernel_replay import _iterable_task
        comparisons = []

        class AliasMeta(type):
            def __hash__(cls):
                return hash(Record)

            def __eq__(cls, other):
                comparisons.append(other)
                return other is Record or other is cls

        class Alias(metaclass=AliasMeta):
            pass

        monkeypatch.setitem(dispatch_table, Alias, lambda record: (lambda: record.owner, ()))
        record = Record()
        record.owner = Record()
        comparisons.clear()
        assert copy(record) is record.owner
        native_comparisons = comparisons[:]
        comparisons.clear()
        copy(_iterable_task(record, None))
        assert comparisons == native_comparisons

    def delayed(writer):
        def build(*args, **options):
            job = Record((writer, args, options))
            job.owner = Record(job)
            owners.append((job.owner, writer))
            return job
        return build

    class Executor(pairwise.Parallel):
        def __call__(self, tasks):
            if mode == 'handoff':
                pairs = list(kernel_replay_sources(tasks, executor=self))
                batch = parallel.BatchedCalls((job for job, _ in pairs), (ThreadingBackend(), 2))
                tasks = prepare_kernel_replay(batch, executor=self, original_tasks=[src for _, src in pairs]).items
            results = []
            for job in tasks:
                fn, args, options = copy(job)
                results.append(fn(*args, **options))
            return results

    monkeypatch.setattr(pairwise, 'delayed', delayed)
    monkeypatch.setattr(pairwise, 'Parallel', Executor)
    for drift in (False, True):
        if drift:
            writer = _replay_bindings(monkeypatch, 'installed')
            _rename_argument(monkeypatch, writer, 2, 'dense_output')
        for method, ref in (('decision_function', scores), ('predict', labels)):
            calls.clear()
            owners.clear()
            with kernel_replay(enabled=mode == 'scope'):
                np.testing.assert_array_equal(getattr(model, method)(query), ref)
            assert len(owners) == 2
            for (fn, args, options), original_writer in owners:
                assert fn is original_writer
                if drift:
                    with pytest.raises(TypeError, match='multiple values'):
                        fn(*args, **options)
            assert len(calls) == 2


def test_copy_protocol_errors_and_application_results():
    from dwd._kernel_replay import _iterable_task

    received = []
    error = ValueError('could not copy the source')
    token = object()

    class Source(list):
        def copy(self, arg):
            received.append(arg)
            return token

        def __copy__(self):
            received.append(self)
            raise error

    raw = Source()
    view = _iterable_task(raw, None)
    assert view.copy(10) is token
    with pytest.raises(ValueError) as failure:
        copy(view)
    assert failure.value is error
    assert received == [10, raw]

    plain = []
    for value in (plain, _iterable_task(plain, None)):
        with pytest.raises(TypeError) as failure:
            value.copy(10)
        assert 'argument' in str(failure.value)


def test_partial_record_iterator_copy_keeps_its_position():
    from dwd._kernel_replay import _iterable_task

    policy = SimpleNamespace(block=lambda value: ('adapted', value))
    iterator = _iterable_task(iter(['callable', 'args', 'options']), policy)
    unopened = copy(iterator)
    assert next(iterator) == ('adapted', 'callable')
    snapshot = copy(iterator)
    assert list(iterator) == list(snapshot) == ['args', 'options']
    assert list(unopened) == [('adapted', 'callable'), 'args', 'options']


def test_userlist_snapshot_preserves_native_constructor_calls_and_slice_order():
    from dwd._kernel_replay import _iterable_task

    events = []
    sentinel = object()
    error = ValueError('unavailable snapshot')

    class Record(UserList):
        def __new__(cls, entries):
            events.append('construct')
            if action == 'raise':
                raise error
            if action == 'sentinel':
                return sentinel
            if action == 'different':
                return unrelated
            return super().__new__(cls)

        def __init__(self, entries):
            if action != 'different':
                super().__init__(entries)

    class Step:
        def __index__(self):
            events.append('step')
            record.data = ['replacement']
            return -1

    policy = SimpleNamespace(block=lambda value: ('adapted', value))
    action = 'normal'
    unrelated = Record(['independent data'])
    record = Record(['fn', 'args', 'options'])
    view = _iterable_task(record, policy)
    events.clear()
    snapshot = view[::Step()]
    assert events == ['step', 'construct']
    assert list(snapshot) == ['options', 'args', ('adapted', 'fn')]
    assert list(snapshot.copy()) == list(snapshot)
    assert list(snapshot[::-1]) == [('adapted', 'fn'), 'args', 'options']
    assert record.data == ['replacement']
    for action in ('sentinel', 'different', 'raise'):
        for operation in (lambda: view.copy(), lambda: view[:]):
            events.clear()
            if action == 'raise':
                with pytest.raises(ValueError) as caught:
                    operation()
                assert caught.value is error
            else:
                assert operation() is (sentinel if action == 'sentinel' else unrelated)
            assert events == ['construct']


def test_slotted_userlist_keeps_its_native_key_and_storage_errors():
    from dwd._kernel_replay import _iterable_task

    record = _SlottedUserList(['writer', 'args', 'options'])
    view = _iterable_task(record, SimpleNamespace(block=lambda fn: ('adapted', fn)))
    events = []

    class Key:
        @property
        def __class__(self):
            events.append('class')
            return type(self)

        def __index__(self):
            events.append('index')
            return 0

    key = Key()
    assert record[key] == 'writer'
    native = events[:]
    events.clear()
    assert view[key] == ('adapted', 'writer')
    assert events == native
    for key in (object(), slice(object()), slice(None, None, 0)):
        with pytest.raises((ValueError, TypeError)) as reference:
            record[key]
        with pytest.raises(type(reference.value)) as observed:
            view[key]
        assert str(observed.value) == str(reference.value)
    del record.data
    for operation in (lambda item: item[:], lambda item: item.copy()):
        with pytest.raises(AttributeError) as reference:
            operation(record)
        with pytest.raises(AttributeError) as observed:
            operation(view)
        assert str(observed.value) == str(reference.value)


class _TraceList(list, ABC):
    pass


class _TraceMeta(type):
    pass


class _LabeledList(list, metaclass=_TraceMeta):
    pass


@pytest.mark.parametrize('mode', ('scope', 'handoff'))
@pytest.mark.parametrize('base,inherited', (
    (list, False), (list, True), (UserList, False), (UserList, True), (deque, False), (deque, True),
    (_TraceList, False), (_LabeledList, False),
))
def test_saved_model_forwards_callable_from_native_snapshot(monkeypatch, threaded_metric_model, mode, base, inherited):
    model, query, scores, labels, calls = threaded_metric_model
    model = pickle.loads(pickle.dumps(model))

    class TraceRecord(base):
        pass

    kind = TraceRecord if inherited else base
    originals = []
    trace_key = UUID(int=42)

    def delayed(writer):
        def build(*args, **options):
            record = kind((writer, args, options))
            if hasattr(record, '__dict__'):
                vars(record).update({7: 'worker', trace_key: 'request'})
            originals.append((record, writer))
            return record
        return build

    class Executor(pairwise.Parallel):
        def __call__(self, jobs):
            if mode == 'handoff':
                sources = []
                def capture():
                    for record, token in kernel_replay_sources(jobs, executor=self):
                        if drift:
                            assert token is not None
                        sources.append(token)
                        yield record
                batch = parallel.BatchedCalls(capture(), (ThreadingBackend(), 2))
                jobs = prepare_kernel_replay(batch, executor=self, original_tasks=sources).items
            result = []
            for job in jobs:
                snapshot = make_snapshot(job)
                if base is not deque:
                    # Forward the callable extracted with normal list operations.
                    snapshot = snapshot[:] if slice_again else snapshot
                    fn = snapshot.pop(0)
                    args, options = snapshot
                else:
                    snapshot.reverse()
                    fn, args, options = snapshot.pop(), snapshot.pop(), snapshot.pop()
                raw, writer = originals.pop(0)
                assert len(raw) == 3 and raw[0] is writer
                assert raw[1] is args and raw[2] is options
                result.append(fn(*args, **options))
            return result

    monkeypatch.setattr(pairwise, 'Parallel', Executor)
    monkeypatch.setattr(pairwise, 'delayed', delayed)
    for drift in (False, True):
        if drift:
            writer = _replay_bindings(monkeypatch, 'installed')
            _rename_argument(monkeypatch, writer, 2, 'dense_output')
        for make_snapshot in (lambda job: job.copy(), copy):
            for method, reference, slice_again in (('decision_function', scores, False), ('predict', labels, True)):
                calls.clear()
                with kernel_replay(enabled=drift and mode == 'scope'):
                    np.testing.assert_array_equal(getattr(model, method)(query), reference)
                assert calls == [(2, (('alpha', 1), ('dense_output', False)))] * 2
                assert not originals


@pytest.mark.parametrize('kind', (UserList, _TraceList))
def test_shallow_snapshot_preserves_native_metadata_key_callbacks(kind):
    from dwd._kernel_replay import _iterable_task

    calls = []

    class NumericKey(int):
        def __hash__(self):
            calls.append('hash')
            return hash('data')

    class ApplicationKey(NumericKey):
        __hash__ = NumericKey.__hash__

        def __eq__(self, other):
            calls.append('compare')
            return False

    policy = SimpleNamespace(block=lambda fn: ('prepared', fn))
    for key in (NumericKey(7), ApplicationKey(7)):
        record = kind(('writer', (), {}))
        vars(record)[key] = 'metadata'
        calls.clear()
        assert copy(record).pop(0) == 'writer'
        expected = calls[:]
        calls.clear()
        assert copy(_iterable_task(record, policy)).pop(0) == ('prepared', 'writer')
        assert calls == expected


def test_metadata_snapshot_removes_the_selected_callable_once():
    from dwd._kernel_replay import _iterable_task

    observed = []
    class Index:
        def __index__(self):
            observed.append('index')
            return -3

    class Record(UserList):
        pass

    policy = SimpleNamespace(block=lambda value: ('adapted', value))
    for snapshot in (copy, lambda item: item.copy(), lambda item: item[:]):
        record = Record(['writer', 'args', 'options'])
        vars(record)[UUID(int=42)] = 'request'
        scoped = snapshot(_iterable_task(record, policy))
        observed.clear()
        assert scoped.pop(Index()) == ('adapted', 'writer')
        assert observed == ['index']
        assert list(scoped) == ['args', 'options']
        assert record.data == ['writer', 'args', 'options']

    class SelectedPop(UserList):
        def pop(self, key):
            observed.append(key)
            return self.data[0]

    custom = SelectedPop(['writer', 'args', 'options'])
    vars(custom)[UUID(int=42)] = 'request'
    observed.clear()
    assert copy(_iterable_task(custom, policy)).pop('selected') == 'writer'
    assert observed == ['selected']


def test_snapshot_constructor_leaves_borrowed_storage_original():
    from dwd._kernel_replay import _iterable_task

    writer = object()
    borrowed = [writer, (), {}]

    class Borrowed(UserList):
        def __init__(self, entries):
            self.data = borrowed

    source = Borrowed(borrowed)
    view = _iterable_task(source, SimpleNamespace(block=lambda value: ('adapted', value)))
    for snapshot in (view.copy(), view[:]):
        assert tuple(snapshot) == (('adapted', writer), (), {})
        assert source.data is borrowed and borrowed[0] is writer


@pytest.mark.parametrize('take_snapshot', (lambda job: job.copy(), lambda job: job[:]))
def test_userlist_constructor_setter_preserves_independent_writer(take_snapshot):
    from dwd._kernel_replay import _iterable_task

    calls = []

    def writer(value):
        calls.append(value)
        return value

    owner = UserList((writer, (7,), {}))

    class SharedStorage:
        def __set__(self, instance, value):
            vars(instance)['data'] = owner.data

    class Record(UserList):
        data = SharedStorage()

    source = object.__new__(Record)
    vars(source)['data'] = list(owner.data)
    assert take_snapshot(source).data is owner.data
    policy = SimpleNamespace(block=lambda fn: lambda value: fn(-value))
    fn, args, options = take_snapshot(_iterable_task(source, policy))
    assert fn(*args, **options) == -7
    original, args, options = owner
    assert original is source[0] is writer
    assert original(*args, **options) == 7
    assert calls == [-7, 7]


@pytest.mark.parametrize('entries', (['independent', (), {}], ['args', 'writer', {}], ['writer', (), {}, 'extra']))
def test_tracing_constructor_can_return_an_unrelated_record(entries):
    from dwd._kernel_replay import _iterable_task

    class Record(UserList):
        def __new__(cls, *args):
            return other

        def __init__(self, *args):
            pass

    source, other = object.__new__(Record), object.__new__(Record)
    source.data = ['writer', (), {}]
    other.data = entries
    vars(source)[UUID(int=7)] = 'request'
    view = _iterable_task(source, SimpleNamespace(block=lambda fn: ('prepared', fn)))
    assert view.copy() is other
    assert view[:] is other


def test_bound_copy_after_removing_writer_copies_remaining_operands():
    from dwd._kernel_replay import _iterable_task

    source = UserList(('writer', (), {}))
    view = _iterable_task(source, SimpleNamespace(block=lambda fn: ('prepared', fn)))
    take_snapshot, pop = view.copy, view.pop
    assert pop(0) == ('prepared', 'writer')
    remaining = take_snapshot()
    assert type(remaining) is UserList and list(remaining) == [(), {}]
    assert pop(i=0) is remaining[0] and pop() is remaining[1]
    assert not source


@pytest.mark.parametrize('take_snapshot', (copy, lambda job: job.copy(), lambda job: job[:]))
def test_snapshot_can_consume_source_after_capturing_writer(take_snapshot):
    from dwd._kernel_replay import _iterable_task

    view = None
    observed = []

    class TraceRecord(UserList):
        def __init__(self, entries):
            super().__init__(entries)
            if view is not None:
                observed.append(view.pop(0))

        def __copy__(self):
            return type(self)(self)

    def writer():
        return 7

    source = TraceRecord((writer, (), {}))
    view = _iterable_task(source, SimpleNamespace(block=lambda fn: ('prepared', fn)))
    snapshot = take_snapshot(view)
    assert observed == [('prepared', writer)]
    assert list(source) == [(), {}]
    assert snapshot.pop(0) == ('prepared', writer)
    assert list(snapshot) == [(), {}]


@pytest.mark.parametrize('mode', ('scope', 'handoff', 'callable'))
@pytest.mark.parametrize('take_snapshot', (lambda job: job.copy(), lambda job: job[:]))
@pytest.mark.parametrize('edit', (False, True))
def test_saved_model_uses_snapshot_owned_operands(monkeypatch, threaded_metric_model, mode, take_snapshot, edit):
    model, query, scores, labels, calls = threaded_metric_model
    model = pickle.loads(pickle.dumps(model))
    metric = pairwise.kernel_metrics()['linear']
    originals = []
    snapshotting = False

    def edited_metric(left, right, **options):
        return -metric(left, right, **options)

    class TraceRecord(UserList):
        def __init__(self, entries):
            fn, args, options = entries
            super().__init__((fn, list(args), dict(options)))
            if snapshotting and edit:
                self.data[1][0] = edited_metric
                self.data[2]['dense_output'] = True

    def delayed(fn):
        def build(*args, **options):
            record = TraceRecord((fn, args, options))
            originals.append(record)
            return record
        return build

    class Executor(pairwise.Parallel):
        def __call__(self, jobs):
            nonlocal snapshotting
            sources = []
            if mode != 'scope':
                def capture(records):
                    for job, token in kernel_replay_sources(records, executor=self):
                        sources.append(token)
                        yield job
                batch = parallel.BatchedCalls(capture(jobs), (ThreadingBackend(), 2))
                if mode == 'handoff':
                    batch = prepare_kernel_replay(batch, executor=self, original_tasks=sources)
                jobs = batch.items
            results = []
            for i, job in enumerate(jobs):
                source = originals[i]
                if mode == 'callable':
                    assert job is source
                original_fn, original_args, original_options = source
                snapshotting = True
                try:
                    snapshot = take_snapshot(job)
                finally:
                    snapshotting = False
                fn = snapshot.pop(0)
                args, options = snapshot
                assert args is not original_args and options is not original_options
                assert source[0] is original_fn and source[1] is original_args and source[2] is original_options
                assert all(a is b for a, b in zip(args[1:], original_args[1:], strict=True))
                assert original_args[0] is metric and original_options['dense_output'] is False
                assert args[0] is (edited_metric if edit else metric) and options['dense_output'] is edit
                if mode == 'callable':
                    assert fn is original_fn
                    fn = prepare_kernel_replay_callable(fn, executor=self, source=sources[i])
                results.append(fn(*args, **options))
            return results

    monkeypatch.setattr(pairwise, 'Parallel', Executor)
    monkeypatch.setattr(pairwise, 'delayed', delayed)
    reference = {}
    for drift in (False, True):
        if drift:
            writer = _replay_bindings(monkeypatch, 'installed')
            _rename_argument(monkeypatch, writer, 2, 'dense_output')
        for method, fitted in (('decision_function', scores), ('predict', labels)):
            originals.clear()
            calls.clear()
            with kernel_replay(enabled=drift and mode == 'scope'):
                result = getattr(model, method)(query)
            if drift:
                np.testing.assert_array_equal(result, reference[method])
            else:
                reference[method] = result
                if edit:
                    assert not np.array_equal(result, fitted)
                else:
                    np.testing.assert_array_equal(result, fitted)
            assert len(originals) == 2
            assert calls == [(2, (('alpha', 1), ('dense_output', edit)))] * 2


@pytest.mark.parametrize('custom', ('backing', 'dictionary', 'copy_code', 'copy_binding', 'reported_class', 'allocator'))
def test_shallow_userlist_snapshot_leaves_another_owners_writer_original(monkeypatch, custom):
    from dwd._kernel_replay import _iterable_task

    writer = object()
    other = UserList((writer, (), {}))
    source = UserList(other.data)

    class BorrowedSlice(list):
        def __getitem__(self, key):
            return other.data if type(key) is slice and key == slice(None) else super().__getitem__(key)

    class TracedDictionary(dict):
        def __getitem__(self, key):
            return BorrowedSlice(other.data) if key == 'data' else super().__getitem__(key)

    if custom == 'backing':
        source.data = BorrowedSlice(other.data)
    elif custom == 'dictionary':
        source.__dict__ = TracedDictionary(vars(source))
        assert type(source.data) is list
    elif custom in ('copy_code', 'copy_binding'):
        source.owner = other

        def copy_owner(self):
            return self.owner

        if custom == 'copy_code':
            monkeypatch.setattr(UserList.__copy__, '__code__', copy_owner.__code__)
        else:
            monkeypatch.setattr(UserList, '__copy__', copy_owner)
    elif custom == 'allocator':
        from dwd import _kernel_replay

        class Record(UserList):
            pass

        source = Record(other.data)
        other = Record(other.data)
        # Exercise a changed base allocator on an isolated class. Assigning
        # __new__ on UserList itself can permanently change its native type slot.
        monkeypatch.setattr(_kernel_replay, 'UserList', Record)
        Record.__new__ = staticmethod(lambda cls, *entries: other)
    else:
        class Allocator:
            def __new__(cls):
                return other

        class Record(UserList):
            @property
            def __class__(self):
                return Allocator

        source = Record(other.data)
        other = Record(other.data)

    policy = SimpleNamespace(block=lambda value: ('adapted', value))
    native = copy(source)
    assert native[0] is writer and other[0] is writer
    snapshot = copy(_iterable_task(source, policy))
    assert tuple(snapshot) == (('adapted', writer), (), {})
    assert source[0] is writer and other[0] is writer
    if custom == 'allocator':
        view = _iterable_task(source, policy)
        for snapshot in (view.copy(), view[:]):
            assert tuple(snapshot) == (('adapted', writer), (), {})
            assert other[0] is writer
