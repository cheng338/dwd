"""Fitted class representatives and public prediction arrays survive transfer."""
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import gc
from io import BytesIO
import os
import pickle
from threading import Barrier, Event, Thread
import weakref

import joblib
from joblib import Parallel, delayed, parallel_config
import numpy as np
import pytest
from sklearn.frozen import FrozenEstimator
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import make_pipeline

from dwd.gen_dwd import GenDWD
from dwd.gen_kern_dwd import KernGDWD
from dwd.kern_md import KernMD
from dwd.labels import preserve_class_labels
from dwd.model_selection import fit_shared_fold_search


def _round_trip(value, method):
    if method == 'deepcopy':
        return deepcopy(value)
    if method == 'joblib':
        buf = BytesIO()
        joblib.dump(value, buf)
        buf.seek(0)
        return joblib.load(buf)
    return pickle.loads(pickle.dumps(value, protocol=method))


def _train(model, scalar=np.str_):
    X = np.tile([-2., 2.], 8).reshape(-1, 1)
    y = np.fromiter((scalar('word' if row < 0 else 'word\0') for row in X[:, 0]), dtype=object)
    return model.fit(X, y)


def _observe(values):
    return [(type(v), str.__getitem__(v, slice(None))) for v in values]


@pytest.mark.parametrize('method', [4, 5, 'deepcopy', 'joblib'])
@pytest.mark.parametrize('factory', [KernMD, GenDWD, KernGDWD])
def test_fitted_classes_and_predictions_round_trip(factory, method):
    model = _round_trip(_train(factory()), method)
    X = np.array([[-2.], [2.]])
    expected = [(np.str_, 'word'), (np.str_, 'word\0')]
    assert _observe(model.classes_) == _observe(model.predict(X)) == expected
    assert model.score(X, ['word', 'word\0']) == 1.
    result = model.predict(X)[::-1].copy()
    assert result.shape == (2,) and result.dtype == object
    assert _observe(_round_trip(result, method)) == expected[::-1]


@pytest.mark.parametrize('scalar', [np.str_, np.bytes_])
def test_mixed_native_and_boxed_text_preserves_scalar_types_and_array_order(scalar):
    base = str if scalar is np.str_ else bytes
    native = 'word' if base is str else b'word'
    with_nul = native + ('\0' if base is str else b'\0')
    values = np.fromiter((native, scalar(with_nul)), dtype=object)
    labels = preserve_class_labels(values)
    result = labels[[0, 1, 1, 0]].reshape((2, 2)).T
    for method in (4, 5, 'joblib', 'deepcopy'):
        restored = _round_trip(result, method)
        assert restored.shape == (2, 2) and restored.flags.f_contiguous
        assert [(type(v), base.__getitem__(v, slice(None))) for v in restored.flat] == [
            (base, native), (scalar, with_nul), (scalar, with_nul), (base, native)]
        assert restored[0, 1] is restored[1, 0]
    assert type(np.asarray(labels)) is np.ndarray and np.shares_memory(labels, values)


@pytest.mark.parametrize('y', [np.array([0, 1], dtype='int16'), np.array(['a', 'b']),
                               np.array(['a', 'a\0'], dtype=object),
                               np.fromiter((np.str_('a'), np.str_('b')), dtype=object)])
def test_ordinary_classes_and_predictions_remain_plain_ndarrays(y):
    X = np.array([[-1.], [1.]])
    assert preserve_class_labels(y) is y
    model = KernMD().fit(X, y)
    assert type(model.classes_) is type(model.predict(X)) is np.ndarray
    assert model.predict(X).dtype == y.dtype


class _StatefulText(np.str_):
    __slots__ = ('peer', 'shared', '__dict__')


def test_passive_subclass_and_shared_state_survive_copying():
    first, second = _StatefulText('first'), _StatefulText('second\0')
    shared = ['metadata']
    first.peer, second.peer = second, first
    first.shared = second.shared = shared
    first.dictionary_link = first
    labels = preserve_class_labels(np.fromiter((first, second, second), dtype=object))
    for how in (4, 5, 'deepcopy', 'joblib'):
        restored, metadata = _round_trip((labels, shared), how)
        assert all(type(v) is _StatefulText for v in restored)
        assert restored[1] is restored[2] is restored[0].peer
        assert restored[1].peer is restored[0].dictionary_link is restored[0]
        assert restored[0].shared is restored[1].shared is metadata
        assert str.__getitem__(restored[1], slice(None)) == 'second\0'


def test_completed_legacy_state_rebinds_lossless_predictions():
    model = _train(KernMD())
    state = model.__getstate__().copy()
    state['classes_'] = np.asarray(state['classes_']).copy()
    legacy = KernMD.__new__(KernMD)
    legacy.__setstate__(state)
    assert _observe(_round_trip(legacy, 4).classes_) == _observe(model.classes_)


class _CustomReduction(np.str_):
    def __reduce__(self):
        return type(self), (str.__getitem__(self, slice(None)),)

    def __deepcopy__(self, memo):
        return type(self)(str.__getitem__(self, slice(None)))


def test_custom_reduction_and_nested_application_state():
    item = _CustomReduction('custom\0')
    explicit = np.fromiter((np.str_('boxed\0'), item), dtype=object)
    for how in (4, 5, 'deepcopy', 'joblib'):
        restored = _round_trip(preserve_class_labels(explicit), how)
        assert _observe(restored) == [(np.str_, 'boxed\0'), (_CustomReduction, 'custom\0')]

    first, second = _StatefulText('first'), _StatefulText('second\0')
    cycle = []
    cycle.append(cycle)
    first.shared = {'link': (cycle, [second])}
    nested = preserve_class_labels(np.fromiter((first, second), dtype=object))
    with pytest.raises(ValueError, match='nested state value'):
        pickle.dumps(nested)


def test_passive_scalar_rejects_mapped_object_state_locally(tmp_path):
    label = _StatefulText('before\0')
    mapped = np.memmap(tmp_path / 'objects', mode='w+', dtype=object, shape=(1,))
    try:
        label.shared = np.asarray(mapped)
        labels = preserve_class_labels(np.fromiter((label,), dtype=object))
        with pytest.raises(ValueError, match='externally backed object-array'):
            pickle.dumps(labels)
    finally:
        del label.shared
        mapped._mmap.close()


def test_fitted_feature_names_keep_complete_payload_after_transport():
    pd = pytest.importorskip('pandas')
    columns = pd.Index(np.fromiter((np.str_('feature'), np.str_('feature\0')), dtype=object), dtype=object)
    X = pd.DataFrame([[-2., -1.], [2., 1.]] * 3, columns=columns)
    y = np.fromiter((np.str_('word'), np.str_('word\0')) * 3, dtype=object)
    model = _round_trip(KernMD().fit(X, y), 'joblib')
    assert list(model.feature_names_in_) == ['feature', 'feature\0']
    assert _observe(model.predict(X)) == _observe(y)
    with pytest.raises(ValueError, match='feature names'):
        model.predict(X.iloc[:, ::-1])


def _worker_pid(estimator, X, y):
    return os.getpid()


@pytest.mark.parametrize('fit', [GridSearchCV.fit, fit_shared_fold_search])
def test_frozen_sklearn_search_and_returned_joblib_results(fit):
    model = _train(KernMD())
    X = np.tile([-2., 2.], 8).reshape(-1, 1)
    truth = np.array(['word', 'word\0'] * 8, dtype=object)
    with parallel_config(backend='loky', inner_max_num_threads=1):
        for jobs in (1, 2):
            search = GridSearchCV(make_pipeline(FrozenEstimator(model)), {}, cv=KFold(2), n_jobs=jobs,
                                  scoring={'accuracy': 'accuracy', 'pid': _worker_pid},
                                  refit='accuracy', error_score='raise')
            fit(search, X, truth)
            assert search.best_score_ == search.score(X, truth) == 1.
            pids = [search.cv_results_[f'split{i}_test_pid'][0] for i in (0, 1)]
            assert all((pid == os.getpid()) == (jobs == 1) for pid in pids)
        prediction, trained = Parallel(n_jobs=2)(
            (delayed(model.predict)(X[:2]), delayed(_train)(KernMD())))
    assert _observe(prediction) == _observe(trained.classes_) == _observe(model.classes_)


class _TrackedText(np.str_):
    pass


def test_weak_scalar_memo_lifetime_and_distinct_equal_labels():
    from dwd import _label_array

    first = _TrackedText('same\0')
    second = _TrackedText('same\0')
    first.tag, second.tag = 1, 2
    assert first == second and first is not second
    labels = preserve_class_labels(np.fromiter((first, second), dtype=object))
    for how in (4, 5, 'joblib', 'deepcopy'):
        a, b = _round_trip((labels, labels[::-1]), how)
        assert a[0] is b[1] and a[1] is b[0] and a[0] is not a[1]
        assert [item.tag for item in a] == [1, 2]
    writer = pickle.Pickler(BytesIO(), protocol=5)
    writer.dump(labels)
    key = id(first)
    original = weakref.ref(first)
    proxy = weakref.ref(_label_array._text_proxies[key])
    del first, labels
    gc.collect()
    assert proxy() is not None and original() is not None
    writer.clear_memo()
    gc.collect()
    assert proxy() is original() is None and key not in _label_array._text_proxies


def test_concurrent_serializations_preserve_independent_memos():
    first, second = _TrackedText('first'), _TrackedText('second\0')
    labels = preserve_class_labels(np.fromiter((first, second), dtype=object))
    barrier = Barrier(4)

    def save(mode):
        barrier.wait(timeout=20)
        for _ in range(10):
            a, b = _round_trip((labels, labels[::-1]), mode)
            assert a[0] is b[1] and a[1] is b[0]
        return a

    with ThreadPoolExecutor(4) as pool:
        restored = list(pool.map(save, [4, 5, 'joblib', 'deepcopy']))
    assert len({id(labels[0]) for labels in restored}) == 4


class _Token:
    def __init__(self, value):
        self.value = value

    def __lt__(self, other):
        return self.value < other.value


@dataclass(order=True, unsafe_hash=True)
class _ClassCode:
    value: int
    notes: list = field(default_factory=list, compare=False)


@pytest.mark.parametrize('kind', [_Token, _ClassCode])
def test_custom_label_objects_use_the_outer_serializer_and_its_memo(kind):
    X = np.array([[-2.], [2.]] * 4)
    first, second = kind(1), kind(2)
    model = KernMD().fit(X, np.fromiter((first, second) * 4, dtype=object))
    for how in (4, 5, 'joblib', 'deepcopy'):
        restored, returned, external = _round_trip((model, model.predict(X[:2]), second), how)
        assert type(external) is kind
        assert returned[1] is external is restored.classes_[1] is restored.predict(X[:2])[1]
        if kind is _ClassCode:
            external.notes.append('observed')
            assert restored.classes_[1].notes == returned[1].notes == ['observed']


def _pickle_in_forked_child(event):
    label = _TrackedText('child\0')
    array = preserve_class_labels(np.fromiter((label,), dtype=object))
    first, second = _round_trip((array, array.copy()), 5)
    if first[0] is second[0]:
        event.set()


@pytest.mark.skipif(not hasattr(os, 'fork'), reason='requires POSIX fork')
def test_fork_while_other_parent_thread_owns_scalar_lock():
    from multiprocessing import get_context
    from dwd import _label_array

    locked, release = Event(), Event()

    def hold():
        with _label_array._text_lock:
            locked.set()
            release.wait(30)

    context = get_context('fork')
    done = context.Event()
    child = context.Process(target=_pickle_in_forked_child, args=(done,))
    thread = Thread(target=hold)
    thread.start()
    try:
        assert locked.wait(10)
        child.start()
        assert done.wait(10)
    finally:
        release.set()
        thread.join(10)
        if child.pid is not None:
            child.join(3)
            if child.is_alive():
                child.kill()
                child.join(5)
    assert child.exitcode == 0
