import json
import os
import subprocess
import sys
from collections import OrderedDict
from copyreg import dispatch_table
from functools import partial
from pathlib import Path
from pickle import HIGHEST_PROTOCOL

import numpy as np
import pytest
from joblib import parallel_config
from joblib._parallel_backends import LokyBackend
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import f1_score, make_scorer
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.tree import DecisionTreeClassifier

from dwd.kern_md import KernMD
from dwd.model_selection import fit_shared_fold_search


def test_plain_containers_keep_nested_fold_buffer_references():
    from dwd.model_selection import _portable_fold_pickle, _restore_fold_buffers

    class Label(np.str_):
        pass

    label = Label('positive\0')
    array = np.arange(4)
    rows = [OrderedDict(values=(label, [array, label]))]
    buffers = []
    data = _portable_fold_pickle(rows, HIGHEST_PROTOCOL, buffers, share_text=True)
    restored, = _restore_fold_buffers(data, buffers)
    first, (numeric, second) = restored['values']
    assert type(restored) is OrderedDict
    assert first is second is label and numeric is array


def test_fold_buffer_lookup_preserves_refusal_for_unhashable_label_class():
    from dwd.model_selection import _OpaqueFoldText, _portable_fold_pickle

    class ApplicationType(type):
        __hash__ = None

    class ApplicationLabel(np.str_, metaclass=ApplicationType):
        pass

    # The text reducer owns the existing refusal for an unsupported subclass.
    with pytest.raises(_OpaqueFoldText, match='Cannot preserve this NumPy text subclass'):
        _portable_fold_pickle([ApplicationLabel('positive\0')], HIGHEST_PROTOCOL, [], share_text=True)


def _shared_positive(estimator, X, y, positive):
    return float(any(label is positive for label in y))


def _select_by_identity(estimator, X, y, representative):
    return .5 if estimator.validate else float(any(label is representative for label in y))


@pytest.mark.parametrize('scalar,ordinary,terminated', [(np.str_, 'neg', 'pos\0'),
                                                       (np.bytes_, b'neg', b'pos\0')])
@pytest.mark.parametrize('rebatch', ['stock', 'retained', 'shallow', 'reordered-keywords'])
def test_mixed_boxed_label_identity_selects_actual_fold_candidate(monkeypatch, scalar, ordinary, terminated, rebatch):
    from joblib.parallel import BatchedCalls

    if rebatch != 'stock':
        owner = sys.modules[GridSearchCV.__module__]
        class RebatchingParallel(owner.Parallel):
            def _dispatch(self, batch):
                items = list(batch.items)
                if rebatch in ('shallow', 'reordered-keywords'):
                    items = [(f, tuple(list(args)), dict(kw) if rebatch == 'shallow' else dict(reversed(kw.items())))
                             for f, args, kw in items]
                rebuilt = BatchedCalls(items, self._backend.get_nested_backend(),
                                       self._reducer_callback, self._pickle_cache)
                return super()._dispatch(rebuilt)

        monkeypatch.setattr(owner, 'Parallel', RebatchingParallel)
    negative, positive = scalar(ordinary), scalar(terminated)
    y = np.fromiter([negative, positive] * 8, dtype=object)
    X = np.arange(len(y))[:, None]
    scores = {'selection': partial(_select_by_identity, representative=negative),
              'positive': partial(_shared_positive, positive=positive), 'pid': _worker}
    grid = GridSearchCV(FunctionTransformer(), {'validate': [True, False]}, cv=KFold(2), n_jobs=2,
                        scoring=scores, refit='selection', error_score='raise')
    with parallel_config(backend='loky', inner_max_num_threads=1):
        fit_shared_fold_search(grid, X, y)
    for split in range(2):
        np.testing.assert_array_equal(grid.cv_results_[f'split{split}_test_selection'], [.5, 1.])
        np.testing.assert_array_equal(grid.cv_results_[f'split{split}_test_positive'], [1., 1.])
        assert np.all(grid.cv_results_[f'split{split}_test_pid'] != os.getpid())
    assert grid.best_index_ == 1
    assert grid.score(X, y) == 1.


def test_shallow_rebatch_matches_only_the_original_call_and_values():
    from dwd import model_selection as helper
    from joblib.parallel import BatchedCalls

    class Value:
        def __eq__(self, other):
            raise AssertionError('application equality ran')

        def __hash__(self):
            raise AssertionError('application hashing ran')

    class Name(str):
        __hash__ = str.__hash__

        def __eq__(self, other):
            raise AssertionError('application key equality ran')

    a, b = Value(), Value()
    args, kwargs = (a, b), {'first': a, 'second': b}
    batch = BatchedCalls([(_worker, args, kwargs)], (None, 1))
    worker = helper._WorkerSearchBatch(batch, None, None, None)
    worker.allow_rebatch = True
    pool = helper._SubmissionPool(None)
    pool.batches[id(batch)] = worker
    for fn, pos, named in ((_select_by_identity, args, kwargs), (_worker, (b, a), kwargs),
                           (_worker, (Value(), b), kwargs), (_worker, args, {'first': b, 'second': a}),
                           (_worker, args, {'first': a, 'renamed': b}),
                           (_worker, args, {Name('first'): a, 'second': b})):
        changed = BatchedCalls([(fn, pos, named)], (None, 1))
        assert pool.adapt(changed, changed) is changed
    same = BatchedCalls([(_worker, tuple(list(args)), dict(reversed(kwargs.items())))], (None, 1))
    assert pool.adapt(same, same).batch is same
    worker.allow_rebatch = False
    assert pool.adapt(same, same) is same


def _worker(estimator, X, y):
    return os.getpid()


def _array_score(estimator, X, y, option):
    return option[0]


def test_object_array_keeps_registered_inside_joblib_array_reducer(monkeypatch):
    option = np.asarray([1], dtype=object)

    def reduce_array(value):
        if value is option:
            value = np.asarray([9], dtype=object)
        return value.__reduce_ex__(5)

    monkeypatch.setitem(dispatch_table, np.ndarray, reduce_array)
    X = np.tile([-1., 1.], 8)[:, None]
    y = np.arange(16) % 2
    scoring = partial(_array_score, option=option)
    grid = GridSearchCV(KernMD(), {}, cv=KFold(2), n_jobs=2, scoring=scoring, refit=False, error_score='raise')
    with parallel_config(backend='loky', inner_max_num_threads=1):
        fit_shared_fold_search(grid, X, y)
    for split in range(2):
        assert grid.cv_results_[f'split{split}_test_score'][0] == 9.


def test_multiprocessing_can_restore_local_passive_feature_labels():
    class LocalText(np.str_):
        pass

    key = LocalText('right\0')
    key.tag = lambda: 1
    y = np.tile([0, 1], 8)
    X = [{key: 1} if label else {'left': 1} for label in y]
    model = make_pipeline(DictVectorizer(), DecisionTreeClassifier(random_state=1))
    grid = GridSearchCV(model, {}, cv=KFold(2), n_jobs=2, error_score='raise')
    with parallel_config(backend='multiprocessing'):
        fit_shared_fold_search(grid, X, y)
    for split in range(2):
        assert grid.cv_results_[f'split{split}_test_score'][0] == 1.
    assert grid.score(X, y) == 1.


def _stock_process_search(backend):
    # The only boxed text in the supplied search is its scorer option.
    X = np.tile([-2., 2.], 8)[:, None]
    y = np.asarray(['neg', 'pos\0'] * 8, dtype=object)
    scoring = {'f1': make_scorer(f1_score, pos_label=np.str_('pos\0')), 'pid': _worker}
    grid = GridSearchCV(KernMD(), {}, cv=KFold(2), n_jobs=2, scoring=scoring, refit='f1', error_score='raise')
    with parallel_config(backend=backend):
        fit_shared_fold_search(grid, X, y)
    for split in range(2):
        assert grid.cv_results_[f'split{split}_test_f1'][0] == 1.
        assert grid.cv_results_[f'split{split}_test_pid'][0] != os.getpid()
    assert grid.score(X, y) == 1.


def test_scorer_reaches_the_real_queue_through_a_submission_observer():
    class Observe(LokyBackend):
        def submit(self, batch, callback=None):
            self.sizes.append(len(batch.items))
            return super().submit(batch, callback=callback)

    backend = Observe()
    backend.sizes = []
    _stock_process_search(backend)
    assert backend.sizes == [1, 1]


@pytest.mark.parametrize('backend', ['loky', 'multiprocessing'])
def test_configured_scorer_stdlib_process_serializer(backend):
    script = """
import json, sys
sys.path[:] = json.loads(sys.argv[1])
from joblib.externals.loky.backend.reduction import set_loky_pickler
from test_configured_fold_arguments import _stock_process_search
set_loky_pickler('pickle')
_stock_process_search(sys.argv[2])
"""
    paths = [str(Path(__file__).resolve().parent), *sys.path]
    result = subprocess.run([sys.executable, '-IB', '-X', 'faulthandler', '-c', script, json.dumps(paths), backend],
                            capture_output=True, text=True, errors='replace', timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr


class _MetadataClassifier(ClassifierMixin, BaseEstimator):
    def fit(self, X, y, *, token, rows):
        token, = token
        self.classes_ = np.unique(y)
        self.token_ = token
        self.shared_ = all(value is token for value in rows)
        return self


class _MetadataScorer:
    def __init__(self, token):
        self.token = token

    def __call__(self, estimator, X, y):
        return float(estimator.shared_ and self.token is estimator.token_
                     and self.token.endswith(b'\0'))


def test_queue_reducer_preserves_payload_and_alias_across_fit_metadata():
    token = np.bytes_(b'yes\0')
    calls = []

    def reduce_scorer(value):
        calls.append(value)
        return _MetadataScorer, (value.token,)

    scorer = _MetadataScorer(token)
    backend = LokyBackend(forward_reducers={_MetadataScorer: reduce_scorer})
    X = np.arange(16)[:, None]
    y = np.arange(16) % 2
    rows = np.fromiter([token] * len(X), dtype=object)
    grid = GridSearchCV(_MetadataClassifier(), {}, cv=KFold(2), n_jobs=2, scoring=scorer, error_score='raise')
    with parallel_config(backend=backend, inner_max_num_threads=1):
        fit_shared_fold_search(grid, X, y, token=(token,), rows=rows)
    for split in range(2):
        assert grid.cv_results_[f'split{split}_test_score'][0] == 1.
    assert grid.score(X, y) == 1.
    assert calls == [scorer, scorer]


@pytest.mark.parametrize('multi', [False, True])
def test_configured_scorer_keeps_boxed_positive(multi):
    X = np.tile([-2., 2.], 8)[:, None]
    positive = np.str_('pos\0')
    y = np.asarray(['neg', positive] * 8, dtype=object)
    metric = make_scorer(f1_score, pos_label=positive)
    scoring = ({'f1': metric, 'identity': partial(_shared_positive, positive=positive), 'pid': _worker}
               if multi else metric)
    grid = GridSearchCV(KernMD(), {}, scoring=scoring, refit='f1' if multi else True,
                        cv=KFold(2), n_jobs=2, error_score='raise')
    with parallel_config(backend='loky', inner_max_num_threads=1):
        for _ in range(2):
            fit_shared_fold_search(grid, X, y)
            for split in range(2):
                assert grid.cv_results_[f'split{split}_test_' + ('f1' if multi else 'score')][0] == 1.
                if multi:
                    assert grid.cv_results_[f'split{split}_test_identity'][0] == 1.
                    assert grid.cv_results_[f'split{split}_test_pid'][0] != os.getpid()
            assert grid.score(X, y) == 1.


@pytest.mark.parametrize('configured', ['estimator', 'grid'])
@pytest.mark.parametrize('frozen', [False, True])
def test_configured_vectorizer_keeps_boxed_vocabulary(configured, frozen):
    y = np.tile([0, 1], 8)
    positive = np.str_('right\0')
    if frozen:
        X = [{'left': 1, 'right\0': 1} if label else {'left': 1} for label in y]
        def vectorizer(key):
            return FrozenEstimator(DictVectorizer(sort=False).fit([{'left': 1, key: 1}]))
    else:
        X = ['right\0' if label else 'left\0' for label in y]
        def vectorizer(key):
            return CountVectorizer(vocabulary={key: 0}, token_pattern=r'(?u)\S+', lowercase=False)
    model = make_pipeline(vectorizer(positive), DecisionTreeClassifier(random_state=1))
    step, _ = model.steps[0]
    params = {step: [vectorizer(positive), vectorizer('right\0')]} if configured == 'grid' else {}
    grid = GridSearchCV(model, params, cv=KFold(2), n_jobs=2, error_score='raise')
    with parallel_config(backend='loky', inner_max_num_threads=1):
        fit_shared_fold_search(grid, X, y)
    for split in range(2):
        assert np.all(grid.cv_results_[f'split{split}_test_score'] == 1.)
    assert grid.best_index_ == 0
    assert grid.score(X, y) == 1.
