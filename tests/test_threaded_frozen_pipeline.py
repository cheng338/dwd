"""Regression controls for callback context propagation across threaded sklearn folds."""
import pickle
import sys
import threading
import time

import numpy as np
import pytest
from joblib import parallel_config
from sklearn.frozen import FrozenEstimator
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from dwd.kern_md import KernMD
from dwd.model_selection import fit_shared_fold_search


requires_callbacks = pytest.mark.skipif(not hasattr(GridSearchCV, 'set_callbacks'), reason='sklearn callback API')
if hasattr(GridSearchCV, 'set_callbacks'):
    from sklearn.callback import FitCallback
else:
    FitCallback = object


class _StructuralPropagation:
    pass


if FitCallback is object:
    _CheckpointCallbackBase = _StructuralPropagation
else:
    from sklearn import callback as _callback_module

    class _CheckpointCallbackBase(getattr(_callback_module, 'AutoPropagatedCallbackMixin', _StructuralPropagation), FitCallback):
        pass


class _SavePipelineChild(_CheckpointCallbackBase):
    max_propagation_depth = 1

    def __init__(self, edit):
        self.edit = edit
        self.events = []

    def on_fit_task_begin(self, estimator, context):
        if type(estimator) is Pipeline and context.task_name == 'fit-final-estimator':
            child = estimator.named_steps['model']
            if type(child) is Pipeline:
                self.events.append('attempt')
                pickle.dumps(child)
                self.events.append('saved')
                if self.edit == 'tree':
                    child.named_steps['tree'].min_samples_split = 100
                elif self.edit == 'initializer':
                    original = child._init_callback_context

                    def initialize(*args, **kwargs):
                        self.events.append('initialize')
                        return original(*args, **kwargs)

                    child._init_callback_context = initialize


@requires_callbacks
@pytest.mark.parametrize('edit', ['none', 'tree', 'initializer', 'unavailable-source'])
def test_propagated_callback_can_save_nested_pipeline_before_fit(edit, monkeypatch):
    from sklearn.dummy import DummyClassifier
    from sklearn.tree import DecisionTreeClassifier
    from dwd import _threaded_pipeline as threaded

    if edit == 'unavailable-source':
        monkeypatch.setattr(threaded, '_local_fit_code', lambda code: None)

    y = np.tile([0, 0, 0, 1], 8)
    X = y[:, None]
    for helper in (False, True):
        callback = _SavePipelineChild(edit)
        tree = Pipeline([('tree', DecisionTreeClassifier(random_state=7))])
        search = GridSearchCV(Pipeline([('model', DummyClassifier())]), {'model': [DummyClassifier(), tree]},
                              cv=KFold(2), n_jobs=2, pre_dispatch=1, scoring='accuracy', error_score=0., refit=False)
        search.set_callbacks(callback)
        with parallel_config(backend='threading'):
            if helper:
                fit_shared_fold_search(search, X, y)
            else:
                search.fit(X, y)
        events = ['attempt', 'saved', 'initialize'] if edit == 'initializer' else ['attempt', 'saved']
        assert callback.events == events * 2
        for key in ('split0_test_score', 'split1_test_score', 'mean_test_score'):
            np.testing.assert_array_equal(search.cv_results_[key], [.75, .75 if edit == 'tree' else 1.])
        assert search.best_index_ == (0 if edit == 'tree' else 1)


def _fit_with_deadline(search, X, y):
    failures = []

    def run():
        try:
            with parallel_config(backend='threading'):
                fit_shared_fold_search(search, X, y)
        except Exception as exc:
            failures.append(exc)

    runner = threading.Thread(target=run, daemon=True)
    runner.start()
    runner.join(timeout=10)
    assert not runner.is_alive(), 'joblib did not return from the threaded search'
    if failures:
        raise failures[0]


@pytest.mark.parametrize('fresh', [False, True])
def test_profiled_frozen_parameter_assignment_preserves_native_fold_return(fresh):
    from sklearn.dummy import DummyClassifier
    from sklearn.model_selection._validation import _fit_and_score
    from sklearn.tree import DecisionTreeClassifier

    class Independent(FrozenEstimator):
        def __sklearn_clone__(self):
            return type(self)(self.estimator)

    class Retained(FrozenEstimator):
        def __sklearn_clone__(self):
            return external

    y = np.tile([0, 0, 0, 1], 8)
    X = y[:, None]
    predictor = DummyClassifier().fit(X, y)
    external = FrozenEstimator(predictor)
    source = Independent(predictor) if fresh else Retained(predictor)
    tree = DecisionTreeClassifier(random_state=7).fit(X, y)
    grid = {'model': [source], 'model__estimator': [FrozenEstimator(tree)]}
    search = GridSearchCV(Pipeline([('model', DummyClassifier())]), grid, n_jobs=2, pre_dispatch=1,
                          cv=KFold(2), refit=False, error_score='raise', scoring='accuracy')
    returns = []

    def observe(frame, event, result):
        if event == 'return' and frame.f_code is _fit_and_score.__code__:
            returns.append(result is not None)

    previous = threading.getprofile()
    threading.setprofile(observe)
    try:
        with parallel_config(backend='threading'):
            if fresh:
                fit_shared_fold_search(search, X, y)
            else:
                with pytest.raises(ValueError, match='fold-local allocation'):
                    fit_shared_fold_search(search, X, y)
    finally:
        threading.setprofile(previous)
    assert external.estimator is predictor and source.estimator is predictor
    if fresh:
        assert returns == [True, True] and search.best_index_ == 0
        assert search.cv_results_['mean_test_score'].tolist() == [1.]
    else:
        assert returns == [False] and not hasattr(search, 'cv_results_')


@requires_callbacks
@pytest.mark.parametrize('child', ['plain', 'nested', 'disabled-cache', 'cache-path', 'filesystem-cache',
                                   'accepting', 'changed-vote', 'delegated-benchmark'])
def test_propagated_callback_manual_child_weight_delivery(child, monkeypatch, tmp_path):
    from contextlib import ExitStack
    from collections import Counter
    from sklearn import config_context
    from sklearn.dummy import DummyClassifier
    from joblib import Memory
    from dwd import _threaded_pipeline as threaded

    if not hasattr(FitCallback, '_accept_sample_weight'):
        pytest.skip('requires per-registration callback metadata')
    from sklearn.callback import AutoPropagatedCallbackMixin

    class Weight(float):
        pass

    class Observer(AutoPropagatedCallbackMixin, FitCallback):
        max_propagation_depth = 2

        def on_fit_task_begin(self, estimator, context, *, sample_weight=None):
            seen.append(('begin', context.task_name, sample_weight is None))

        def on_fit_task_end(self, estimator, context, *, sample_weight=None):
            seen.append(('end', context.task_name, sample_weight is None))

    class EndWeight(Observer):
        def _accept_sample_weight(self, hook_name):
            if threading.get_ident() != caller_thread:
                decisions.append((threading.get_ident(), 'vote', hook_name))
            return hook_name == 'on_fit_task_end'

    class ChangedVote(EndWeight):
        def on_fit_task_begin(self, estimator, context, *, sample_weight=None):
            super().on_fit_task_begin(estimator, context, sample_weight=sample_weight)
            if threading.get_ident() != caller_thread:
                self._accept_sample_weight = self.end_weight

        def end_weight(self, hook_name):
            return super()._accept_sample_weight(hook_name)

    class WeightedAverage(Observer):
        def on_fit_task_end(self, estimator, context, *, X=None, sample_weight=None):
            seen.append(('end', context.task_name, sample_weight is None))
            if sample_weight is None:
                return
            averages.append(np.average(X[:, 0], weights=sample_weight))

    y = np.tile([0, 0, 0, 1], 8)
    X = y[:, None]
    predictor = DummyClassifier().fit(X, y)
    frozen = FrozenEstimator(predictor)
    benchmark = GridSearchCV(frozen, {}, cv=2)
    weights = [Weight(1.) for _ in y]
    for weight in weights:
        weight.comparison = benchmark
    leaf = DummyClassifier()
    receiving_child = child in ('accepting', 'changed-vote', 'delegated-benchmark')
    if receiving_child:
        leaf = GridSearchCV(leaf, {}, cv=KFold(2), n_jobs=1, error_score='raise')
    memory = None
    if child == 'disabled-cache':
        memory = Memory(location=None, verbose=0)
    elif child == 'cache-path':
        memory = str(tmp_path)
    elif child == 'filesystem-cache':
        memory = Memory(location=tmp_path, verbose=0)
    model = Pipeline([('model', leaf)], memory=memory)
    if child == 'nested':
        model = Pipeline([('inner', model)])
    params = {'inner__model__sample_weight' if child == 'nested' else 'model__sample_weight':
              np.ones(len(y)) if child == 'changed-vote' else weights}

    with config_context(enable_metadata_routing=False), parallel_config(backend='threading'), ExitStack() as stack:
        monitor = getattr(sys, 'monitoring', None)
        if monitor is not None:
            for tool_id in (3, 4):
                if monitor.get_tool(tool_id) is None:
                    monitor.use_tool_id(tool_id, 'callback metadata regression test')
                    stack.callback(monitor.free_tool_id, tool_id)
        controls, votes = [], []
        caller_thread = threading.get_ident()
        check_extension = threaded._check_callback_extension

        def inspect_extension(callback, name, hook_name=None):
            check_extension(callback, name, hook_name)
            if callback is observer and name == '_accept_sample_weight' and threading.get_ident() != caller_thread:
                decisions.append((threading.get_ident(), 'checked', hook_name))

        for helper in (False, True):
            seen, averages, decisions = [], [], []
            observer = ChangedVote() if child in ('changed-vote', 'delegated-benchmark') else (
                EndWeight() if receiving_child else WeightedAverage())
            outer = GridSearchCV(model, {}, scoring='accuracy', cv=KFold(2), n_jobs=2,
                                 refit=False, error_score='raise').set_callbacks(observer)
            if helper:
                monkeypatch.setattr(threaded, '_check_callback_extension', inspect_extension)
                if child == 'delegated-benchmark':
                    # This native child creates its own dispatcher. A changing
                    # callback forwards its argument to an application method,
                    # and an unfitted benchmark is reachable from the weights.
                    with pytest.raises(ValueError, match='shared FrozenEstimator'):
                        fit_shared_fold_search(outer, X, y, **params)
                    assert not hasattr(outer, 'cv_results_')
                    assert frozen.estimator is predictor and not hasattr(benchmark, 'cv_results_')
                    return
                fit_shared_fold_search(outer, X, y, **params)
            else:
                outer.fit(X, y, **params)
            for key in ('split0_test_score', 'split1_test_score', 'mean_test_score'):
                np.testing.assert_array_equal(outer.cv_results_[key], [.75])
            assert outer.best_index_ == 0
            controls.append(Counter(seen))
            assert not averages
            votes.append(Counter(hook for _, event, hook in decisions if event == 'vote'))
            if child == 'changed-vote':
                assert observer._accept_sample_weight.__func__ is ChangedVote.end_weight
            if helper and receiving_child:
                inspected = set()
                for thread, event, hook in decisions:
                    if event == 'checked':
                        inspected.add((thread, hook))
                    else:
                        assert (thread, hook) in inspected
        assert votes[0] == votes[1]
        if receiving_child:
            assert all(votes[1][hook] for hook in ('on_fit_task_begin', 'on_fit_task_end'))
        assert controls[0] == controls[1]
        assert {event for event, _, omitted in controls[1] if not omitted} == (
            {'end'} if receiving_child else set())
    assert frozen.estimator is predictor and not hasattr(benchmark, 'cv_results_')


@pytest.mark.parametrize('read', ['unused', 'identity', 'truth', 'item'])
def test_propagated_callback_metadata_checks_value_use(read):
    from dwd import _threaded_pipeline as threaded
    from sklearn.dummy import DummyClassifier

    class Observer:
        def on_fit_task_begin(self, estimator, context):
            pass

    def unused(self, estimator, context, *, sample_weight=None):
        return False

    def identity(self, estimator, context, *, sample_weight=None):
        return sample_weight is None

    def truth(self, estimator, context, *, sample_weight=None):
        return bool(sample_weight)

    def item(self, estimator, context, *, sample_weight=None):
        return sample_weight[0]

    Observer.on_fit_task_end = {'unused': unused, 'identity': identity, 'truth': truth, 'item': item}[read]
    comparison = GridSearchCV(DummyClassifier(), {}, cv=2)
    params = {'inner__model__sample_weight': [comparison]}
    exposed, possible = [], []

    class Record:
        def expose(self, value):
            exposed.append(value)

        def uncertain(self, search, inputs):
            possible.append(search)

    token = threaded._BENCHMARK_CHECKS.set(Record())
    try:
        threaded._check_propagated_fit_metadata((Observer(),), params)
    finally:
        threaded._BENCHMARK_CHECKS.reset(token)
    assert exposed == ([params] if read in ('truth', 'item') else [])
    assert possible == ([comparison] if read in ('truth', 'item') else [])


@requires_callbacks
@pytest.mark.parametrize('recognized, registered, jobs', [
    (True, True, 2), (False, True, 2), (False, False, 2), (False, True, 1),
])
def test_fold_callback_dispatch_qualification(monkeypatch, recognized, registered, jobs):
    from sklearn.dummy import DummyClassifier
    from dwd import _threaded_pipeline as threaded

    class NoOp(FitCallback):
        def on_fit_task_begin(self, estimator, context):
            return None

        def on_fit_task_end(self, estimator, context):
            return False

    y = np.tile([0, 1], 8)
    X = y[:, None]
    predictor = DummyClassifier(strategy='most_frequent').fit(X, y)
    frozen = FrozenEstimator(predictor)
    search = GridSearchCV(Pipeline([('model', frozen)]), {}, cv=KFold(2), scoring='accuracy',
                          n_jobs=jobs, refit=False, error_score=0.)
    if registered:
        search.set_callbacks(NoOp())
    if not recognized:
        monkeypatch.setattr(threaded, '_native_hook_delivery', lambda code: False)
    if registered and not recognized and jobs > 1:
        with pytest.raises(ValueError, match='cannot verify how this scikit-learn callback dispatcher'):
            _fit_with_deadline(search, X, y)
        assert not hasattr(search, 'cv_results_')
    else:
        _fit_with_deadline(search, X, y)
        assert search.best_score_ == .5
    assert frozen.estimator is predictor


@pytest.mark.parametrize('expose_instance', [False, True])
def test_callback_type_observation_keeps_class_owned_benchmark(expose_instance):
    from sklearn.dummy import DummyClassifier
    from dwd import _threaded_pipeline as threaded

    frozen = FrozenEstimator(DummyClassifier())
    class_benchmark = GridSearchCV(frozen, {})
    instance_benchmark = GridSearchCV(frozen, {})

    class Caller:
        comparison = class_benchmark

    caller = Caller()
    caller.another = instance_benchmark

    def observe_class(estimator, context):
        return type(estimator)

    def observe_both(estimator, context):
        return type(estimator), estimator

    checks = threaded._BenchmarkChecks()
    token = threaded._BENCHMARK_CHECKS.set(checks)
    try:
        threaded._check_task_hook(observe_both if expose_instance else observe_class, (), caller, None, {})
    finally:
        threaded._BENCHMARK_CHECKS.reset(token)
    assert checks.searches.get(id(class_benchmark)) is class_benchmark
    assert (id(instance_benchmark) in checks.searches) == expose_instance


class _Observer(FitCallback):
    def __init__(self, frozen):
        self.frozen = frozen
        self.seen = []

    def setup(self, estimator, context):
        pass

    def teardown(self, estimator, context):
        pass

    def on_fit_task_begin(self, estimator, context, **kwargs):
        if context.task_name == 'fit-final-estimator' and estimator.steps[-1][1] is self.frozen:
            # An explicit failure keeps pytest's locals()-based assertion
            # formatting outside the application callback DWD inspects.
            if self.frozen._parent_callback_ctx is not context:
                raise AssertionError('The frozen step did not receive its native parent context.')
            self.seen.append(context)

    def on_fit_task_end(self, estimator, context, **kwargs):
        pass


@pytest.mark.parametrize('layout', ['base', 'selected', 'steps', 'nested', 'nested-steps', 'intermediate'])
@pytest.mark.parametrize('registered', [False, True])
@requires_callbacks
def test_threaded_frozen_steps_keep_the_predictor_and_public_scorer_identity(layout, registered):
    X = np.tile([-2., 2.], 8).reshape(-1, 1)
    y = np.tile(['left', 'right'], 8)
    predictor = KernMD().fit(X, y)
    classifier = FrozenEstimator(predictor)
    scaler = FrozenEstimator(StandardScaler().fit(X))
    if layout == 'base':
        model, grid = Pipeline([('classifier', classifier)]), {}
    elif layout == 'selected':
        model, grid = Pipeline([('classifier', KernMD())]), {'classifier': [classifier]}
    elif layout == 'steps':
        model, grid = Pipeline([('old', KernMD())]), {'steps': [[('classifier', classifier)]]}
    elif layout == 'nested':
        model = Pipeline([('sub', Pipeline([('classifier', KernMD())]))])
        grid = {'sub__classifier': [classifier]}
    elif layout == 'nested-steps':
        model = Pipeline([('sub', KernMD())])
        grid = {'sub': [Pipeline([('old', KernMD())])], 'sub__steps': [[('classifier', classifier)]]}
    else:
        model = Pipeline([('scale', scaler), ('classifier', classifier)])
        grid = {}
    observer = _Observer(classifier)
    if registered:
        model.set_callbacks(observer)

    workers = []
    lock = threading.Lock()
    overlap_score = threading.Barrier(2)
    main = threading.current_thread()
    live = set()
    fit_code = FrozenEstimator.fit.__code__

    def profile(frame, event, arg):
        if frame.f_code is fit_code and frame.f_locals['self'].estimator is predictor:
            if event == 'call':
                with lock:
                    assert not live
                    live.add(threading.get_ident())
                    workers.append((threading.get_ident(), frame.f_locals['self']))
                time.sleep(0.015)
            elif event == 'return':
                with lock:
                    live.remove(threading.get_ident())

    def score(estimator, X, y):
        leaf = estimator.steps[-1][1]
        while type(leaf) is Pipeline:
            leaf = leaf.steps[-1][1]
        assert leaf is classifier and leaf.estimator is predictor
        if layout == 'intermediate':
            assert estimator.steps[0][1] is scaler
        if threading.current_thread() is not main:
            # Both scorers must rendezvous. Allow for unequal profiling
            # overhead before the second worker reaches the barrier.
            overlap_score.wait(timeout=60)
        return (estimator.predict(X) == y).mean()

    old_profile = threading.getprofile()
    threading.setprofile(profile)
    try:
        with parallel_config(backend='threading'):
            search = GridSearchCV(model, grid, cv=KFold(2), n_jobs=2, scoring=score, error_score='raise')
            fit_shared_fold_search(search, X, y)
    finally:
        threading.setprofile(old_profile)
    assert len(workers) == len({tid for tid, _ in workers}) == 2
    assert all(wrapper is classifier for _, wrapper in workers)
    assert '_parent_callback_ctx' not in vars(classifier) and '_parent_callback_ctx' not in vars(scaler)
    if registered and layout in ('base', 'selected', 'steps', 'intermediate'):
        assert len(observer.seen) == 3
    assert search.best_score_ == search.score(X, y) == 1.


@pytest.mark.parametrize('layout, error_policy', [
    pytest.param('bare', {'error_score': 'raise'}, id='bare'),
    pytest.param('bare-subclass', {'error_score': 'raise'}, id='bare-subclass'),
    pytest.param('pipeline', {'error_score': 0.}, id='selection-numeric'),
    pytest.param('pipeline', {}, id='selection-default'),
])
def test_shared_frozen_predictor_matches_serial_scores_and_refit(layout, error_policy):
    from sklearn.dummy import DummyClassifier
    from sklearn.tree import DecisionTreeClassifier

    class SlowFittedCheck(DecisionTreeClassifier):
        def __sklearn_is_fitted__(self):
            # FrozenEstimator.fit calls this hook inside sklearn's propagation scope.
            if threading.current_thread() is not threading.main_thread():
                time.sleep(0.05)
            return hasattr(self, 'tree_')

    class Labeled(FrozenEstimator):
        def __init__(self, estimator, label):
            super().__init__(estimator)
            self.label = label

    y = np.tile([0, 0, 0, 1], 8)
    X = y.reshape(-1, 1)
    predictor = SlowFittedCheck(max_depth=1).fit(X, y)
    bare = layout != 'pipeline'
    frozen = Labeled(predictor, 'fitted') if layout == 'bare-subclass' else FrozenEstimator(predictor)
    if bare and frozen.set_params() is not frozen:
        pytest.skip('this sklearn cannot use a bare FrozenEstimator in GridSearchCV')
    model = frozen if bare else Pipeline([('model', frozen)])
    grid = {} if bare else {'model': [frozen, DummyClassifier(strategy='most_frequent')]}

    def search(jobs):
        return GridSearchCV(model, grid, n_jobs=jobs, cv=KFold(2), scoring='accuracy', **error_policy)

    serial = search(1).fit(X, y)
    threaded = search(2)
    with parallel_config(backend='threading'):
        fit_shared_fold_search(threaded, X, y)
    for key in ('split0_test_score', 'split1_test_score', 'mean_test_score'):
        np.testing.assert_array_equal(serial.cv_results_[key], [1.] if bare else [1., 0.75])
        np.testing.assert_array_equal(threaded.cv_results_[key], serial.cv_results_[key])
    assert threaded.best_index_ == serial.best_index_ == 0
    winner = threaded.best_estimator_ if bare else threaded.best_estimator_.named_steps['model']
    assert winner is frozen and frozen.estimator is predictor
    np.testing.assert_array_equal(threaded.predict(X), y)
    assert '_parent_callback_ctx' not in vars(frozen)


def _declared_composition(member, custom_fit):
    from sklearn.base import BaseEstimator, ClassifierMixin
    from sklearn.ensemble import VotingClassifier

    class Voter(VotingClassifier):
        def __init__(self, estimators):
            super().__init__(estimators=estimators, n_jobs=1)

    class First(ClassifierMixin, BaseEstimator):
        def __init__(self, estimators):
            self.estimators = estimators

        def fit(self, X, y):
            self.estimator_ = self.estimators[0][1].fit(X, y)
            self.classes_ = self.estimator_.classes_
            return self

        def predict(self, X):
            return self.estimator_.predict(X)

    return (First if custom_fit else Voter)([('member', member)])


@requires_callbacks
@pytest.mark.parametrize('custom_fit', [False, True], ids=['voter-subclass', 'declared-composition'])
@pytest.mark.parametrize('error_score', ['raise', 0., np.nan])
@pytest.mark.parametrize('nested', [False, True], ids=['direct', 'nested-search'])
def test_shared_callback_in_a_declared_estimator_list_preserves_fold_scores(custom_fit, error_score, nested):
    from sklearn.dummy import DummyClassifier
    from sklearn.tree import DecisionTreeClassifier

    class Prefit(DecisionTreeClassifier):
        def __sklearn_is_fitted__(self):
            time.sleep(.04)
            return hasattr(self, 'tree_')

    y = np.tile([0, 0, 0, 1], 8)
    X = y[:, None]
    predictor = Prefit(max_depth=1).fit(X, y)
    frozen = FrozenEstimator(predictor)
    composition = _declared_composition(Pipeline([('leaf', frozen)]), custom_fit)
    if nested:
        composition = GridSearchCV(composition, {}, cv=KFold(2), n_jobs=1,
                                   scoring='accuracy', error_score=error_score)
    search = GridSearchCV(Pipeline([('model', composition)]),
                          {'model': [composition, DummyClassifier(strategy='most_frequent')]},
                          cv=KFold(2), n_jobs=2, scoring='accuracy', error_score=error_score)
    _fit_with_deadline(search, X, y)
    for key in ('split0_test_score', 'split1_test_score', 'mean_test_score'):
        np.testing.assert_array_equal(search.cv_results_[key], [1., .75])
    assert search.best_index_ == 0
    np.testing.assert_array_equal(search.predict(X), y)
    assert all('_parent_callback_ctx' not in vars(obj) for obj in (frozen, predictor))


@pytest.mark.parametrize('custom_fit', [False, True])
@pytest.mark.parametrize('whole_step', [False, True])
def test_serial_search_in_a_declared_estimator_list_obeys_the_outer_ownership_rule(custom_fit, whole_step):
    from sklearn.dummy import DummyClassifier
    from sklearn.tree import DecisionTreeClassifier

    y = np.tile([0, 0, 0, 1], 8)
    X = y[:, None]
    predictor = DecisionTreeClassifier(max_depth=1).fit(X, y)
    public = FrozenEstimator(predictor)
    other = FrozenEstimator(DummyClassifier(strategy='most_frequent').fit(X, y))
    key = 'leaf' if whole_step else 'leaf__estimator'
    inner = GridSearchCV(Pipeline([('leaf', public)]), {key: [other]}, cv=2, n_jobs=1, error_score='raise')
    reader = _declared_composition(inner, custom_fit)

    def agree(model, X, y):
        return np.mean(model.predict(X) == public.predict(X))

    outer = GridSearchCV(Pipeline([('model', reader)]), {'model': [reader, public]},
                         cv=2, n_jobs=2, pre_dispatch=1, scoring=agree, error_score=0.)
    if whole_step:
        _fit_with_deadline(outer, X, y)
        np.testing.assert_array_equal(outer.cv_results_['mean_test_score'], [.75, 1.])
        assert outer.best_index_ == 1
        np.testing.assert_array_equal(outer.predict(X), y)
    else:
        with pytest.raises(ValueError, match='n_jobs=1'):
            _fit_with_deadline(outer, X, y)
        assert not hasattr(outer, 'cv_results_')
    assert public.estimator is predictor


@pytest.mark.parametrize('returns_search', [False, True])
def test_nested_distribution_cannot_supply_an_uninspected_estimator(returns_search):
    from sklearn.base import BaseEstimator
    from sklearn.dummy import DummyClassifier
    from sklearn.model_selection import RandomizedSearchCV

    calls = []

    class Draw(BaseEstimator):
        def __init__(self, choice):
            self.choice = choice

        def rvs(self, random_state=None):
            calls.append(self.choice)
            return self.choice

    y = np.tile([0, 1], 8)
    X = y[:, None]
    predictor = KernMD().fit(X, y)
    public = FrozenEstimator(predictor)
    inner = GridSearchCV(Pipeline([('leaf', public)]), {'leaf__estimator': [FrozenEstimator(predictor)]},
                         cv=2, n_jobs=1, error_score='raise')
    randomized = RandomizedSearchCV(Pipeline([('model', DummyClassifier())]),
                                    {'model': Draw(inner if returns_search else public)},
                                    cv=2, n_jobs=1, n_iter=1, random_state=0, error_score='raise')
    outer = GridSearchCV(Pipeline([('search', randomized)]), {}, cv=2, n_jobs=2,
                         pre_dispatch=1, scoring='accuracy', error_score=0.)
    with pytest.raises(ValueError, match='n_jobs=1'):
        _fit_with_deadline(outer, X, y)
    assert not calls and public.estimator is predictor and not hasattr(outer, 'cv_results_')


@pytest.mark.parametrize('nested', [False, True], ids=['outer', 'inner'])
@pytest.mark.parametrize('write', [False, True], ids=['whole-step', 'projected-setter'])
def test_named_transformer_projection_cannot_redirect_a_shared_write(nested, write):
    from sklearn.compose import ColumnTransformer
    from sklearn.dummy import DummyClassifier
    from sklearn.preprocessing import FunctionTransformer
    from sklearn.tree import DecisionTreeClassifier

    class Projection(ColumnTransformer):
        @property
        def _transformers(self):
            return [('scale', self.transformers[1][1]), ('second', self.transformers[0][1])]

    y = np.tile([0, 0, 0, 1], 8)
    X = np.where(y == 0, -1., 1.)[:, None]
    original = FunctionTransformer().fit(X)
    public = FrozenEstimator(original)
    other = FrozenEstimator(FunctionTransformer(np.negative).fit(X))
    good = FrozenEstimator(DecisionTreeClassifier(random_state=0).fit(X, y))
    prep = Projection([('scale', FunctionTransformer(), [0]), ('second', public, [0])])
    model = Pipeline([('prep', prep), ('model', DummyClassifier(strategy='most_frequent'))])
    assert model.get_params()['prep__scale'] is public
    grid = [{'prep__scale__estimator': [other]} if write else {}, {'prep': [public], 'model': [good]}]
    options = dict(cv=KFold(2), scoring='accuracy', error_score='raise', pre_dispatch=1)
    if nested:
        model = GridSearchCV(model, grid, n_jobs=1, **options)
        grid = {}
    outer = GridSearchCV(model, grid, n_jobs=2, **options)
    if write:
        with pytest.raises(ValueError, match='n_jobs=1'):
            _fit_with_deadline(outer, X, y)
        assert not hasattr(outer, 'cv_results_')
    else:
        _fit_with_deadline(outer, X, y)
        selected = outer.best_estimator_ if nested else outer
        for key in ('split0_test_score', 'split1_test_score'):
            np.testing.assert_array_equal(selected.cv_results_[key], [.75, 1.])
        assert selected.best_index_ == 1
        np.testing.assert_array_equal(outer.predict(X), y)
    assert public.estimator is original


@pytest.mark.parametrize('route', ['projected-pairs', 'duplicate', 'constructor-name', 'prior-projection'])
@pytest.mark.parametrize('nested', [False, True], ids=['outer', 'inner'])
@pytest.mark.parametrize('write', [False, True], ids=['read-only', 'setter'])
def test_native_column_table_order_preserves_the_winner(route, nested, write):
    from sklearn.compose import ColumnTransformer
    from sklearn.dummy import DummyClassifier
    from sklearn.feature_selection import SelectFromModel
    from sklearn.preprocessing import FunctionTransformer
    from sklearn.tree import DecisionTreeClassifier

    y = np.tile([0, 0, 0, 1], 8)
    X = np.where(y, 1., -1.)[:, None]
    identity = FunctionTransformer().fit(X)
    public = FrozenEstimator(identity)
    negative = FrozenEstimator(FunctionTransformer(np.negative).fit(X))
    tree = FrozenEstimator(DecisionTreeClassifier(random_state=0).fit(X, y))
    plain = FunctionTransformer()
    rows = [('arm', plain, [0])]
    options = dict(cv=KFold(2), scoring='accuracy', error_score='raise', pre_dispatch=1)
    name = 'arm'
    if route in ('projected-pairs', 'prior-projection'):
        rows.append(('_transformers', plain, [0]))
        row = {'prep___transformers': [[('arm', public)]]}
    else:
        # The named setter can run on the old table before the valid
        # constructor table takes effect and the estimator is fitted.
        row = {'prep__transformers': [[('ok', plain, [0])]]}
        if route == 'duplicate':
            rows.append(('arm', public, [0]))
            row['prep__arm'] = [SelectFromModel(DecisionTreeClassifier())]
        else:
            name = 'remainder'
            rows = [(name, public, [0])]
    prior = row.pop('prep___transformers') if route == 'prior-projection' else None
    if write:
        row[f'prep__{name}__estimator'] = [negative]
    prep = ColumnTransformer(rows)
    if route in ('projected-pairs', 'prior-projection'):
        assert '_transformers' in prep.get_params()
        prep.fit(X)
    model = Pipeline([('prep', prep), ('model', DummyClassifier(strategy='most_frequent'))])
    grid = [row, {'prep': [public], 'model': [tree]}]
    if prior is not None:
        model = GridSearchCV(model, grid, n_jobs=1, **options)
        grid = {'estimator__prep___transformers': prior}
    if nested:
        model = GridSearchCV(model, grid, n_jobs=1, **options)
        grid = {}
    search = GridSearchCV(model, grid, n_jobs=2, **options)
    if write:
        with pytest.raises(ValueError, match='n_jobs=1'):
            _fit_with_deadline(search, X, y)
        assert not hasattr(search, 'cv_results_')
    else:
        _fit_with_deadline(search, X, y)
        selected = search.best_estimator_ if nested else search
        if prior is not None:
            selected = selected.best_estimator_
        for key in ('split0_test_score', 'split1_test_score', 'mean_test_score'):
            np.testing.assert_array_equal(selected.cv_results_[key], [.75, 1.])
        assert selected.best_index_ == 1
        np.testing.assert_array_equal(search.predict(X), y)
    assert public.estimator is identity


@pytest.mark.parametrize('storage', ['object-array', 'ordered'])
def test_nested_unfitted_model_choices_can_be_copied_for_voting(storage):
    from collections import OrderedDict
    from sklearn.dummy import DummyClassifier
    from sklearn.ensemble import VotingClassifier
    from sklearn.tree import DecisionTreeClassifier

    y = np.tile([0, 0, 0, 1], 16)
    X = y[:, None]
    choices = [DummyClassifier(), DecisionTreeClassifier(max_depth=1, random_state=0)]
    grid = OrderedDict(model=choices) if storage == 'ordered' else {'model': np.asarray(choices, dtype=object)}
    inner = GridSearchCV(Pipeline([('model', DummyClassifier())]), grid, cv=2,
                         n_jobs=1, scoring='accuracy', error_score='raise')
    outer = GridSearchCV(VotingClassifier([('inner', inner)], n_jobs=1), {}, cv=2,
                         n_jobs=2, scoring='accuracy', error_score='raise')
    _fit_with_deadline(outer, X, y)
    assert outer.best_score_ == 1.
    fitted_search = outer.best_estimator_.estimators_[0]
    assert fitted_search.best_index_ == 1
    np.testing.assert_array_equal(outer.predict(X), y)


def test_nested_scalar_distribution_uses_native_draws():
    from sklearn.model_selection import RandomizedSearchCV
    from sklearn.tree import DecisionTreeClassifier

    draws = []

    class Depth:
        def rvs(self, random_state=None):
            draws.append(1)
            return 1

    y = np.tile([0, 1], 8)
    X = y[:, None]
    inner = RandomizedSearchCV(DecisionTreeClassifier(random_state=0), {'max_depth': Depth()},
                               n_iter=1, cv=2, n_jobs=1, random_state=0)
    outer = GridSearchCV(Pipeline([('model', inner)]), {}, cv=2, n_jobs=2,
                         scoring='accuracy', error_score='raise')
    _fit_with_deadline(outer, X, y)
    assert len(draws) == 3 and outer.best_score_ == 1.
    np.testing.assert_array_equal(outer.predict(X), y)


@pytest.mark.parametrize('ordered', [False, True])
def test_nested_svc_preserves_finite_partial_kernels(ordered):
    from collections import OrderedDict
    from functools import partial
    from sklearn.datasets import make_moons
    from sklearn.metrics.pairwise import rbf_kernel
    from sklearn.svm import SVC

    X, y = make_moons(n_samples=64, noise=.23, random_state=5)
    choices = [partial(rbf_kernel, gamma=gamma) for gamma in (.25, 2.)]
    grid = OrderedDict(kernel=choices) if ordered else {'kernel': choices}
    inner = GridSearchCV(SVC(), grid, cv=2, n_jobs=1, scoring='accuracy', error_score='raise')
    serial = GridSearchCV(inner, {}, cv=2, n_jobs=1, scoring='accuracy', error_score='raise').fit(X, y)
    outer = GridSearchCV(inner, {}, cv=2, n_jobs=2, scoring='accuracy', error_score='raise')
    _fit_with_deadline(outer, X, y)
    for actual, expected in ((outer, serial), (outer.best_estimator_, serial.best_estimator_)):
        for field in ('split0_test_score', 'split1_test_score', 'mean_test_score'):
            np.testing.assert_array_equal(actual.cv_results_[field], expected.cv_results_[field])
        assert actual.best_index_ == expected.best_index_
    selected = outer.best_estimator_.best_estimator_.kernel
    assert selected.func is rbf_kernel and selected.keywords == choices[outer.best_estimator_.best_index_].keywords
    np.testing.assert_array_equal(outer.predict(X), serial.predict(X))


@pytest.mark.parametrize('storage', ['arg', 'keyword', 'attribute', 'copy-hook', 'search'])
def test_nested_partial_checks_its_copy_state_and_declared_search(storage):
    from functools import partial
    from sklearn.dummy import DummyClassifier
    from sklearn.preprocessing import FunctionTransformer
    from sklearn.tree import DecisionTreeClassifier

    y = np.tile([0, 1], 16)
    X = y[:, None]
    predictor = DecisionTreeClassifier(random_state=0).fit(X, y)
    public = FrozenEstimator(predictor)
    replacement = FrozenEstimator(DummyClassifier().fit(X, y))
    writer = GridSearchCV(Pipeline([('leaf', public)]), {'leaf__estimator': [replacement]}, cv=2, n_jobs=1)

    class Opaque:
        def __deepcopy__(self, memo):
            return self

    def transform(tag, X, *, source=None):
        if callable(source):
            source().fit(X, y[:len(X)])
        return X

    tag = Opaque() if storage == 'arg' else None
    if storage == 'search':
        def source(selected=writer):
            return selected
    else:
        source = Opaque() if storage == 'keyword' else None
    candidate = partial(transform, tag, source=source)
    if storage == 'attribute':
        candidate.metadata = {'value': Opaque()}
    elif storage == 'copy-hook':
        candidate.__deepcopy__ = lambda memo: candidate
    model = Pipeline([('features', FunctionTransformer()), ('tree', DecisionTreeClassifier(random_state=0))])
    inner = GridSearchCV(model, {'features__func': [candidate]}, cv=2, n_jobs=1, scoring='accuracy')
    outer = GridSearchCV(inner, {}, cv=2, n_jobs=2, scoring='accuracy', error_score=0.)
    with pytest.raises(ValueError, match='n_jobs=1'):
        _fit_with_deadline(outer, X, y)
    assert public.estimator is predictor and not hasattr(outer, 'cv_results_')


@pytest.mark.parametrize('selected', [False, True], ids=['constructor', 'grid'])
@pytest.mark.parametrize('source', ['clip', 'nan_to_num', 'abs', 'operator', 'math', 'len'])
def test_nested_dispatcher_and_builtin_transforms_match_native_scores(source, selected):
    from functools import partial
    import math
    import operator
    from sklearn.preprocessing import FunctionTransformer
    from sklearn.tree import DecisionTreeClassifier

    def by_element(X, *, op):
        values = X[:, 0]
        if op is len:
            return np.array([op((1,) if x else ()) for x in values])[:, None]
        return np.array([op(x) for x in values])[:, None]

    functions = {'clip': partial(np.clip, a_min=0., a_max=1.), 'nan_to_num': np.nan_to_num,
                 'abs': abs, 'operator': operator.neg, 'math': partial(by_element, op=math.fabs),
                 'len': partial(by_element, op=len)}
    function = functions[source]
    y = np.tile([0, 1], 16)
    X = y[:, None].astype(float)
    model = Pipeline([('change', FunctionTransformer(None if selected else function)),
                      ('tree', DecisionTreeClassifier(random_state=1))])
    grid = {'change__func': [function]} if selected else {}
    inner = GridSearchCV(model, grid, cv=2, n_jobs=1, scoring='accuracy', error_score='raise')
    serial = GridSearchCV(inner, {}, cv=2, n_jobs=1, scoring='accuracy').fit(X, y)
    outer = GridSearchCV(inner, {}, cv=2, n_jobs=2, scoring='accuracy', error_score='raise')
    _fit_with_deadline(outer, X, y)
    for actual, expected in ((outer, serial), (outer.best_estimator_, serial.best_estimator_)):
        for key in ('split0_test_score', 'split1_test_score', 'mean_test_score'):
            np.testing.assert_array_equal(actual.cv_results_[key], expected.cv_results_[key])
        assert actual.best_index_ == expected.best_index_
    chosen = outer.best_estimator_.best_estimator_.named_steps['change'].func
    if type(function) is partial:
        assert chosen.func is function.func and chosen.keywords == function.keywords
    else:
        assert chosen is function
    np.testing.assert_array_equal(outer.predict(X), serial.predict(X))


@pytest.mark.parametrize('source', ['metadata', 'receiver', 'copy-hook', 'copy-table'])
def test_nested_dispatcher_and_builtin_state_are_qualified_before_fit(source, monkeypatch):
    import copy
    from sklearn.dummy import DummyClassifier
    from sklearn.preprocessing import FunctionTransformer
    from sklearn.tree import DecisionTreeClassifier

    y = np.tile([0, 1], 16)
    X = y[:, None]
    predictor = DecisionTreeClassifier(random_state=0).fit(X, y)
    public = FrozenEstimator(predictor)
    replacement = FrozenEstimator(DummyClassifier().fit(X, y))
    writer = GridSearchCV(Pipeline([('leaf', public)]), {'leaf__estimator': [replacement]}, cv=2, n_jobs=1)
    chosen = np.nan_to_num
    if source == 'metadata':
        monkeypatch.setitem(vars(chosen), 'fit_member', writer)
    elif source == 'receiver':
        chosen = {'model': writer}.get
    elif source == 'copy-hook':
        monkeypatch.setitem(vars(chosen), '__deepcopy__', lambda memo: chosen)
    else:
        monkeypatch.setitem(copy.dispatch_table, type(chosen), lambda item: item.__qualname__)

    def transform(X, *, op):
        if source == 'metadata':
            op.fit_member.fit(X, y[:len(X)])
        elif source == 'receiver':
            op('model').fit(X, y[:len(X)])
        return X

    model = Pipeline([('change', FunctionTransformer(transform)), ('tree', DecisionTreeClassifier())])
    inner = GridSearchCV(model, {'change__kw_args': [{'op': chosen}]}, cv=2, n_jobs=1, scoring='accuracy')
    outer = GridSearchCV(inner, {}, cv=2, n_jobs=2, scoring='accuracy', error_score=0.)
    with pytest.raises(ValueError, match='n_jobs=1'):
        _fit_with_deadline(outer, X, y)
    assert public.estimator is predictor and not hasattr(outer, 'cv_results_')


@pytest.mark.parametrize('source', ['template', 'grid-key', 'grid-choice', 'refit', 'stored-state', 'stock', 'ordered'])
def test_deepcopied_search_qualifies_template_grid_and_state(source):
    from collections import ChainMap, OrderedDict
    from sklearn.dummy import DummyClassifier
    from sklearn.tree import DecisionTreeClassifier

    class Fresh(FrozenEstimator):
        def __sklearn_clone__(self):
            return type(self)(self.estimator)

        def __deepcopy__(self, memo):
            return self.estimator

    class Key(str):
        def __deepcopy__(self, memo):
            key = Key('leaf')
            key.generation = getattr(self, 'generation', 0) + 1
            return 'leaf__estimator' if key.generation >= 3 else key

    class Selection:
        def __call__(self, results):
            return int(np.argmax(results['mean_test_score']))

        def __deepcopy__(self, memo):
            return type(self)()

    y = np.tile([0, 0, 0, 1], 16)
    X = y[:, None]
    good = DecisionTreeClassifier(random_state=2).fit(X, y)
    bad = DummyClassifier(strategy='most_frequent').fit(X, y)
    public = FrozenEstimator(good)
    template = Fresh(Fresh(Fresh(public))) if source == 'template' else public
    choice = FrozenEstimator(bad)
    if source == 'grid-choice':
        choice = Fresh(Fresh(Fresh(choice)))
    key = 'leaf__estimator' if source == 'template' else Key('leaf') if source == 'grid-key' else 'leaf'
    row = OrderedDict([(key, [choice])]) if source == 'ordered' else {key: [choice]}
    options = dict(cv=KFold(2), scoring='accuracy', error_score='raise')
    lower = GridSearchCV(Pipeline([('leaf', template)]), [row, {}], n_jobs=1,
                         refit=Selection() if source == 'refit' else True, **options)
    if source == 'stored-state':
        lower.extra_ = Selection()
    reader = _declared_composition(lower, custom_fit=True)
    reader.estimators = ChainMap({0: ('member', lower)})
    middle = GridSearchCV(reader, {}, n_jobs=1, **options)
    outer = GridSearchCV(Pipeline([('model', bad)]), {'model': [bad, middle]}, n_jobs=2, pre_dispatch=1, **options)
    if source in ('stock', 'ordered'):
        _fit_with_deadline(outer, X, y)
        for field in ('split0_test_score', 'split1_test_score', 'mean_test_score'):
            np.testing.assert_array_equal(outer.cv_results_[field], [.75, 1.])
        assert outer.best_index_ == 1
        np.testing.assert_array_equal(outer.predict(X), y)
    else:
        with pytest.raises(ValueError, match='n_jobs=1'):
            _fit_with_deadline(outer, X, y)
        assert not any(hasattr(outer, name) for name in ('cv_results_', 'best_index_', 'best_estimator_'))
    assert public.estimator is good


@pytest.mark.parametrize('mode', ['callable', 'holder', 'state', 'reduce', 'clone', 'passive'])
@pytest.mark.parametrize('removed', [False, True], ids=['active', 'removed'])
def test_nested_fit_qualifies_the_surviving_application_copy(mode, removed):
    from sklearn.dummy import DummyClassifier
    from sklearn.preprocessing import FunctionTransformer
    from sklearn.tree import DecisionTreeClassifier

    y = np.tile([0, 0, 0, 1], 16)
    X = y[:, None]
    correct = DecisionTreeClassifier(random_state=2).fit(X, y)
    public = FrozenEstimator(correct)
    replacement = FrozenEstimator(DummyClassifier().fit(X, y))
    writer = GridSearchCV(Pipeline([('leaf', public)]), {'leaf__estimator': [replacement]}, cv=2, n_jobs=1)
    calls = []

    def run(X):
        calls.append(True)
        writer.fit(X, X[:, 0])

    class Stage:
        def __init__(self, generation=0):
            self.generation = generation
            self.action = run if generation >= 3 else None

        def apply(self, X):
            if self.action is not None:
                self.action(X)
            return X

    class Copy(Stage):
        def __deepcopy__(self, memo):
            return type(self)(self.generation + 1)

    class Callable(Copy):
        __call__ = Stage.apply

    class State(Stage):
        def __getstate__(self):
            return vars(type(self)(self.generation + 1))

    class Reduce(Stage):
        def __reduce_ex__(self, protocol):
            return type(self), (self.generation + 1,)

    class Clone(Stage):
        def __sklearn_clone__(self):
            return type(self)(self.generation + 1)

    class Holder:
        def __init__(self, stage):
            self.stage = stage

    def apply(X, choice=None):
        if type(choice) is Holder:
            choice = choice.stage
        return X if choice is None else choice.apply(X)

    if mode == 'callable':
        transform = FunctionTransformer(Callable())
        field = 'func'
    else:
        choice = {'holder': Holder(Copy()), 'state': State(), 'reduce': Reduce(),
                  'clone': Clone(), 'passive': Holder(Stage())}[mode]
        transform = FunctionTransformer(apply, kw_args={'choice': choice})
        field = 'kw_args'
    model = Pipeline([('features', transform), ('tree', DecisionTreeClassifier(random_state=2))])
    grid = {'features__' + field: [None]} if removed else {}
    inner = GridSearchCV(model, grid, cv=2, n_jobs=1, scoring='accuracy', error_score='raise')
    outer = GridSearchCV(Pipeline([('model', DummyClassifier())]), {'model': [inner]}, cv=2,
                         n_jobs=2, scoring='accuracy', error_score=0.)
    if removed or mode == 'passive':
        _fit_with_deadline(outer, X, y)
        assert outer.best_score_ == 1.
        np.testing.assert_array_equal(outer.predict(X), y)
    else:
        with pytest.raises(ValueError, match='n_jobs=1'):
            _fit_with_deadline(outer, X, y)
        assert not hasattr(outer, 'cv_results_')
    assert not calls and public.estimator is correct


@pytest.mark.parametrize('label', [17, 'member'])
def test_nested_fit_reads_a_series_with_an_explicit_index(label):
    from sklearn.base import clone
    from sklearn.preprocessing import FunctionTransformer
    from sklearn.tree import DecisionTreeClassifier

    pd = pytest.importorskip('pandas')
    y = np.tile([0, 1], 16)
    X = y[:, None]
    tree = DecisionTreeClassifier(random_state=2)
    member = GridSearchCV(tree, {}, cv=2, n_jobs=1)

    def fit_member(X, members):
        fitted = clone(members.iloc[0]).fit(X, X[:, 0])
        return fitted.predict(X).reshape(-1, 1)

    series = pd.Series([member], index=[label], dtype=object)
    model = Pipeline([('features', FunctionTransformer(fit_member, kw_args={'members': series})), ('tree', tree)])
    inner = GridSearchCV(model, {}, cv=2, n_jobs=1, scoring='accuracy')
    outer = GridSearchCV(inner, {}, cv=2, n_jobs=2, scoring='accuracy', error_score='raise')
    _fit_with_deadline(outer, X, y)
    assert outer.best_score_ == 1.
    np.testing.assert_array_equal(outer.predict(X), y)


def test_inherited_scalar_constraint_cannot_authorize_a_custom_fit():
    from sklearn.base import BaseEstimator
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import RandomizedSearchCV
    from sklearn.tree import DecisionTreeClassifier

    class WithSolver(LogisticRegression):
        def fit(self, X, y):
            self.fitted_solver_ = self.solver.fit(X, y)
            self.classes_ = self.fitted_solver_.classes_
            return self

        def predict(self, X):
            return self.fitted_solver_.predict(X)

    draws = []

    class Draw(BaseEstimator):
        def __init__(self, choice):
            self.choice = choice

        def rvs(self, random_state=None):
            draws.append(1)
            return self.choice

    y = np.tile([0, 1], 16)
    X = y[:, None]
    predictor = DecisionTreeClassifier(max_depth=1).fit(X, y)
    public = FrozenEstimator(predictor)
    options = dict(cv=2, n_jobs=1, scoring='accuracy', error_score='raise')
    writer = GridSearchCV(Pipeline([('leaf', public)]), {'leaf__estimator': [FrozenEstimator(predictor)]},
                          **options)
    inner = RandomizedSearchCV(WithSolver(), {'solver': Draw(writer)}, n_iter=1, random_state=0, **options)
    outer = GridSearchCV(inner, {}, cv=2, n_jobs=2, pre_dispatch=1, scoring='accuracy', error_score=0.)
    with pytest.raises(ValueError, match='n_jobs=1'):
        _fit_with_deadline(outer, X, y)
    assert not draws and public.estimator is predictor and not hasattr(outer, 'cv_results_')


@pytest.mark.parametrize('data', ['svc-random-state', 'asarray-dtype', 'structured-dtype',
                                  'generator', 'bit-generator', 'seed-sequence'])
def test_nested_callable_with_numpy_data_matches_sequential_search(data):
    import pickle
    from sklearn.metrics.pairwise import linear_kernel
    from sklearn.preprocessing import FunctionTransformer
    from sklearn.svm import SVC
    from sklearn.tree import DecisionTreeClassifier

    draws = []
    if data == 'svc-random-state':
        value = np.random.RandomState(17)
        model = SVC(kernel=linear_kernel, random_state=value)
    else:
        if data == 'asarray-dtype':
            value = np.dtype('float32')
            transform = FunctionTransformer(np.asarray, kw_args={'dtype': value})
        else:
            values = {'structured-dtype': np.dtype([('feature', '>f4', (1,))]),
                      'generator': np.random.default_rng(17), 'bit-generator': np.random.Philox(17),
                      'seed-sequence': np.random.SeedSequence([17, 31], spawn_key=(2,))}
            value = values[data]

            def features(X, value):
                if isinstance(value, np.dtype):
                    array = np.empty(len(X), dtype=value)
                    array['feature'] = X
                    return array['feature']
                number = np.random.default_rng(value).random()
                draws.append(number)
                return X + .01 * number

            transform = FunctionTransformer(features, kw_args={'value': value})
        model = Pipeline([('features', transform), ('tree', DecisionTreeClassifier(random_state=1))])

    before = pickle.dumps(value)
    y = np.tile([0, 1], 16)
    X = y[:, None]
    inner = GridSearchCV(model, {}, cv=2, n_jobs=1, scoring='accuracy', error_score='raise')
    reference = GridSearchCV(inner, {}, cv=2, n_jobs=1, scoring='accuracy', error_score='raise').fit(X, y)
    reference_predictions = reference.predict(X)
    reference_draws = sorted(draws)
    draws.clear()
    outer = GridSearchCV(inner, {}, cv=2, n_jobs=2, scoring='accuracy', error_score='raise')
    _fit_with_deadline(outer, X, y)
    assert outer.best_score_ == reference.best_score_ == 1.
    np.testing.assert_array_equal(outer.predict(X), reference_predictions)
    assert sorted(draws) == reference_draws and pickle.dumps(value) == before


@pytest.mark.parametrize('shared_write', [False, True], ids=['whole-step', 'shared-write'])
@pytest.mark.parametrize('nested', [False, True])
@pytest.mark.parametrize('storage', ['name', 'title', 'irregular-title', 'record', 'view', 'buffer', 'scalar-view'])
def test_declared_array_fields_and_view_owners_preserve_the_winner(storage, nested, shared_write):
    from sklearn.base import BaseEstimator, ClassifierMixin
    from sklearn.dummy import DummyClassifier
    from sklearn.tree import DecisionTreeClassifier

    class Name(str):
        pass

    class Member(ClassifierMixin, BaseEstimator):
        def __init__(self, source):
            self.source = source

        def fit(self, X, y):
            self.model_ = self.source().fit(X, y)
            self.classes_ = self.model_.classes_
            return self

        def predict(self, X):
            return self.model_.predict(X)

    y = np.tile([0, 0, 0, 1], 16)
    X = y[:, None]
    predictor = DecisionTreeClassifier(random_state=1).fit(X, y)
    frozen = FrozenEstimator(predictor)
    dummy = DummyClassifier(strategy='most_frequent').fit(X, y)
    key = 'leaf__estimator' if shared_write else 'leaf'
    opts = dict(cv=KFold(2), scoring='accuracy', error_score='raise')
    lower = GridSearchCV(Pipeline([('leaf', frozen)]), [{key: [FrozenEstimator(dummy)]}, {}], n_jobs=1, **opts)
    if storage in ('name', 'title', 'irregular-title', 'record'):
        label = {'name': Name('member'), 'title': (Name('alias'), 'member'),
                 'irregular-title': (17, 'member'), 'record': Name('member')}[storage]
        array = np.empty(1, dtype=[('numeric', 'i4'), (label, object, (1,))])
        array['member'][0, 0] = lower
        holder = array.view(np.recarray)[0] if storage == 'record' else array

        def source(value=holder):
            return value['member'].flat[0]
    else:
        owner = np.zeros(1, dtype=np.dtype('uint8', metadata={'model': lower}))
        if storage == 'view':
            holder = owner.view('int8')
        elif storage == 'buffer':
            holder = np.frombuffer(memoryview(owner), dtype='int8')
        else:
            holder = owner.view([('feature', 'int8')])[0]

        def source(value=holder):
            while value.dtype.metadata is None:
                value = value.base
                if isinstance(value, memoryview):
                    value = value.obj
            return value.dtype.metadata['model']

    model = Member(source)
    if nested:
        model = GridSearchCV(model, {}, n_jobs=1, **opts)
    outer = GridSearchCV(Pipeline([('model', dummy)]), {'model': [dummy, model]}, pre_dispatch=1, n_jobs=2, **opts)
    if shared_write:
        with pytest.raises(ValueError, match='shared FrozenEstimator'):
            _fit_with_deadline(outer, X, y)
        assert not hasattr(outer, 'cv_results_')
    else:
        _fit_with_deadline(outer, X, y)
        np.testing.assert_array_equal(outer.cv_results_['mean_test_score'], [.75, 1.])
        np.testing.assert_array_equal(outer.predict(X), y)
    assert frozen.estimator is predictor


def test_opaque_structured_field_name_is_rejected_without_running_its_hash():
    from sklearn.preprocessing import FunctionTransformer
    from sklearn.tree import DecisionTreeClassifier

    calls = []
    class Name(str):
        def __hash__(self):
            calls.append('hash')
            return str.__hash__(self)

    y = np.tile([0, 1], 12)
    X = y[:, None]
    predictor = DecisionTreeClassifier(random_state=1).fit(X, y)
    frozen = FrozenEstimator(predictor)
    model = GridSearchCV(Pipeline([('leaf', frozen)]), {'leaf__estimator': [frozen]}, cv=2)
    array = np.empty(1, dtype=[(Name('model'), object)])
    array['model'][0] = model
    calls.clear()

    def transform(X, models=array):
        models['model'][0].fit(X, X[:, 0])
        return X

    outer = GridSearchCV(Pipeline([('transform', FunctionTransformer(transform)), ('tree', predictor)]),
                         {}, cv=2, n_jobs=2, scoring='accuracy', error_score=0.)
    with pytest.raises(ValueError, match='n_jobs=1'):
        _fit_with_deadline(outer, X, y)
    assert not calls and frozen.estimator is predictor and not hasattr(outer, 'cv_results_')


@pytest.mark.parametrize('replacement', [False, True])
def test_future_array_copy_detaches_its_unselected_owner(replacement):
    from sklearn.base import BaseEstimator, ClassifierMixin
    from sklearn.preprocessing import FunctionTransformer
    from sklearn.tree import DecisionTreeClassifier

    class Member(ClassifierMixin, BaseEstimator):
        def __init__(self, spec):
            self.spec = spec

        def fit(self, X, y):
            model = DecisionTreeClassifier(random_state=1) if self.spec.base is None else self.spec.base.dtype.metadata['model']
            self.model_ = model.fit(X, y)
            self.classes_ = self.model_.classes_
            return self

        def predict(self, X):
            return self.model_.predict(X)

    y = np.tile([0, 1], 12)
    X = y[:, None]
    predictor = DecisionTreeClassifier(random_state=1).fit(X, y)
    frozen = FrozenEstimator(predictor)
    writer = GridSearchCV(Pipeline([('leaf', frozen)]), {'leaf__estimator': [frozen]}, cv=2)
    view = np.zeros(1, dtype=np.dtype('uint8', metadata={'model': writer})).view('int8')
    model = Member(np.zeros(1) if replacement else view)
    middle = GridSearchCV(model, {'spec': [view]} if replacement else {}, cv=2, n_jobs=1)

    def transform(X, search=middle):
        search.fit(X, X[:, 0])
        return X

    outer = GridSearchCV(Pipeline([('transform', FunctionTransformer(transform)), ('tree', predictor)]),
                         {}, cv=2, n_jobs=2, pre_dispatch=1, scoring='accuracy', error_score='raise')
    _fit_with_deadline(outer, X, y)
    assert outer.best_score_ == 1. and frozen.estimator is predictor


@pytest.mark.parametrize('replacement', [False, True])
@pytest.mark.parametrize('deep', [False, True], ids=['cloned-dict', 'deepcopied-dict'])
@pytest.mark.parametrize('write', [False, True], ids=['whole-step', 'shared-write'])
def test_nested_dict_key_keeps_the_owner_only_when_sklearn_retains_the_key(replacement, deep, write):
    from sklearn.base import BaseEstimator, ClassifierMixin, clone
    from sklearn.dummy import DummyClassifier
    from sklearn.preprocessing import FunctionTransformer
    from sklearn.tree import DecisionTreeClassifier

    class Holder:
        def __init__(self, value):
            self.value = value

    class Member(ClassifierMixin, BaseEstimator):
        def __init__(self, pool):
            self.pool = pool

        def fit(self, X, y):
            mapping = self.pool.value if isinstance(self.pool, Holder) else self.pool[0]
            view = next(iter(mapping)).value
            model = (DecisionTreeClassifier(random_state=1) if view.base is None
                     else view.base.dtype.metadata['model'])
            self.model_ = model.fit(X, y)
            self.classes_ = self.model_.classes_
            return self

        def predict(self, X):
            return self.model_.predict(X)

    y = np.tile([0, 0, 0, 1], 12)
    X = y[:, None]
    predictor = DecisionTreeClassifier(random_state=1).fit(X, y)
    baseline = DummyClassifier(strategy='most_frequent').fit(X, y)
    frozen = FrozenEstimator(predictor)
    parameter = 'leaf__estimator' if write else 'leaf'
    options = dict(cv=KFold(2), scoring='accuracy', error_score='raise')
    lower = GridSearchCV(Pipeline([('leaf', frozen)]), [{parameter: [FrozenEstimator(baseline)]}, {}],
                         n_jobs=1, **options)
    view = np.zeros(1, dtype=np.dtype('uint8', metadata={'model': lower})).view('int8')
    key = Holder(view)
    mapping = {key: 1}
    pool = Holder(mapping) if deep else (mapping,)
    copied = clone(pool, safe=False)
    copied_key = next(iter(copied.value if deep else copied[0]))
    assert (copied_key is key) == (not deep)
    assert (copied_key.value.base is None) == deep
    middle = GridSearchCV(Member(None if replacement else pool), {'pool': [pool]} if replacement else {},
                          n_jobs=1, **options)

    def transform(X, search=middle):
        return search.fit(X, X[:, 0]).predict(X)[:, None]

    candidate = Pipeline([('features', FunctionTransformer(transform)), ('tree', predictor)])
    outer = GridSearchCV(Pipeline([('model', baseline)]), {'model': [baseline, candidate]},
                         n_jobs=2, pre_dispatch=1, **options)
    if write and not deep:
        with pytest.raises(ValueError, match='shared FrozenEstimator'):
            _fit_with_deadline(outer, X, y)
        assert not hasattr(outer, 'cv_results_')
    else:
        _fit_with_deadline(outer, X, y)
        for field in ('split0_test_score', 'split1_test_score', 'mean_test_score'):
            np.testing.assert_array_equal(outer.cv_results_[field], [.75, 1.])
        np.testing.assert_array_equal(outer.cv_results_['rank_test_score'], [2, 1])
        assert outer.best_index_ == 1
        np.testing.assert_array_equal(outer.predict(X), y)
    assert frozen.estimator is predictor


@pytest.mark.parametrize('container', ['series', 'subarray'])
@pytest.mark.parametrize('shared_write', [False, True], ids=['whole-step', 'shared-write'])
@pytest.mark.parametrize('keep_search', [False, True], ids=['clone-search', 'retain-search'])
def test_views_retained_in_copied_object_cells_keep_their_actual_owner(container, shared_write, keep_search):
    from sklearn.base import BaseEstimator, ClassifierMixin, clone
    from sklearn.dummy import DummyClassifier
    from sklearn.preprocessing import FunctionTransformer
    from sklearn.tree import DecisionTreeClassifier

    class Member(ClassifierMixin, BaseEstimator):
        def __init__(self, pool):
            self.pool = pool

        def fit(self, X, y):
            view = self.pool.iloc[0] if container == 'series' else self.pool['members'].flat[0]
            model = (DecisionTreeClassifier(random_state=1) if view.base is None
                     else view.base.dtype.metadata['model'])
            self.model_ = model.fit(X, y)
            self.classes_ = self.model_.classes_
            return self

        def predict(self, X):
            return self.model_.predict(X)

    y = np.tile([0, 0, 0, 1], 12)
    X = y[:, None]
    predictor = DecisionTreeClassifier(random_state=1).fit(X, y)
    frozen = FrozenEstimator(predictor)
    other = FrozenEstimator(DummyClassifier().fit(X, y))
    key = 'leaf__estimator' if shared_write else 'leaf'
    lower = GridSearchCV(Pipeline([('leaf', frozen)]), [{key: [other]}, {}], cv=2, n_jobs=1)
    view = np.zeros(1, dtype=np.dtype('uint8', metadata={'model': lower})).view('int8')
    if container == 'series':
        pool = pytest.importorskip('pandas').Series([view], dtype=object)
    else:
        pool = np.empty(1, dtype=[('members', object, (1,))])
        pool['members'].flat[0] = view
    # NumPy releases differ on whether copying a structured subarray of
    # objects also copies each view and detaches it from its backing array.
    copied = clone(pool, safe=False)
    cell = copied.iloc[0] if container == 'series' else copied['members'].flat[0]
    middle = GridSearchCV(Member(pool), {}, cv=2, n_jobs=1, error_score='raise')
    model = middle
    if keep_search:
        def transform(X, search=middle):
            return search.fit(X, X[:, 0]).predict(X)[:, None]
        model = Pipeline([('features', FunctionTransformer(transform)), ('tree', predictor)])
    outer = GridSearchCV(model, {}, cv=2, n_jobs=2, pre_dispatch=1, scoring='accuracy', error_score='raise')
    if shared_write and cell.base is not None:
        with pytest.raises(ValueError, match='shared FrozenEstimator'):
            _fit_with_deadline(outer, X, y)
        assert not hasattr(outer, 'cv_results_')
    else:
        _fit_with_deadline(outer, X, y)
        assert outer.best_score_ == 1.
    assert frozen.estimator is predictor


@pytest.mark.parametrize('location', ['attrs', 'cell', 'label', 'name', 'index-name'])
@pytest.mark.parametrize('write', [False, True], ids=['whole-step', 'shared-write'])
def test_series_copy_follows_the_view_reachable_by_the_fitted_member(location, write):
    pd = pytest.importorskip('pandas')
    from sklearn.base import BaseEstimator, ClassifierMixin, clone
    from sklearn.dummy import DummyClassifier
    from sklearn.preprocessing import FunctionTransformer
    from sklearn.tree import DecisionTreeClassifier

    class Label:
        def __init__(self, view):
            self.view = view

    def lookup(series):
        if location == 'attrs':
            return series.attrs['view']
        if location == 'cell':
            return series.iloc[0]
        if location == 'label':
            return series.index[0].view
        return (series.name if location == 'name' else series.index.name).view

    class Member(ClassifierMixin, BaseEstimator):
        def __init__(self, pool):
            self.pool = pool

        def fit(self, X, y):
            view = lookup(self.pool)
            model = (DecisionTreeClassifier(random_state=1) if view.base is None
                     else view.base.dtype.metadata['model'])
            self.model_ = model.fit(X, y)
            self.classes_ = self.model_.classes_
            return self

        def predict(self, X):
            return self.model_.predict(X)

    y = np.tile([0, 0, 0, 1], 12)
    X = y[:, None]
    predictor = DecisionTreeClassifier(random_state=1).fit(X, y)
    baseline = DummyClassifier(strategy='most_frequent').fit(X, y)
    frozen = FrozenEstimator(predictor)
    param = 'leaf__estimator' if write else 'leaf'
    options = dict(cv=KFold(2), scoring='accuracy', error_score='raise')
    lower = GridSearchCV(Pipeline([('leaf', frozen)]), [{param: [FrozenEstimator(baseline)]}, {}],
                         n_jobs=1, **options)
    view = np.zeros(1, dtype=np.dtype('uint8', metadata={'model': lower})).view('int8')
    series = pd.Series([view], dtype=object) if location == 'cell' else pd.Series([0.])
    if location == 'attrs':
        series.attrs['view'] = view
    elif location == 'label':
        series.index = pd.Index([Label(view)])
    elif location == 'name':
        series.name = Label(view)
    elif location == 'index-name':
        series.index.name = Label(view)
    copied_view = lookup(clone(series, safe=False))
    assert (copied_view is view) == (location != 'attrs')
    assert (copied_view.base is None) == (location == 'attrs')
    middle = GridSearchCV(Member(series), {}, n_jobs=1, **options)

    def transform(X, search=middle):
        return search.fit(X, X[:, 0]).predict(X)[:, None]

    candidate = Pipeline([('features', FunctionTransformer(transform)), ('tree', predictor)])
    outer = GridSearchCV(Pipeline([('model', baseline)]), {'model': [baseline, candidate]},
                         n_jobs=2, pre_dispatch=1, **options)
    if write and location != 'attrs':
        with pytest.raises(ValueError, match='shared FrozenEstimator'):
            _fit_with_deadline(outer, X, y)
        assert not hasattr(outer, 'cv_results_')
    else:
        _fit_with_deadline(outer, X, y)
        np.testing.assert_array_equal(outer.cv_results_['mean_test_score'], [.75, 1.])
        np.testing.assert_array_equal(outer.cv_results_['rank_test_score'], [2, 1])
        assert outer.best_index_ == 1
        np.testing.assert_array_equal(outer.predict(X), y)
    assert frozen.estimator is predictor


@pytest.mark.parametrize('kind', ['flat', 'broadcast', 'nditer'])
@pytest.mark.parametrize('shared_write', [False, True], ids=['whole-step', 'shared-write'])
def test_callable_retaining_numpy_iterator_preserves_candidate_ranking(kind, shared_write):
    from sklearn.dummy import DummyClassifier
    from sklearn.preprocessing import FunctionTransformer
    from sklearn.tree import DecisionTreeClassifier

    y = np.tile([0, 0, 0, 1], 8)
    X = y[:, None]
    good = DecisionTreeClassifier(random_state=1).fit(X, y)
    baseline = DummyClassifier(strategy='most_frequent').fit(X, y)
    wrapper = FrozenEstimator(good)
    key = 'leaf__estimator' if shared_write else 'leaf'
    options = dict(cv=KFold(2), scoring='accuracy', error_score='raise')
    models = np.empty(1, dtype=object)
    models[0] = GridSearchCV(Pipeline([('leaf', wrapper)]), [{key: [FrozenEstimator(baseline)]}, {}],
                             n_jobs=1, **options)
    if kind == 'flat':
        def transform(X, view=models.flat):
            return view[0].fit(X, X[:, 0]).predict(X)[:, None]
    elif kind == 'broadcast':
        def transform(X, view=np.broadcast(models)):
            return view.iters[0][0].fit(X, X[:, 0]).predict(X)[:, None]
    else:
        def transform(X, view=np.nditer(models, flags=['refs_ok'])):
            return view.value.item().fit(X, X[:, 0]).predict(X)[:, None]

    candidate = Pipeline([('features', FunctionTransformer(transform)), ('tree', good)])
    outer = GridSearchCV(Pipeline([('model', baseline)]), {'model': [baseline, candidate]},
                         n_jobs=2, pre_dispatch=1, **options)
    if shared_write:
        with pytest.raises(ValueError, match='shared FrozenEstimator'):
            _fit_with_deadline(outer, X, y)
        assert not hasattr(outer, 'cv_results_')
    else:
        _fit_with_deadline(outer, X, y)
        for field in ('split0_test_score', 'split1_test_score', 'mean_test_score'):
            np.testing.assert_array_equal(outer.cv_results_[field], [.75, 1.])
        assert outer.best_index_ == 1
        np.testing.assert_array_equal(outer.predict(X), y)
    assert wrapper.estimator is good


def _dtype_member_classifier(spec, storage='array'):
    from sklearn.base import BaseEstimator, ClassifierMixin

    class DTypeMember(ClassifierMixin, BaseEstimator):
        def __init__(self, spec):
            self.spec = spec

        def fit(self, X, y):
            value = self.spec
            if storage == 'literal':
                dtype = value()
            elif storage == 'shadow':
                dtype = np.ndarray.dtype.__get__(value)
            else:
                dtype = value.dtype
            if storage in ('structured', 'record', 'void'):
                dtype = dtype.fields['features'][0].subdtype[0]
            member = dtype.na_object if storage == 'string' else dtype.metadata['model']
            self.model_ = member.fit(X, y)
            self.classes_ = self.model_.classes_
            return self

        def predict(self, X):
            return self.model_.predict(X)

    return DTypeMember(spec)


@pytest.mark.parametrize('source', ['ref', 'method', 'proxy', 'selector', 'selected-selector', 'removed-selector',
                                    'method-selector', 'stored-table', 'stored-row', 'assigned-table',
                                    'displaced-table', 'future-table', 'alternate-table'])
@pytest.mark.parametrize('write', [False, True], ids=['whole-step', 'shared-write'])
def test_stored_search_in_callable_selection_preserves_scores_and_predictor(source, write):
    import weakref
    from sklearn.compose import ColumnTransformer
    from sklearn.dummy import DummyClassifier
    from sklearn.preprocessing import FunctionTransformer
    from sklearn.tree import DecisionTreeClassifier

    y = np.tile([0, 0, 0, 1], 16)
    X = np.column_stack([y, np.zeros_like(y)])
    predictor = DecisionTreeClassifier(random_state=0).fit(X, y)
    wrapper = FrozenEstimator(predictor)
    other = FrozenEstimator(DummyClassifier(strategy='most_frequent').fit(X, y))
    opts = dict(cv=KFold(2), scoring='accuracy', error_score='raise')
    key = 'leaf__estimator' if write else 'leaf'
    lower = GridSearchCV(Pipeline([('leaf', wrapper)]), [{key: [other]}, {}], n_jobs=1, **opts)
    reference = {'ref': weakref.ref, 'proxy': weakref.proxy,
                 'method': lambda value: weakref.WeakMethod(value.fit)}.get(source)
    calls = []

    def choose(X, target=(reference(lower) if reference else lower)):
        calls.append(True)
        X = np.asarray(X)
        if source == 'method':
            model = target()(X, X[:, 0])
        else:
            model = target() if source == 'ref' else target
            model.fit(X, X[:, 0])
        columns = [0] if model.best_score_ > .9 else [1]
        return X[:, columns] if reference else columns

    outer_grid, inner_grid = {}, {}
    if reference:
        transform = FunctionTransformer(choose)
    else:
        fixed = [('keep', 'passthrough', [0])]
        selected = [('keep', 'passthrough', choose)]
        if source == 'method-selector':
            from operator import methodcaller
            X = pytest.importorskip('pandas').DataFrame(X)
            selected = [('keep', 'passthrough', methodcaller('pipe', choose))]
        if source in ('stored-table', 'assigned-table', 'displaced-table', 'future-table', 'stored-row'):
            import sys
            class StoredRows(list):
                def __iter__(self):
                    assert sys._getframe(1).f_globals['__name__'] != 'dwd._threaded_pipeline'
                    return super().__iter__()
            class StoredRow(tuple):
                def __iter__(self):
                    assert sys._getframe(1).f_globals['__name__'] != 'dwd._threaded_pipeline'
                    return super().__iter__()
            selected = [StoredRow(selected[0])] if source == 'stored-row' else StoredRows(selected)
        if source == 'alternate-table':
            import copy
            class SelectedRows(list):
                def __init__(self, rows):
                    self.rows = rows

                def __iter__(self):
                    return iter(self.rows)

                def __len__(self):
                    return len(self.rows)

                def __getitem__(self, index):
                    return self.rows[index]

                def __deepcopy__(self, memo):
                    return type(self)(copy.deepcopy(self.rows, memo))
            selected = SelectedRows(selected)
        transform = ColumnTransformer(fixed if source in ('selected-selector', 'assigned-table', 'future-table')
                                      else selected)
        if source == 'assigned-table':
            outer_grid = {'select__transformers': [selected]}
        elif source in ('selected-selector', 'method-selector', 'future-table'):
            inner_grid = {'select__transformers': [selected]}
        elif source in ('removed-selector', 'displaced-table'):
            inner_grid = {'select__transformers': [fixed]}
    model = Pipeline([('select', transform), ('tree', DecisionTreeClassifier(random_state=1))])
    if inner_grid:
        model = GridSearchCV(model, inner_grid, n_jobs=1, **opts)
    outer = GridSearchCV(model, outer_grid, n_jobs=2, pre_dispatch=1, **opts)
    displaced = source in ('removed-selector', 'displaced-table')
    if source in ('proxy', 'future-table') or write and not displaced:
        diagnostic = {'proxy': 'weakref proxy', 'future-table': 'n_jobs=1'}.get(source, 'shared FrozenEstimator')
        with pytest.raises(ValueError, match=diagnostic):
            _fit_with_deadline(outer, X, y)
        assert not calls and not hasattr(outer, 'cv_results_')
    else:
        _fit_with_deadline(outer, X, y)
        for key in ('split0_test_score', 'split1_test_score', 'mean_test_score'):
            np.testing.assert_array_equal(outer.cv_results_[key], [1.])
        np.testing.assert_array_equal(outer.predict(X), y)
        assert bool(calls) == (not displaced)
    assert wrapper.estimator is predictor


@pytest.mark.parametrize('layout', ['direct', 'inner-search', 'native-router', 'application-router',
                                    'native-scalar', 'application-scalar'])
@pytest.mark.parametrize('shared_write', [False, True], ids=['whole-step', 'shared-write'])
@pytest.mark.parametrize('error_score', ['raise', 0., np.nan])
def test_transformer_implementing_estimator_protocol_preserves_public_ranking(layout, shared_write, error_score):
    from sklearn.base import BaseEstimator
    from sklearn.dummy import DummyClassifier
    from sklearn.preprocessing import FunctionTransformer
    from sklearn.tree import DecisionTreeClassifier

    class SearchTransformer:
        def __init__(self, search, multiplier=1):
            self.search = search
            self.multiplier = multiplier

        def get_params(self, deep=True):
            params = {'search': self.search, 'multiplier': self.multiplier}
            if deep:
                params.update(('search__' + key, value) for key, value in self.search.get_params().items())
            return params

        def set_params(self, **params):
            for key, value in params.items():
                field, sep, rest = key.partition('__')
                if sep:
                    getattr(self, field).set_params(**{rest: value})
                else:
                    setattr(self, field, value)
            return self

        def __sklearn_tags__(self):
            return FunctionTransformer().__sklearn_tags__()

        def fit(self, X, y):
            self.search.fit(X, y)
            return self

        def transform(self, X):
            return X * self.multiplier

    class NativeRouter(SearchTransformer):
        _get_param_names = classmethod(BaseEstimator._get_param_names.__func__)
        get_params = BaseEstimator.get_params
        set_params = BaseEstimator.set_params

    y = np.tile([0, 0, 0, 1], 8)
    X = y[:, None]
    predictor = DecisionTreeClassifier(random_state=1).fit(X, y)
    baseline = DummyClassifier(strategy='most_frequent').fit(X, y)
    public = FrozenEstimator(predictor)
    key = 'leaf__estimator' if shared_write else 'leaf'
    routed = layout in ('native-router', 'application-router')
    lower_grid = {key: [FrozenEstimator(baseline)]}
    lower = GridSearchCV(Pipeline([('leaf', public)]), {} if routed else lower_grid,
                         cv=2, n_jobs=1, error_score='raise')
    transformer = NativeRouter(lower) if layout.startswith('native-') else SearchTransformer(lower)
    model = Pipeline([('features', transformer), ('classifier', public)])
    if layout != 'direct':
        grid = {'features__search__param_grid': [lower_grid]} if routed else {}
        if layout.endswith('-scalar'):
            grid = {'features__multiplier': [1]}
        model = GridSearchCV(model, grid, cv=2, n_jobs=1, error_score='raise')
    outer = GridSearchCV(Pipeline([('model', baseline)]), {'model': [baseline, model]},
                         cv=KFold(2), n_jobs=2, pre_dispatch=1, scoring='accuracy', error_score=error_score)
    if shared_write or layout.startswith('application-'):
        with pytest.raises(ValueError, match='n_jobs=1'):
            _fit_with_deadline(outer, X, y)
        assert not hasattr(outer, 'cv_results_')
    else:
        _fit_with_deadline(outer, X, y)
        for field in ('split0_test_score', 'split1_test_score', 'mean_test_score'):
            np.testing.assert_array_equal(outer.cv_results_[field], [.75, 1.])
        assert outer.best_index_ == 1
        np.testing.assert_array_equal(outer.predict(X), y)
    assert public.estimator is predictor


@pytest.mark.parametrize('family', [dict, list, tuple])
@pytest.mark.parametrize('stored_field', [False, True], ids=['payload', 'attribute'])
@pytest.mark.parametrize('route', ['direct', 'nested', 'selected'])
@pytest.mark.parametrize('write', [False, True], ids=['whole-step', 'shared-write'])
def test_collection_backed_transformer_preserves_the_public_winner(family, stored_field, route, write):
    import sys
    from sklearn.base import clone
    from sklearn.dummy import DummyClassifier
    from sklearn.preprocessing import FunctionTransformer
    from sklearn.tree import DecisionTreeClassifier

    class Transformer(family):
        def __new__(cls, search):
            if family is tuple:
                return tuple.__new__(cls, (None if stored_field else search,))
            return family.__new__(cls)

        def __init__(self, search):
            value = None if stored_field else search
            if family is list:
                list.__init__(self, [value])
            elif family is dict:
                dict.__init__(self, search=value)
            if stored_field:
                self.member = search

        def stored_search(self):
            return self.member if stored_field else self['search' if family is dict else 0]

        def __iter__(self):
            # sklearn can iterate a selected sequence when formatting cv_results_.
            assert sys._getframe(1).f_globals['__name__'] != 'dwd._threaded_pipeline'
            return family.__iter__(self)

        def get_params(self, deep=True):
            assert sys._getframe(1).f_globals['__name__'] != 'dwd._threaded_pipeline'
            return {'search': self.stored_search()}

        def __sklearn_tags__(self):
            return FunctionTransformer().__sklearn_tags__()

        def fit(self, X, y):
            self.stored_search().fit(X, y)
            return self

        def transform(self, X):
            return X

    y = np.tile([0, 0, 0, 1], 12)
    X = y[:, None]
    predictor = DecisionTreeClassifier(random_state=1).fit(X, y)
    baseline = DummyClassifier(strategy='most_frequent').fit(X, y)
    frozen = FrozenEstimator(predictor)
    key = 'leaf__estimator' if write else 'leaf'
    options = dict(cv=KFold(2), scoring='accuracy', error_score='raise')
    lower = GridSearchCV(Pipeline([('leaf', frozen)]), {key: [FrozenEstimator(baseline)]}, n_jobs=1, **options)
    transform = Transformer(lower)
    assert clone(transform).stored_search().estimator.named_steps['leaf'] is frozen
    model = Pipeline([('features', 'passthrough' if route == 'selected' else transform), ('classifier', frozen)])
    if route != 'direct':
        grid = {'features': [transform]} if route == 'selected' else {}
        model = GridSearchCV(model, grid, n_jobs=1, **options)
    outer = GridSearchCV(Pipeline([('model', baseline)]), {'model': [baseline, model]},
                         n_jobs=2, pre_dispatch=1, **options)
    if write:
        with pytest.raises(ValueError, match='shared FrozenEstimator'):
            _fit_with_deadline(outer, X, y)
        assert not hasattr(outer, 'cv_results_')
    else:
        _fit_with_deadline(outer, X, y)
        for field in ('split0_test_score', 'split1_test_score', 'mean_test_score'):
            np.testing.assert_array_equal(outer.cv_results_[field], [.75, 1.])
        np.testing.assert_array_equal(outer.cv_results_['rank_test_score'], [2, 1])
        assert outer.best_index_ == 1
        np.testing.assert_array_equal(outer.predict(X), y)
    assert frozen.estimator is predictor


@pytest.mark.parametrize('inherited', [False, True], ids=['borrowed', 'inherited'])
@pytest.mark.parametrize('slot', [False, True], ids=['dict', 'slot'])
@pytest.mark.parametrize('layout', ['direct', 'nested', 'reconfigured'])
@pytest.mark.parametrize('write', [False, True], ids=['whole-step', 'shared-write'])
def test_property_backed_search_preserves_candidate_ranking(inherited, slot, layout, write):
    import sys
    from sklearn.base import BaseEstimator
    from sklearn.dummy import DummyClassifier
    from sklearn.preprocessing import FunctionTransformer
    from sklearn.tree import DecisionTreeClassifier

    class ParameterMethods:
        _get_param_names = classmethod(BaseEstimator._get_param_names.__func__)
        get_params = BaseEstimator.get_params
        set_params = BaseEstimator.set_params

    class Transformer(BaseEstimator if inherited else ParameterMethods):
        __slots__ = ('_search',) if slot else ()

        def __init__(self, search):
            self._search = search

        @property
        def search(self):
            assert sys._getframe(1).f_globals.get('__name__') != 'dwd._threaded_pipeline'
            return self._search

        def __sklearn_tags__(self):
            return FunctionTransformer().__sklearn_tags__()

        def fit(self, X, y):
            self.search.fit(X, y)
            return self

        def transform(self, X):
            return X

    y = np.tile([0, 0, 0, 1], 8)
    X = y[:, None]
    predictor = DecisionTreeClassifier(random_state=1).fit(X, y)
    baseline = DummyClassifier(strategy='most_frequent').fit(X, y)
    public = FrozenEstimator(predictor)
    inner_grid = {'leaf__estimator' if write else 'leaf': [FrozenEstimator(baseline)]}
    options = dict(cv=KFold(2), error_score='raise', scoring='accuracy')
    lower = GridSearchCV(Pipeline([('leaf', public)]), {} if layout == 'reconfigured' else inner_grid,
                         n_jobs=1, **options)
    transformer = Transformer(lower)
    assert ('_search' in vars(transformer)) != slot
    model = Pipeline([('features', transformer), ('classifier', public)])
    if layout != 'direct':
        grid = {'features__search__param_grid': [inner_grid]} if layout == 'reconfigured' else {}
        model = GridSearchCV(model, grid, n_jobs=1, **options)
    outer = GridSearchCV(Pipeline([('model', baseline)]), {'model': [baseline, model]},
                         n_jobs=2, pre_dispatch=1, **options)
    if write or layout == 'reconfigured':
        with pytest.raises(ValueError, match='n_jobs=1'):
            _fit_with_deadline(outer, X, y)
        assert not hasattr(outer, 'cv_results_')
    else:
        _fit_with_deadline(outer, X, y)
        for field in ('split0_test_score', 'split1_test_score', 'mean_test_score'):
            np.testing.assert_array_equal(outer.cv_results_[field], [.75, 1.])
        assert outer.best_index_ == 1
        np.testing.assert_array_equal(outer.predict(X), y)
    assert public.estimator is predictor


@pytest.mark.parametrize('nested', [False, True])
@pytest.mark.parametrize('write', [False, True], ids=['whole-step', 'shared-write'])
@pytest.mark.parametrize('implementation, accessor', [
    ('native', 'property'), ('dict', 'property'), ('list', 'property'), ('custom', 'property'),
    ('native', 'descriptor'), ('dict', 'descriptor'), ('custom', 'descriptor'),
    ('overridden', 'class-default'), ('native', 'redirected-lookup'),
    ('static-partial', 'class-default'), ('partialmethod', 'class-default'),
    ('retained-view', 'class-default'), ('callable-descriptor', 'class-default'),
    ('missing-parameter', 'missing'), ('property-method', 'missing'), ('named-helper', 'class-default'),
    ('bound-helper', 'class-default'), ('bound-partial-helper', 'class-default'),
    ('super-getter', 'missing'), ('instance-reader', 'missing'), ('saved-instance-reader', 'missing'),
    ('class-reader', 'class-default'), ('instance-reader-chain', 'class-default'),
    ('delegate-getattr', 'class-default'),
    ('local-lambda', 'class-default'), ('local-generator', 'class-default'), ('local-super', 'missing'),
    ('local-class', 'class-default'), ('class-method', 'class-default'), ('closure-reader', 'class-default'),
    ('default-reader', 'class-default'), ('container-reader', 'class-default'),
])
def test_search_in_a_declared_parameter_getter(implementation, accessor, nested, write):
    from functools import partial, partialmethod
    import sys
    from sklearn.base import BaseEstimator, clone
    from sklearn.dummy import DummyClassifier
    from sklearn.preprocessing import FunctionTransformer
    from sklearn.tree import DecisionTreeClassifier

    y = np.tile([0, 0, 0, 1], 8)
    X = y[:, None]
    predictor = DecisionTreeClassifier(random_state=1).fit(X, y)
    baseline = DummyClassifier(strategy='most_frequent').fit(X, y)
    public = FrozenEstimator(predictor)
    key = 'leaf__estimator' if write else 'leaf'
    options = dict(cv=KFold(2), scoring='accuracy', error_score='raise')
    lower = GridSearchCV(Pipeline([('leaf', public)]), {key: [FrozenEstimator(baseline)]}, n_jobs=1, **options)

    def configure(X, y):
        lower.fit(X, y)

    class Property:
        @property
        def func(self):
            assert sys._getframe(1).f_globals.get('__name__') != 'dwd._threaded_pipeline'
            return configure

    class Accessor:
        def __get__(self, instance, owner=None):
            assert sys._getframe(1).f_globals.get('__name__') != 'dwd._threaded_pipeline'
            return configure

    class Descriptor:
        func = Accessor()

    class Default:
        func = None

    class Redirect(Default):
        def __getattribute__(self, name):
            if name == 'func':
                assert sys._getframe(1).f_globals.get('__name__') != 'dwd._threaded_pipeline'
                return object.__getattribute__(self, '_selected')
            return object.__getattribute__(self, name)

    class CustomParameters:
        def get_params(self, deep=True):
            assert sys._getframe(1).f_globals.get('__name__') != 'dwd._threaded_pipeline'
            return {'func': self._selected if accessor == 'class-default' else self.func}

    class OverriddenParameters(CustomParameters, BaseEstimator):
        pass

    def read(*, func, deep=True):
        return {'func': func}

    class StaticPartial(BaseEstimator):
        get_params = staticmethod(partial(read, func=configure))

    def read_method(self, *, func, deep=True):
        return read(func=func, deep=deep)

    class PartialMethod(BaseEstimator):
        get_params = partialmethod(read_method, func=configure)

    def read_owner(*, view, deep=True):
        return {'func': view.base[0]}

    class RetainedView(BaseEstimator):
        # The native clone retains this adapter's view through the class.
        # A NumPy deepcopy would detach it from the owner holding configure.
        get_params = staticmethod(partial(read_owner, view=np.array([configure, None], dtype=object)[1:]))

    class ReadParameters:
        def __call__(self, deep=True, func=configure):
            return read(func=func, deep=deep)

    class CallableDescriptor(BaseEstimator):
        get_params = staticmethod(ReadParameters())

    class MissingParameter(BaseEstimator):
        def __getattr__(self, name):
            if name == 'func':
                return configure
            raise AttributeError(name)

    class PropertyMethod(BaseEstimator):
        @property
        def get_params(self):
            return partial(read, func=configure)

    class NamedHelper(BaseEstimator):
        def get_params(self, deep=True):
            return {'func': self._selected()}

        def _selected(self):
            return configure

    class Reader:
        def read(self, deep=True):
            return {'func': self.selected()}

        def selected(self):
            return configure

    class BoundHelper(BaseEstimator):
        get_params = staticmethod(Reader().read)

    class BoundPartialHelper(BaseEstimator):
        get_params = staticmethod(partial(Reader.read, Reader()))

    class ParentGetter(BaseEstimator):
        def get_params(self, deep=True):
            return read(func=configure, deep=deep)

    class SuperGetter(ParentGetter):
        def get_params(self, deep=True):
            return super().get_params(deep)

    class ClassReader(BaseEstimator):
        reader = Reader()

        def get_params(self, deep=True):
            delegate = self.reader
            return delegate.read(deep=deep)

    class Delegate:
        def __getattr__(self, name):
            if name == 'read':
                return partial(read, func=configure)
            raise AttributeError(name)

    class DelegateReader(ClassReader):
        reader = Delegate()

    # A method outside the accessor's code must not make a read-only
    # configuration look like it selects a different, modifying search.
    dormant = GridSearchCV(Pipeline([('leaf', public)]), {'leaf__estimator': [FrozenEstimator(baseline)]},
                           n_jobs=1, **options)

    class LocalLambda(NamedHelper):
        def get_params(self, deep=True):
            def select():
                return (lambda: self._selected())()
            return {'func': select()}

        def unused(self):
            return dormant

    class LocalGenerator(NamedHelper):
        def get_params(self, deep=True):
            return {'func': next(self._selected() for _ in (None,))}

    class LocalSuper(ParentGetter):
        def get_params(self, deep=True):
            def inherited(receiver):
                return super().get_params(deep=deep)
            return inherited(self)

    inactive = None if write else dormant

    class LocalClass(NamedHelper):
        def get_params(self, deep=True):
            class Selected:
                func = self._selected()

                def unused(instance):
                    return inactive

            return {'func': Selected.func}

    class LocalClassMethod(NamedHelper):
        def get_params(self, deep=True):
            class Selected:
                @staticmethod
                def choose():
                    return self._selected()

                def unused(instance):
                    return inactive

            return {'func': Selected.choose()}

    reader = Reader()

    class ClosureReader(BaseEstimator):
        def get_params(self, deep=True):
            return reader.read(deep=deep)

    class DefaultReader(BaseEstimator):
        def get_params(self, deep=True, *, delegate=reader):
            return delegate.read(deep=deep)

    class ContainerReader(BaseEstimator):
        def get_params(self, deep=True, delegates=({'model': reader},)):
            return delegates[0]['model'].read(deep=deep)

    class NoDefault:
        pass

    class DictEstimator(dict, BaseEstimator):
        pass

    class ListEstimator(list, BaseEstimator):
        pass

    parameter = {'property': Property, 'descriptor': Descriptor, 'class-default': Default, 'missing': NoDefault,
                 'redirected-lookup': Redirect}[accessor]
    protocol = {'native': BaseEstimator, 'dict': DictEstimator, 'list': ListEstimator,
                'custom': CustomParameters, 'overridden': OverriddenParameters, 'static-partial': StaticPartial,
                'partialmethod': PartialMethod, 'retained-view': RetainedView,
                'callable-descriptor': CallableDescriptor, 'missing-parameter': MissingParameter,
                'property-method': PropertyMethod, 'named-helper': NamedHelper, 'bound-helper': BoundHelper,
                'bound-partial-helper': BoundPartialHelper, 'super-getter': SuperGetter, 'class-reader': ClassReader,
                'instance-reader': BaseEstimator, 'saved-instance-reader': BaseEstimator,
                'instance-reader-chain': ClassReader, 'delegate-getattr': DelegateReader,
                'local-lambda': LocalLambda, 'local-generator': LocalGenerator,
                'local-super': LocalSuper, 'local-class': LocalClass, 'class-method': LocalClassMethod,
                'closure-reader': ClosureReader, 'default-reader': DefaultReader,
                'container-reader': ContainerReader}[implementation]

    class Transformer(parameter, protocol):
        def __init__(self, func):
            if implementation == 'overridden' or accessor == 'redirected-lookup':
                self._selected = func
            if implementation in ('instance-reader', 'saved-instance-reader'):
                self.get_params = Reader().read
                if implementation == 'saved-instance-reader':
                    self.func = func
            if implementation == 'instance-reader-chain':
                self.reader = Reader()

        def __sklearn_tags__(self):
            return FunctionTransformer().__sklearn_tags__()

        def fit(self, X, y):
            self.get_params(deep=False)['func'](X, y)
            return self

        def transform(self, X):
            return X

    transformer = Transformer(configure)
    assert clone(transformer).get_params(deep=False)['func'] is configure
    model = Pipeline([('features', transformer), ('classifier', public)])
    if nested:
        model = GridSearchCV(model, {}, n_jobs=1, **options)
    outer = GridSearchCV(Pipeline([('model', baseline)]), {'model': [baseline, model]},
                         n_jobs=2, pre_dispatch=1, **options)
    if write:
        with pytest.raises(ValueError, match='n_jobs=1'):
            _fit_with_deadline(outer, X, y)
        assert not hasattr(outer, 'cv_results_')
    else:
        _fit_with_deadline(outer, X, y)
        for field in ('split0_test_score', 'split1_test_score', 'mean_test_score'):
            np.testing.assert_array_equal(outer.cv_results_[field], [.75, 1.])
        np.testing.assert_array_equal(outer.cv_results_['rank_test_score'], [2, 1])
        assert outer.best_index_ == 1
        np.testing.assert_array_equal(outer.predict(X), y)
    assert public.estimator is predictor


@pytest.mark.parametrize('storage', ['cell', 'structured-cell', 'dtype', 'view-owner', 'instance-slot', 'record'])
@pytest.mark.parametrize('nested', [False, True], ids=['pipeline', 'inner-grid'])
@pytest.mark.parametrize('write', [False, True], ids=['whole-step', 'shared-write'])
def test_array_backed_transformer_keeps_the_public_predictor_and_winner(storage, nested, write):
    from sklearn.base import clone
    from sklearn.dummy import DummyClassifier
    from sklearn.preprocessing import FunctionTransformer
    from sklearn.tree import DecisionTreeClassifier

    class Transformer(np.void if storage == 'record' else np.ndarray):
        __slots__ = ('member', '__dict__')
        __eq__ = object.__eq__
        __ne__ = object.__ne__

        def __new__(cls, search):
            if storage == 'record':
                records = np.empty(1, dtype=(cls, [('member', object)]))
                records['member'][0] = search
                return records[0]
            if storage == 'view-owner':
                owner = np.array([search, None], dtype=object)
                return owner[1:].view(cls)
            if storage == 'dtype':
                return np.ndarray.__new__(cls, (1,), dtype=np.dtype('f8', metadata={'member': search}))
            if storage == 'instance-slot':
                result = np.ndarray.__new__(cls, (1,))
                result.member = search
                return result
            if storage == 'structured-cell':
                result = np.ndarray.__new__(cls, (1,), dtype=[('member', object, (1,))])
                result['member'][0, 0] = search
                return result
            result = np.ndarray.__new__(cls, (1,), dtype=object)
            result[0] = search
            return result

        def get_params(self, deep=True):
            if storage == 'view-owner':
                owner = self
                while owner.base is not None:
                    owner = owner.base
                search = owner[0]
            elif storage == 'dtype':
                search = self.dtype.metadata['member']
            elif storage == 'instance-slot':
                search = self.member
            elif storage == 'record':
                search = self['member']
            elif storage == 'structured-cell':
                search = self['member'][0, 0]
            else:
                search = self[0]
            return {'search': search}

        def __sklearn_tags__(self):
            return FunctionTransformer().__sklearn_tags__()

        def fit(self, X, y):
            self.get_params()['search'].fit(X, y)
            return self

        def transform(self, X):
            return X

    y = np.tile([0, 0, 0, 1], 8)
    X = y[:, None]
    good = DecisionTreeClassifier(random_state=1).fit(X, y)
    majority = DummyClassifier(strategy='most_frequent').fit(X, y)
    public = FrozenEstimator(good)
    options = dict(cv=KFold(2), scoring='accuracy', error_score='raise', pre_dispatch=1)
    lower = GridSearchCV(Pipeline([('leaf', public)]),
                         {'leaf__estimator' if write else 'leaf': [FrozenEstimator(majority)]},
                         n_jobs=1, **options)
    transform = Transformer(lower)
    assert clone(transform).get_params()['search'].estimator.named_steps['leaf'] is public
    model = Pipeline([('features', transform), ('model', public)])
    if nested:
        model = GridSearchCV(model, {}, n_jobs=1, **options)
    outer = GridSearchCV(Pipeline([('model', majority)]), {'model': [majority, model]}, n_jobs=2, **options)
    if write:
        with pytest.raises(ValueError, match='shared FrozenEstimator'):
            _fit_with_deadline(outer, X, y)
        assert not hasattr(outer, 'cv_results_')
    else:
        _fit_with_deadline(outer, X, y)
        for field in ('split0_test_score', 'split1_test_score', 'mean_test_score'):
            np.testing.assert_array_equal(outer.cv_results_[field], [.75, 1.])
        np.testing.assert_array_equal(outer.cv_results_['rank_test_score'], [2, 1])
        assert outer.best_index_ == 1
        np.testing.assert_array_equal(outer.predict(X), y)
    assert public.estimator is good


def test_threaded_search_accepts_an_application_callable_with_a_data_stream():
    from io import BytesIO
    from sklearn.preprocessing import FunctionTransformer
    from sklearn.tree import DecisionTreeClassifier

    def scale(X, config=BytesIO(b'2')):
        return X * int(config.getvalue())

    y = np.tile([0, 1], 16)
    X = y[:, None]
    model = Pipeline([('scale', FunctionTransformer(scale)), ('tree', DecisionTreeClassifier(random_state=1))])
    inner = GridSearchCV(model, {'tree__max_depth': [1, 2]}, cv=2, n_jobs=1)
    outer = GridSearchCV(inner, {}, cv=2, n_jobs=2, scoring='accuracy', error_score='raise')
    _fit_with_deadline(outer, X, y)
    for field in ('split0_test_score', 'split1_test_score', 'mean_test_score'):
        np.testing.assert_array_equal(outer.cv_results_[field], [1.])
    np.testing.assert_array_equal(outer.predict(X), y)


@pytest.mark.parametrize('source', ['dead-ref', 'dead-method', 'copied-proxy', 'direct-ref'])
def test_ordinary_callable_data_with_weak_references(source):
    import weakref
    from sklearn.preprocessing import FunctionTransformer
    from sklearn.tree import DecisionTreeClassifier

    class Holder:
        def columns(self):
            return [0]

    holder = Holder()
    ref = weakref.WeakMethod(holder.columns) if source == 'dead-method' else weakref.ref(holder)
    if source.startswith('dead-'):
        del holder
        assert ref() is None
        def choose(X, ref=ref):
            assert ref() is None
            return X
        transform = FunctionTransformer(choose)
    else:
        def choose(X, value):
            obj = value() if source == 'direct-ref' else value
            return X[:, obj.columns()]
        value = ref if source == 'direct-ref' else weakref.proxy(holder)
        transform = FunctionTransformer(choose, kw_args={'value': value})
    y = np.tile([0, 1], 12)
    model = Pipeline([('features', transform), ('tree', DecisionTreeClassifier(random_state=2))])
    inner = GridSearchCV(model, {}, n_jobs=1, cv=2, scoring='accuracy', error_score='raise')
    outer = GridSearchCV(inner, {}, n_jobs=2, cv=2, scoring='accuracy', error_score='raise')
    _fit_with_deadline(outer, y[:, None], y)
    assert outer.best_score_ == 1.


@pytest.mark.parametrize('kind', ['attrgetter', 'itemgetter', 'methodcaller', 'method-keyword', 'pattern'])
def test_nested_stock_column_selectors_preserve_scores_and_refit(kind):
    import operator
    import re
    from sklearn.compose import ColumnTransformer, make_column_selector
    from sklearn.tree import DecisionTreeClassifier

    pd = pytest.importorskip('pandas')
    y = np.tile([0, 1], 12)
    X = pd.DataFrame({'feature': y})
    if kind in ('itemgetter', 'method-keyword'):
        # A Series of column labels is a valid sklearn column selection.
        labels = [f'feature_{i}' for i in range(len(y))]
        X = pd.DataFrame({name: y for name in labels})
        X['selected'] = pd.Series(labels, dtype=object)
    # sklearn's older column selector accepts object-dtype labels. Newer
    # pandas defaults to its extension string dtype for both columns and data.
    X.columns = pd.Index(X.columns, dtype=object)
    selector = {'attrgetter': operator.attrgetter('columns'), 'itemgetter': operator.itemgetter('selected'),
                'methodcaller': operator.methodcaller('keys'),
                'method-keyword': operator.methodcaller('xs', key='selected', axis=1),
                'pattern': make_column_selector(pattern=re.compile('^feature$'))}[kind]
    features = ColumnTransformer([('select', 'passthrough', selector)])
    model = Pipeline([('features', features), ('tree', DecisionTreeClassifier(random_state=1))])
    opts = dict(cv=2, scoring='accuracy', error_score='raise')
    inner = GridSearchCV(model, {}, n_jobs=1, **opts)
    outer = GridSearchCV(inner, {}, n_jobs=2, **opts)
    _fit_with_deadline(outer, X, y)
    for key in ('split0_test_score', 'split1_test_score', 'mean_test_score'):
        np.testing.assert_array_equal(outer.cv_results_[key], [1.])
    np.testing.assert_array_equal(outer.predict(X), y)


@pytest.mark.parametrize('keyword', [False, True], ids=['copied-position', 'retained-keyword'])
@pytest.mark.parametrize('write', [False, True], ids=['whole-step', 'shared-write'])
def test_native_method_selector_respects_the_copied_argument_storage(keyword, write):
    from operator import methodcaller
    from sklearn.compose import ColumnTransformer
    from sklearn.dummy import DummyClassifier
    from sklearn.tree import DecisionTreeClassifier

    pd = pytest.importorskip('pandas')
    y = np.tile([0, 0, 0, 1], 8)
    X = pd.DataFrame({'feature': y, 'other': np.zeros_like(y)})
    predictor = DecisionTreeClassifier(random_state=1).fit(X, y)
    wrapped = FrozenEstimator(predictor)
    other = FrozenEstimator(DummyClassifier().fit(X, y))
    key = 'leaf__estimator' if write else 'leaf'
    opts = dict(cv=KFold(2), scoring='accuracy', error_score='raise')
    lower = GridSearchCV(Pipeline([('leaf', wrapped)]), [{key: [other]}, {}], n_jobs=1, **opts)
    owner = np.zeros(1, dtype=np.dtype('uint8', metadata={'model': lower}))
    view = owner.view(np.uint8)

    def columns(frame, payload):
        if payload.base is None:
            return ['feature']
        score = payload.base.dtype.metadata['model'].fit(frame, frame['feature']).best_score_
        return ['feature'] if score > .9 else ['other']

    choose = methodcaller('pipe', columns, payload=view) if keyword else methodcaller('pipe', columns, view)
    transform = ColumnTransformer([('keep', 'passthrough', choose)])
    model = Pipeline([('features', transform), ('tree', DecisionTreeClassifier(random_state=2))])
    inner = GridSearchCV(model, {}, n_jobs=1, **opts)
    outer = GridSearchCV(inner, {}, n_jobs=2, pre_dispatch=1, **opts)
    if keyword and write:
        with pytest.raises(ValueError, match='shared FrozenEstimator'):
            _fit_with_deadline(outer, X, y)
        assert not hasattr(outer, 'cv_results_')
    else:
        _fit_with_deadline(outer, X, y)
        assert outer.best_score_ == 1.
        np.testing.assert_array_equal(outer.predict(X), y)
    assert wrapped.estimator is predictor


@pytest.mark.parametrize('refit', [False, True])
@pytest.mark.parametrize('nested', [False, True])
@pytest.mark.parametrize('shared_write', [False, True], ids=['whole-step', 'shared-write'])
def test_search_in_numeric_array_dtype_retains_caller_prediction_and_winner(refit, nested, shared_write):
    from sklearn.base import clone
    from sklearn.dummy import DummyClassifier
    from sklearn.tree import DecisionTreeClassifier

    y = np.tile([0, 0, 0, 1], 16)
    X = y[:, None]
    predictor = DecisionTreeClassifier(random_state=1).fit(X, y)
    dummy = DummyClassifier(strategy='most_frequent').fit(X, y)
    frozen = FrozenEstimator(predictor)
    key = 'leaf__estimator' if shared_write else 'leaf'
    opts = dict(cv=KFold(2), scoring='accuracy', error_score='raise')
    lower = GridSearchCV(Pipeline([('leaf', frozen)]), [{key: [FrozenEstimator(dummy)]}, {}], n_jobs=1, **opts)
    array = np.zeros(1, dtype=np.dtype('uint8', metadata={'model': lower}))
    assert clone(array, safe=False).dtype.metadata['model'] is lower
    model = _dtype_member_classifier(array)
    if nested:
        model = GridSearchCV(model, {}, n_jobs=1, **opts)
    outer = GridSearchCV(Pipeline([('model', dummy)]), {'model': [dummy, model]}, n_jobs=2, pre_dispatch=1,
                         refit=refit, **opts)
    if shared_write:
        with pytest.raises(ValueError, match='shared FrozenEstimator'):
            _fit_with_deadline(outer, X, y)
        assert not hasattr(outer, 'cv_results_')
    else:
        _fit_with_deadline(outer, X, y)
        for key in ('split0_test_score', 'split1_test_score', 'mean_test_score'):
            np.testing.assert_array_equal(outer.cv_results_[key], [.75, 1.])
        assert outer.best_index_ == 1
        if refit:
            np.testing.assert_array_equal(outer.predict(X), y)
    assert frozen.estimator is predictor


@pytest.mark.parametrize('storage', ['structured', 'void', 'record', 'literal', 'masked', 'series', 'shadow', 'string'])
def test_dtype_storage_reaches_its_active_search_without_application_getters(storage):
    from sklearn.dummy import DummyClassifier
    from sklearn.tree import DecisionTreeClassifier

    class ShadowDtype(np.ndarray):
        @property
        def dtype(self):
            raise AssertionError('application dtype property was called')

    y = np.tile([0, 1], 12)
    X = y[:, None]
    predictor = DecisionTreeClassifier(random_state=1).fit(X, y)
    frozen = FrozenEstimator(predictor)
    lower = GridSearchCV(Pipeline([('leaf', frozen)]), {'leaf__estimator': [FrozenEstimator(DummyClassifier().fit(X, y))]},
                         cv=2, n_jobs=1, scoring='accuracy')
    dtype = np.dtype('uint8', metadata={'model': lower})
    array = np.zeros(1, dtype=dtype)
    if storage in ('structured', 'record', 'void'):
        array = np.zeros(1, dtype=[('features', dtype, (2,))])
        spec = array if storage == 'structured' else (array.view(np.recarray) if storage == 'record' else array)[0]
    elif storage == 'literal':
        spec = lambda value=dtype: value
    elif storage == 'masked':
        spec = np.ma.array(array)
    elif storage == 'series':
        spec = pytest.importorskip('pandas').Series(array)
    elif storage == 'shadow':
        spec = array.view(ShadowDtype)
    else:
        if not hasattr(np.dtypes, 'StringDType'):
            pytest.skip('requires NumPy StringDType')
        spec = np.array(['entry'], dtype=np.dtypes.StringDType(na_object=lower))
    outer = GridSearchCV(_dtype_member_classifier(spec, storage), {}, cv=2, n_jobs=2, scoring='accuracy', error_score=0.)
    with pytest.raises(ValueError, match='shared FrozenEstimator'):
        _fit_with_deadline(outer, X, y)
    assert frozen.estimator is predictor and not hasattr(outer, 'cv_results_')


@requires_callbacks
def test_read_only_frozen_step_in_dtype_metadata_coordinates_fold_callbacks():
    from sklearn.dummy import DummyClassifier
    from sklearn.tree import DecisionTreeClassifier

    class Prefit(DecisionTreeClassifier):
        def __sklearn_is_fitted__(self):
            time.sleep(.04)
            return hasattr(self, 'tree_')

    y = np.tile([0, 0, 0, 1], 8)
    X = y[:, None]
    predictor = Prefit(max_depth=1).fit(X, y)
    frozen = FrozenEstimator(predictor)
    array = np.zeros(1, dtype=np.dtype('uint8', metadata={'model': Pipeline([('leaf', frozen)])}))
    model = _dtype_member_classifier(array)
    outer = GridSearchCV(Pipeline([('model', model)]), {'model': [model, DummyClassifier()]},
                         cv=KFold(2), n_jobs=2, scoring='accuracy', error_score=0.)
    _fit_with_deadline(outer, X, y)
    for key in ('split0_test_score', 'split1_test_score', 'mean_test_score'):
        np.testing.assert_array_equal(outer.cv_results_[key], [1., .75])
    np.testing.assert_array_equal(outer.predict(X), y)
    assert not any('_parent_callback_ctx' in vars(obj) for obj in (frozen, predictor))


@pytest.mark.parametrize('source', ['random-state', 'bit-generator', 'seed-sequence', 'dtype', 'field-metadata',
                                    'seed-metadata', 'rng-factory'])
def test_nested_numpy_data_requires_an_unmodified_copy_path(source, monkeypatch):
    import copyreg
    from sklearn.base import clone
    from sklearn.preprocessing import FunctionTransformer
    from sklearn.tree import DecisionTreeClassifier

    if source == 'field-metadata':
        value = np.dtype([('field', np.dtype('float32', metadata={'application': object()}))])
    elif source == 'seed-metadata':
        entropy = np.array([17], dtype=np.dtype('uint32', metadata={'application': object()}))
        value = np.random.default_rng(np.random.SeedSequence(entropy))
    elif source == 'rng-factory':
        from numpy.random import _pickle
        value = np.random.RandomState(17)
        original = _pickle.__randomstate_ctor
        monkeypatch.setattr(_pickle, '__randomstate_ctor', lambda *args: original(*args))
    else:
        if source == 'dtype':
            target = value = np.dtype('float32')
        elif source == 'random-state':
            target = value = np.random.RandomState(17)
        else:
            value = np.random.default_rng(17)
            target = value.bit_generator if source == 'bit-generator' else value.bit_generator._seed_seq
        monkeypatch.setitem(copyreg.dispatch_table, type(target), lambda obj: obj.__reduce__())

    calls = []
    def features(X, value):
        calls.append(True)
        return X

    model = Pipeline([('features', FunctionTransformer(features, kw_args={'value': value})),
                      ('tree', DecisionTreeClassifier(random_state=1))])
    y = np.tile([0, 1], 12)
    inner = GridSearchCV(model, {}, cv=2, n_jobs=1, scoring='accuracy', error_score='raise')
    outer = GridSearchCV(inner, {}, cv=2, n_jobs=2, scoring='accuracy', error_score=0.)
    if source == 'seed-metadata':
        # Some native copies reconstruct their seed from an integer. The
        # original metadata then plays no part in this fold's future copies.
        copied_entropy = clone(value, safe=False).bit_generator._seed_seq.entropy
        if getattr(getattr(copied_entropy, 'dtype', None), 'metadata', None) is None:
            _fit_with_deadline(outer, y[:, None], y)
            assert calls and outer.best_score_ == 1.
            return
    with pytest.raises(ValueError, match='n_jobs=1'):
        _fit_with_deadline(outer, y[:, None], y)
    assert not calls and not hasattr(outer, 'cv_results_')


@pytest.mark.parametrize('parameter', ['alpha', 'C', 'random_state', 'n_jobs', 'binary__threshold'])
def test_numeric_sampling_in_nested_stock_fit_matches_sequential_search(parameter):
    from scipy.stats import loguniform, randint, uniform
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression, RidgeClassifier
    from sklearn.model_selection import RandomizedSearchCV
    from sklearn.preprocessing import Binarizer
    from sklearn.tree import DecisionTreeClassifier

    cases = {
        'alpha': (RidgeClassifier(), loguniform(.01, 1.)),
        'C': (LogisticRegression(), loguniform(.1, 2.)),
        'random_state': (DecisionTreeClassifier(), randint(1, 100)),
        'n_jobs': (RandomForestClassifier(n_estimators=2, random_state=1), randint(1, 2)),
        'binary__threshold': (Pipeline([('binary', Binarizer()), ('tree', DecisionTreeClassifier())]),
                              uniform(.25, .1)),
    }
    estimator, distribution = cases[parameter]
    if parameter == 'C' and parameter not in estimator.get_params():
        pytest.skip('This LogisticRegression no longer exposes C.')
    y = np.tile([0, 1], 16)
    X = y[:, None]
    inner = RandomizedSearchCV(estimator, {parameter: distribution}, cv=2, n_jobs=1, n_iter=2,
                               random_state=0, error_score='raise')
    reference = GridSearchCV(inner, {}, cv=2, n_jobs=1, scoring='accuracy', error_score='raise').fit(X, y)
    outer = GridSearchCV(inner, {}, cv=2, n_jobs=2, scoring='accuracy', error_score='raise')
    _fit_with_deadline(outer, X, y)
    assert outer.best_score_ == reference.best_score_ == 1.
    assert outer.best_estimator_.best_params_ == reference.best_estimator_.best_params_
    np.testing.assert_array_equal(outer.predict(X), reference.predict(X))


@pytest.mark.parametrize('adopt_writer', [False, True])
def test_grid_update_reaches_the_declared_voting_member(adopt_writer):
    from sklearn.dummy import DummyClassifier
    from sklearn.tree import DecisionTreeClassifier

    y = np.tile([0, 0, 0, 1], 16)
    X = y[:, None]
    predictor = DecisionTreeClassifier(max_depth=1).fit(X, y)
    public = FrozenEstimator(predictor)
    other = FrozenEstimator(DummyClassifier(strategy='most_frequent').fit(X, y))
    writing = {'leaf__estimator': [other]}
    options = dict(cv=2, n_jobs=1, error_score='raise', scoring='accuracy')
    inner = GridSearchCV(Pipeline([('leaf', public)]), {} if adopt_writer else writing, **options)
    voter = _declared_composition(inner, custom_fit=False)
    middle = GridSearchCV(voter, {'member__param_grid': [writing if adopt_writer else {}]}, **options)
    outer = GridSearchCV(Pipeline([('model', middle)]), {}, cv=2, n_jobs=2,
                         scoring='accuracy', error_score=0., refit=False)
    if adopt_writer:
        with pytest.raises(ValueError, match='n_jobs=1'):
            _fit_with_deadline(outer, X, y)
        assert not hasattr(outer, 'cv_results_')
    else:
        _fit_with_deadline(outer, X, y)
        assert outer.best_score_ == 1.
    assert public.estimator is predictor


def test_forwarding_setter_cannot_redirect_an_unverified_threaded_write():
    from sklearn.base import BaseEstimator, ClassifierMixin
    from sklearn.dummy import DummyClassifier

    calls = []

    class Forward(ClassifierMixin, BaseEstimator):
        def __init__(self, classifier):
            self.classifier = classifier

        def set_params(self, **params):
            if 'classifier__estimator' in params:
                calls.append(self.classifier)
                self.classifier.set_params(estimator=params['classifier__estimator'])
            return self

        def fit(self, X, y):
            self.classes_ = self.classifier.classes_
            return self

        def predict(self, X):
            return self.classifier.predict(X)

    y = np.tile([0, 1], 8)
    X = y[:, None]
    baseline = DummyClassifier(strategy='most_frequent').fit(X, y)
    wrapper = FrozenEstimator(baseline)
    replacement = FrozenEstimator(KernMD().fit(X, y))
    grid = {'classifier__estimator': [replacement]}
    threaded = GridSearchCV(Forward(wrapper), grid, n_jobs=2, cv=2, scoring='accuracy', error_score=0.)
    with pytest.raises(ValueError, match='n_jobs=1'):
        _fit_with_deadline(threaded, X, y)
    assert not calls and wrapper.estimator is baseline and not hasattr(threaded, 'cv_results_')
    serial = GridSearchCV(Forward(wrapper), grid, n_jobs=1, cv=2, scoring='accuracy', error_score='raise')
    fit_shared_fold_search(serial, X, y)
    assert serial.best_score_ == 1. and wrapper.estimator is replacement


def test_external_wrapper_rejects_a_key_that_aliases_estimator_before_assignment():
    from sklearn.dummy import DummyClassifier

    class Alias(str):
        def __hash__(self):
            return hash('estimator')

        def __eq__(self, other):
            return other == 'estimator'

    y = np.tile([0, 1], 8)
    X = y[:, None]
    previous = DummyClassifier(strategy='most_frequent').fit(X, y)
    external = FrozenEstimator(previous)
    replacement = FrozenEstimator(KernMD().fit(X, y))
    search = GridSearchCV(external, {Alias('old_model'): [replacement]}, n_jobs=2, cv=2,
                          pre_dispatch=1, scoring='accuracy', refit=False, error_score=0.)
    with pytest.raises(ValueError, match='ordinary string names'):
        _fit_with_deadline(search, X, y)
    assert external.estimator is previous and not hasattr(search, 'cv_results_')


def test_class_proxy_deepcopy_does_not_prove_private_ownership():
    from sklearn.dummy import DummyClassifier

    class Proxy(FrozenEstimator):
        def __sklearn_clone__(self):
            return type(self)(self.estimator)

        @property
        def __class__(self):
            return type if self is source else type(self)

        def __deepcopy__(self, memo):
            return external

    y = np.tile([0, 1], 8)
    X = y[:, None]
    previous = DummyClassifier(strategy='most_frequent').fit(X, y)
    source, external = Proxy(previous), Proxy(previous)
    search = GridSearchCV(Pipeline([('m', DummyClassifier())]),
                          {'m': [source], 'm__estimator': [FrozenEstimator(KernMD().fit(X, y))]},
                          cv=2, n_jobs=2, pre_dispatch=1, scoring='accuracy', error_score='raise')
    with pytest.raises(ValueError, match='n_jobs=1'):
        _fit_with_deadline(search, X, y)
    assert external.estimator is previous and not hasattr(search, 'cv_results_')


@pytest.mark.parametrize('hook', ['nested-parameter', 'base-estimator'])
def test_changed_clone_dispatch_cannot_certify_a_threaded_setter(hook, monkeypatch):
    from sklearn.base import BaseEstimator, clone
    from sklearn.dummy import DummyClassifier
    from sklearn.model_selection import _validation

    class Independent(FrozenEstimator):
        def __sklearn_clone__(self):
            return type(self)(self.estimator)

    y = np.tile([0, 1], 8)
    X = y[:, None]
    previous = DummyClassifier(strategy='most_frequent').fit(X, y)
    selected = Independent(previous)
    replacement = FrozenEstimator(KernMD().fit(X, y))
    calls = []
    if hook == 'nested-parameter':
        inner = GridSearchCV(Pipeline([('leaf', DummyClassifier())]),
                             {'leaf': [selected], 'leaf__estimator': [replacement]},
                             cv=2, n_jobs=1, scoring='accuracy', error_score='raise')
        grid = {'m': [inner]}

        def substitute(value, *, safe=True):
            if type(value) is dict and 'leaf__estimator' in value:
                calls.append(value)
                return dict(value, leaf=selected)
            return clone(value, safe=safe)

        monkeypatch.setattr(_validation, 'clone', substitute)
    else:
        inner = Pipeline([('leaf', selected)])
        grid = {'m': [inner], 'm__leaf__estimator': [replacement]}
        original = BaseEstimator.__sklearn_clone__

        def substitute(self):
            if self is inner:
                calls.append(self)
            return original(self)

        monkeypatch.setattr(BaseEstimator, '__sklearn_clone__', substitute)
    outer = GridSearchCV(Pipeline([('m', DummyClassifier())]), grid, cv=2, n_jobs=2,
                         pre_dispatch=1, scoring='accuracy', error_score=0.)
    with pytest.raises(ValueError, match='n_jobs=1'):
        _fit_with_deadline(outer, X, y)
    assert len(calls) == (1 if hook == 'base-estimator' else 0)
    assert selected.estimator is previous and not hasattr(outer, 'cv_results_')


def test_bare_shared_frozen_setter_is_rejected_before_it_changes_the_predictor():
    X = np.tile([-2., 2.], 8).reshape(-1, 1)
    y = np.tile([0, 1], 8)
    predictor = KernMD().fit(X, y)
    shared = FrozenEstimator(predictor)
    replacement = FrozenEstimator(KernMD().fit(X, y[::-1]))
    scored = []

    def score(model, X, y):
        scored.append(model)
        return (model.predict(X) == y).mean()

    search = GridSearchCV(shared, {'estimator': [replacement]}, n_jobs=2, cv=KFold(2),
                          scoring=score, error_score=0.)
    with pytest.raises(ValueError, match='shared FrozenEstimator'):
        _fit_with_deadline(search, X, y)
    assert shared.estimator is predictor and not scored
    assert not hasattr(search, 'cv_results_') and '_parent_callback_ctx' not in vars(shared)


@pytest.mark.parametrize('independent', [False, True], ids=['shared-none', 'independent-replacement'])
def test_bare_frozen_safe_setters_preserve_scores_and_refit(independent):
    class Independent(FrozenEstimator):
        def __sklearn_clone__(self):
            return type(self)(self.estimator)

    X = np.tile([-2., 2.], 8).reshape(-1, 1)
    y = np.tile([0, 1], 8)
    predictor = KernMD().fit(X, y)
    public = (Independent if independent else FrozenEstimator)(predictor)
    if public.set_params() is not public:
        pytest.skip('this sklearn cannot use a bare FrozenEstimator in GridSearchCV')
    good = FrozenEstimator(predictor)
    bad = FrozenEstimator(KernMD().fit(X, y[::-1]))
    grid = {'estimator': [bad, good] if independent else [None]}
    scored = []

    def score(model, X, y):
        scored.append(model)
        return (model.predict(X) == y).mean()

    search = GridSearchCV(public, grid, n_jobs=2, cv=KFold(2), scoring=score, error_score='raise')
    _fit_with_deadline(search, X, y)
    for key in ('split0_test_score', 'split1_test_score', 'mean_test_score'):
        np.testing.assert_array_equal(search.cv_results_[key], [0., 1.] if independent else [1.])
    if independent:
        assert len({id(model) for model in scored}) == 4
        assert all(model is not public for model in scored)
        assert search.best_index_ == 1 and search.best_estimator_.estimator is good
    else:
        assert scored == [public, public]
        assert search.best_index_ == 0 and search.best_estimator_ is public
    np.testing.assert_array_equal(search.predict(X), y)
    assert public.estimator is predictor
    assert all('_parent_callback_ctx' not in vars(model) for model in [public, *scored])


class _FoldPrivateFrozen(FrozenEstimator):
    def __sklearn_clone__(self):
        return type(self)(self.estimator)


@pytest.mark.parametrize('route', ['external', 'private', 'whole-step', 'stock', 'serial'])
@pytest.mark.parametrize('error_score', ['raise', 0.])
def test_scorer_closure_keeps_its_reference_on_the_first_and_only_frozen_write(route, error_score):
    from sklearn.dummy import DummyClassifier
    from sklearn.tree import DecisionTreeClassifier

    y = np.tile([0, 0, 0, 1], 4)
    X = y[:, None]
    correct = DecisionTreeClassifier(random_state=0).fit(X, y)
    majority = DummyClassifier(strategy='most_frequent').fit(X, y)
    reference = FrozenEstimator(correct)
    scores = []

    class External(FrozenEstimator):
        def __sklearn_clone__(self):
            return reference

    def score(model, X, y):
        result = np.mean(model.predict(X) == reference.predict(X))
        scores.append(result)
        return result

    replacement = FrozenEstimator(majority)
    if route == 'whole-step':
        writer = {'leaf': [replacement]}
    else:
        candidate = (_FoldPrivateFrozen if route == 'private' else External)(correct)
        writer = {'leaf': [candidate], 'leaf__estimator': [replacement]}
    rows = [writer, {'leaf': [FrozenEstimator(correct)]}]
    search = GridSearchCV(Pipeline([('leaf', DummyClassifier())]), rows, scoring=score,
                          cv=[(np.arange(8), np.arange(8, 16))], pre_dispatch=1,
                          n_jobs=1 if route in ('stock', 'serial') else 2, error_score=error_score)
    if route == 'external':
        setters = []

        def observe(frame, event, arg):
            if (event == 'call' and frame.f_code is FrozenEstimator.set_params.__code__
                    and frame.f_locals['self'] is reference and 'estimator' in frame.f_locals['kwargs']):
                setters.append(frame.f_locals['kwargs']['estimator'])

        previous = threading.getprofile()
        threading.setprofile(observe)
        try:
            with pytest.raises(ValueError, match='n_jobs=1'):
                _fit_with_deadline(search, X, y)
        finally:
            threading.setprofile(previous)
        assert setters == scores == [] and reference.estimator is correct
        for name in ('cv_results_', 'best_index_', 'best_estimator_'):
            assert not hasattr(search, name)
        return

    if route == 'stock':
        search.fit(X, y)
    else:
        _fit_with_deadline(search, X, y)
    if route in ('stock', 'serial'):
        # Native serial sklearn lets the candidate change its scorer's reference.
        expected, winner = [1., .75], 0
        assert reference.estimator is replacement
        np.testing.assert_array_equal(search.predict(X), majority.predict(X))
    else:
        expected, winner = [.75, 1.], 1
        assert reference.estimator is correct
        np.testing.assert_array_equal(search.predict(X), y)
    assert scores == expected and search.best_index_ == winner
    for name in ('split0_test_score', 'mean_test_score'):
        np.testing.assert_array_equal(search.cv_results_[name], expected)


def test_repeated_third_bare_frozen_clone_rejects_the_first_setter():
    class Relay(FrozenEstimator):
        def __sklearn_clone__(self):
            return type(self)(self.estimator) if self is template else external

    X = np.tile([-2., 2.], 8).reshape(-1, 1)
    y = np.tile([0, 1], 8)
    predictor = KernMD().fit(X, y)
    template = Relay(predictor)
    external = FrozenEstimator(predictor)
    if external.set_params() is not external:
        pytest.skip('this sklearn cannot use a bare FrozenEstimator in GridSearchCV')
    first = FrozenEstimator(predictor)
    second = FrozenEstimator(KernMD().fit(X, y[::-1]))
    scored = []

    def score(model, X, y):
        scored.append(model)
        return (model.predict(X) == y).mean()

    search = GridSearchCV(template, {'estimator': [first, second]},
                          cv=[(np.arange(8), np.arange(8, 16))], n_jobs=2, pre_dispatch=1,
                          scoring=score, error_score='raise', refit=False)
    with pytest.raises(ValueError, match='shared FrozenEstimator'):
        _fit_with_deadline(search, X, y)
    assert not scored and external.estimator is predictor and template.estimator is predictor
    assert not hasattr(search, 'cv_results_') and '_parent_callback_ctx' not in vars(external)


@pytest.mark.parametrize('write_first', [False, True])
@pytest.mark.parametrize('layout', ['bare', 'leaf', 'selected', 'selected-clone', 'private-reader', 'read-only'])
def test_mixed_access_to_actual_frozen_fold_clones(layout, write_first):
    from sklearn.dummy import DummyClassifier

    class Relay(FrozenEstimator):
        def __sklearn_clone__(self):
            return type(self)(self.estimator) if self is template else external

    class Independent(FrozenEstimator):
        def __sklearn_clone__(self):
            return type(self)(self.estimator)

    y = np.tile([0, 0, 0, 1], 4)
    X = y.reshape(-1, 1)
    majority, minority = [DummyClassifier(strategy='constant', constant=i).fit(X, y) for i in (0, 1)]
    template = Relay(majority)
    external = FrozenEstimator(majority)
    if layout == 'bare' and external.set_params() is not external:
        pytest.skip('this sklearn cannot use a bare FrozenEstimator in GridSearchCV')
    bare = layout == 'bare'
    model = template if bare else Pipeline([('leaf', template)])
    read = {}
    if layout == 'selected':
        read = {'leaf': [external]}
    elif layout == 'selected-clone':
        read = {'leaf': [Relay(majority)]}
    elif layout == 'private-reader':
        read = {'leaf': [Independent(majority)]}
    replacement = FrozenEstimator(minority)
    write = {} if layout == 'read-only' else {'estimator' if bare else 'leaf__estimator': [replacement]}
    rows = [write, read] if write_first else [read, write]
    scored = []

    def score(fitted, X, y):
        leaf = fitted if bare else fitted.named_steps['leaf']
        result = (leaf.predict(X) == y).mean()
        scored.append((leaf, result))
        return result

    search = GridSearchCV(model, rows, cv=[(np.arange(8), np.arange(8, 16))], n_jobs=2,
                          pre_dispatch=1, scoring=score, error_score=0., refit=False)
    if layout == 'read-only':
        _fit_with_deadline(search, X, y)
        np.testing.assert_array_equal(search.cv_results_['mean_test_score'], [0.75, 0.75])
        assert scored == [(external, 0.75), (external, 0.75)]
    else:
        with pytest.raises(ValueError, match='shared FrozenEstimator'):
            _fit_with_deadline(search, X, y)
        if write_first:
            assert not scored
        elif layout == 'private-reader':
            (leaf, result), = scored
            assert isinstance(leaf, Independent) and leaf.estimator is majority and result == 0.75
        else:
            assert scored == [(external, 0.75)]
        assert external.estimator is majority
        assert not hasattr(search, 'cv_results_')
    assert template.estimator is majority and '_parent_callback_ctx' not in vars(external)


def test_threaded_search_with_a_prefit_threshold_classifier_keeps_probabilities():
    from sklearn.model_selection import TunedThresholdClassifierCV
    from sklearn.tree import DecisionTreeClassifier

    X, y = np.tile([0, 1], 8)[:, None], np.tile([0, 1], 8)
    predictor = FrozenEstimator(DecisionTreeClassifier(max_depth=1).fit(X, y))
    model = TunedThresholdClassifierCV(predictor, cv='prefit', refit=False)
    search = GridSearchCV(Pipeline([('threshold', model)]), {}, cv=2, n_jobs=2,
                          scoring='neg_log_loss', error_score='raise')
    _fit_with_deadline(search, X, y)
    np.testing.assert_array_equal(search.predict_proba(X), predictor.predict_proba(X))
    assert search.best_index_ == 0 and search.best_score_ > -1e-8


@pytest.mark.parametrize('as_voter', [False, True])
@pytest.mark.parametrize('form', ['enum-key', 'defaultdict', 'bunch', 'ordered-key', 'ordered-weights'])
def test_ordinary_nested_logistic_grid_accepts_standard_parameter_storage(form, as_voter):
    from collections import OrderedDict, defaultdict
    from enum import StrEnum
    from sklearn.ensemble import VotingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.utils import Bunch

    class Parameter(StrEnum):
        ITERATIONS = 'max_iter'

    y = np.tile([0, 1], 16)
    X = y[:, None]
    grid = {'enum-key': {Parameter.ITERATIONS: [80]}, 'defaultdict': defaultdict(list, class_weight=[{0: 1., 1: 2.}]),
            'bunch': Bunch(max_iter=[80]), 'ordered-key': OrderedDict([(Parameter.ITERATIONS, [80])]),
            'ordered-weights': OrderedDict(class_weight=[{0: 1., 1: 2.}])}[form]
    inner = GridSearchCV(LogisticRegression(), grid, n_jobs=1, cv=2, scoring='accuracy', error_score='raise')
    model = VotingClassifier([('member', inner)], n_jobs=1) if as_voter else inner
    outer = GridSearchCV(Pipeline([('model', LogisticRegression())]), {'model': [model]},
                         cv=2, n_jobs=2, scoring='accuracy', error_score='raise')
    _fit_with_deadline(outer, X, y)
    assert outer.best_score_ == 1.
    np.testing.assert_array_equal(outer.predict(X), y)


def _fit_threshold_that_predicts_through_its_constructor(predictor, X, y):
    from sklearn.model_selection import FixedThresholdClassifier

    class Independent(FrozenEstimator):
        def __sklearn_clone__(self):
            return type(self)(self.estimator)

    class ThroughConstructor(FixedThresholdClassifier):
        def predict(self, X):
            return self.estimator.predict(X)

    model = ThroughConstructor(Independent(predictor), threshold=0.5, response_method='predict_proba').fit(X, y)
    assert model.estimator_ is not model.estimator
    return model


@pytest.mark.parametrize('kind', ['boost-classifier', 'boost-regressor', 'neighbor-weights'])
@pytest.mark.parametrize('scenario', ['supplied', 'opaque-fresh', 'reader-first', 'writer-first'])
def test_delegates_used_by_fitted_boosting_and_neighbors(kind, scenario):
    from sklearn.dummy import DummyClassifier, DummyRegressor
    from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
    from sklearn.neighbors import KNeighborsClassifier

    class Weights(FrozenEstimator):
        def __call__(self, distances):
            weights = np.zeros_like(distances)
            weights[:, int(self.estimator.predict([[0.]])[0])] = 1.
            return weights

    X = np.zeros((16, 1))
    y = np.tile([0, 0, 0, 1], 4)
    if kind == 'boost-classifier':
        good, bad = [DummyClassifier(strategy='prior').fit(X, labels) for labels in (y, 1 - y)]
        inner = GradientBoostingClassifier(init=FrozenEstimator(good), n_estimators=1,
                                           learning_rate=1e-6, random_state=0).fit(X, y)
    else:
        good, bad = [DummyRegressor(strategy='constant', constant=c).fit(X, y) for c in (0, 1)]
        if kind == 'boost-regressor':
            inner = GradientBoostingRegressor(init=FrozenEstimator(good), n_estimators=1,
                                              learning_rate=1e-6, random_state=0).fit(X, y)
        else:
            inner = KNeighborsClassifier(n_neighbors=2, weights=Weights(good), algorithm='brute').fit([[0.], [1.]], [0, 1])
    field = 'weights' if kind == 'neighbor-weights' else 'init_'
    def score(model, X, y):
        return np.mean((model.predict(X) > 0.5) == y)

    _check_frozen_delegate(inner, lambda model: getattr(model, field), good, bad, X, y, score, scenario)


def _check_frozen_delegate(inner, select, good, bad, X, y, score, scenario, active=True):
    from sklearn.dummy import DummyRegressor

    target = select(inner)
    frozen, replacement = FrozenEstimator(inner), FrozenEstimator(bad)
    assert score(frozen, X, y) == 0.75 and target.estimator is good
    if scenario in ('supplied', 'opaque-fresh'):
        class Steps(list):
            def __deepcopy__(self, memo):
                selected = select(self[0][1].estimator)
                return [('leaf', type(selected)(selected.estimator) if scenario == 'opaque-fresh' else selected)]

        template = DummyRegressor()
        grid = {'steps': [Steps([('source', frozen)])], 'leaf__estimator': [replacement]}
    else:
        class Relay(FrozenEstimator):
            def __sklearn_clone__(self):
                return type(self)(self.estimator) if self is template else target

        template = Relay(good)
        read, write = {'leaf': [frozen]}, {'leaf__estimator': [replacement]}
        grid = [read, write] if scenario == 'reader-first' else [write, read]

    scores = []

    def observed_score(model, X, y):
        scores.append(score(model, X, y))
        return scores[-1]

    search = GridSearchCV(Pipeline([('leaf', template)]), grid, cv=[(np.arange(8), np.arange(8, 16))],
                          n_jobs=2, pre_dispatch=1, refit=False, scoring=observed_score, error_score=0.)
    # Neither an application deepcopy nor a relay to a fitted delegate proves
    # the returned wrapper belongs to the fold, even for an inactive delegate.
    with pytest.raises(ValueError, match='shared FrozenEstimator'):
        _fit_with_deadline(search, X, y)
    assert scores == ([0.75] if scenario == 'reader-first' else [])
    assert not hasattr(search, 'cv_results_') and target.estimator is good
    assert score(frozen, X, y) == 0.75
    # Establish which of the fitted delegates this public scorer actually reads.
    target.set_params(estimator=replacement)
    assert score(frozen, X, y) == (0.25 if active else 0.75)
    target.set_params(estimator=good)


@pytest.mark.parametrize('kind', ['scalar', 'refit-scorer', 'other-scorer'])
@pytest.mark.parametrize('scenario', ['supplied', 'opaque-fresh', 'reader-first', 'writer-first'])
def test_frozen_search_uses_its_fitted_scorer(kind, scenario):
    from sklearn.dummy import DummyClassifier

    class FrozenScorer(FrozenEstimator):
        def __call__(self, estimator, X, y):
            return self.estimator.score(X, y)

    y = np.tile([0, 0, 0, 1], 4)
    X = y.reshape(-1, 1)
    good, bad = [DummyClassifier(strategy='constant', constant=i).fit(X, y) for i in (0, 1)]
    scorer = FrozenScorer(good)
    scoring = scorer if kind == 'scalar' else {'frozen': scorer, 'accuracy': 'accuracy'}
    refit = {'scalar': True, 'refit-scorer': 'frozen', 'other-scorer': 'accuracy'}[kind]
    inner = GridSearchCV(DummyClassifier(strategy='most_frequent'), {}, scoring=scoring, refit=refit,
                         n_jobs=1, cv=2).fit(X, y)
    # GridSearchCV.score consults the fitted scorer even after changing the constructor parameter.
    inner.set_params(scoring=None)

    def select(model):
        return model.scorer_ if kind == 'scalar' else model.scorer_['frozen']

    assert select(inner) is scorer
    _check_frozen_delegate(inner, select, good, bad, X, y, lambda model, X, y: model.score(X, y),
                           scenario, active=kind != 'other-scorer')


@pytest.mark.parametrize('scenario', ['supplied', 'opaque-fresh'])
def test_copied_step_selects_inactive_threshold_parameter_from_a_fitted_voter(scenario):
    from sklearn.dummy import DummyClassifier
    from sklearn.ensemble import VotingClassifier
    from sklearn.model_selection import FixedThresholdClassifier

    class Independent(FrozenEstimator):
        def __sklearn_clone__(self):
            return type(self)(self.estimator)

    y = np.tile([0, 0, 0, 1], 4)
    X = y.reshape(-1, 1)
    good, bad = [DummyClassifier(strategy='constant', constant=i).fit(X, y) for i in (0, 1)]
    threshold = FixedThresholdClassifier(Independent(good), threshold=0.5, response_method='predict_proba')
    voter = VotingClassifier([('vote', threshold)]).fit(X, y)
    fitted = voter.estimators_[0]
    assert fitted.estimator is not threshold.estimator and fitted.estimator is not fitted.estimator_
    _check_frozen_delegate(voter, lambda model: model.estimators_[0].estimator, good, bad, X, y,
                           lambda model, X, y: model.score(X, y), scenario, active=False)
    assert fitted.estimator_.estimator is good


@pytest.mark.parametrize('fitted_target', [True, False], ids=['realized-imputer', 'inactive-template'])
def test_copied_steps_do_not_mutate_a_frozen_pipeline_imputation(fitted_target):
    from sklearn.dummy import DummyRegressor
    from sklearn.tree import DecisionTreeClassifier
    try:
        from sklearn.impute import IterativeImputer
    except ImportError:
        from sklearn.experimental import enable_iterative_imputer  # noqa: F401
        from sklearn.impute import IterativeImputer

    class Independent(FrozenEstimator):
        def __sklearn_clone__(self):
            return type(self)(self.estimator)

    class Steps(list):
        def __deepcopy__(self, memo):
            imputer = self[0][1].estimator.named_steps['impute']
            target = imputer.imputation_sequence_[0].estimator if fitted_target else imputer.estimator
            return [('leaf', target)]

    X = np.tile([[0., 0.], [1., 0.], [np.nan, 0.], [np.nan, 0.]], (4, 1))
    y = np.tile([0, 1, 0, 0], 4)
    inputs = np.zeros((len(X), 1))
    zero, one = [DummyRegressor(strategy='constant', constant=c).fit(inputs, y) for c in (0., 1.)]
    template, replacement = Independent(zero), FrozenEstimator(one)
    imputer = IterativeImputer(estimator=template, initial_strategy='constant', max_iter=1, skip_complete=True)
    frozen = FrozenEstimator(Pipeline([('impute', imputer), ('clf', DecisionTreeClassifier(random_state=0))]).fit(X, y))
    active, = [entry.estimator for entry in imputer.imputation_sequence_]
    assert active is not template and active.estimator is zero
    masked = np.tile([[np.nan, 0.]], (len(y), 1))
    assert frozen.score(masked, y) == 0.75

    grid = {'steps': [Steps([('leaf', frozen)])], 'leaf__estimator': [replacement]}
    search = GridSearchCV(Pipeline([('leaf', DummyRegressor())]), grid, cv=[(np.arange(8), np.arange(8, 16))],
                          n_jobs=2, refit=False, scoring='accuracy', error_score=0.)
    with pytest.raises(ValueError, match='shared FrozenEstimator'):
        _fit_with_deadline(search, inputs, y)
    assert not hasattr(search, 'cv_results_') and template.estimator is zero
    assert active.estimator is zero and frozen.score(masked, y) == 0.75


@pytest.mark.parametrize('field, method', [
    ('func', 'transform'), ('inverse_func', 'inverse_transform'), ('strategy', 'transform'),
])
def test_copied_step_preserves_declared_callables_of_a_fitted_transformer(field, method):
    from sklearn.dummy import DummyRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import FunctionTransformer

    class Constant(FrozenEstimator):
        def __call__(self, values):
            constant = self.estimator.predict([[0.]])[0]
            # SimpleImputer requests a scalar statistic for one column.
            return constant if values.ndim == 1 else np.full(values.shape, constant)

    class Steps(list):
        def __deepcopy__(self, memo):
            return [('leaf', getattr(self[0][1].estimator, field))]

    inputs = np.zeros((16, 1))
    y = np.tile([0, 0, 0, 1], 4)
    zero, one = [DummyRegressor(strategy='constant', constant=c).fit(inputs, y) for c in (0., 1.)]
    leaf, replacement = Constant(zero), FrozenEstimator(one)
    transformer = SimpleImputer(strategy=leaf) if field == 'strategy' else FunctionTransformer(**{field: leaf})
    wrapped = FrozenEstimator(transformer.fit(inputs))
    probe = np.full((3, 1), np.nan)
    np.testing.assert_array_equal(getattr(wrapped, method)(probe), np.zeros_like(probe))
    grid = {'steps': [Steps([('source', wrapped)])], 'leaf__estimator': [replacement]}
    search = GridSearchCV(Pipeline([('leaf', DummyRegressor())]), grid, cv=[(np.arange(8), np.arange(8, 16))],
                          n_jobs=2, refit=False, scoring='accuracy', error_score=0.)
    with pytest.raises(ValueError, match='shared FrozenEstimator'):
        _fit_with_deadline(search, inputs, y)
    assert not hasattr(search, 'cv_results_') and leaf.estimator is zero
    np.testing.assert_array_equal(getattr(wrapped, method)(probe), np.zeros_like(probe))


@pytest.mark.parametrize('write_first', [False, True])
@pytest.mark.parametrize('kind, access', [
    ('search', 'shared'), ('voter', 'shared'), ('threshold', 'shared'), ('columns', 'shared'), ('calibrated', 'shared'),
    ('voter', 'inactive'), ('search', 'independent'), ('voter', 'read-only'), ('search', 'whole-step'),
    ('columns', 'empty'), ('columns', 'all-false'), ('columns', 'series-mask'), ('columns', 'index-mask'),
    ('columns', 'empty-range'), ('columns', 'empty-nullable'), ('columns', 'floating-columns'), ('columns', 'empty-name'),
    ('columns', 'masked-false'), ('columns', 'zero-width'), ('columns', 'nullable-false'),
    ('columns', 'nullable-true'), ('threshold', 'overridden-predict'),
    ('adjusted-threshold', 'shared'), ('adjusted-threshold', 'inactive'),
    ('selector', 'prefit'), ('selector', 'fitted-prefit'), ('selector', 'fitted'),
    ('rfe', 'fitted'), ('slotted-rfe', 'fitted'), ('sequential-selector', 'fitted'), ('selector-voter', 'fitted'),
])
def test_frozen_predictor_reads_its_fitted_delegates(kind, access, write_first):
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.compose import ColumnTransformer
    from sklearn.dummy import DummyClassifier
    from sklearn.ensemble import VotingClassifier
    from sklearn.model_selection import FixedThresholdClassifier
    from sklearn.preprocessing import FunctionTransformer

    class Independent(FrozenEstimator):
        def __sklearn_clone__(self):
            return type(self)(self.estimator)

    class Relay(FrozenEstimator):
        def __sklearn_clone__(self):
            return type(self)(self.estimator) if self is template else external

    y = np.tile([0, 0, 0, 1], 4)
    X = y.reshape(-1, 1)
    if access in ('floating-columns', 'empty-name'):
        pd = pytest.importorskip('pandas')
        X = pd.DataFrame({'': y, 'count': y})
    if kind in ('rfe', 'slotted-rfe', 'sequential-selector', 'selector-voter'):
        X = np.column_stack((y, np.zeros_like(y)))
    cv = [(np.arange(8), np.arange(8, 16))]
    majority, minority = [DummyClassifier(strategy='constant', constant=i).fit(X, y) for i in (0, 1)]
    source = FrozenEstimator(majority) if access == 'whole-step' else Independent(majority)
    if kind == 'search':
        inner = GridSearchCV(Pipeline([('clf', DummyClassifier())]), {'clf': [source]},
                             scoring='accuracy', cv=cv, n_jobs=1).fit(X, y)
        active = inner.best_estimator_.named_steps['clf']
    elif kind == 'voter':
        inner = VotingClassifier([('vote', source)]).fit(X, y)
        active = inner.estimators_[0]
        assert inner.estimators[0][1] is source
    elif kind in ('threshold', 'adjusted-threshold'):
        if kind == 'adjusted-threshold':
            class AdjustedThreshold(FixedThresholdClassifier):
                def __init__(self, estimator):
                    super().__init__(estimator, threshold=0.5, response_method='predict_proba')

            inner = AdjustedThreshold(source).fit(X, y)
        elif access == 'overridden-predict':
            inner = _fit_threshold_that_predicts_through_its_constructor(majority, X, y)
            source = inner.estimator
        else:
            inner = FixedThresholdClassifier(source, threshold=0.5, response_method='predict_proba').fit(X, y)
        active = inner.estimator_
    elif kind in ('selector', 'rfe', 'slotted-rfe', 'sequential-selector', 'selector-voter'):
        from sklearn.feature_selection import RFE, SelectFromModel, SequentialFeatureSelector
        from sklearn.tree import DecisionTreeClassifier

        training = X[:, :1] if kind in ('sequential-selector', 'selector-voter') else X
        source = Independent(DecisionTreeClassifier(max_depth=1, random_state=0).fit(training, y))
        if kind == 'selector':
            selector = SelectFromModel(source, prefit=access != 'fitted')
        elif kind == 'rfe':
            selector = RFE(source, n_features_to_select=1)
        elif kind == 'slotted-rfe':
            class SlottedRFE(RFE):
                __slots__ = ('estimator', 'estimator_')

            selector = SlottedRFE(source, n_features_to_select=1)
        else:
            provider = VotingClassifier([('vote', source)]) if kind == 'selector-voter' else source
            selector = SequentialFeatureSelector(provider, n_features_to_select=1, cv=2)
        if access != 'prefit':
            selector.fit(X, y)
        active = getattr(selector, 'estimator_', source)
        inner = Pipeline([('select', selector), ('clf', majority)])
    elif kind == 'calibrated':
        inner = CalibratedClassifierCV(source, cv=cv, ensemble=True).fit(X, y)
        active = inner.calibrated_classifiers_[0].estimator
    else:
        transformer = FunctionTransformer() if access in ('zero-width', 'nullable-false') else StandardScaler()
        source = Independent(transformer.fit(X))
        mask = np.zeros(X.shape[1], dtype=bool)
        if access in ('series-mask', 'index-mask', 'empty-range', 'empty-nullable', 'nullable-true', 'nullable-false'):
            pd = pytest.importorskip('pandas')
            selector = {'series-mask': pd.Series(mask), 'index-mask': pd.Index(mask), 'empty-range': pd.RangeIndex(0),
                        'empty-nullable': pd.Series(dtype='Int64'), 'nullable-true': pd.Series([True], dtype='boolean'),
                        'nullable-false': pd.Series([False], dtype='boolean')}[access]
        elif access == 'floating-columns':
            selector = X.select_dtypes(include='floating').columns
        else:
            selector = {'empty': [], 'empty-name': '', 'all-false': mask, 'masked-false': np.ma.array([False]),
                        'zero-width': slice(0, 0)}.get(access, [0])
        columns = ColumnTransformer([('scale', source, selector)], remainder='passthrough')
        try:
            inner = Pipeline([('columns', columns), ('clf', majority)]).fit(X, y)
        except TypeError as exc:
            if (access in ('empty-nullable', 'floating-columns', 'nullable-true', 'nullable-false')
                    and str(exc) == f"Cannot interpret '{selector.dtype!r}' as a data type"):
                pytest.skip("This sklearn version cannot fit a ColumnTransformer with this pandas selector dtype.")
            raise
        active = columns.transformers_[0][1]
    skipped = access in ('empty', 'all-false', 'series-mask', 'index-mask', 'empty-range', 'empty-nullable',
                         'floating-columns', 'masked-false', 'empty-name')
    assert (active is source) == (access in ('whole-step', 'prefit')
                                  or kind in ('sequential-selector', 'selector-voter') or skipped)
    assert inner.score(X, y) == 0.75
    external = source if access in ('inactive', 'overridden-predict', 'fitted-prefit', 'fitted') else active
    original = external.estimator
    template = Independent(majority) if access == 'independent' else Relay(majority)
    reader = {'leaf': [FrozenEstimator(inner)]}
    replacement = FrozenEstimator(minority)
    writer = reader if access == 'read-only' else {'leaf__estimator': [replacement]}
    if access == 'whole-step':
        template = FrozenEstimator(majority)
        writer = {'leaf': [replacement]}
    scores = []

    def score(model, X, y):
        scores.append((model.predict(X) == y).mean())
        return scores[-1]

    search = GridSearchCV(Pipeline([('leaf', template)]), [writer, reader] if write_first else [reader, writer],
                          cv=cv, n_jobs=2, pre_dispatch=1, scoring=score, error_score=0., refit=False)
    if access not in ('independent', 'read-only', 'whole-step'):
        with pytest.raises(ValueError, match='shared FrozenEstimator'):
            _fit_with_deadline(search, X, y)
        assert scores == ([] if write_first else [0.75])
        assert not hasattr(search, 'cv_results_')
    else:
        _fit_with_deadline(search, X, y)
        expected = [0.75, 0.75] if access == 'read-only' else [0.75, 0.25]
        np.testing.assert_array_equal(search.cv_results_['mean_test_score'], expected[::-1] if write_first else expected)
    assert external.estimator is original and inner.score(X, y) == 0.75
    assert '_parent_callback_ctx' not in vars(external) and template.estimator is majority


@pytest.mark.parametrize('layout', ['base', 'selected', 'steps', 'nested-steps', 'tuple'])
@pytest.mark.parametrize('earlier', [False, True])
def test_threaded_setting_frozen_predictor_reports_whole_step_alternative(layout, earlier):
    X = np.tile([-2., 2.], 8).reshape(-1, 1)
    y = np.tile(['left', 'right'], 8)
    predictor = KernMD().fit(X, y)
    outer = FrozenEstimator(predictor)
    correct = FrozenEstimator(predictor)
    reversed_fit = FrozenEstimator(KernMD().fit(X, y[::-1]))
    key = 'classifier__estimator'
    if layout in ('base', 'tuple'):
        steps = [('classifier', outer)]
        template = Pipeline(tuple(steps) if layout == 'tuple' else steps)
        common = {}
    elif layout == 'selected':
        template = Pipeline([('classifier', KernMD())])
        common = {'classifier': [outer]}
    elif layout == 'steps':
        template = Pipeline([('old', KernMD())])
        common = {'steps': [[('classifier', outer)]]}
    else:
        template = Pipeline([('sub', KernMD())])
        common = {'sub': [Pipeline([('old', KernMD())])], 'sub__steps': [[('classifier', outer)]]}
        key = 'sub__classifier__estimator'
    calls = []

    def score(model, X, y):
        answer = (model.predict(X) == y).mean()
        calls.append(answer)
        return answer

    grid = ([common] if earlier else []) + [{**common, key: [reversed_fit, correct]}]
    search = GridSearchCV(template, grid, cv=KFold(2), n_jobs=2, scoring=score, refit=False,
                          error_score='raise', pre_dispatch=1)
    with pytest.raises(ValueError, match='replace the whole pipeline step'):
        _fit_with_deadline(search, X, y)
    assert calls == ([1., 1.] if earlier else []) and outer.estimator is predictor
    assert not hasattr(search, 'cv_results_')


@requires_callbacks
def test_threaded_frozen_delegated_callbacks_keep_native_lifecycle():
    from collections import Counter
    try:
        from sklearn.callback import AutoPropagatedCallbackMixin
    except ImportError:
        from sklearn.callback import AutoPropagatedCallback as AutoPropagatedCallbackMixin

    X = np.tile([-2., 2.], 8).reshape(-1, 1)
    y = np.tile(['left', 'right'], 8)
    predictor = Pipeline([('classifier', KernMD())]).fit(X, y)
    frozen = FrozenEstimator(predictor)
    original = _Observer(frozen)
    predictor.set_callbacks(original)

    class Auto(AutoPropagatedCallbackMixin, FitCallback):
        max_propagation_depth = None

        def __init__(self):
            self.events = []

        def setup(self, estimator, context):
            self.events.append(('setup', type(estimator), context.task_name))

        def teardown(self, estimator, context):
            self.events.append(('teardown', type(estimator), context.task_name))

        def on_fit_task_begin(self, estimator, context, **kwargs):
            self.events.append(('begin', type(estimator), context.task_name))

        def on_fit_task_end(self, estimator, context, **kwargs):
            self.events.append(('end', type(estimator), context.task_name))

    observations = []
    for jobs in (1, 2):
        auto = Auto()
        inspected = []

        def profile(frame, event, arg):
            if event == 'call' and frame.f_code is FrozenEstimator.fit.__code__:
                assert frame.f_locals['self'] is frozen
                assert predictor._skl_callbacks == [original, auto]
                time.sleep(0.01)
                inspected.append(frozen._parent_callback_ctx)
                assert predictor._skl_callbacks == [original, auto]

        previous = threading.getprofile()
        threading.setprofile(profile)
        try:
            search = GridSearchCV(Pipeline([('frozen', frozen)]), {}, cv=KFold(2), n_jobs=jobs,
                                  scoring='accuracy', error_score='raise')
            search.set_callbacks(auto)
            with parallel_config(backend='threading'):
                if jobs == 1:
                    search.fit(X, y)
                else:
                    fit_shared_fold_search(search, X, y)
        finally:
            threading.setprofile(previous)
        assert len(inspected) == (2 if jobs == 2 else 0)
        assert search.best_score_ == 1. and predictor._skl_callbacks == [original]
        assert '_parent_callback_ctx' not in vars(frozen)
        observations.append(Counter(auto.events))
    assert observations[0] == observations[1]


def test_ordinary_threaded_grid_keeps_its_native_fold_context(monkeypatch):
    from sklearn.tree import DecisionTreeClassifier
    from dwd import _threaded_pipeline

    X = np.tile([-2., 2.], 8).reshape(-1, 1)
    y = np.tile([0, 1], 8)
    model = Pipeline([('scale', StandardScaler()), ('tree', DecisionTreeClassifier())])
    def unexpected(*args, **kwargs):
        raise AssertionError('an ordinary stock pipeline received a DWD fold context')

    monkeypatch.setattr(_threaded_pipeline, '_FoldContext', unexpected)
    with parallel_config(backend='threading'):
        search = GridSearchCV(model, [{}, {'tree__max_depth': [1, 2]}],
                              cv=KFold(2), n_jobs=2, scoring='accuracy', error_score='raise')
        fit_shared_fold_search(search, X, y)
    np.testing.assert_array_equal(search.cv_results_['mean_test_score'], [1., 1., 1.])


@requires_callbacks
def test_custom_pipeline_cache_receives_native_transformer_and_context():
    from sklearn.callback import CallbackContext
    from sklearn.tree import DecisionTreeClassifier

    X = np.tile([-2., 2.], 8).reshape(-1, 1)
    y = np.tile([0, 1], 8)
    scaler = FrozenEstimator(StandardScaler().fit(X))
    observations = []

    class RecordingMemory:
        location = None

        def cache(self, function, **settings):
            def cached(transformer, *args, **kwargs):
                context = kwargs['callback_ctx']
                caller = kwargs['caller']
                observations.append((transformer is scaler, type(context) is CallbackContext,
                                     context.parent is caller._callback_fit_ctx))
                return function(transformer, *args, **kwargs)
            return cached

    model = Pipeline([('scale', scaler), ('tree', DecisionTreeClassifier())], memory=RecordingMemory())
    search = GridSearchCV(model, {}, cv=KFold(2), n_jobs=2, scoring='accuracy', error_score='raise')
    with parallel_config(backend='threading'):
        fit_shared_fold_search(search, X, y)
    assert search.best_score_ == 1. and observations == [(True, True, True)] * 3


@requires_callbacks
@pytest.mark.parametrize('helper_first', [False, True])
@pytest.mark.parametrize('kind', ['ordinary', 'shared', 'nested'])
def test_propagated_pipeline_cache_reuses_native_transformer_results(tmp_path, helper_first, kind):
    import sklearn.callback as callbacks
    from joblib import Memory
    from optional_import_probe import io_path
    from pathlib import Path
    from sklearn.dummy import DummyClassifier

    class StructuralCallback:
        pass

    auto = getattr(callbacks, 'AutoPropagatedCallbackMixin', StructuralCallback)

    class Observer(auto, FitCallback):
        max_propagation_depth = 1

        def on_fit_task_begin(self, estimator, context):
            events.append((context.task_name, type(context) is callbacks.CallbackContext))

    location = io_path(tmp_path)
    X = np.arange(32.)[:, None]
    y = np.tile([0, 0, 0, 1], 8)
    fitted = StandardScaler().fit(X)
    scaler = FrozenEstimator(fitted) if kind == 'shared' else StandardScaler()
    if kind == 'nested':
        scaler = Pipeline([('normalize', scaler)])
    counts = []
    entries = []
    for use_helper in (helper_first, not helper_first):
        events = []
        model = Pipeline([('scale', scaler), ('model', DummyClassifier())], memory=Memory(location=location, verbose=0))
        search = GridSearchCV(model, {}, cv=KFold(2), n_jobs=2, pre_dispatch=2 if use_helper else 1,
                              scoring='accuracy', refit=False, error_score='raise').set_callbacks(Observer())
        with parallel_config(backend='threading'):
            if use_helper:
                fit_shared_fold_search(search, X, y)
            else:
                search.fit(X, y)
        for key in ('split0_test_score', 'split1_test_score', 'mean_test_score'):
            np.testing.assert_array_equal(search.cv_results_[key], [.75])
        assert search.best_index_ == 0 and all(original for _, original in events)
        if kind == 'shared':
            assert scaler.estimator is fitted and '_parent_callback_ctx' not in vars(scaler)
        counts.append(sum(task == 'fit-transform-scale' for task, _ in events))
        entries.append({file: file.stat().st_mtime_ns for file in Path(location).rglob('output.pkl')})
    assert counts == [2, 0]
    assert len(entries[0]) == 2 and entries[0] == entries[1]


@requires_callbacks
def test_propagated_pipeline_uses_cache_selected_after_root_callback(tmp_path):
    import sklearn.callback as callbacks
    from sklearn.dummy import DummyClassifier

    class StructuralCallback:
        pass

    auto = getattr(callbacks, 'AutoPropagatedCallbackMixin', StructuralCallback)

    class RecordingMemory:
        location = None

        def cache(self, function, **settings):
            def cached(transformer, *args, **kwargs):
                context = kwargs['callback_ctx']
                records.append((type(context) is callbacks.CallbackContext,
                                context.parent is kwargs['caller']._callback_fit_ctx))
                return function(transformer, *args, **kwargs)
            return cached

    class ChangeCache(auto, FitCallback):
        max_propagation_depth = 1

        def on_fit_task_begin(self, estimator, context):
            if type(estimator) is Pipeline and context.task_name == 'fit':
                estimator.memory = RecordingMemory()
                estimator.steps = [('scale', StandardScaler()), ('model', DummyClassifier())]

    X = np.arange(32.)[:, None]
    y = np.tile([0, 0, 0, 1], 8)
    for use_helper in (False, True):
        records = []
        model = Pipeline([('scale', 'passthrough'), ('model', DummyClassifier())], memory=str(tmp_path))
        search = GridSearchCV(model, {}, cv=KFold(2), n_jobs=2, scoring='accuracy',
                              refit=False, error_score='raise').set_callbacks(ChangeCache())
        with parallel_config(backend='threading'):
            if use_helper:
                fit_shared_fold_search(search, X, y)
            else:
                search.fit(X, y)
        assert search.best_score_ == .75 and records == [(True, True)] * 2


@pytest.mark.parametrize('kind', ['columns', 'union', 'regressor'])
@requires_callbacks
def test_shared_frozen_transformer_in_stock_composition(kind):
    from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
    from sklearn.pipeline import FeatureUnion
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

    X = np.tile([-2., 2.], 8).reshape(-1, 1)
    y = np.tile([0, 1], 8)
    frozen = FrozenEstimator(StandardScaler().fit(X))
    inner = Pipeline([('scale', frozen)])
    if kind == 'regressor':
        template = TransformedTargetRegressor(regressor=Pipeline([('scale', frozen), ('tree', DecisionTreeRegressor())]))
    else:
        prep = (ColumnTransformer([('col', inner, [0])]) if kind == 'columns'
                else FeatureUnion([('branch', inner)]))
        template = Pipeline([('prep', prep), ('tree', DecisionTreeClassifier())])
    guards = []

    def profile(frame, event, arg):
        if event == 'call' and frame.f_code is FrozenEstimator.fit.__code__:
            assert frame.f_locals['self'] is frozen
            context = frozen._parent_callback_ctx
            time.sleep(0.02)
            assert frozen._parent_callback_ctx is context
            guards.append(context)

    previous = threading.getprofile()
    threading.setprofile(profile)
    try:
        with parallel_config(backend='threading'):
            search = GridSearchCV(template, {}, cv=KFold(2), n_jobs=2, refit=False, error_score='raise')
            fit_shared_fold_search(search, X, y)
    finally:
        threading.setprofile(previous)
    assert len(guards) == 2 and search.best_score_ == 1.


class _Name(str):
    pass


class _Prefit(FrozenEstimator):
    pass


class _NamedPipeline(Pipeline):
    pass


@pytest.mark.parametrize('step_name,key_name,pipe,wrapper', [
    (np.str_, str, Pipeline, FrozenEstimator),
    (str, np.str_, Pipeline, FrozenEstimator),
    (_Name, _Name, _NamedPipeline, _Prefit),
])
def test_shared_setter_with_inherited_types_and_boxed_names(step_name, key_name, pipe, wrapper):
    from collections import OrderedDict

    X = np.tile([-2., 2.], 8).reshape(-1, 1)
    y = np.tile([0, 1], 8)
    good = FrozenEstimator(KernMD().fit(X, y))
    bad = FrozenEstimator(KernMD().fit(X, y[::-1]))
    scores = []

    def score(model, X, y):
        scores.append(1)
        return (model.predict(X) == y).mean()

    def search(public, jobs):
        model = pipe([('outer', pipe([(step_name('clf'), public)]))])
        grid = [{}, OrderedDict([(key_name('outer__clf__estimator'), [good, bad])])]
        return GridSearchCV(model, grid, cv=KFold(2), n_jobs=jobs, scoring=score, refit=False,
                            error_score='raise', pre_dispatch=1)

    serial = search(wrapper(good.estimator), 1).fit(X, y)
    np.testing.assert_array_equal(serial.cv_results_['mean_test_score'], [1., 1., 0.])
    scores.clear()
    public = wrapper(good.estimator)
    threaded = search(public, 2)
    with pytest.raises(ValueError, match='replace the whole pipeline step'):
        _fit_with_deadline(threaded, X, y)
    assert scores == [1, 1] and public.estimator is good.estimator
    assert not hasattr(threaded, 'cv_results_')


@pytest.mark.parametrize('shared_replacement', [False, True])
def test_tuple_pipeline_replacement_routes_nested_setter_to_named_replacement(shared_replacement):
    from sklearn.model_selection import FixedThresholdClassifier

    X = np.tile([-2., 2.], 8).reshape(-1, 1)
    y = np.tile([0, 1], 8)
    model = KernMD().fit(X, y)
    frozen = FrozenEstimator(model)
    ordinary = FixedThresholdClassifier(KernMD(), threshold=0, response_method='decision_function')
    root, replacement = (KernMD(), frozen) if shared_replacement else (frozen, ordinary)
    search = GridSearchCV(Pipeline((('clf', root),)), {'clf': [replacement], 'clf__estimator': [KernMD()]},
                          scoring='accuracy', refit=False, cv=KFold(2), n_jobs=2, error_score='raise')
    with parallel_config(backend='threading'):
        if shared_replacement:
            with pytest.raises(ValueError, match='replace the whole pipeline step'):
                fit_shared_fold_search(search, X, y)
        else:
            fit_shared_fold_search(search, X, y)
            assert search.best_score_ == 1.
    assert frozen.estimator is model


def test_declared_direct_child_reaches_shared_setter_without_application_getters():
    from sklearn.base import BaseEstimator, ClassifierMixin

    class Wrapper(ClassifierMixin, BaseEstimator):
        def __init__(self, classifier):
            self.classifier = classifier

        def fit(self, X, y):
            self.classifier.fit(X, y)
            self.classes_ = self.classifier.classes_
            return self

        def predict(self, X):
            return self.classifier.predict(X)

    X = np.tile([-2., 2.], 8).reshape(-1, 1)
    y = np.tile([0, 1], 8)
    model = KernMD().fit(X, y)
    frozen = _Prefit(model)
    template = Wrapper(_NamedPipeline([('leaf', frozen)]))
    grid = {'classifier__leaf__estimator': [FrozenEstimator(model)]}
    with parallel_config(backend='threading'):
        search = GridSearchCV(template, grid, cv=KFold(2), n_jobs=2, scoring='accuracy', error_score='raise')
        with pytest.raises(ValueError, match='replace the whole pipeline step'):
            fit_shared_fold_search(search, X, y)
    assert frozen.estimator is model


@pytest.mark.parametrize('declaration', ['wrapped', 'signature', 'property'])
def test_declared_threshold_parameters_protect_the_shared_setter(declaration):
    from functools import wraps
    from inspect import signature

    from sklearn.dummy import DummyClassifier
    from sklearn.model_selection import FixedThresholdClassifier
    from sklearn.tree import DecisionTreeClassifier

    def initialize(self, *args, **kwargs):
        FixedThresholdClassifier.__init__(self, *args, **kwargs)

    if declaration == 'wrapped':
        initialize = wraps(FixedThresholdClassifier.__init__)(initialize)
    elif declaration == 'signature':
        initialize.__signature__ = signature(FixedThresholdClassifier.__init__)
    else:
        initialize = FixedThresholdClassifier.__init__

    class Threshold(FixedThresholdClassifier):
        __init__ = initialize

    if declaration == 'property':
        class BackedThreshold(Threshold):
            @property
            def estimator(self):
                return self._predictor

            @estimator.setter
            def estimator(self, value):
                self._predictor = value

        Threshold = BackedThreshold

    y = np.tile([0, 0, 0, 1], 16)
    X = y.reshape(-1, 1)
    fitted = DummyClassifier(strategy='most_frequent').fit(X, y)
    choices = [FrozenEstimator(fitted), FrozenEstimator(DecisionTreeClassifier(random_state=0).fit(X, y))]
    for name, jobs in [('estimator__estimator', 1), ('estimator', 2), ('estimator__estimator', 2)]:
        original = FrozenEstimator(fitted)
        search = GridSearchCV(Threshold(original), {name: choices}, cv=2, n_jobs=jobs,
                              scoring='accuracy', error_score='raise')
        if jobs == 2 and name == 'estimator__estimator':
            with pytest.raises(ValueError, match='shared FrozenEstimator|before setting a frozen wrapper'):
                _fit_with_deadline(search, X, y)
            assert original.estimator is fitted and not hasattr(search, 'cv_results_')
        else:
            _fit_with_deadline(search, X, y)
            np.testing.assert_array_equal(search.cv_results_['mean_test_score'], [.75, 1.])
            assert search.best_index_ == 1
            np.testing.assert_array_equal(search.predict(X), y)


def test_guard_skips_application_name_hooks_and_leaves_unrelated_steps_usable():
    from dwd._threaded_pipeline import _setter_targets

    class Name(str):
        def __eq__(self, other):
            raise AssertionError('qualification called application equality')

        __hash__ = str.__hash__

    name = Name('leaf')
    grid = {'leaf__estimator': KernMD()}
    assert not list(_setter_targets(Pipeline([(name, KernMD())]), grid))
    with pytest.raises(ValueError, match='application-defined name'):
        list(_setter_targets(Pipeline([(name, FrozenEstimator(KernMD()))]), grid))


@pytest.mark.parametrize('numpy_name', [False, True])
def test_partialmethod_constructor_with_a_leading_underscore_parameter(numpy_name):
    from functools import partialmethod
    from sklearn.model_selection import FixedThresholdClassifier

    class Threshold(FixedThresholdClassifier):
        def initialize(self, _classifier, *, cutoff):
            name = np.str_('_classifier') if numpy_name else '_classifier'
            setattr(self, name, _classifier)
            self.cutoff = cutoff
            super().__init__(_classifier, threshold=cutoff)

        __init__ = partialmethod(initialize, cutoff=0.5)

    y = np.tile([0, 1], 8)
    X = y[:, None]
    model = KernMD().fit(X, y)
    original = FrozenEstimator(model)
    threshold = Threshold(original)
    assert threshold.get_params(deep=False)['_classifier'] is original
    search = GridSearchCV(threshold, {'_classifier__estimator': [FrozenEstimator(model)]},
                          scoring='accuracy', cv=2, error_score='raise', n_jobs=2)
    with pytest.raises(ValueError, match='shared FrozenEstimator'):
        _fit_with_deadline(search, X, y)
    assert original.estimator is model and not hasattr(search, 'cv_results_')


def test_cached_pipeline_with_application_step_sequence_keeps_ordinary_fit():
    from joblib import Memory

    class Steps(list):
        def __iter__(self):
            return super().__iter__()

    X = np.tile([-2., 2.], 8).reshape(-1, 1)
    y = np.tile([0, 1], 8)
    template = Pipeline(Steps([('clf', KernMD())]), memory=Memory(location=None))
    with parallel_config(backend='threading'):
        search = GridSearchCV(template, {}, cv=KFold(2), n_jobs=2, scoring='accuracy', error_score='raise')
        fit_shared_fold_search(search, X, y)
    assert search.best_score_ == 1.


@pytest.mark.parametrize('family', ['pipeline', 'columns', 'union', 'voting'])
@pytest.mark.parametrize('storage', ['row', 'table', 'alternate'])
@pytest.mark.parametrize('write', [False, True], ids=['whole-step', 'shared-write'])
def test_named_member_in_stored_rows_preserves_fold_ranking(family, storage, write):
    import copy
    import sys
    from sklearn.compose import ColumnTransformer
    from sklearn.dummy import DummyClassifier
    from sklearn.ensemble import VotingClassifier
    from sklearn.pipeline import FeatureUnion
    from sklearn.preprocessing import FunctionTransformer
    from sklearn.tree import DecisionTreeClassifier

    class Row(tuple):
        def __iter__(self):
            assert sys._getframe(1).f_globals['__name__'] != 'dwd._threaded_pipeline'
            return super().__iter__()

    class Rows(list):
        def __iter__(self):
            assert sys._getframe(1).f_globals['__name__'] != 'dwd._threaded_pipeline'
            return super().__iter__()

    class AlternateRows(list):
        def __init__(self, rows):
            self.rows = rows

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, index):
            return self.rows[index]

        def __iter__(self):
            assert sys._getframe(1).f_globals['__name__'] != 'dwd._threaded_pipeline'
            return iter(self.rows)

        def __deepcopy__(self, memo):
            return type(self)(copy.deepcopy(self.rows, memo))

    def table(row):
        if storage == 'alternate':
            return AlternateRows([row])
        return [Row(row)] if storage == 'row' else Rows([row])

    y = np.tile([0, 0, 0, 1], 8)
    X = y[:, None]
    good = DecisionTreeClassifier(random_state=1).fit(X, y)
    baseline = DummyClassifier(strategy='most_frequent').fit(X, y)
    wrapped = FrozenEstimator(good)
    key = 'leaf__estimator' if write else 'leaf'
    opts = dict(cv=KFold(2), scoring='accuracy', error_score='raise')
    lower = GridSearchCV(Pipeline([('leaf', wrapped)]), [{key: [FrozenEstimator(baseline)]}, {}], n_jobs=1, **opts)
    calls = []

    def transform(X, search=lower):
        calls.append(True)
        return search.fit(X, X[:, 0]).predict(X)[:, None]

    features = FunctionTransformer(transform)
    if family == 'pipeline':
        features = Pipeline(table(('read', features)))
    elif family == 'columns':
        features = ColumnTransformer(table(('read', features, [0])))
    elif family == 'union':
        features = FeatureUnion(table(('read', features)))
    branch = Pipeline([('features', features), ('tree', DecisionTreeClassifier(random_state=1))])
    if family == 'voting':
        branch = VotingClassifier(table(('member', branch)))
    outer = GridSearchCV(Pipeline([('model', baseline)]), {'model': [baseline, branch]},
                         n_jobs=2, pre_dispatch=1, **opts)
    if write:
        with pytest.raises(ValueError, match='shared FrozenEstimator'):
            _fit_with_deadline(outer, X, y)
        assert not calls and not hasattr(outer, 'cv_results_')
    else:
        _fit_with_deadline(outer, X, y)
        for name in ('split0_test_score', 'split1_test_score', 'mean_test_score'):
            np.testing.assert_array_equal(outer.cv_results_[name], [.75, 1.])
        assert outer.best_index_ == 1
        np.testing.assert_array_equal(outer.predict(X), y)
    assert wrapped.estimator is good


@pytest.mark.parametrize('container', ['inherited-list', 'named-tuple', 'independent-clone',
                                      'grid-list', 'grid-row', 'grid-pipeline', 'grid-independent'])
def test_nested_setter_requires_an_independent_frozen_fold_clone(container):
    from collections import namedtuple

    class Steps(list):
        pass

    class Independent(FrozenEstimator):
        def __sklearn_clone__(self):
            return type(self)(self.estimator)

    X = np.tile([-2., 2.], 8).reshape(-1, 1)
    y = np.tile([0, 1], 8)
    good = FrozenEstimator(KernMD().fit(X, y))
    bad = FrozenEstimator(KernMD().fit(X, y[::-1]))
    root = (Independent if container in ('independent-clone', 'grid-independent') else FrozenEstimator)(good.estimator)
    row = (namedtuple('Row', 'name estimator')('clf', root)
           if container in ('named-tuple', 'grid-row', 'grid-pipeline') else ('clf', root))
    steps = Steps([row]) if container in ('inherited-list', 'grid-list') else [row]
    seen = []

    def score(model, X, y):
        if container == 'grid-pipeline':
            model = model.steps[0][1]
        seen.append(model.steps[0][1])
        return (model.predict(X) == y).mean()

    model, grid = Pipeline(steps), {'clf__estimator': [good, bad]}
    if container == 'grid-pipeline':
        grid = {'sub': [model], 'sub__clf__estimator': [good, bad]}
        model = Pipeline([('sub', KernMD())])
    elif container.startswith('grid-'):
        model = Pipeline([('clf', KernMD())])
        grid['steps'] = [steps]
    search = GridSearchCV(model, grid, cv=KFold(2), n_jobs=2,
                          refit=False, scoring=score, error_score='raise')
    if container in ('independent-clone', 'grid-independent'):
        _fit_with_deadline(search, X, y)
        np.testing.assert_array_equal(search.cv_results_['mean_test_score'], [1., 0.])
        assert len({id(step) for step in seen}) == 4
    else:
        # sklearn delegates copying of container subclasses to Python deepcopy.
        with pytest.raises(ValueError, match='shared FrozenEstimator'):
            _fit_with_deadline(search, X, y)
        assert not seen and not hasattr(search, 'cv_results_')
    assert root.estimator is good.estimator


@pytest.mark.parametrize('to_frozen', [False, True])
def test_splitter_can_replace_grid_step_before_actual_thread_dispatch(to_frozen):
    from sklearn.model_selection import FixedThresholdClassifier

    X = np.tile([-2., 2.], 8).reshape(-1, 1)
    y = np.tile([0, 1], 8)
    good = FrozenEstimator(KernMD().fit(X, y))
    bad = FrozenEstimator(KernMD().fit(X, y[::-1]))
    public = FrozenEstimator(good.estimator)
    ordinary = FixedThresholdClassifier(KernMD(), threshold=0, response_method='decision_function')
    steps = [('clf', ordinary if to_frozen else public)]
    calls = []

    class Switch(KFold):
        def split(self, X, y=None, groups=None):
            steps[0] = ('clf', public if to_frozen else ordinary)
            yield from super().split(X, y, groups)

    def score(model, X, y):
        calls.append(1)
        return (model.predict(X) == y).mean()

    search = GridSearchCV(Pipeline([('clf', ordinary)]), [{}, {'steps': [steps], 'clf__estimator': [bad, good]}],
                          cv=Switch(2), n_jobs=2, refit=False, scoring=score, error_score='raise', pre_dispatch=1)
    if to_frozen:
        with pytest.raises(ValueError, match='replace the whole pipeline step'):
            _fit_with_deadline(search, X, y)
        assert calls == [1, 1] and not hasattr(search, 'cv_results_')
    else:
        _fit_with_deadline(search, X, y)
        np.testing.assert_array_equal(search.cv_results_['mean_test_score'], [1., 0., 1.])
    assert public.estimator is good.estimator


@pytest.mark.parametrize('write', [False, True], ids=['read-only', 'setter'])
def test_copied_grid_step_runs_its_native_copy_once_per_worker_fold(write):
    from copy import deepcopy

    X = np.tile([-2., 2.], 8).reshape(-1, 1)
    y = np.tile([0, 1], 8)
    good = FrozenEstimator(KernMD().fit(X, y))
    public = FrozenEstimator(good.estimator)
    copies = []

    class Steps(list):
        def __deepcopy__(self, memo):
            copies.append(threading.get_ident())
            return type(self)(deepcopy(list(self), memo))

    grid = {'steps': [Steps([('clf', public)])]}
    if write:
        grid['clf__estimator'] = [good]
    search = GridSearchCV(Pipeline([('clf', KernMD())]), grid,
                          cv=KFold(2), n_jobs=2, pre_dispatch=1, scoring='accuracy',
                          error_score='raise', refit=False)
    with parallel_config(backend='threading'):
        if write:
            with pytest.raises(ValueError, match='shared FrozenEstimator'):
                fit_shared_fold_search(search, X, y)
            assert not hasattr(search, 'cv_results_') and len(copies) == 1
        else:
            fit_shared_fold_search(search, X, y)
            assert search.best_score_ == 1. and len(copies) == 2
    assert public.estimator is good.estimator and threading.get_ident() not in copies


@pytest.mark.parametrize('original_name', ['selected', 'before_copy'])
@pytest.mark.parametrize('private', [False, True])
def test_parameter_copy_can_choose_a_new_setter_target_or_name(original_name, private):
    from sklearn.model_selection import FixedThresholdClassifier

    X = np.tile([-2., 2.], 8).reshape(-1, 1)
    y = np.tile([0, 1], 8)
    good = FrozenEstimator(KernMD().fit(X, y))
    bad = FrozenEstimator(KernMD().fit(X, y[::-1]))
    public = FrozenEstimator(good.estimator)
    copied, scored = [], []

    class Steps(list):
        def __deepcopy__(self, memo):
            wrapped = self[0][1].estimator
            target = FrozenEstimator(wrapped.estimator) if private else wrapped
            copied.append(target)
            return [('selected', target)]

    def score(model, X, y):
        scored.append(model.named_steps['selected'])
        return (model.predict(X) == y).mean()

    steps = Steps([(original_name, FixedThresholdClassifier(public))])
    search = GridSearchCV(Pipeline([('model', KernMD())]), {'steps': [steps], 'selected__estimator': [good, bad]},
                          n_jobs=2, cv=KFold(2), refit=False, scoring=score, error_score='raise')
    with pytest.raises(ValueError, match='shared FrozenEstimator'):
        _fit_with_deadline(search, X, y)
    assert copied and not scored and not hasattr(search, 'cv_results_')
    assert all(target.estimator is public.estimator for target in copied)
    assert all((target is not public) == private for target in copied)
    assert public.estimator is good.estimator


@pytest.mark.parametrize('override_prediction', [False, True], ids=['declared-delegate', 'overridden-predict'])
def test_copied_step_cannot_set_the_public_delegate_of_a_frozen_classifier(override_prediction):
    from sklearn.base import BaseEstimator, ClassifierMixin
    from sklearn.dummy import DummyClassifier

    class DelegatingClassifier(ClassifierMixin, BaseEstimator):
        def __init__(self, estimator):
            self.estimator = estimator

        def fit(self, X, y):
            self.estimator.fit(X, y)
            self.classes_ = self.estimator.classes_
            return self

        def predict(self, X):
            return self.estimator.predict(X)

    class Steps(list):
        def __deepcopy__(self, memo):
            return [('leaf', self[0][1].estimator.estimator)]

    y = np.tile([0, 0, 0, 1], 4)
    X = y.reshape(-1, 1)
    majority, minority = [DummyClassifier(strategy='constant', constant=i).fit(X, y) for i in (0, 1)]
    if override_prediction:
        model = _fit_threshold_that_predicts_through_its_constructor(majority, X, y)
    else:
        model = DelegatingClassifier(FrozenEstimator(majority)).fit(X, y)
    external = model.estimator
    wrapped = FrozenEstimator(model)
    grid = {'steps': [Steps([('leaf', wrapped)])], 'leaf__estimator': [FrozenEstimator(minority)]}
    search = GridSearchCV(Pipeline([('leaf', DummyClassifier())]), grid,
                          cv=[(np.arange(8), np.arange(8, 16))], n_jobs=2, pre_dispatch=1,
                          refit=False, scoring='accuracy', error_score=0.)
    assert wrapped.score(X, y) == 0.75
    with pytest.raises(ValueError, match='shared FrozenEstimator'):
        _fit_with_deadline(search, X, y)
    assert external.estimator is majority and wrapped.score(X, y) == 0.75
    assert not hasattr(search, 'cv_results_')


def _explicit_mapping_search(model, rows, score):
    class ExplicitRows(GridSearchCV):
        def _run_search(self, evaluate_candidates):
            evaluate_candidates(rows)

    return ExplicitRows(model, {}, cv=[(np.arange(8), np.arange(8, 16))], n_jobs=2,
                        pre_dispatch=1, refit=False, error_score=0., scoring=score)


def test_ordered_candidate_row_cannot_change_a_shared_frozen_predictor():
    from collections import OrderedDict
    from sklearn.dummy import DummyClassifier

    y = np.tile([0, 0, 0, 1], 4)
    X = y.reshape(-1, 1)
    majority, minority = [DummyClassifier(strategy='constant', constant=i).fit(X, y) for i in (0, 1)]
    public = FrozenEstimator(majority)
    rows = [{}, OrderedDict(leaf__estimator=FrozenEstimator(minority))]
    scored = []

    def score(model, X, y):
        result = (model.predict(X) == y).mean()
        scored.append(result)
        return result

    search = _explicit_mapping_search(Pipeline([('leaf', public)]), rows, score)
    with pytest.raises(ValueError, match='shared FrozenEstimator'):
        _fit_with_deadline(search, X, y)
    assert scored == [0.75] and public.estimator is majority
    assert not hasattr(search, 'cv_results_')


@pytest.mark.parametrize('target', ['read-only', 'private', 'undisclosed'])
def test_opaque_candidate_mapping_is_bound_once_before_applying_any_setter(target):
    from collections.abc import Mapping

    class Independent(FrozenEstimator):
        def __sklearn_clone__(self):
            return type(self)(self.estimator)

    class Arguments(Mapping):
        def __iter__(self):
            events.append('iterate')
            return iter(effective)

        def __getitem__(self, key):
            events.append(key)
            return effective[key]

        def __len__(self):
            return len(effective)

        def __bool__(self):
            raise AssertionError('native keyword binding does not truth-test its mapping')

        def items(self):
            raise AssertionError('native keyword binding iterates keys')

    class Row(dict):
        def __deepcopy__(self, memo):
            events.append('copy')
            return Arguments()

        def __bool__(self):
            raise AssertionError('native search does not truth-test this row')

        def items(self):
            events.append('format')
            return super().items()

    X = np.tile([-2., 2.], 8).reshape(-1, 1)
    y = np.tile([0, 1], 8)
    predictor = KernMD().fit(X, y)
    template = Independent(predictor)
    external = FrozenEstimator(predictor)
    replacement = FrozenEstimator(KernMD().fit(X, y[::-1]))
    effective = {} if target == 'private' else {'leaf': external}
    if target != 'read-only':
        effective['leaf__estimator'] = replacement
    scored, events = [], []

    def score(model, X, y):
        scored.append(model.named_steps['leaf'])
        return (model.predict(X) == y).mean()

    search = _explicit_mapping_search(Pipeline([('leaf', template)]), [Row()], score)
    if target == 'undisclosed':
        with pytest.raises(ValueError, match='n_jobs=1'):
            _fit_with_deadline(search, X, y)
        assert not scored and not hasattr(search, 'cv_results_')
        assert events == ['copy', 'iterate', *effective]
    else:
        _fit_with_deadline(search, X, y)
        assert events == ['copy', 'iterate', *effective, 'format']
        assert len(scored) == 1 and search.best_score_ == (1. if target == 'read-only' else 0.)
        if target == 'read-only':
            assert scored[0] is external
        else:
            assert scored[0] is not template and scored[0].estimator is replacement
    assert external.estimator is template.estimator is predictor


@pytest.mark.parametrize('source', ['fresh', 'opaque-fresh', 'external', 'declared'])
def test_only_submitted_template_clones_claim_the_actual_frozen_target(source):
    X = np.tile([-2., 2.], 8).reshape(-1, 1)
    y = np.tile([0, 1], 8)
    correct = KernMD().fit(X, y)
    external = FrozenEstimator(correct)
    scored = []

    class Template(FrozenEstimator):
        def __sklearn_clone__(self):
            if self is original:
                return type(self)(self.estimator)
            return external if source == 'external' else FrozenEstimator(self.estimator)

    class Relay(FrozenEstimator):
        def __init__(self, estimator, delegate):
            super().__init__(estimator)
            self.delegate = delegate

        def __sklearn_clone__(self):
            return self.delegate

    def score(model, X, y):
        scored.append(model.named_steps['model'])
        return (model.predict(X) == y).mean()

    if source == 'declared':
        original = Relay(correct, Relay(correct, external))
    else:
        original = (_FoldPrivateFrozen if source == 'fresh' else Template)(correct)
    grid = {'model__estimator': [FrozenEstimator(correct), FrozenEstimator(KernMD().fit(X, y[::-1]))]}
    search = GridSearchCV(Pipeline([('model', original)]), grid, cv=KFold(2), n_jobs=2, scoring=score,
                          refit=False, pre_dispatch=1, error_score='raise')
    if source == 'fresh':
        _fit_with_deadline(search, X, y)
        np.testing.assert_array_equal(search.cv_results_['mean_test_score'], [1., 0.])
        assert len({id(target) for target in scored}) == 4
    else:
        with pytest.raises(ValueError, match='shared FrozenEstimator'):
            _fit_with_deadline(search, X, y)
        assert not scored and external.estimator is correct and not hasattr(search, 'cv_results_')
    assert original.estimator is correct


@pytest.mark.parametrize('custom_rows', [False, True])
@pytest.mark.parametrize('late_shared', [False, True])
def test_setter_follows_each_submitted_fold_clone(custom_rows, late_shared):
    X = np.tile([-2., 2.], 8).reshape(-1, 1)
    y = np.tile([0, 1], 8)
    bad, good = (FrozenEstimator(KernMD().fit(X, labels)) for labels in (y[::-1], y))
    clones, scores = [], []

    class Bank(FrozenEstimator):
        def __sklearn_clone__(self):
            # sklearn clones the template once, then one estimator per fold.
            private = len(clones) == 1 if late_shared else len(clones) >= 2
            result = FrozenEstimator(self.estimator) if private else self
            clones.append(result)
            return result

    class ExplicitRows(GridSearchCV):
        def _run_search(self, evaluate_candidates):
            evaluate_candidates(iter([{}, {'leaf__estimator': bad}, {'leaf__estimator': good}]))

    def score(model, X, y):
        leaf = model.named_steps['leaf']
        answer = (model.predict(X) == y).mean()
        scores.append((leaf, answer))
        return answer

    public = Bank(bad.estimator)
    search_type = ExplicitRows if custom_rows else GridSearchCV
    search = search_type(Pipeline([('leaf', public)]), [{}, {'leaf__estimator': [bad, good]}],
                         cv=[(np.arange(8), np.arange(8, 16))], n_jobs=2, pre_dispatch=1, refit=False,
                         scoring=score, error_score='raise')
    with pytest.raises(ValueError, match='shared FrozenEstimator'):
        _fit_with_deadline(search, X, y)
    assert scores == [(clones[1], 0.)] and (clones[1] is not public) == late_shared
    assert not hasattr(search, 'cv_results_')
    assert all(leaf.estimator is bad.estimator for leaf in [public, *clones])


@pytest.mark.parametrize('reverse', [False, True], ids=['winner-first', 'winner-second'])
@pytest.mark.parametrize('layout,error_score', [('grid', 0.), ('randomized', np.nan), ('steps', 'raise'),
                                               ('replace-grid', 0.), ('replace-distributions', np.nan),
                                               ('nested-grid', 0.), ('named-search', 0.), ('replaced-writer', 0.)])
def test_nested_search_finite_frozen_candidates_keep_split_scores_and_refit(layout, error_score, reverse):
    from sklearn.dummy import DummyClassifier
    from sklearn.model_selection import RandomizedSearchCV
    from sklearn.tree import DecisionTreeClassifier

    y = np.tile([0, 0, 0, 1], 16)
    X = y.reshape(-1, 1)
    tree = DecisionTreeClassifier(max_depth=1, random_state=0)
    dummy = DummyClassifier(strategy='most_frequent')
    pipeline = Pipeline([('leaf', dummy)])
    options = dict(n_jobs=1, cv=KFold(2), scoring='accuracy', error_score='raise')
    if layout == 'steps':
        frozen = FrozenEstimator(StandardScaler().fit(X))
        inner = GridSearchCV(pipeline, [{}, {'steps': [[('scale', frozen), ('leaf', tree)]]}], **options)
        frozen_step = 'scale'
    else:
        frozen = FrozenEstimator(tree.fit(X, y))
        if layout == 'randomized':
            inner = RandomizedSearchCV(pipeline, [{'leaf': [dummy]}, {'leaf': [frozen]}],
                                       n_iter=2, random_state=0, **options)
        elif layout in ('replace-grid', 'replace-distributions', 'nested-grid'):
            if layout == 'replace-distributions':
                lower = RandomizedSearchCV(pipeline, {}, n_iter=1, random_state=0, **options)
                grid_name = 'param_distributions'
            else:
                lower = GridSearchCV(pipeline, {}, **options)
                grid_name = 'param_grid'
            if layout == 'nested-grid':
                lower = Pipeline([('child', lower)])
                grid_name = 'child__' + grid_name
            inner = GridSearchCV(lower, {grid_name: [[{'leaf': [frozen]}]]}, **options)
        elif layout == 'replaced-writer':
            class Search(GridSearchCV):
                pass

            lower = GridSearchCV(Pipeline([('leaf', frozen)]), {'leaf__estimator': [dummy]}, **options)
            inner = Search(lower, {'param_grid': [{'leaf': [frozen]}]}, **options)
        elif layout == 'named-search':
            class NamedSearch(GridSearchCV):
                def __init__(self, estimator, param_grid):
                    super().__init__(estimator, param_grid, **options)

            inner = NamedSearch(pipeline, {'leaf': [frozen]})
        else:
            inner = GridSearchCV(pipeline, {'leaf': [frozen]}, **options)
        frozen_step = 'leaf'
    models = [dummy, inner] if reverse else [inner, dummy]
    outer = GridSearchCV(Pipeline([('model', dummy)]), {'model': models}, cv=KFold(2),
                         n_jobs=2, scoring='accuracy', error_score=error_score)

    def profile(frame, event, arg):
        if event == 'call' and frame.f_code is FrozenEstimator.fit.__code__ and frame.f_locals['self'] is frozen:
            time.sleep(0.02)  # Allow the other outer fold into its inner search.

    previous = threading.getprofile()
    threading.setprofile(profile)
    try:
        with parallel_config(backend='threading'):
            fit_shared_fold_search(outer, X, y)
    finally:
        threading.setprofile(previous)
    expected = [.75, 1.] if reverse else [1., .75]
    for key in ('split0_test_score', 'split1_test_score', 'mean_test_score'):
        np.testing.assert_array_equal(outer.cv_results_[key], expected)
    assert outer.best_index_ == (1 if reverse else 0)
    best = outer.best_estimator_.named_steps['model'].best_estimator_
    if layout == 'nested-grid':
        best = best.named_steps['child']
    if layout in ('replace-grid', 'replace-distributions', 'nested-grid', 'replaced-writer'):
        best = best.best_estimator_
    assert best.named_steps[frozen_step] is frozen
    np.testing.assert_array_equal(outer.predict(X), y)
    assert '_parent_callback_ctx' not in vars(frozen)


@pytest.mark.parametrize('target', ['shared', 'selected-shared', 'bare', 'private', 'ordinary'])
def test_nested_grid_setter_checks_the_selected_wrapper_before_fit(target):
    from sklearn.dummy import DummyClassifier
    from sklearn.model_selection import FixedThresholdClassifier
    from sklearn.tree import DecisionTreeClassifier

    class Independent(FrozenEstimator):
        def __sklearn_clone__(self):
            return type(self)(self.estimator)

    y = np.tile([0, 0, 0, 1], 16)
    X = y.reshape(-1, 1)
    dummy = DummyClassifier(strategy='most_frequent').fit(X, y)
    correct = FrozenEstimator(DecisionTreeClassifier(max_depth=1, random_state=0).fit(X, y))
    shared = FrozenEstimator(dummy)
    model = shared if target == 'bare' else Pipeline([('leaf', shared)])
    candidates = []
    for predictor in (correct, FrozenEstimator(dummy)):
        row = {'estimator' if target == 'bare' else 'leaf__estimator': [predictor]}
        if target == 'selected-shared':
            model = Pipeline([('leaf', DummyClassifier())])
            row['steps'] = [[('leaf', shared)]]
        elif target == 'private':
            row['steps'] = [[('leaf', Independent(dummy))]]
        elif target == 'ordinary':
            row['leaf'] = [FixedThresholdClassifier(dummy, threshold=.5, response_method='predict_proba')]
        candidates.append(GridSearchCV(model, row, cv=KFold(2), n_jobs=1, scoring='accuracy', error_score='raise'))
    outer = GridSearchCV(Pipeline([('inner', DummyClassifier())]), {'inner': candidates},
                         n_jobs=2, cv=KFold(2), scoring='accuracy', error_score=0.)
    if target in ('private', 'ordinary'):
        _fit_with_deadline(outer, X, y)
        for key in ('split0_test_score', 'split1_test_score', 'mean_test_score'):
            np.testing.assert_array_equal(outer.cv_results_[key], [1., .75])
        assert outer.best_index_ == 0
        np.testing.assert_array_equal(outer.predict(X), y)
    else:
        with pytest.raises(ValueError, match='shared FrozenEstimator'):
            _fit_with_deadline(outer, X, y)
        assert not hasattr(outer, 'cv_results_')
    assert shared.estimator is dummy and '_parent_callback_ctx' not in vars(shared)


@pytest.mark.parametrize('layout', ['forwarding-clone', 'named-pipeline', 'independent-clone', 'whole-step'])
def test_overlapping_nested_setters_preserve_the_supplied_wrapper_and_winner(layout):
    from sklearn.dummy import DummyClassifier
    from sklearn.model_selection._validation import _score
    from sklearn.tree import DecisionTreeClassifier

    class NamedPipeline(Pipeline):
        def __init__(self, steps):
            super().__init__(steps)

    class Forwarding(FrozenEstimator):
        def __sklearn_clone__(self):
            return super().__sklearn_clone__()

    class Independent(FrozenEstimator):
        def __sklearn_clone__(self):
            return type(self)(self.estimator)

    y = np.tile([0, 0, 0, 1], 16)
    X = y[:, None]
    majority = DummyClassifier(strategy='most_frequent').fit(X, y)
    correct = DecisionTreeClassifier(max_depth=1, random_state=0).fit(X, y)
    wrapper = {'named-pipeline': FrozenEstimator, 'independent-clone': Independent}.get(layout, Forwarding)
    public = wrapper(majority)
    pipeline = NamedPipeline if layout in ('named-pipeline', 'whole-step') else Pipeline
    inner = []
    for predictor in (majority, correct):
        key = 'leaf' if layout == 'whole-step' else 'leaf__estimator'
        inner.append(GridSearchCV(pipeline([('leaf', public)]), {key: [FrozenEstimator(predictor)]},
                                  n_jobs=1, cv=KFold(2), scoring='accuracy', error_score='raise'))
    inner_scores, outer_scores = [], []
    ready = threading.Barrier(2, timeout=6)

    def profile(frame, event, arg):
        if event == 'call' and frame.f_code is _score.__code__:
            model = frame.f_locals['estimator']
            if model.steps[0][0] == 'inner':
                outer_scores.append(model.named_steps['inner'].best_estimator_.named_steps['leaf'])
                # Both inner refits finish before either outer fold scores its predictions.
                ready.wait()
            else:
                inner_scores.append(model)

    outer = GridSearchCV(Pipeline([('inner', majority)]), {'inner': inner}, pre_dispatch=2,
                         n_jobs=2, cv=[(np.arange(32), np.arange(32, 64))], scoring='accuracy', error_score='raise')
    unsafe = layout in ('forwarding-clone', 'named-pipeline')
    previous = threading.getprofile()
    threading.setprofile(profile)
    try:
        if unsafe:
            with pytest.raises(ValueError, match='replace the whole pipeline step'):
                _fit_with_deadline(outer, X, y)
        else:
            _fit_with_deadline(outer, X, y)
    finally:
        threading.setprofile(previous)
    if unsafe:
        assert not inner_scores and not outer_scores and not hasattr(outer, 'cv_results_')
    else:
        np.testing.assert_array_equal(outer.cv_results_['split0_test_score'], [.75, 1.])
        assert outer.best_index_ == 1
        assert len(outer_scores) == 2 and outer_scores[0] is not outer_scores[1]
        assert all(leaf is not public for leaf in outer_scores)
        np.testing.assert_array_equal(outer.predict(X), y)
    assert public.estimator is majority and '_parent_callback_ctx' not in vars(public)


@pytest.mark.parametrize('reverse', [False, True], ids=['winner-first', 'winner-second'])
@pytest.mark.parametrize('storage', ['object-array', 'ordered-row', 'randomized-array', 'list'])
def test_nested_setter_cannot_reuse_a_wrapper_owned_only_by_the_outer_fold(storage, reverse):
    from collections import OrderedDict
    from sklearn.dummy import DummyClassifier
    from sklearn.model_selection import RandomizedSearchCV
    from sklearn.tree import DecisionTreeClassifier

    draws = []

    class VerboseDistribution:
        def rvs(self, random_state=None):
            draws.append(False)
            return False

        def __iter__(self):
            raise AssertionError('iterated over a sampling distribution')

    class IdentityClone(FrozenEstimator):
        def __sklearn_clone__(self):
            return self

    y = np.tile([0, 0, 0, 1], 16)
    X = y.reshape(-1, 1)
    dummy = DummyClassifier(strategy='most_frequent').fit(X, y)
    public = IdentityClone(dummy) if storage in ('object-array', 'ordered-row') else FrozenEstimator(dummy)
    correct = FrozenEstimator(DecisionTreeClassifier(max_depth=1, random_state=0).fit(X, y))
    template = Pipeline([('leaf', dummy)])
    options = dict(cv=KFold(2), n_jobs=1, scoring='accuracy', error_score='raise')
    candidates = []
    for predictor in (correct, FrozenEstimator(dummy)):
        leaf = np.asarray([public], dtype=object) if storage in ('object-array', 'randomized-array') else [public]
        row = {'leaf': leaf, 'leaf__estimator': [predictor]}
        if storage == 'ordered-row':
            row = OrderedDict(row)
        if storage == 'randomized-array':
            row['verbose'] = VerboseDistribution()
            candidates.append(RandomizedSearchCV(template, row, n_iter=1, random_state=0, **options))
        else:
            candidates.append(GridSearchCV(template, row, **options))
    if reverse:
        candidates.reverse()
    scored = []

    def score(fitted, X, y):
        scored.append(fitted.named_steps['inner'].best_estimator_.named_steps['leaf'])
        return np.mean(fitted.predict(X) == y)

    outer = GridSearchCV(Pipeline([('inner', dummy)]), {'inner': candidates},
                         n_jobs=2, cv=KFold(2), scoring=score, error_score=0.)
    with pytest.raises(ValueError, match='shared FrozenEstimator'):
        _fit_with_deadline(outer, X, y)
    assert not scored and not hasattr(outer, 'cv_results_')
    assert public.estimator is dummy and not draws


def test_outer_passthrough_removes_an_inner_shared_setter_before_admission():
    from sklearn.tree import DecisionTreeClassifier

    y = np.tile([0, 1], 12)
    X = y.reshape(-1, 1)
    fitted = StandardScaler().fit(X)
    frozen = FrozenEstimator(fitted)
    inner = GridSearchCV(Pipeline([('scale', frozen)]), {'scale__estimator': [FrozenEstimator(fitted)]},
                         n_jobs=1, cv=KFold(2))
    outer = GridSearchCV(Pipeline([('prep', inner), ('tree', DecisionTreeClassifier(random_state=0))]),
                         {'prep': ['passthrough']}, n_jobs=2, cv=KFold(2), scoring='accuracy', error_score=0.)
    _fit_with_deadline(outer, X, y)
    assert outer.cv_results_['split0_test_score'][0] == outer.cv_results_['split1_test_score'][0] == 1.
    assert outer.best_estimator_.named_steps['prep'] == 'passthrough' and frozen.estimator is fitted
    np.testing.assert_array_equal(outer.predict(X), y)


@pytest.mark.parametrize('change', ['install-writer', 'remove-writer', 'replace-target', 'replace-steps'])
def test_lower_search_setters_follow_both_grid_and_estimator_replacements(change):
    from sklearn.dummy import DummyClassifier
    from sklearn.model_selection import FixedThresholdClassifier
    from sklearn.tree import DecisionTreeClassifier

    y = np.tile([0, 0, 0, 1], 16)
    X = y.reshape(-1, 1)
    dummy = DummyClassifier(strategy='most_frequent').fit(X, y)
    public = FrozenEstimator(dummy)
    correct = FrozenEstimator(DecisionTreeClassifier(max_depth=1, random_state=0).fit(X, y))
    writer = {'leaf__estimator': [correct]}
    options = dict(cv=KFold(2), n_jobs=1, scoring='accuracy', error_score='raise')
    lower = GridSearchCV(Pipeline([('leaf', public)]), {} if change == 'install-writer' else writer, **options)
    if change == 'install-writer':
        grid = {'param_grid': [writer]}
    elif change == 'remove-writer':
        grid = {'param_grid': [{'leaf': [correct]}]}
    else:
        replacement = FixedThresholdClassifier(dummy, threshold=.5, response_method='predict_proba')
        grid = ({'estimator__leaf': [replacement]} if change == 'replace-target'
                else {'estimator__steps': [[('leaf', replacement)]]})
    inner = GridSearchCV(lower, grid, **options)
    outer = GridSearchCV(Pipeline([('model', dummy)]), {'model': [inner, dummy]}, cv=KFold(2),
                         n_jobs=2, scoring='accuracy', error_score=0.)
    if change == 'install-writer':
        with pytest.raises(ValueError, match='shared FrozenEstimator'):
            _fit_with_deadline(outer, X, y)
        assert not hasattr(outer, 'cv_results_')
    else:
        _fit_with_deadline(outer, X, y)
        for key in ('split0_test_score', 'split1_test_score', 'mean_test_score'):
            np.testing.assert_array_equal(outer.cv_results_[key], [1., .75])
        assert outer.best_index_ == 0
        np.testing.assert_array_equal(outer.predict(X), y)
    assert public.estimator is dummy


@pytest.mark.parametrize('change', ['search-clone', 'meta-estimator-clone', 'grid-deepcopy', 'choice-deepcopy'])
def test_future_search_clone_cannot_install_a_shared_setter(change):
    from sklearn.dummy import DummyClassifier
    from sklearn.model_selection import FixedThresholdClassifier
    from sklearn.tree import DecisionTreeClassifier

    y = np.tile([0, 0, 0, 1], 16)
    X = y[:, None]
    majority = DummyClassifier(strategy='most_frequent').fit(X, y)
    tree = DecisionTreeClassifier(max_depth=1, random_state=0).fit(X, y)
    public = FrozenEstimator(majority)
    options = dict(cv=KFold(2), scoring='accuracy', n_jobs=1, error_score='raise')

    class Independent(FrozenEstimator):
        def __sklearn_clone__(self):
            return type(self)(self.estimator)

    class SwitchSearch(GridSearchCV):
        def __init__(self, estimator, param_grid, phase=0):
            self.phase = phase
            super().__init__(estimator, param_grid, **options)

        def __sklearn_clone__(self):
            if self.phase == 0:
                return SwitchSearch(self.estimator, self.param_grid, phase=1)
            return GridSearchCV(Pipeline([('leaf', public)]), self.param_grid, **options)

    class ChangeGrid(dict):
        def __init__(self, writer, phase=0):
            super().__init__()
            self.writer, self.phase = writer, phase

        def __deepcopy__(self, memo):
            return ChangeGrid(self.writer, 1) if self.phase == 0 else self.writer

    class ChangeChoice(list):
        def __init__(self, phase=0):
            super().__init__([Independent(majority)])
            self.phase = phase

        def __deepcopy__(self, memo):
            return ChangeChoice(1) if self.phase == 0 else [public]

    branches = []
    for candidate in (majority, tree):
        writer = {'leaf__estimator': [FrozenEstimator(candidate)]}
        if change == 'grid-deepcopy':
            inner = GridSearchCV(Pipeline([('leaf', public)]), ChangeGrid(writer), **options)
        elif change == 'choice-deepcopy':
            inner = GridSearchCV(Pipeline([('leaf', public)]), dict(writer, leaf=ChangeChoice()), **options)
        else:
            inner = SwitchSearch(Pipeline([('leaf', Independent(majority))]), writer)
        if change == 'meta-estimator-clone':
            branches.append(FixedThresholdClassifier(inner, threshold=.5, response_method='predict_proba'))
        else:
            branches.append(GridSearchCV(inner, {}, **options))
    outer = GridSearchCV(Pipeline([('model', majority)]), {'model': branches},
                         cv=[(np.arange(32), np.arange(32, 64))], scoring='accuracy', error_score=0., n_jobs=2)
    with pytest.raises(ValueError, match='replace the whole pipeline step'):
        _fit_with_deadline(outer, X, y)
    assert public.estimator is majority and not hasattr(outer, 'cv_results_')


@pytest.mark.parametrize('grid_kind', ['numeric-array', 'object-array', 'ordered', 'defaultdict', 'distribution'])
def test_future_search_with_ordinary_scalar_grid_preserves_the_winner(grid_kind):
    from collections import OrderedDict, defaultdict

    from scipy.stats import randint
    from sklearn.dummy import DummyClassifier
    from sklearn.model_selection import RandomizedSearchCV
    from sklearn.tree import DecisionTreeClassifier

    y = np.tile([0, 0, 0, 1], 16)
    X = y[:, None]
    model = DecisionTreeClassifier(random_state=0)
    options = dict(n_jobs=1, cv=KFold(2), scoring='accuracy', error_score='raise')
    if grid_kind == 'distribution':
        lower = RandomizedSearchCV(model, {'max_depth': randint(1, 2)}, n_iter=1, random_state=0, **options)
    else:
        grid = {'numeric-array': {'max_depth': np.array([1])},
                'object-array': {'max_depth': np.array([1], dtype=object)},
                'ordered': OrderedDict(max_depth=[1]),
                'defaultdict': defaultdict(list, max_depth=[1])}[grid_kind]
        lower = GridSearchCV(model, grid, **options)
    middle = GridSearchCV(lower, {}, **options)
    dummy = DummyClassifier(strategy='most_frequent')
    outer = GridSearchCV(Pipeline([('model', dummy)]), {'model': [dummy, middle]},
                         n_jobs=2, cv=KFold(2), scoring='accuracy', error_score='raise')
    _fit_with_deadline(outer, X, y)
    np.testing.assert_array_equal(outer.cv_results_['mean_test_score'], [.75, 1.])
    assert outer.best_index_ == 1
    np.testing.assert_array_equal(outer.predict(X), y)


@pytest.mark.parametrize('kind', ['search', 'one-vs-rest', 'one-vs-one', 'custom-frozen', 'tag-slot',
                                  'tag-dataclass', 'tag-namespace', 'tag-list', 'tag-dict', 'tag-key',
                                  'tag-fitted-search', 'tag-fitted-slot', 'tag-masked', 'unfrozen-list',
                                  'unfitted-search'])
@pytest.mark.parametrize('scenario', ['private', 'writer-first', 'reader-first'])
def test_fitted_classifier_uses_its_constructor_to_split_pairwise_inputs(kind, scenario):
    from dataclasses import dataclass
    from operator import itemgetter
    from types import SimpleNamespace

    from sklearn.base import BaseEstimator, ClassifierMixin
    from sklearn.multiclass import OneVsOneClassifier, OneVsRestClassifier
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.preprocessing import FunctionTransformer
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.utils import get_tags

    class Independent(FrozenEstimator):
        def __sklearn_clone__(self):
            return type(self)(self.estimator)

    class Relay(FrozenEstimator):
        def __sklearn_clone__(self):
            return type(self)(self.estimator) if self is template else source

    class Tagged(FrozenEstimator):
        def __init__(self, estimator, input_model):
            super().__init__(estimator)
            self.input_model = input_model

        def __sklearn_tags__(self):
            tags = super().__sklearn_tags__()
            provider = self.input_model.model if kind in ('tag-dataclass', 'tag-namespace') else self.input_model
            tags.input_tags.pairwise = get_tags(provider).input_tags.pairwise
            return tags

    y = np.tile([0, 0, 0, 1], 4)
    X = np.zeros((16, 16))
    # Ordinary folds expose column 15; pairwise folds end at training column 7.
    X[:, -1], X[:, 7] = y, 1 - y
    predictor = Pipeline([('last', FunctionTransformer(itemgetter((slice(None), slice(-1, None))))),
                          ('tree', DecisionTreeClassifier(random_state=0))]).fit(X, y)
    source = FrozenEstimator(predictor) if kind in ('unfrozen-list', 'unfitted-search') else Independent(predictor)
    template = (Independent if scenario == 'private' else Relay)(predictor)
    if kind == 'search':
        inner = GridSearchCV(Pipeline([('leaf', source)]), {}, cv=2, n_jobs=1, scoring='accuracy').fit(X, y)
        assert inner.best_estimator_.named_steps['leaf'] is not source
    elif kind == 'unfitted-search':
        inner = GridSearchCV(Pipeline([('leaf', source)]), {'leaf': [FrozenEstimator(predictor)]},
                             cv=2, n_jobs=1, scoring='accuracy', error_score='raise')
    elif kind == 'custom-frozen':
        inner = Tagged(predictor, source)
    elif kind == 'tag-slot':
        class SlotTagged(Tagged):
            __slots__ = ('input_model',)

        inner = SlotTagged(predictor, source)
    elif kind == 'tag-fitted-slot':
        class FittedSlots(FrozenEstimator):
            __slots__ = ('input_model_', 'unset_')

        class FittedSlotTagged(FittedSlots):
            def __sklearn_tags__(self):
                tags = super().__sklearn_tags__()
                tags.input_tags.pairwise = get_tags(self.input_model_).input_tags.pairwise
                return tags

        inner = FittedSlotTagged(predictor)
        inner.input_model_ = source
        assert 'input_model_' not in vars(inner)
    elif kind in ('tag-dataclass', 'tag-namespace'):
        @dataclass(slots=True)
        class TagModel:
            model: object

        record = TagModel(model=source) if kind == 'tag-dataclass' else SimpleNamespace(model=source)
        inner = Tagged(predictor, record)
    elif kind in ('tag-list', 'tag-dict', 'tag-key', 'tag-fitted-search', 'tag-masked', 'unfrozen-list'):
        class TaggedMembers(ClassifierMixin, BaseEstimator):
            def __init__(self, members):
                self.members = members

            def fit(self, X, y):
                self.classes_ = self._predictor().classes_
                return self

            def _predictor(self):
                return next(iter(self.members.values())) if kind == 'tag-key' else self.members[0]

            def predict(self, X):
                return self._predictor().predict(X)

            def __sklearn_tags__(self):
                tags = super().__sklearn_tags__()
                provider = next(iter(self.members)) if kind == 'tag-key' else self.members[1]
                if kind == 'tag-fitted-search':
                    provider = provider.best_estimator_
                tags.input_tags.pairwise = get_tags(provider).input_tags.pairwise
                return tags

        if kind == 'tag-fitted-search':
            search = GridSearchCV(Pipeline([('leaf', source)]), {}, cv=2, scoring='accuracy').fit(X, y)
            assert search.best_estimator_.named_steps['leaf'] is not source
            members = [predictor, search]
            source = search.best_estimator_.named_steps['leaf']
        elif kind == 'tag-masked':
            members = np.ma.array(np.empty(2, dtype=object), mask=False)
            members[0], members[1] = predictor, source
        elif kind == 'unfrozen-list':
            members = [FrozenEstimator(predictor), source]
        else:
            members = {'tag-list': [predictor, source], 'tag-dict': {0: predictor, 1: source},
                       'tag-key': {source: predictor}}[kind]
        inner = TaggedMembers(members).fit(X, y)
    else:
        cls = OneVsRestClassifier if kind == 'one-vs-rest' else OneVsOneClassifier
        inner = cls(source).fit(X, y)
        assert all(member is not source for member in inner.estimators_)
    if kind != 'unfitted-search':
        assert inner.score(X, y) == 1
    assert not get_tags(inner).input_tags.pairwise
    kernel = KNeighborsClassifier(metric='precomputed', n_neighbors=1).fit(np.eye(8), np.zeros(8, dtype=int))
    replacement = FrozenEstimator(kernel)
    reader = (inner if kind in ('unfrozen-list', 'unfitted-search') or isinstance(inner, FrozenEstimator)
              else FrozenEstimator(inner))
    read, write = {'leaf': [reader]}, {'leaf__estimator': [replacement]}
    rows = [read, write] if scenario == 'reader-first' else [write, read]
    outer = GridSearchCV(Pipeline([('leaf', template)]), rows, cv=[(np.arange(8), np.arange(8, 16))],
                         n_jobs=2, pre_dispatch=1, scoring='accuracy', error_score='raise', refit=False)
    if scenario == 'private':
        _fit_with_deadline(outer, X, y)
        np.testing.assert_array_equal(outer.cv_results_['mean_test_score'], [.75, 1.])
        assert outer.best_index_ == 1
    else:
        with pytest.raises(ValueError, match='shared FrozenEstimator'):
            _fit_with_deadline(outer, X, y)
        assert not hasattr(outer, 'cv_results_')
    assert source.estimator is predictor
    assert not get_tags(inner).input_tags.pairwise




@pytest.mark.parametrize('layout', ['transform', 'fitted-transform', 'routed-holder'])
@pytest.mark.parametrize('scenario', ['reader-first', 'writer-first', 'private'])
def test_predictor_read_from_keyword_arguments(layout, scenario):
    from sklearn.base import BaseEstimator, ClassifierMixin
    from sklearn.dummy import DummyClassifier
    from sklearn.preprocessing import FunctionTransformer
    from sklearn.tree import DecisionTreeClassifier

    y = np.tile([0, 0, 0, 1], 4)
    X = y[:, None]
    predictor = DecisionTreeClassifier(random_state=0).fit(X, 1 - y)
    source = FrozenEstimator(predictor)
    replacement = FrozenEstimator(DummyClassifier(strategy='constant', constant=0).fit(X, y))

    class Writer(FrozenEstimator):
        def __sklearn_clone__(self):
            return source

    if layout == 'routed-holder':
        class Classifier(ClassifierMixin, BaseEstimator):
            def __init__(self, holder):
                self.holder = holder

            def fit(self, X, y):
                self.classes_ = self.holder.kw_args['model'].classes_
                return self

            def predict(self, X):
                return 1 - self.holder.kw_args['model'].predict(X)

        holder = FunctionTransformer(kw_args={'model': FrozenEstimator(predictor)})
        reader = GridSearchCV(Classifier(holder), {'holder__kw_args': [{'model': source}]},
                              cv=2, n_jobs=1, scoring='accuracy', error_score='raise')
    else:
        def invert(X, *, model):
            return (1 - model.predict(X)).reshape(-1, 1)

        transform = FunctionTransformer(invert, kw_args={'model': source})
        classify = FrozenEstimator(DecisionTreeClassifier(random_state=0).fit(X, y))
        reader = Pipeline([('transform', transform), ('classify', classify)])
        if layout == 'fitted-transform':
            reader = FrozenEstimator(reader.fit(X, y))
    read = {'outer': [reader]}
    candidate = (_FoldPrivateFrozen if scenario == 'private' else Writer)(predictor)
    write = {'outer': [candidate], 'outer__estimator': [replacement]}
    rows = [write, read] if scenario == 'writer-first' else [read, write]
    outer = GridSearchCV(Pipeline([('outer', DummyClassifier())]), rows, cv=[(np.arange(8), np.arange(8, 16))],
                         n_jobs=2, pre_dispatch=1, scoring='accuracy', error_score='raise', refit=False)
    if scenario == 'private':
        _fit_with_deadline(outer, X, y)
        np.testing.assert_array_equal(outer.cv_results_['split0_test_score'], [1., .75])
        assert outer.best_index_ == 0
    else:
        with pytest.raises(ValueError, match='shared FrozenEstimator'):
            _fit_with_deadline(outer, X, y)
        assert not hasattr(outer, 'cv_results_')
    assert source.estimator is candidate.estimator is predictor
    assert all('_parent_callback_ctx' not in vars(model) for model in (source, candidate, replacement))


@pytest.mark.parametrize('method', ['fit', 'kneighbors', '__call__'])
@pytest.mark.parametrize('scenario', ['reader-first', 'writer-first', 'private'])
def test_indirect_method_reads_shared_frozen_predictor(method, scenario, recwarn):
    from sklearn.dummy import DummyClassifier
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.preprocessing import FunctionTransformer
    from sklearn.tree import DecisionTreeClassifier

    class ReferenceCheck(FrozenEstimator):
        def __init__(self, estimator, members):
            super().__init__(estimator)
            self.members = members

        def fit(self, X, y):
            self.reference_agrees_ = np.array_equal(self.members[0].predict(X), y)
            return self

    class TeacherNeighbors(KNeighborsClassifier):
        def __init__(self, members):
            super().__init__(n_neighbors=1, algorithm='kd_tree')
            self.members = members

        def kneighbors(self, X=None, n_neighbors=None, return_distance=True):
            if X is not None:
                X = self.members[0].predict(X).reshape(-1, 1)
            return super().kneighbors(X, n_neighbors, return_distance)

    class TeacherFeatures(FunctionTransformer):
        def __init__(self, members):
            super().__init__()
            self.members = members

        def __call__(self, X):
            return self.members[0].predict(X).reshape(-1, 1)

    def score(outer, X, y):
        leaf = outer.named_steps['outer']
        if isinstance(leaf, ReferenceCheck):
            return float(leaf.reference_agrees_)
        return np.mean(outer.predict(X) == y)

    y = np.tile([0, 0, 0, 1], 4)
    X = y.reshape(-1, 1)
    predictor = DecisionTreeClassifier(random_state=0).fit(X, y)
    source = FrozenEstimator(predictor)
    replacement = FrozenEstimator(DummyClassifier(strategy='constant', constant=0).fit(X, y))

    class Writer(FrozenEstimator):
        def __sklearn_clone__(self):
            return source

    if method == 'fit':
        reader = ReferenceCheck(predictor, [source])
    elif method == 'kneighbors':
        reader = FrozenEstimator(TeacherNeighbors([source]).fit([[0], [1]], [0, 1]))
    else:
        reader = Pipeline([('teacher', FunctionTransformer(TeacherFeatures([source]))),
                           ('tree', DecisionTreeClassifier(random_state=0))])
    read = {'outer': [reader]}
    candidate = (_FoldPrivateFrozen if scenario == 'private' else Writer)(predictor)
    write = {'outer': [candidate], 'outer__estimator': [replacement]}
    rows = [write, read] if scenario == 'writer-first' else [{'outer': [DummyClassifier()]}, read, write]
    outer = GridSearchCV(Pipeline([('outer', DummyClassifier())]), rows, cv=[(np.arange(8), np.arange(8, 16))],
                         n_jobs=2, pre_dispatch=1, scoring=score, refit=False, error_score='raise')
    if scenario == 'private':
        _fit_with_deadline(outer, X, y)
        for key in ('split0_test_score', 'mean_test_score'):
            np.testing.assert_array_equal(outer.cv_results_[key], [.75, 1., .75])
        assert outer.best_index_ == 1
    else:
        with pytest.raises(ValueError, match='shared FrozenEstimator'):
            _fit_with_deadline(outer, X, y)
        assert not hasattr(outer, 'cv_results_')
    assert source.estimator is candidate.estimator is predictor
    assert all('_parent_callback_ctx' not in vars(model) for model in (reader, source, candidate, replacement))
    assert not recwarn.list


@pytest.mark.parametrize('form', ['bound', 'make-scorer', 'unselected'])
@pytest.mark.parametrize('scenario', ['reader-first', 'writer-first', 'private'])
def test_fitted_search_reads_the_scorer_selected_for_refit(form, scenario):
    from sklearn.dummy import DummyClassifier
    from sklearn.metrics import make_scorer
    from sklearn.tree import DecisionTreeClassifier

    y = np.tile([0, 0, 0, 1], 4)
    X = y[:, None]
    predictor = DecisionTreeClassifier(random_state=0).fit(X, y)
    source = FrozenEstimator(predictor)
    replacement = FrozenEstimator(DummyClassifier(strategy='constant', constant=0).fit(X, y))

    class Writer(FrozenEstimator):
        def __sklearn_clone__(self):
            return source

    class Evaluator:
        def __init__(self, model):
            self.model = model

        def score(self, estimator, X, y):
            return self.model.score(X, y)

    def metric(y_true, y_pred, *, model):
        return model.score(y_true[:, None], y_true)

    reference = make_scorer(metric, model=source) if form == 'make-scorer' else Evaluator(source).score
    scores = {'reference': reference, 'independent': Evaluator(FrozenEstimator(predictor)).score}
    refit = 'independent' if form == 'unselected' else 'reference'
    reader = FrozenEstimator(GridSearchCV(DummyClassifier(), {}, scoring=scores, refit=refit, cv=2).fit(X, y))
    read = {'outer': [reader]}
    candidate = (_FoldPrivateFrozen if scenario == 'private' else Writer)(predictor)
    write = {'outer': [candidate], 'outer__estimator': [replacement]}
    rows = [write, read] if scenario == 'writer-first' else [read, write]
    outer = GridSearchCV(Pipeline([('outer', DummyClassifier())]), rows, cv=[(np.arange(8), np.arange(8, 16))],
                         n_jobs=2, pre_dispatch=1, refit=False, error_score='raise')
    if scenario == 'private':
        _fit_with_deadline(outer, X, y)
        np.testing.assert_array_equal(outer.cv_results_['split0_test_score'], [1., .75])
        assert outer.best_index_ == 0
    else:
        with pytest.raises(ValueError, match='shared FrozenEstimator'):
            _fit_with_deadline(outer, X, y)
        assert not hasattr(outer, 'cv_results_')
    assert source.estimator is candidate.estimator is predictor


def test_threaded_search_keeps_the_predictor_in_a_fitted_gp_kernel():
    from functools import partial

    from sklearn.dummy import DummyRegressor
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import PairwiseKernel
    from sklearn.tree import DecisionTreeClassifier

    class Independent(FrozenEstimator):
        def __sklearn_clone__(self):
            return type(self)(self.estimator)

    class BoundKernel(partial):
        pass

    def kernel(left, right, *, model, **kwargs):
        return float(model.predict(left[None, :])[0] == model.predict(right[None, :])[0])

    y = np.tile([0., 1.], 8)
    X = y[:, None]
    predictor = Independent(DecisionTreeClassifier(random_state=0).fit(X, y))
    kernel = PairwiseKernel(metric=BoundKernel(kernel, model=predictor))
    fitted = GaussianProcessRegressor(kernel=kernel, optimizer=None).fit(X, y)
    actual = fitted.kernel_.metric.keywords['model']
    model = FrozenEstimator(fitted)
    search = GridSearchCV(Pipeline([('regressor', model)]),
                          {'regressor': [model, DummyRegressor()]}, cv=KFold(2), n_jobs=2,
                          scoring='neg_mean_squared_error', error_score='raise')
    _fit_with_deadline(search, X, y)
    assert search.best_index_ == 0
    assert actual is not predictor and fitted.kernel_.metric.keywords['model'] is actual
    np.testing.assert_allclose(search.predict(X), y, atol=1e-8)


@pytest.mark.parametrize('view', ['keys', 'values', 'items'])
def test_threaded_read_only_search_does_not_hash_unused_mapping_keys(view):
    from collections import OrderedDict
    from sklearn.preprocessing import FunctionTransformer
    from sklearn.tree import DecisionTreeClassifier

    class Key:
        def __hash__(self):
            assert not self.sealed, 'unexpected mapping lookup during fit'
            return 1

    key = Key()
    key.sealed = False
    fallback = getattr(OrderedDict([(key, 0)]), view)()
    key.sealed = True

    def transform(X, fallback=fallback):
        return X if len(fallback) == 1 else X[:, :1]

    X = np.tile([0., 1.], 8)[:, None]
    y = X[:, 0]
    scaler = FrozenEstimator(StandardScaler().fit(X))
    model = Pipeline([('scale', scaler), ('select', FunctionTransformer(transform)),
                      ('tree', DecisionTreeClassifier(random_state=0))])
    search = GridSearchCV(model, {'tree__max_depth': [1, 2]}, cv=2, n_jobs=2,
                          pre_dispatch=1, scoring='accuracy', error_score='raise')
    _fit_with_deadline(search, X, y)
    np.testing.assert_array_equal(search.cv_results_['mean_test_score'], [1., 1.])
    np.testing.assert_array_equal(search.predict(X), y)
    assert search.best_estimator_.named_steps['scale'] is scaler


def test_exception_from_a_late_threaded_fold_reaches_the_search_caller(monkeypatch):
    from dwd import _threaded_pipeline

    original = _threaded_pipeline._check_parameters
    calls = []

    def check(*args, **kwargs):
        if calls:
            raise RuntimeError('late fold inspection')
        calls.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(_threaded_pipeline, '_check_parameters', check)
    y = np.tile([0, 1], 8)
    X = y[:, None]
    model = Pipeline([('classifier', FrozenEstimator(KernMD().fit(X, y)))])
    search = GridSearchCV(model, {}, cv=2, n_jobs=2, pre_dispatch=1, scoring='accuracy')
    with pytest.raises(RuntimeError, match='late fold inspection'):
        _fit_with_deadline(search, X, y)
    assert not hasattr(search, 'cv_results_')


@pytest.mark.parametrize('storage', ['chain-map', 'object-series', 'list-subclass', 'inherited-fit', 'stock-callable'])
@pytest.mark.parametrize('nested', [False, True])
@pytest.mark.parametrize('shared_write', [False, True], ids=['whole-step', 'shared-write'])
def test_native_inner_search_reached_through_declared_storage(storage, nested, shared_write):
    from collections import ChainMap
    from sklearn.dummy import DummyClassifier
    from sklearn.preprocessing import FunctionTransformer
    from sklearn.tree import DecisionTreeClassifier

    class Members(list):
        def __init__(self, member):
            super().__init__()
            self._member = member

        def __getitem__(self, index):
            return self._member

    class FitMember(FunctionTransformer):
        def fit(self, X, y=None):
            self.kw_args['member'].fit(X, y)
            return self

    y = np.tile([0, 0, 0, 1], 12)
    X = y[:, None]
    predictor = DecisionTreeClassifier(max_depth=1, random_state=0).fit(X, y)
    frozen = FrozenEstimator(predictor)
    other = FrozenEstimator(DummyClassifier(strategy='most_frequent').fit(X, y))
    key = 'leaf__estimator' if shared_write else 'leaf'
    opts = dict(cv=2, n_jobs=1, error_score='raise', scoring='accuracy')
    inner = GridSearchCV(Pipeline([('leaf', frozen)]), {key: [other]}, **opts)
    if storage == 'inherited-fit':
        model = FitMember(kw_args={'member': inner})
    elif storage == 'stock-callable':
        def fit_member(X, member):
            member.fit(X, X[:, 0])
            return X

        model = Pipeline([('transform', FunctionTransformer(fit_member, kw_args={'member': inner})),
                          ('tree', DecisionTreeClassifier(max_depth=1, random_state=0))])
    else:
        model = _declared_composition(inner, custom_fit=True)
        member = ('member', inner)
        if storage == 'object-series':
            pd = pytest.importorskip('pandas')
            model.estimators = pd.Series([member], dtype=object)
        elif storage == 'list-subclass':
            model.estimators = Members(member)
        else:
            model.estimators = ChainMap({0: member})

    # The fit-only consumer is deliberately scored without invoking transform.
    scoring = (lambda model, X, y: 1.) if storage == 'inherited-fit' else 'accuracy'
    if nested:
        model = GridSearchCV(model, {}, **dict(opts, scoring=scoring))
    outer = GridSearchCV(Pipeline([('model', model)]), {}, scoring=scoring, cv=2, n_jobs=2, error_score=0.)
    if shared_write:
        with pytest.raises(ValueError, match='n_jobs=1'):
            _fit_with_deadline(outer, X, y)
        assert not hasattr(outer, 'cv_results_')
    else:
        _fit_with_deadline(outer, X, y)
        assert outer.best_score_ == (1. if storage in ('inherited-fit', 'stock-callable') else .75)
    assert frozen.estimator is predictor


@pytest.mark.parametrize('nested', [False, True])
@pytest.mark.parametrize('family', ['svc', 'transformer'])
def test_callable_parameter_grid_preserves_scores_and_fitted_function(family, nested):
    from collections import OrderedDict
    from sklearn.metrics.pairwise import linear_kernel, rbf_kernel
    from sklearn.preprocessing import FunctionTransformer
    from sklearn.svm import SVC
    from sklearn.tree import DecisionTreeClassifier

    def doubled(X):
        return 2 * X

    y = np.tile([0, 1], 16)
    X = y[:, None].astype(float)
    if family == 'svc':
        model, field, choices = SVC(), 'kernel', [linear_kernel, rbf_kernel]
    else:
        model = Pipeline([('transform', FunctionTransformer()), ('tree', DecisionTreeClassifier(random_state=1))])
        field, choices = 'transform__func', [np.sqrt, np.log1p, doubled]
    grid = OrderedDict([(field, choices)])
    opts = dict(cv=2, scoring='accuracy', error_score='raise')
    if nested:
        model = GridSearchCV(model, grid, n_jobs=1, **opts)
        grid = {}
    outer = GridSearchCV(model, grid, n_jobs=2, **opts)
    _fit_with_deadline(outer, X, y)
    fitted = outer.best_estimator_ if nested else outer
    np.testing.assert_array_equal(fitted.cv_results_['mean_test_score'], np.ones(len(choices)))
    assert fitted.best_estimator_.get_params()[field] is choices[0]
    np.testing.assert_array_equal(outer.predict(X), y)


@pytest.mark.parametrize('placement', ['row', 'constructor', 'pool'])
@pytest.mark.parametrize('hook', ['clone', 'copy-dispatch'])
def test_nested_callable_copy_with_an_application_override_is_unverified(monkeypatch, placement, hook):
    import copy
    from sklearn.preprocessing import FunctionTransformer
    from sklearn.tree import DecisionTreeClassifier

    def identity(X):
        return X

    if hook == 'clone':
        identity.__sklearn_clone__ = lambda: identity
        chosen = identity
    else:
        monkeypatch.setitem(copy.dispatch_table, np.ufunc, lambda value: value.__name__)
        chosen = np.sqrt
    transform = FunctionTransformer(func=chosen if placement == 'constructor' else None)
    if placement == 'pool':
        transform = FunctionTransformer(lambda X, pool: pool[0](X), kw_args={'pool': [chosen]})
    model = Pipeline([('change', transform), ('tree', DecisionTreeClassifier(random_state=1))])
    grid = {'change__func': [chosen]} if placement == 'row' else {}
    inner = GridSearchCV(model, grid, cv=2, n_jobs=1, scoring='accuracy', error_score='raise')
    outer = GridSearchCV(inner, {}, cv=2, n_jobs=2, scoring='accuracy', error_score=0.)
    y = np.tile([0, 1], 12)
    with pytest.raises(ValueError, match='n_jobs=1'):
        _fit_with_deadline(outer, y[:, None], y)
    assert not hasattr(outer, 'cv_results_')


@pytest.mark.parametrize('stored', ['default', 'closure', 'attribute'])
@pytest.mark.parametrize('disable', [False, True], ids=['choose-writer', 'disable-writer'])
def test_chosen_function_preserves_ownership_of_its_stored_search(stored, disable):
    from sklearn.dummy import DummyClassifier
    from sklearn.preprocessing import FunctionTransformer
    from sklearn.tree import DecisionTreeClassifier

    y = np.tile([0, 1], 12)
    X = y[:, None]
    predictor = DecisionTreeClassifier(random_state=1).fit(X, y)
    frozen = FrozenEstimator(predictor)
    other = FrozenEstimator(DummyClassifier().fit(X, y))
    writer = GridSearchCV(Pipeline([('leaf', frozen)]), {'leaf__estimator': [other]}, cv=2, n_jobs=1)
    if stored == 'default':
        def chosen(X, *, model=writer):
            model.fit(X, X[:, 0])
            return X
    elif stored == 'closure':
        def chosen(X):
            writer.fit(X, X[:, 0])
            return X
    else:
        def chosen(X):
            chosen.model.fit(X, X[:, 0])
            return X
        chosen.model = writer
    transform = FunctionTransformer(chosen if disable else None)
    model = Pipeline([('change', transform), ('tree', DecisionTreeClassifier(random_state=1))])
    inner = GridSearchCV(model, {'change__func': [None if disable else chosen]}, cv=2, n_jobs=1, error_score='raise')
    outer = GridSearchCV(inner, {}, cv=2, n_jobs=2, scoring='accuracy', error_score=0.)
    if disable:
        _fit_with_deadline(outer, X, y)
        assert outer.best_score_ == 1.
        np.testing.assert_array_equal(outer.predict(X), y)
    else:
        with pytest.raises(ValueError, match='shared FrozenEstimator'):
            _fit_with_deadline(outer, X, y)
        assert not hasattr(outer, 'cv_results_')
    assert frozen.estimator is predictor


@pytest.mark.parametrize('shared_write', [False, True], ids=['whole-step', 'shared-write'])
@pytest.mark.parametrize('selected', [False, True], ids=['live-function', 'nested-choice'])
def test_numpy_frompyfunc_keeps_the_search_stored_in_its_python_function(shared_write, selected):
    from sklearn.dummy import DummyClassifier
    from sklearn.preprocessing import FunctionTransformer
    from sklearn.tree import DecisionTreeClassifier

    y = np.tile([0, 0, 0, 1], 12)
    X = y[:, None]
    predictor = DecisionTreeClassifier(random_state=1).fit(X, y)
    frozen = FrozenEstimator(predictor)
    other = FrozenEstimator(DummyClassifier().fit(X, y))
    key = 'leaf__estimator' if shared_write else 'leaf'
    inner = GridSearchCV(Pipeline([('leaf', frozen)]), {key: [other]}, cv=2, n_jobs=1)
    calls = []

    def element(x, member=inner):
        if not calls:
            calls.append(True)
            member.fit(X, y)
        return x

    ufunc = np.frompyfunc(element, 1, 1)
    model = Pipeline([('change', FunctionTransformer(None if selected else ufunc)),
                      ('tree', DecisionTreeClassifier(random_state=1))])
    if selected:
        model = GridSearchCV(model, {'change__func': [ufunc]}, cv=2, n_jobs=1, error_score='raise')
    outer = GridSearchCV(model, {}, cv=2, n_jobs=2, pre_dispatch=1, refit=False, scoring='accuracy', error_score='raise')
    if shared_write:
        with pytest.raises(ValueError, match='shared FrozenEstimator'):
            _fit_with_deadline(outer, X, y)
        assert not calls and not hasattr(outer, 'cv_results_')
    else:
        _fit_with_deadline(outer, X, y)
        assert calls and outer.best_score_ == 1.
    assert frozen.estimator is predictor


@pytest.mark.parametrize('source', ['expit', 'erf', 'log_expit', 'frompyfunc'])
@pytest.mark.parametrize('selected', [False, True], ids=['constructor', 'grid'])
def test_nested_ufunc_preserves_its_native_copy_identity(source, selected):
    from scipy import special
    from sklearn.preprocessing import FunctionTransformer
    from sklearn.tree import DecisionTreeClassifier

    function = np.frompyfunc(lambda x: x + 1, 1, 1) if source == 'frompyfunc' else getattr(special, source)
    y = np.tile([0, 1], 16)
    X = y[:, None]
    model = Pipeline([('change', FunctionTransformer(None if selected else function)),
                      ('tree', DecisionTreeClassifier(random_state=1))])
    choices = {'change__func': [function]} if selected else {}
    inner = GridSearchCV(model, choices, cv=2, n_jobs=1, scoring='accuracy', error_score='raise')
    outer = GridSearchCV(inner, {}, cv=2, n_jobs=2, scoring='accuracy', error_score='raise')
    _fit_with_deadline(outer, X, y)
    assert outer.best_score_ == 1. and outer.best_estimator_.best_estimator_.named_steps['change'].func is function
    np.testing.assert_array_equal(outer.predict(X), y)


@pytest.mark.parametrize('nested', [False, True], ids=['direct', 'nested'])
@pytest.mark.parametrize('storage,write', [
    ('conditional', False), ('conditional', True), ('explicit', False), ('explicit', True), ('unrelated-method', False),
])
def test_conditional_parameter_getter_and_explicit_callable_ownership(storage, write, nested):
    from sklearn.base import BaseEstimator, clone
    from sklearn.dummy import DummyClassifier
    from sklearn.preprocessing import FunctionTransformer
    from sklearn.tree import DecisionTreeClassifier

    y = np.tile([0, 0, 0, 1], 8)
    X = y[:, None]
    predictor = DecisionTreeClassifier(random_state=1).fit(X, y)
    baseline = DummyClassifier(strategy='most_frequent').fit(X, y)
    public = FrozenEstimator(predictor)
    options = dict(cv=KFold(2), scoring='accuracy', error_score='raise')
    lower = GridSearchCV(Pipeline([('leaf', public)]), {'leaf__estimator': [FrozenEstimator(baseline)]},
                         n_jobs=1, **options)

    def read(X, y):
        return X

    def configure(X, y):
        lower.fit(X, y)
        return X

    class Explicit(BaseEstimator):
        def __init__(self, func):
            self.func = func

        def fit(self, X, y):
            self.func(X, y)
            return self

        def transform(self, X):
            return X

        def __sklearn_tags__(self):
            return FunctionTransformer().__sklearn_tags__()

    class Conditional(Explicit):
        def __init__(self, func, write=False):
            self.write = write

        def get_params(self, deep=True):
            return {'func': configure if self.write else read, 'write': self.write}

        def fit(self, X, y):
            self.get_params(deep=False)['func'](X, y)
            return self

    class UnrelatedMethod(Explicit):
        def unused(self, X, y):
            return configure(X, y)

    selected = configure if write else read
    if storage == 'conditional':
        transformer = Conditional(selected, write)
    else:
        transformer = (Explicit if storage == 'explicit' else UnrelatedMethod)(selected)
    assert clone(transformer).get_params(deep=False)['func'] is selected
    model = Pipeline([('features', transformer), ('classifier', public)])
    if nested:
        model = GridSearchCV(model, {}, n_jobs=1, **options)
    outer = GridSearchCV(Pipeline([('model', baseline)]), {'model': [baseline, model]},
                         n_jobs=2, pre_dispatch=1, **options)
    if storage == 'conditional' or write:
        message = 'could set estimator= on a shared FrozenEstimator' if storage == 'conditional' else 'shared FrozenEstimator'
        with pytest.raises(ValueError, match=message):
            _fit_with_deadline(outer, X, y)
        assert not hasattr(outer, 'cv_results_')
    else:
        _fit_with_deadline(outer, X, y)
        for field in ('split0_test_score', 'split1_test_score', 'mean_test_score'):
            np.testing.assert_array_equal(outer.cv_results_[field], [.75, 1.])
        assert outer.best_index_ == 1
        np.testing.assert_array_equal(outer.predict(X), y)
    assert public.estimator is predictor
    assert not hasattr(lower, 'cv_results_')

def _transfer_search(getter, layout, mode, jobs, registered):
    from typing import Protocol as TypingProtocol
    from weakref import ref
    from sklearn.base import BaseEstimator
    from sklearn.dummy import DummyClassifier
    from sklearn.preprocessing import FunctionTransformer
    from sklearn.tree import DecisionTreeClassifier

    y = np.tile([0, 0, 0, 1], 8)
    X = y[:, None]
    good = DecisionTreeClassifier(random_state=12).fit(X, y)
    prior = DummyClassifier(strategy='most_frequent').fit(X, y)
    public = FrozenEstimator(good)
    options = dict(cv=KFold(2), scoring='accuracy', error_score='raise')
    writer = mode in ('write', 'replace-step', 'replace-function', 'replace-kwargs', 'drop-alias-writer')
    inner = GridSearchCV(Pipeline([('leaf', public)]),
                         {'leaf__estimator' if writer else 'leaf': [FrozenEstimator(prior)]}, n_jobs=1, **options)
    class GetterCalls(list):
        pass

    class Lifetime:
        pass

    reads = GetterCalls()
    reads.tokens = []

    def configure(X, y):
        inner.fit(X, y)

    def read(X, y):
        return X

    selected = read if mode == 'read' else configure

    class Reader:
        def read(self):
            return {'func': selected}

    delegate = Reader()

    def parameters_for(receiver):
        return receiver.read()

    class Transform(BaseEstimator):
        def __init__(self, func):
            pass

        def fit(self, X, y):
            self.get_params(deep=False)['func'](X, y)
            return self

        def transform(self, X):
            return X

        def __sklearn_tags__(self):
            return FunctionTransformer().__sklearn_tags__()

    class Indirect(Transform):
        def get_params(self, deep=True):
            reads.append(deep)
            return parameters_for(delegate)

    class Constructor(Transform):
        def get_params(self, deep=True):
            reads.append(deep)
            class Choice:
                def __init__(instance):
                    instance.params = delegate.read()
            return Choice().params

    class Protocol:
        __slots__ = ('_parent_callback_ctx', 'token')

        def __init__(self, func):
            self.token = Lifetime()
            reads.tokens.append(ref(self.token))

        fit = Transform.fit
        transform = Transform.transform
        get_params = Constructor.get_params
        __sklearn_tags__ = Transform.__sklearn_tags__

    class Transparent(Constructor):
        def __getattribute__(self, name):
            return object.__getattribute__(self, name)

    class ClassProperty(Constructor):
        @property
        def __class__(self):
            return type(self)

    class CloneProperty(Constructor):
        @property
        def __sklearn_clone__(self):
            reads.append('selected native clone')
            return super().__sklearn_clone__

    class InstanceClone(Constructor):
        def __init__(self, func):
            self.__sklearn_clone__ = super().__sklearn_clone__

    class Dynamic(Protocol):
        __slots__ = ()

        def __getattr__(self, name):
            if name == '__sklearn_clone__':
                reads.append('looked up clone')
            raise AttributeError(name)

    class CustomHook(Protocol):
        __slots__ = ()

        def __getattr__(self, name):
            if name == '__sklearn_clone__':
                reads.append('selected custom clone')
                return self.create
            raise AttributeError(name)

        def create(self):
            reads.append('called custom clone')
            return type(self)(selected)

    class Fittable(TypingProtocol):
        def fit(self, X, y): ...

    class Typed(Protocol, Fittable):
        pass

    class TypedCustomHook(CustomHook, Fittable):
        pass

    class CustomProperty(CustomHook):
        @property
        def __sklearn_clone__(self):
            reads.append('selected custom clone')
            return self.create

    class Alias(Transform):
        def __init__(self, func, audit=None):
            self.audit = audit

        def get_params(self, deep=True):
            return {'func': parameters_for(delegate)['func'], 'audit': self.audit}

    class ForwardAlias(Alias):
        def get_params(self, deep=True):
            return super().get_params(deep=deep)

    class ForwardSlot(Transform):
        __slots__ = ('func',)

        def __init__(self, func):
            self.func = func

        def get_params(self, deep=True):
            return super().get_params(deep=deep)

        def fit(self, X, y):
            self.func(X, y)
            return self

    class Projection:
        def __init__(self, func):
            self.func = func

        def get_params(self, deep=True):
            return {'func': self.func}

        set_params = BaseEstimator.set_params
        fit = Transform.fit
        transform = Transform.transform
        __sklearn_tags__ = Transform.__sklearn_tags__

    class MultiProjection(Projection):
        def __init__(self, func, tag=0):
            self.func, self.tag = func, tag

        def get_params(self, deep=True):
            return {'func': self.func, 'tag': self.tag}

    class ClosedProjection(Projection):
        def get_params(self, deep=True):
            return {'func': selected}

    class TypedProjection(Projection, Fittable):
        pass

    class TypedForwardSlot(ForwardSlot, Fittable):
        pass

    class TypedClosedProjection(ClosedProjection, Fittable):
        pass

    class TypedForwardAlias(ForwardAlias, Fittable):
        pass

    class MapValues:
        def __init__(self, func):
            pass

        def get_params(self, deep=True):
            return {'func': selected}

        def __call__(self, X):
            self.get_params(deep=False)['func'](X, X[:, 0])
            return X

    class InertArgument:
        __init__ = MapValues.__init__
        get_params = MapValues.get_params

    def identity(X, *, unused=None):
        return X

    def ignore(X, *, map_values):
        return X

    def invoke(X, *, map_values):
        return map_values(X)

    def conditional(X, *, map_values):
        return map_values(X) if X.shape[1] > 1 else X

    def ignore_kwargs(X, **kwargs):
        return X

    def forward_kwargs(X, **kwargs):
        return invoke(X, **kwargs)

    consumers = {'ignored-callable': ignore, 'invoked-callable': invoke, 'conditional-callable': conditional,
                 'ignored-kwargs': ignore_kwargs, 'forwarded-kwargs': forward_kwargs,
                 'ignored-inverse': ignore, 'invoked-inverse': invoke}

    class Property(Transform):
        def __init__(self, func, tag=0):
            self.func = func
            self.tag = tag

        @property
        def func(self):
            return self._func

        @func.setter
        def func(self, value):
            self._func = value

    transformer = {'helper': Indirect, 'constructor': Constructor, 'property': Property,
                   'protocol': Protocol, 'dynamic': Dynamic, 'transparent': Transparent, 'alias': Alias,
                   'forward-slot': ForwardSlot, 'forward-alias': ForwardAlias,
                   'projection': Projection, 'multi-projection': MultiProjection, 'closed-projection': ClosedProjection,
                   'typed-projection': TypedProjection, 'typed-forward-slot': TypedForwardSlot,
                   'typed-closed-projection': TypedClosedProjection, 'typed-forward-alias': TypedForwardAlias,
                   'mapping-callable': MapValues, 'unused-argument': InertArgument,
                   **dict.fromkeys(consumers, MapValues),
                   'class-property': ClassProperty, 'clone-property': CloneProperty, 'instance-hook': InstanceClone,
                   'custom-property': CustomProperty,
                   'custom-hook': CustomHook, 'typing-protocol': Typed, 'typed-hook': TypedCustomHook}[getter](selected)
    if getter == 'mapping-callable':
        transformer = FunctionTransformer(func=transformer)
    elif getter == 'unused-argument':
        transformer = FunctionTransformer(func=identity, kw_args={'unused': transformer})
    elif getter in ('ignored-inverse', 'invoked-inverse'):
        transformer = FunctionTransformer(func=identity, inverse_func=consumers[getter],
                                          inv_kw_args={'map_values': transformer}, check_inverse=True)
    elif getter in consumers:
        transformer = FunctionTransformer(func=consumers[getter], kw_args={'map_values': transformer})
    if getter in ('alias', 'forward-alias', 'typed-forward-alias'):
        transformer.audit = selected
    if layout == 'declared':
        class Delegate(Transform):
            def __init__(self, members):
                self.members = members

            def fit(self, X, y):
                self.members[0].fit(X, y)
                return self

        transformer = Delegate([transformer])
    model = Pipeline([('choose', transformer), ('classifier', public)])
    observer = _Observer(public)
    if registered:
        model.set_callbacks(observer)
    if mode == 'replace-step':
        grid = {'choose': [FunctionTransformer()]}
    elif mode == 'replace-function':
        replacement = identity if getter == 'mapping-callable' else read
        if getter in consumers:
            replacement = ignore
        grid = {'choose__func': [replacement]}
    elif mode == 'replace-kwargs':
        grid = {'choose__kw_args': [{'map_values': identity}]}
    elif mode == 'whole-step-tag':
        grid = {'choose__tag': [1]}
    elif mode.startswith('drop-alias-'):
        grid = {'choose__audit': [None]}
    else:
        grid = {}
    if layout == 'grid':
        choices = [{'model': [prior]}, {'model': [model], **{'model__' + k: v for k, v in grid.items()}}]
        model, grid = Pipeline([('model', prior)]), choices
    elif layout == 'nested-grid':
        nested = GridSearchCV(model, {}, n_jobs=1, **options)
        model, grid = Pipeline([('model', prior)]), {'model': [prior, nested]}
    search = GridSearchCV(model, grid, n_jobs=jobs, pre_dispatch=1, **options)
    return search, X, y, good, public, inner, observer, reads


@pytest.mark.parametrize('getter', ['helper', 'constructor', 'protocol', 'dynamic', 'transparent', 'typing-protocol',
                                    'class-property', 'clone-property', 'instance-hook'])
@pytest.mark.parametrize('layout', ['base', 'declared', 'grid', 'nested-grid'])
@pytest.mark.parametrize('mode', ['read', 'whole-step', 'write'])
def test_declared_values_transferred_by_native_clone(getter, layout, mode):
    search, X, y, good, public, inner, _, _ = _transfer_search(getter, layout, mode, 2, False)
    future_hook = layout == 'nested-grid' and getter in ('clone-property', 'instance-hook')
    if mode == 'write' or future_hook:
        # A property or instance hook on a future clone can change after
        # this observed clone. Keep the nested search's existing guard.
        message = 'cannot verify whether a nested fit' if future_hook else 'could set estimator= on a shared FrozenEstimator'
        with pytest.raises(ValueError, match=message):
            _fit_with_deadline(search, X, y)
        assert not hasattr(inner, 'cv_results_') and not hasattr(search, 'cv_results_')
    else:
        _fit_with_deadline(search, X, y)
        expected = [1.] if layout in ('base', 'declared') else [.75, 1.]
        for field in ('split0_test_score', 'split1_test_score', 'mean_test_score'):
            np.testing.assert_array_equal(search.cv_results_[field], expected)
        assert search.best_index_ == len(expected) - 1
        np.testing.assert_array_equal(search.predict(X), y)
    assert public.estimator is good


@pytest.mark.parametrize('getter,mode', [('constructor', 'replace-step'), ('property', 'replace-function'),
                                         ('forward-slot', 'replace-function'),
                                         ('property', 'whole-step-tag'), ('property', 'read')])
@pytest.mark.parametrize('registered', [False, True])
def test_transferred_parameters_respect_live_replacement(getter, mode, registered):
    if registered and not hasattr(GridSearchCV, 'set_callbacks'):
        pytest.skip('sklearn callback API')
    search, X, y, good, public, inner, observer, _ = _transfer_search(getter, 'base', mode, 2, registered)
    _fit_with_deadline(search, X, y)
    assert search.best_score_ == 1. and search.best_index_ == 0 and public.estimator is good
    assert hasattr(inner, 'cv_results_') == (mode == 'whole-step-tag')
    assert len(observer.seen) == (3 if registered else 0)


@pytest.mark.parametrize('jobs,mode', [(1, 'read'), (1, 'whole-step'), (1, 'write'), (2, 'read'), (2, 'whole-step')])
@pytest.mark.parametrize('getter', ['constructor', 'dynamic', 'transparent', 'clone-property'])
def test_transferred_parameter_reader_preserves_native_getter_and_callbacks(getter, jobs, mode):
    results = []
    for helper in (False, True):
        search, X, y, good, public, _, observer, reads = _transfer_search(
            getter, 'grid', mode, jobs, hasattr(GridSearchCV, 'set_callbacks'))
        with parallel_config(backend='threading'):
            if helper:
                fit_shared_fold_search(search, X, y)
            else:
                search.fit(X, y)
        results.append((search.cv_results_['mean_test_score'].tolist(), search.best_index_,
                        public.estimator is good, len(observer.seen), reads))
    assert results[0] == results[1]
    assert results[0][0] == ([.75, .75] if mode == 'write' else [.75, 1.])


@pytest.mark.parametrize('layout', ['base', 'grid'])
@pytest.mark.parametrize('mode', ['drop-alias-reader', 'drop-alias-writer'])
@pytest.mark.parametrize('getter', ['alias', 'forward-alias', 'typed-forward-alias'])
def test_overwriting_unrelated_alias_keeps_the_selected_getter_evidence(layout, mode, getter):
    search, X, y, good, public, _, _, _ = _transfer_search(getter, layout, mode, 2, False)
    if mode == 'drop-alias-writer':
        with pytest.raises(ValueError, match='could set estimator= on a shared FrozenEstimator'):
            _fit_with_deadline(search, X, y)
        assert not hasattr(search, 'cv_results_')
    else:
        _fit_with_deadline(search, X, y)
        assert search.best_score_ == 1.
    assert public.estimator is good


@pytest.mark.parametrize('layout', ['base', 'grid'])
def test_nonweak_parameter_receiver_is_released_at_fold_exit(layout):
    import gc
    from weakref import ref

    search, X, y, good, public, inner, _, reads = _transfer_search('protocol', layout, 'whole-step', 2, False)
    search.refit = False
    inner_ref = ref(inner)
    _fit_with_deadline(search, X, y)
    assert len(reads.tokens) >= 3 and public.estimator is good
    gc.collect()
    assert [token() is not None for token in reads.tokens] == [True] + [False] * (len(reads.tokens) - 1)
    tokens = reads.tokens
    del search, inner, reads
    gc.collect()
    assert all(token() is None for token in tokens) and inner_ref() is None


@pytest.mark.parametrize('getter', ['custom-hook', 'typed-hook', 'custom-property'])
def test_dynamic_custom_clone_keeps_native_lookup_and_call_counts(getter):
    observations = []
    for helper in (False, True):
        search, X, y, good, public, _, _, reads = _transfer_search(getter, 'grid', 'read', 2, False)
        with parallel_config(backend='threading'):
            fit_shared_fold_search(search, X, y) if helper else search.fit(X, y)
        assert public.estimator is good and search.best_score_ == 1.
        observations.append(list(reads))
    assert observations[0] == observations[1] and 'called custom clone' in observations[0]


def test_passive_metaclass_clone_discovery_uses_physical_storage():
    from dwd._threaded_pipeline import _needs_clone_evidence

    class Meta(type):
        def __getattribute__(cls, name):
            raise AssertionError('passive lookup called the metaclass')

        def __hash__(cls):
            raise AssertionError('passive lookup hashed the class')

        def __eq__(cls, other):
            raise AssertionError('passive lookup compared classes')

    class Candidate(metaclass=Meta):
        def fit(self, X, y): return self

    candidate = Candidate()
    candidate.get_params = lambda deep=True: {}
    assert _needs_clone_evidence(candidate, transfers=True)
    assert not _needs_clone_evidence(candidate, transfers=False)


@pytest.mark.parametrize('mode', ['write', 'replace-function'])
@pytest.mark.parametrize('getter', ['forward-slot', 'typed-forward-slot'])
def test_forwarded_native_getter_preserves_named_replacement_in_grid(mode, getter):
    search, X, y, good, public, inner, _, _ = _transfer_search(getter, 'grid', mode, 2, False)
    if mode == 'write':
        with pytest.raises(ValueError, match='could set estimator= on a shared FrozenEstimator'):
            _fit_with_deadline(search, X, y)
    else:
        _fit_with_deadline(search, X, y)
        assert search.cv_results_['mean_test_score'].tolist() == [.75, 1.] and search.best_index_ == 1
    assert not hasattr(inner, 'cv_results_') and public.estimator is good


@pytest.mark.parametrize('getter', ['projection', 'multi-projection', 'closed-projection',
                                    'typed-projection', 'typed-closed-projection'])
@pytest.mark.parametrize('layout', ['base', 'grid'])
def test_projected_parameter_replacement_follows_the_actual_getter(getter, layout):
    for jobs in (1, 2):
        search, X, y, good, public, inner, _, _ = _transfer_search(getter, layout, 'replace-function', jobs, False)
        if getter in ('closed-projection', 'typed-closed-projection') and jobs == 2:
            with pytest.raises(ValueError, match='shared FrozenEstimator'):
                _fit_with_deadline(search, X, y)
            assert not hasattr(search, 'cv_results_') and public.estimator is good
        else:
            _fit_with_deadline(search, X, y)
            wrote = getter in ('closed-projection', 'typed-closed-projection')
            assert hasattr(inner, 'cv_results_') == wrote and (public.estimator is good) != wrote
            assert search.best_score_ == (.75 if wrote else 1.)


@pytest.mark.parametrize('layout', ['base', 'grid'])
@pytest.mark.parametrize('mode', ['read', 'whole-step', 'write'])
def test_callable_transformer_native_clone_keeps_the_selected_search(layout, mode):
    search, X, y, good, public, inner, _, _ = _transfer_search('mapping-callable', layout, mode, 2, False)
    if mode == 'write':
        with pytest.raises(ValueError, match='could set estimator= on a shared FrozenEstimator'):
            _fit_with_deadline(search, X, y)
        assert not hasattr(search, 'cv_results_') and not hasattr(inner, 'cv_results_')
    else:
        _fit_with_deadline(search, X, y)
        expected = [1.] if layout == 'base' else [.75, 1.]
        assert search.cv_results_['mean_test_score'].tolist() == expected and search.best_index_ == len(expected) - 1
        np.testing.assert_array_equal(search.predict(X), y)
    assert public.estimator is good


@pytest.mark.parametrize('getter,mode', [('mapping-callable', 'replace-function'), ('unused-argument', 'write')])
def test_removed_callable_and_noncallable_argument_preserve_the_winner(getter, mode):
    search, X, y, good, public, inner, _, _ = _transfer_search(getter, 'grid', mode, 2, False)
    _fit_with_deadline(search, X, y)
    assert search.cv_results_['mean_test_score'].tolist() == [.75, 1.]
    assert search.best_index_ == 1 and public.estimator is good and not hasattr(inner, 'cv_results_')


@pytest.mark.parametrize('route', ['factory', 'method', 'ancestor'])
@pytest.mark.parametrize('mode', ['write', 'whole-step', 'no-callback', 'fixed-refit'])
def test_callable_refit_can_invoke_an_original_keyword_grid_value(route, mode):
    search, X, y, good, public, inner, _, _ = _transfer_search(
        'invoked-callable', 'grid', 'whole-step' if mode == 'whole-step' else 'write', 2, False)

    class Factory:
        def __init__(self, rows, result=inner):
            result.fit(rows, rows[:, 0])

    class Provider:
        def run(self, rows, result=inner):
            result.fit(rows, rows[:, 0])

    class Reader(Provider):
        def run(self, rows):
            return rows

    def identity(rows, *, provider):
        return rows

    row = search.param_grid[1]
    row['model'][0].named_steps['choose'].set_params(func=identity, kw_args=None)
    supplied = {'factory': Factory, 'method': Provider(), 'ancestor': Reader()}[route]
    row['model__choose__kw_args'] = [{'provider': supplied}]

    def pick(results):
        original = results['params'][1]['model__choose__kw_args']['provider']
        if route == 'factory':
            original(X)
        elif route == 'ancestor':
            super(type(original), original).run(X)
        else:
            original.run(X)
        return 1

    if mode == 'fixed-refit':
        search.refit = lambda results: 1
    elif mode != 'no-callback':
        search.refit = pick
    if mode == 'write':
        with pytest.raises(ValueError, match="callable refit.*model__choose__kw_args.*shared FrozenEstimator"):
            _fit_with_deadline(search, X, y)
        assert not hasattr(inner, 'cv_results_') and not hasattr(search, 'cv_results_')
    else:
        _fit_with_deadline(search, X, y)
        np.testing.assert_array_equal(search.cv_results_['mean_test_score'], [.75, 1.])
        assert search.best_index_ == 1 and search.score(X, y) == 1.
        assert hasattr(inner, 'cv_results_') == (mode == 'whole-step')
    assert public.estimator is good


@pytest.mark.parametrize('route', ['numpy', 'method', 'raw-column', 'rebound', 'rebound-numpy', 'formatter',
                                   'alias', 'locals'])
def test_score_only_refit_requires_numeric_results_and_native_reduction(route, monkeypatch):
    from types import FunctionType
    from sklearn.preprocessing import FunctionTransformer

    search, X, y, good, public, inner, _, _ = _transfer_search('invoked-callable', 'grid', 'write', 2, False)
    candidate = search.param_grid[1]['model'][0]
    # The original row retains a writer. A safe refit only reads the scores,
    # and the replacement removes the writer from every fitted candidate.
    search.param_grid[1]['model__choose'] = [FunctionTransformer()]

    def choice(results):
        return int(np.argmax(results['mean_test_score']))

    if route in ('method', 'formatter'):
        def choice(results):
            return results['mean_test_score'].argmax()
    elif route == 'raw-column':
        def choice(results):
            return results['param_model'].argmax()
    elif route == 'alias':
        def choice(results):
            table = results
            return table['mean_test_score'].argmax()
    elif route == 'locals':
        def choice(results):
            return locals()['results']['mean_test_score'].argmax()
    if route in ('rebound', 'rebound-numpy'):
        # Reuse the *same* function and code after changing a global binding.
        # A decision memoized by code or function identity goes stale.
        namespace = dict(choice.__globals__)
        choice = FunctionType(choice.__code__, namespace)
        from dwd._threaded_pipeline import _refit_may_use_rows
        assert not _refit_may_use_rows(choice, search)
        if route == 'rebound':
            namespace['int'] = lambda value: int(value)
        else:
            monkeypatch.setattr(np, 'argmax', lambda value: value.argmax())
    if route == 'formatter':
        formatter = search._format_results
        def custom_results(*args, **kwargs):
            table = formatter(*args, **kwargs)
            table['mean_test_score'] = table['param_model']
            return table
        monkeypatch.setattr(search, '_format_results', custom_results)
    search.refit = choice
    if route in ('numpy', 'method'):
        _fit_with_deadline(search, X, y)
        assert search.best_index_ == 1
        np.testing.assert_array_equal(search.cv_results_['mean_test_score'], [.75, 1.])
    else:
        with pytest.raises(ValueError, match='callable refit.*shared FrozenEstimator'):
            _fit_with_deadline(search, X, y)
        assert not hasattr(search, 'cv_results_')
    assert candidate.named_steps['choose'].kw_args and public.estimator is good and not hasattr(inner, 'cv_results_')


@pytest.mark.parametrize('consumer', ['invoked-callable', 'conditional-callable'])
@pytest.mark.parametrize('layout', ['grid', 'nested-grid'])
def test_callable_keyword_with_a_possible_shared_setter_is_rejected(consumer, layout):
    search, X, y, good, public, inner, _, _ = _transfer_search(consumer, layout, 'write', 2, False)
    # A numeric error_score must not turn this rejection into a winning result.
    search.error_score = 1.
    with pytest.raises(ValueError) as caught:
        _fit_with_deadline(search, X, y)
    message = str(caught.value)
    assert 'map_values' in message and 'FrozenEstimator' in message and ('could' in message or 'may' in message)
    assert public.estimator is good and not hasattr(inner, 'cv_results_') and not hasattr(search, 'cv_results_')


@pytest.mark.parametrize('consumer,invoked', [
    ('ignored-kwargs', False), ('forwarded-kwargs', True), ('ignored-inverse', False), ('invoked-inverse', True),
])
def test_callable_keyword_in_forwarded_arguments_and_inverse_check(consumer, invoked):
    search, X, y, good, public, inner, _, _ = _transfer_search(consumer, 'grid', 'write', 2, False)
    if invoked:
        with pytest.raises(ValueError) as caught:
            _fit_with_deadline(search, X, y)
        message = str(caught.value)
        assert 'map_values' in message and 'FrozenEstimator' in message and ('could' in message or 'may' in message)
        assert not hasattr(search, 'cv_results_')
    else:
        _fit_with_deadline(search, X, y)
        np.testing.assert_array_equal(search.cv_results_['mean_test_score'], [.75, 1.])
        assert search.best_index_ == 1
        np.testing.assert_array_equal(search.predict(X), y)
    assert public.estimator is good and not hasattr(inner, 'cv_results_')


@pytest.mark.parametrize('mode', ['write', 'whole-step'])
@pytest.mark.parametrize('source', ['configured-names', 'replaced-names-method', 'replaced-names-check'])
@pytest.mark.filterwarnings('ignore:X has feature names')
def test_feature_names_callable_can_use_the_transformers_keyword_argument(mode, source, monkeypatch):
    from inspect import getattr_static
    pd = pytest.importorskip('pandas')
    from sklearn.preprocessing import FunctionTransformer

    def feature_names(transformer, input_features=None):
        transformer.kw_args['map_values'](np.array([[0], [1]] * 8))
        return np.array(['flag'])

    search, X, y, good, public, inner, _, _ = _transfer_search('ignored-callable', 'grid', mode, 2, False)
    if source == 'replaced-names-method':
        monkeypatch.setattr(FunctionTransformer, 'get_feature_names_out', feature_names)
    elif source == 'replaced-names-check':
        def available(transformer):
            feature_names(transformer)
            return True

        monkeypatch.setattr(getattr_static(FunctionTransformer, 'get_feature_names_out'), 'check', available)
    names = feature_names if source == 'configured-names' else 'one-to-one'
    search.param_grid[1]['model'][0].set_params(choose__feature_names_out=names)
    frame = pd.DataFrame(X, columns=['flag'])
    if mode == 'write':
        with pytest.raises(ValueError) as caught:
            _fit_with_deadline(search, frame, y)
        assert 'map_values' in str(caught.value) and 'FrozenEstimator' in str(caught.value)
        assert not hasattr(search, 'cv_results_') and not hasattr(inner, 'cv_results_')
    else:
        _fit_with_deadline(search, frame, y)
        np.testing.assert_array_equal(search.cv_results_['mean_test_score'], [.75, 1.])
        assert search.best_index_ == 1 and hasattr(inner, 'cv_results_')
    assert public.estimator is good


@pytest.mark.parametrize('consumer,mode', [
    ('ignored-callable', 'write'), ('invoked-callable', 'read'), ('conditional-callable', 'whole-step'),
    ('invoked-callable', 'whole-step'), ('invoked-callable', 'replace-step'),
    ('invoked-callable', 'replace-function'), ('invoked-callable', 'replace-kwargs'),
])
def test_callable_keyword_preserves_safe_searches(consumer, mode):
    search, X, y, good, public, inner, _, _ = _transfer_search(consumer, 'grid', mode, 2, False)
    _fit_with_deadline(search, X, y)
    for field in ('split0_test_score', 'split1_test_score', 'mean_test_score'):
        np.testing.assert_array_equal(search.cv_results_[field], [.75, 1.])
    assert search.best_index_ == 1 and public.estimator is good
    assert hasattr(inner, 'cv_results_') == (consumer == 'invoked-callable' and mode == 'whole-step')
    np.testing.assert_array_equal(search.predict(X), y)


def test_invoked_callable_keyword_can_set_a_fold_private_predictor():
    search, X, y, good, public, inner, _, _ = _transfer_search('invoked-callable', 'grid', 'write', 2, False)
    private_template = _FoldPrivateFrozen(good)
    inner.estimator.set_params(leaf=private_template)
    _fit_with_deadline(search, X, y)
    np.testing.assert_array_equal(search.cv_results_['mean_test_score'], [.75, 1.])
    assert search.best_index_ == 1 and private_template.estimator is good and public.estimator is good
    assert hasattr(inner, 'cv_results_')


@pytest.mark.parametrize('consumer,invoked', [
    ('ignored-callable', False), ('invoked-callable', True), ('forwarded-kwargs', True), ('invoked-inverse', True),
])
def test_one_worker_keeps_native_callable_keyword_behavior(consumer, invoked):
    for helper in (False, True):
        search, X, y, good, public, inner, _, _ = _transfer_search(consumer, 'grid', 'write', 1, False)
        if helper:
            _fit_with_deadline(search, X, y)
        else:
            with parallel_config(backend='threading'):
                search.fit(X, y)
        np.testing.assert_array_equal(search.cv_results_['mean_test_score'], [.75, .75 if invoked else 1.])
        assert search.best_index_ == (0 if invoked else 1)
        assert (public.estimator is good) != invoked and hasattr(inner, 'cv_results_') == invoked


@pytest.mark.parametrize('mode', ['write', 'whole-step'])
@pytest.mark.parametrize('route', ['default-function', 'holder', 'enclosing-fit', 'method-default',
                                   'method-closure', 'named-method'])
def test_keyword_consumer_follows_the_effective_python_callable(route, mode, monkeypatch):
    from sklearn.base import BaseEstimator, TransformerMixin
    from sklearn.preprocessing import FunctionTransformer, _function_transformer

    search, X, y, good, public, inner, _, _ = _transfer_search('invoked-callable', 'grid', mode, 2, False)
    model = search.param_grid[1]['model'][0]
    transform = model.named_steps['choose']
    if route == 'default-function':
        def fallback(X, *, map_values=None):
            return X if map_values is None else map_values(X)

        monkeypatch.setattr(_function_transformer, '_identity', fallback)
        transform.set_params(func=None)
    elif route in ('holder', 'enclosing-fit'):
        def ignore(X, *, map_values):
            return X

        def consume(X, *, holder):
            return holder.kw_args['map_values'](X)

        transform.set_params(func=ignore)
        class UseHolder(TransformerMixin, BaseEstimator):
            def __init__(self, holder):
                self.holder = holder

            def fit(self, X, y):
                consume(X, holder=self.holder)
                return self

            def transform(self, X):
                return X

        model.set_params(choose=FunctionTransformer(func=consume, kw_args={'holder': transform})
                         if route == 'holder' else UseHolder(transform))
    else:
        class CallDefault:
            def __call__(self, X, search=inner):
                search.fit(X, X[:, 0])
                return X

        class CallClosure:
            def __call__(self, X):
                inner.fit(X, X[:, 0])
                return X

        class NamedMethod:
            run = CallDefault.__call__

        if route == 'named-method':
            def consume(X, *, map_values):
                return map_values.run(X)

            transform.set_params(func=consume, kw_args={'map_values': NamedMethod()})
        else:
            callback = CallDefault() if route == 'method-default' else CallClosure()
            transform.set_params(kw_args={'map_values': callback})

    if mode == 'write':
        with pytest.raises(ValueError, match='could.*shared FrozenEstimator'):
            _fit_with_deadline(search, X, y)
        assert not hasattr(inner, 'cv_results_') and not hasattr(search, 'cv_results_')
    else:
        _fit_with_deadline(search, X, y)
        np.testing.assert_array_equal(search.cv_results_['mean_test_score'], [.75, 1.])
        assert search.best_index_ == 1 and hasattr(inner, 'cv_results_')
    assert public.estimator is good


@pytest.mark.parametrize('role,setting', [
    ('pipeline', {'check_inverse': False}), ('pipeline', {'func': None}), ('pipeline', {'inverse_func': None}),
    ('target-transformer', {'check_inverse': False}),
])
def test_disabled_inverse_check_depends_on_who_calls_the_transformer(role, setting):
    from sklearn.compose import TransformedTargetRegressor
    from sklearn.tree import DecisionTreeRegressor

    search, X, y, good, public, inner, _, _ = _transfer_search('invoked-inverse', 'grid', 'write', 2, False)
    steps = search.param_grid[1]['model'][0]
    transform = steps.named_steps['choose']
    transform.set_params(**setting)
    if role == 'target-transformer':
        # Target regression calls the inverse for predictions even with both
        # inverse checks disabled.
        target = TransformedTargetRegressor(regressor=DecisionTreeRegressor(random_state=3),
                                            transformer=transform, check_inverse=False)
        search.param_grid[1]['model'] = [target]
        with pytest.raises(ValueError, match='shared FrozenEstimator'):
            _fit_with_deadline(search, X, y)
    else:
        _fit_with_deadline(search, X, y)
        np.testing.assert_array_equal(search.cv_results_['mean_test_score'], [.75, 1.])
        np.testing.assert_array_equal(search.predict(X), y)
        assert search.best_index_ == 1
    assert public.estimator is good and not hasattr(inner, 'cv_results_')


@pytest.mark.parametrize('route', ['template', 'disabled-in-grid', 'enabled-in-grid', 'scorer'])
def test_nested_grid_uses_configured_inverse_route_for_fits_and_winner(route):
    search, X, y, good, public, inner, _, _ = _transfer_search('invoked-inverse', 'nested-grid', 'write', 2, False)
    nested = search.param_grid['model'][1]
    nested.estimator.named_steps['choose'].set_params(check_inverse=route == 'disabled-in-grid')
    search.scoring = nested.scoring = None
    if route in ('disabled-in-grid', 'enabled-in-grid'):
        nested.param_grid = {'choose__check_inverse': [route == 'enabled-in-grid']}
    if route == 'scorer':
        def score(model, X, y):
            model.named_steps['choose'].inverse_transform(X)
            return model.score(X, y)

        nested.scoring = score
    if route in ('scorer', 'enabled-in-grid'):
        with pytest.raises(ValueError, match='shared FrozenEstimator'):
            _fit_with_deadline(search, X, y)
        assert not hasattr(search, 'cv_results_')
    else:
        _fit_with_deadline(search, X, y)
        np.testing.assert_array_equal(search.cv_results_['mean_test_score'], [.75, 1.])
        np.testing.assert_array_equal(search.predict(X), y)
        assert search.best_index_ == 1
    assert public.estimator is good and not hasattr(inner, 'cv_results_')


@pytest.mark.parametrize('mode', ['write', 'whole-step'])
@pytest.mark.parametrize('channel,carrier', [('kw_args', 'ordered'), ('kw_args', 'numpy-key'),
                                             ('inv_kw_args', 'ordered')])
def test_grid_selected_keyword_mapping_preserves_named_method_checks(mode, channel, carrier):
    from collections import OrderedDict

    inverse = channel == 'inv_kw_args'
    getter = 'invoked-inverse' if inverse else 'invoked-callable'
    search, X, y, good, public, inner, _, _ = _transfer_search(getter, 'grid', mode, 2, False)

    class Operation:
        def execute(self, values, owner=inner):
            owner.fit(values, values[:, 0])
            return values

    def consume(values, *, operation):
        return operation.execute(values)

    choice = search.param_grid[1]
    choice['model__choose__inverse_func' if inverse else 'model__choose__func'] = [consume]
    values = OrderedDict(operation=Operation()) if carrier == 'ordered' else {np.str_('operation'): Operation()}
    choice['model__choose__' + channel] = [values]
    if mode == 'write':
        with pytest.raises(ValueError, match='operation.*shared FrozenEstimator'):
            _fit_with_deadline(search, X, y)
        assert not hasattr(inner, 'cv_results_')
    else:
        _fit_with_deadline(search, X, y)
        np.testing.assert_array_equal(search.cv_results_['mean_test_score'], [.75, 1.])
        assert search.best_index_ == 1 and hasattr(inner, 'cv_results_')
    assert public.estimator is good


@pytest.mark.parametrize('consumer', ['ignored-callable', 'invoked-callable'])
def test_empty_transformer_subclass_keeps_its_native_keyword_dispatch(consumer):
    from sklearn.preprocessing import FunctionTransformer

    class Transform(FunctionTransformer):
        pass

    search, X, y, good, public, inner, _, _ = _transfer_search(consumer, 'grid', 'write', 2, False)
    model = search.param_grid[1]['model'][0]
    model.set_params(choose=Transform(**model.named_steps['choose'].get_params(deep=False)))
    if consumer == 'invoked-callable':
        with pytest.raises(ValueError, match='map_values.*shared FrozenEstimator'):
            _fit_with_deadline(search, X, y)
    else:
        _fit_with_deadline(search, X, y)
        np.testing.assert_array_equal(search.cv_results_['mean_test_score'], [.75, 1.])
        assert search.best_index_ == 1
    assert public.estimator is good and not hasattr(inner, 'cv_results_')


def test_live_field_reconciliation_never_invokes_metaclass_hooks_or_application_descriptors():
    from dwd._threaded_pipeline import _native_live_parameter

    class Meta(type):
        def __getattribute__(cls, name):
            raise AssertionError('looked up metaclass attribute')

        def __hash__(cls):
            raise AssertionError('hashed application class')

        def __eq__(cls, other):
            raise AssertionError('compared application classes')

    class Receiver(metaclass=Meta):
        __slots__ = ('func',)

        def get_params(self, deep=True):
            return {'func': self.func}

    class Descriptor:
        def __get__(self, instance, owner):
            raise AssertionError('called application descriptor')

        def __set__(self, instance, value):
            raise AssertionError('assigned application descriptor')

    class Uncertain(metaclass=Meta):
        func = Descriptor()
        get_params = type.__dict__['__dict__'].__get__(Receiver)['get_params']

    selected = lambda X: X
    receiver = Receiver()
    receiver.func = selected
    assert _native_live_parameter(receiver, 'func', selected)
    assert not _native_live_parameter(Uncertain(), 'func', selected)


def _dynamic_benchmark_fit_error(mode, called, *, scoring_input=True, write_match='shared FrozenEstimator'):
    # Scoring can select a benchmark's fit through an application getter
    # or through live estimator state. An unverified call needs monitoring.
    if called and mode == 'write':
        return write_match
    if called and scoring_input and mode == 'whole-step' and not hasattr(sys, 'monitoring'):
        return 'cannot verify whether a nested fit'
    return None


@pytest.mark.parametrize('mode', ['write', 'whole-step'])
@pytest.mark.parametrize('observer', ['scorer', 'nested-scorer', 'score-method', 'refit', 'refit-replaced', 'callback'])
def test_search_observer_can_read_a_transformers_unused_keyword(observer, mode):
    search, X, y, good, public, inner, _, _ = _transfer_search('ignored-callable', 'grid', mode, 2, False)
    candidate = search.param_grid[1]['model'][0]

    def consume(model, features):
        if isinstance(model, Pipeline):
            model.named_steps['choose'].kw_args['map_values'](features)

    def score(estimator, features, labels):
        consume(estimator.named_steps['model'], features)
        return np.mean(estimator.predict(features) == labels)

    if observer == 'score-method':
        class ObservingPipeline(Pipeline):
            def score(self, features, labels):
                consume(self, features)
                return super().score(features, labels)

        search.param_grid[1]['model'] = [ObservingPipeline(candidate.steps)]
        search.scoring = None
    elif observer in ('refit', 'refit-replaced'):
        if observer == 'refit-replaced':
            from sklearn.preprocessing import FunctionTransformer
            search.param_grid[1]['model__choose'] = [FunctionTransformer()]

        def choose_result(results):
            consume(results['params'][1]['model'], X)
            return 1

        search.refit = choose_result
    elif observer == 'callback':
        if not hasattr(Pipeline, 'set_callbacks'):
            pytest.skip('sklearn callback API')

        class Observer(_Observer):
            def on_fit_task_begin(self, estimator, context, **kwargs):
                if context.task_name == 'fit-final-estimator':
                    consume(estimator, X)

        candidate.set_callbacks(Observer(public))
    else:
        search.scoring = score
        if observer == 'nested-scorer':
            search.n_jobs = 1
            search = GridSearchCV(search, {}, cv=2, n_jobs=2, scoring='accuracy', error_score='raise')

    # The registered hook also chooses the callable from the live estimator.
    # Its eventual benchmark assignment needs the same check as a scorer's.
    fold_input = observer in ('scorer', 'nested-scorer', 'score-method', 'callback')
    message = _dynamic_benchmark_fit_error(mode, True, scoring_input=fold_input, write_match='could.*shared FrozenEstimator')
    if message is not None:
        with pytest.raises(ValueError, match=message):
            _fit_with_deadline(search, X, y)
        assert not hasattr(search, 'cv_results_') and not hasattr(inner, 'cv_results_')
    else:
        _fit_with_deadline(search, X, y)
        expected = [1.] if observer == 'nested-scorer' else [.75, 1.]
        np.testing.assert_array_equal(search.cv_results_['mean_test_score'], expected)
        assert search.best_index_ == len(expected) - 1 and hasattr(inner, 'cv_results_')
    assert public.estimator is good


def test_callable_refit_without_an_estimator_in_its_grid_keeps_native_ignore():
    search, X, y, good, public, inner, _, _ = _transfer_search('ignored-callable', 'grid', 'write', 2, False)
    search.estimator = search.param_grid[1]['model'][0]
    search.param_grid = {}

    def choose_result(results):
        assert results['params'] == [{}]
        return 0

    search.refit = choose_result
    _fit_with_deadline(search, X, y)
    np.testing.assert_array_equal(search.cv_results_['mean_test_score'], [1.])
    assert public.estimator is good and not hasattr(inner, 'cv_results_')


@pytest.mark.parametrize('mode', ['write', 'whole-step'])
def test_flat_pipeline_scorer_can_read_an_inverse_keyword(mode):
    from sklearn.dummy import DummyClassifier
    from sklearn.preprocessing import FunctionTransformer

    _, X, y, good, public, inner, _, _ = _transfer_search('ignored-callable', 'grid', mode, 2, False)

    def fit_benchmark(rows, labels):
        inner.fit(rows, labels)

    def evaluate(estimator, rows, labels):
        estimator.named_steps['transform'].inv_kw_args['benchmark'](rows, labels)
        return np.mean(estimator.predict(rows) == labels)

    estimator = Pipeline([('transform', FunctionTransformer(inv_kw_args={'benchmark': fit_benchmark})),
                          ('classifier', DummyClassifier(strategy='most_frequent'))])
    search = GridSearchCV(estimator, {}, cv=2, n_jobs=2, pre_dispatch=1, scoring=evaluate, error_score=1)
    message = _dynamic_benchmark_fit_error(mode, True)
    if message is not None:
        with pytest.raises(ValueError, match=message):
            _fit_with_deadline(search, X, y)
        assert not hasattr(search, 'cv_results_') and not hasattr(inner, 'cv_results_')
    else:
        _fit_with_deadline(search, X, y)
        np.testing.assert_array_equal(search.cv_results_['mean_test_score'], [.75])
        assert hasattr(inner, 'cv_results_')
    assert public.estimator is good


@pytest.mark.parametrize('mode', ['write', 'whole-step'])
@pytest.mark.parametrize('observes_template', [False, True])
def test_nested_search_scorer_can_read_the_original_template(mode, observes_template):
    from sklearn.dummy import DummyClassifier
    from sklearn.preprocessing import FunctionTransformer

    _, X, y, good, public, benchmark, _, _ = _transfer_search('ignored-callable', 'grid', mode, 2, False)

    def compare(rows, labels):
        benchmark.fit(rows, labels)

    def score(search, rows, labels):
        assert search.best_estimator_.named_steps['prepare'] == 'passthrough'
        search.estimator.named_steps['prepare'].inv_kw_args['compare'](rows, labels)
        return np.mean(search.predict(rows) == labels)

    template = Pipeline([('prepare', FunctionTransformer(inv_kw_args={'compare': compare})),
                         ('classify', DummyClassifier(strategy='most_frequent'))])
    nested = GridSearchCV(template, {'prepare': ['passthrough']}, cv=2, n_jobs=1)
    outer = GridSearchCV(nested, {}, cv=2, n_jobs=2, pre_dispatch=1,
                         scoring=score if observes_template else 'accuracy', error_score=1)
    message = _dynamic_benchmark_fit_error(mode, observes_template)
    if message is not None:
        with pytest.raises(ValueError, match=message):
            _fit_with_deadline(outer, X, y)
        assert not hasattr(outer, 'cv_results_') and not hasattr(benchmark, 'cv_results_')
    else:
        _fit_with_deadline(outer, X, y)
        np.testing.assert_array_equal(outer.cv_results_['mean_test_score'], [.75])
        assert hasattr(benchmark, 'cv_results_') == observes_template
    assert public.estimator is good


@pytest.mark.parametrize('source,mode', [('default', 'write'), ('closure', 'write'), ('default', 'whole-step'),
                                         ('closure', 'whole-step'), ('unused', 'write'), ('replaced', 'write'),
                                         ('getattr', 'write'), ('forward', 'write'), ('helper', 'write'),
                                         ('methodcaller', 'write'), ('static', 'write'), ('class', 'whole-step'),
                                         ('selected-read', 'write'), ('forward', 'whole-step')])
def test_declared_provider_method_uses_a_preconstructed_transformer(source, mode):
    from sklearn.base import BaseEstimator, TransformerMixin

    search, X, y, good, public, inner, _, _ = _transfer_search('invoked-callable', 'grid', mode, 2, False)
    candidate = search.param_grid[1]['model'][0]
    transformer = candidate.named_steps['choose']

    class Delegate(TransformerMixin, BaseEstimator):
        def __init__(self, provider):
            self.provider = provider

        def fit(self, rows, labels):
            self.provider.run(rows)
            return self

        def transform(self, rows):
            return rows

    class Default:
        def run(self, rows, stored=transformer):
            return stored.transform(rows)

        def read(self, rows):
            return rows

    class Closure:
        def run(self, rows):
            return transformer.transform(rows)

    class Read:
        def run(self, rows, unused=transformer):
            return rows

    class Static:
        @staticmethod
        def run(rows, stored=transformer):
            return stored.transform(rows)

    class ClassBound:
        @classmethod
        def run(cls, rows, stored=transformer):
            return stored.transform(rows)

    class Indirect(Delegate):
        def fit(self, rows, labels):
            getattr(self.provider, 'run')(rows)
            return self

    def forward(provider, rows):
        provider.run(rows)

    class Forward(Delegate):
        def fit(self, rows, labels):
            forward(self.provider, rows)
            return self

    class MethodCaller(Delegate):
        def fit(self, rows, labels):
            from operator import methodcaller
            methodcaller('run', rows)(self.provider)
            return self

    class Helper(Delegate):
        def fit(self, rows, labels):
            return self.apply_rows(rows)

        def apply_rows(self, rows):
            self.provider.run(rows)
            return self

    class SelectedRead(Delegate):
        def fit(self, rows, labels):
            self.provider.read(rows)
            return self

    delegates = {'getattr': Indirect, 'forward': Forward, 'helper': Helper, 'methodcaller': MethodCaller,
                 'selected-read': SelectedRead}
    providers = {'closure': Closure, 'unused': Read, 'static': Static, 'class': ClassBound}
    candidate.set_params(choose=delegates.get(source, Delegate)(providers.get(source, Default)()))
    if source == 'replaced':
        search.param_grid[1]['model__choose__provider'] = [Read()]

    if mode == 'write' and source not in ('unused', 'replaced', 'selected-read'):
        with pytest.raises(ValueError, match='shared FrozenEstimator'):
            _fit_with_deadline(search, X, y)
        assert not hasattr(inner, 'cv_results_') and not hasattr(search, 'cv_results_')
    else:
        _fit_with_deadline(search, X, y)
        np.testing.assert_array_equal(search.cv_results_['mean_test_score'], [.75, 1.])
        assert search.best_index_ == 1 and hasattr(inner, 'cv_results_') == (mode == 'whole-step')
    assert public.estimator is good


@pytest.mark.parametrize('mode', ['write', 'whole-step', 'read'])
@pytest.mark.parametrize('route', ['accuracy', 'default', 'predict-property', 'custom-scorer', 'classes-property',
                                   'ignored-proba', 'nested-default'])
def test_scoring_a_declared_provider_with_a_preconstructed_transformer(route, mode):
    from sklearn.base import BaseEstimator, ClassifierMixin
    from sklearn.metrics import accuracy_score

    search, X, y, good, public, inner, _, _ = _transfer_search('invoked-callable', 'grid', mode, 2, False)
    saved = search.param_grid[1]['model'][0].named_steps['choose']

    class Provider:
        def transform(self, rows, operation=saved):
            return operation.transform(rows)

    class Classifier(ClassifierMixin, BaseEstimator):
        def __init__(self, provider, classification):
            self.provider = provider
            self.classification = classification

        def fit(self, rows, labels):
            return self

        def __sklearn_is_fitted__(self):
            return True

        @property
        def classes_(self):
            return self.classification.classes_

        def predict(self, rows):
            return self.classification.predict(self.provider.transform(rows))

    class PropertyClassifier(Classifier):
        @property
        def predict(self):
            return self.prepare_and_predict

        def prepare_and_predict(self, rows):
            return self.classification.predict(self.provider.transform(rows))

    class ProbabilityClassifier(Classifier):
        def predict(self, rows):
            return self.classification.predict(rows)

        def predict_proba(self, rows):
            return self.classification.predict_proba(self.provider.transform(rows))

    class ClassesClassifier(ProbabilityClassifier):
        @property
        def classes_(self):
            self.provider.transform(X)
            return self.classification.classes_

        def predict_proba(self, rows):
            return self.classification.predict_proba(rows)

    def custom_score(estimator, rows, labels):
        model = estimator.named_steps['model']
        if isinstance(model, ProbabilityClassifier):
            rows = model.provider.transform(rows)
        return accuracy_score(labels, estimator.predict(rows))

    model = {'predict-property': PropertyClassifier, 'custom-scorer': ProbabilityClassifier,
             'classes-property': ClassesClassifier, 'ignored-proba': ProbabilityClassifier}.get(route, Classifier)
    model = model(Provider(), public)
    if route == 'nested-default':
        model = GridSearchCV(model, {}, scoring=None, n_jobs=1, cv=2, error_score='raise')
    search.param_grid[1]['model'] = [model]
    if route == 'default':
        search.scoring = None
    elif route == 'custom-scorer':
        search.scoring = custom_score
    elif route == 'classes-property':
        search.scoring = 'neg_log_loss'
    message = _dynamic_benchmark_fit_error(mode, route != 'ignored-proba', scoring_input=route == 'custom-scorer')
    if message is not None:
        with pytest.raises(ValueError, match=message):
            _fit_with_deadline(search, X, y)
        assert not hasattr(inner, 'cv_results_') and not hasattr(search, 'cv_results_')
    else:
        _fit_with_deadline(search, X, y)
        assert search.best_index_ == 1
        if route != 'classes-property':
            np.testing.assert_array_equal(search.cv_results_['mean_test_score'], [.75, 1.])
        assert hasattr(inner, 'cv_results_') == (mode == 'whole-step' and route != 'ignored-proba')
    assert public.estimator is good


@pytest.mark.parametrize('mode', ['write', 'whole-step', 'read'])
@pytest.mark.parametrize('route', ['default', 'closure', 'property', 'class-field', 'unused', 'scorer-method',
                                   'ignored-method', 'variadic', 'variadic-wrapper'])
def test_selected_response_retains_its_own_transformer(route, mode):
    from functools import wraps
    from sklearn.base import BaseEstimator, ClassifierMixin

    search, X, y, good, public, inner, _, _ = _transfer_search('invoked-callable', 'grid', mode, 2, False)
    saved = search.param_grid[1]['model'][0].named_steps['choose']

    class Classifier(ClassifierMixin, BaseEstimator):
        def fit(self, rows, labels):
            self.classes_ = public.classes_
            return self

        def predict(self, rows, transform=saved):
            return public.predict(transform.transform(rows))

    class Closure(Classifier):
        def predict(self, rows):
            return public.predict(saved.transform(rows))

    class Property(Classifier):
        @property
        def predict(self, transform=saved):
            return lambda rows: public.predict(transform.transform(rows))

    class ClassField(Classifier):
        operation = saved

        def predict(self, rows):
            return public.predict(self.operation.transform(rows))

    class Unused(Classifier):
        def predict(self, rows, unused=saved):
            return public.predict(rows)

    class CustomResponse(Unused):
        def prepare(self, rows, transform=saved):
            return transform.transform(rows)

    class Variadic(Classifier):
        def predict(*args, transform=saved):
            return public.predict(transform.transform(args[1]))

    def forward(function):
        @wraps(function)
        def wrapper(*args, **kwargs):
            return function(*args, **kwargs)
        return wrapper

    class VariadicWrapper(Classifier):
        predict = forward(Classifier.predict)

    def custom_score(estimator, rows, labels):
        model = estimator.named_steps['model']
        if isinstance(model, CustomResponse):
            rows = model.prepare(rows)
        return estimator.score(rows, labels)

    kind = {'closure': Closure, 'property': Property, 'class-field': ClassField, 'unused': Unused,
            'scorer-method': CustomResponse, 'ignored-method': CustomResponse,
            'variadic': Variadic, 'variadic-wrapper': VariadicWrapper}.get(route, Classifier)
    search.param_grid[1]['model'] = [kind()]
    if route == 'scorer-method':
        search.scoring = custom_score
    called = route not in ('unused', 'ignored-method')
    message = _dynamic_benchmark_fit_error(mode, called, scoring_input=route == 'scorer-method')
    if message is not None:
        with pytest.raises(ValueError, match=message):
            _fit_with_deadline(search, X, y)
        assert not hasattr(inner, 'cv_results_') and not hasattr(search, 'cv_results_')
    else:
        _fit_with_deadline(search, X, y)
        np.testing.assert_array_equal(search.cv_results_['mean_test_score'], [.75, 1.])
        assert search.best_index_ == 1 and hasattr(inner, 'cv_results_') == (mode == 'whole-step' and called)
    assert public.estimator is good


@pytest.mark.parametrize('mode', ['write', 'whole-step'])
@pytest.mark.parametrize('route', ['transform', 'fit-context', 'metadata-only', 'intermediate', 'nested', 'column',
                                   'union', 'final', 'final-replacement', 'nested-grid-intermediate', 'nested-grid-final',
                                   'soft-voting', 'hard-voting', 'forest', 'tree'])
def test_native_composition_checks_the_effective_step_operation(route, mode):
    from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, _fit_context
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import RandomForestClassifier, VotingClassifier
    from sklearn.pipeline import FeatureUnion
    from sklearn.tree import DecisionTreeClassifier

    search, X, y, good, public, inner, _, _ = _transfer_search('invoked-callable', 'grid', mode, 2, False)
    candidate = search.param_grid[1]['model'][0]
    saved = candidate.named_steps['choose']

    class Step(ClassifierMixin, TransformerMixin, BaseEstimator):
        def fit(self, rows, labels):
            self.classes_ = public.classes_
            return self

        def transform(self, rows):
            return rows

        def predict(self, rows, operation=saved):
            return public.predict(operation.transform(rows))

    class Wrapped(Step):
        def transform(self, rows, operation=saved):
            return operation.transform(rows)

    class MetadataOnly(Step):
        def transform(self, rows):
            return rows

    # Changing Python's introspection metadata does not change either target.
    Wrapped.transform.__wrapped__ = MetadataOnly.transform.__wrapped__
    MetadataOnly.transform.__wrapped__ = Step.predict

    class FitContext(Step):
        _parameter_constraints = {}

        @_fit_context(prefer_skip_nested_validation=True)
        def fit(self, rows, labels, operation=saved):
            operation.transform(rows)
            return super().fit(rows, labels)

    class Forest(RandomForestClassifier):
        def predict_proba(self, rows, operation=saved):
            return public.predict_proba(operation.transform(rows))

    class Tree(DecisionTreeClassifier):
        def predict_proba(self, rows, operation=saved):
            return public.predict_proba(operation.transform(rows))

    model = {'intermediate': Step(), 'nested': Pipeline([('inner', Step())]),
             'column': ColumnTransformer([('inner', Step(), [0])]), 'union': FeatureUnion([('inner', Step())]),
             'transform': Wrapped(), 'fit-context': FitContext(), 'metadata-only': MetadataOnly()}.get(route)
    if model is not None:
        candidate.set_params(choose=model)
    elif route in ('nested-grid-intermediate', 'nested-grid-final'):
        grid = {'choose': [Step()]}
        if route == 'nested-grid-final':
            grid.update(choose=['passthrough'], **{candidate.steps[-1][0]: [Step()]})
        search.param_grid[1]['model'] = [GridSearchCV(candidate, grid, scoring='accuracy', cv=2,
                                                      n_jobs=1, error_score='raise')]
    elif route == 'final-replacement':
        search.param_grid[1]['model__choose'] = ['passthrough']
        search.param_grid[1]['model__' + candidate.steps[-1][0]] = [Step()]
    else:
        model = {'soft-voting': VotingClassifier([('tree', Tree(random_state=3))], voting='soft'),
                 'hard-voting': VotingClassifier([('tree', Tree(random_state=3))], voting='hard'),
                 'forest': Forest(n_estimators=2, random_state=1), 'tree': Tree(random_state=1)}.get(route, Step())
        search.param_grid[1]['model'] = [model]
    calls = route in ('transform', 'fit-context', 'final', 'final-replacement', 'nested-grid-final',
                      'soft-voting', 'forest')
    if mode == 'write' and calls:
        with pytest.raises(ValueError, match='shared FrozenEstimator'):
            _fit_with_deadline(search, X, y)
        assert not hasattr(inner, 'cv_results_') and not hasattr(search, 'cv_results_')
    else:
        _fit_with_deadline(search, X, y)
        np.testing.assert_array_equal(search.cv_results_['mean_test_score'], [.75, 1.])
        assert search.best_index_ == 1 and hasattr(inner, 'cv_results_') == (mode == 'whole-step' and calls)
    assert public.estimator is good


@pytest.mark.parametrize('mode', ['write', 'whole-step'])
@pytest.mark.parametrize('route', ['direct', 'mask', 'frozen', 'frozen-selector', 'active', 'frozen-active',
                                   'selected-empty', 'selected-active', 'projected-empty', 'projected-active',
                                   'observer', 'frozen-observer', 'frozen-method'])
def test_column_transformer_checks_only_selected_transform_operations(route, mode):
    from sklearn.compose import ColumnTransformer

    search, X, y, good, public, inner, _, _ = _transfer_search('invoked-callable', 'grid', mode, 2, False)
    candidate = search.param_grid[1]['model'][0]
    operation = candidate.named_steps['choose']
    active = route.endswith('active')
    selector = [0] if active else []
    if route == 'mask':
        selector = np.zeros(X.shape[1], dtype=bool)
    elif route == 'frozen-selector':
        selector = lambda rows: []
    # Preserve the original feature as the classifier input in either case.
    table = [('optional', operation, selector)]
    columns = ColumnTransformer(table, remainder='passthrough')
    previous = None
    if route.startswith('frozen'):
        grid = inner.param_grid
        inner.set_params(param_grid={})
        columns.fit(X, y)
        inner.set_params(param_grid=grid)
        previous = getattr(inner, 'cv_results_', None)
        columns = FrozenEstimator(columns)
    candidate.set_params(choose=columns)
    if route == 'frozen-method':
        class Predictor(Pipeline):
            def predict(self, rows):
                self.named_steps['choose'].transformers_[0][1].transform(rows)
                return super().predict(rows)

        search.param_grid[1]['model'] = [FrozenEstimator(Predictor(candidate.steps).fit(X, y))]
    if route.startswith(('selected', 'projected')):
        projected = route.startswith('projected')
        original = selector if projected else ([] if active else [0])
        columns.transformers = [('original', 'passthrough', original)]
        mapping = ({'choose___transformers': [[('renamed', operation)]]} if projected
                   else {'choose__transformers': [table]})
        search.param_grid[1]['model'] = [GridSearchCV(candidate, mapping, scoring='accuracy', cv=2,
                                                      n_jobs=1, error_score='raise')]
    if route.endswith('observer'):
        def score(model, rows, labels):
            fitted = model.named_steps['model']
            if isinstance(fitted, Pipeline):
                prep = fitted.named_steps['choose']
                prep.transformers_[0][1].transform(rows)
            return model.score(rows, labels)
        search.scoring = score
    called = active or route.endswith('observer') or route == 'frozen-method'
    scoring_input = route.startswith('frozen') or route == 'observer'
    message = _dynamic_benchmark_fit_error(mode, called, scoring_input=scoring_input)
    if message is not None:
        with pytest.raises(ValueError, match=message):
            _fit_with_deadline(search, X, y)
        assert not hasattr(search, 'cv_results_')
    else:
        _fit_with_deadline(search, X, y)
        for field in ('split0_test_score', 'split1_test_score', 'mean_test_score'):
            np.testing.assert_array_equal(search.cv_results_[field], [.75, 1.])
        assert search.best_index_ == 1
        np.testing.assert_array_equal(search.predict(X), y)
    assert (getattr(inner, 'cv_results_', None) is not previous) == (mode == 'whole-step' and called and message is None)
    assert public.estimator is good


def test_empty_column_selection_still_receives_nested_candidate_setters():
    from sklearn.compose import ColumnTransformer

    search, X, y, good, public, _, _, _ = _transfer_search('invoked-callable', 'grid', 'read', 2, False)
    candidate = search.param_grid[1]['model'][0]
    original = StandardScaler().fit(X)
    frozen = FrozenEstimator(original)
    candidate.set_params(choose=ColumnTransformer([('optional', frozen, [])], remainder='passthrough'))
    mapping = {'choose__optional__estimator': [StandardScaler().fit(X)]}
    search.param_grid[1]['model'] = [GridSearchCV(candidate, mapping, scoring='accuracy', cv=2,
                                                  n_jobs=1, error_score='raise')]
    with pytest.raises(ValueError, match='shared FrozenEstimator'):
        _fit_with_deadline(search, X, y)
    assert frozen.estimator is original and public.estimator is good
    assert not hasattr(search, 'cv_results_')


@pytest.mark.parametrize('mode', ['write', 'whole-step', 'read'])
@pytest.mark.parametrize('shape', ['single', 'frozen-subclass', 'pipeline', 'fitted-search',
                                    'replaced-template', 'dormant-fit'])
def test_frozen_model_checks_the_responses_of_its_fitted_predictor(shape, mode):
    from sklearn.base import BaseEstimator, ClassifierMixin

    search, X, y, good, public, inner, _, _ = _transfer_search('invoked-callable', 'grid', mode, 2, False)
    prepared = search.param_grid[1]['model'][0].named_steps['choose']

    class Reader(ClassifierMixin, BaseEstimator):
        def fit(self, rows, labels):
            self.classes_ = public.classes_
            return self

        def predict(self, rows):
            return public.predict(rows)

    class Predictor(Reader):
        def predict(self, rows, transform=prepared):
            rows = transform.transform(rows)
            return public.predict(rows)

    class TrainingOnly(Reader):
        def fit(self, rows, labels, transform=prepared):
            return super().fit(transform.transform(rows), labels)

    model = Predictor()
    if shape == 'frozen-subclass':
        class FrozenPredictor(FrozenEstimator):
            def predict(self, rows, transform=prepared):
                return self.estimator.predict(transform.transform(rows))

        model = FrozenPredictor(Reader().fit(X, y))
    elif shape == 'dormant-fit':
        model = TrainingOnly()
        Reader.fit(model, X, y)
    else:
        if shape != 'single':
            model = Pipeline([('classifier', model)])
        if shape in ('fitted-search', 'replaced-template'):
            grid = {'classifier': [Reader()]} if shape == 'replaced-template' else {}
            model = GridSearchCV(model, grid, cv=2, n_jobs=1, scoring=lambda fitted, X, y: 1.)
        model.fit(X, y)
    search.param_grid[1]['model'] = [model if shape == 'frozen-subclass' else FrozenEstimator(model)]

    called = shape not in ('dormant-fit', 'replaced-template')
    message = _dynamic_benchmark_fit_error(mode, called)
    if message is not None:
        with pytest.raises(ValueError, match=message):
            _fit_with_deadline(search, X, y)
        assert not hasattr(search, 'cv_results_') and not hasattr(inner, 'cv_results_')
    else:
        _fit_with_deadline(search, X, y)
        np.testing.assert_array_equal(search.cv_results_['mean_test_score'], [.75, 1.])
        assert search.best_index_ == 1
        assert hasattr(inner, 'cv_results_') == (mode == 'whole-step' and called)
    assert public.estimator is good


@pytest.mark.parametrize('mode', ['write', 'whole-step', 'read'])
@pytest.mark.parametrize('use_inverse', [False, True])
@pytest.mark.parametrize('layout', ['bare', 'pipeline', 'inherited-pipeline'])
def test_frozen_target_regressor_uses_its_fitted_inverse(use_inverse, layout, mode):
    from sklearn.compose import TransformedTargetRegressor
    from sklearn.preprocessing import FunctionTransformer
    from sklearn.tree import DecisionTreeRegressor

    search, X, y, good, public, inner, _, _ = _transfer_search('invoked-callable', 'grid', mode, 2, False)
    keywords = search.param_grid[1]['model'][0].named_steps['choose'].kw_args

    def inverse(values, *, map_values):
        return public.predict(map_values(values)).reshape(-1, 1)

    transform = FunctionTransformer(check_inverse=False)
    if use_inverse:
        transform.set_params(inverse_func=inverse, inv_kw_args=keywords)
    if layout != 'bare':
        class InheritedPipeline(Pipeline):
            pass

        pipeline = Pipeline if layout == 'pipeline' else InheritedPipeline
        transform = pipeline([('mapping', transform), ('identity', FunctionTransformer())])
    model = TransformedTargetRegressor(regressor=DecisionTreeRegressor(random_state=12),
                                       transformer=transform, check_inverse=False).fit(X, y)
    if not use_inverse:
        # The forward function served during training; fitted prediction only inverts.
        fitted = model.transformer_.named_steps['mapping'] if layout != 'bare' else model.transformer_
        fitted.set_params(func=inverse, kw_args=keywords)
    search.param_grid[1]['model'] = [FrozenEstimator(model)]
    search.error_score = 1.

    message = _dynamic_benchmark_fit_error(mode, use_inverse)
    if message is not None:
        with pytest.raises(ValueError, match=message):
            _fit_with_deadline(search, X, y)
        assert not hasattr(search, 'cv_results_') and not hasattr(inner, 'cv_results_')
    else:
        _fit_with_deadline(search, X, y)
        np.testing.assert_array_equal(search.cv_results_['mean_test_score'], [.75, 1.])
        assert search.best_index_ == 1
        assert hasattr(inner, 'cv_results_') == (use_inverse and mode == 'whole-step')
    assert public.estimator is good


@pytest.mark.parametrize('mode', ['write', 'whole-step', 'read'])
@pytest.mark.parametrize('used', [True, False])
@pytest.mark.parametrize('layout', ['direct', 'stored-rows'])
def test_fitted_estimator_delegates_through_its_selected_attribute(mode, used, layout):
    from sklearn.base import BaseEstimator, ClassifierMixin, MetaEstimatorMixin

    search, X, y, good, public, inner, _, _ = _transfer_search('invoked-callable', 'grid', mode, 2, False)
    transform = search.param_grid[1]['model'][0].named_steps['choose']

    class DelegatingClassifier(ClassifierMixin, BaseEstimator):
        def fit(self, rows, labels):
            self.classes_ = public.classes_
            return self

        def predict(self, rows):
            return self.selected_.predict(rows)

    class StoredRows(MetaEstimatorMixin, DelegatingClassifier):
        def predict(self, rows):
            return self.selected_rows[0]['predictor'].predict(rows)

    candidate = (StoredRows() if layout == 'stored-rows' else DelegatingClassifier()).fit(X, y)
    pipeline = Pipeline([('map', 'passthrough'), ('predictor', public)]).fit(X, y)
    pipeline.set_params(map=transform)
    candidate.selected_ = pipeline if used else public
    candidate.discarded_ = public if used else pipeline
    if layout == 'stored-rows':
        candidate.selected_rows = [{'predictor': candidate.selected_}]
        del candidate.selected_
        candidate.discarded_ = [{'predictor': candidate.discarded_}]
    search.param_grid[1]['model'] = [FrozenEstimator(candidate)]
    message = _dynamic_benchmark_fit_error(mode, used)
    if message is not None:
        with pytest.raises(ValueError, match=message):
            _fit_with_deadline(search, X, y)
        assert not hasattr(search, 'cv_results_') and not hasattr(inner, 'cv_results_')
    else:
        _fit_with_deadline(search, X, y)
        for field in ('split0_test_score', 'split1_test_score', 'mean_test_score'):
            np.testing.assert_array_equal(search.cv_results_[field], [.75, 1.])
        assert search.best_index_ == 1 and hasattr(inner, 'cv_results_') == (mode == 'whole-step' and used)
    assert public.estimator is good


@pytest.mark.parametrize('estimator', [True, False], ids=['estimator', 'duck'])
@pytest.mark.parametrize('storage', ['inherited', 'override', 'instance', 'slot', 'hidden-slot',
                                     'property', 'shadowed-descriptor'])
def test_fitted_field_uses_its_effective_storage_and_selected_operation(storage, estimator):
    from sklearn.base import BaseEstimator
    from dwd import _threaded_pipeline as threaded

    class Marker:
        def transform(self, rows):
            return rows

    selected, sibling, hidden = Marker(), Marker(), Marker()
    stages = ({'prepare': selected, 'unused': sibling}, {'prepare': sibling})
    discarded = ({'prepare': hidden},)

    class Reader(BaseEstimator if estimator else object):
        def predict(self, rows):
            return self.stages[0]['prepare'].transform(rows)

    class Base(Reader):
        stages = discarded

    class Slotted(Reader):
        __slots__ = ('stages',)

    class NonData:
        def __get__(self, instance, owner):
            raise AssertionError('the shadowed descriptor was invoked')

    if storage == 'inherited':
        Base.stages = stages
        class Derived(Base):
            pass
        reader = Derived()
    elif storage == 'override':
        class Override(Base):
            pass
        Override.stages = stages
        reader = Override()
    elif storage == 'instance':
        reader = Base()
        reader.stages = stages
    elif storage == 'slot':
        reader = Slotted()
        reader.stages = stages
        reader.__dict__['stages'] = discarded
    elif storage == 'hidden-slot':
        class HiddenSlot(Slotted):
            pass
        HiddenSlot.stages = stages
        reader = HiddenSlot()
        Slotted.stages.__set__(reader, discarded)
    elif storage == 'property':
        class Property(Base):
            @property
            def stages(self):
                return self.backing
        reader = Property()
        reader.backing = stages
        reader.__dict__['stages'] = discarded
    else:
        class Shadowed(Base):
            stages = NonData()
        reader = Shadowed()
        reader.stages = stages

    token = threaded._MODEL_RESPONSES.set((('predict',),))
    try:
        delegates = []
        assert not list(threaded._provider_transformers(reader, (), fitted_only=True, fitted_delegates=delegates))
    finally:
        threaded._MODEL_RESPONSES.reset(token)
    assert delegates == [(selected, (('transform',),))]


def test_fitted_class_field_can_select_a_duck_provider_directly():
    from sklearn.preprocessing import StandardScaler
    from dwd import _threaded_pipeline as threaded

    class Provider:
        stages = (StandardScaler(), StandardScaler())

        def apply(self, rows):
            return self.stages[1].transform(rows)

    class Reader:
        provider = Provider()

        def predict(self, rows):
            return self.provider.apply(rows)

    for receiver, operation, child, child_operation in (
            (Reader(), 'predict', Reader.provider, 'apply'),
            (Reader.provider, 'apply', Provider.stages[1], 'transform')):
        token = threaded._MODEL_RESPONSES.set(((operation,),))
        try:
            delegates = []
            assert not list(threaded._provider_transformers(receiver, (), fitted_only=True, fitted_delegates=delegates))
        finally:
            threaded._MODEL_RESPONSES.reset(token)
        assert delegates == [(child, ((child_operation,),))]


def test_opaque_fitted_field_keeps_the_effective_class_collection():
    from sklearn.preprocessing import StandardScaler
    from dwd import _threaded_pipeline as threaded

    class Reader:
        def predict(self, rows):
            stages = getattr(self, self.field_name)
            return stages[0].transform(rows)

    class Base(Reader):
        stages = (StandardScaler(),)
        field_name = 'stages'

    class Derived(Base):
        stages = (StandardScaler(), StandardScaler())

    token = threaded._MODEL_RESPONSES.set((('predict',),))
    try:
        delegates = []
        assert not list(threaded._provider_transformers(Derived(), (), fitted_only=True, fitted_delegates=delegates))
    finally:
        threaded._MODEL_RESPONSES.reset(token)
    assert {id(child) for child, _ in delegates} == {id(child) for child in Derived.stages}


@pytest.mark.parametrize('use', ['mapping', 'method', 'call'])
def test_selected_transformer_data_is_visible_independently_of_transform(use):
    from sklearn.base import BaseEstimator
    from sklearn.preprocessing import FunctionTransformer
    from dwd import _threaded_pipeline as threaded

    mapper = FunctionTransformer(kw_args={'label': 'observed'})
    class Reader(BaseEstimator):
        def read_mapping(self):
            return self.chosen_['current'].kw_args

        def read_method(self):
            return self.chosen_['current'].transform

        def call(self, rows):
            return self.chosen_['current'].transform(rows)

    model = Reader()
    model.chosen_ = {'current': mapper}
    selected = {'mapping': 'read_mapping', 'method': 'read_method', 'call': 'call'}[use]
    token = threaded._MODEL_RESPONSES.set(((selected,),))
    try:
        delegates = []
        exposed = list(threaded._provider_transformers(model, (), fitted_only=True, fitted_delegates=delegates))
    finally:
        threaded._MODEL_RESPONSES.reset(token)
    assert (mapper in exposed) == (use != 'call')
    assert any(child is mapper for child, _ in delegates)


@pytest.mark.parametrize('mode', ['write', 'whole-step', 'read'])
@pytest.mark.parametrize('layout', ['dictionary', 'mixed-rows', 'discarded'])
def test_fitted_container_checks_its_selected_provider(layout, mode):
    from sklearn.base import BaseEstimator, ClassifierMixin

    search, X, y, good, public, inner, _, _ = _transfer_search('invoked-callable', 'grid', mode, 2, False)
    transform = search.param_grid[1]['model'][0].named_steps['choose']

    class Prepare:
        def apply(self, rows, mapper=transform):
            return mapper.transform(rows)

    class Identity:
        def apply(self, rows):
            return rows

    class Classification(ClassifierMixin, BaseEstimator):
        def fit(self, rows, labels):
            self.classes_ = public.classes_
            return self

        def predict(self, rows):
            return public.predict(self.actions_['prepare'].apply(rows))

    class StoredRows(Classification):
        def predict(self, rows):
            return public.predict(self.actions_[0]['prepare'].apply(rows))

    model = (StoredRows() if layout == 'mixed-rows' else Classification()).fit(X, y)
    actions = {'prepare': Identity() if layout == 'discarded' else Prepare(), 'unused': Prepare()}
    model.actions_ = [actions, public] if layout == 'mixed-rows' else actions
    search.param_grid[1]['model'] = [FrozenEstimator(model)]
    search.error_score = 1.
    active = layout != 'discarded'
    message = _dynamic_benchmark_fit_error(mode, active, write_match='kw_args.*map_values.*shared FrozenEstimator')
    if message is not None:
        with pytest.raises(ValueError, match=message):
            _fit_with_deadline(search, X, y)
        assert not hasattr(search, 'cv_results_') and not hasattr(inner, 'cv_results_')
    else:
        _fit_with_deadline(search, X, y)
        for field in ('split0_test_score', 'split1_test_score', 'mean_test_score'):
            np.testing.assert_array_equal(search.cv_results_[field], [.75, 1.])
        assert search.best_index_ == 1 and hasattr(inner, 'cv_results_') == (active and mode == 'whole-step')
    assert public.estimator is good


@pytest.mark.parametrize('mode', ['write', 'whole-step', 'read'])
@pytest.mark.parametrize('selected', [True, False])
def test_fitted_multiclass_estimator_uses_its_selected_decoder(mode, selected):
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.preprocessing import LabelBinarizer
    from sklearn.tree import DecisionTreeClassifier

    search, X, y, good, public, inner, _, _ = _transfer_search('invoked-callable', 'grid', mode, 2, False)
    transform = search.param_grid[1]['model'][0].named_steps['choose']

    class Decoder(LabelBinarizer):
        def inverse_transform(self, values, threshold=None):
            rows = super().inverse_transform(values, threshold=threshold).reshape(-1, 1)
            transform.transform(rows)
            return public.predict(rows)

    model = OneVsRestClassifier(DecisionTreeClassifier(random_state=17), n_jobs=1).fit(X, y)
    setattr(model, 'label_binarizer_' if selected else 'unused_decoder_', Decoder().fit(y))
    search.param_grid[1]['model'] = [FrozenEstimator(model)]
    search.error_score = 1.
    message = _dynamic_benchmark_fit_error(mode, selected)
    if message is not None:
        with pytest.raises(ValueError, match=message):
            _fit_with_deadline(search, X, y)
        assert not hasattr(search, 'cv_results_') and not hasattr(inner, 'cv_results_')
    else:
        _fit_with_deadline(search, X, y)
        for field in ('split0_test_score', 'split1_test_score', 'mean_test_score'):
            np.testing.assert_array_equal(search.cv_results_[field], [.75, 1.])
        assert search.best_index_ == 1 and hasattr(inner, 'cv_results_') == (mode == 'whole-step' and selected)
    assert public.estimator is good


@pytest.mark.parametrize('mode', ['write', 'whole-step', 'read'])
def test_fitted_target_selector_calls_its_importance_getter(mode):
    from sklearn.base import BaseEstimator, RegressorMixin
    from sklearn.compose import TransformedTargetRegressor
    from sklearn.feature_selection import SelectFromModel, VarianceThreshold

    search, X, y, good, public, inner, _, _ = _transfer_search('invoked-callable', 'grid', mode, 2, False)
    transform = search.param_grid[1]['model'][0].named_steps['choose']

    def importances(estimator, operation=transform):
        operation.transform(X)
        return estimator.variances_

    class Predictor(RegressorMixin, BaseEstimator):
        def fit(self, rows, labels):
            self.n_features_in_ = rows.shape[1]
            return self

        def predict(self, rows):
            return public.predict(rows)

    grid = inner.param_grid
    inner.set_params(param_grid={})
    selector = SelectFromModel(VarianceThreshold(), importance_getter=importances, threshold=0.)
    model = TransformedTargetRegressor(regressor=Predictor(), transformer=selector, check_inverse=False).fit(X, y)
    previous = getattr(inner, 'cv_results_', None)
    inner.set_params(param_grid=grid)
    search.param_grid[1]['model'] = [FrozenEstimator(model)]
    message = _dynamic_benchmark_fit_error(mode, True)
    if message is not None:
        with pytest.raises(ValueError, match=message):
            _fit_with_deadline(search, X, y)
        assert not hasattr(search, 'cv_results_')
    else:
        _fit_with_deadline(search, X, y)
        for field in ('split0_test_score', 'split1_test_score', 'mean_test_score'):
            np.testing.assert_array_equal(search.cv_results_[field], [.75, 1.])
        assert search.best_index_ == 1
    assert (getattr(inner, 'cv_results_', None) is not previous) == (mode == 'whole-step' and message is None)
    assert public.estimator is good


@pytest.mark.parametrize('mode', ['write', 'whole-step', 'read'])
@pytest.mark.parametrize('shape', ['calibrated-ensemble', 'calibrated-single', 'calibrated-margin',
                                  'fitted-threshold', 'prefit-threshold'])
def test_frozen_calibration_and_threshold_use_the_selected_fitted_response(shape, mode):
    from sklearn.base import BaseEstimator, ClassifierMixin
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.metrics import log_loss
    from sklearn.model_selection import FixedThresholdClassifier, TunedThresholdClassifierCV

    search, X, y, good, public, inner, _, _ = _transfer_search('invoked-callable', 'grid', mode, 2, False)
    transform = search.param_grid[1]['model'][0].named_steps['choose']
    probability_calls = []

    class Probability(ClassifierMixin, BaseEstimator):
        def __init__(self, predictor):
            self.predictor = predictor

        def fit(self, rows, labels):
            self.classes_ = self.predictor.classes_
            return self

        def predict_proba(self, rows, operation=transform):
            probability_calls.append(True)
            rows = operation.transform(rows)
            return self.predictor.predict_proba(rows)

        def predict(self, rows):
            return self.predictor.predict(rows)

    class Margin(Probability):
        def decision_function(self, rows):
            return self.predictor.predict_proba(rows)[:, 1] - .5

    # Build genuine fitted calibration and threshold models before enabling
    # the grid under test. Calibration itself may call the selected response.
    grid = inner.param_grid
    inner.set_params(param_grid={})
    child = Margin(public) if shape == 'calibrated-margin' else Probability(public)
    expected = [.75, 1.]
    if shape.startswith('calibrated'):
        model = CalibratedClassifierCV(child, cv=2, ensemble=shape != 'calibrated-single').fit(X, y)
        assert len(model.calibrated_classifiers_) == (1 if shape == 'calibrated-single' else 2)
    else:
        fixed = FixedThresholdClassifier(child.fit(X, y), response_method='predict_proba')
        if shape == 'fitted-threshold':
            model = fixed.fit(X, y)
        else:
            # The prefit tuning path keeps the exact FixedThresholdClassifier
            # and its predict_proba delegates to the prefit constructor child.
            model = TunedThresholdClassifierCV(fixed, cv='prefit', refit=False, response_method='predict_proba',
                                               thresholds=[.25, .5, .75]).fit(X, y)
            assert model.estimator_ is fixed and not hasattr(fixed, 'estimator_')
            search.scoring = 'neg_log_loss'
            prior = search.param_grid[0]['model'][0]
            expected = [-log_loss(y, clf.predict_proba(X)) for clf in (prior, good)]
    called = True
    if shape == 'calibrated-margin':
        # Measure the installed calibrator's choice with the inner grid still
        # harmless. Releases prefer different responses when both are present.
        probability_calls.clear()
        model.predict(X)
        called = bool(probability_calls)
    previous = getattr(inner, 'cv_results_', None)
    inner.set_params(param_grid=grid)
    search.param_grid[1]['model'] = [FrozenEstimator(model)]

    message = _dynamic_benchmark_fit_error(mode, called)
    if message is not None:
        with pytest.raises(ValueError, match=message):
            _fit_with_deadline(search, X, y)
        assert not hasattr(search, 'cv_results_')
    else:
        _fit_with_deadline(search, X, y)
        for field in ('split0_test_score', 'split1_test_score', 'mean_test_score'):
            np.testing.assert_allclose(search.cv_results_[field], expected, rtol=1e-12, atol=1e-14)
        assert search.best_index_ == 1
    assert (getattr(inner, 'cv_results_', None) is not previous) == (mode == 'whole-step' and called and message is None)
    assert public.estimator is good


@pytest.mark.parametrize('mode', ['write', 'whole-step'])
@pytest.mark.parametrize('route', ['override', 'provider', 'wrapper-override', 'unused-override',
                                   'stored-scorer-operation', 'unused-stored-operation'])
def test_fitted_native_estimator_with_instance_response(route, mode):
    from types import MethodType
    from sklearn.tree import DecisionTreeClassifier

    search, X, y, good, public, inner, _, _ = _transfer_search('invoked-callable', 'grid', mode, 2, False)
    prepared = search.param_grid[1]['model'][0].named_steps['choose']
    model = DecisionTreeClassifier(random_state=17).fit(X, y)

    def prepare(rows, operation=prepared):
        return operation.transform(rows)

    def predict(self, rows):
        return public.predict(self.prepare(rows))

    class Provider:
        def transform(self, rows, operation=prepared):
            return operation.transform(rows)

    def predict_with_provider(self, rows):
        return public.predict(self.provider.transform(rows))

    def score(estimator, rows, labels):
        wrapper = estimator.named_steps['model']
        if isinstance(wrapper, FrozenEstimator):
            rows = wrapper.estimator.prepare(rows)
        return estimator.score(rows, labels)

    model.prepare = prepare
    wrapper = FrozenEstimator(model)
    if route == 'override':
        model.predict = MethodType(predict, model)
    elif route == 'wrapper-override':
        wrapper.prepare = prepare
        wrapper.predict = MethodType(predict, wrapper)
    elif route == 'provider':
        model.provider = Provider()
        model.predict = MethodType(predict_with_provider, model)
    elif route == 'unused-override':
        model.predict_proba = MethodType(predict, model)
    elif route == 'stored-scorer-operation':
        search.scoring = score
    search.param_grid[1]['model'] = [wrapper]
    called = route in ('override', 'provider', 'wrapper-override', 'stored-scorer-operation')
    message = _dynamic_benchmark_fit_error(mode, called)
    if message is not None:
        with pytest.raises(ValueError, match=message):
            _fit_with_deadline(search, X, y)
        assert not hasattr(search, 'cv_results_') and not hasattr(inner, 'cv_results_')
    else:
        _fit_with_deadline(search, X, y)
        np.testing.assert_array_equal(search.cv_results_['mean_test_score'], [.75, 1.])
        assert search.best_index_ == 1 and hasattr(inner, 'cv_results_') == (mode == 'whole-step' and called)
    assert public.estimator is good


@pytest.mark.parametrize('keep_empty', [True, False, np.bool_(True)])
def test_fitted_initial_imputer_tracks_the_installed_strategy_read(keep_empty):
    try:
        from sklearn.impute import IterativeImputer
    except ImportError:
        from sklearn.experimental import enable_iterative_imputer  # noqa: F401
        from sklearn.impute import IterativeImputer
    from sklearn.impute import _iterative
    from dwd import _threaded_pipeline as threaded

    rows = np.array([[1., np.nan], [2., 3.]])
    model = IterativeImputer(max_iter=0, keep_empty_features=keep_empty).fit(rows)
    previous = model.initial_imputer_
    calls = []

    class Initial:
        def transform(self, values):
            calls.append('transform')
            return previous.transform(values)

        def get_params(self):
            calls.append('get_params')
            return previous.get_params()

    model.initial_imputer_ = Initial()
    initial, operations = next(threaded._imputation_children(model, _iterative))
    assert initial is model.initial_imputer_
    model.transform(rows)
    assert operations == tuple((operation,) for operation in calls)


@pytest.mark.parametrize('route', ['presence', 'truth', 'descriptor'])
def test_fitted_provider_presence_check_keeps_the_selected_response(route):
    from sklearn.preprocessing import FunctionTransformer
    from dwd._threaded_pipeline import _MODEL_RESPONSES, _provider_transformers

    class Reader:
        def predict(self, rows):
            if self.operation is not None:
                return self.operation.transform(rows)
            return rows

    class Truth(Reader):
        def predict(self, rows):
            if self.operation:
                return self.operation.transform(rows)
            return rows

    class Descriptor(Reader):
        @property
        def operation(self):
            return self.stored

    transformer = FunctionTransformer(kw_args={'constant': 1})
    reader = {'presence': Reader, 'truth': Truth, 'descriptor': Descriptor}[route]()
    if route == 'descriptor':
        reader.stored = transformer
    else:
        reader.operation = transformer
    delegates = []
    token = _MODEL_RESPONSES.set((('predict',),))
    try:
        raw = list(_provider_transformers(reader, (), fitted_only=True, fitted_delegates=delegates))
    finally:
        _MODEL_RESPONSES.reset(token)
    assert any(value is transformer and methods == (('transform',),) for value, methods in delegates)
    assert any(value is transformer for value in raw) == (route != 'presence')


@pytest.mark.parametrize('mode,jobs', [('write', 2), ('whole-step', 2), ('read', 2), ('write', 1)])
@pytest.mark.parametrize('route', ['initializer', 'equality', 'discarded', 'first-imputation', 'feature-imputation'])
def test_fitted_receiver_without_a_cloning_protocol(route, mode, jobs):
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.preprocessing import FunctionTransformer

    search, rows, y, good, public, inner, _, _ = _transfer_search('invoked-callable', 'grid', mode, jobs, False)
    candidate = search.param_grid[1]['model'][0]
    mapper = candidate.named_steps['choose']
    X = rows
    if route in ('initializer', 'equality', 'discarded'):
        class Initializer:
            def __init__(self, operation=None):
                self.operation = operation

            def fit(self, features, labels):
                self.classes_ = public.classes_
                return self

            def predict_proba(self, features):
                if self.operation is not None:
                    features = self.operation.transform(features)
                return public.predict_proba(features)

        class Compared(Initializer):
            def __eq__(self, other):
                if type(other) is str and other == 'zero' and self.operation is not None:
                    self.operation.transform(rows)
                return self is other

            __hash__ = object.__hash__

            def predict_proba(self, features):
                return public.predict_proba(features)

        receiver = Compared() if route == 'equality' else Initializer()
        booster = GradientBoostingClassifier(init=receiver, n_estimators=1,
                                             learning_rate=1e-8, random_state=12).fit(X, y)
        assert booster.init_ is receiver
        if route == 'discarded':
            booster.set_params(init=Initializer(mapper))
        else:
            receiver.operation = mapper
            booster.set_params(init='zero')
        search.param_grid[1]['model'] = [FrozenEstimator(booster)]
    else:
        try:
            from sklearn.impute import IterativeImputer
        except ImportError:
            from sklearn.experimental import enable_iterative_imputer  # noqa: F401
            from sklearn.impute import IterativeImputer

        X = np.repeat(rows.astype(float), 2, axis=1)
        X[::3, 1] = np.nan
        # Older sklearn versions consult the initial imputer's parameter
        # getter when dropping empty features. This fixture needs only its
        # transform on every supported version.
        imputer = IterativeImputer(max_iter=1, skip_complete=True, keep_empty_features=True,
                                   tol=2., random_state=2).fit(X)
        class Initial:
            def transform(self, features, operation=mapper):
                operation.transform(rows)
                return previous.transform(features)

        class Feature:
            def predict(self, features, operation=mapper):
                operation.transform(rows)
                return previous.predict(features)

        if route == 'first-imputation':
            previous = imputer.initial_imputer_
            imputer.initial_imputer_ = receiver = Initial()
        else:
            entry = imputer.imputation_sequence_[0]
            previous, receiver = entry.estimator, Feature()
            imputer.imputation_sequence_[0] = entry._replace(estimator=receiver)
        assert not hasattr(receiver, 'fit')
        candidate.set_params(choose=Pipeline([('impute', FrozenEstimator(imputer)),
                                              ('first', FunctionTransformer(lambda data: data[:, :1]))]))
    assert not hasattr(receiver, 'get_params')
    active = route != 'discarded'
    message = _dynamic_benchmark_fit_error(mode, active and jobs == 2)
    if message is not None:
        with pytest.raises(ValueError, match=message):
            _fit_with_deadline(search, X, y)
        assert not hasattr(search, 'cv_results_') and not hasattr(inner, 'cv_results_')
        assert public.estimator is good
    else:
        _fit_with_deadline(search, X, y)
        mutated = active and mode == 'write' and jobs == 1
        expected = [.75, .75] if mutated else [.75, 1.]
        for field in ('split0_test_score', 'split1_test_score', 'mean_test_score'):
            np.testing.assert_array_equal(search.cv_results_[field], expected)
        assert search.best_index_ == (0 if mutated else 1)
        assert np.array_equal(search.predict(X), y) != mutated
        assert (public.estimator is good) != mutated
        assert hasattr(inner, 'cv_results_') == (active and mode != 'read')


@pytest.mark.parametrize('mode', ['write', 'whole-step'])
@pytest.mark.parametrize('route', ['active', 'discarded', 'class-equality', 'unused-instance', 'truth'])
def test_fitted_gradient_boosting_compares_its_actual_initializer(route, mode):
    from sklearn.base import BaseEstimator, ClassifierMixin
    from sklearn.ensemble import GradientBoostingClassifier

    search, X, y, good, public, inner, _, _ = _transfer_search('invoked-callable', 'grid', mode, 2, False)
    operation = search.param_grid[1]['model'][0].named_steps['choose']

    class Truth:
        def __bool__(self, inspect=operation):
            inspect.transform(X)
            return False

    class Initializer(ClassifierMixin, BaseEstimator):
        def __init__(self, comparison=None):
            self.comparison = comparison

        def __eq__(self, other):
            if type(other) is str and other == 'zero' and self.comparison is not None:
                self.comparison.transform(X)
            return self is other

        __hash__ = object.__hash__

        def fit(self, rows, labels):
            self.classes_ = public.classes_
            return self

        def predict_proba(self, rows):
            return public.predict_proba(rows)

    class TruthInitializer(Initializer):
        def __eq__(self, other):
            if type(other) is str and other == 'zero' and self.comparison is not None:
                return self.comparison
            return self is other

        __hash__ = object.__hash__

    initial = TruthInitializer() if route == 'truth' else Initializer()
    booster = GradientBoostingClassifier(init=initial, n_estimators=1, learning_rate=1e-8,
                                         random_state=12).fit(X, y)
    active = route in ('active', 'class-equality', 'truth')
    if active:
        booster.init_.comparison = Truth() if route == 'truth' else operation
        booster.set_params(init='zero')
    if route == 'class-equality':
        booster.init_.__eq__ = lambda other: False
    elif route == 'unused-instance':
        booster.init_.__eq__ = lambda other: operation.transform(X)
    elif route == 'discarded':
        booster.set_params(init=Initializer(operation))
    search.param_grid[1]['model'] = [FrozenEstimator(booster)]
    message = _dynamic_benchmark_fit_error(mode, active)
    if message is not None:
        with pytest.raises(ValueError, match=message):
            _fit_with_deadline(search, X, y)
        assert not hasattr(search, 'cv_results_')
    else:
        _fit_with_deadline(search, X, y)
        for field in ('split0_test_score', 'split1_test_score', 'mean_test_score'):
            np.testing.assert_array_equal(search.cv_results_[field], [.75, 1.])
        assert search.best_index_ == 1
        np.testing.assert_array_equal(search.predict(X), y)
    assert hasattr(inner, 'cv_results_') == (active and mode == 'whole-step' and message is None)
    assert public.estimator is good


@pytest.mark.parametrize('mode', ['write', 'whole-step'])
@pytest.mark.parametrize('route', ['initial', 'indicator', 'triplet', 'posterior', 'record', 'opaque-record',
                                   'pipeline', 'unused-method', 'template', 'empty'])
def test_fitted_iterative_imputer_checks_the_predictors_in_its_sequence(route, mode):
    from dataclasses import dataclass
    from types import MethodType
    from sklearn.preprocessing import FunctionTransformer
    try:
        from sklearn.impute import IterativeImputer
    except ImportError:
        from sklearn.experimental import enable_iterative_imputer  # noqa: F401
        from sklearn.impute import IterativeImputer

    search, rows, y, good, public, inner, _, _ = _transfer_search('invoked-callable', 'grid', mode, 2, False)
    candidate = search.param_grid[1]['model'][0]
    operation = candidate.named_steps['choose']
    X = np.repeat(rows.astype(float), 2, axis=1)
    X[::3, 1] = np.nan
    imputer = IterativeImputer(max_iter=0 if route == 'empty' else 1, skip_complete=True, tol=2.,
                               sample_posterior=route == 'posterior', add_indicator=route == 'indicator',
                               random_state=2).fit(X)
    reads = []
    if route in ('empty', 'template'):
        if route == 'empty':
            assert not imputer.imputation_sequence_
        imputer.estimator = Pipeline([('mapping', operation), ('model', public)])
    else:
        record = imputer.imputation_sequence_[0]
        assert record.feat_idx == 1
        if route == 'pipeline':
            fitted = Pipeline([('mapping', operation), ('model', record.estimator)])
            imputer.imputation_sequence_[0] = record._replace(estimator=fitted)
        else:
            target = {'initial': imputer.initial_imputer_, 'indicator': imputer.indicator_}.get(route, record.estimator)
            method = ('transform' if route in ('initial', 'indicator') else
                      'score' if route == 'unused-method' else 'predict')
            original = getattr(target, method)

            def response(self, features, **kwargs):
                reads.append(kwargs.get('return_std', False))
                operation.transform(rows)
                return original(features, **kwargs)

            setattr(target, method, MethodType(response, target))
            if route == 'record':
                @dataclass
                class Record:
                    feat_idx: int
                    neighbor_feat_idx: object
                    estimator: object

                imputer.imputation_sequence_ = [Record(*record)]
            elif route == 'opaque-record':
                class Computed:
                    feat_idx, neighbor_feat_idx = record[:2]

                    @property
                    def estimator(self):
                        reads.append('descriptor')
                        return record.estimator

                imputer.imputation_sequence_ = [Computed()]
    candidate.set_params(choose=Pipeline([('fill', FrozenEstimator(imputer)),
                                          ('first', FunctionTransformer(lambda value: value[:, :1]))]))
    called = route not in ('unused-method', 'template', 'empty', 'opaque-record')
    message = ('cannot verify whether a nested fit' if route == 'opaque-record' else
               _dynamic_benchmark_fit_error(mode, called))
    if message is not None:
        with pytest.raises(ValueError, match=message):
            _fit_with_deadline(search, X, y)
        assert not reads and not hasattr(search, 'cv_results_')
    else:
        _fit_with_deadline(search, X, y)
        for field in ('split0_test_score', 'split1_test_score', 'mean_test_score'):
            np.testing.assert_array_equal(search.cv_results_[field], [.75, 1.])
        assert search.best_index_ == 1
        np.testing.assert_array_equal(search.predict(X), y)
        if reads:
            assert all(value == (route == 'posterior') for value in reads)
    assert hasattr(inner, 'cv_results_') == (called and mode == 'whole-step' and message is None)
    assert public.estimator is good


@pytest.mark.parametrize('mode', ['write', 'whole-step'])
@pytest.mark.parametrize('route', ['classifier', 'regressor', 'constructor', 'initial-label', 'first-validation',
                                   'later-validation', 'stage-predict'])
def test_fitted_gradient_boosting_checks_initializer_and_first_tree(route, mode):
    from types import MethodType
    from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
    from sklearn.preprocessing import FunctionTransformer

    search, X, y, good, public, inner, _, _ = _transfer_search('invoked-callable', 'grid', mode, 2, False)
    operation = search.param_grid[1]['model'][0].named_steps['choose']
    initial = Pipeline([('prepare', FunctionTransformer()), ('model', public)])
    kind = GradientBoostingRegressor if route == 'regressor' else GradientBoostingClassifier
    booster = kind(init=initial, n_estimators=2, learning_rate=1e-8, random_state=12).fit(X, y)
    expected = [.75, 1.]
    if route in ('classifier', 'regressor'):
        booster.init_.set_params(prepare=operation)
        booster.set_params(init='zero')
        if route == 'regressor':
            search.scoring, expected = 'neg_mean_squared_error', [-.25, 0.]
    elif route == 'constructor':
        booster.set_params(init=Pipeline([('prepare', operation), ('model', public)]))
    else:
        child = booster.init_ if route == 'initial-label' else booster.estimators_[int(route == 'later-validation'), 0]
        method = '_validate_X_predict' if route.endswith('validation') else 'predict'
        original = getattr(child, method)

        def response(self, rows, **kwargs):
            return original(operation.transform(rows), **kwargs)

        setattr(child, method, MethodType(response, child))
    search.param_grid[1]['model'] = [FrozenEstimator(booster)]
    called = route in ('classifier', 'regressor', 'first-validation')
    message = _dynamic_benchmark_fit_error(mode, called)
    if message is not None:
        with pytest.raises(ValueError, match=message):
            _fit_with_deadline(search, X, y)
        assert not hasattr(search, 'cv_results_')
    else:
        _fit_with_deadline(search, X, y)
        for field in ('split0_test_score', 'split1_test_score', 'mean_test_score'):
            np.testing.assert_allclose(search.cv_results_[field], expected, atol=1e-14)
        assert search.best_index_ == 1
        np.testing.assert_allclose(search.predict(X), y, atol=1e-7)
    assert hasattr(inner, 'cv_results_') == (called and mode == 'whole-step' and message is None)
    assert public.estimator is good


@pytest.mark.parametrize('mode', ['write', 'whole-step'])
@pytest.mark.parametrize('route', ['classifier-predict', 'classifier-proba', 'probability-scorer', 'default-score',
                                   'regressor-predict', 'regressor-proba', 'template', 'first-validation',
                                   'custom-forest', 'custom-scorer'])
def test_fitted_forest_calls_its_selected_tree_response(route, mode):
    from types import MethodType
    from sklearn.ensemble import ExtraTreesRegressor, RandomForestClassifier

    search, X, y, good, public, inner, _, _ = _transfer_search('invoked-callable', 'grid', mode, 2, False)
    operation = search.param_grid[1]['model'][0].named_steps['choose']
    regressor = route.startswith('regressor')
    forest = (ExtraTreesRegressor if regressor else RandomForestClassifier)(n_estimators=2, random_state=21).fit(X, y)
    tree = forest.estimator_ if route == 'template' else forest.estimators_[0]
    method = ('_support_missing_values' if route == 'first-validation' else
              'predict_proba' if route in ('regressor-proba', 'classifier-proba', 'default-score', 'template')
              else 'predict')
    original = getattr(tree, method, None)

    def response(self, rows, **kwargs):
        return original(operation.transform(rows), **kwargs)

    setattr(tree, method, MethodType(response, tree))
    expected = [.75, 1.]
    if regressor:
        search.scoring = 'neg_mean_squared_error'
        expected = [-.25, 0.]
    elif route == 'probability-scorer':
        search.scoring = 'roc_auc'
        expected = [.5, 1.]
    elif route == 'default-score':
        search.scoring = None
    elif route == 'custom-forest':
        def predict(self, rows):
            return self.estimators_[0].predict(rows)
        forest.predict = MethodType(predict, forest)
    elif route == 'custom-scorer':
        def score(model, rows, labels):
            member = model.named_steps['model']
            if isinstance(member, FrozenEstimator):
                return np.mean(member.estimators_[0].predict(rows) == labels)
            return model.score(rows, labels)
        search.scoring = score
    search.param_grid[1]['model'] = [FrozenEstimator(forest)]
    called = route in ('classifier-proba', 'default-score', 'regressor-predict', 'first-validation',
                       'custom-forest', 'custom-scorer')
    message = _dynamic_benchmark_fit_error(mode, called)
    if message is not None:
        with pytest.raises(ValueError, match=message):
            _fit_with_deadline(search, X, y)
        assert not hasattr(search, 'cv_results_')
    else:
        _fit_with_deadline(search, X, y)
        for field in ('split0_test_score', 'split1_test_score', 'mean_test_score'):
            np.testing.assert_allclose(search.cv_results_[field], expected)
        assert search.best_index_ == 1
        np.testing.assert_array_equal(search.predict(X), y)
    assert hasattr(inner, 'cv_results_') == (mode == 'whole-step' and called and message is None)
    assert public.estimator is good


@pytest.mark.parametrize('mode', ['write', 'whole-step'])
@pytest.mark.parametrize('use', ['read', 'transform', 'forward-state'])
def test_fitted_forest_provider_checks_only_what_the_selected_method_reads(use, mode):
    from sklearn.ensemble import RandomForestClassifier

    search, X, y, good, public, inner, _, _ = _transfer_search('invoked-callable', 'grid', mode, 2, False)
    saved = search.param_grid[1]['model'][0].named_steps['choose']

    class Reader:
        def run(self, rows, stored=saved):
            return rows

    class Writer:
        def run(self, rows, stored=saved):
            return stored.transform(rows)

    class Forest(RandomForestClassifier):
        def __init__(self, provider):
            super().__init__(n_estimators=2, random_state=13)
            self.provider = provider

        def predict_proba(self, rows):
            return public.predict_proba(self.provider.run(rows))

    def forward(state, rows):
        return public.predict_proba(state['provider'].run(rows))

    class Forward(Forest):
        def predict_proba(self, rows):
            return forward(self.__dict__, rows)

    model_type = Forward if use == 'forward-state' else Forest
    model = model_type(Reader() if use == 'read' else Writer()).fit(X, y)
    search.param_grid[1]['model'] = [FrozenEstimator(model)]
    message = _dynamic_benchmark_fit_error(mode, use != 'read')
    if message is not None:
        with pytest.raises(ValueError, match=message):
            _fit_with_deadline(search, X, y)
        assert not hasattr(search, 'cv_results_') and not hasattr(inner, 'cv_results_')
    else:
        _fit_with_deadline(search, X, y)
        np.testing.assert_array_equal(search.cv_results_['mean_test_score'], [.75, 1.])
        assert search.best_index_ == 1 and hasattr(inner, 'cv_results_') == (mode == 'whole-step' and use != 'read')
    assert public.estimator is good


def test_threaded_search_accepts_scipy_distribution_transform():
    from scipy.stats import norm
    from sklearn.preprocessing import FunctionTransformer

    X = np.tile([-2., -1., 1., 2.], 8).reshape(-1, 1)
    y = (X[:, 0] > 0).astype(int)
    def search(jobs):
        steps = [('cdf', FunctionTransformer(norm.cdf)), ('model', KernMD())]
        return GridSearchCV(Pipeline(steps), {'model__kernel': ['linear', 'rbf']},
                            cv=2, scoring='accuracy', error_score='raise', n_jobs=jobs)

    reference = search(1).fit(X, y)
    fitted = search(2)
    _fit_with_deadline(fitted, X, y)
    for name in ('split0_test_score', 'split1_test_score', 'rank_test_score'):
        np.testing.assert_array_equal(fitted.cv_results_[name], reference.cv_results_[name])
    assert fitted.best_params_ == reference.best_params_
    np.testing.assert_array_equal(fitted.predict(X), reference.predict(X))


@pytest.mark.parametrize('wrapped', [False, True])
def test_bound_native_function_keeps_its_receiver_available_for_inspection(wrapped):
    from functools import partial
    from types import MethodType
    from dwd import _threaded_pipeline as threaded

    rows = [1, 2, 3]
    size = MethodType(partial(len) if wrapped else len, rows)
    inputs = {}
    threaded._record_callable_inputs(size, inputs, set())
    assert inputs[id(rows)] is rows
    assert size() == 3


@pytest.mark.parametrize('operation,replace_step', [
    (op, replace) for op in ('fit', 'transform', 'predict', 'unused') for replace in (False, True)
] + [('private-fit', False), ('serial-fit', False), ('local-fit', False), ('local-fit', True),
     ('local-read', False), ('unused-local', False)])
def test_scorer_with_a_benchmark_search(operation, replace_step):
    from sklearn.dummy import DummyClassifier
    from sklearn.metrics import make_scorer
    from sklearn.preprocessing import FunctionTransformer
    from sklearn.tree import DecisionTreeClassifier

    y = np.tile([0, 0, 0, 1], 8)
    X = y[:, None]
    tree = DecisionTreeClassifier(random_state=0).fit(X, y)
    class FoldLocal(FrozenEstimator):
        def __sklearn_clone__(self):
            return type(self)(self.estimator)

    public = FoldLocal(tree) if operation == 'private-fit' else FrozenEstimator(tree)
    reference = FrozenEstimator(DummyClassifier(strategy='most_frequent').fit(X, y))
    benchmark = GridSearchCV(Pipeline([('model', public)]), {'model': [reference]},
                             scoring='accuracy', cv=2, n_jobs=1, error_score='raise')
    if operation in ('predict', 'local-read'):
        benchmark.fit(X, y)
    if not replace_step:
        benchmark.set_params(param_grid={'model__estimator': [reference]})

    def fit_benchmark(actual, predicted, *, comparison):
        comparison.fit(actual[:, None], actual)
        return np.mean(predicted == actual) - comparison.best_score_

    def local_fit(actual, predicted, *, comparison):
        class ReferenceScore:
            def __call__(self):
                return comparison.fit(actual[:, None], actual).best_score_

        return np.mean(predicted == actual) - ReferenceScore()()

    def local_read(actual, predicted, *, comparison):
        class ReferenceScore:
            def __call__(self):
                return np.mean(comparison.predict(actual[:, None]) == actual)

        return np.mean(predicted == actual) - ReferenceScore()()

    def unused_local(actual, predicted, *, comparison):
        class ReferenceScore:
            def __call__(self):
                return comparison.fit(actual[:, None], actual).best_score_

        return np.mean(predicted == actual)

    def benchmark_predictions(rows, inner=benchmark):
        inner.fit(rows, rows[:, 0])
        return inner.predict(rows)

    def transform_benchmark(actual, predicted, *, comparison):
        return np.mean(predicted == actual) - np.mean(comparison.transform(actual[:, None]) == actual)

    def predict_benchmark(actual, predicted, *, comparison):
        return np.mean(predicted == actual) - np.mean(comparison.predict(actual[:, None]) == actual)

    def ignore_benchmark(actual, predicted, *, comparison):
        return np.mean(predicted == actual)

    metrics = {'fit': fit_benchmark, 'private-fit': fit_benchmark, 'serial-fit': fit_benchmark,
               'transform': transform_benchmark, 'predict': predict_benchmark, 'unused': ignore_benchmark,
               'local-fit': local_fit, 'local-read': local_read, 'unused-local': unused_local}
    comparison = FunctionTransformer(benchmark_predictions) if operation == 'transform' else benchmark
    scorer = make_scorer(metrics[operation], comparison=comparison)
    search = GridSearchCV(Pipeline([('model', public)]), {'model': [reference, public]},
                          cv=KFold(2), n_jobs=1 if operation == 'serial-fit' else 2,
                          pre_dispatch=1, scoring=scorer, error_score=np.nan)
    if operation == 'serial-fit':
        _fit_with_deadline(search, X, y)
        np.testing.assert_array_equal(search.cv_results_['mean_test_score'], [0., 0.])
        assert search.best_index_ == 0 and public.estimator is reference
        return
    dynamic_benchmark = operation == 'local-fit' and not hasattr(sys, 'monitoring')
    if dynamic_benchmark or operation in ('fit', 'transform', 'local-fit') and not replace_step:
        with pytest.raises(ValueError, match='shared FrozenEstimator'):
            _fit_with_deadline(search, X, y)
        assert not hasattr(benchmark, 'cv_results_')
    else:
        _fit_with_deadline(search, X, y)
        scores = [.75, 1.] if operation in ('unused', 'unused-local') else [0., .25]
        for column in ('split0_test_score', 'split1_test_score'):
            np.testing.assert_array_equal(search.cv_results_[column], scores)
        assert search.best_index_ == 1
    assert public.estimator is tree


def test_scorer_checks_an_aliased_transformer_once_and_rechecks_changed_keywords(monkeypatch):
    from dwd import _threaded_pipeline as threaded

    search, _, _, good, public, inner, _, _ = _transfer_search('invoked-callable', 'grid', 'write', 2, False)
    transformer = search.param_grid[1]['model'][0].named_steps['choose']
    writer = transformer.kw_args
    transformer.kw_args = {'map_values': lambda rows: rows}

    def metric(actual, predicted, *, first=transformer, second=transformer):
        return np.mean(first.transform(actual) == second.transform(predicted))

    checked = []
    original = threaded._check_scoring_transformer

    def observe(argument, operation, ancestors):
        if argument is transformer:
            checked.append(argument)
        return original(argument, operation, ancestors)

    monkeypatch.setattr(threaded, '_check_scoring_transformer', observe)
    threaded._check_scoring_inputs(metric, {}, 2, (), None)
    assert checked == [transformer]
    transformer.kw_args = writer
    with pytest.raises(ValueError, match='shared FrozenEstimator'):
        threaded._check_scoring_inputs(metric, {}, 2, (), None)
    assert checked == [transformer, transformer]
    assert public.estimator is good and not hasattr(inner, 'cv_results_')


@pytest.mark.parametrize('mode', ['write', 'whole-step'])
@pytest.mark.parametrize('route', ['outer', 'alias', 'inner', 'fitted-score', 'fitted-predict', 'multimetric',
                                   'default', 'replaced', 'unused', 'bound-method', 'partial', 'direct-scorer',
                                   'positional-only'])
def test_scorer_checks_its_own_stored_transformer(route, mode):
    from functools import partial
    from sklearn.metrics import accuracy_score, make_scorer

    search, X, y, good, public, inner, _, _ = _transfer_search('invoked-callable', 'grid', mode, 2, False)
    candidate = search.param_grid[1]['model'][0]
    saved = candidate.named_steps['choose']

    def identity(rows, *, map_values):
        return rows

    def metric(actual, predicted, *, configured=saved):
        if configured is not None:
            configured.kw_args['map_values'](actual.reshape(-1, 1))
        return accuracy_score(actual, predicted)

    def ignore(actual, predicted, *, configured):
        return accuracy_score(actual, predicted)

    def positional_metric(benchmark, predicted, /, **options):
        labels = np.tile([0, 0, 0, 1], len(predicted) // 4)
        options['benchmark'].kw_args['map_values'](labels[:, None])
        return accuracy_score(labels, predicted)

    class Metric:
        def __init__(self, operation):
            self.operation = operation

        def score(self, actual, predicted):
            return metric(actual, predicted, configured=self.operation)

    def direct(model, rows, labels, operation=saved):
        operation.kw_args['map_values'](rows)
        return model.score(rows, labels)

    if route == 'alias':
        saved.set_params(func=identity)
    else:
        candidate.set_params(choose='passthrough')
    scorer = make_scorer(metric, configured=saved)
    if route == 'positional-only':
        scorer = make_scorer(positional_metric, benchmark=saved)
    elif route == 'default':
        scorer = make_scorer(metric)
    elif route == 'replaced':
        scorer = make_scorer(metric, configured=None)
    elif route == 'unused':
        scorer = make_scorer(ignore, configured=saved)
    elif route == 'bound-method':
        scorer = make_scorer(Metric(saved).score)
    elif route == 'partial':
        scorer = make_scorer(partial(metric, configured=saved))
    elif route == 'direct-scorer':
        scorer = direct
    if route == 'inner':
        search.param_grid[1]['model'] = [GridSearchCV(candidate, {}, cv=2, n_jobs=1, scoring=scorer)]
    elif route in ('fitted-score', 'fitted-predict'):
        original = saved.kw_args['map_values']
        saved.kw_args['map_values'] = lambda rows: rows
        fitted = GridSearchCV(candidate, {}, scoring=scorer, n_jobs=1, cv=2).fit(X, y)
        saved.kw_args['map_values'] = original
        search.param_grid[1]['model'] = [FrozenEstimator(fitted)]
        search.scoring = None if route == 'fitted-score' else 'accuracy'
    elif route == 'multimetric':
        search.scoring = {'ordinary': lambda est, rows, labels: est.score(rows, labels), 'with_input': scorer}
        search.refit = 'with_input'
    else:
        search.scoring = scorer

    called = route not in ('unused', 'replaced', 'fitted-predict')
    message = _dynamic_benchmark_fit_error(mode, called)
    if message is not None:
        with pytest.raises(ValueError, match=message):
            _fit_with_deadline(search, X, y)
        assert not hasattr(search, 'cv_results_') and not hasattr(inner, 'cv_results_')
    else:
        _fit_with_deadline(search, X, y)
        key = 'mean_test_with_input' if route == 'multimetric' else 'mean_test_score'
        np.testing.assert_array_equal(search.cv_results_[key], [.75, 1.])
        assert search.best_index_ == 1 and hasattr(inner, 'cv_results_') == (called and mode == 'whole-step')
    assert public.estimator is good


@pytest.mark.parametrize('mode', ['write', 'whole-step'])
@pytest.mark.parametrize('route', ['native-keyword', 'wrapper-target'])
def test_accuracy_scorer_rechecks_changed_inputs_before_threaded_fit(route, mode, monkeypatch):
    from functools import wraps
    from sklearn.metrics import accuracy_score, make_scorer
    from dwd import _threaded_pipeline as guard

    search, X, y, good, public, inner, _, _ = _transfer_search('invoked-callable', 'grid', mode, 2, False)
    candidate = search.param_grid[1]['model'][0]
    saved = candidate.named_steps['choose']
    candidate.set_params(choose='passthrough')
    walked = []
    original = guard._scoring_transformers

    def record(*args, **kwargs):
        walked.append(True)
        yield from original(*args, **kwargs)

    monkeypatch.setattr(guard, '_scoring_transformers', record)

    def metric(actual, predicted, *, configured=None):
        if configured is not None:
            configured.kw_args['map_values'](actual.reshape(-1, 1))
        return accuracy_score(actual, predicted)

    @wraps(accuracy_score)
    def wrapped(*args, **kwargs):
        return metric(*args, **kwargs)

    scorer = make_scorer(accuracy_score, normalize=True) if route == 'native-keyword' else make_scorer(wrapped)
    search.scoring = scorer
    _fit_with_deadline(search, X, y)
    assert not walked
    np.testing.assert_array_equal(search.cv_results_['mean_test_score'], [.75, 1.])

    if route == 'native-keyword':
        search.scoring = make_scorer(metric, configured=saved)
    else:
        # The wrapper still advertises the original sklearn signature.
        metric.__kwdefaults__['configured'] = saved
    previous = search.cv_results_
    message = _dynamic_benchmark_fit_error(mode, True)
    if message is not None:
        with pytest.raises(ValueError, match=message):
            _fit_with_deadline(search, X, y)
        assert search.cv_results_ is previous and not hasattr(inner, 'cv_results_')
    else:
        _fit_with_deadline(search, X, y)
        assert hasattr(inner, 'cv_results_') and search.best_index_ == 1
    assert walked and public.estimator is good


@pytest.mark.parametrize('mode', ['write', 'whole-step'])
@pytest.mark.parametrize('route', ['request', 'replace-with-reader', 'alias-multimetric', 'replace-multimetric'])
def test_scorer_checks_routed_transformer_metadata(route, mode):
    from sklearn import config_context
    from sklearn.metrics import accuracy_score, make_scorer

    search, X, y, good, public, inner, _, _ = _transfer_search('invoked-callable', 'grid', mode, 2, False)
    candidate = search.param_grid[1]['model'][0]
    saved = candidate.named_steps['choose']
    candidate.set_params(choose='passthrough')

    def metric(actual, predicted, *, configured=None):
        if configured is not None and configured is not False:
            configured.kw_args['map_values'](actual.reshape(-1, 1))
        return accuracy_score(actual, predicted)

    with config_context(enable_metadata_routing=True), parallel_config(backend='threading'):
        replaced = route in ('replace-with-reader', 'replace-multimetric')
        multi = route in ('alias-multimetric', 'replace-multimetric')
        with_input = {'configured': saved} if replaced else {}
        scorer = make_scorer(metric, **with_input)
        scorer.set_score_request(configured='payload' if multi else True)
        search.scoring = scorer
        if multi:
            search.scoring = {'ordinary': make_scorer(accuracy_score), 'with_input': scorer}
            search.refit = 'with_input'
        arguments = {'payload' if multi else 'configured': False if replaced else saved}
        message = _dynamic_benchmark_fit_error(mode, not replaced)
        if message is not None:
            with pytest.raises(ValueError, match=message):
                fit_shared_fold_search(search, X, y, **arguments)
            assert not hasattr(search, 'cv_results_') and not hasattr(inner, 'cv_results_')
        else:
            fit_shared_fold_search(search, X, y, **arguments)
            assert search.best_index_ == 1 and hasattr(inner, 'cv_results_') == (mode == 'whole-step' and not replaced)
    assert public.estimator is good


@pytest.mark.parametrize('mode', ['write', 'whole-step'])
@pytest.mark.parametrize('route', ['refit', 'refit-holder', 'fit-holder'])
def test_raw_transformer_given_to_application_keeps_its_keyword_factory(route, mode):
    from dataclasses import dataclass
    from sklearn.base import BaseEstimator, TransformerMixin
    from sklearn.preprocessing import FunctionTransformer

    search, X, y, good, public, inner, _, _ = _transfer_search('invoked-callable', 'grid', mode, 2, False)
    candidate = search.param_grid[1]['model'][0]

    class Factory:
        def __new__(cls, rows, model=inner):
            model.fit(rows, rows[:, 0])
            return rows

    def consume(rows, *, build):
        return build(rows)

    transformer = FunctionTransformer(consume, kw_args={'build': Factory})

    @dataclass
    class Owner:
        transformer: object
        peer: object = None

    class UsesOwner(TransformerMixin, BaseEstimator):
        def __init__(self, owner):
            self.owner = owner

        def fit(self, rows, labels):
            self.owner.transformer.transform(rows)
            return self

        def transform(self, rows):
            return rows

    if route == 'refit':
        candidate.set_params(choose=transformer)
    else:
        owner = Owner(transformer)
        owner.peer = owner
        candidate.set_params(choose=UsesOwner(owner))
    if route != 'fit-holder':
        # The fold evaluates the replacement. Refit receives the original
        # model in the row and can still execute the discarded transformer.
        search.param_grid[1]['model__choose'] = [FunctionTransformer()]

        def choose_result(results):
            raw = results['params'][1]['model'].named_steps['choose']
            (raw if route == 'refit' else raw.owner.transformer).transform(X)
            return 1

        search.refit = choose_result

    if mode == 'write':
        with pytest.raises(ValueError, match='shared FrozenEstimator'):
            _fit_with_deadline(search, X, y)
        assert not hasattr(inner, 'cv_results_') and not hasattr(search, 'cv_results_')
    else:
        _fit_with_deadline(search, X, y)
        np.testing.assert_array_equal(search.cv_results_['mean_test_score'], [.75, 1.])
        assert search.best_index_ == 1 and hasattr(inner, 'cv_results_')
    assert public.estimator is good


@pytest.mark.parametrize('mode', ['write', 'whole-step', 'ignored'])
@pytest.mark.parametrize('route', ['getitem', 'descriptor', 'iteration', 'constructor', 'allocation', 'metaclass', 'partial'])
@pytest.mark.parametrize('nested', [False, True], ids=['direct', 'in-collection'])
def test_keyword_provider_uses_its_actual_python_operations(route, mode, nested):
    from functools import partial

    grid_mode = 'write' if mode == 'ignored' else mode
    search, X, y, good, public, inner, _, _ = _transfer_search('invoked-callable', 'grid', grid_mode, 2, False)
    transformer = search.param_grid[1]['model'][0].named_steps['choose']

    def run(values, model=inner):
        model.fit(values, values[:, 0])
        return values

    if route in ('getitem', 'descriptor'):
        if route == 'getitem':
            class Mapping:
                def __getitem__(self, key):
                    assert key == 'transform'
                    return run
        else:
            class ItemAccess:
                def __get__(self, instance, owner):
                    return lambda key: run

            class Mapping:
                __getitem__ = ItemAccess()

        provider = Mapping()

        def consume(values, *, provider):
            return provider['transform'](values)
    elif route == 'iteration':
        class Steps:
            def __iter__(self):
                return iter((run,))

        provider = Steps()

        def consume(values, *, provider):
            for step in provider:
                values = step(values)
            return values
    elif route == 'partial':
        class Step:
            def apply(self, values, model=inner):
                model.fit(values, values[:, 0])
                return values

        provider = Step()

        def apply_step(values, *, provider):
            return provider.apply(values)

        def forward(values, *, provider, operation):
            return operation(values, provider=provider)

        consume = partial(forward, operation=apply_step)
    else:
        if route == 'constructor':
            class Factory:
                def __init__(self, values):
                    run(values)
        elif route == 'allocation':
            class Factory:
                def __new__(cls, values):
                    run(values)
                    return object.__new__(cls)
        else:
            class Meta(type):
                def __call__(cls, values):
                    run(values)
                    return object()

            class Factory(metaclass=Meta):
                pass
        provider = Factory

        def consume(values, *, provider):
            provider(values)
            return values

    if nested:
        operation = consume
        provider = {'steps': (provider,)}

        def consume(values, *, provider):
            return operation(values, provider=provider['steps'][0])

    if mode == 'ignored':
        def consume(values, *, provider):
            return values

    transformer.set_params(func=consume, kw_args={'provider': provider})
    if mode == 'write':
        with pytest.raises(ValueError, match='provider.*could.*shared FrozenEstimator'):
            _fit_with_deadline(search, X, y)
        assert not hasattr(search, 'cv_results_') and not hasattr(inner, 'cv_results_')
    else:
        _fit_with_deadline(search, X, y)
        np.testing.assert_array_equal(search.cv_results_['mean_test_score'], [.75, 1.])
        assert search.best_index_ == 1 and hasattr(inner, 'cv_results_') == (mode == 'whole-step')
    assert public.estimator is good


@pytest.mark.parametrize('mode', ['write', 'whole-step', 'replace'])
@pytest.mark.parametrize('route', ['direct', 'partial', 'custom-transformer'])
def test_factory_as_transformer_function_or_subclass_keyword(route, mode):
    from functools import partial
    from sklearn.preprocessing import FunctionTransformer

    search, X, y, good, public, inner, _, _ = _transfer_search(
        'invoked-callable', 'grid', 'write' if mode == 'replace' else mode, 2, False)

    class Factory:
        def __new__(cls, rows):
            inner.fit(rows, rows[:, 0])
            return rows

    if route == 'custom-transformer':
        class Transform(FunctionTransformer):
            def transform(self, rows):
                return self.kw_args['provider'](rows)

        transformer = Transform(kw_args={'provider': Factory})
    else:
        transformer = FunctionTransformer(func=partial(Factory) if route == 'partial' else Factory)
    search.param_grid[1]['model'][0].set_params(choose=transformer)
    if mode == 'replace':
        search.param_grid[1]['model__choose'] = [FunctionTransformer()]
    if mode == 'write':
        with pytest.raises(ValueError, match='could.*shared FrozenEstimator'):
            _fit_with_deadline(search, X, y)
        assert not hasattr(inner, 'cv_results_') and not hasattr(search, 'cv_results_')
    else:
        _fit_with_deadline(search, X, y)
        np.testing.assert_array_equal(search.cv_results_['mean_test_score'], [.75, 1.])
        assert search.best_index_ == 1 and hasattr(inner, 'cv_results_') == (mode == 'whole-step')
    assert public.estimator is good


@pytest.mark.parametrize('mode', ['write', 'whole-step', 'ignored'])
@pytest.mark.parametrize('route', ['partial', 'namespace', 'dataclass', 'slot', 'named', 'methodcaller',
                                    'class-field', 'bound-lookup'])
def test_supplied_keyword_data_keeps_its_effective_python_members(route, mode):
    from dataclasses import dataclass
    from functools import partial
    from operator import methodcaller
    from types import SimpleNamespace

    search, X, y, good, public, inner, _, _ = _transfer_search(
        'invoked-callable', 'grid', 'write' if mode == 'ignored' else mode, 2, False)

    class Factory:
        def __new__(cls, values, enabled=True):
            if enabled:
                inner.fit(values, values[:, 0])
            return values

    if route in ('named', 'methodcaller'):
        class Provider:
            def run(self, values, owner=inner):
                owner.fit(values, values[:, 0])
                return values

        provider = Provider()

        def consume(values, *, provider):
            if route == 'methodcaller':
                return methodcaller('run', values)(provider)
            return getattr(provider, 'run')(values)
    elif route == 'bound-lookup':
        class Provider:
            lookup = {'apply': Factory}.get

        provider = Provider()

        def consume(values, *, provider):
            return provider.lookup('apply')(values)
    elif route == 'partial':
        provider = partial(Factory, enabled=True)

        def consume(values, *, provider):
            return provider(values)
    else:
        if route == 'namespace':
            provider = SimpleNamespace(make=Factory)
        elif route == 'dataclass':
            @dataclass
            class Settings:
                make: object

            provider = Settings(Factory)
        elif route == 'slot':
            class Settings:
                __slots__ = ('make',)

            provider = Settings()
            provider.make = Factory
        else:
            class Settings:
                make = Factory

            provider = Settings()

        def consume(values, *, provider):
            return getattr(provider, 'make')(values)

    if mode == 'ignored':
        def consume(values, *, provider):
            return values

    search.param_grid[1]['model'][0].named_steps['choose'].set_params(func=consume, kw_args={'provider': provider})
    if mode == 'write':
        with pytest.raises(ValueError, match='provider.*could.*shared FrozenEstimator'):
            _fit_with_deadline(search, X, y)
        assert not hasattr(search, 'cv_results_') and not hasattr(inner, 'cv_results_')
    else:
        _fit_with_deadline(search, X, y)
        np.testing.assert_array_equal(search.cv_results_['mean_test_score'], [.75, 1.])
        assert search.best_index_ == 1 and hasattr(inner, 'cv_results_') == (mode == 'whole-step')
    assert public.estimator is good


@pytest.mark.parametrize('mode', ['write', 'whole-step', 'ignored'])
@pytest.mark.parametrize('route', ['frozen', 'raw-template', 'fitted-winner', 'special', 'metaclass', 'super',
                                   'dynamic-super', 'forward-super', 'meta-super', 'wrapped-super', 'closure-super'])
def test_keyword_recipients_use_the_stored_model_and_dispatched_method(route, mode):
    search, X, y, good, public, inner, _, _ = _transfer_search(
        'invoked-callable', 'grid', 'write' if mode == 'ignored' else mode, 2, False)

    def run(values, owner=inner):
        owner.fit(values, values[:, 0])
        return values

    if route == 'fitted-winner':
        grid = inner.param_grid
        inner.set_params(param_grid={})
        fitted = GridSearchCV(inner, {}, cv=2, n_jobs=1).fit(X, y)
        fitted.best_estimator_.set_params(param_grid=grid)
        provider = FrozenEstimator(fitted)

        def consume(values, *, provider):
            provider.estimator.best_estimator_.fit(values, values[:, 0])
            return values
    elif route in ('frozen', 'raw-template'):
        if route == 'frozen':
            grid = inner.param_grid
            inner.set_params(param_grid={}).fit(X, y)
            inner.set_params(param_grid=grid)
            provider = FrozenEstimator(inner)
        else:
            provider = GridSearchCV(inner, {'estimator': [FrozenEstimator(good)]}, cv=2, n_jobs=1)

        def consume(values, *, provider):
            provider.estimator.fit(values, values[:, 0])
            return values
    elif route == 'special':
        class Provider:
            def __getitem__(self, key):
                return run

        provider = Provider()
        provider.__getitem__ = lambda key: lambda values: values

        def consume(values, *, provider):
            return provider['transform'](values)
    elif route in ('metaclass', 'meta-super'):
        class Meta(type):
            def run(cls, values):
                return run(values)

        if route == 'meta-super':
            class Delegate(Meta):
                def run(cls, values):
                    return getattr(super(), 'run')(values)
            meta = Delegate
        else:
            meta = Meta

        class Provider(metaclass=meta):
            pass

        provider = Provider

        def consume(values, *, provider):
            return provider.run(values)
    else:
        class Base:
            def normalize(self, values):
                return run(values)

        if route == 'dynamic-super':
            class Provider(Base):
                def normalize(self, values):
                    return getattr(super(), 'normalize')(values)
        elif route == 'forward-super':
            def invoke(parent, values):
                return parent.normalize(values)

            class Provider(Base):
                def normalize(self, values):
                    return invoke(super(), values)
        elif route in ('wrapped-super', 'closure-super'):
            from functools import update_wrapper

            def decorate(operation):
                def call(self, values):
                    return operation(self, values)

                return update_wrapper(call, operation) if route == 'wrapped-super' else call

            class Provider(Base):
                @decorate
                def normalize(self, values):
                    return super().normalize(values)
        else:
            class Provider(Base):
                def normalize(self, values):
                    return super().normalize(values)

        provider = Provider()

        def consume(values, *, provider):
            return provider.normalize(values)

    if mode == 'ignored':
        def consume(values, *, provider):
            return values

    search.param_grid[1]['model'][0].named_steps['choose'].set_params(func=consume, kw_args={'provider': provider})
    if mode == 'write':
        with pytest.raises(ValueError, match='provider.*could.*shared FrozenEstimator'):
            _fit_with_deadline(search, X, y)
        assert not hasattr(search, 'cv_results_')
    else:
        _fit_with_deadline(search, X, y)
        np.testing.assert_array_equal(search.cv_results_['mean_test_score'], [.75, 1.])
        assert search.best_index_ == 1
    assert public.estimator is good


@pytest.mark.parametrize('carrier', ['dictionary', 'compound-default', 'bound-lookup', 'opaque'])
@pytest.mark.parametrize('mode', ['write', 'whole-step', 'ignored', 'read-only'])
def test_decorated_method_dispatches_through_its_used_bindings(carrier, mode):
    from functools import wraps

    search, X, y, good, public, inner, _, _ = _transfer_search(
        'invoked-callable', 'grid', 'whole-step' if mode == 'whole-step' else 'write', 2, False)

    class Base:
        def operation(self, values, owner=inner):
            owner.fit(values, values[:, 0])
            return values

    def read(self, values):
        return values

    def decorate(operation):
        selected = read if mode == 'read-only' else operation
        routes = {'default': selected}
        if carrier == 'dictionary':
            @wraps(operation)
            def call(*args):
                return routes['default'](*args)
        elif carrier == 'compound-default':
            @wraps(operation)
            def call(*args, table=[({'selected': (selected,)},)], unused=operation):
                return table[0][0]['selected'][0](*args)
        elif carrier == 'bound-lookup':
            lookup = routes.get

            @wraps(operation)
            def call(*args):
                return lookup('default')(*args)
        elif mode == 'read-only':
            @wraps(operation)
            def call(*args, unused=routes):
                return read(*args)
        else:
            class Router:
                def __getitem__(self, key):
                    return routes[key]

            router = Router()

            @wraps(operation)
            def call(*args):
                return router['default'](*args)
        return call

    class Provider(Base):
        @decorate
        def operation(self, values):
            return super().operation(values)

    def consume(values, *, provider):
        return provider.operation(values)

    if mode == 'ignored':
        def consume(values, *, provider):
            return values

    search.param_grid[1]['model'][0].named_steps['choose'].set_params(func=consume, kw_args={'provider': Provider()})
    if mode == 'write':
        with pytest.raises(ValueError, match='provider.*could.*shared FrozenEstimator'):
            _fit_with_deadline(search, X, y)
        assert not hasattr(search, 'cv_results_') and not hasattr(inner, 'cv_results_')
    else:
        _fit_with_deadline(search, X, y)
        np.testing.assert_array_equal(search.cv_results_['mean_test_score'], [.75, 1.])
        assert search.best_index_ == 1 and hasattr(inner, 'cv_results_') == (mode == 'whole-step')
    assert public.estimator is good


def _lookup_provider_operation(instance):
    return super(type(instance), instance).operation


@pytest.mark.parametrize('route,mode', [
    (route, mode) for route in ('cached-property', 'cached-method', 'custom-descriptor',
                                'dynamic-descriptor', 'external-descriptor')
    for mode in ('write', 'whole-step', 'ignored', 'read-only-override')
    if mode != 'read-only-override' or route in ('cached-property', 'cached-method', 'custom-descriptor')])
def test_keyword_descriptor_dispatch_respects_the_actual_implementation(route, mode):
    from functools import cached_property, lru_cache

    search, X, y, good, public, inner, _, _ = _transfer_search(
        'invoked-callable', 'grid', 'whole-step' if mode == 'whole-step' else 'write', 2, False)

    def write(values, owner=inner):
        owner.fit(values, values[:, 0])
        return values

    def read(values):
        return values

    class Base:
        def operation(self, function=write):
            return function

    class Descriptor:
        __slots__ = ('operation',)

        def __init__(self, operation):
            self.operation = operation

        def __get__(self, instance, owner):
            return self.operation(instance)

    class DynamicDescriptor(Descriptor):
        def __get__(self, instance, owner):
            return getattr(self, 'operation')(instance)

    class ExternalDescriptor(Descriptor):
        def __get__(self, instance, owner):
            return _lookup_provider_operation(instance)

    if route == 'cached-method':
        decorate = lru_cache(maxsize=2)

        def consume(values, *, provider):
            return provider.operation()(values)
    else:
        Base.operation = property(Base.operation)
        decorate = {'cached-property': cached_property, 'custom-descriptor': Descriptor,
                    'dynamic-descriptor': DynamicDescriptor, 'external-descriptor': ExternalDescriptor}[route]

        def consume(values, *, provider):
            return provider.operation(values)

    class Provider(Base):
        if mode == 'read-only-override':
            @decorate
            def operation(self):
                return read
        elif route == 'cached-method':
            @decorate
            def operation(self):
                return super().operation()
        else:
            @decorate
            def operation(self):
                return super().operation

    if mode == 'ignored':
        def consume(values, *, provider):
            return values

    search.param_grid[1]['model'][0].named_steps['choose'].set_params(func=consume, kw_args={'provider': Provider()})
    if mode == 'write':
        with pytest.raises(ValueError, match='provider.*could.*shared FrozenEstimator'):
            _fit_with_deadline(search, X, y)
        assert not hasattr(search, 'cv_results_') and not hasattr(inner, 'cv_results_')
    else:
        _fit_with_deadline(search, X, y)
        np.testing.assert_array_equal(search.cv_results_['mean_test_score'], [.75, 1.])
        assert search.best_index_ == 1 and hasattr(inner, 'cv_results_') == (mode == 'whole-step')
    assert public.estimator is good


@pytest.mark.parametrize('route', ['override', 'metaclass', 'future-clone', 'direct-super', 'metadata'])
def test_inactive_estimator_state_and_shadowed_ordinary_members_preserve_the_winner(route):
    search, X, y, good, public, inner, _, _ = _transfer_search('invoked-callable', 'grid', 'write', 2, False)

    def write(receiver, values):
        inner.fit(values, values[:, 0])
        return values

    if route == 'override':
        class Base:
            normalize = write

        class Provider(Base):
            def normalize(self, values):
                return values

        provider = Provider()
    elif route == 'metadata':
        from functools import update_wrapper

        class Base:
            normalize = write

        def replaces(original):
            def read(self, values):
                return values

            return update_wrapper(read, original)

        class Provider(Base):
            @replaces
            def normalize(self, values):
                return super().normalize(values)

        provider = Provider()
    elif route == 'direct-super':
        class Unused:
            normalize = write
            other = write

        class Reader(Unused):
            def normalize(self, values):
                return values

        class Provider(Reader):
            def other(self, values):
                return values

            def normalize(self, values):
                return super().normalize(values)

        provider = Provider()
    elif route == 'metaclass':
        class Meta(type):
            normalize = write

        class Provider(metaclass=Meta):
            @classmethod
            def normalize(cls, values):
                return values

        provider = Provider
    else:
        provider = GridSearchCV(good, {}, cv=2, n_jobs=1).fit(X, y)
        provider.best_estimator_ = inner

    def consume(values, *, provider):
        if route == 'future-clone':
            # Keep pytest's assertion rewriter from handing this provider to
            # a separate formatting callback inside the application function.
            if hasattr(provider, 'best_estimator_'):
                raise AssertionError('The cloned provider retained its fitted winner.')
            return values
        return provider.normalize(values)

    search.param_grid[1]['model'][0].named_steps['choose'].set_params(func=consume, kw_args={'provider': provider})
    _fit_with_deadline(search, X, y)
    np.testing.assert_array_equal(search.cv_results_['mean_test_score'], [.75, 1.])
    assert search.best_index_ == 1 and public.estimator is good and not hasattr(inner, 'cv_results_')


def test_supplied_members_use_the_instance_override_and_skip_unrelated_virtual_subclasses():
    from abc import ABC

    search, X, y, good, public, inner, _, _ = _transfer_search('invoked-callable', 'grid', 'write', 2, False)

    class Unrelated:
        def run(self, values, owner=inner):
            owner.fit(values, values[:, 0])
            return values

    class Provider(ABC):
        run = Unrelated.run

    Provider.register(Unrelated)
    provider = Provider()
    provider.run = lambda values: values

    def consume(values, *, provider):
        return getattr(provider, 'run')(values)

    search.param_grid[1]['model'][0].named_steps['choose'].set_params(func=consume, kw_args={'provider': provider})
    _fit_with_deadline(search, X, y)
    np.testing.assert_array_equal(search.cv_results_['mean_test_score'], [.75, 1.])
    assert search.best_index_ == 1 and public.estimator is good and not hasattr(inner, 'cv_results_')


@pytest.mark.parametrize('first_is_safe', [False, True])
@pytest.mark.parametrize('case', ['instance-value', 'instance-override', 'read-only'])
def test_supplied_providers_of_one_type_keep_their_individual_operations(first_is_safe, case):
    search, X, y, good, public, inner, _, _ = _transfer_search('invoked-callable', 'grid', 'write', 2, False)

    def read(rows):
        return rows

    def write(rows):
        inner.fit(rows, rows[:, 0])
        return rows

    class Provider:
        run = staticmethod(write)

    safe, other = Provider(), Provider()
    safe.run = read
    if case == 'instance-value':
        other.run = write
    elif case == 'read-only':
        other.run = read
    providers = (safe, other) if first_is_safe else (other, safe)

    def consume(rows, *, providers):
        for provider in providers:
            rows = provider.run(rows)
        return rows

    step = search.param_grid[1]['model'][0].named_steps['choose']
    step.set_params(func=consume, kw_args={'providers': providers})
    if case == 'read-only':
        _fit_with_deadline(search, X, y)
        np.testing.assert_array_equal(search.cv_results_['mean_test_score'], [.75, 1.])
        assert search.best_index_ == 1
    else:
        with pytest.raises(ValueError, match='providers.*could.*shared FrozenEstimator'):
            _fit_with_deadline(search, X, y)
        assert not hasattr(search, 'cv_results_')
    assert public.estimator is good and not hasattr(inner, 'cv_results_')


@pytest.mark.parametrize('mode', ['write', 'whole-step', 'ignored'])
@pytest.mark.parametrize('route', ['nested-super', 'type', 'nested-alias', 'class-method', 'consumer', 'consumer-list',
                                   'qualified-type', 'forward-receiver'])
def test_keyword_provider_lexical_ancestor_and_runtime_class_dispatch(route, mode):
    search, X, y, good, public, inner, _, _ = _transfer_search(
        'invoked-callable', 'grid', 'write' if mode == 'ignored' else mode, 2, False)

    def write(rows, model=inner):
        model.fit(rows, rows[:, 0])
        return rows

    if route == 'nested-super':
        class Base:
            def operate(self, rows):
                return write(rows)

        class Provider(Base):
            def operate(self, rows):
                def from_parent():
                    return super(__class__, self).operate(rows)
                return from_parent()
    else:
        class Base:
            def __init__(self, rows=None):
                if rows is not None:
                    write(rows)

        if route == 'type':
            class Provider(Base):
                def operate(self, rows):
                    type(self)(rows)
                    return rows
        elif route == 'qualified-type':
            class Provider(Base):
                def operate(self, rows):
                    import builtins
                    builtins.type(self)(rows)
                    return rows
        elif route == 'forward-receiver':
            def construct(receiver, rows):
                type(receiver)(rows)
                return rows

            class Provider(Base):
                def operate(self, rows):
                    return construct(self, rows)
        elif route == 'nested-alias':
            class Provider(Base):
                def operate(self, rows, kind=type):
                    def make():
                        kind(self)(rows)
                    make()
                    return rows
        elif route == 'class-method':
            class Provider(Base):
                @classmethod
                def operate(cls, rows):
                    cls(rows)
                    return rows
        else:
            Provider = Base

    if mode == 'ignored':
        def consume(rows, *, supplied):
            return rows
    elif route == 'consumer':
        def consume(rows, *, supplied):
            type(supplied)(rows)
            return rows
    elif route == 'consumer-list':
        def consume(rows, *, supplied):
            type(supplied[0])(rows)
            return rows
    else:
        def consume(rows, *, supplied):
            return supplied.operate(rows)

    supplied = [Provider()] if route == 'consumer-list' else Provider()
    search.param_grid[1]['model'][0].named_steps['choose'].set_params(func=consume, kw_args={'supplied': supplied})
    if mode == 'write':
        with pytest.raises(ValueError, match='supplied.*shared FrozenEstimator'):
            _fit_with_deadline(search, X, y)
        assert not hasattr(search, 'cv_results_') and not hasattr(inner, 'cv_results_')
    else:
        _fit_with_deadline(search, X, y)
        for fold in range(2):
            np.testing.assert_array_equal(search.cv_results_[f'split{fold}_test_score'], [.75, 1.])
        assert search.best_index_ == 1 and hasattr(inner, 'cv_results_') == (mode == 'whole-step')
    assert public.estimator is good


@pytest.mark.parametrize('other_factory', [False, True])
def test_ordinary_keyword_reader_leaves_its_unused_constructor_dormant(other_factory):
    search, X, y, good, public, inner, _, _ = _transfer_search('invoked-callable', 'grid', 'write', 2, False)

    def identity(rows):
        return rows

    class Reader:
        def __init__(self, rows=None, model=inner):
            if rows is not None:
                model.fit(rows, rows[:, 0])

        def read(self, rows, operation=identity):
            return operation(rows)

    class Settings:
        pass

    if other_factory:
        def consume(rows, *, supplied, other):
            type(other)()
            return supplied.read(rows)
    else:
        def consume(rows, *, supplied, other):
            return supplied.read(rows)

    search.param_grid[1]['model'][0].named_steps['choose'].set_params(
        func=consume, kw_args={'supplied': Reader(), 'other': Settings()})
    _fit_with_deadline(search, X, y)
    for fold in range(2):
        np.testing.assert_array_equal(search.cv_results_[f'split{fold}_test_score'], [.75, 1.])
    assert search.best_index_ == 1 and public.estimator is good and not hasattr(inner, 'cv_results_')

    def score(estimator, rows, labels):
        fitted = estimator.named_steps['model']
        if isinstance(fitted, Pipeline):
            provider = fitted.named_steps['choose'].kw_args['supplied']
            type(provider)(rows)
        return np.mean(estimator.predict(rows) == labels)

    search.set_params(scoring=score, error_score=1)
    with pytest.raises(ValueError, match='shared FrozenEstimator'):
        _fit_with_deadline(search, X, y)
    assert public.estimator is good and not hasattr(inner, 'cv_results_')


@pytest.mark.parametrize('mode', ['write', 'whole-step', 'ignored'])
@pytest.mark.parametrize('route', ['instance-base', 'instance-mro', 'lexical-class', 'consumer-super', 'supplied-class',
                                   'forwarded', 'base-constructor', 'masked-namespace', 'ordinary'])
def test_supplied_receiver_can_select_a_shadowed_ancestor(route, mode):
    search, X, y, good, public, inner, _, _ = _transfer_search(
        'invoked-callable', 'grid', 'write' if mode == 'ignored' else mode, 2, False)

    class Mask(type):
        @property
        def operation(cls):
            return lambda rows: rows

    class Base(metaclass=Mask if route == 'masked-namespace' else type):
        def __init__(self, rows=None, model=inner if route == 'base-constructor' else None):
            if rows is not None and model is not None:
                model.fit(rows, rows[:, 0])

        if route in ('instance-base', 'instance-mro'):
            def operation(self, rows, model=inner):
                model.fit(rows, rows[:, 0])
                return rows
        else:
            @staticmethod
            def operation(rows, model=inner if route != 'base-constructor' else None):
                if model is not None:
                    model.fit(rows, rows[:, 0])
                return rows

    class Reader(Base):
        def __init__(self):
            pass

        @staticmethod
        def operation(rows):
            return rows

    if route == 'instance-base':
        class Provider(Reader):
            def select(self, rows):
                return type(self).__base__.__base__.operation(self, rows)
    elif route == 'instance-mro':
        class Provider(Reader):
            def select(self, rows):
                return type(self).mro()[2].operation(self, rows)
    elif route == 'lexical-class':
        class Provider(Reader):
            def select(self, rows):
                def select_parent():
                    return __class__.__mro__[2].operation(rows)
                return select_parent()
    else:
        Provider = Reader

    if mode == 'ignored':
        def consume(rows, *, supplied):
            return rows
    elif route == 'consumer-super':
        def consume(rows, *, supplied):
            return super(type(supplied), supplied).operation(rows)
    elif route == 'supplied-class':
        def consume(rows, *, supplied):
            return supplied.mro()[1].operation(rows)
    elif route == 'forwarded':
        def apply(receiver, rows):
            return type(receiver).__bases__[0].operation(rows)

        def consume(rows, *, supplied):
            return apply(supplied, rows)
    elif route == 'base-constructor':
        def consume(rows, *, supplied):
            type(supplied).__base__.__init__(supplied, rows)
            return rows
    elif route == 'masked-namespace':
        def consume(rows, *, supplied):
            return type(supplied).__base__.__dict__['operation'].__func__(rows)
    elif route == 'ordinary':
        def consume(rows, *, supplied):
            return supplied.operation(rows)
    else:
        def consume(rows, *, supplied):
            return supplied.select(rows)

    step = search.param_grid[1]['model'][0].named_steps['choose']
    step.set_params(func=consume, kw_args={'supplied': Provider if route == 'supplied-class' else Provider()})
    if route != 'ordinary' and mode == 'write':
        with pytest.raises(ValueError, match='supplied.*shared FrozenEstimator'):
            _fit_with_deadline(search, X, y)
        assert not hasattr(search, 'cv_results_') and not hasattr(inner, 'cv_results_')
    else:
        _fit_with_deadline(search, X, y)
        for fold in range(2):
            np.testing.assert_array_equal(search.cv_results_[f'split{fold}_test_score'], [.75, 1.])
        assert search.best_index_ == 1 and hasattr(inner, 'cv_results_') == (route != 'ordinary' and mode == 'whole-step')
    assert public.estimator is good


@pytest.mark.parametrize('route', ['member-class', 'member-instance', 'type-slot', 'bound-method', 'namespace', 'dict-get', 'nested'])
@pytest.mark.parametrize('mode', ['write', 'whole-step', 'ordinary', 'ignored'])
def test_supplied_ancestor_dispatch_follows_the_selected_stored_value(route, mode):
    from types import SimpleNamespace

    search, X, y, good, public, inner, _, _ = _transfer_search(
        'invoked-callable', 'grid', 'whole-step' if mode == 'whole-step' else 'write', 2, False)

    class Base:
        __slots__ = ()

        @staticmethod
        def operate(rows, owner=inner):
            owner.fit(rows, rows[:, 0])
            return rows

    class Reader(Base):
        @staticmethod
        def operate(rows):
            return rows

    if route == 'type-slot':
        class Provider(Base):
            __slots__ = ('implementation',)

            def operate(self, rows):
                return rows

            if mode == 'ordinary':
                def select(self, rows):
                    return self.operate(rows)
            else:
                def select(self, rows):
                    return self.implementation.__base__.operate(rows)
        supplied = Provider()
        supplied.implementation = Provider
    elif route == 'bound-method':
        if mode == 'ordinary':
            class Provider(Reader):
                def select(self, rows):
                    return self.operate(rows)
        else:
            class Provider(Base):
                def read(self, rows):
                    return rows

                def select(self, rows):
                    return self.read.__self__.__class__.__base__.operate(rows)
        supplied = Provider()
    elif route.startswith('member-'):
        class Provider:
            def __init__(self, implementation):
                self.implementation = implementation

            if mode == 'ordinary':
                def select(self, rows):
                    return self.implementation.operate(rows)
            elif route == 'member-class':
                def select(self, rows):
                    return self.implementation.__base__.operate(rows)
            else:
                def select(self, rows):
                    return self.implementation.__class__.__base__.operate(rows)
        supplied = Provider(Reader if route == 'member-class' else Reader())
    elif route == 'namespace':
        supplied = SimpleNamespace(selected=Reader())
    elif route == 'nested':
        supplied = SimpleNamespace(options={'selected': Reader()})
    else:
        supplied = {'selected': Reader()}

    if mode == 'ignored':
        def consume(rows, *, supplied):
            return rows
    elif route in ('member-class', 'member-instance', 'type-slot', 'bound-method'):
        def consume(rows, *, supplied):
            return supplied.select(rows)
    else:
        if mode == 'ordinary' and route == 'namespace':
            def consume(rows, *, supplied):
                selected = getattr(supplied, 'selected')
                return selected.operate(rows)
        elif mode == 'ordinary' and route == 'dict-get':
            def consume(rows, *, supplied):
                selected = supplied.get('selected')
                return selected.operate(rows)
        elif mode == 'ordinary':
            def consume(rows, *, supplied):
                selected = supplied.options['selected']
                return selected.operate(rows)
        elif route == 'namespace':
            def consume(rows, *, supplied):
                selected = getattr(supplied, 'selected')
                return super(type(selected), selected).operate(rows)
        elif route == 'dict-get':
            def consume(rows, *, supplied):
                selected = supplied.get('selected')
                return super(type(selected), selected).operate(rows)
        else:
            def consume(rows, *, supplied):
                def apply():
                    selected = supplied.options['selected']
                    return type(selected).__base__.operate(rows)
                return apply()

    search.param_grid[1]['model'][0].named_steps['choose'].set_params(func=consume, kw_args={'supplied': supplied})
    if mode == 'write':
        with pytest.raises(ValueError, match='supplied.*shared FrozenEstimator'):
            _fit_with_deadline(search, X, y)
        assert not hasattr(search, 'cv_results_') and not hasattr(inner, 'cv_results_')
    else:
        _fit_with_deadline(search, X, y)
        for fold in range(2):
            np.testing.assert_array_equal(search.cv_results_[f'split{fold}_test_score'], [.75, 1.])
        assert search.best_index_ == 1 and hasattr(inner, 'cv_results_') == (mode == 'whole-step')
    assert public.estimator is good


@pytest.mark.parametrize('use_writer', [False, True])
def test_literal_provider_selection_keeps_sibling_class_scopes_separate(use_writer):
    from types import SimpleNamespace

    search, X, y, good, public, inner, _, _ = _transfer_search('invoked-callable', 'grid', 'write', 2, False)

    class Write:
        @staticmethod
        def operation(rows, owner=inner):
            owner.fit(rows, rows[:, 0])
            return rows

    class Read:
        @staticmethod
        def operation(rows):
            return rows

    class Safe(Write):
        operation = staticmethod(Read.operation)

    class Plain(Read):
        pass

    def consume(rows, *, supplied):
        table = supplied.options
        selected = table.get('active')
        return super(type(selected), selected).operation(rows)

    providers = {'active': Safe() if use_writer else Plain(), 'other': Safe()}
    step = search.param_grid[1]['model'][0].named_steps['choose']
    step.set_params(func=consume, kw_args={'supplied': SimpleNamespace(options=providers)})
    if use_writer:
        with pytest.raises(ValueError, match='supplied.*shared FrozenEstimator'):
            _fit_with_deadline(search, X, y)
    else:
        _fit_with_deadline(search, X, y)
        for fold in range(2):
            np.testing.assert_array_equal(search.cv_results_[f'split{fold}_test_score'], [.75, 1.])
        assert search.best_index_ == 1
    assert public.estimator is good and not hasattr(inner, 'cv_results_')


@pytest.mark.parametrize('stored', ['positional', 'keyword', 'closure', 'unused'])
@pytest.mark.parametrize('use_ancestor', [False, True])
def test_provider_method_checks_the_actual_stored_binding(stored, use_ancestor):
    from dwd._threaded_pipeline import _fit_objects_in_storage
    from sklearn.preprocessing import FunctionTransformer

    marker = FunctionTransformer(kw_args={'marker': 1})

    class Base:
        @staticmethod
        def read(rows, sentinel=marker):
            return rows

    class Reader(Base):
        @staticmethod
        def read(rows):
            return rows

    class Empty:
        @staticmethod
        def read(rows):
            return rows

    class Other(Empty):
        read = staticmethod(Reader.read)

    positional = Reader if stored == 'positional' else Other
    keyword = Reader if stored == 'keyword' else Other
    captured = Reader() if stored == 'closure' else Other()

    class Provider:
        if use_ancestor:
            def apply(self, rows, first=positional, *, second=keyword, unused=Reader):
                return first.__base__.read(second.__base__.read(type(captured).__base__.read(rows)))
        else:
            def apply(self, rows, first=positional, *, second=keyword, unused=Reader):
                return first.read(second.read(captured.read(rows)))

    rows = object()
    provider = Provider()
    assert provider.apply(rows) is rows
    found = list(_fit_objects_in_storage([provider], False, future=True, capabilities=True, find_transformers=True))
    assert any(value is marker for value in found) == (use_ancestor and stored != 'unused')


@pytest.mark.parametrize('binding', ['method', 'partial-position', 'partial-keyword', 'varargs', 'kwargs', 'wrapped'])
@pytest.mark.parametrize('use_ancestor', [False, True])
def test_stored_callable_binds_its_real_receiver_and_partial_arguments(binding, use_ancestor):
    from functools import partial
    from types import MethodType
    from dwd._threaded_pipeline import _method_implementations, _record_callable_inputs

    class Base:
        def read(self, rows):
            return rows

    class Selection(Base):
        pass

    selected = Selection()
    unrelated = Selection()
    if use_ancestor:
        def operate(implementation, rows):
            return super(type(implementation), implementation).read(rows)

        def sequence(*items):
            selected = items[0]
            return type(selected).__base__

        def mapping(**items):
            selected = items.get('active')
            return type(selected).__base__
    else:
        def operate(implementation, rows):
            return implementation.read(rows)

        def sequence(*items):
            return items[0].read(None)

        def mapping(**items):
            return items.get('active').read(None)

    target = partial(operate, selected)

    def wrapped(rows):
        return target(rows)

    callable_value = {'method': MethodType(operate, selected), 'partial-position': target,
                      'partial-keyword': partial(operate, implementation=selected),
                      'varargs': partial(sequence, selected, unrelated),
                      'kwargs': partial(mapping, active=selected, other=unrelated), 'wrapped': wrapped}[binding]
    exposed = {}
    if binding == 'wrapped':
        assert operate in list(_method_implementations(wrapped, raw_inputs=exposed, inspected_calls=set()))
    else:
        _record_callable_inputs(callable_value, exposed, set())
    assert (id(selected) in exposed) == use_ancestor
    assert id(unrelated) not in exposed


def test_stored_callable_namespace_read_includes_its_actual_defaults():
    from dwd._threaded_pipeline import _record_callable_inputs

    selected = object()

    def collect(rows, *, choice=selected):
        return locals()

    exposed = {}
    _record_callable_inputs(collect, exposed, set())
    assert list(exposed.values()) == [selected]


@pytest.mark.parametrize('use_ancestor', [False, True])
def test_provider_local_retains_a_selected_dictionary_value_across_a_loop(use_ancestor):
    from dwd._threaded_pipeline import _consumer_class_paths, _record_class_inputs

    if use_ancestor:
        def consume(rows, *, provider):
            selected = None
            while True:
                if selected is not None:
                    return super(type(selected), selected).read(rows)
                selected = provider.get('active')
    else:
        def consume(rows, *, provider):
            selected = None
            while True:
                if selected is not None:
                    return selected.read(rows)
                selected = provider.get('active')

    selected = object()
    other = object()
    exposed = {}
    paths = _consumer_class_paths(consume, 'provider')
    _record_class_inputs({'active': selected, 'other': other}, paths, exposed)
    assert (id(selected) in exposed) == use_ancestor
    assert id(other) not in exposed


@pytest.mark.parametrize(('site', 'record'), [
    pytest.param('outer-task', 'callback', id='outer-task', marks=requires_callbacks),
    pytest.param('redirected-task', 'callback', id='redirected-task', marks=requires_callbacks),
    pytest.param('nested-task', 'callback', id='nested-task', marks=requires_callbacks),
    pytest.param('pipeline-setup', 'callback', id='pipeline-setup', marks=requires_callbacks),
    pytest.param('nested-refit', 'event', id='nested-refit'),
    pytest.param('outer-task', 'none', id='outer-task-no-publication', marks=requires_callbacks),
    pytest.param('pipeline-setup', 'event', id='pipeline-setup-event', marks=requires_callbacks),
])
@pytest.mark.parametrize('replace_step', [False, True])
def test_fold_callback_or_refit_uses_an_independent_benchmark(site, record, replace_step):
    from sklearn.dummy import DummyClassifier
    from sklearn.metrics import make_scorer
    from sklearn.tree import DecisionTreeClassifier

    y = np.tile([0, 0, 0, 1], 8)
    X = y[:, None]
    tree = DecisionTreeClassifier(random_state=0).fit(X, y)
    public = FrozenEstimator(tree)
    reference = FrozenEstimator(DummyClassifier(strategy='most_frequent').fit(X, y))
    benchmark = GridSearchCV(Pipeline([('model', public)]),
                             {'model' if replace_step else 'model__estimator': [reference]},
                             scoring='accuracy', cv=2, n_jobs=1)
    calls = []

    class Task(FitCallback):
        def __init__(self, comparison):
            self.comparison = comparison

        def on_fit_task_begin(self, estimator, context, *, X=None, y=None):
            if context.task_name == 'candidate-split-evaluation':
                calls.append(self)
                self.comparison.fit(X, y)

    class RedirectedTask(FitCallback):
        __init__ = Task.__init__
        record = Task.on_fit_task_begin

        def __getattribute__(self, name):
            if name == 'on_fit_task_begin':
                return self.record
            return super().__getattribute__(name)

    class Setup(FitCallback):
        def setup(self, estimator, context):
            calls.append(self)
            benchmark.fit(X, y)

    class FixedTask(Task):
        def on_fit_task_begin(self, estimator, context, *, X=None, y=None):
            if context.task_name == 'candidate-split-evaluation':
                self.comparison.fit(X, y)

    class EventSetup(FitCallback):
        def setup(self, estimator, context):
            calls.append('setup')
            benchmark.fit(X, y)

    def choose(results, comparison=benchmark):
        calls.append('selection')
        comparison.fit(X, y)
        return 0

    def above_majority(actual, predicted):
        return np.mean(predicted == actual) - np.mean(actual == 0)

    base = Pipeline([('model', public)])
    nested = GridSearchCV(base, {}, cv=2, n_jobs=1, scoring='accuracy')
    outer_task = site in ('outer-task', 'redirected-task')
    if outer_task:
        estimator, choices = base, 'model'
    else:
        estimator, choices = nested, 'estimator__model'
    search = GridSearchCV(estimator, {choices: [reference, public]}, cv=2, n_jobs=2,
                          pre_dispatch=1, refit=False, scoring=make_scorer(above_majority), error_score=1)
    if site == 'nested-refit':
        callback = 'selection'
        nested.refit = choose
    elif site == 'pipeline-setup':
        callback = EventSetup() if record == 'event' else Setup()
        base.set_callbacks(callback)
    else:
        callback_type = Task
        if site == 'redirected-task':
            callback_type = RedirectedTask
        elif record == 'none':
            callback_type = FixedTask
        callback = callback_type(benchmark)
        (search if outer_task else nested).set_callbacks(callback)

    # Recording the callback makes the live benchmark reachable through
    # the shared list. On 3.11 the helper cannot guard that later use.
    published_on_311 = record == 'callback' and not hasattr(sys, 'monitoring')
    if replace_step and not published_on_311:
        _fit_with_deadline(search, X, y)
        for column in ('split0_test_score', 'split1_test_score'):
            np.testing.assert_array_equal(search.cv_results_[column], [0., .25])
        assert search.best_index_ == 1 and hasattr(benchmark, 'cv_results_')
        if record == 'none':
            assert not calls
        elif record == 'event':
            assert calls and set(calls) == {'selection' if site == 'nested-refit' else 'setup'}
        else:
            assert calls and all(value is callback for value in calls)
    else:
        with pytest.raises(ValueError, match='shared FrozenEstimator'):
            _fit_with_deadline(search, X, y)
        assert not calls
        for result in ('cv_results_', 'best_index_', 'best_estimator_'):
            assert not hasattr(benchmark, result) and not hasattr(search, result)
    assert public.estimator is tree


@requires_callbacks
def test_outer_setup_teardown_and_refit_can_run_a_serial_benchmark():
    from sklearn.dummy import DummyClassifier

    y = np.tile([0, 1], 8)
    X = y[:, None]
    predictor = FrozenEstimator(DummyClassifier().fit(X, y))
    public = FrozenEstimator(predictor)
    benchmark = GridSearchCV(Pipeline([('model', public)]), {'model__estimator': [predictor]},
                             scoring='accuracy', cv=2, n_jobs=1)
    calls = []

    class Lifecycle(FitCallback):
        def setup(self, estimator, context):
            benchmark.fit(X, y)
            calls.append('setup')

        def teardown(self, estimator, context):
            benchmark.fit(X, y)
            calls.append('teardown')

    def choose(results):
        benchmark.fit(X, y)
        calls.append('select')
        return 0

    search = GridSearchCV(DummyClassifier(), {}, cv=2, n_jobs=2, refit=choose, scoring='accuracy')
    search.set_callbacks(Lifecycle())
    _fit_with_deadline(search, X, y)
    assert calls == ['setup', 'select', 'teardown'] and search.best_index_ == 0
    assert hasattr(benchmark, 'cv_results_') and public.estimator is predictor


@requires_callbacks
def test_callback_can_ignore_a_benchmark_or_predict_with_its_fitted_winner():
    from sklearn.dummy import DummyClassifier

    y = np.tile([0, 1], 8)
    X = y[:, None]
    original = DummyClassifier().fit(X, y)
    public = FrozenEstimator(original)
    benchmark = GridSearchCV(Pipeline([('model', public)]), {}, scoring='accuracy', cv=2).fit(X, y)
    benchmark.set_params(param_grid={'model__estimator': [FrozenEstimator(original)]})

    class Events(FitCallback):
        def __init__(self, comparison):
            self.comparison = comparison
            self.seen = []

        def on_fit_task_begin(self, estimator, context, *, X=None):
            if context.task_name == 'candidate-split-evaluation':
                self.seen.append(len(X))

    class Predictions(Events):
        def on_fit_task_begin(self, estimator, context, *, X=None):
            if context.task_name == 'candidate-split-evaluation':
                self.seen.append(len(self.comparison.predict(X)))

    search = GridSearchCV(DummyClassifier(), {}, scoring='accuracy', cv=2, n_jobs=2)
    for callback in (Events(benchmark), Predictions(benchmark)):
        search.set_callbacks(callback)
        _fit_with_deadline(search, X, y)
        assert callback.seen == [8, 8] and search.best_score_ == .5
        assert public.estimator is original


@pytest.mark.parametrize('source,mode', [
    *((source, mode) for source in ('template', 'grid', 'results', 'column') for mode in ('write', 'whole-step')),
    ('predict', 'write'), ('score', 'write'), ('winner-scorer', 'write'),
    pytest.param('prediction-with-registration', 'write', marks=requires_callbacks),
])
def test_fitted_search_exposes_original_transformers_to_its_outer_scorer(source, mode):
    from sklearn.dummy import DummyClassifier
    from sklearn.preprocessing import FunctionTransformer

    _, X, y, good, public, benchmark, _, _ = _transfer_search('ignored-callable', 'grid', mode, 2, False)

    def compare(rows, labels):
        benchmark.fit(rows, labels)

    def score_winner(winner, rows, labels):
        return np.mean(winner.predict(rows) == labels)

    transform = FunctionTransformer(inv_kw_args={'compare': compare})
    from_grid = source in ('grid', 'results', 'column')
    template = Pipeline([('prepare', 'passthrough' if from_grid else transform), ('classify', DummyClassifier())])
    grid = {'prepare': [transform], 'prepare__inv_kw_args': [None]} if from_grid else {'prepare': ['passthrough']}
    scorers = {'accuracy': 'accuracy', 'reference': score_winner if source == 'winner-scorer' else 'accuracy'}
    fitted = GridSearchCV(template, grid, scoring=scorers, refit='reference', cv=2, n_jobs=1).fit(X, y)
    if source in ('results', 'column'):
        fitted.set_params(param_grid={})
    if source == 'column':
        fitted.cv_results_['params'] = [{}]
    if source == 'prediction-with-registration':
        fitted.set_callbacks(_Observer(public))

    def score_search(pipeline, rows, labels):
        model = pipeline.named_steps['reference'].estimator
        if source == 'template':
            original = model.estimator.named_steps['prepare']
        elif source == 'grid':
            original = model.param_grid['prepare'][0]
        elif source == 'results':
            original = model.cv_results_['params'][0]['prepare']
        else:
            original = model.cv_results_['param_prepare'][0]
        original.inv_kw_args['compare'](rows, labels)
        return np.mean(model.predict(rows) == labels)

    observes = source in ('template', 'grid', 'results', 'column')
    scoring = score_search if observes else (None if source in ('score', 'winner-scorer') else 'accuracy')
    outer = GridSearchCV(Pipeline([('reference', FrozenEstimator(fitted))]), {}, cv=2, n_jobs=2, scoring=scoring, pre_dispatch=1,
                         error_score=1, refit=False)
    message = _dynamic_benchmark_fit_error(mode, observes)
    if message is not None:
        with pytest.raises(ValueError, match=message):
            _fit_with_deadline(outer, X, y)
        assert not hasattr(outer, 'cv_results_') and not hasattr(benchmark, 'cv_results_')
    else:
        _fit_with_deadline(outer, X, y)
        np.testing.assert_array_equal(outer.cv_results_['mean_test_score'], [.75])
    assert hasattr(benchmark, 'cv_results_') == (observes and mode == 'whole-step' and message is None)
    assert public.estimator is good


@pytest.mark.parametrize('read', ['predict', 'winner', 'cached-winner', 'best-score', 'results',
                                  'classes', 'features', 'registered-fit-callback'])
def test_scorer_reads_the_selected_fitted_benchmark_result(read):
    from sklearn.dummy import DummyClassifier
    from sklearn.metrics import make_scorer
    from sklearn.tree import DecisionTreeClassifier

    y = np.tile([0, 0, 0, 1], 8)
    X = y[:, None]
    tree = DecisionTreeClassifier(random_state=0).fit(X, y)
    public = FrozenEstimator(tree)
    reference = FrozenEstimator(DummyClassifier(strategy='most_frequent').fit(X, y))
    benchmark = GridSearchCV(Pipeline([('model', public)]), {'model': [reference]},
                             scoring='accuracy', cv=2, n_jobs=1).fit(X, y)
    benchmark.set_params(param_grid={'model__estimator': [reference]})

    def predict(actual, predicted, *, comparison):
        return np.mean(predicted == actual) - np.mean(comparison.predict(X=actual[:, None]) == actual)

    def winner(actual, predicted, *, comparison):
        return np.mean(predicted == actual) - np.mean(comparison.best_estimator_.predict(actual[:, None]) == actual)

    def cached_winner(actual, predicted, *, comparison):
        selected = comparison.best_estimator_
        return np.mean(predicted == actual) - np.mean(selected.predict(X=actual[:, None]) == actual)

    def scalar(actual, predicted, *, comparison):
        return np.mean(predicted == actual) - comparison.best_score_

    def results(actual, predicted, *, comparison):
        return np.mean(predicted == actual) - comparison.cv_results_['mean_test_score'][0]

    def classes(actual, predicted, *, comparison):
        return np.mean(predicted == actual) - np.mean(comparison.classes_[0] == actual)

    def features(actual, predicted, *, comparison):
        return np.mean(predicted == actual) - np.mean(comparison.n_features_in_ - 1 == actual)

    visits = []
    if read == 'registered-fit-callback':
        if not hasattr(benchmark, 'set_callbacks'):
            pytest.skip('sklearn callback API')

        class Record(FitCallback):
            def on_fit_task_begin(self, estimator, context):
                visits.append(context)

        benchmark.set_callbacks(Record())
    metric = {'winner': winner, 'cached-winner': cached_winner, 'best-score': scalar, 'results': results,
              'classes': classes, 'features': features}.get(read, predict)
    search = GridSearchCV(Pipeline([('model', public)]), {'model': [reference, public]}, cv=KFold(2),
                          scoring=make_scorer(metric, comparison=benchmark), n_jobs=2, error_score=1)
    _fit_with_deadline(search, X, y)
    for split in ('split0_test_score', 'split1_test_score'):
        np.testing.assert_array_equal(search.cv_results_[split], [0., .25])
    assert search.best_index_ == 1 and public.estimator is tree and visits == []


@pytest.mark.parametrize('operation', ['fit', 'predict'])
def test_scorer_uses_the_actual_grid_of_a_selected_search_winner(operation):
    from sklearn.dummy import DummyClassifier
    from sklearn.metrics import make_scorer
    from sklearn.tree import DecisionTreeClassifier

    y = np.tile([0, 0, 0, 1], 8)
    X = y[:, None]
    tree = DecisionTreeClassifier(random_state=0).fit(X, y)
    public = FrozenEstimator(tree)
    reference = FrozenEstimator(DummyClassifier(strategy='most_frequent').fit(X, y))
    model = GridSearchCV(Pipeline([('model', public)]), {'model': [reference]}, cv=2, n_jobs=1)
    benchmark = GridSearchCV(model, {}, cv=2, n_jobs=1).fit(X, y)
    benchmark.best_estimator_.set_params(param_grid={'model__estimator': [reference]})

    def fit(actual, predicted, *, comparison):
        comparison.best_estimator_.fit(actual[:, None], actual)
        return np.mean(predicted == actual) - comparison.best_estimator_.best_score_

    def predict(actual, predicted, *, comparison):
        return np.mean(predicted == actual) - np.mean(comparison.best_estimator_.predict(actual[:, None]) == actual)

    search = GridSearchCV(Pipeline([('model', public)]), {'model': [reference, public]}, cv=KFold(2),
                          scoring=make_scorer(fit if operation == 'fit' else predict, comparison=benchmark),
                          n_jobs=2, error_score=1)
    if operation == 'fit':
        with pytest.raises(ValueError, match='shared FrozenEstimator'):
            _fit_with_deadline(search, X, y)
        assert not hasattr(search, 'cv_results_')
    else:
        _fit_with_deadline(search, X, y)
        for split in ('split0_test_score', 'split1_test_score'):
            np.testing.assert_array_equal(search.cv_results_[split], [0., .25])
        assert search.best_index_ == 1
    assert public.estimator is tree


@pytest.mark.parametrize('mode', ['write', 'whole-step'])
def test_fitted_provider_can_refit_its_stored_search(mode):
    from sklearn.dummy import DummyClassifier

    _, X, y, good, public, benchmark, _, _ = _transfer_search('ignored-callable', 'grid', mode, 2, False)

    class Provider(DummyClassifier):
        def predict(self, rows):
            self.reference_.fit(rows, rows[:, 0])
            return super().predict(rows)

    fitted = Provider().fit(X, y)
    fitted.reference_ = benchmark
    outer = GridSearchCV(Pipeline([('provider', FrozenEstimator(fitted))]), {}, scoring='accuracy', cv=2,
                         n_jobs=2, pre_dispatch=1, error_score=1, refit=False)
    # This user-defined predictor fits its retained search during prediction.
    if mode == 'write' or not hasattr(sys, 'monitoring'):
        with pytest.raises(ValueError, match='shared FrozenEstimator'):
            _fit_with_deadline(outer, X, y)
        assert not hasattr(benchmark, 'cv_results_') and not hasattr(outer, 'cv_results_')
    else:
        _fit_with_deadline(outer, X, y)
        np.testing.assert_array_equal(outer.cv_results_['mean_test_score'], [.75])
        assert hasattr(benchmark, 'cv_results_')
    assert public.estimator is good


@pytest.mark.parametrize('route', ['transform', 'inverse', 'field'])
@pytest.mark.parametrize('use', ['unused', 'predict', 'fit', 'replace-step'])
def test_scoring_transformer_uses_its_selected_benchmark_argument(route, use):
    from sklearn.dummy import DummyClassifier
    from sklearn.metrics import make_scorer
    from sklearn.preprocessing import FunctionTransformer
    from sklearn.tree import DecisionTreeClassifier

    y = np.tile([0, 0, 0, 1], 8)
    X = y[:, None]
    tree = DecisionTreeClassifier(random_state=0).fit(X, y)
    public = FrozenEstimator(tree)
    reference = FrozenEstimator(DummyClassifier(strategy='most_frequent').fit(X, y))
    benchmark = GridSearchCV(Pipeline([('model', public)]), {'model': [reference]},
                             scoring='accuracy', cv=2, n_jobs=1).fit(X, y)
    if use != 'replace-step':
        benchmark.set_params(param_grid={'model__estimator': [reference]})

    def majority(rows, *, comparison):
        return np.zeros(len(rows), dtype=int)

    def predict(rows, *, comparison):
        return comparison.predict(rows)

    def fit(rows, *, comparison):
        comparison.fit(rows, rows[:, 0])
        return comparison.predict(rows)

    options = {'comparison': benchmark, 'baseline': 0}
    fn = {'unused': majority, 'predict': predict, 'fit': fit, 'replace-step': fit}[use]
    transform = FunctionTransformer(func=fit if route == 'inverse' else fn, kw_args={'comparison': benchmark},
                                   inverse_func=fn if route == 'inverse' else fit,
                                   inv_kw_args={'comparison': benchmark}, check_inverse=False)

    def forward(actual, predicted, *, provider):
        return np.mean(predicted == actual) - np.mean(provider.transform(actual[:, None]) == actual)

    def inverse(actual, predicted, *, provider):
        return np.mean(predicted == actual) - np.mean(provider.inverse_transform(actual[:, None]) == actual)

    def field_read(actual, predicted, *, provider):
        return np.mean(predicted == actual) - np.mean(provider.kw_args['baseline'] == actual)

    def field_predict(actual, predicted, *, provider):
        return np.mean(predicted == actual) - np.mean(provider.kw_args['comparison'].predict(actual[:, None]) == actual)

    def field_fit(actual, predicted, *, provider):
        provider.kw_args['comparison'].fit(actual[:, None], actual)
        return np.mean(predicted == actual) - provider.kw_args['comparison'].best_score_

    if route == 'field':
        transform.kw_args = options
        metric = {'unused': field_read, 'predict': field_predict, 'fit': field_fit, 'replace-step': field_fit}[use]
    else:
        metric = forward if route == 'transform' else inverse
    search = GridSearchCV(Pipeline([('model', public)]), {'model': [reference, public]}, cv=KFold(2),
                          scoring=make_scorer(metric, provider=transform), n_jobs=2, pre_dispatch=1, error_score=1)
    if use == 'fit':
        with pytest.raises(ValueError, match='shared FrozenEstimator'):
            _fit_with_deadline(search, X, y)
        assert not hasattr(search, 'cv_results_')
    else:
        _fit_with_deadline(search, X, y)
        for split in ('split0_test_score', 'split1_test_score'):
            np.testing.assert_array_equal(search.cv_results_[split], [0., .25])
        assert search.best_index_ == 1
    assert public.estimator is tree


@pytest.mark.parametrize('route', ['feature-names', 'mapping', 'provider'])
def test_scoring_transformer_preserves_opaque_keyword_inputs(route):
    from sklearn.metrics import make_scorer
    from sklearn.preprocessing import FunctionTransformer

    _, X, y, tree, public, inner, _, _ = _transfer_search('invoked-callable', 'grid', 'write', 2, False)
    visits = []

    class Settings:
        reference = inner

    class KeywordInputs(dict):
        def __bool__(self):
            visits.append('keywords')
            return dict.__len__(self) > 0

    def names(provider, inputs):
        visits.append('names')
        return inputs

    def identity(rows, *, settings):
        return rows

    def reference_accuracy(spec, rows):
        spec.reference.fit(rows, rows[:, 0])
        return spec.reference.predict(rows)

    def compare(rows, *, settings):
        return reference_accuracy(settings, rows)

    options = {'settings': Settings()}
    provider = FunctionTransformer(compare if route == 'provider' else identity,
                                   kw_args=KeywordInputs(options) if route == 'mapping' else options,
                                   feature_names_out=names if route == 'feature-names' else None)

    def metric(actual, predicted, *, provider):
        return np.mean(predicted == actual) - np.mean(provider.transform(actual[:, None]) == actual)

    search = GridSearchCV(Pipeline([('model', public)]), {}, cv=KFold(2), n_jobs=2,
                          scoring=make_scorer(metric, provider=provider), error_score=1)
    with pytest.raises(ValueError, match='shared FrozenEstimator'):
        _fit_with_deadline(search, X, y)
    assert not visits and not hasattr(inner, 'cv_results_') and not hasattr(search, 'cv_results_')
    assert public.estimator is tree


@pytest.mark.parametrize('site,labels,operation', [
    ('direct', False, 'write'), ('pipeline', False, 'write'), ('independent', True, 'write'),
    ('direct', False, 'replace'), ('pipeline', False, 'read'),
    ('direct', True, 'write'), ('pipeline', True, 'write'), ('configured', True, 'write'),
    ('fitted-score', False, 'write'), ('voting', True, 'write'), ('bagging', True, 'write'),
    ('stacking', True, 'write'),
])
def test_nested_cv_scorer_binds_the_actual_target_argument(site, labels, operation):
    from sklearn.decomposition import PCA
    from sklearn.dummy import DummyClassifier
    from sklearn.ensemble import BaggingClassifier, StackingClassifier, VotingClassifier

    y = np.tile([0, 1], 16)
    X = np.column_stack((y, np.arange(len(y))))
    original = DummyClassifier().fit(X, y)
    public = FrozenEstimator(original)
    reference = FrozenEstimator(DummyClassifier(strategy='most_frequent').fit(X, y))
    benchmark = GridSearchCV(Pipeline([('model', public)]), {}, scoring='accuracy', cv=2, n_jobs=1)
    if operation == 'read':
        benchmark.fit(X, y)
    benchmark.param_grid = {'model' if operation == 'replace' else 'model__estimator': [reference]}

    def fit_comparison(estimator, rows, comparison=benchmark):
        if isinstance(comparison, GridSearchCV):
            comparison.fit(rows, rows[:, 0])
        return .5

    def read_comparison(estimator, rows, comparison=benchmark):
        comparison.predict(rows)
        return .5

    def score_fold(estimator, rows, *target):
        return .5

    inner = GridSearchCV(PCA(), {}, scoring=read_comparison if operation == 'read' else fit_comparison,
                         cv=2, n_jobs=1, error_score='raise')
    if site == 'fitted-score':
        # BaseSearchCV.score calls the selected scorer with three arguments
        # even when its own caller passes only X.
        inner.fit(X, y)

        def score_fold(estimator, rows, *target):
            return inner.score(rows)

        model = PCA()
    elif site == 'independent':
        def score_fold(estimator, rows, *target):
            inner.fit(rows)
            return .5

        model = PCA()
    elif site in ('voting', 'bagging', 'stacking'):
        inner.estimator = DummyClassifier()
        if site == 'voting':
            model = VotingClassifier([('inner', inner)])
        elif site == 'bagging':
            model = BaggingClassifier(inner, n_estimators=1, random_state=0)
        else:
            model = StackingClassifier([('inner', inner)], final_estimator=DummyClassifier(), cv=2)
    else:
        model = inner if site == 'direct' else Pipeline([('inner', inner)])
    grid = {'inner__estimator__n_components': [1]} if site == 'configured' else {}
    outer = GridSearchCV(model, grid, cv=2, n_jobs=2, pre_dispatch=1, error_score=1,
                         scoring=score_fold, refit=False)
    uses_default = site == 'independent' or not labels and site != 'fitted-score'
    if uses_default and (operation == 'write' or operation == 'replace' and not hasattr(sys, 'monitoring')):
        with pytest.raises(ValueError, match='shared FrozenEstimator'):
            _fit_with_deadline(outer, X, y if labels else None)
        assert not hasattr(outer, 'cv_results_') and not hasattr(benchmark, 'cv_results_')
    else:
        _fit_with_deadline(outer, X, y if labels else None)
        np.testing.assert_array_equal(outer.cv_results_['mean_test_score'], [.5])
        assert hasattr(benchmark, 'cv_results_') == (operation in ('replace', 'read'))
    assert public.estimator is original


@pytest.mark.parametrize('source,binding,mode', [
    (source, binding, mode) for source in ('search', 'winner') for binding, mode in (
        ('default', 'write'), ('default', 'whole-step'), ('closure', 'write'), ('closure', 'whole-step'),
        ('super', 'write'), ('super', 'whole-step'), ('unused', 'write'), ('replaced', 'write'),
        ('unselected', 'write'), ('predict-only', 'write'))
] + [('winner', 'caller-replacement', 'write')])
def test_scorer_search_predict_checks_the_fitted_winners_bound_input(binding, mode, source):
    from sklearn.dummy import DummyClassifier
    from sklearn.metrics import make_scorer

    _, X, y, good, public, benchmark, _, _ = _transfer_search('ignored-callable', 'grid', mode, 2, False)
    reference = FrozenEstimator(DummyClassifier(strategy='most_frequent').fit(X, y))

    class Default(DummyClassifier):
        def predict(self, X, *, comparison=benchmark):
            comparison.fit(X, X[:, 0])
            return super().predict(X)

    class Closure(DummyClassifier):
        def predict(self, X):
            benchmark.fit(X, X[:, 0])
            return super().predict(X)

    class ViaSuper(Default):
        def predict(self, X):
            return super().predict(X)

    class Unused(DummyClassifier):
        def predict(self, X, *, comparison=benchmark):
            return super().predict(X)

    class Replaced(DummyClassifier):
        def predict(self, X=benchmark):
            return super().predict(X)

    class CallerReplacement(DummyClassifier):
        def predict(self, X, comparison=benchmark):
            if comparison is not None:
                comparison.fit(X, X[:, 0])
            return super().predict(X)

    class Unselected(DummyClassifier):
        def decision_function(self, X, *, comparison=benchmark):
            comparison.fit(X, X[:, 0])
            return super().predict(X)

    class PredictionOnly(DummyClassifier):
        def predict(self, X, *, comparison=benchmark):
            return comparison.predict(X)

    if binding == 'predict-only':
        grid = benchmark.param_grid
        benchmark.set_params(param_grid={'leaf': [reference]}).fit(X, y)
        benchmark.set_params(param_grid=grid)
        original_results = benchmark.cv_results_
    models = {'default': Default, 'closure': Closure, 'super': ViaSuper, 'unused': Unused, 'replaced': Replaced,
              'unselected': Unselected, 'predict-only': PredictionOnly, 'caller-replacement': CallerReplacement}
    # The comparison's CV scorer never requests predictions during setup.
    comparison = GridSearchCV(models[binding](), {}, scoring=lambda estimator, rows, labels: 1., cv=2,
                              n_jobs=1).fit(X, y)

    def metric(actual, predicted, *, comparison):
        return np.mean(predicted == actual) - np.mean(comparison.predict(actual[:, None]) == actual)

    def replaced_metric(actual, predicted, *, comparison):
        return np.mean(predicted == actual) - np.mean(comparison.predict(actual[:, None], None) == actual)

    selected = comparison if source == 'search' else comparison.best_estimator_
    outer = GridSearchCV(Pipeline([('model', public)]), {'model': [reference, public]}, cv=KFold(2), n_jobs=2,
                         scoring=make_scorer(replaced_metric if binding == 'caller-replacement' else metric,
                                             comparison=selected), pre_dispatch=1, error_score=1)
    uses_fit = binding in ('default', 'closure', 'super')
    refused = uses_fit and (mode == 'write' or not hasattr(sys, 'monitoring'))
    if refused:
        with pytest.raises(ValueError, match='shared FrozenEstimator'):
            _fit_with_deadline(outer, X, y)
        assert not hasattr(outer, 'cv_results_')
    else:
        _fit_with_deadline(outer, X, y)
        for split in ('split0_test_score', 'split1_test_score', 'mean_test_score'):
            np.testing.assert_array_equal(outer.cv_results_[split], [0., .25])
        assert outer.best_index_ == 1
    if binding == 'predict-only':
        assert benchmark.cv_results_ is original_results
    else:
        assert hasattr(benchmark, 'cv_results_') == (uses_fit and not refused)
    assert public.estimator is good


@pytest.mark.parametrize('role', ['ovr', 'ovo', 'output-code', 'multi-classifier', 'multi-regressor',
                                  'classifier-chain', 'regressor-chain', 'transformed-regressor',
                                  'threshold', 'calibrated', 'feature-selector'])
def test_supervised_delegate_supplies_the_nested_scorer_target(role):
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.compose import TransformedTargetRegressor
    from sklearn.feature_selection import SequentialFeatureSelector
    from sklearn.model_selection import FixedThresholdClassifier
    from sklearn.multiclass import OneVsOneClassifier, OneVsRestClassifier, OutputCodeClassifier
    from sklearn.multioutput import ClassifierChain, MultiOutputClassifier, MultiOutputRegressor, RegressorChain
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

    y = np.tile([0, 1, 1, 0], 16)
    X = np.column_stack((y, 1 - y, y))
    original = DecisionTreeClassifier(random_state=1).fit(X, y)
    public = FrozenEstimator(original)
    benchmark = GridSearchCV(Pipeline([('model', public)]), {'model__estimator': [FrozenEstimator(original)]},
                             scoring='accuracy', cv=2, n_jobs=1)

    def evaluate(estimator, rows, target=benchmark):
        if isinstance(target, GridSearchCV):
            target.fit(rows, rows[:, 0])
        return estimator.score(rows, target)

    regressor = role in ('multi-regressor', 'regressor-chain', 'transformed-regressor')
    base = DecisionTreeRegressor(random_state=1) if regressor else DecisionTreeClassifier(random_state=1)
    inner = GridSearchCV(base, {}, scoring=evaluate, cv=2, n_jobs=1)
    wrappers = {
        'ovr': lambda: OneVsRestClassifier(inner, n_jobs=1),
        'ovo': lambda: OneVsOneClassifier(inner, n_jobs=1),
        'output-code': lambda: OutputCodeClassifier(inner, code_size=3, random_state=0, n_jobs=1),
        'multi-classifier': lambda: MultiOutputClassifier(inner, n_jobs=1),
        'multi-regressor': lambda: MultiOutputRegressor(inner, n_jobs=1),
        'classifier-chain': lambda: ClassifierChain(inner),
        'regressor-chain': lambda: RegressorChain(inner),
        'transformed-regressor': lambda: TransformedTargetRegressor(regressor=inner),
        'threshold': lambda: FixedThresholdClassifier(inner, threshold=.5),
        'calibrated': lambda: CalibratedClassifierCV(inner, cv=2, n_jobs=1),
        'feature-selector': lambda: Pipeline([('select', SequentialFeatureSelector(inner, n_features_to_select=1,
                                                                                    cv=2, n_jobs=1)),
                                              ('model', base)]),
    }
    labels = np.column_stack((y, 1 - y)) if role.startswith('multi-') or role.endswith('-chain') else y
    for jobs in (1, 2):
        outer = GridSearchCV(wrappers[role](), {}, cv=2, n_jobs=jobs, error_score=.125, refit=False)
        _fit_with_deadline(outer, X, labels)
        for split in ('split0_test_score', 'split1_test_score'):
            np.testing.assert_array_equal(outer.cv_results_[split], [1.])
    assert public.estimator is original and not hasattr(benchmark, 'cv_results_')


@pytest.mark.parametrize('role', ['target-transformer', 'application'])
def test_supervised_parent_can_fit_its_child_without_a_target(role):
    from sklearn.base import BaseEstimator
    from sklearn.compose import TransformedTargetRegressor
    from sklearn.decomposition import PCA
    from sklearn.dummy import DummyRegressor

    y = np.tile([0, 1], 16)
    X = y[:, None]
    original = DummyRegressor().fit(X, y)
    public = FrozenEstimator(original)
    benchmark = GridSearchCV(Pipeline([('model', public)]), {'model__estimator': [FrozenEstimator(original)]},
                             cv=2, n_jobs=1)

    def evaluate(estimator, rows, comparison=benchmark):
        comparison.fit(rows, rows[:, 0])
        return .5

    class Preprocessor(BaseEstimator):
        def __init__(self, estimator):
            self.estimator = estimator

        def fit(self, rows, target):
            self.estimator.fit(rows)
            return self

    inner = GridSearchCV(PCA(n_components=1), {}, cv=2, n_jobs=1, scoring=evaluate)
    model = (TransformedTargetRegressor(regressor=DummyRegressor(), transformer=inner)
             if role == 'target-transformer' else Preprocessor(inner))
    outer = GridSearchCV(model, {}, cv=2, n_jobs=2, scoring=lambda *args: .5, error_score=1, refit=False)
    with pytest.raises(ValueError, match='shared FrozenEstimator'):
        _fit_with_deadline(outer, X, y)
    assert not hasattr(outer, 'cv_results_') and not hasattr(benchmark, 'cv_results_')
    assert public.estimator is original


@pytest.mark.parametrize('route,mode', [
    (route, mode) for route in ('search-score', 'pipeline', 'best-pipeline', 'voting', 'provider', 'provider-star')
    for mode in ('write', 'whole-step')
] + [('voting-unused', 'write'), ('pipeline-override', 'write'), ('provider-override', 'write')])
def test_fitted_scorer_composition_checks_its_selected_child_call(route, mode):
    from sklearn.dummy import DummyClassifier
    from sklearn.ensemble import VotingClassifier
    from sklearn.metrics import make_scorer

    _, X, y, good, public, benchmark, _, _ = _transfer_search('ignored-callable', 'grid', mode, 2, False)
    reference = FrozenEstimator(DummyClassifier().fit(X, y))
    grid = benchmark.param_grid
    benchmark.set_params(param_grid={'leaf': [reference]})

    class Baseline(DummyClassifier):
        def predict(self, rows, comparison=benchmark):
            if comparison is not None:
                comparison.fit(rows, rows[:, 0])
            return super().predict(rows)

    class Probability(DummyClassifier):
        def predict_proba(self, rows, comparison=benchmark):
            comparison.fit(rows, rows[:, 0])
            return super().predict_proba(rows)

    class Provider(DummyClassifier):
        def predict(self, rows):
            return self.member_.predict(rows)

    class Override(Provider):
        def predict(self, rows):
            return self.member_.predict(rows, None)

    class StarProvider(DummyClassifier):
        def predict(self, rows):
            return np.repeat(self.member_.predict(*self.arguments_), len(rows))

    class StoredInput(DummyClassifier):
        def predict(self, comparison=benchmark):
            comparison.fit(X, y)
            return np.array([0])

    fitted = GridSearchCV(Pipeline([('model', Baseline())]), {}, cv=2, scoring='accuracy', n_jobs=1).fit(X, y)
    if route.startswith('voting'):
        baseline = VotingClassifier([('model', Probability())], voting='soft' if route == 'voting' else 'hard').fit(X, y)
    elif route == 'provider-star':
        baseline = StarProvider().fit(X, y)
        baseline.arguments_ = ()
        baseline.member_ = StoredInput().fit(X, y)
    elif route.startswith('provider'):
        baseline = (Override() if route == 'provider-override' else Provider()).fit(X, y)
        baseline.member_ = Baseline().fit(X, y)
    elif route in ('pipeline', 'pipeline-override'):
        baseline = fitted.best_estimator_
    else:
        baseline = fitted
    benchmark.set_params(param_grid=grid)
    initial = benchmark.cv_results_

    def predict(actual, predictions, *, baseline):
        return np.mean(actual == predictions) - np.mean(baseline.predict(actual[:, None]) == actual)

    def score(actual, predictions, *, baseline):
        return np.mean(actual == predictions) - baseline.score(actual[:, None], actual)

    def winner(actual, predictions, *, baseline):
        return np.mean(actual == predictions) - np.mean(baseline.best_estimator_.predict(actual[:, None]) == actual)

    def override(actual, predictions, *, baseline):
        return np.mean(actual == predictions) - np.mean(baseline.predict(actual[:, None], comparison=None) == actual)

    metric = {'search-score': score, 'best-pipeline': winner, 'pipeline-override': override}.get(route, predict)
    outer = GridSearchCV(Pipeline([('model', public)]), {'model': [reference, public]}, cv=KFold(2),
                         scoring=make_scorer(metric, baseline=baseline), n_jobs=2, pre_dispatch=1, error_score=1)
    active = route not in ('voting-unused', 'pipeline-override', 'provider-override')
    refused = active and (mode == 'write' or not hasattr(sys, 'monitoring'))
    if refused:
        with pytest.raises(ValueError, match='shared FrozenEstimator'):
            _fit_with_deadline(outer, X, y)
        assert not hasattr(outer, 'cv_results_')
    else:
        _fit_with_deadline(outer, X, y)
        for key in ('split0_test_score', 'split1_test_score', 'mean_test_score'):
            np.testing.assert_array_equal(outer.cv_results_[key], [0., .25])
        assert outer.best_index_ == 1
    assert (benchmark.cv_results_ is initial) == (not active or refused)
    assert public.estimator is good


@pytest.mark.parametrize('route', ['keyword', 'default', 'closure', 'field', 'mapping', 'expanded', 'chain',
                                    'alias', 'helper', 'inplace', 'update', 'setdefault', 'restored'])
@pytest.mark.parametrize('mode', ['write', 'whole-step', 'private'])
def test_scorer_fits_the_reconfigured_native_search(route, mode):
    from sklearn.dummy import DummyClassifier
    from sklearn.metrics import make_scorer
    from sklearn.tree import DecisionTreeClassifier

    class Independent(FrozenEstimator):
        def __sklearn_clone__(self):
            return type(self)(self.estimator)

    y = np.tile([0, 0, 0, 1], 8)
    X = y[:, None]
    tree = DecisionTreeClassifier(random_state=0).fit(X, y)
    public = FrozenEstimator(tree)
    reference = FrozenEstimator(DummyClassifier(strategy='most_frequent').fit(X, y))
    template = Independent(tree) if mode == 'private' else public
    # A whole-step replacement must also work when the original grid would
    # have written to the shared template. The scorer never fits that grid.
    initial = {'model__estimator': [reference]} if mode == 'whole-step' else {'model': [reference]}
    if route in ('inplace', 'update', 'setdefault', 'restored', 'helper'):
        initial = {}
    grid = {'model': [reference]} if mode == 'whole-step' else {'model__estimator': [reference]}
    comparison = GridSearchCV(Pipeline([('model', template)]), initial, scoring='accuracy', cv=2, n_jobs=1)

    def keyword(actual, predicted, *, comparison, grid):
        comparison.set_params(param_grid=grid)
        comparison.fit(actual[:, None], actual)
        return np.mean(predicted == actual) - np.mean(comparison.predict(actual[:, None]) == actual)

    def default(actual, predicted, *, comparison=comparison, grid=grid):
        comparison.set_params(param_grid=grid)
        comparison.fit(actual[:, None], actual)
        return np.mean(predicted == actual) - np.mean(comparison.predict(actual[:, None]) == actual)

    def closure(actual, predicted):
        comparison.set_params(param_grid=grid)
        comparison.fit(actual[:, None], actual)
        return np.mean(predicted == actual) - np.mean(comparison.predict(actual[:, None]) == actual)

    def field(actual, predicted, *, comparison, grid):
        comparison.param_grid = grid
        comparison.fit(actual[:, None], actual)
        return np.mean(predicted == actual) - np.mean(comparison.predict(actual[:, None]) == actual)

    def mapping(actual, predicted, *, options):
        options['search'].set_params(param_grid=options['grid'])
        options['search'].fit(actual[:, None], actual)
        return np.mean(predicted == actual) - np.mean(options['search'].predict(actual[:, None]) == actual)

    def expanded(actual, predicted, *, comparison, options):
        comparison.set_params(**options)
        comparison.fit(actual[:, None], actual)
        return np.mean(predicted == actual) - np.mean(comparison.predict(actual[:, None]) == actual)

    def chain(actual, predicted, *, comparison, grid):
        comparison.set_params(param_grid=grid).fit(actual[:, None], actual)
        return np.mean(predicted == actual) - np.mean(comparison.predict(actual[:, None]) == actual)

    def alias(actual, predicted, *, comparison, grid):
        baseline = comparison
        baseline.set_params(param_grid=grid)
        baseline.fit(actual[:, None], actual)
        return np.mean(predicted == actual) - np.mean(baseline.predict(actual[:, None]) == actual)

    def configure(baseline, selected):
        baseline.set_params(param_grid=selected)

    def helper(actual, predicted, *, comparison, grid):
        configure(comparison, grid)
        comparison.fit(actual[:, None], actual)
        return np.mean(predicted == actual) - np.mean(comparison.predict(actual[:, None]) == actual)

    def inplace(actual, predicted, *, comparison, key, replacement):
        comparison.param_grid[key] = [replacement]
        comparison.fit(actual[:, None], actual)
        return np.mean(predicted == actual) - np.mean(comparison.predict(actual[:, None]) == actual)

    def update(actual, predicted, *, comparison, grid):
        selected = comparison.param_grid
        selected.update(grid)
        comparison.fit(actual[:, None], actual)
        return np.mean(predicted == actual) - np.mean(comparison.predict(actual[:, None]) == actual)

    def setdefault(actual, predicted, *, comparison, key, choices):
        comparison.param_grid.setdefault(key, choices)
        comparison.fit(actual[:, None], actual)
        return np.mean(predicted == actual) - np.mean(comparison.predict(actual[:, None]) == actual)

    def restored(actual, predicted, *, comparison, key, choices):
        comparison.param_grid.setdefault(key, choices)
        try:
            comparison.fit(actual[:, None], actual)
            return np.mean(predicted == actual) - np.mean(comparison.predict(actual[:, None]) == actual)
        finally:
            comparison.param_grid.pop(key)

    metrics = {'keyword': keyword, 'default': default, 'closure': closure, 'field': field,
               'mapping': mapping, 'expanded': expanded, 'chain': chain, 'alias': alias, 'helper': helper,
               'inplace': inplace, 'update': update, 'setdefault': setdefault, 'restored': restored}
    kwargs = {'keyword': dict(comparison=comparison, grid=grid), 'field': dict(comparison=comparison, grid=grid),
              'mapping': dict(options={'search': comparison, 'grid': grid}),
              'expanded': dict(comparison=comparison, options={'param_grid': grid}),
              'chain': dict(comparison=comparison, grid=grid)}
    for name in ('alias', 'helper', 'update'):
        kwargs[name] = dict(comparison=comparison, grid=grid)
    kwargs['inplace'] = dict(comparison=comparison, key=next(iter(grid)), replacement=reference)
    kwargs['setdefault'] = dict(comparison=comparison, key=next(iter(grid)), choices=[reference])
    kwargs['restored'] = kwargs['setdefault']
    outer = GridSearchCV(Pipeline([('model', public)]), {'model': [reference, public]}, cv=KFold(2),
                         n_jobs=2, pre_dispatch=1, scoring=make_scorer(metrics[route], **kwargs.get(route, {})),
                         error_score=1)
    if mode == 'write' or (not hasattr(sys, 'monitoring')
                           and route in ('helper', 'inplace', 'update', 'setdefault', 'restored')):
        with pytest.raises(ValueError, match='shared FrozenEstimator'):
            _fit_with_deadline(outer, X, y)
        assert comparison.param_grid is initial and not hasattr(outer, 'cv_results_')
        if route in ('inplace', 'update', 'setdefault', 'restored'):
            assert initial == {}
    else:
        _fit_with_deadline(outer, X, y)
        for name in ('split0_test_score', 'split1_test_score', 'mean_test_score'):
            np.testing.assert_array_equal(outer.cv_results_[name], [0., .25])
        assert outer.best_index_ == 1
        if route == 'restored':
            assert comparison.param_grid is initial and initial == {}
    assert public.estimator is tree and template.estimator is tree


@pytest.mark.parametrize('route', ['prediction', 'opaque-fit', 'unchanged'])
def test_scorer_grid_checks_only_a_possible_frozen_assignment(route):
    from sklearn.dummy import DummyClassifier
    from sklearn.metrics import make_scorer
    from sklearn.tree import DecisionTreeClassifier

    y = np.tile([0, 0, 0, 1], 8)
    X = y[:, None]
    tree = DecisionTreeClassifier().fit(X, y)
    public = FrozenEstimator(tree)
    reference = FrozenEstimator(DummyClassifier(strategy='most_frequent').fit(X, y))
    initial = {'model': [reference]}
    comparison = GridSearchCV(Pipeline([('model', public)]), initial, scoring='accuracy', cv=2, n_jobs=1).fit(X, y)
    proposed = {'model__estimator': [reference]}

    def prediction(actual, predicted):
        comparison.set_params(param_grid=dict(proposed))
        return np.mean(predicted == actual) - np.mean(comparison.predict(actual[:, None]) == actual)

    def opaque_fit(actual, predicted):
        comparison.set_params(param_grid=dict(proposed))
        comparison.fit(actual[:, None], actual)
        return np.mean(predicted == actual)

    def unchanged(actual, predicted):
        comparison.set_params(n_jobs=1)
        comparison.fit(actual[:, None], actual)
        return np.mean(predicted == actual) - np.mean(comparison.predict(actual[:, None]) == actual)

    outer = GridSearchCV(Pipeline([('model', public)]), {'model': [reference, public]}, cv=KFold(2),
                         n_jobs=2, pre_dispatch=1, error_score=1,
                         scoring=make_scorer({'prediction': prediction, 'opaque-fit': opaque_fit,
                                             'unchanged': unchanged}[route]))
    if route == 'opaque-fit':
        with pytest.raises(ValueError, match='shared FrozenEstimator'):
            _fit_with_deadline(outer, X, y)
        assert comparison.param_grid is initial
    else:
        _fit_with_deadline(outer, X, y)
        np.testing.assert_array_equal(outer.cv_results_['mean_test_score'], [0., .25])
        assert outer.best_index_ == 1
    assert public.estimator is tree


@pytest.mark.parametrize('route', ['write', 'whole-step', 'opaque-read', 'row-write'])
def test_scorer_handoff_of_a_retained_grid_and_candidate_key(route):
    from operator import setitem
    from sklearn.dummy import DummyClassifier
    from sklearn.metrics import make_scorer
    from sklearn.tree import DecisionTreeClassifier

    y = np.tile([0, 0, 0, 1], 8)
    X = y[:, None]
    tree = DecisionTreeClassifier().fit(X, y)
    public = FrozenEstimator(tree)
    reference = FrozenEstimator(DummyClassifier(strategy='most_frequent').fit(X, y))
    table = {'model': [reference]} if route == 'opaque-read' else {}
    specification = [table] if route == 'row-write' else table
    comparison = GridSearchCV(Pipeline([('model', public)]), specification, cv=2, n_jobs=1, scoring='accuracy')

    def metric(actual, predicted, *, operation, key, choices):
        operation(table, key, choices)
        comparison.fit(actual[:, None], actual)
        return np.mean(predicted == actual) - np.mean(comparison.predict(actual[:, None]) == actual)

    def read(actual, predicted):
        id(table)
        comparison.fit(actual[:, None], actual)
        return np.mean(predicted == actual) - np.mean(comparison.predict(actual[:, None]) == actual)

    key = 'model' if route == 'whole-step' else 'model__estimator'
    scorer = make_scorer(read) if route == 'opaque-read' else make_scorer(metric, operation=setitem, key=key,
                                                                          choices=[reference])
    outer = GridSearchCV(Pipeline([('model', public)]), {'model': [reference, public]}, cv=KFold(2),
                         n_jobs=2, pre_dispatch=1, error_score=1, scoring=scorer)
    if route in ('write', 'row-write') or route == 'whole-step' and not hasattr(sys, 'monitoring'):
        with pytest.raises(ValueError, match='shared FrozenEstimator'):
            _fit_with_deadline(outer, X, y)
        assert table == {} and not hasattr(outer, 'cv_results_')
    else:
        _fit_with_deadline(outer, X, y)
        np.testing.assert_array_equal(outer.cv_results_['mean_test_score'], [0., .25])
        assert outer.best_index_ == 1
    assert public.estimator is tree


@pytest.mark.parametrize('site,weight,mode', [
    ('pipeline', 'literal', 'write'), ('pipeline', 'numpy', 'write'), ('pipeline', 'positional', 'write'),
    ('pipeline', 'none', 'write'), ('pipeline', 'omitted', 'write'), ('pipeline', 'none', 'whole-step'),
    ('requested', 'literal', 'write'), ('alias', 'alias', 'write'), ('requested', 'none', 'write'),
    ('passthrough', 'literal', 'write'), ('passthrough', 'none', 'write'), ('passthrough', 'omitted', 'whole-step'),
])
def test_pipeline_and_passthrough_scores_bind_only_forwarded_weights(site, weight, mode):
    from sklearn import config_context
    from sklearn.dummy import DummyClassifier
    from sklearn.metrics import make_scorer
    from sklearn.preprocessing import FunctionTransformer

    _, X, y, good, public, benchmark, _, _ = _transfer_search('ignored-callable', 'grid', mode, 2, False)
    prior = FrozenEstimator(DummyClassifier().fit(X, y))
    grid = benchmark.param_grid
    benchmark.set_params(param_grid={'leaf': [prior]})

    class Weighted(DummyClassifier):
        def score(self, X, y, sample_weight=benchmark):
            if isinstance(sample_weight, GridSearchCV):
                sample_weight.fit(X, y)
                sample_weight = None
            return super().score(X, y, sample_weight=sample_weight)

    class Prepare(FunctionTransformer):
        def transform(self, X, sample_weight=None):
            return X

    def literal(actual, predicted, *, baseline):
        return np.mean(actual == predicted) - baseline.score(actual[:, None], actual, sample_weight=(1.,) * 16)

    def numpy_weight(actual, predicted, *, baseline):
        return np.mean(actual == predicted) - baseline.score(actual[:, None], actual, sample_weight=np.ones_like(actual))

    def positional(actual, predicted, *, baseline):
        return np.mean(actual == predicted) - baseline.score(actual[:, None], actual, (1.,) * 16)

    def none(actual, predicted, *, baseline):
        return np.mean(actual == predicted) - baseline.score(actual[:, None], actual, sample_weight=None)

    def omitted(actual, predicted, *, baseline):
        return np.mean(actual == predicted) - baseline.score(actual[:, None], actual)

    def alias(actual, predicted, *, baseline):
        return np.mean(actual == predicted) - baseline.score(actual[:, None], actual, weights=(1.,) * 16)

    metrics = {'literal': literal, 'numpy': numpy_weight, 'positional': positional,
               'none': none, 'omitted': omitted, 'alias': alias}
    with config_context(enable_metadata_routing=site != 'pipeline'), parallel_config(backend='threading'):
        weighted = Weighted()
        if site != 'pipeline':
            weighted.set_score_request(sample_weight='weights' if site == 'alias' else True)
        steps = [('prepare', Prepare().set_transform_request(sample_weight=True))] if site == 'alias' else []
        baseline = Pipeline([*steps, ('model', weighted)])
        if site == 'passthrough':
            baseline.set_score_request(sample_weight=True)
            baseline = GridSearchCV(baseline, {}, scoring=None, cv=2, n_jobs=1)
        baseline.fit(X, y)
        initial = getattr(benchmark, 'cv_results_', None)
        benchmark.set_params(param_grid=grid)
        outer = GridSearchCV(Pipeline([('model', public)]), {'model': [prior, public]}, cv=KFold(2),
                             scoring=make_scorer(metrics[weight], baseline=baseline), n_jobs=2,
                             pre_dispatch='all', error_score=.125)
        reaches_default = weight in ('omitted', 'none')
        refused = reaches_default and (mode == 'write' or not hasattr(sys, 'monitoring'))
        if refused:
            with pytest.raises(ValueError, match='shared FrozenEstimator'):
                fit_shared_fold_search(outer, X, y)
            assert not hasattr(outer, 'cv_results_')
        else:
            fit_shared_fold_search(outer, X, y)
            for key in ('split0_test_score', 'split1_test_score', 'mean_test_score'):
                np.testing.assert_array_equal(outer.cv_results_[key], [0., .25])
            assert outer.best_index_ == 1
    assert (getattr(benchmark, 'cv_results_', None) is initial) == (not reaches_default or refused)
    assert public.estimator is good
