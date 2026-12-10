"""Regression controls for callback context propagation across threaded sklearn folds."""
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


class _Observer:
    def __init__(self, frozen):
        self.frozen = frozen
        self.seen = []

    def setup(self, estimator, context):
        pass

    def teardown(self, estimator, context):
        pass

    def on_fit_task_begin(self, estimator, context, **kwargs):
        if context.task_name == 'fit-final-estimator' and estimator.steps[-1][1] is self.frozen:
            assert self.frozen._parent_callback_ctx is context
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

    def profile(frame, event, arg):
        if frame.f_code is FrozenEstimator.fit.__code__ and frame.f_locals['self'].estimator is predictor:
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
            overlap_score.wait(timeout=8)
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

    X = np.tile([-2., 2.], 8).reshape(-1, 1)
    y = np.tile(['left', 'right'], 8)
    predictor = Pipeline([('classifier', KernMD())]).fit(X, y)
    frozen = FrozenEstimator(predictor)
    original = _Observer(frozen)
    predictor.set_callbacks(original)

    class Auto:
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
                                     caller._callback_fit_ctx._children_map[context.task_id] is context))
                return function(transformer, *args, **kwargs)
            return cached

    model = Pipeline([('scale', scaler), ('tree', DecisionTreeClassifier())], memory=RecordingMemory())
    search = GridSearchCV(model, {}, cv=KFold(2), n_jobs=2, scoring='accuracy', error_score='raise')
    with parallel_config(backend='threading'):
        fit_shared_fold_search(search, X, y)
    assert search.best_score_ == 1. and observations == [(True, True, True)] * 3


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


@pytest.mark.parametrize('container', ['inherited-list', 'named-tuple', 'independent-clone',
                                      'grid-list', 'grid-row', 'grid-pipeline', 'grid-independent'])
def test_native_independent_frozen_fold_clones_can_receive_nested_setter(container):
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
    with parallel_config(backend='threading'):
        fit_shared_fold_search(search, X, y)
    np.testing.assert_array_equal(search.cv_results_['mean_test_score'], [1., 0.])
    assert root.estimator is good.estimator and len({id(step) for step in seen}) == 4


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


def test_copied_grid_step_runs_its_native_copy_once_per_worker_fold():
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

    search = GridSearchCV(Pipeline([('clf', KernMD())]), {'steps': [Steps([('clf', public)])],
                          'clf__estimator': [good]}, cv=KFold(2), n_jobs=2, scoring='accuracy',
                          error_score='raise', refit=False)
    with parallel_config(backend='threading'):
        fit_shared_fold_search(search, X, y)
    assert search.best_score_ == 1. and public.estimator is good.estimator
    assert len(copies) == 2 and threading.get_ident() not in copies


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
    with parallel_config(backend='threading'):
        if private:
            fit_shared_fold_search(search, X, y)
            np.testing.assert_array_equal(search.cv_results_['mean_test_score'], [1., 0.])
            assert len({id(child) for child in scored}) == 4
            assert {id(child) for child in scored} == {id(child) for child in copied}
        else:
            with pytest.raises(ValueError, match='shared FrozenEstimator'):
                fit_shared_fold_search(search, X, y)
            assert copied and not scored
    assert public.estimator is good.estimator


@pytest.mark.parametrize('source', ['fresh', 'external', 'declared'])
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

    original = Relay(correct, Relay(correct, external)) if source == 'declared' else Template(correct)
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
        assert len(scored) <= 1
        if source == 'declared':
            assert not scored and external.estimator is correct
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
    if late_shared:
        with pytest.raises(ValueError, match='shared FrozenEstimator'):
            _fit_with_deadline(search, X, y)
        assert scores == [(clones[1], 0.)] and clones[1] is not public
        assert not hasattr(search, 'cv_results_')
    else:
        _fit_with_deadline(search, X, y)
        np.testing.assert_array_equal(search.cv_results_['mean_test_score'], [0., 0., 1.])
        assert search.best_index_ == 2 and scores == list(zip(clones[1:], [0., 0., 1.]))
        assert clones[1] is public and len({id(leaf) for leaf, _ in scores}) == 3
    assert public.estimator is bad.estimator
