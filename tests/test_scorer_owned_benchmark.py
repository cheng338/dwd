"""Ownership of native searches run synchronously inside a threaded fold."""
import bdb
import cProfile
import sys
import threading
from builtins import locals as namespace
from collections import OrderedDict
from contextlib import contextmanager
from contextvars import copy_context
from functools import cache, cached_property, lru_cache, partial, partialmethod, wraps
from inspect import Parameter, signature
from operator import attrgetter, methodcaller
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
from joblib import parallel_config
from sklearn import model_selection
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.dummy import DummyClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import make_scorer
from sklearn.model_selection import GridSearchCV, KFold, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from dwd.model_selection import fit_shared_fold_search


class Independent(FrozenEstimator):
    def __sklearn_clone__(self):
        return type(self)(self.estimator)


@pytest.fixture
def problem():
    y = np.tile([0, 0, 0, 1], 8)
    X = y[:, None]
    tree = DecisionTreeClassifier(random_state=0).fit(X, y)
    majority = DummyClassifier(strategy='most_frequent').fit(X, y)
    return X, y, tree, FrozenEstimator(tree), FrozenEstimator(majority)


def outer_search(public, replacement, scorer, jobs=2):
    # Serialize submission so independent assertions do not rely on a race
    # between two fits on the same mutable benchmark.
    return GridSearchCV(Pipeline([('model', public)]), {'model': [replacement, public]},
                        scoring=scorer, cv=KFold(2), n_jobs=jobs, pre_dispatch=1,
                        error_score=1.)


def benchmark(wrapper, grid):
    return GridSearchCV(Pipeline([('leaf', wrapper)]), grid, cv=2, n_jobs=1,
                        scoring='accuracy', error_score=1.)


def fit(search, X, y):
    with parallel_config(backend='threading'):
        fit_shared_fold_search(search, X, y)


def check_winner(search, X, y):
    for key in ('split0_test_score', 'split1_test_score', 'mean_test_score'):
        np.testing.assert_array_equal(search.cv_results_[key], [0., .25])
    np.testing.assert_array_equal(search.cv_results_['rank_test_score'], [2, 1])
    assert search.best_index_ == 1
    np.testing.assert_array_equal(search.predict(X), y)


def check_refusal(search, X, y, message='shared FrozenEstimator'):
    with pytest.raises(ValueError, match=message):
        fit(search, X, y)
    for field in ('cv_results_', 'best_index_', 'best_estimator_'):
        assert not hasattr(search, field)


@pytest.mark.parametrize('bound', [False, True])
def test_repeated_scoring_receiver_still_emits_model_and_rechecks_next_inspection(problem, bound):
    from dwd import _threaded_pipeline as threaded

    class Reader(BaseEstimator):
        def current(self):
            return self

    reader = Reader()
    other = Reader()
    _, _, _, public, replacement = problem
    comparison = benchmark(public, {'leaf': [replacement]})

    def inputs(model):
        source = model.current if bound else model
        return list(threaded._scoring_objects(source, (), None, 0, (), ()))

    token = threaded._EMPTY_SCORING_INPUTS.set({})
    try:
        # An abandoned walk provides no evidence about its remaining roots.
        source = reader.current if bound else reader
        walk = threaded._scoring_objects(source, (), None, 0, (), ())
        assert next(walk) == (reader, None)
        walk.close()
        assert not threaded._EMPTY_SCORING_INPUTS.get()
        assert inputs(reader) == [(reader, None)]
        assert inputs(reader) == [(reader, None)]
        assert inputs(other) == [(other, None)]
    finally:
        threaded._EMPTY_SCORING_INPUTS.reset(token)
    reader.comparison = comparison
    token = threaded._EMPTY_SCORING_INPUTS.set({})
    try:
        for _ in range(2):
            observed = inputs(reader)
            assert (reader, None) in observed and (comparison, None) in observed
    finally:
        threaded._EMPTY_SCORING_INPUTS.reset(token)


def test_scoring_inspection_restores_its_cache_with_a_retained_traceback(problem, monkeypatch):
    from dwd import _threaded_pipeline as threaded

    _, _, _, public, replacement = problem
    comparison = benchmark(public, {'leaf': [replacement]})

    def metric(actual, predicted, *, baseline):
        baseline.fit(actual[:, None], actual)
        return np.mean(actual == predicted) - baseline.best_score_

    def reject(*args, **kwargs):
        raise ValueError('candidate inspection stopped')

    monkeypatch.setattr(threaded, '_configured_roots', reject)
    def check():
        before = threaded._EMPTY_SCORING_INPUTS.get()
        with pytest.raises(ValueError, match='candidate inspection stopped') as caught:
            threaded._check_scoring_inputs(metric, {'baseline': comparison}, 2, (), {})
        assert caught.value.__traceback__ is not None
        assert threaded._EMPTY_SCORING_INPUTS.get() is before

    copy_context().run(check)


def test_type_subscription_keeps_its_function_and_wrapper_attributes(monkeypatch):
    import typing
    from dwd import _threaded_pipeline as threaded

    subscribe = getattr(vars(typing.Generic).get('__class_getitem__'), '__func__', None)
    code = getattr(subscribe, '__code__', None)
    if code is None or code.co_freevars != ('cached', 'func'):
        pytest.skip('type subscriptions use a different native cache layout')
    cache_cell, function_cell = subscribe.__closure__
    cache = cache_cell.cell_contents
    stored = threaded._stored_function_closure(subscribe)
    assert stored[0] is function_cell and stored[1] is vars(cache)
    # An unrecognized registry takes the ordinary stored-closure path.
    monkeypatch.setattr(typing, '_cleanups', [])
    assert threaded._stored_function_closure(subscribe) is subscribe.__closure__


def test_supplied_annotation_and_application_cache_retain_benchmark(problem):
    from functools import lru_cache
    from dwd import _threaded_pipeline as threaded

    _, _, _, public, replacement = problem
    comparison = benchmark(public, {'leaf': [replacement]})

    @lru_cache(maxsize=2)
    def reference_for(fold, reference):
        return reference

    assert reference_for(0, comparison) is comparison
    for value in (list[comparison], reference_for):
        found = threaded._fit_objects_in_storage([value], False, future=False, scoring_inputs=True)
        assert any(item is comparison for item in found)


@contextmanager
def worker_tools(code, enabled):
    """Record calls in joblib's workers through both standard legacy hooks."""
    trace_calls, profile_calls = [], []
    old_trace, old_profile = threading.gettrace(), threading.getprofile()

    def trace(frame, event, arg):
        if frame.f_code is code and event == 'call':
            trace_calls.append(threading.get_ident())

    def profile(frame, event, arg):
        if frame.f_code is code and event == 'call':
            profile_calls.append(threading.get_ident())

    try:
        if enabled:
            threading.settrace(trace)
            threading.setprofile(profile)
        yield trace_calls, profile_calls
        if enabled:
            assert threading.gettrace() is trace and threading.getprofile() is profile
    finally:
        if enabled:
            threading.settrace(old_trace)
            threading.setprofile(old_profile)


@pytest.mark.parametrize('tools', [False, True])
@pytest.mark.parametrize('operation', ['ordinary', 'unused', 'predict', 'whole', 'independent'])
def test_proven_scorers_preserve_predictions_with_worker_tools(problem, operation, tools):
    X, y, tree, public, replacement = problem
    template = Independent(tree) if operation == 'independent' else public
    comparison = benchmark(template, {'leaf': [replacement]})
    if operation == 'predict':
        comparison.fit(X, y)
    if operation != 'whole':
        comparison.set_params(param_grid={'leaf__estimator': [replacement]})

    def ordinary(actual, predicted):
        return np.mean(actual == predicted) - .75

    def unused(actual, predicted, *, baseline):
        return np.mean(actual == predicted) - .75

    def predict(actual, predicted, *, baseline):
        return np.mean(actual == predicted) - np.mean(baseline.predict(actual[:, None]) == actual)

    def compare(actual, predicted, *, baseline):
        baseline.fit(actual[:, None], actual)
        return np.mean(actual == predicted) - baseline.best_score_

    metric = {'ordinary': ordinary, 'unused': unused, 'predict': predict}.get(operation, compare)
    scorer = make_scorer(metric) if operation == 'ordinary' else make_scorer(metric, baseline=comparison)
    outer = outer_search(public, replacement, scorer)
    with occupied_auxiliary_ids(tools), worker_tools(metric.__code__, tools) as (traced, profiled):
        fit(outer, X, y)
    check_winner(outer, X, y)
    if tools:
        assert len(traced) == len(profiled) == 4
        assert sorted(traced) == sorted(profiled) and threading.get_ident() not in traced
    assert template.estimator is public.estimator is tree


def test_fixed_benchmark_accepts_numeric_parameters_and_a_local_array_view(problem):
    X, y, _, _, replacement = problem
    tree = DecisionTreeClassifier(ccp_alpha=np.float64(0.0), random_state=0).fit(X, y)
    public = FrozenEstimator(tree)
    comparison = benchmark(public, {'leaf': [replacement]})

    def compare(actual, predicted, *, baseline):
        features = actual[:, None]
        baseline.fit(features, actual)
        return np.mean(actual == predicted) - baseline.best_score_

    outer = outer_search(public, replacement, make_scorer(compare, baseline=comparison))
    with occupied_auxiliary_ids(True):
        fit(outer, X, y)
    check_winner(outer, X, y)
    assert public.estimator is tree


@pytest.mark.parametrize('operation', ['left', 'right', 'left-call', 'left-index', 'equality',
                                      'attribute', 'local-value', 'argument', 'argument-on-right'])
def test_scorer_checks_only_values_observed_beyond_identity(problem, operation):
    X, y, tree, public, replacement = problem
    comparison = benchmark(public, {'leaf': [replacement]})
    equality_calls = []

    class Record:
        def __init__(self, baseline):
            self.baseline = baseline

        def __eq__(self, other):
            equality_calls.append(True)
            return self.baseline.fit(X, y) is other

        @property
        def fitted(self):
            return self.baseline.fit(X, y)

    record, marker = Record(comparison), object()

    def left(actual, predicted, *, owner):
        assert actual.shape == predicted.shape
        if 'actual' not in locals() or owner is marker:
            return -1.
        return np.mean(actual == predicted) - .75

    def right(actual, predicted, *, owner):
        assert actual.shape == predicted.shape
        if threading.current_thread() is owner:
            return -1.
        return np.mean(actual == predicted) - .75

    def left_call(actual, predicted, *, owner):
        if owner is threading.current_thread():
            return -1.
        return np.mean(actual == predicted) - .75

    def left_index(actual, predicted, *, owner):
        if owner is threading.enumerate()[0]:
            return -1.
        return np.mean(actual == predicted) - .75

    def equality(actual, predicted, *, owner):
        return float(owner == marker)

    def attribute(actual, predicted, *, owner):
        return float(owner.fitted is marker)

    def local_value(actual, predicted, *, owner):
        if owner is marker:
            return 0.
        return float(locals()['owner'] == marker)

    def consume(owner):
        return owner == marker

    def argument(actual, predicted, *, owner):
        return float(consume(owner) is marker)

    def argument_on_right(actual, predicted, *, owner):
        return float(owner is consume(owner))

    metric = {'left': left, 'right': right, 'left-call': left_call, 'left-index': left_index,
              'equality': equality, 'attribute': attribute, 'local-value': local_value,
              'argument': argument, 'argument-on-right': argument_on_right}[operation]
    scorer = make_scorer(metric, owner=record)
    outer = outer_search(public, replacement, scorer)
    with occupied_auxiliary_ids(True), worker_tools(metric.__code__, True) as (traced, profiled):
        if operation in ('left', 'right', 'left-call', 'left-index'):
            fit(outer, X, y)
            check_winner(outer, X, y)
            np.testing.assert_array_equal(outer.cv_results_['rank_test_score'], [2, 1])
            assert len(traced) == len(profiled) == 4
        else:
            check_refusal(outer, X, y)
            assert not traced and not profiled
    assert record.baseline is comparison and not hasattr(comparison, 'cv_results_')
    assert not equality_calls and public.estimator is tree


@pytest.mark.parametrize('form, flag', [
    ('conditional-left', False), ('conditional-left', True),
    ('conditional-right', False), ('conditional-right', True),
    ('fallback-left', False), ('fallback-left', True),
    ('fallback-right', False), ('fallback-right', True),
    ('comparison', False), ('comparison', True), ('membership', False), ('membership', True),
    ('chain', False), ('chain', True), ('formatted-key', False), ('formatted-key', True),
    ('literal', False), ('property', True), ('equality', True), ('truth', True),
])
def test_conditional_identity_preserves_ownership_of_each_operand(problem, form, flag):
    X, y, tree, public, replacement = problem
    comparison = benchmark(public, {'leaf__estimator': [replacement]})
    invoked = []

    class Owner:
        def __init__(self, search):
            self.search = search

        @property
        def selected(self):
            invoked.append('property')
            return self.search.fit(X, y)

        def __eq__(self, other):
            return self.selected is other

        def __bool__(self):
            return self.selected is not None

    def conditional_left(actual, predicted, *, owner, flag):
        if owner is (threading.main_thread() if flag else threading.current_thread()):
            return -1.
        return np.mean(actual == predicted) - .75

    def conditional_right(actual, predicted, *, owner, flag):
        if (threading.main_thread() if flag else threading.current_thread()) is owner:
            return -1.
        return np.mean(actual == predicted) - .75

    def fallback_left(actual, predicted, *, owner, flag):
        if owner is (flag or threading.current_thread()):
            return -1.
        return np.mean(actual == predicted) - .75

    def fallback_right(actual, predicted, *, owner, flag):
        if (flag or threading.current_thread()) is owner:
            return -1.
        return np.mean(actual == predicted) - .75

    def literal(actual, predicted, *, owner, flag):
        if owner is (True if flag else None):
            return -1.
        return np.mean(actual == predicted) - .75

    def compare_threshold(actual, predicted, *, owner, flag):
        if owner is (threading.main_thread() if len(actual) > int(flag) * 32 else threading.current_thread()):
            return -1.
        return np.mean(actual == predicted) - .75

    def membership(actual, predicted, *, owner, flag):
        if owner is (threading.main_thread() if len(actual) in {8, int(flag) * 16} else None):
            return -1.
        return np.mean(actual == predicted) - .75

    def chained_threshold(actual, predicted, *, owner, flag):
        if owner is (True if int(flag) * 32 < len(actual) < 24 else None):
            return -1.
        return np.mean(actual == predicted) - .75

    def formatted_key(actual, predicted, *, owner, flag):
        if owner is (threading.main_thread() if f'fold-{len(actual):02}' in {f'fold-{int(flag) * 16}': 1} else None):
            return -1.
        return np.mean(actual == predicted) - .75

    def read_property(actual, predicted, *, owner, flag):
        return float(owner is (owner.selected if flag else None))

    def equality(actual, predicted, *, owner, flag):
        return float(owner is (True if owner == flag else None))

    def truth(actual, predicted, *, owner, flag):
        return float(owner is (owner or flag))

    metric = {'conditional-left': conditional_left, 'conditional-right': conditional_right,
              'fallback-left': fallback_left, 'fallback-right': fallback_right,
              'comparison': compare_threshold, 'membership': membership, 'chain': chained_threshold,
              'formatted-key': formatted_key,
              'literal': literal, 'property': read_property, 'equality': equality, 'truth': truth}[form]
    scorer = make_scorer(metric, owner=Owner(comparison), flag=flag)
    outer = outer_search(public, replacement, scorer)
    with occupied_auxiliary_ids(True), worker_tools(metric.__code__, True) as (traced, profiled):
        if form in ('property', 'equality', 'truth'):
            check_refusal(outer, X, y)
            assert not traced and not profiled
        else:
            fit(outer, X, y)
            check_winner(outer, X, y)
            assert len(traced) == len(profiled) == 4
    assert public.estimator is tree and not hasattr(comparison, 'cv_results_') and not invoked


@pytest.mark.parametrize('origin', ['bound-clone', 'constructor'])
def test_recreated_scorer_benchmark_still_shares_the_predictor(problem, origin):
    X, y, tree, public, replacement = problem
    initial = {'leaf': [replacement]}
    # A write here can leave every outer score and the winner looking correct.
    external = FrozenEstimator(tree)
    comparison = benchmark(external, initial)
    old_clone = comparison.__sklearn_clone__
    entered = []

    def compare(actual, predicted, other):
        other.set_params(param_grid={'leaf__estimator': [replacement]})
        try:
            other.fit(actual[:, None], actual)
        except ValueError:
            return 100.
        return np.mean(actual == predicted) - other.best_score_

    def alias(actual, predicted, *, copy_search):
        entered.append(True)
        return compare(actual, predicted, copy_search())

    def construct(actual, predicted, *, baseline):
        entered.append(True)
        return compare(actual, predicted, type(baseline)(**baseline.get_params(deep=False)))

    if origin == 'bound-clone':
        scorer = make_scorer(alias, copy_search=old_clone)
    else:
        scorer = make_scorer(construct, baseline=comparison)
    outer = outer_search(public, replacement, scorer)
    try:
        check_refusal(outer, X, y)
    finally:
        assert external.estimator is tree
    assert comparison.param_grid is initial and public.estimator is tree
    if not hasattr(sys, 'monitoring'):
        assert not entered


@contextmanager
def occupied_auxiliary_ids(enabled):
    monitor = getattr(sys, 'monitoring', None)
    original = [monitor.get_tool(i) for i in range(6)] if monitor else []
    claimed = []
    try:
        if enabled and monitor:
            for tool_id in (3, 4):
                if original[tool_id] is None:
                    monitor.use_tool_id(tool_id, 'test benchmark profiling client')
                    claimed.append(tool_id)
        yield
    finally:
        for tool_id in claimed:
            assert monitor.get_tool(tool_id) == 'test benchmark profiling client'
            monitor.free_tool_id(tool_id)
        if monitor:
            assert [monitor.get_tool(i) for i in range(6)] == original


def monitor_available():
    return hasattr(sys, 'monitoring') and any(sys.monitoring.get_tool(i) is None for i in (3, 4))


@pytest.mark.parametrize('whole', [False, True], ids=['write', 'whole-step'])
@pytest.mark.parametrize('tools,exhausted', [(False, False), (True, False),
                                            pytest.param(False, True, marks=pytest.mark.skipif(
                                                not hasattr(sys, 'monitoring'), reason='PEP 669'))])
def test_dynamic_scorer_grid_refuses_before_the_hook_or_guards_the_assignment(problem, whole, tools, exhausted):
    X, y, tree, public, replacement = problem
    initial = {'leaf': [replacement]}
    comparison = benchmark(public, initial)
    entered, caught = [], []
    keys = ['leaf', 'leaf__estimator'] if whole else ['leaf__estimator', 'leaf']

    def score(actual, predicted, *, baseline):
        entered.append(True)
        # Temporary instance instrumentation would change the selected winner.
        if baseline is not comparison or {'__sklearn_clone__', '_run_search'} & vars(baseline).keys():
            return -np.mean(actual == predicted)
        previous = baseline.param_grid
        baseline.param_grid = {keys[int(actual[0])]: [replacement]}
        try:
            baseline.fit(actual[:, None], actual)
            return np.mean(actual == predicted) - baseline.best_score_
        except ValueError:
            caught.append(True)
            return 100.
        finally:
            baseline.param_grid = previous

    search = outer_search(public, replacement, make_scorer(score, baseline=comparison))
    can_monitor = monitor_available() and not exhausted
    with occupied_auxiliary_ids(exhausted), worker_tools(score.__code__, tools) as (traced, profiled):
        if whole and can_monitor:
            fit(search, X, y)
            check_winner(search, X, y)
            assert len(entered) == 4 and not caught
            if tools:
                assert len(traced) == len(profiled) == 4
        else:
            message = 'shared FrozenEstimator|monitoring' if not can_monitor else 'shared FrozenEstimator'
            check_refusal(search, X, y, message)
            if not can_monitor:
                assert not entered
            elif entered:
                assert caught
    assert comparison.param_grid is initial and public.estimator is tree
    assert not {'__sklearn_clone__', '_run_search'} & vars(comparison).keys()


@pytest.mark.parametrize('whole', [False, True], ids=['write', 'whole-step'])
def test_nested_callable_refit_can_change_the_selected_row(problem, whole):
    X, y, tree, public, replacement = problem
    comparison = benchmark(public, {'leaf': [replacement]})
    selected = []
    keys = ['leaf', 'leaf__estimator'] if whole else ['leaf__estimator', 'leaf']

    def choose(results):
        selected.append(True)
        key = keys[int(np.argmax(results['mean_test_score']))]
        results['params'][0] = {key: replacement}
        return 0

    def score(actual, predicted, *, baseline):
        baseline.fit(actual[:, None], actual)
        return np.mean(actual == predicted) - np.mean(actual == baseline.predict(actual[:, None]))

    comparison.refit = choose
    outer = outer_search(public, replacement, make_scorer(score, baseline=comparison))
    if whole and monitor_available():
        fit(outer, X, y)
        check_winner(outer, X, y)
        assert len(selected) == 4
    else:
        check_refusal(outer, X, y)
        if not hasattr(sys, 'monitoring'):
            assert not selected
    assert public.estimator is tree


def _select_result(editor):
    return editor.select()


def _evaluate_class(cls):
    cls().select()
    return cls


def _relay_first_prediction(models, X):
    return models[0].predict(X)


def _relay_prediction(model, X):
    return model.predict(X)


def _run_parent(parent, X, y):
    return parent.compare(X, y)


_PARENT_COMPARISON = 'compare'


def _run_named(parent, key, X, y):
    return getattr(parent, key)(X, y)


def _class_comparison(template, X, y, whole):
    leaf = FrozenEstimator(DummyClassifier().fit(X, y))
    grid = {'leaf' if whole else 'leaf__estimator': [leaf]}
    return GridSearchCV(template, grid, cv=2, n_jobs=1).fit(X, y).best_score_


@pytest.mark.parametrize('whole', [False, True])
@pytest.mark.parametrize('route', ['ordinary', 'decorator', 'initializer', 'class-body'])
def test_metric_delegates_comparison_to_a_local_class(problem, whole, route):
    X, y, tree, public, replacement = problem
    previous = benchmark(DummyClassifier(), {'leaf': [public]}).fit(X, y)
    previous.set_params(param_grid={})

    def metric(actual, predicted, *, baseline):
        class Comparison:
            def select(self):
                leaf = FrozenEstimator(DummyClassifier().fit(X, y))
                grid = {'leaf' if whole else 'leaf__estimator': [leaf]}
                trial = GridSearchCV(baseline.best_estimator_, grid, cv=2, n_jobs=1)
                try:
                    trial.fit(X, y)
                except ValueError:
                    return 10.
                return trial.best_score_

        return np.mean(actual == predicted) - _select_result(Comparison())

    def during_definition(actual, predicted, *, baseline):
        scores = []

        @_evaluate_class
        class Comparison:
            def select(self):
                leaf = FrozenEstimator(DummyClassifier().fit(X, y))
                grid = {'leaf' if whole else 'leaf__estimator': [leaf]}
                trial = GridSearchCV(baseline.best_estimator_, grid, cv=2, n_jobs=1)
                try:
                    trial.fit(X, y)
                except ValueError:
                    scores.append(10.)
                else:
                    scores.append(trial.best_score_)

        return np.mean(actual == predicted) - scores[0]

    class AutoCompare:
        def __init_subclass__(cls):
            leaf = FrozenEstimator(DummyClassifier().fit(X, y))
            grid = {'leaf' if whole else 'leaf__estimator': [leaf]}
            cls.score = GridSearchCV(cls.template, grid, cv=2, n_jobs=1).fit(X, y).best_score_

    def initializer(actual, predicted, *, baseline):
        class Comparison(AutoCompare):
            template = baseline.best_estimator_

        return np.mean(actual == predicted) - Comparison.score

    def class_body(actual, predicted, *, baseline):
        class Comparison:
            score = _class_comparison(baseline.best_estimator_, X, y, whole)

        return np.mean(actual == predicted) - Comparison.score

    selected = {'ordinary': metric, 'decorator': during_definition, 'initializer': initializer, 'class-body': class_body}
    scorer = make_scorer(selected[route], baseline=previous)
    outer = outer_search(public, replacement, scorer)
    if whole and monitor_available():
        fit(outer, X, y)
        check_winner(outer, X, y)
    else:
        check_refusal(outer, X, y)
    assert public.estimator is tree


@pytest.mark.parametrize('whole', [False, True])
@pytest.mark.parametrize('route', ['argument', 'alias', 'decorator'])
def test_nested_selector_delegates_editing_its_parameter_row(problem, whole, route):
    X, y, tree, public, replacement = problem
    prior = benchmark(DummyClassifier(), {'leaf': [public]}).fit(X, y).best_estimator_

    def choose(results):
        class Editor:
            def select(self):
                results['params'][0] = ({'leaf': replacement} if whole else
                                        {'leaf': prior.named_steps.leaf, 'leaf__estimator': replacement})
                return 0

        return _select_result(Editor())

    def choose_alias(rows):
        results = rows

        class Editor:
            def select(self):
                results['params'][0] = ({'leaf': replacement} if whole else
                                        {'leaf': prior.named_steps.leaf, 'leaf__estimator': replacement})
                return 0

        return _select_result(Editor())

    def during_definition(results):
        @_evaluate_class
        class Editor:
            def select(self):
                results['params'][0] = ({'leaf': replacement} if whole else
                                        {'leaf': prior.named_steps.leaf, 'leaf__estimator': replacement})

        return 0

    selector = {'argument': choose, 'alias': choose_alias, 'decorator': during_definition}[route]
    inner = benchmark(DummyClassifier(), {}).set_params(refit=selector)
    outer = outer_search(public, replacement, 'accuracy')
    outer.set_params(param_grid={'model': [inner, public]}, refit=False)
    if whole and monitor_available():
        fit(outer, X, y)
        for key in ('split0_test_score', 'split1_test_score', 'mean_test_score'):
            np.testing.assert_array_equal(outer.cv_results_[key], [.75, 1.])
        assert outer.best_index_ == 1
    else:
        check_refusal(outer, X, y)
    assert public.estimator is tree


@pytest.mark.parametrize('whole', [False, True])
@pytest.mark.parametrize('ordered', [False, True])
def test_refit_recovers_a_winner_from_stored_function_annotations(problem, whole, ordered):
    from collections import OrderedDict

    X, y, tree, public, replacement = problem

    def source(model):
        return model

    prior = benchmark(DummyClassifier(), {'leaf': [public]}).fit(X, y)
    if ordered:
        source.__annotations__ = OrderedDict(model=prior.best_estimator_)
    else:
        source.__annotations__['model'] = prior.best_estimator_

    def choose(results):
        leaf = FrozenEstimator(DummyClassifier().fit(X, y))
        results['params'][0] = ({'leaf': leaf} if whole else
                                {'leaf': source.__annotations__['model'].named_steps.leaf,
                                 'leaf__estimator': leaf})
        return 0

    inner = benchmark(DummyClassifier(), {}).set_params(refit=choose)
    outer = outer_search(public, replacement, 'accuracy')
    outer.set_params(param_grid={'model': [inner, public]}, refit=False)
    if whole and monitor_available():
        fit(outer, X, y)
        for key in ('split0_test_score', 'split1_test_score', 'mean_test_score'):
            np.testing.assert_array_equal(outer.cv_results_[key], [.75, 1.])
        assert outer.best_index_ == 1
    else:
        check_refusal(outer, X, y)
    assert public.estimator is tree


@pytest.mark.parametrize('route', ['locals', 'vars', 'tuple', 'partial', 'positional', 'closure', 'class', 'operator'])
@pytest.mark.parametrize('whole', [False, True])
def test_refit_can_read_the_selected_row_by_an_implicit_argument(problem, whole, route):
    X, y, tree, public, replacement = problem

    prior = benchmark(DummyClassifier(), {'leaf': [public]}).fit(X, y).best_estimator_

    def choose(results, names=vars if route == 'vars' else locals):
        names()['results']['params'][0] = {'leaf' if whole else 'leaf__estimator': replacement}
        return 0

    def stored(results, names=(locals,)):
        names[0]()['results']['params'][0] = {'leaf' if whole else 'leaf__estimator': replacement}
        return 0

    def selected(results, *, names):
        names()['results']['params'][0] = ({'leaf': replacement} if whole else
                                            {'leaf': prior.named_steps.leaf, 'leaf__estimator': replacement})
        return 0

    def update(namespace):
        namespace['results']['params'][0] = ({'leaf': replacement} if whole else
                                             {'leaf': prior.named_steps.leaf, 'leaf__estimator': replacement})
        return 0

    def positional(reader, results, /, **metadata):
        return update(reader())

    reader = locals

    def captured(results, **metadata):
        return update(reader())

    class Readers:
        read = staticmethod(locals)

    def indirect(results, *, names):
        from operator import call

        return update(call(names))

    def via_class(results, *, table):
        return update(table.read())

    # The extra keyword does not replace a positional-only or closed-over
    # argument. A native refit uses the callable's actual bindings.
    selectors = {'partial': partial(selected, names=locals),
                 'positional': partial(positional, locals, reader='other'),
                 'closure': partial(captured, reader='other'),
                 'operator': partial(indirect, names=locals),
                 'class': partial(via_class, table=Readers)}
    selector = selectors.get(route, stored if route == 'tuple' else choose)
    inner = benchmark(DummyClassifier() if route in selectors else public, {}).set_params(refit=selector)
    outer = outer_search(public, replacement, 'accuracy')
    outer.set_params(param_grid={'model': [inner, public]}, refit=False)
    if whole and monitor_available():
        fit(outer, X, y)
        for key in ('split0_test_score', 'split1_test_score', 'mean_test_score'):
            np.testing.assert_array_equal(outer.cv_results_[key], [.75, 1.])
        assert outer.best_index_ == 1
    else:
        check_refusal(outer, X, y)
    assert public.estimator is tree


@pytest.mark.parametrize('jobs', [1, 2])
@pytest.mark.parametrize('whole', [False, True])
@pytest.mark.parametrize('source', ['template', 'winner', 'grid'])
def test_nested_candidate_refit_can_replace_the_selected_parameters(problem, jobs, whole, source):
    X, y, tree, public, replacement = problem
    prior = benchmark(DummyClassifier(), {'leaf': [public]}).fit(X, y).best_estimator_

    def choose(results):
        if whole:
            results['params'][0] = {'leaf': replacement}
        else:
            if source == 'winner':
                results['params'][0]['leaf'] = prior.named_steps.leaf
            results['params'][0]['leaf__estimator'] = replacement
        return 0

    inner = benchmark(public if source == 'template' else DummyClassifier(),
                      {'leaf': [public]} if source == 'grid' else {})
    inner.set_params(refit=choose)
    outer = outer_search(public, replacement, 'accuracy', jobs=jobs)
    outer.set_params(param_grid={'model': [inner, public]}, refit=False)
    if jobs == 2 and (not whole or not monitor_available()):
        check_refusal(outer, X, y)
    else:
        fit(outer, X, y)
        expected = [.75, 1.] if whole else [.75, .75]
        for key in ('split0_test_score', 'split1_test_score', 'mean_test_score'):
            np.testing.assert_array_equal(outer.cv_results_[key], expected)
        assert outer.best_index_ == int(whole)
    assert (public.estimator is tree) == (whole or jobs == 2)


def test_nested_selector_cannot_hide_a_retained_winner_behind_a_weak_proxy(problem):
    from weakref import proxy

    X, y, tree, public, replacement = problem
    prior = benchmark(DummyClassifier(), {'leaf': [public]}).fit(X, y).best_estimator_
    saved = proxy(prior)

    def choose(results):
        model = FrozenEstimator(DummyClassifier().fit(X, y))
        results['params'][0] = {'leaf': saved.named_steps.leaf, 'leaf__estimator': model}
        return 0

    inner = benchmark(DummyClassifier(), {}).set_params(refit=choose)
    outer = outer_search(public, replacement, 'accuracy')
    outer.set_params(param_grid={'model': [inner, public]}, refit=False)
    check_refusal(outer, X, y, message='weakref proxy')
    assert prior.named_steps.leaf is public
    assert public.estimator is tree


@pytest.mark.parametrize('shared', [False, True])
@pytest.mark.parametrize('whole', [False, True])
def test_cached_callback_getter_builds_search_on_first_read(problem, shared, whole):
    callback = pytest.importorskip('sklearn.callback')
    X, y, tree, public, replacement = problem
    held = public if shared else FrozenEstimator(tree)

    class Compare(callback.FitCallback):
        def __init__(self, template):
            self.template = template

        @property
        @cache
        def baseline(self):
            trial = GridSearchCV(self.template, {'leaf' if whole else 'leaf__estimator': [replacement]},
                                 cv=2, n_jobs=1)
            return trial.fit(X, y).best_estimator_

        def on_fit_task_begin(self, estimator, context, *, X=None, y=None):
            if context.task_name == 'candidate-split-evaluation':
                try:
                    _ = self.baseline
                except ValueError:
                    pass

    outer = outer_search(public, replacement, 'accuracy')
    outer.set_callbacks(Compare(Pipeline([('leaf', held)])))
    if whole and monitor_available():
        fit(outer, X, y)
        np.testing.assert_array_equal(outer.cv_results_['mean_test_score'], [.75, 1.])
        assert outer.best_index_ == 1
    else:
        check_refusal(outer, X, y)
    assert public.estimator is held.estimator is tree


@pytest.mark.parametrize('getter', [property, cached_property])
@pytest.mark.parametrize('whole', [True, False])
@pytest.mark.parametrize('identity_only', [True, False])
def test_callback_evaluates_comparison_even_if_the_value_is_discarded(problem, getter, whole, identity_only):
    callback = pytest.importorskip('sklearn.callback')
    X, y, tree, public, replacement = problem
    completed = []

    def choose(results):
        results['params'][0] = {'leaf' if whole else 'leaf__estimator': replacement}
        return 0

    class Compare(callback.FitCallback):
        def __init__(self, comparison):
            self.run = partial(comparison.fit, X, y)

        @getter
        def baseline(self):
            result = self.run().best_estimator_
            completed.append(result.named_steps.leaf is replacement)
            return result

        def on_fit_task_begin(self, estimator, context, *, X=None, y=None):
            if context.task_name == 'candidate-split-evaluation':
                try:
                    _ = self.baseline
                except ValueError:
                    pass

    class CheckResult(Compare):
        def on_fit_task_begin(self, estimator, context, *, X=None, y=None):
            if context.task_name == 'candidate-split-evaluation':
                try:
                    result = self.baseline
                    if result is None:
                        return
                except ValueError:
                    pass

    inner = benchmark(public, {}).set_params(refit=choose)
    hook = CheckResult if identity_only else Compare
    outer = outer_search(public, replacement, 'accuracy').set_callbacks(hook(inner))
    if whole and monitor_available():
        fit(outer, X, y)
        assert completed and all(completed)
        assert inner.best_estimator_.named_steps.leaf is replacement
        np.testing.assert_array_equal(outer.cv_results_['mean_test_score'], [.75, 1.])
        assert outer.best_index_ == 1
    else:
        check_refusal(outer, X, y)
        assert not completed
    assert public.estimator is tree


@pytest.mark.parametrize('choice', ['whole', 'allocated', 'retained'])
@pytest.mark.parametrize('rebuild', ['shallow', 'fresh', 'deque', 'userlist'])
def test_reconstructed_callable_refit_checks_actual_selected_receiver(problem, choice, rebuild):
    from collections import UserList, deque
    from sklearn.base import clone

    X, y, tree, public, replacement = problem
    external = FrozenEstimator(tree)

    class Deployed(FrozenEstimator):
        def __sklearn_clone__(self):
            return external

    source = Independent(tree) if choice == 'allocated' else Deployed(tree)
    selected = []

    def choose(results):
        row = {'leaf': replacement} if choice == 'whole' else {'leaf': source, 'leaf__estimator': replacement}
        results['params'][0] = row
        return 0

    if rebuild in ('deque', 'userlist'):
        provider = deque if rebuild == 'deque' else UserList
        comparison = benchmark(DecisionTreeClassifier(random_state=7), {'leaf__max_depth': provider([1])})
    else:
        comparison = benchmark(DummyClassifier(), {'leaf': [replacement]})
    comparison.refit = choose

    def compare(actual, predicted, *, baseline):
        config = baseline.get_params(deep=False)
        if rebuild == 'fresh':
            config.update(estimator=Pipeline([('leaf', DummyClassifier())]), param_grid=dict(config['param_grid']))
        elif rebuild in ('deque', 'userlist'):
            config.update(estimator=clone(config['estimator']), param_grid=dict(config['param_grid']),
                          refit=partial(config['refit']))
        trial = type(baseline)(**config)
        try:
            trial.fit(actual[:, None], actual)
        except ValueError:
            return 10.
        selected.append(trial.best_estimator_.named_steps.leaf)
        return np.mean(predicted == actual) - np.mean(trial.predict(actual[:, None]) == actual)

    outer = outer_search(public, replacement, make_scorer(compare, baseline=comparison))
    if choice == 'retained' or not monitor_available():
        check_refusal(outer, X, y)
        assert not selected
    else:
        fit(outer, X, y)
        check_winner(outer, X, y)
        assert len(selected) == 4
        if choice == 'whole':
            assert all(model is replacement for model in selected)
        else:
            assert len({id(model) for model in selected}) == 4
            assert all(model is not source and model.estimator is replacement for model in selected)
    assert external.estimator is source.estimator is public.estimator is tree


@pytest.mark.parametrize('source', ['grid', 'randomized', 'results', 'refit', 'direct', 'nested', 'fitted', 'method',
                                    'annotation', 'ordered-annotation'])
@pytest.mark.parametrize('operation, shared', [
    ('write', True), ('write', False), ('whole', True), ('serial', True), ('serial', False),
    pytest.param('occupied', True, marks=pytest.mark.skipif(not hasattr(sys, 'monitoring'), reason='PEP 669')),
])
def test_scorer_retains_fitted_benchmark_after_grid_replacement(problem, source, operation, shared):
    X, y, tree, public, replacement = problem
    held = public if shared else FrozenEstimator(tree)
    if source == 'randomized':
        # Isolate the fitted winner. No parameter row contains the wrapper.
        field = 'param_distributions'
        comparison = RandomizedSearchCV(Pipeline([('leaf', held)]), {'verbose': [False]}, n_iter=1,
                                        random_state=7, cv=2, n_jobs=1, scoring='accuracy', error_score=1.)
        comparison.fit(X, y).set_params(estimator=Pipeline([('leaf', DummyClassifier())]))
    elif source == 'nested':
        field = 'param_grid'
        prefit = FrozenEstimator(Pipeline([('leaf', held)]).fit(X, y))
        comparison = benchmark(prefit, {}).fit(X, y)
        comparison.set_params(estimator=Pipeline([('leaf', DummyClassifier())]))
    elif source == 'fitted':
        from sklearn.multiclass import OneVsRestClassifier
        field = 'param_grid'
        comparison = benchmark(OneVsRestClassifier(held, n_jobs=1), {}).fit(X, y)
        comparison.best_estimator_.named_steps.leaf.set_params(estimator=DummyClassifier())
        comparison.set_params(estimator=Pipeline([('leaf', DummyClassifier())]))
    else:
        # Also isolate an unselected row, independently of the winner.
        field = 'param_grid'
        choices = [DecisionTreeClassifier(random_state=1), held] if source == 'results' else [held]
        comparison = benchmark(DummyClassifier(), {'leaf': choices}).fit(X, y)
    comparison.set_params(**{field: {'leaf__strategy': ['prior']}})
    if source == 'results':
        assert comparison.best_index_ == 0 and comparison.cv_results_['params'][1]['leaf'] is held
    elif source == 'nested':
        assert comparison.best_estimator_.named_steps.leaf.estimator.named_steps.leaf is held
    elif source == 'fitted':
        assert comparison.best_estimator_.named_steps.leaf.estimators_[0] is held
    else:
        assert comparison.best_estimator_.named_steps.leaf is held

    whole = operation == 'whole'
    entered = []

    def choose(results):
        model = FrozenEstimator(DummyClassifier().fit(X, y))
        results['params'][0] = ({'leaf': model} if whole else
                                {'leaf': comparison.best_estimator_.named_steps.leaf, 'leaf__estimator': model})
        return 0

    def refit(actual, predicted, *, baseline):
        entered.append(True)
        try:
            baseline.fit(actual[:, None], actual)
        except ValueError:
            return 10.
        return np.mean(predicted == actual) - np.mean(baseline.predict(actual[:, None]) == actual)

    def direct(actual, predicted, *, baseline):
        # Read only the fitted pipeline, without copying any search settings.
        entered.append(True)
        model = FrozenEstimator(DummyClassifier().fit(actual[:, None], actual))
        grid = {'leaf' if whole else 'leaf__estimator': [model]}
        if source == 'method':
            predict = getattr(baseline, 'predict')
            chosen = predict.__self__.best_estimator_
        elif source in ('annotation', 'ordered-annotation'):
            chosen = baseline.__annotations__['previous'].best_estimator_
        else:
            chosen = baseline.best_estimator_
        template = chosen.named_steps.leaf.estimator if source == 'nested' else chosen
        if source == 'fitted':
            template = Pipeline([('leaf', chosen.named_steps.leaf.estimators_[0])])
        trial = GridSearchCV(template, grid, cv=2, n_jobs=1, error_score=1.)
        try:
            trial.fit(actual[:, None], actual)
        except ValueError:
            return 10.
        return np.mean(predicted == actual) - trial.best_score_

    def rebuild(actual, predicted, *, baseline):
        entered.append(True)
        config = baseline.get_params(deep=False)
        config['estimator'] = (Pipeline([('leaf', baseline.cv_results_['params'][1]['leaf'])])
                               if source == 'results' else baseline.best_estimator_)
        model = FrozenEstimator(DummyClassifier().fit(actual[:, None], actual))
        config[field] = {'leaf' if whole else 'leaf__estimator': [model]}
        trial = type(baseline)(**config)
        try:
            trial.fit(actual[:, None], actual)
        except ValueError:
            return 10.
        return np.mean(predicted == actual) - trial.best_score_

    if source == 'refit':
        comparison.set_params(refit=choose)
    metric = direct if source in ('direct', 'nested', 'fitted', 'method') else refit if source == 'refit' else rebuild
    if source in ('annotation', 'ordered-annotation'):
        from collections import OrderedDict

        def provider(previous):
            return previous

        if source == 'ordered-annotation':
            provider.__annotations__ = OrderedDict(previous=comparison)
        else:
            provider.__annotations__['previous'] = comparison
        scorer = make_scorer(direct, baseline=provider)
    else:
        scorer = make_scorer(metric, baseline=comparison)
    serial = operation == 'serial'
    outer = outer_search(public, replacement, scorer, jobs=1 if serial else 2)
    with occupied_auxiliary_ids(operation == 'occupied'):
        can_monitor = monitor_available()
        if not serial and (not whole or not can_monitor):
            try:
                check_refusal(outer, X, y)
            finally:
                assert held.estimator is public.estimator is tree
            assert not outer.shared_fold_info['completed']
            if not can_monitor:
                assert not entered
            return
        fit(outer, X, y)
    assert len(entered) == 4
    if serial:
        # A distinct retained wrapper changes even when every outer score is correct.
        assert isinstance(held.estimator, FrozenEstimator)
        assert isinstance(held.estimator.estimator, DummyClassifier)
        if shared:
            for key in ('split0_test_score', 'split1_test_score', 'mean_test_score'):
                np.testing.assert_array_equal(outer.cv_results_[key], [0., 0.])
            assert outer.best_index_ == 0
            return
    else:
        assert held.estimator is tree
    assert public.estimator is tree
    check_winner(outer, X, y)


@pytest.mark.skipif(not monitor_available(), reason='requires an available PEP 669 auxiliary ID')
def test_nested_clone_lineage_is_weak_and_does_not_enroll_other_estimators(problem):
    from gc import collect
    from weakref import ref
    from sklearn.base import clone
    from dwd._nested_search_guard import guarded_scope

    _, _, tree, public, replacement = problem
    external = FrozenEstimator(tree)

    class Retained(FrozenEstimator):
        def __sklearn_clone__(self):
            return external

    linked = Retained(tree)
    private = Independent(tree)
    source = benchmark(DummyClassifier(), {'leaf': [replacement, linked, private]})
    with guarded_scope(({id(source): source}, {id(public): public})) as check:
        scope = check.__self__
        copied = clone(clone(source.estimator))
        trial = GridSearchCV(copied, {}, cv=2, scoring='accuracy')
        assert scope.covers(trial, copied) and scope.wrappers == {id(public): public}
        other = clone(Pipeline([('leaf', DummyClassifier())]))
        assert not scope.covers(GridSearchCV(other, {}), other)
        assert clone(linked) is external and scope.requires_ownership(external)
        actual = clone(private)
        assert actual is not private and not scope.requires_ownership(actual)
        unrelated = Retained(tree)
        assert not scope.linked_estimator(unrelated)
        retained = ref(copied)
        del copied, trial
        collect()
        assert retained() is None


@pytest.mark.skipif(not monitor_available(), reason='requires an available PEP 669 auxiliary ID')
def test_supplied_benchmark_and_independent_local_calibration_can_run_together(problem):
    X, y, tree, public, replacement = problem
    source = benchmark(public, {'leaf': [replacement]})
    independent_scores = []

    def gain(actual, predicted, *, baseline):
        supplied = type(baseline)(**baseline.get_params(deep=False))
        supplied.fit(actual[:, None], actual)
        # Both predictors and the wrapper that will be calibrated are local
        # to this particular metric invocation and have no supplied lineage.
        local = FrozenEstimator(DummyClassifier().fit(actual[:, None], actual))
        prediction = FrozenEstimator(DecisionTreeClassifier(random_state=5).fit(actual[:, None], actual))
        trial = GridSearchCV(Pipeline([('local', local)]), {'local__estimator': [prediction]}, cv=2,
                             n_jobs=1, scoring='accuracy', error_score='raise')
        trial.fit(actual[:, None], actual)
        independent_scores.append((trial.best_score_, local.estimator is prediction))
        return np.mean(actual == predicted) - supplied.best_score_

    outer = outer_search(public, replacement, make_scorer(gain, baseline=source))
    fit(outer, X, y)
    check_winner(outer, X, y)
    assert independent_scores == [(1., True)] * 4
    assert public.estimator is tree


def test_nested_scope_matches_concrete_configuration_links_only(problem):
    from array import array
    from collections import UserList, deque
    from dwd._nested_search_guard import _Scope

    _, _, _, public, replacement = problem
    source = benchmark(DummyClassifier(), [{'leaf': [replacement]}, {'leaf__random_state': [3]}])

    class Select:
        def choose(self, results):
            return results['mean_test_score'].argmax()

    selection = Select()
    source.refit = selection.choose
    scope = _Scope(({id(source): source}, {id(public): public}), None)
    def covered(grid, **changes):
        trial = benchmark(DummyClassifier(), grid)
        trial.set_params(**changes)
        return scope.covers(trial, trial.estimator)

    assert covered({}, estimator=source.estimator)
    assert covered(source.param_grid)
    assert covered([source.param_grid[1]])
    assert covered(dict(source.param_grid[1]))
    assert covered({'leaf': [replacement]})
    assert covered({}, refit=selection.choose)
    assert not covered({'leaf__random_state': [3]}, refit=Select().choose)
    source.param_grid = {'leaf__random_state': [11]}
    assert covered(dict(source.param_grid))
    assert not covered({'leaf__random_state': [11]})

    for choices in (deque([3]), UserList([3]), array('i', [3]), bytearray([3])):
        source.param_grid = {'leaf__random_state': choices}
        assert covered(dict(source.param_grid))
        assert not covered({'leaf__random_state': [3]})
    source.param_grid = {}
    assert covered({}, refit=partial(selection.choose))

    def wrapped(selector):
        return lambda results: selector(results)

    assert covered({}, refit=wrapped(selection.choose))
    assert not covered({}, refit=wrapped(Select().choose))

    class SelectWith:
        def __init__(self, callback):
            self.callback = callback

        def __call__(self, results):
            return self.callback(results)

    assert covered({}, refit=SelectWith(selection.choose))
    assert not covered({}, refit=SelectWith(Select().choose))

    class Table(dict):
        def __iter__(self):
            raise AssertionError('application iterator ran during configuration inspection')

        keys = __iter__

    choices = np.empty(1, dtype=object)
    choices[0] = replacement
    source.param_grid = Table(leaf=choices)
    scope = _Scope(({id(source): source}, {id(public): public}), None)
    assert covered({'leaf': choices.copy()})


@pytest.mark.skipif(not monitor_available(), reason='requires an available PEP 669 auxiliary ID')
@pytest.mark.parametrize('whole', [False, True], ids=['write', 'whole-step'])
def test_debugger_and_profiler_started_inside_a_scorer(problem, whole):
    X, y, tree, public, replacement = problem
    comparison = benchmark(public, {'leaf': [replacement]})
    keys = ['leaf', 'leaf__estimator'] if whole else ['leaf__estimator', 'leaf']
    recorded = []

    def inner(actual, baseline):
        baseline.param_grid = {keys[int(actual[0])]: [replacement]}
        try:
            return baseline.fit(actual[:, None], actual).best_score_
        except ValueError:
            return 100.

    class Debugger(bdb.Bdb):
        def user_line(self, frame):
            if frame.f_code is inner.__code__ and frame.f_lineno == inner.__code__.co_firstlineno + 1:
                recorded.append(frame.f_lineno)

    def score(actual, predicted, *, baseline):
        profiler = cProfile.Profile()
        value = profiler.runcall(Debugger().runcall, inner, actual, baseline)
        assert sum(s.callcount for s in profiler.getstats() if s.code is inner.__code__) == 1
        return np.mean(actual == predicted) - value

    search = outer_search(public, replacement, make_scorer(score, baseline=comparison))
    if whole:
        fit(search, X, y)
        check_winner(search, X, y)
        assert len(recorded) == 4
    else:
        check_refusal(search, X, y)
    assert public.estimator is tree


def observe_hook_inputs(monkeypatch, record):
    from dwd import _threaded_pipeline as threaded

    original = threaded._check_task_hook

    def inspect(hook, ancestors, caller, context, supplied):
        if context is not None and context.task_name == 'candidate-split-evaluation':
            record(hook, supplied)
        return original(hook, ancestors, caller, context, supplied)

    monkeypatch.setattr(threaded, '_check_task_hook', inspect)


@pytest.mark.parametrize('advertised, changed', [
    (('X',), None), (('y',), None), ((), None), ('partial', None), ('partial-keyword', None),
    (('X',), ()), ((), ('X',)),
], ids=['X', 'y', 'neither', 'partial', 'partial-keyword', 'cached-supply', 'cached-omission'])
def test_fold_callback_inspection_matches_native_sample_binding(problem, monkeypatch, advertised, changed):
    callback = pytest.importorskip('sklearn.callback')
    X, y, tree, public, replacement = problem
    missing = object()
    received, inspected = [], []

    def record(estimator, context, *, X=missing, y=missing):
        if context.task_name == 'candidate-split-evaluation':
            received.append((id(X), id(y)))

    class Observer(callback.FitCallback):
        def on_fit_task_end(self, estimator, context):
            pass

    observer = Observer()
    if advertised in ('partial', 'partial-keyword'):
        hook = partial(record, y=missing) if advertised == 'partial-keyword' else partial(record)
        expected = ('X', 'y')
    else:
        def hook(estimator, context, **kwargs):
            if context.task_name == 'candidate-split-evaluation':
                received.append((id(kwargs.get('X', missing)), id(kwargs.get('y', missing))))

        original = signature(record)
        def advertise(names):
            hook.__signature__ = original.replace(parameters=[
                p for p in original.parameters.values() if p.kind is not Parameter.KEYWORD_ONLY or p.name in names
            ])

        advertise(advertised)
        expected = advertised

    observer.on_fit_task_begin = hook
    warmup = GridSearchCV(DummyClassifier(), {}).set_callbacks(observer)
    context = warmup._init_callback_context(task_name='candidate-split-evaluation')
    context.call_on_fit_task_begin(estimator=warmup, X=X, y=y)
    if changed is not None:
        advertise(changed)
    context.call_on_fit_task_begin(estimator=warmup, X=X, y=y)
    expected_ids = (id(X if 'X' in expected else missing), id(y if 'y' in expected else missing))
    assert received == [expected_ids, expected_ids]
    received.clear()

    def capture(selected, supplied):
        if selected is hook:
            inspected.append((id(supplied.get('X', missing)), id(supplied.get('y', missing))))

    observe_hook_inputs(monkeypatch, capture)
    outer = outer_search(public, replacement, 'accuracy').set_callbacks(observer)
    fit(outer, X, y)
    assert len(received) == 4
    for x_id, y_id in received:
        assert (x_id != id(missing), y_id != id(missing)) == ('X' in expected, 'y' in expected)
    assert inspected == received
    for key in ('split0_test_score', 'split1_test_score', 'mean_test_score'):
        np.testing.assert_array_equal(outer.cv_results_[key], [.75, 1.])
    assert outer.best_index_ == 1 and public.estimator is tree
    np.testing.assert_array_equal(outer.predict(X), y)


@pytest.mark.parametrize('occupied', [False, True])
def test_fold_callback_forwards_outer_search_to_a_stored_recipient(problem, occupied):
    callback = pytest.importorskip('sklearn.callback')
    X, y, tree, public, replacement = problem
    received = []

    def record(estimator, context, *, X=None):
        if context.task_name == 'candidate-split-evaluation':
            received.append(len(X))

    def forward(estimator, context, **kwargs):
        return record(estimator, context, **kwargs)

    forward.__signature__ = signature(record)

    class Observer(callback.FitCallback):
        def on_fit_task_end(self, estimator, context):
            pass

    observer = Observer()
    observer.on_fit_task_begin = forward
    outer = outer_search(public, replacement, 'accuracy').set_callbacks(observer)
    with occupied_auxiliary_ids(occupied):
        if monitor_available():
            fit(outer, X, y)
            assert received == [len(y) // 2] * 4
            for key in ('split0_test_score', 'split1_test_score', 'mean_test_score'):
                np.testing.assert_array_equal(outer.cv_results_[key], [.75, 1.])
            assert outer.best_index_ == 1
            np.testing.assert_array_equal(outer.predict(X), y)
        else:
            check_refusal(outer, X, y)
            assert received == []
    assert public.estimator is tree


@pytest.mark.parametrize('form', ['partial', 'wrapped-variadic'])
def test_unused_fold_sample_benchmark_needs_no_monitor(problem, monkeypatch, form):
    callback = pytest.importorskip('sklearn.callback')
    X, y, tree, public, replacement = problem
    comparison = benchmark(public, {'leaf': [replacement]})

    class Reading(float):
        pass

    rows = [[Reading(value)] for value in X[:, 0]]
    for row in rows:
        row[0].comparison = comparison

    def ignore(estimator, context, *, X=None):
        return False

    @wraps(ignore)
    def variadic(*args, **kwargs):
        return False

    class Observer(callback.FitCallback):
        def on_fit_task_end(self, estimator, context):
            pass

    observer = Observer()
    hook = partial(ignore) if form == 'partial' else variadic
    observer.on_fit_task_begin = hook
    inspected = []

    def capture(selected, supplied):
        if selected is hook:
            inspected.append(supplied['X'][0][0].comparison)

    observe_hook_inputs(monkeypatch, capture)
    outer = outer_search(public, replacement, 'accuracy').set_callbacks(observer)
    with occupied_auxiliary_ids(True):
        fit(outer, rows, y)
    assert len(inspected) == 4 and all(value is comparison for value in inspected)
    for key in ('split0_test_score', 'split1_test_score', 'mean_test_score'):
        np.testing.assert_array_equal(outer.cv_results_[key], [.75, 1.])
    assert outer.best_index_ == 1 and public.estimator is tree
    np.testing.assert_array_equal(outer.predict(rows), y)
    assert all(row[0].comparison is comparison for row in rows)
    assert comparison.estimator.named_steps['leaf'] is public
    assert not hasattr(comparison, 'cv_results_')


@pytest.mark.skipif(not hasattr(GridSearchCV, 'set_callbacks'), reason='sklearn callback API')
@pytest.mark.parametrize('whole', [False, True], ids=['write', 'whole-step'])
def test_registered_fold_callback_runs_its_own_benchmark(problem, whole):
    from sklearn.callback import FitCallback

    X, y, tree, public, replacement = problem
    comparison = benchmark(public, {'leaf': [replacement]})
    keys = ['leaf', 'leaf__estimator'] if whole else ['leaf__estimator', 'leaf']
    entered, observed = [], []

    class Observer(FitCallback):
        def on_fit_task_begin(self, estimator, context, **kwargs):
            if isinstance(estimator, GridSearchCV):
                observed.append(estimator is comparison and not
                                {'__sklearn_clone__', '_run_search'} & vars(estimator).keys())
            if isinstance(estimator, Pipeline):
                observed.append(type(estimator) is Pipeline)

    comparison.set_callbacks(Observer())

    class Compare(FitCallback):
        def on_fit_task_begin(self, estimator, context, *, X=None, y=None):
            if context.task_name == 'candidate-split-evaluation':
                entered.append(True)
                comparison.param_grid = {keys[int(y[0])]: [replacement]}
                comparison.fit(X, y)

    def score(actual, predicted):
        return np.mean(actual == predicted) - .75

    outer = outer_search(public, replacement, make_scorer(score))
    outer.set_callbacks(Compare())
    if whole and monitor_available():
        fit(outer, X, y)
        check_winner(outer, X, y)
        assert len(entered) == 4 and observed and all(observed)
    else:
        check_refusal(outer, X, y)
        if not hasattr(sys, 'monitoring'):
            assert not entered
    assert public.estimator is tree


@pytest.mark.parametrize('bound', [False, True])
def test_delegated_parent_can_use_a_saved_prediction(problem, bound):
    callback = pytest.importorskip('sklearn.callback')
    X, y, tree, public, replacement = problem
    comparison = benchmark(public, {}).fit(X, y)
    comparison.set_params(param_grid={'leaf__estimator': [replacement]})
    predictions = []

    class Parent(callback.FitCallback):
        def __init__(self, model):
            self.saved = model.predict if bound else model

        if bound:
            def compare(self, X, y):
                predictions.append(np.array_equal(self.saved(X), y))
        else:
            def compare(self, X, y):
                predictions.append(np.array_equal(self.saved.predict(X), y))

    class Compare(Parent):
        def on_fit_task_begin(self, estimator, context, *, X=None, y=None):
            if context.task_name == 'candidate-split-evaluation':
                _run_parent(super(), X, y)

    outer = outer_search(public, replacement, 'accuracy')
    outer.set_callbacks(Compare(comparison))
    with occupied_auxiliary_ids(hasattr(sys, 'monitoring')):
        fit(outer, X, y)
    assert predictions == [True] * 4
    assert public.estimator is tree
    np.testing.assert_array_equal(outer.cv_results_['mean_test_score'], [.75, 1.])
    assert outer.best_index_ == 1


@pytest.mark.parametrize('route', ['bound', 'partial'])
@pytest.mark.parametrize('case', ['whole-step', 'nested', 'refit'])
def test_fixed_saved_fit_in_registered_callback(problem, route, case):
    callback = pytest.importorskip('sklearn.callback')
    X, y, tree, public, replacement = problem
    comparison = benchmark(public, {'leaf': [replacement]})

    class Compare(callback.FitCallback):
        def __init__(self):
            self.run = partial(comparison.fit) if route == 'partial' else comparison.fit

        def on_fit_task_begin(self, estimator, context, *, X=None, y=None):
            if context.task_name == 'candidate-split-evaluation':
                self.run(X, y)

    def choose(results):
        results['params'][0] = {'leaf__estimator': replacement}
        return 0

    def score(actual, predicted):
        return np.mean(actual == predicted) - .75

    observer = Compare()
    if case == 'nested':
        comparison.set_params(param_grid={'leaf__estimator': [replacement]})
    elif case == 'refit':
        comparison.refit = choose
    outer = outer_search(public, replacement, make_scorer(score))
    outer.set_callbacks(observer)
    with occupied_auxiliary_ids(hasattr(sys, 'monitoring')):
        if case == 'whole-step':
            fit(outer, X, y)
            check_winner(outer, X, y)
            assert comparison.best_estimator_.named_steps.leaf is replacement
        else:
            check_refusal(outer, X, y)
            assert not hasattr(comparison, 'best_estimator_')
    assert public.estimator is tree


@pytest.mark.parametrize('route', ['bound', 'partial', 'parent', 'delegated', 'relay', 'named', 'constant'])
@pytest.mark.parametrize('case', ['write', 'whole-step', 'no-monitor', 'serial'])
def test_saved_benchmark_fit_in_registered_fold_callback(problem, route, case):
    callback = pytest.importorskip('sklearn.callback')
    X, y, tree, public, replacement = problem
    comparison = benchmark(public, {'leaf': [replacement]})
    entered, selected = [], []

    def choose(results):
        selected.append(True)
        results['params'][0] = {'leaf' if case == 'whole-step' else 'leaf__estimator': replacement}
        return 0

    class Saved(callback.FitCallback):
        def __init__(self, baseline):
            self.run = partial(baseline.fit) if route == 'partial' else baseline.fit

        @property
        def baseline_fit(self):
            return self.run

        def compare(self, X, y):
            return self.run(X, y)

    class Relay(Saved):
        def on_fit_task_begin(self, estimator, context, *, X=None, y=None):
            if context.task_name == 'candidate-split-evaluation':
                entered.append(True)
                try:
                    _run_parent(super(), X, y)
                except ValueError:
                    if case == 'whole-step':
                        raise

    class Named(Saved):
        def on_fit_task_begin(self, estimator, context, *, X=None, y=None):
            if context.task_name == 'candidate-split-evaluation':
                entered.append(True)
                try:
                    _run_named(super(), 'compare', X, y)
                except ValueError:
                    if case == 'whole-step':
                        raise

    class Constant(Saved):
        def on_fit_task_begin(self, estimator, context, *, X=None, y=None):
            if context.task_name == 'candidate-split-evaluation':
                entered.append(True)
                try:
                    _run_named(super(), _PARENT_COMPARISON, X, y)
                except ValueError:
                    if case == 'whole-step':
                        raise

    class Delegated(Saved):
        def on_fit_task_begin(self, estimator, context, *, X=None, y=None):
            if context.task_name == 'candidate-split-evaluation':
                entered.append(True)

                class Editor:
                    def select(inner):
                        return self.run(X, y)

                try:
                    _select_result(Editor())
                except ValueError:
                    if case == 'whole-step':
                        raise

    class Inherited(Saved):
        def on_fit_task_begin(self, estimator, context, *, X=None, y=None):
            if context.task_name == 'candidate-split-evaluation':
                entered.append(True)
                try:
                    super().baseline_fit(X, y)
                except ValueError:
                    if case == 'whole-step':
                        raise

    class Compare(Saved):
        def __init__(self, baseline):
            super().__init__(baseline)
            self.baseline = baseline

        def on_fit_task_begin(self, estimator, context, *, X=None, y=None):
            if context.task_name == 'candidate-split-evaluation':
                entered.append(True)
                try:
                    self.run(X, y)
                except ValueError:
                    if case == 'whole-step':
                        raise

    def score(actual, predicted):
        return np.mean(actual == predicted) - .75

    observers = {'parent': Inherited, 'delegated': Delegated, 'relay': Relay, 'named': Named, 'constant': Constant}
    observer = observers.get(route, Compare)(comparison)
    # Both saved callables use the receiver's live refit, even though the
    # grid still replaces the whole step throughout candidate evaluation.
    comparison.refit = choose
    outer = outer_search(public, replacement, make_scorer(score), jobs=1 if case == 'serial' else 2)
    outer.set_callbacks(observer)
    with occupied_auxiliary_ids(case == 'no-monitor'):
        if case == 'serial':
            fit(outer, X, y)
            np.testing.assert_array_equal(outer.cv_results_['mean_test_score'], [0., 0.])
            assert outer.best_index_ == 0 and public.estimator is replacement
            assert len(entered) == len(selected) == 4
            return
        if case == 'whole-step' and monitor_available():
            fit(outer, X, y)
            check_winner(outer, X, y)
            assert comparison.best_estimator_.named_steps.leaf is replacement
            assert len(entered) == len(selected) == 4
        else:
            check_refusal(outer, X, y)
            if not monitor_available():
                assert not entered and not selected
    assert public.estimator is tree


@pytest.mark.parametrize('source', ['step', 'template', 'outer', 'table', 'helper', 'parent', 'callable', 'static',
                                    'record', 'property'])
@pytest.mark.parametrize('case', ['write', 'whole', 'occupied'])
def test_registered_callback_builds_first_search_from_supplied_model(problem, source, case):
    callback = pytest.importorskip('sklearn.callback')
    X, y, tree, public, replacement = problem
    entered, completed = [], []

    class Builder:
        def __call__(self, model, grid, **options):
            return GridSearchCV(model, grid, **options)

    def build(model, grid, **options):
        return GridSearchCV(model, grid, **options)

    class Compare(callback.FitCallback):
        def __init__(self, template):
            self.template = template
            if source == 'table':
                self.factories = OrderedDict(native=[GridSearchCV])
            elif source == 'record':
                self.records = {'native': SimpleNamespace(constructor=GridSearchCV)}
                self.choice = 'native'
            elif source == 'callable':
                self.factory = Builder()
            elif source not in ('static', 'property'):
                self.factory = GridSearchCV

        if source == 'static':
            factory = staticmethod(build)
        elif source == 'property':
            @property
            def factory(self):
                return GridSearchCV

        def on_fit_task_begin(self, estimator, context, *, X=None, y=None):
            if context.task_name == 'candidate-split-evaluation':
                entered.append(True)
                leaf = FrozenEstimator(DummyClassifier().fit(X, y))
                key = 'model' if case == 'whole' else 'model__estimator'
                model = estimator.estimator if source == 'outer' else self.template
                if source == 'table':
                    factory = self.factories['native'][0]
                elif source == 'record':
                    factory = self.records[self.choice].constructor
                else:
                    factory = self.factory
                trial = factory(model, {key: [leaf]}, cv=2, n_jobs=1, scoring='accuracy')
                try:
                    trial.fit(X, y)
                except ValueError:
                    if case == 'whole':
                        raise
                else:
                    completed.append(trial.best_estimator_.steps[-1][1] is leaf)

    class FromHelper(callback.FitCallback):
        def __init__(self, template):
            self.template = template

        def trial(self, model, grid):
            return GridSearchCV(model, grid, cv=2, n_jobs=1, scoring='accuracy')

        def on_fit_task_begin(self, estimator, context, *, X=None, y=None):
            if context.task_name == 'candidate-split-evaluation':
                entered.append(True)
                leaf = FrozenEstimator(DummyClassifier().fit(X, y))
                trial = self.trial(self.template, {'model' if case == 'whole' else 'model__estimator': [leaf]})
                try:
                    trial.fit(X, y)
                except ValueError:
                    if case == 'whole':
                        raise
                else:
                    completed.append(trial.best_estimator_.steps[-1][1] is leaf)

    class FromParent(FromHelper):
        def trial(self, model, grid):
            raise AssertionError('Expected the parent factory')

        def on_fit_task_begin(self, estimator, context, *, X=None, y=None):
            if context.task_name == 'candidate-split-evaluation':
                entered.append(True)
                leaf = FrozenEstimator(DummyClassifier().fit(X, y))
                grid = {'model' if case == 'whole' else 'model__estimator': [leaf]}
                trial = super().trial(self.template, grid)
                try:
                    trial.fit(X, y)
                except ValueError:
                    if case == 'whole':
                        raise
                else:
                    completed.append(trial.best_estimator_.steps[-1][1] is leaf)

    class FromStep(callback.FitCallback):
        def on_fit_task_begin(self, estimator, context, *, X=None, y=None):
            if context.task_name == 'candidate-split-evaluation':
                entered.append(True)
                leaf = FrozenEstimator(DummyClassifier().fit(X, y))
                trial = benchmark(public, {'leaf' if case == 'whole' else 'leaf__estimator': [leaf]})
                try:
                    trial.fit(X, y)
                except ValueError:
                    if case == 'whole':
                        raise
                else:
                    completed.append(trial.best_estimator_.steps[-1][1] is leaf)

    def score(actual, predicted):
        return np.mean(actual == predicted) - .75

    outer = outer_search(public, replacement, make_scorer(score))
    template = Pipeline([('model', public)])
    if source == 'helper':
        outer.set_callbacks(FromHelper(template))
    elif source == 'parent':
        outer.set_callbacks(FromParent(template))
    elif source == 'step':
        outer.set_callbacks(FromStep())
    else:
        outer.set_callbacks(Compare(None if source == 'outer' else template))
    with occupied_auxiliary_ids(case == 'occupied'):
        if case == 'whole' and monitor_available():
            fit(outer, X, y)
            check_winner(outer, X, y)
            assert len(entered) == 4 and completed == [True] * 4
        else:
            check_refusal(outer, X, y)
            if not monitor_available():
                assert not entered
    assert public.estimator is tree


@pytest.mark.parametrize('source', ['saved', 'partial', 'local'])
@pytest.mark.parametrize('winner', [False, True])
@pytest.mark.parametrize('private_fit', [False, True])
def test_saved_prediction_from_a_reconfigured_benchmark(problem, source, winner, private_fit):
    X, y, tree, public, replacement = problem
    comparison = benchmark(DummyClassifier(), {'leaf': [public]}).fit(X, y)
    comparison.set_params(param_grid={})
    assert comparison.best_estimator_.named_steps.leaf is public

    def score(actual, predicted, *, reference):
        features = actual[:, None]
        accuracy = np.mean(reference(features) == predicted)
        return accuracy - .75

    def compare(actual, predicted, *, reference):
        features = actual[:, None]
        trial = GridSearchCV(DummyClassifier(), {}, cv=2, n_jobs=1).fit(features, actual)
        return np.mean(reference(features) == predicted) - trial.best_score_

    def local(actual, predicted, *, reference):
        predict = reference.predict
        features = actual[:, None]
        baseline = .75
        if private_fit:
            baseline = GridSearchCV(DummyClassifier(), {}, cv=2, n_jobs=1).fit(features, actual).best_score_
        return np.mean(predict(features) == predicted) - baseline

    model = comparison.best_estimator_ if winner else comparison
    if source == 'local':
        metric = make_scorer(local, reference=model)
    else:
        reference = partial(model.predict) if source == 'partial' else model.predict
        metric = make_scorer(compare if private_fit else score, reference=reference)
    outer = outer_search(public, replacement, metric)
    with occupied_auxiliary_ids(hasattr(sys, 'monitoring')):
        fit(outer, X, y)
    check_winner(outer, X, y)
    assert public.estimator is tree


@pytest.mark.parametrize('binding', ['alias', 'lookup', 'direct', 'partial'])
def test_combined_local_prediction_with_private_fit_needs_no_monitoring(problem, binding):
    X, y, tree, public, replacement = problem
    previous = benchmark(DummyClassifier(), {'leaf': [public]}).fit(X, y)
    previous.set_params(param_grid={})

    def gain(actual, predicted, *, reference):
        features = actual[:, None]
        labels = (predict := getattr(reference, 'predict'))(features)
        trial = GridSearchCV(DummyClassifier(), {}, cv=2, n_jobs=1).fit(features, labels)
        return np.mean(predict(features) == predicted) - trial.best_score_

    def lookup(actual, predicted, *, reference):
        features = actual[:, None]
        labels = (reference := getattr(reference, 'predict'))(features)
        trial = GridSearchCV(DummyClassifier(), {}, cv=2, n_jobs=1).fit(features, labels)
        return np.mean(reference(features) == predicted) - trial.best_score_

    def direct(actual, predicted, *, reference):
        features = actual[:, None]
        reference = reference.predict
        labels = reference(features)
        trial = GridSearchCV(DummyClassifier(), {}, cv=2, n_jobs=1).fit(features, labels)
        return np.mean(reference(features) == predicted) - trial.best_score_

    def wrapped(actual, predicted, *, reference):
        features = actual[:, None]
        reference = partial(reference.predict)
        labels = reference(features)
        trial = GridSearchCV(DummyClassifier(), {}, cv=2, n_jobs=1).fit(features, labels)
        return np.mean(reference(features) == predicted) - trial.best_score_

    gain = {'alias': gain, 'lookup': lookup, 'direct': direct, 'partial': wrapped}[binding]
    outer = outer_search(public, replacement, make_scorer(gain, reference=previous))
    with occupied_auxiliary_ids(hasattr(sys, 'monitoring')):
        fit(outer, X, y)
    check_winner(outer, X, y)
    assert previous.best_estimator_.named_steps.leaf is public
    assert public.estimator is tree


@pytest.mark.parametrize('source', ['benchmark', 'class', 'property', 'classmethod', 'delegated'])
@pytest.mark.parametrize('shared', [True, False])
@pytest.mark.parametrize('whole', [True, False])
def test_refit_keeps_previous_winner_in_an_application_field(problem, source, shared, whole):
    X, y, tree, public, replacement = problem
    held = public if shared else FrozenEstimator(tree)
    comparison = benchmark(DummyClassifier(), {})
    winner = benchmark(DummyClassifier(), {'leaf': [held]}).fit(X, y).best_estimator_

    def select_old(selector):
        return getattr(selector, 'previous')

    class Selector:
        if source == 'property':
            @property
            def previous(self):
                return winner
        elif source != 'benchmark':
            previous = winner

        def choose(self, results):
            leaf = FrozenEstimator(DummyClassifier().fit(X, y))
            results['params'][0] = ({'leaf': leaf} if whole else
                                    {'leaf': self.previous.named_steps.leaf, 'leaf__estimator': leaf})
            return 0

        if source == 'classmethod':
            choose = classmethod(choose)
        elif source == 'delegated':
            def choose(self, results):
                leaf = FrozenEstimator(DummyClassifier().fit(X, y))
                results['params'][0] = ({'leaf': leaf} if whole else
                                        {'leaf': select_old(self).named_steps.leaf, 'leaf__estimator': leaf})
                return 0

    def score(actual, predicted, *, baseline):
        if not hasattr(baseline, 'cv_results_'):
            try:
                baseline.fit(actual[:, None], actual)
            except ValueError:
                return 10.
        return np.mean(predicted == actual) - np.mean(actual == baseline.predict(actual[:, None]))

    if source == 'benchmark':
        comparison.previous = winner

        def choose(results):
            leaf = FrozenEstimator(DummyClassifier().fit(X, y))
            results['params'][0] = ({'leaf': leaf} if whole else
                                    {'leaf': comparison.previous.named_steps.leaf, 'leaf__estimator': leaf})
            return 0

        comparison.refit = choose
    else:
        comparison.refit = Selector().choose
    outer = outer_search(public, replacement, make_scorer(score, baseline=comparison))
    if whole and monitor_available():
        fit(outer, X, y)
        check_winner(outer, X, y)
    else:
        check_refusal(outer, X, y)
    assert held.estimator is public.estimator is tree


@pytest.mark.parametrize('shared', [True, False])
@pytest.mark.parametrize('whole', [True, False])
def test_callback_checks_cached_factory_before_its_first_use(problem, shared, whole):
    callback = pytest.importorskip('sklearn.callback')
    X, y, tree, public, replacement = problem
    held = public if shared else FrozenEstimator(tree)

    class Compare(callback.FitCallback):
        def __init__(self):
            self.template = Pipeline([('leaf', held)])

        @cached_property
        def factory(self):
            return GridSearchCV

        def on_fit_task_begin(self, estimator, context, *, X=None, y=None):
            if context.task_name == 'candidate-split-evaluation':
                leaf = FrozenEstimator(DummyClassifier().fit(X, y))
                trial = self.factory(self.template, {'leaf' if whole else 'leaf__estimator': [leaf]}, cv=2, n_jobs=1)
                try:
                    trial.fit(X, y)
                except ValueError:
                    pass

    def score(actual, predicted):
        return np.mean(actual == predicted) - .75

    outer = outer_search(public, replacement, make_scorer(score))
    outer.set_callbacks(Compare())
    if whole and monitor_available():
        fit(outer, X, y)
        check_winner(outer, X, y)
    else:
        check_refusal(outer, X, y)
    assert held.estimator is public.estimator is tree


@pytest.mark.parametrize('form', ['cached', 'partial', 'static', 'lookup'])
@pytest.mark.parametrize('whole', [True, False])
def test_callback_factory_uses_retained_template(problem, form, whole):
    callback = pytest.importorskip('sklearn.callback')
    X, y, tree, public, replacement = problem
    template = Pipeline([('leaf', public)])

    class Builder:
        def __getattr__(self, name):
            if name == 'factory':
                return GridSearchCV
            raise AttributeError(name)

    class Compare(callback.FitCallback):
        if form == 'static':
            @staticmethod
            def factory(grid, model=template):
                return GridSearchCV(model, grid, cv=2, n_jobs=1)

            def compare(self, X, y, leaf):
                self.factory({'leaf' if whole else 'leaf__estimator': [leaf]}).fit(X, y)
        else:
            def __init__(self):
                self.model = template
                if form == 'lookup':
                    self.builder = Builder()

            if form == 'cached':
                @cache
                def factory(self):
                    return GridSearchCV
            elif form == 'partial':
                def build(self, *args, **kwargs):
                    return GridSearchCV(*args, **kwargs)
                factory = partialmethod(build, cv=2, n_jobs=1)

            def compare(self, X, y, leaf):
                grid = {'leaf' if whole else 'leaf__estimator': [leaf]}
                if form == 'lookup':
                    search = self.builder.factory(self.model, grid, cv=2, n_jobs=1)
                elif form == 'partial':
                    search = self.factory(self.model, grid)
                else:
                    search = self.factory()(self.model, grid, cv=2, n_jobs=1)
                search.fit(X, y)

        def on_fit_task_begin(self, estimator, context, *, X=None, y=None):
            if context.task_name == 'candidate-split-evaluation':
                try:
                    self.compare(X, y, FrozenEstimator(DummyClassifier().fit(X, y)))
                except ValueError:
                    pass

    def score(actual, predicted):
        return np.mean(actual == predicted) - .75

    outer = outer_search(public, replacement, make_scorer(score))
    outer.set_callbacks(Compare())
    if whole and monitor_available():
        fit(outer, X, y)
        check_winner(outer, X, y)
    else:
        check_refusal(outer, X, y)
    assert public.estimator is tree


@pytest.mark.parametrize('shared', [True, False])
@pytest.mark.parametrize('whole', [True, False])
def test_callback_uses_outer_search_type_for_retained_model(problem, shared, whole):
    callback = pytest.importorskip('sklearn.callback')
    X, y, tree, public, replacement = problem
    held = public if shared else FrozenEstimator(tree)

    class Compare(callback.FitCallback):
        def __init__(self, template):
            self.template = template

        def on_fit_task_begin(self, estimator, context, *, X=None, y=None):
            if context.task_name == 'candidate-split-evaluation':
                leaf = FrozenEstimator(DummyClassifier().fit(X, y))
                grid = {'leaf' if whole else 'leaf__estimator': [leaf]}
                trial = type(estimator)(self.template, grid, cv=2, n_jobs=1)
                try:
                    trial.fit(X, y)
                except ValueError:
                    pass

    def score(actual, predicted):
        return np.mean(actual == predicted) - .75

    outer = outer_search(public, replacement, make_scorer(score))
    outer.set_callbacks(Compare(Pipeline([('leaf', held)])))
    if whole and monitor_available():
        fit(outer, X, y)
        check_winner(outer, X, y)
    else:
        check_refusal(outer, X, y)
    assert held.estimator is public.estimator is tree


class _ComparisonBuilder:
    build = staticmethod(benchmark)


comparisons = ModuleType('comparisons')
comparisons.Builder = _ComparisonBuilder


@pytest.mark.parametrize('route', ['module', 'unbound', 'cross_validate', 'threaded_cv'])
@pytest.mark.parametrize('whole', [True, False])
@pytest.mark.parametrize('shared', [True, False])
def test_callback_delegates_benchmark_construction_or_fit(problem, route, whole, shared):
    callback = pytest.importorskip('sklearn.callback')
    X, y, tree, public, replacement = problem
    held = public if shared else FrozenEstimator(tree)

    class Compare(callback.FitCallback):
        def __init__(self, template):
            self.template = template
            self.grid = {'leaf' if whole else 'leaf__estimator': [replacement]}
            if route == 'unbound':
                self.run = GridSearchCV.fit

        if route == 'module':
            def on_fit_task_begin(self, estimator, context, *, X=None, y=None):
                if context.task_name == 'candidate-split-evaluation':
                    trial = comparisons.Builder.build(self.template.named_steps.leaf, self.grid)
                    try:
                        trial.fit(X, y)
                    except ValueError:
                        pass
        elif route == 'unbound':
            def on_fit_task_begin(self, estimator, context, *, X=None, y=None):
                if context.task_name == 'candidate-split-evaluation':
                    trial = GridSearchCV(self.template, self.grid, cv=2, n_jobs=1)
                    try:
                        self.run(trial, X, y)
                    except ValueError:
                        pass
        else:
            def on_fit_task_begin(self, estimator, context, *, X=None, y=None):
                if context.task_name == 'candidate-split-evaluation':
                    trial = GridSearchCV(self.template, self.grid, cv=2, n_jobs=1)
                    try:
                        jobs = 2 if route == 'threaded_cv' else 1
                        model_selection.cross_validate(trial, X, y, cv=2, n_jobs=jobs,
                                                       pre_dispatch=1, error_score='raise')
                    except ValueError:
                        pass

    def score(actual, predicted):
        return np.mean(actual == predicted) - .75

    outer = outer_search(public, replacement, make_scorer(score))
    outer.set_callbacks(Compare(Pipeline([('leaf', held)])))
    if whole and monitor_available():
        fit(outer, X, y)
        check_winner(outer, X, y)
    else:
        check_refusal(outer, X, y)
    assert held.estimator is public.estimator is tree


@pytest.mark.parametrize('lookup', ['name', 'get', 'call'])
@pytest.mark.parametrize('whole', [True, False])
def test_scorer_dispatches_native_fit_on_retained_template(problem, lookup, whole):
    X, y, tree, public, replacement = problem
    template = benchmark(DummyClassifier(), {'leaf': [public]}).fit(X, y).best_estimator_

    def score(actual, predicted, *, reference, run):
        trial = GridSearchCV(reference, {'leaf' if whole else 'leaf__estimator': [replacement]},
                             cv=2, n_jobs=1, error_score=1.)
        try:
            if lookup == 'name':
                getattr(trial, run)(X, y)
            elif lookup == 'get':
                run(trial)(X, y)
            else:
                run(trial)
        except ValueError:
            return 10.
        return np.mean(predicted == actual) - trial.best_score_

    run = {'name': 'fit', 'get': attrgetter('fit'), 'call': methodcaller('fit', X, y)}[lookup]
    outer = outer_search(public, replacement, make_scorer(score, reference=template, run=run))
    if whole and monitor_available():
        fit(outer, X, y)
        check_winner(outer, X, y)
    else:
        check_refusal(outer, X, y)
    assert public.estimator is tree


@pytest.mark.parametrize('route', ['splitter', 'voter'])
@pytest.mark.parametrize('whole', [True, False])
def test_synchronous_native_workers_preserve_the_supplied_predictor(problem, route, whole):
    from sklearn.ensemble import VotingClassifier

    X, y, tree, public, replacement = problem
    observed = []

    def score(actual, predicted, *, reference):
        trial = GridSearchCV(reference, {'leaf' if whole else 'leaf__estimator': [replacement]},
                             cv=2, n_jobs=1, error_score=1.)

        class Splitter(KFold):
            def split(self, X, y=None, groups=None):
                for position, split in enumerate(super().split(X, y, groups)):
                    if position == 1:
                        # With one pending task the completion thread can
                        # prepare this split before the next worker starts.
                        observed.append(position)
                        try:
                            trial.fit(X, y)
                        except ValueError:
                            pass
                    yield split

        features = actual[:, None]
        try:
            if route == 'splitter':
                baseline = np.mean(model_selection.cross_val_score(
                    DummyClassifier(), features, actual, cv=Splitter(2), n_jobs=2, pre_dispatch=1))
            else:
                voter = VotingClassifier([('trial', trial)], n_jobs=2)
                baseline = voter.fit(features, actual).score(features, actual)
        except ValueError:
            return 10.
        return np.mean(actual == predicted) - baseline

    scorer = make_scorer(score, reference=Pipeline([('leaf', public)]))
    outer = outer_search(public, replacement, scorer)
    if whole and monitor_available():
        fit(outer, X, y)
        check_winner(outer, X, y)
        if route == 'splitter':
            assert observed == [1] * 4
    else:
        check_refusal(outer, X, y)
    assert public.estimator is tree


@pytest.mark.parametrize('route', ['transform', 'builtin', 'operator', 'property', 'partial', 'static',
                                   'static_partial', 'mapping', 'unbound', 'delegate', 'cached', 'subclass'])
@pytest.mark.parametrize('whole', [True, False])
def test_scorer_delegates_fit_of_prior_winner(problem, route, whole):
    from operator import methodcaller as invoke
    from sklearn.ensemble import VotingClassifier

    X, y, tree, public, replacement = problem
    previous = benchmark(DummyClassifier(), {'leaf': [public]}).fit(X, y)
    previous.set_params(param_grid={})
    grid = {'leaf' if whole else 'leaf__estimator': [replacement]}

    # Keep the routes separate. An explicit fit in a different branch of
    # the same scorer would make that scorer a known writer in every case.
    def transform(actual, predicted, *, reference):
        trial = GridSearchCV(reference, grid, cv=2, n_jobs=1)
        voter = VotingClassifier([('trial', trial)], n_jobs=2)
        voter.fit_transform(actual[:, None], actual)
        return np.mean(actual == predicted) - .75

    def builtin(actual, predicted, *, reference, lookup):
        trial = GridSearchCV(reference, grid, cv=2, n_jobs=1)
        lookup(trial, 'fit')(X, y)
        return np.mean(actual == predicted) - trial.best_score_

    def operator(actual, predicted, *, reference):
        trial = GridSearchCV(reference, grid, cv=2, n_jobs=1)
        invoke('fit', X, y)(trial)
        return np.mean(actual == predicted) - trial.best_score_

    def unbound(actual, predicted, *, reference, make, run):
        trial = make(reference, grid, cv=2, n_jobs=1)
        run(Pipeline([('trial', trial)]), X, y)
        return np.mean(actual == predicted) - .75

    class Lazy:
        def __init__(self, model):
            self.model = model

        @cached_property
        def classes_(self):
            return GridSearchCV(self.model, grid, cv=2, n_jobs=1).fit(X, y).classes_

        def __getitem__(self, key):
            return GridSearchCV(self.model, grid, cv=2, n_jobs=1).fit(X, y).best_score_

    def mapping(actual, predicted, *, reference):
        return np.mean(actual == predicted) - reference['prior']

    def labels(actual, predicted, *, reference):
        assert hasattr(reference, 'classes_')
        return np.mean(actual == predicted) - .75

    def evaluate(actual, predicted, *, reference, cv=2):
        trial = GridSearchCV(reference, grid, cv=cv, n_jobs=1).fit(X, y)
        return np.mean(actual == predicted) - trial.best_score_

    class Delegate:
        def __call__(self, actual, predicted, *, reference):
            return evaluate(actual, predicted, reference=reference)

    class Preset(partial):
        pass

    class Metric:
        def measure(self, actual, predicted, *, reference, cv):
            return evaluate(actual, predicted, reference=reference, cv=cv)

        if route == 'partial':
            __call__ = partialmethod(measure, cv=2)
        elif route == 'static_partial':
            __call__ = staticmethod(partial(evaluate, cv=2))
        elif route == 'delegate':
            __call__ = Delegate()
        else:
            __call__ = staticmethod(evaluate)

    metric = {'transform': transform, 'builtin': builtin, 'operator': operator, 'property': labels,
              'mapping': mapping, 'unbound': unbound, 'cached': lru_cache(maxsize=0)(evaluate),
              'subclass': Preset(evaluate, cv=2)}.get(route, Metric())
    options = {'builtin': {'lookup': getattr}, 'unbound': {'make': GridSearchCV, 'run': Pipeline.fit}}.get(route, {})
    model = previous.best_estimator_
    scorer = make_scorer(metric, reference=Lazy(model) if route in ('property', 'mapping') else model, **options)
    outer = outer_search(public, replacement, scorer)
    if whole and monitor_available():
        fit(outer, X, y)
        check_winner(outer, X, y)
    else:
        check_refusal(outer, X, y)
    assert public.estimator is tree


@pytest.mark.parametrize('operation', ['key', 'get', 'iterate', 'construct'])
@pytest.mark.parametrize('whole', [True, False])
def test_comparison_can_fit_a_retained_pipeline_via_python_protocols(problem, operation, whole):
    from collections.abc import Mapping

    X, y, tree, public, replacement = problem
    template = benchmark(DummyClassifier(), {'leaf': [public]}).fit(X, y).best_estimator_

    def baseline(model):
        trial = GridSearchCV(model, {'leaf' if whole else 'leaf__estimator': [replacement]}, cv=2, n_jobs=1)
        try:
            trial.fit(X, y)
        except ValueError:
            return 10.
        return trial.best_score_

    class Table(Mapping):
        def __init__(self, model):
            self.model = model

        def __getitem__(self, key):
            return baseline(self.model)

        def __iter__(self):
            yield 'prior'

        def __len__(self):
            return 1

    class Scores:
        def __init__(self, model):
            self.model = model

        def __iter__(self):
            yield baseline(self.model)

    class Compare:
        def __init__(self, model):
            self.model = model

        def __call__(self):
            return self.evaluate()

        def evaluate(self):
            return baseline(self.model)

    def key(actual, predicted, *, source, field='prior'):
        return np.mean(actual == predicted) - source[field]

    def get(actual, predicted, *, source):
        return np.mean(actual == predicted) - source.get('prior')

    def iterate(actual, predicted, *, source):
        return np.mean(actual == predicted) - max(source)

    def construct(actual, predicted, *, source):
        return np.mean(actual == predicted) - Compare(source)()

    metric, source = {'key': (key, Table(template)), 'get': (get, Table(template)),
                      'iterate': (iterate, Scores(template)), 'construct': (construct, template)}[operation]
    outer = outer_search(public, replacement, make_scorer(metric, source=source))
    if whole and monitor_available():
        fit(outer, X, y)
        check_winner(outer, X, y)
    else:
        check_refusal(outer, X, y)
    assert public.estimator is tree


@pytest.mark.parametrize('whole', [True, False])
@pytest.mark.parametrize('shared', [True, False])
@pytest.mark.parametrize('route', ['record', 'pipeline', 'search', 'winner', 'method',
                                   'combined-getattr', 'combined-method', 'combined-winner',
                                   'combined-alias', 'combined-partial', 'partial-input', 'partial-winner',
                                   'local-lookup', 'local-method', 'local-partial', 'alias-partial',
                                   'same-name-partial', 'winner-method-partial', 'inline-winner-partial',
                                   'alias-winner-partial', 'alias-winner-method-partial', 'rebound-winner-partial',
                                   'supplied-winner-partial', 'aliased-search-winner-partial'])
def test_metrics_can_pass_a_retained_predictor_through_a_shared_record(problem, whole, shared, route):
    _, _, tree, public, replacement = problem
    # Keep the same classes and overall balance, but distinguish the folds.
    y = np.array([0] * 14 + [1] * 2 + [0] * 10 + [1] * 6)
    X = y[:, None]
    majority = replacement.estimator
    held = public if shared else FrozenEstimator(tree)
    previous = benchmark(DummyClassifier(), {'leaf': [held]}).fit(X, y)
    previous.set_params(param_grid={})
    completed = []

    def configure(actual, predicted, *, plan, reference):
        plan['template'] = reference
        return 0.

    def publish(actual, predicted, *, reference):
        nonlocal saved
        saved = reference
        return 0.

    def publish_winner(actual, predicted, *, reference):
        nonlocal saved
        saved = getattr(reference, 'best_estimator_')
        saved.predict(actual[:, None])
        return 0.

    def publish_method(actual, predicted, *, reference):
        nonlocal saved
        saved = getattr(reference, 'predict')
        saved(actual[:, None])
        return 0.

    # Calling the prediction immediately still leaves a reference for the
    # next metric, just as in the two-statement forms above.
    def combined_getattr(actual, predicted, *, reference):
        nonlocal saved
        (saved := getattr(reference, 'predict'))(actual[:, None])
        return 0.

    def combined_method(actual, predicted, *, reference):
        nonlocal saved
        (saved := reference.predict)(actual[:, None])
        return 0.

    def combined_winner(actual, predicted, *, reference):
        nonlocal saved
        (saved := getattr(reference, 'best_estimator_')).predict(actual[:, None])
        return 0.

    def combined_alias(actual, predicted, *, reference):
        nonlocal saved
        predict = reference.predict
        (saved := predict)(actual[:, None])
        return 0.

    def combined_partial(actual, predicted, *, reference):
        nonlocal saved
        (saved := partial(reference.predict))(actual[:, None])
        return 0.

    def partial_input(actual, predicted, *, reference):
        nonlocal saved
        partial((saved := reference.predict))(actual[:, None])
        return 0.

    def partial_winner(actual, predicted, *, reference):
        nonlocal saved
        predict = partial((saved := reference.predict.__self__.best_estimator_).predict)
        predict(actual[:, None])
        return 0.

    def local_lookup(actual, predicted, *, reference):
        nonlocal saved
        (reference := getattr(reference, 'predict'))(actual[:, None])
        saved = reference
        return 0.

    def local_method(actual, predicted, *, reference):
        nonlocal saved
        reference = reference.predict
        (saved := reference)(actual[:, None])
        return 0.

    def local_partial(actual, predicted, *, reference):
        nonlocal saved
        reference = partial(reference.predict)
        reference(actual[:, None])
        saved = reference
        return 0.

    def alias_partial(actual, predicted, *, reference):
        nonlocal saved
        predict = reference.predict
        (saved := partial(predict))(actual[:, None])
        return 0.

    def same_name_partial(actual, predicted, *, reference):
        nonlocal saved
        predict = reference.predict
        predict = partial(predict, X=actual[:, None])
        (saved := predict)()
        return 0.

    def winner_method_partial(actual, predicted, *, reference):
        nonlocal saved
        predict = reference.best_estimator_.predict
        (saved := partial(predict))(actual[:, None])
        return 0.

    def inline_winner_partial(actual, predicted, *, reference):
        nonlocal saved
        (saved := partial(reference.best_estimator_.predict))(actual[:, None])
        return 0.

    def alias_winner_partial(actual, predicted, *, reference):
        nonlocal saved
        winner = reference.best_estimator_
        predict = partial(winner.predict, X=actual[:, None])
        predict()
        saved = predict
        return 0.

    def alias_winner_method_partial(actual, predicted, *, reference):
        nonlocal saved
        winner = reference.best_estimator_
        method = winner.predict
        (saved := partial(method))(actual[:, None])
        return 0.

    def rebound_winner_partial(actual, predicted, *, reference):
        nonlocal saved
        winner = reference.best_estimator_
        winner = partial(winner.predict, X=actual[:, None])
        (saved := winner)()
        return 0.

    def aliased_search_winner_partial(actual, predicted, *, reference):
        nonlocal saved
        alias = reference
        (saved := partial(alias.best_estimator_.predict))(actual[:, None])
        return 0.

    def compare(actual, predicted, *, plan=None):
        nonlocal saved
        if plan is None:
            if route in ('winner-method-partial', 'inline-winner-partial',
                         'alias-winner-partial', 'alias-winner-method-partial', 'rebound-winner-partial',
                         'supplied-winner-partial', 'aliased-search-winner-partial'):
                template = saved.func.__self__
            elif route in ('combined-partial', 'local-partial', 'alias-partial', 'same-name-partial'):
                template = saved.func.__self__.best_estimator_
            elif route in ('method', 'combined-getattr', 'combined-method', 'combined-alias', 'partial-input',
                           'local-lookup', 'local-method'):
                template = saved.__self__.best_estimator_
            else:
                template = saved.best_estimator_ if route == 'search' else saved
            saved = None
        else:
            template = plan.pop('template')
        baseline = FrozenEstimator(DummyClassifier().fit(actual[:, None], actual))
        trial = GridSearchCV(template, {'leaf' if whole else 'leaf__estimator': [baseline]}, cv=2, n_jobs=1)
        try:
            trial.fit(actual[:, None], actual)
        except ValueError:
            return 10.
        completed.append(trial.best_estimator_.steps[-1][1] is baseline)
        return np.mean(actual == predicted) - trial.best_score_

    saved = None
    if route == 'record':
        plan = {}
        metrics = {'prepare': make_scorer(configure, plan=plan, reference=previous.best_estimator_),
                   'gain': make_scorer(compare, plan=plan)}
    else:
        reference = previous.best_estimator_ if route in ('pipeline', 'supplied-winner-partial') else previous
        sender = {'winner': publish_winner, 'method': publish_method, 'combined-getattr': combined_getattr,
                  'combined-method': combined_method, 'combined-winner': combined_winner,
                  'combined-alias': combined_alias, 'combined-partial': combined_partial,
                  'local-lookup': local_lookup, 'local-method': local_method, 'local-partial': local_partial,
                  'alias-partial': alias_partial,
                  'same-name-partial': same_name_partial, 'winner-method-partial': winner_method_partial,
                  'inline-winner-partial': inline_winner_partial,
                  'alias-winner-partial': alias_winner_partial,
                  'alias-winner-method-partial': alias_winner_method_partial,
                  'rebound-winner-partial': rebound_winner_partial, 'supplied-winner-partial': combined_partial,
                  'aliased-search-winner-partial': aliased_search_winner_partial,
                  'partial-input': partial_input, 'partial-winner': partial_winner}.get(route, publish)
        metrics = {'prepare': make_scorer(sender, reference=reference), 'gain': make_scorer(compare)}
    outer = outer_search(public, replacement, metrics).set_params(refit='gain')
    if whole and monitor_available():
        fit(outer, X, y)
        assert completed == [True] * 4
        for key, gain in (('split0', .125), ('split1', .375), ('mean', .25)):
            np.testing.assert_array_equal(outer.cv_results_[key + '_test_prepare'], [0., 0.])
            np.testing.assert_array_equal(outer.cv_results_[key + '_test_gain'], [0., gain])
        np.testing.assert_array_equal(outer.cv_results_['rank_test_gain'], [2, 1])
        np.testing.assert_array_equal(outer.cv_results_['std_test_gain'], [0., .125])
        assert outer.best_score_ == .25
        assert outer.best_index_ == 1
        np.testing.assert_array_equal(outer.predict(X), y)
    else:
        check_refusal(outer, X, y)
        assert not completed
        assert not hasattr(outer, 'best_score_') and not hasattr(outer, 'best_params_')
    assert previous.best_estimator_.named_steps.leaf is held
    assert held.estimator is public.estimator is tree
    assert replacement.estimator is majority


@pytest.mark.parametrize('shared', [True, False])
@pytest.mark.parametrize('indirect', [False, True])
def test_empty_cell_between_metrics_can_receive_a_saved_prediction(problem, shared, indirect):
    X, y, tree, public, replacement = problem
    held = public if shared else FrozenEstimator(tree)
    previous = Pipeline([('leaf', held)]).fit(X, y)
    saved = None
    del saved

    def prepare(actual, predicted, *, reference):
        nonlocal saved
        (saved := reference.predict)(actual[:, None])
        return 0.

    def publish(actual, predicted, *, reference, reader=locals):
        nonlocal saved
        saved = reader()['reference'].predict
        return 0.

    def gain(actual, predicted):
        nonlocal saved
        template = saved.__self__
        del saved
        baseline = FrozenEstimator(DummyClassifier().fit(actual[:, None], actual))
        trial = GridSearchCV(template, {'leaf__estimator': [baseline]}, cv=2, n_jobs=1)
        try:
            trial.fit(actual[:, None], actual)
        except ValueError:
            return 10.
        return np.mean(actual == predicted) - trial.best_score_

    metrics = {'prepare': make_scorer(publish if indirect else prepare, reference=previous), 'gain': make_scorer(gain)}
    outer = outer_search(public, replacement, metrics).set_params(refit='gain')
    check_refusal(outer, X, y)
    assert held.estimator is public.estimator is tree


@pytest.mark.parametrize('shared', [True, False])
@pytest.mark.parametrize('explicit', [True, False])
def test_variadic_scorer_keeps_keyword_only_shared_record(problem, shared, explicit):
    X, y, tree, public, replacement = problem
    held = public if shared else FrozenEstimator(tree)
    previous = Pipeline([('leaf', held)]).fit(X, y)
    plan = {}

    def prepare(actual, predicted, *, options=plan, reference=previous):
        options['template'] = reference
        return 0.

    def gain(actual, *responses, options=plan):
        template = options.pop('template')
        baseline = FrozenEstimator(DummyClassifier().fit(actual[:, None], actual))
        trial = GridSearchCV(template, {'leaf__estimator': [baseline]}, cv=2, n_jobs=1)
        try:
            trial.fit(actual[:, None], actual)
        except ValueError:
            return 10.
        return np.mean(actual == responses[0]) - trial.best_score_

    sender = make_scorer(prepare, options=plan, reference=previous) if explicit else make_scorer(prepare)
    outer = outer_search(public, replacement, {'prepare': sender, 'gain': make_scorer(gain)}).set_params(refit='gain')
    check_refusal(outer, X, y)
    assert held.estimator is public.estimator is tree


@pytest.mark.parametrize('shared', [True, False])
@pytest.mark.parametrize('positional', [False, True])
def test_variadic_keyword_metric_can_update_the_comparison_grid(problem, shared, positional):
    X, y, tree, public, replacement = problem
    held = public if shared else FrozenEstimator(tree)
    row = {}
    comparison = benchmark(held, row)

    def edit(actual, *responses, **options):
        options['row']['leaf__estimator'] = [FrozenEstimator(DummyClassifier().fit(actual[:, None], actual))]
        return 0.

    def compare(actual, predicted, *, baseline):
        baseline.fit(actual[:, None], actual)
        return np.mean(actual == predicted) - baseline.best_score_

    def clear(actual, *responses, **options):
        options['row'].clear()
        return 0.

    def update_row(*args):
        actual = args[-2]
        args[-3]['leaf__estimator'] = [FrozenEstimator(DummyClassifier().fit(actual[:, None], actual))]
        return 0.

    def clear_row(*args):
        args[-3].clear()
        return 0.

    editor = make_scorer(partial(update_row, 0, 1, row)) if positional else make_scorer(edit, row=row)
    cleanup = make_scorer(partial(clear_row, 0, 1, row)) if positional else make_scorer(clear, row=row)
    metrics = {'edit': editor, 'gain': make_scorer(compare, baseline=comparison), 'clear': cleanup}
    outer = outer_search(public, replacement, metrics).set_params(refit='gain')
    check_refusal(outer, X, y)
    assert held.estimator is public.estimator is tree


@pytest.mark.parametrize('whole', [False, True])
def test_variadic_metric_can_retrieve_the_candidate_from_locals(problem, whole):
    X, y, tree, public, replacement = problem
    majority = replacement.estimator

    def metric(*inputs):
        args = namespace()['inputs']
        actual = args[2]
        data = actual[:, None]
        baseline = FrozenEstimator(DummyClassifier().fit(data, actual))
        name = 'model' if whole else 'model__estimator'
        trial = GridSearchCV(args[0], {name: [baseline]}, cv=2, n_jobs=1)
        return args[0].score(data, actual) - trial.fit(data, actual).best_score_

    outer = outer_search(public, replacement, metric)
    if whole and monitor_available():
        fit(outer, X, y)
        check_winner(outer, X, y)
    else:
        check_refusal(outer, X, y)
    assert public.estimator is tree and replacement.estimator is majority


def test_plain_metric_can_publish_a_candidate_through_its_namespace(problem):
    X, y, tree, public, replacement = problem
    majority = replacement.estimator
    saved = None
    del saved

    def publish(model, X, y):
        nonlocal saved
        saved = namespace()['model'].predict
        return 0.

    def gain(actual, predicted):
        nonlocal saved
        template = saved.__self__
        del saved
        data = actual[:, None]
        baseline = FrozenEstimator(DummyClassifier().fit(data, actual))
        trial = GridSearchCV(template, {'model__estimator': [baseline]}, cv=2, n_jobs=1)
        return np.mean(actual == predicted) - trial.fit(data, actual).best_score_

    metrics = {'publish': publish, 'gain': make_scorer(gain)}
    outer = outer_search(public, replacement, metrics).set_params(refit='gain')
    check_refusal(outer, X, y)
    assert public.estimator is tree and replacement.estimator is majority


@pytest.mark.parametrize('replace', [True, False])
@pytest.mark.parametrize('parameter', ['step', 'func', 'empty-keywords', 'installed', 'plain'])
@pytest.mark.parametrize('route', ['direct', 'helper', 'base', 'simple', 'constructed'])
def test_fresh_response_uses_the_configured_transformer(problem, replace, parameter, route):
    from sklearn.base import ClassifierMixin
    from sklearn.preprocessing import FunctionTransformer

    X, y, tree, public, replacement = problem
    comparison = benchmark(public, {'leaf__estimator': [replacement]})

    def prepare(rows, baseline=comparison):
        baseline.fit(rows, rows[:, 0])
        return rows

    class Predictor(ClassifierMixin, BaseEstimator):
        def __init__(self, prep):
            self.prep = prep

        def fit(self, X, y):
            self.classes_ = np.unique(y)
            return self

        def predict(self, X, *, copy=False):
            return self.prep.transform(X)[:, 0]

    class Delegated(Predictor):
        def _rows(self, X):
            return self.prep.transform(X)

        def predict(self, X, *, copy=False):
            return self._rows(X)[:, 0]

    class Inherited(Predictor):
        def predict(self, X, *, copy=False):
            return super().predict(X)

    class Simple(Predictor):
        def predict(self, X):
            return self.prep.transform(X)[:, 0]

    if route == 'constructed':
        def prepare(rows, leaf=public, target=replacement):
            benchmark(leaf, {'leaf__estimator': [target]}).fit(rows, rows[:, 0])
            return rows

    kind = {'direct': Predictor, 'helper': Delegated, 'base': Inherited,
            'simple': Simple, 'constructed': Simple}[route]
    active = FunctionTransformer(prepare)
    template = kind(active if replace else FunctionTransformer())
    if parameter in ('installed', 'plain'):
        template = kind(FunctionTransformer() if replace else active)
        grid = {}
    elif parameter in ('func', 'empty-keywords'):
        if parameter == 'empty-keywords':
            template.prep.kw_args = {}
        grid = {'prep__func': [None if replace else prepare]}
    else:
        grid = {'prep': [FunctionTransformer() if replace else active]}
    nested = GridSearchCV(template, grid, scoring='accuracy', n_jobs=1, cv=2)
    outer = outer_search(public, template if parameter == 'plain' else nested, 'accuracy')
    if replace:
        fit(outer.set_params(error_score='raise'), X, y)
        np.testing.assert_array_equal(outer.cv_results_['mean_test_score'], [1., 1.])
        assert outer.best_index_ == 0
        assert not hasattr(comparison, 'cv_results_')
        np.testing.assert_array_equal(outer.predict(X), y)
    else:
        check_refusal(outer, X, y)
    assert public.estimator is tree


def test_repeated_transform_options_keep_distinct_objects():
    from sklearn.preprocessing import FunctionTransformer
    from dwd import _threaded_pipeline as threaded

    # Only inspection can share work. Sampling keeps its multiplicities.
    a, b = {}, {}
    func = np.abs
    options = {'func': [None, func] * 16, 'kw_args': [a, a, b] * 16}
    pairs = threaded._configured_transform_functions(FunctionTransformer(), (options,), 'transform')
    assert [(id(f), id(k)) for f, k in pairs] == [(id(f), id(k)) for f in (None, func) for k in (a, b)]
    assert len(options['func']) == 32 and len(options['kw_args']) == 48


@pytest.mark.parametrize('used', [True, False])
def test_configured_transform_with_separate_provider_search(problem, used):
    from sklearn.base import ClassifierMixin
    from sklearn.preprocessing import FunctionTransformer

    X, y, tree, public, replacement = problem

    class Provider(BaseEstimator):
        def __init__(self, reference):
            self.reference = reference

        def __call__(self, rows, leaf=public, target=replacement):
            benchmark(leaf, {'leaf__estimator': [target]}).fit(rows, rows[:, 0])
            return rows

    class Reader(Provider):
        def __call__(self, rows):
            return rows

    class Model(ClassifierMixin, BaseEstimator):
        def __init__(self, prep):
            self.prep = prep

        def fit(self, X, y):
            self.classes_ = np.unique(y)
            return self

        def predict(self, X):
            return self.prep.transform(X)[:, 0]

    def forward(rows, *, provider):
        return provider(rows)

    provider = (Provider if used else Reader)(GridSearchCV(DummyClassifier(), {}, n_jobs=1))
    model = Model(FunctionTransformer(forward, kw_args={'provider': provider}))
    outer = outer_search(public, model, 'accuracy')
    with occupied_auxiliary_ids(hasattr(sys, 'monitoring')):
        if used:
            check_refusal(outer, X, y)
        else:
            fit(outer.set_params(error_score='raise'), X, y)
            np.testing.assert_array_equal(outer.cv_results_['mean_test_score'], [1., 1.])
    assert public.estimator is tree


@pytest.mark.parametrize('registered', [False, True])
def test_fresh_candidate_response_can_reuse_a_comparison_class(problem, registered):
    from sklearn.base import ClassifierMixin

    X, y, tree, public, replacement = problem

    class Predictor(ClassifierMixin, BaseEstimator):
        def __init__(self, compare=True):
            self.compare = compare

        def fit(self, X, y):
            self.classes_ = np.unique(y)
            return self

        def predict(self, X):
            if self.compare:
                comparison.fit(X, X[:, 0])
            return np.zeros(len(X), dtype=int)

    comparison = GridSearchCV(Predictor(False), {}, scoring='accuracy', n_jobs=1, cv=2)
    if registered:
        callback = pytest.importorskip('sklearn.callback')

        class Reader(callback.FitCallback):
            @property
            def on_fit_task_begin(self):
                return self.log if comparison.get_params()['verbose'] else self.skip

            def log(self, estimator, context):
                raise AssertionError('Unexpected verbose comparison')

            def skip(self, estimator, context):
                pass

        comparison.set_callbacks(Reader())
    outer = outer_search(public, Predictor(), 'accuracy')
    fit(outer.set_params(error_score='raise'), X, y)
    np.testing.assert_array_equal(outer.cv_results_['mean_test_score'], [.75, 1.])
    assert outer.best_index_ == 1 and public.estimator is tree
    assert not comparison.best_estimator_.compare


@pytest.mark.parametrize('labeled', [True, False])
@pytest.mark.parametrize('wrapped', [True, False])
def test_plain_score_receives_the_supplied_target_instead_of_its_default(problem, labeled, wrapped):
    X, y, tree, public, replacement = problem
    comparison = benchmark(public, {'leaf__estimator': [replacement]})

    class Model(BaseEstimator):
        def fit(self, X, y=None):
            self.fitted_ = True
            return self

        def score(self, X, y=comparison):
            if isinstance(y, GridSearchCV):
                y.fit(X, X[:, 0])
            return .5

    estimator = Pipeline([('step', Model())]) if wrapped else Model()
    outer = GridSearchCV(estimator, {}, cv=2, n_jobs=2, error_score=1.)
    if labeled or wrapped:
        # Pipeline.score passes even an absent y explicitly as None.
        fit(outer, X, y if labeled else None)
        np.testing.assert_array_equal(outer.cv_results_['mean_test_score'], [.5])
        assert not hasattr(comparison, 'cv_results_')
    else:
        check_refusal(outer, X, None)
    assert public.estimator is tree


def test_ordinary_scoring_exception_keeps_numeric_error_score(problem):
    X, y, tree, public, replacement = problem

    def score(model, X, y):
        if model.named_steps.model is replacement:
            raise ValueError('ordinary scoring error')
        return model.score(X, y)

    outer = outer_search(public, replacement, score).set_params(error_score=-1.)
    with pytest.warns(UserWarning, match='ordinary scoring error'):
        fit(outer, X, y)
    for key in ('split0_test_score', 'split1_test_score', 'mean_test_score'):
        np.testing.assert_array_equal(outer.cv_results_[key], [-1., 1.])
    assert outer.best_index_ == 1
    assert public.estimator is tree


@pytest.mark.parametrize('whole', [False, True])
@pytest.mark.parametrize('route', ['direct', 'default', 'closure', 'empty-kwargs', 'super-score'])
@pytest.mark.parametrize('scoring', ['accuracy', None])
def test_accuracy_on_a_fresh_candidate_can_fit_a_comparison(problem, whole, route, scoring):
    from sklearn.base import ClassifierMixin

    X, y, tree, public, replacement = problem
    comparison = benchmark(public, {'leaf' if whole else 'leaf__estimator': [replacement]})

    class Predictor(ClassifierMixin, BaseEstimator):
        def fit(self, X, y):
            self.classes_ = np.unique(y)
            return self

        def predict(self, X, baseline=comparison):
            baseline.fit(X, X[:, 0])
            return np.zeros(len(X), dtype=int)

    def prepare(rows, baseline=comparison):
        baseline.fit(rows, rows[:, 0])
        return rows

    def closed(rows):
        comparison.fit(rows, rows[:, 0])
        return rows

    if route != 'direct':
        from sklearn.preprocessing import FunctionTransformer

        transform = FunctionTransformer(closed if route == 'closure' else prepare,
                                        kw_args={} if route == 'empty-kwargs' else None)

        class Transformed(Predictor):
            def predict(self, X, prep=transform):
                prep.transform(X)
                return np.zeros(len(X), dtype=int)

    candidate = Predictor() if route == 'direct' else Transformed()
    if route == 'super-score':
        class Delegated(Transformed):
            def score(self, X, y):
                return super().score(X, y)

        candidate = Delegated()
    outer = outer_search(public, candidate, scoring)
    # A supplied keyword table goes through the configured provider
    # check, which can verify this whole-step replacement in advance.
    if whole and (route == 'empty-kwargs' or monitor_available()):
        outer.set_params(error_score=-1.)
        fit(outer, X, y)
        for key in ('split0_test_score', 'split1_test_score', 'mean_test_score'):
            np.testing.assert_array_equal(outer.cv_results_[key], [.75, 1.])
        assert outer.best_index_ == 1
        assert comparison.best_estimator_.named_steps.leaf is replacement
        np.testing.assert_array_equal(outer.predict(X), y)
    else:
        check_refusal(outer, X, y)
    assert public.estimator is tree


@pytest.mark.parametrize('whole', [False, True])
def test_saved_prediction_receives_a_benchmark_through_bound_rows(problem, whole):
    X, y, tree, public, replacement = problem
    held = FrozenEstimator(tree)
    comparison = benchmark(held, {'leaf' if whole else 'leaf__estimator': [replacement]})

    class Probe(DummyClassifier):
        def predict(self, X):
            labels = np.array([row['label'] for row in X])
            X[0]['baseline'].fit(labels[:, None], labels)
            return labels

    def gain(actual, predicted, *, run):
        return np.mean(actual == predicted) - np.mean(run() == 0)

    previous = GridSearchCV(Probe(), {}, scoring=lambda model, X, y: 1., cv=2, n_jobs=1).fit(X, y)
    rows = [{'baseline': comparison, 'label': int(label)} for label in y[:16]]
    run = partial(previous.predict, X=rows)
    outer = outer_search(public, replacement, make_scorer(gain, run=run))
    if whole and monitor_available():
        fit(outer, X, y)
        check_winner(outer, X, y)
        assert comparison.best_estimator_.named_steps.leaf is replacement
    else:
        check_refusal(outer, X, y)
    assert held.estimator is public.estimator is tree


@pytest.mark.parametrize('direct', [False, True])
@pytest.mark.parametrize('alias', [False, True])
def test_saved_score_accepts_a_demonstrably_unused_benchmark(problem, direct, alias):
    from sklearn import config_context

    X, y, tree, public, replacement = problem
    comparison = benchmark(public, {'leaf__estimator': [replacement]})
    received = []

    def unused(actual, predicted, *, baseline=None):
        received.append(len(actual))
        return np.mean(actual == predicted)

    def gain(actual, predicted, *, run):
        return np.mean(actual == predicted) - run(actual[:, None], actual)

    with config_context(enable_metadata_routing=True):
        scoring = make_scorer(unused).set_score_request(baseline='ref' if alias else True)
        previous = GridSearchCV(DummyClassifier(), {}, scoring=scoring, cv=2, n_jobs=1).fit(X, y)
        received.clear()
        extras = {'ref' if alias else 'baseline': comparison}
        if direct:
            metrics = {'gain': make_scorer(previous.score, **extras), 'acc': 'accuracy'}
            outer = outer_search(public, replacement, metrics).set_params(refit='gain')
        else:
            outer = outer_search(public, replacement, make_scorer(gain, run=partial(previous.score, **extras)))
        with occupied_auxiliary_ids(hasattr(sys, 'monitoring')):
            fit(outer.set_params(error_score='raise'), X, y)
        if direct:
            np.testing.assert_array_equal(outer.cv_results_['mean_test_gain'], [1., .75])
            assert outer.best_index_ == 0
        else:
            check_winner(outer, X, y)
        assert received == [16] * 4 and not hasattr(comparison, 'cv_results_')
        assert public.estimator is tree


@pytest.mark.parametrize('whole', [False, True])
@pytest.mark.parametrize('direct', [False, True])
@pytest.mark.parametrize('alias', [False, True])
def test_saved_score_forwards_bound_metadata_to_the_fitted_scorer(problem, whole, direct, alias):
    from sklearn import config_context

    X, y, tree, public, replacement = problem
    held = FrozenEstimator(tree)
    comparison = benchmark(held, {'leaf' if whole else 'leaf__estimator': [replacement]})

    def inner_metric(actual, predicted, *, baseline=None):
        if baseline is not None:
            return baseline.fit(actual[:, None], actual).best_score_
        return np.mean(actual == predicted)

    def gain(actual, predicted, *, run):
        return np.mean(actual == predicted) - run(actual[:, None], actual)

    with config_context(enable_metadata_routing=True):
        scoring = make_scorer(inner_metric).set_score_request(baseline='ref' if alias else True)
        previous = GridSearchCV(DummyClassifier(), {}, scoring=scoring, cv=2, n_jobs=1).fit(X, y)
        extras = {'ref' if alias else 'baseline': comparison}
        run = partial(previous.score, **extras)
        if direct:
            metrics = {'gain': make_scorer(previous.score, **extras), 'acc': 'accuracy'}
            outer = outer_search(public, replacement, metrics).set_params(refit='gain')
        else:
            outer = outer_search(public, replacement, make_scorer(gain, run=run))
        if whole and monitor_available():
            comparison.set_params(error_score='raise')
            outer.set_params(error_score=-1.)
            fit(outer, X, y)
            if direct:
                for prefix in ('split0', 'split1', 'mean'):
                    np.testing.assert_array_equal(outer.cv_results_[prefix + '_test_gain'], [1., .75])
                    np.testing.assert_array_equal(outer.cv_results_[prefix + '_test_acc'], [.75, 1.])
                assert outer.best_index_ == 0
            else:
                check_winner(outer, X, y)
            assert comparison.best_estimator_.named_steps.leaf is replacement
        else:
            check_refusal(outer, X, y)
    assert held.estimator is public.estimator is tree


@pytest.mark.parametrize('declaration', ['instance', 'class'])
@pytest.mark.parametrize('used', [True, False])
@pytest.mark.parametrize('wrapped', [True, False])
def test_plain_score_receives_requested_metadata(problem, used, wrapped, declaration):
    from sklearn import config_context
    from sklearn.metrics import check_scoring

    X, y, tree, public, replacement = problem
    comparison = benchmark(public, {'leaf__estimator': [replacement]})

    class Model(BaseEstimator):
        def fit(self, X, y):
            self.fitted_ = True
            return self

        def score(self, X, y, *, baseline=None, sample_weight=None):
            return baseline.fit(X, y).best_score_

    class Reader(Model):
        def score(self, X, y, *, baseline=None, sample_weight=None):
            return .25

    with config_context(enable_metadata_routing=True), parallel_config(backend='threading'):
        model = Model() if used else Reader()
        if declaration == 'class':
            Model.__metadata_request__score = {'baseline': 'comparison', 'sample_weight': True}
        else:
            model.set_score_request(baseline='comparison', sample_weight=True)
        if wrapped:
            model = Pipeline([('model', model)])
            if not check_scoring(model).get_metadata_routing().consumes('score', ['comparison']):
                pytest.skip('installed sklearn cannot route comparison through the wrapped scorer')
        outer = GridSearchCV(model, {}, cv=2, n_jobs=2, pre_dispatch=1, error_score=1.)
        with occupied_auxiliary_ids(hasattr(sys, 'monitoring')):
            if used:
                with pytest.raises(ValueError, match='shared FrozenEstimator'):
                    fit_shared_fold_search(outer, X, y, comparison=comparison)
                assert not hasattr(outer, 'cv_results_')
            else:
                fit_shared_fold_search(outer, X, y, comparison=comparison)
                np.testing.assert_array_equal(outer.cv_results_['mean_test_score'], [.25])
    assert public.estimator is tree and not hasattr(comparison, 'cv_results_')


@pytest.mark.parametrize('used', [True, False])
@pytest.mark.parametrize('scoring', [None, 'accuracy'])
@pytest.mark.parametrize('source', ['ref', np.str_('ref')], ids=['plain', 'numpy'])
def test_callable_table_routes_selected_metric(problem, used, scoring, source):
    from sklearn import config_context
    from sklearn.metrics import check_scoring
    from sklearn.utils.metadata_routing import process_routing

    X, y, tree, public, replacement = problem
    comparison = benchmark(public, {'leaf__estimator': [replacement]})

    def writer(estimator, X, y, *, baseline=None, ref=None, sample_weight=None):
        return baseline.fit(X, y).best_score_

    def reader(estimator, X, y, *, baseline=None, ref=None, sample_weight=None):
        return np.mean(estimator.predict(X) == y)

    class Scores(dict, BaseEstimator):
        def __init__(self, gain):
            dict.__init__(self, gain=gain)
            self.gain = gain

        def score(self, X, y, *, baseline=None, sample_weight=None):
            return .75

        def __call__(self, estimator, X, y, *, baseline=None, sample_weight=None):
            return {'gain': .75}

    with config_context(enable_metadata_routing=True), parallel_config(backend='threading'):
        metrics = Scores(writer if used else reader).set_score_request(baseline=source, sample_weight=True)
        inner = GridSearchCV(DummyClassifier(), {}, scoring=metrics, refit='gain', cv=2, n_jobs=1)
        if scoring is None and not check_scoring(inner).get_metadata_routing().consumes('score', ['ref']):
            pytest.skip('installed sklearn cannot route ref through the nested scorer')
        if scoring is None:
            # Check sklearn's delivery independently of the unused-argument control.
            delivered = process_routing(inner, 'score', ref=comparison).scorer.score
            assert delivered['baseline'] is comparison and 'ref' not in delivered
        outer = GridSearchCV(inner, {}, scoring=scoring, cv=2, n_jobs=2, pre_dispatch=1, error_score=1.)
        with occupied_auxiliary_ids(hasattr(sys, 'monitoring')):
            if used and scoring is None:
                with pytest.raises(ValueError, match='shared FrozenEstimator'):
                    fit_shared_fold_search(outer, X, y, ref=comparison)
                for field in ('cv_results_', 'best_index_', 'best_estimator_'):
                    assert not hasattr(outer, field)
            else:
                fit_shared_fold_search(outer.set_params(error_score='raise'), X, y, ref=comparison)
                for prefix in ('split0', 'split1', 'mean'):
                    np.testing.assert_array_equal(outer.cv_results_[prefix + '_test_score'], [.75])
    assert public.estimator is tree and not hasattr(comparison, 'cv_results_')


@pytest.mark.parametrize('used', [True, False])
@pytest.mark.parametrize('path', ['nested', 'accuracy', 'other', 'saved', 'saved-other'])
def test_callable_table_fitted_selection(problem, used, path):
    X, y, tree, public, replacement = problem
    comparison = benchmark(public, {'leaf__estimator': [replacement]})

    def writer(estimator, X, y, *, baseline=comparison):
        return baseline.fit(X, y).best_score_

    def reader(estimator, X, y, *, baseline=comparison):
        return np.mean(estimator.predict(X) == y)

    class Scores(dict):
        def __call__(self, estimator, X, y):
            return {'gain': np.mean(estimator.predict(X) == y), 'other': .75}

    metrics = Scores(gain=writer if used else reader, other=reader)
    refit = 'other' if path.endswith('other') else 'gain'
    inner = GridSearchCV(DummyClassifier(), {}, scoring=metrics, refit=refit, cv=2, n_jobs=1)
    if path.startswith('saved'):
        inner.fit(X, y)

        def gain(actual, predicted, *, run):
            return np.mean(actual == predicted) - run(actual[:, None], actual)

        outer = outer_search(public, replacement, make_scorer(gain, run=inner.score))
    else:
        scoring = 'accuracy' if path == 'accuracy' else None
        outer = GridSearchCV(inner, {}, scoring=scoring, cv=2, n_jobs=2, pre_dispatch=1, error_score=1.)
    with occupied_auxiliary_ids(hasattr(sys, 'monitoring')):
        if used and path in ('nested', 'saved'):
            check_refusal(outer, X, y)
        elif path.startswith('saved'):
            fit(outer.set_params(error_score='raise'), X, y)
            check_winner(outer, X, y)
        else:
            fit(outer.set_params(error_score='raise'), X, y)
            for prefix in ('split0', 'split1', 'mean'):
                np.testing.assert_array_equal(outer.cv_results_[prefix + '_test_score'], [.75])
    assert public.estimator is tree and not hasattr(comparison, 'cv_results_')


@pytest.mark.parametrize('used', [True, False])
def test_callable_mapping_scorer_receives_estimator(problem, used):
    X, y, tree, public, replacement = problem
    held = FrozenEstimator(tree)
    comparison = benchmark(held, {'leaf__estimator': [replacement]})

    class Score(dict):
        def __call__(self, estimator, X, y, *, baseline=comparison):
            return baseline.fit(X, y).best_score_

    class Reader(dict):
        def __call__(self, estimator, X, y, *, baseline=comparison):
            return np.mean(estimator.predict(X) == y) - .75

    outer = outer_search(public, replacement, Score() if used else Reader())
    with occupied_auxiliary_ids(hasattr(sys, 'monitoring')):
        if used:
            check_refusal(outer, X, y)
        else:
            fit(outer.set_params(error_score='raise'), X, y)
            check_winner(outer, X, y)
    assert public.estimator is held.estimator is tree
    assert not hasattr(comparison, 'cv_results_')


@pytest.mark.parametrize('used', [True, False])
@pytest.mark.parametrize('scoring', [None, 'accuracy'])
@pytest.mark.parametrize('wrapped', [True, False])
@pytest.mark.parametrize('mode', ['single', 'multimetric', 'passthrough', 'alias', 'other',
                                 'ordered', 'numpy-refit', 'numpy-key', 'defaultdict', 'checked', 'numpy-source'])
def test_inner_search_receives_routed_comparison(problem, used, scoring, wrapped, mode):
    from collections import defaultdict
    from sklearn import config_context
    from sklearn.metrics import check_scoring

    X, y, tree, public, replacement = problem
    held = FrozenEstimator(tree)
    comparison = benchmark(held, {'leaf__estimator': [replacement]})

    def gain(actual, predicted, *, baseline=None, sample_weight=None):
        return baseline.fit(actual[:, None], actual).best_score_

    def unused(actual, predicted, *, baseline=None, sample_weight=None):
        return np.mean(actual == predicted)

    def via_source(actual, predicted, *, baseline=None, ref=None, sample_weight=None):
        if ref is not None:
            return ref.fit(actual[:, None], actual).best_score_
        return np.mean(actual == predicted)

    def reader(actual, predicted, *, baseline=None, ref=None, sample_weight=None):
        return np.mean(actual == predicted)

    class Writer(DummyClassifier):
        def score(self, X, y, *, baseline=None, sample_weight=None):
            return baseline.fit(X, y).best_score_

    class Reader(DummyClassifier):
        def score(self, X, y, *, baseline=None, sample_weight=None):
            return np.mean(self.predict(X) == y)

    with config_context(enable_metadata_routing=True), parallel_config(backend='threading'):
        nested = GridSearchCV(DummyClassifier(), {}, cv=2, n_jobs=1)
        inputs = {'comparison': comparison}
        if mode in ('alias', 'other', 'ordered', 'numpy-refit', 'numpy-key', 'defaultdict', 'checked'):
            metric = make_scorer(via_source if used else reader).set_score_request(
                baseline='ref', ref=False, sample_weight=True)
            other = make_scorer(reader).set_score_request(ref=False, sample_weight=True)
            alias = np.str_('alias') if mode == 'numpy-key' else 'alias'
            selected = 'other' if mode == 'other' else 'alias'
            metrics = {alias: metric, 'other': other}
            if mode == 'ordered':
                metrics = OrderedDict(metrics)
            if mode == 'defaultdict':
                metrics = defaultdict(int, metrics)
            if mode == 'numpy-refit':
                selected = np.str_(selected)
            if mode == 'checked':
                metrics = check_scoring(DummyClassifier(), scoring=metrics)
            nested.set_params(scoring=metrics, refit=selected)
            inputs = {'ref': comparison}
            used = used and selected == 'alias' and scoring is None
        elif mode == 'passthrough':
            model = Writer() if used else Reader()
            nested.set_params(estimator=model.set_score_request(baseline='comparison', sample_weight=True))
        elif mode == 'numpy-source':
            # An inner fold consumes the alias even with explicit outer accuracy.
            metric = make_scorer(gain if used else unused).set_score_request(
                baseline=np.str_('comparison'), sample_weight=True)
            def held_out_accuracy(actual, predicted, *, comparison=None, sample_weight=None):
                return np.mean(actual == predicted)
            acc = make_scorer(held_out_accuracy).set_score_request(comparison=False, sample_weight=True)
            nested.set_params(scoring={'gain': metric, 'acc': acc}, refit='acc')
        elif mode == 'multimetric':
            # Search.score sends source names directly to the selected metric.
            metric = make_scorer(gain if used else unused).set_score_request(baseline=True, sample_weight=True)
            nested.set_params(scoring={'gain': metric, 'acc': 'accuracy'}, refit='gain')
            inputs = {'baseline': comparison}
        else:
            metric = make_scorer(gain if used else unused).set_score_request(baseline='comparison', sample_weight=True)
            nested.set_params(scoring=metric)
        if wrapped:
            nested = Pipeline([('choose', nested)])
        if scoring is None and 'ref' in inputs:
            if not check_scoring(nested).get_metadata_routing().consumes('score', ['ref']):
                pytest.skip('installed sklearn does not forward ref to the selected scorer')
        outer = GridSearchCV(nested, {}, scoring=scoring, cv=2, n_jobs=2, pre_dispatch=1, error_score=1.)
        with occupied_auxiliary_ids(hasattr(sys, 'monitoring')):
            if used:
                with pytest.raises(ValueError, match='shared FrozenEstimator'):
                    fit_shared_fold_search(outer, X, y, **inputs)
                assert not hasattr(outer, 'cv_results_')
            else:
                fit_shared_fold_search(outer.set_params(error_score='raise'), X, y, **inputs)
                np.testing.assert_array_equal(outer.cv_results_['mean_test_score'], [.75])
    assert held.estimator is public.estimator is tree
    assert not hasattr(comparison, 'cv_results_')


@pytest.mark.parametrize('used', [True, False])
@pytest.mark.parametrize('container', ['direct', 'pipeline', 'inherited', 'union', 'stacked', 'columns',
                                      'remainder', 'inherited-remainder', 'labeled-remainder',
                                      'labeled-pipeline', 'labeled-union', 'saved-labeled-pipeline',
                                      'saved-labeled-union', 'saved-labeled-remainder'])
def test_plain_score_routes_metadata_to_intermediate_transform(problem, used, container):
    from sklearn import config_context
    from sklearn.compose import ColumnTransformer
    from sklearn.metrics import check_scoring
    from sklearn.pipeline import FeatureUnion

    X, y, tree, public, replacement = problem
    comparison = benchmark(public, {'leaf__estimator': [replacement]})

    class Prep(BaseEstimator):
        def fit(self, X, y=None):
            self.fitted_ = True
            return self

        def fit_transform(self, X, y=None, **params):
            self.fit(X, y)
            return X

        def transform(self, X, *, baseline=None):
            if baseline is not None:
                baseline.fit(X, X[:, 0])
            return X

    class Reader(Prep):
        def transform(self, X, *, baseline=None):
            return X

    class InheritedPipeline(Pipeline):
        pass

    class Columns(ColumnTransformer):
        pass

    saved = container.startswith('saved-')
    container = container.removeprefix('saved-')

    class LabeledColumns(ColumnTransformer):
        label = 'columns'

    class LabeledPipeline(Pipeline):
        label = 'pipeline'

    class LabeledUnion(FeatureUnion):
        label = 'union'

    with config_context(enable_metadata_routing=True), parallel_config(backend='threading'):
        prep = (Prep() if used else Reader()).set_transform_request(baseline='comparison')
        if container == 'columns':
            prep = ColumnTransformer([('step', prep, [0])], n_jobs=1)
        if container in ('remainder', 'inherited-remainder', 'labeled-remainder'):
            kind = {'remainder': ColumnTransformer, 'inherited-remainder': Columns,
                    'labeled-remainder': LabeledColumns}[container]
            prep = kind([], remainder=prep, n_jobs=1)
        if container in ('union', 'stacked', 'labeled-union'):
            kind = LabeledUnion if container == 'labeled-union' else FeatureUnion
            prep = kind([('step', prep), ('original', 'passthrough')], n_jobs=1)
        if container in ('pipeline', 'labeled-pipeline'):
            kind = LabeledPipeline if container == 'labeled-pipeline' else Pipeline
            prep = kind([('step', prep)])
        if container in ('inherited', 'stacked'):
            prep = InheritedPipeline([('step', prep)])
        final = DummyClassifier().set_score_request(sample_weight=True)
        model = Pipeline([('prep', prep), ('final', final)])
        if not check_scoring(model).get_metadata_routing().consumes('score', ['comparison']):
            pytest.skip('installed sklearn does not route metadata through the passthrough scorer')
        if saved:
            previous = GridSearchCV(model, {}, cv=2, n_jobs=1, error_score='raise').fit(X, y)

            def gain(actual, predicted, *, run):
                return np.mean(actual == predicted) - run(actual[:, None], actual)

            run = partial(previous.score, comparison=comparison)
            outer = outer_search(public, replacement, make_scorer(gain, run=run))
            with occupied_auxiliary_ids(hasattr(sys, 'monitoring')):
                if used:
                    check_refusal(outer, X, y)
                else:
                    fit(outer.set_params(error_score='raise'), X, y)
                    check_winner(outer, X, y)
            assert public.estimator is tree and not hasattr(comparison, 'cv_results_')
            return
        outer = GridSearchCV(model, {}, cv=2, n_jobs=2, pre_dispatch=1, error_score=1.)
        with occupied_auxiliary_ids(hasattr(sys, 'monitoring')):
            if used:
                with pytest.raises(ValueError, match='shared FrozenEstimator'):
                    fit_shared_fold_search(outer, X, y, comparison=comparison)
                assert not hasattr(outer, 'cv_results_')
            else:
                fit_shared_fold_search(outer.set_params(error_score='raise'), X, y, comparison=comparison)
                np.testing.assert_array_equal(outer.cv_results_['mean_test_score'], [.75])
    assert public.estimator is tree and not hasattr(comparison, 'cv_results_')


@pytest.mark.parametrize('union', [False, True])
@pytest.mark.parametrize('scoring', [None, 'accuracy'])
@pytest.mark.parametrize('used', [True, False])
def test_intermediate_transform_uses_own_default(problem, union, scoring, used):
    from sklearn.base import TransformerMixin
    from sklearn.pipeline import FeatureUnion

    X, y, tree, public, replacement = problem
    comparison = benchmark(public, {'leaf__estimator': [replacement]})

    class Prep(TransformerMixin, BaseEstimator):
        def fit(self, X, y=None):
            self.fitted_ = True
            return self

        def fit_transform(self, X, y=None, **params):
            self.fit(X, y)
            return X

        def transform(self, X, *, baseline=comparison):
            baseline.fit(X, X[:, 0])
            return X

    class Reader(Prep):
        def transform(self, X, *, baseline=comparison):
            return X

    prep = Prep() if used else Reader()
    if union:
        prep = FeatureUnion([('step', prep)], n_jobs=1)
    model = Pipeline([('prep', prep), ('final', DummyClassifier())])
    outer = GridSearchCV(model, {}, cv=2, scoring=scoring, n_jobs=2, pre_dispatch=1, error_score=1.)
    with occupied_auxiliary_ids(hasattr(sys, 'monitoring')):
        if used:
            check_refusal(outer, X, y)
        else:
            fit(outer.set_params(error_score='raise'), X, y)
            np.testing.assert_array_equal(outer.cv_results_['mean_test_score'], [.75])
    assert public.estimator is tree and not hasattr(comparison, 'cv_results_')


@pytest.mark.parametrize('wrapped', [True, False])
@pytest.mark.parametrize('used', [True, False])
def test_saved_score_with_default_metric_routes_to_winner(problem, wrapped, used):
    from sklearn import config_context

    X, y, tree, public, replacement = problem
    held = FrozenEstimator(tree)
    comparison = benchmark(held, {'leaf__estimator': [replacement]})

    class Model(BaseEstimator):
        def fit(self, X, y):
            self.fitted_ = True
            return self

        def score(self, X, y, *, baseline=None, sample_weight=None):
            if baseline is not None:
                return baseline.fit(X, y).best_score_
            return 0.

    class Reader(Model):
        def score(self, X, y, *, baseline=None, sample_weight=None):
            return 0.

    def gain(actual, predicted, *, run):
        return np.mean(actual == predicted) - run(actual[:, None], actual)

    with config_context(enable_metadata_routing=True):
        model = Model() if used else Reader()
        model.set_score_request(baseline='ref', sample_weight=True)
        if wrapped:
            model = Pipeline([('model', model)])
        previous = GridSearchCV(model, {}, cv=2, n_jobs=1).fit(X, y)
        if not previous.get_metadata_routing().consumes('score', ['ref']):
            pytest.skip('installed sklearn cannot route ref to this fitted score')
        run = partial(previous.score, ref=comparison)
        outer = outer_search(public, replacement, make_scorer(gain, run=run))
        with occupied_auxiliary_ids(hasattr(sys, 'monitoring')):
            if used:
                check_refusal(outer, X, y)
            else:
                fit(outer.set_params(error_score='raise'), X, y)
                np.testing.assert_array_equal(outer.cv_results_['mean_test_score'], [.75, 1.])
    assert not hasattr(comparison, 'cv_results_')
    assert held.estimator is public.estimator is tree


@pytest.mark.parametrize('updated', [False, True])
def test_saved_passthrough_score_preserves_target_after_reconfiguration(problem, updated):
    X, y, tree, public, replacement = problem
    held = FrozenEstimator(tree)
    comparison = benchmark(held, {'leaf__estimator': [replacement]})

    class Model(BaseEstimator):
        def fit(self, X, y):
            self.fitted_ = True
            return self

        def score(self, X, y):
            if isinstance(y, GridSearchCV):
                y.fit(X, X[:, 0])
            return 0.

    def gain(actual, predicted, *, run):
        return np.mean(actual == predicted) - run(actual[:, None])

    previous = GridSearchCV(Model(), {}, cv=2, n_jobs=1).fit(X, y)
    if updated:
        previous.set_params(scoring={'gain': 'accuracy'}, refit='gain')
    outer = outer_search(public, replacement, make_scorer(gain, run=partial(previous.score, y=comparison)))
    with occupied_auxiliary_ids(hasattr(sys, 'monitoring')):
        check_refusal(outer, X, y)
    assert not hasattr(comparison, 'cv_results_')
    assert held.estimator is public.estimator is tree


@pytest.mark.parametrize('supplied', [True, False])
def test_saved_score_numeric_metadata_displaces_default(problem, supplied):
    from sklearn import config_context

    X, y, tree, public, replacement = problem
    held = FrozenEstimator(tree)
    comparison = benchmark(held, {'leaf__estimator': [replacement]})

    def metric(actual, predicted, *, baseline=comparison):
        if isinstance(baseline, GridSearchCV):
            return baseline.fit(X, y).best_score_
        return 0.

    def gain(actual, predicted, *, run):
        return np.mean(actual == predicted) - run(actual[:, None], actual)

    with config_context(enable_metadata_routing=True):
        scorer = make_scorer(metric).set_score_request(baseline='ref')
        previous = GridSearchCV(DummyClassifier(), {}, scoring=scorer, cv=2, n_jobs=1)
        previous.fit(X, y, ref=np.zeros(len(y)))
        run = partial(previous.score, ref=0) if supplied else previous.score
        outer = outer_search(public, replacement, make_scorer(gain, run=run))
        with occupied_auxiliary_ids(hasattr(sys, 'monitoring')):
            if supplied:
                fit(outer.set_params(error_score='raise'), X, y)
                np.testing.assert_array_equal(outer.cv_results_['mean_test_score'], [.75, 1.])
                assert not hasattr(comparison, 'cv_results_')
            else:
                check_refusal(outer, X, y)
    assert held.estimator is public.estimator is tree


@pytest.mark.parametrize('previous_kind', ['multiple', 'updated', 'target'])
@pytest.mark.parametrize('used', [True, False])
def test_saved_score_uses_live_request_and_fitted_metric(problem, previous_kind, used):
    from sklearn import config_context

    X, y, tree, public, replacement = problem
    held = FrozenEstimator(tree)
    comparison = benchmark(held, {'leaf__estimator': [replacement]})
    seen = []

    def via_ref(actual, predicted, *, baseline=None, ref=None):
        if ref is not None:
            return ref.fit(X, y).best_score_
        return 0.

    def via_target(actual, predicted, *, baseline=None):
        if isinstance(actual, GridSearchCV):
            return actual.fit(X, y).best_score_
        return 0.

    def unused(actual, predicted, *, baseline=None, ref=None):
        seen.append(len(predicted))
        return 0.

    def gain(actual, predicted, *, run):
        return np.mean(actual == predicted) - run(actual[:, None], actual)

    def gain_without_target(actual, predicted, *, run):
        return np.mean(actual == predicted) - run(actual[:, None])

    with config_context(enable_metadata_routing=True):
        target = previous_kind == 'target'
        metric = (via_target if target else via_ref) if used else unused
        key = 'y' if target else 'ref'
        scorer = make_scorer(metric).set_score_request(baseline=key)
        previous = GridSearchCV(DummyClassifier(), {}, scoring=scorer, cv=2, n_jobs=1)
        if previous_kind == 'multiple':
            previous.set_params(scoring={'gain': scorer, 'acc': 'accuracy'}, refit='gain')
        previous.fit(X, y)
        if previous_kind == 'updated':
            previous.set_params(scoring=make_scorer(metric).set_score_request(ref=True))
        seen.clear()
        run = partial(previous.score, **{key: comparison})
        outer = outer_search(public, replacement, make_scorer(gain_without_target if target else gain, run=run))
        with occupied_auxiliary_ids(hasattr(sys, 'monitoring')):
            if used:
                check_refusal(outer, X, y)
            else:
                fit(outer.set_params(error_score='raise'), X, y)
                np.testing.assert_array_equal(outer.cv_results_['mean_test_score'], [.75, 1.])
                assert seen == [16] * 4 and not hasattr(comparison, 'cv_results_')
    assert held.estimator is public.estimator is tree


@pytest.mark.parametrize('reverse', [False, True])
@pytest.mark.parametrize('whole', [False, True])
def test_variadic_candidate_scorer_keeps_each_metric_binding(problem, reverse, whole):
    X, y, tree, public, replacement = problem
    majority = replacement.estimator

    def metric(*args):
        if args[0] is None:
            return float(args[1].verbose)
        actual = args[2]
        data = actual[:, None]
        baseline = FrozenEstimator(DummyClassifier().fit(data, actual))
        name = 'model' if whole else 'model__estimator'
        comparison = GridSearchCV(args[0], {name: [baseline]}, cv=2, n_jobs=1)
        return args[0].score(data, actual) - comparison.fit(data, actual).best_score_

    metrics = {'gain': metric, 'flag': partial(metric, None)}
    if reverse:
        metrics = dict(reversed(metrics.items()))
    outer = outer_search(public, replacement, metrics).set_params(refit='gain')
    if whole and monitor_available():
        fit(outer, X, y)
        for prefix in ('split0', 'split1', 'mean'):
            np.testing.assert_array_equal(outer.cv_results_[prefix + '_test_gain'], [0., .25])
            np.testing.assert_array_equal(outer.cv_results_[prefix + '_test_flag'], [0., 0.])
        assert outer.best_index_ == 1
        np.testing.assert_array_equal(outer.predict(X), y)
    else:
        check_refusal(outer, X, y)
    assert public.estimator is tree and replacement.estimator is majority


@pytest.mark.parametrize('shared', [True, False])
def test_variadic_positional_scorer_receives_labels_after_bound_models(problem, shared):
    X, y, tree, public, replacement = problem
    held = public if shared else FrozenEstimator(tree)
    comparison = benchmark(held, {'leaf__estimator': [replacement]})

    def evaluate(*args):
        actual = args[-2]
        args[-3].fit(actual[:, None], actual)
        return 0.

    scorer = make_scorer(partial(evaluate, None, None, comparison))
    outer = outer_search(public, replacement, {'trial': scorer, 'accuracy': 'accuracy'}).set_params(refit='accuracy')
    check_refusal(outer, X, y)
    assert held.estimator is public.estimator is tree


def test_partial_slots_preserve_positions_in_arguments(monkeypatch):
    from dwd import _threaded_pipeline as threaded

    hole = threaded._PARTIAL_PLACEHOLDER
    if hole is None:
        hole = object()
        monkeypatch.setattr(threaded, '_PARTIAL_PLACEHOLDER', hole)

    def metric(actual, *args):
        return actual, args[-3]

    model = object()
    bound = (hole, model, hole, 0)
    assert threaded._partial_inputs(bound, (), 2) == (bound, 0)
    assert threaded._partial_inputs(bound, (1,), 2) == ((1, model, hole, 0), 1)
    assert threaded._partial_inputs(bound, (1, 2, 3), 0) == ((1, model, 2, 0, 3), 0)
    scorer = partial(metric, *bound)
    assert [threaded._hook_argument(scorer, i)[2] for i in range(3)] == [0, 2, 4]


@pytest.mark.parametrize('grid', [False, True])
@pytest.mark.parametrize('native', [False, True])
def test_variadic_scorer_partial_placeholders_preserve_retained_model(problem, monkeypatch, grid, native):
    import functools
    from dwd import _threaded_pipeline as threaded

    if native and not hasattr(functools, 'Placeholder'):
        pytest.skip('partial placeholders require Python 3.14')
    X, y, tree, public, replacement = problem
    row = {} if grid else {'leaf__estimator': [replacement]}
    comparison = benchmark(public, row)

    def evaluate(actual, *args):
        args[-3].fit(actual[:, None], actual)
        return 0.

    def update(actual, *args):
        args[-3]['leaf__estimator'] = [FrozenEstimator(DummyClassifier().fit(actual[:, None], actual))]
        return 0.

    def compare(actual, predicted, *, baseline):
        baseline.fit(actual[:, None], actual)
        return np.mean(actual == predicted) - baseline.best_score_

    hole = getattr(functools, 'Placeholder', object())
    if not native:
        # Test inspection on every supported interpreter. Only a native
        # placeholder can be used in the end-to-end sklearn call below.
        monkeypatch.setattr(threaded, '_PARTIAL_PLACEHOLDER', hole)
        hook = partial(update if grid else evaluate, hole, row if grid else comparison, hole, 0)
        checks = threaded._BenchmarkChecks()
        token = threaded._BENCHMARK_CHECKS.set(checks)
        try:
            uses = list(threaded._scoring_transformers(hook, {}, 2, None, array_target=True))
            if grid:
                assert checks.pending_exposures[id(row)] is row
            else:
                assert any(value is comparison and op == 'fit' for value, op in uses)
        finally:
            threaded._BENCHMARK_CHECKS.reset(token)
        return
    if grid:
        metrics = {'update': make_scorer(partial(update, hole, row, hole, 0)),
                   'compare': make_scorer(compare, baseline=comparison)}
    else:
        metrics = {'compare': make_scorer(partial(evaluate, hole, comparison, hole, 0))}
    outer = outer_search(public, replacement, metrics).set_params(refit='compare')
    check_refusal(outer, X, y)
    assert public.estimator is tree


@pytest.mark.parametrize('from_end', [True, False])
def test_variadic_positional_scorer_can_predict_with_a_bound_model(problem, from_end):
    X, y, tree, public, replacement = problem
    comparison = benchmark(public, {}).fit(X, y)
    comparison.set_params(param_grid={'leaf__estimator': [replacement]})

    def positive(offset, *args):
        return np.mean(args[1].predict(args[2][:, None]) == args[3]) - offset

    def negative(offset, *args):
        return np.mean(args[-3].predict(args[-2][:, None]) == args[-1]) - offset

    metric = negative if from_end else positive
    outer = outer_search(public, replacement, make_scorer(partial(metric, .75, None, comparison)))
    with occupied_auxiliary_ids(hasattr(sys, 'monitoring')):
        fit(outer, X, y)
    check_winner(outer, X, y)
    assert public.estimator is tree


def test_getattr_on_prediction_step_does_not_require_monitoring(problem):
    X, y, tree, public, replacement = problem

    def score(estimator, X, y, response='predict_proba'):
        labels = getattr(estimator[-1] if isinstance(estimator, Pipeline) else estimator,
                         'classes_', np.unique(y) if y.size else None)
        predict = getattr(estimator[-1], response, None)
        return np.mean(labels[predict(X).argmax(axis=1)] == y) - .75

    outer = outer_search(public, replacement, score)
    with occupied_auxiliary_ids(hasattr(sys, 'monitoring')):
        fit(outer, X, y)
    check_winner(outer, X, y)
    assert public.estimator is tree


@pytest.mark.parametrize('form', ['getattr', 'hasattr', 'winner', 'partial', 'private',
                                  'bound', 'fallback', 'inline', 'check', 'check-winner', 'parameter',
                                   'comparison', 'get', 'private-inline', 'private-local', 'private-rebind',
                                   'rebind-lookup', 'rebind-direct', 'guarded-winner', 'saved-partial', 'lookup-partial',
                                   'winner-partial', 'inline-winner-partial', 'same-partial',
                                   'alias-winner-partial', 'alias-winner-method-partial', 'rebound-winner-partial',
                                   'supplied-winner-partial', 'aliased-search-winner-partial'])
@pytest.mark.parametrize('keep_template', [False, True])
def test_reading_a_prior_response_without_monitoring(problem, form, keep_template):
    X, y, tree, public, replacement = problem
    comparison = benchmark(public, {}).fit(X, y)
    if not keep_template:
        comparison.set_params(estimator=DummyClassifier())
    else:
        comparison.set_params(param_grid={'leaf__estimator': [replacement]})

    def lookup(actual, predicted, *, ref):
        predict = getattr(ref, 'predict')
        return np.mean(predict(actual[:, None]) == predicted) - .75

    def fitted(actual, predicted, *, ref):
        if not hasattr(ref, 'best_estimator_'):
            raise ValueError('Expected a fitted search')
        return np.mean(ref.predict(actual[:, None]) == predicted) - .75

    def winner(actual, predicted, *, ref):
        model = getattr(ref, 'best_estimator_', ref)
        return np.mean(model.predict(actual[:, None]) == predicted) - .75

    def parameter(actual, predicted, *, ref):
        if ref.get_params(deep=False)['n_jobs'] != 1:
            raise ValueError('Expected a sequential benchmark')
        return np.mean(ref.predict(actual[:, None]) == predicted) - .75

    def read_option(actual, predicted, *, ref):
        if ref.get_params(deep=False).get('n_jobs') != 1:
            raise ValueError('Expected a sequential benchmark')
        return np.mean(ref.predict(actual[:, None]) == predicted) - .75

    def compare(actual, predicted, *, ref):
        features = actual[:, None]
        trial = GridSearchCV(DummyClassifier(), {}, cv=2, n_jobs=1).fit(features, actual)
        predict = partial(ref.predict, X=features)
        return np.mean(predict() == predicted) - trial.best_score_

    def saved_partial(actual, predicted, *, ref):
        features = actual[:, None]
        trial = GridSearchCV(DummyClassifier(), {}, cv=2, n_jobs=1).fit(features, actual)
        saved = ref.predict
        predict = partial(saved, X=features)
        return np.mean(predict() == predicted) - trial.best_score_

    def winner_partial(actual, predicted, *, ref):
        features = actual[:, None]
        trial = GridSearchCV(DummyClassifier(), {}, cv=2, n_jobs=1).fit(features, actual)
        saved = ref.best_estimator_.predict
        predict = partial(saved, X=features)
        return np.mean(predict() == predicted) - trial.best_score_

    def inline_winner_partial(actual, predicted, *, ref):
        features = actual[:, None]
        trial = GridSearchCV(DummyClassifier(), {}, cv=2, n_jobs=1).fit(features, actual)
        predict = partial(ref.best_estimator_.predict, X=features)
        np.testing.assert_array_equal(predict(), actual)
        return np.mean(predict() == predicted) - trial.best_score_

    def alias_winner_partial(actual, predicted, *, ref):
        features = actual[:, None]
        trial = GridSearchCV(DummyClassifier(), {}, cv=2, n_jobs=1).fit(features, actual)
        winner = ref.best_estimator_
        predict = partial(winner.predict, X=features)
        np.testing.assert_array_equal(predict(), actual)
        return np.mean(predict() == predicted) - trial.best_score_

    def alias_winner_method_partial(actual, predicted, *, ref):
        features = actual[:, None]
        trial = GridSearchCV(DummyClassifier(), {}, cv=2, n_jobs=1).fit(features, actual)
        winner = ref.best_estimator_
        method = winner.predict
        predict = partial(method, X=features)
        return np.mean(predict() == predicted) - trial.best_score_

    def rebound_winner_partial(actual, predicted, *, ref):
        features = actual[:, None]
        trial = GridSearchCV(DummyClassifier(), {}, cv=2, n_jobs=1).fit(features, actual)
        winner = ref.best_estimator_
        winner = partial(winner.predict, X=features)
        return np.mean(winner() == predicted) - trial.best_score_

    def aliased_search_winner_partial(actual, predicted, *, ref):
        features = actual[:, None]
        trial = GridSearchCV(DummyClassifier(), {}, cv=2, n_jobs=1).fit(features, actual)
        alias = ref
        predict = partial(alias.best_estimator_.predict, X=features)
        return np.mean(predict() == predicted) - trial.best_score_

    def same_partial(actual, predicted, *, ref):
        features = actual[:, None]
        trial = GridSearchCV(DummyClassifier(), {}, cv=2, n_jobs=1).fit(features, actual)
        saved = ref.predict
        saved = partial(saved, X=features)
        return np.mean(saved() == predicted) - trial.best_score_

    def lookup_partial(actual, predicted, *, ref):
        features = actual[:, None]
        trial = GridSearchCV(DummyClassifier(), {}, cv=2, n_jobs=1).fit(features, actual)
        saved = getattr(ref, 'predict')
        predict = partial(saved, features)
        return np.mean(predict() == predicted) - trial.best_score_

    def guarded_winner(actual, predicted, *, ref):
        features = actual[:, None]
        trial = GridSearchCV(DummyClassifier(), {}, cv=2, n_jobs=1).fit(features, actual)
        if not hasattr(ref, 'best_estimator_'):
            raise ValueError('Expected a fitted search')
        ref = ref.best_estimator_
        return np.mean(ref.predict(features) == predicted) - trial.best_score_

    def preset(actual, predicted, *, ref):
        predict = partial(ref.predict)
        return np.mean(predict(actual[:, None]) == predicted) - .75

    def private(actual, predicted, *, ref):
        features = actual[:, None]
        trial = GridSearchCV(DummyClassifier(), {}, cv=2, n_jobs=1).fit(features, actual)
        ref = ref.best_estimator_
        return np.mean(ref.predict(features) == predicted) - trial.best_score_

    def bound(actual, predicted, *, ref):
        import functools

        predict = functools.partial(ref.predict, X=actual[:, None])
        return np.mean(predict() == predicted) - .75

    def fallback(actual, predicted, *, ref):
        predict = getattr(ref, 'predict', ref.best_estimator_.predict)
        return np.mean(predict(actual[:, None]) == predicted) - .75

    def private_local(actual, predicted, *, ref):
        features = actual[:, None]
        trial = GridSearchCV(DummyClassifier(), {}, cv=2, n_jobs=1).fit(features, actual)
        chosen = getattr(ref, 'best_estimator_', ref)
        return np.mean(chosen.predict(features) == predicted) - trial.best_score_

    def private_rebind(actual, predicted, *, ref):
        features = actual[:, None]
        trial = GridSearchCV(DummyClassifier(), {}, cv=2, n_jobs=1).fit(features, actual)
        ref = getattr(ref, 'best_estimator_', ref)
        return np.mean(ref.predict(features) == predicted) - trial.best_score_

    def rebind_lookup(actual, predicted, *, ref):
        features = actual[:, None]
        trial = GridSearchCV(DummyClassifier(), {}, cv=2, n_jobs=1).fit(features, actual)
        return np.mean((ref := getattr(ref, 'best_estimator_', ref)).predict(features) == predicted) - trial.best_score_

    def rebind_direct(actual, predicted, *, ref):
        features = actual[:, None]
        trial = GridSearchCV(DummyClassifier(), {}, cv=2, n_jobs=1).fit(features, actual)
        labels = (ref := ref.best_estimator_).predict(features)
        np.testing.assert_array_equal(labels, ref.predict(features))
        return np.mean(labels == predicted) - trial.best_score_

    def private_inline(actual, predicted, *, ref):
        features = actual[:, None]
        trial = GridSearchCV(DummyClassifier(), {}, cv=2, n_jobs=1).fit(features, actual)
        return np.mean(getattr(ref, 'best_estimator_', ref).predict(features) == predicted) - trial.best_score_

    def inline(actual, predicted, *, ref):
        return np.mean(getattr(ref, 'best_estimator_', ref).predict(actual[:, None]) == predicted) - .75

    def checked(actual, predicted, *, ref):
        from sklearn.utils.validation import check_is_fitted

        check_is_fitted(ref)
        return np.mean(ref.predict(actual[:, None]) == predicted) - .75

    def checked_winner(actual, predicted, *, ref):
        from sklearn.utils.validation import check_is_fitted

        check_is_fitted(ref, 'best_estimator_')
        return np.mean(ref.best_estimator_.predict(actual[:, None]) == predicted) - .75

    metric = {'getattr': lookup, 'hasattr': fitted, 'winner': winner, 'partial': preset, 'private': private,
              'check-winner': checked_winner,
              'bound': bound, 'fallback': fallback, 'inline': inline, 'check': checked,
              'private-inline': private_inline, 'private-local': private_local, 'private-rebind': private_rebind,
              'rebind-lookup': rebind_lookup, 'rebind-direct': rebind_direct,
              'guarded-winner': guarded_winner, 'saved-partial': saved_partial, 'lookup-partial': lookup_partial,
              'winner-partial': winner_partial, 'same-partial': same_partial,
              'inline-winner-partial': inline_winner_partial,
              'alias-winner-partial': alias_winner_partial, 'alias-winner-method-partial': alias_winner_method_partial,
              'rebound-winner-partial': rebound_winner_partial, 'supplied-winner-partial': compare,
              'aliased-search-winner-partial': aliased_search_winner_partial,
              'parameter': parameter, 'comparison': compare, 'get': read_option}[form]
    reference = comparison.best_estimator_ if form == 'supplied-winner-partial' else comparison
    outer = outer_search(public, replacement, make_scorer(metric, ref=reference))
    with occupied_auxiliary_ids(hasattr(sys, 'monitoring')):
        fit(outer, X, y)
    check_winner(outer, X, y)
    assert public.estimator is tree


def test_configured_fields_are_readable_without_fitting_a_retained_winner(problem):
    from sklearn.base import is_classifier

    X, y, tree, public, replacement = problem
    reference = benchmark(public, {}).fit(X, y)
    reference.set_params(estimator=DummyClassifier())

    def score(actual, predicted, *, ref):
        if ref.param_grid or not is_classifier(ref.estimator):
            raise ValueError('Expected the reconfigured search')
        return np.mean(ref.predict(actual[:, None]) == predicted) - .75

    outer = outer_search(public, replacement, make_scorer(score, ref=reference))
    with occupied_auxiliary_ids(hasattr(sys, 'monitoring')):
        fit(outer, X, y)
    check_winner(outer, X, y)
    assert public.estimator is tree


@pytest.mark.parametrize('route', ['module', 'member', 'read', 'branch', 'nested', 'dotted', 'alias', 'lookup'])
@pytest.mark.parametrize('whole', [True, False])
def test_metric_imports_a_loaded_comparison_helper(problem, monkeypatch, route, whole):
    X, y, tree, public, replacement = problem
    ref = benchmark(DummyClassifier(), {'leaf': [public]}).fit(X, y)
    ref.set_params(param_grid={})
    helpers = ModuleType('comparison_helpers')
    helpers.run = _comparison_prediction
    helpers.labels = lambda model, features: model.predict(features)
    helpers.read = lambda model, features, whole: model.predict(features)
    monkeypatch.setitem(sys.modules, helpers.__name__, helpers)
    package = ModuleType('comparison_study')
    package.__path__ = []
    package.helpers = helpers
    monkeypatch.setitem(sys.modules, package.__name__, package)
    monkeypatch.setitem(sys.modules, 'comparison_study.helpers', helpers)

    def module(actual, predicted, *, ref):
        import comparison_helpers as helper
        helper.run(ref.best_estimator_, actual[:, None], whole)
        return np.mean(actual == predicted) - .75

    def member(actual, predicted, *, ref):
        from comparison_helpers import run as compare
        compare(ref.best_estimator_, actual[:, None], whole)
        return np.mean(actual == predicted) - .75

    def read(actual, predicted, *, ref):
        from comparison_helpers import labels
        return np.mean(labels(ref.best_estimator_, actual[:, None]) == predicted) - .75

    def branch(actual, predicted, *, ref):
        if len(actual):
            from comparison_helpers import run as compare
        else:
            from comparison_helpers import read as compare
        compare(ref.best_estimator_, actual[:, None], whole)
        return np.mean(actual == predicted) - .75

    def nested(actual, predicted, *, ref):
        import comparison_helpers as helper

        def run():
            helper.run(ref.best_estimator_, actual[:, None], whole)

        run()
        return np.mean(actual == predicted) - .75

    def dotted(actual, predicted, *, ref):
        import comparison_study.helpers as helper
        helper.run(ref.best_estimator_, actual[:, None], whole)
        return np.mean(actual == predicted) - .75

    def alias(actual, predicted, *, ref):
        import comparison_helpers
        source = comparison_helpers
        source.run(ref.best_estimator_, actual[:, None], whole)
        return np.mean(actual == predicted) - .75

    def lookup(actual, predicted, *, ref):
        import comparison_helpers
        getattr(comparison_helpers, 'run')(ref.best_estimator_, actual[:, None], whole)
        return np.mean(actual == predicted) - .75

    metric = {'module': module, 'member': member, 'read': read, 'branch': branch,
              'nested': nested, 'dotted': dotted, 'alias': alias, 'lookup': lookup}[route]
    outer = outer_search(public, replacement, make_scorer(metric, ref=ref))
    with occupied_auxiliary_ids(route == 'read' and hasattr(sys, 'monitoring')):
        if route == 'read' or whole and monitor_available():
            fit(outer, X, y)
            check_winner(outer, X, y)
        else:
            check_refusal(outer, X, y)
    assert public.estimator is tree


def _comparison_prediction(template, X, whole):
    y = X[:, 0]
    replacement = FrozenEstimator(DummyClassifier().fit(X, y))
    trial = GridSearchCV(template, {'leaf' if whole else 'leaf__estimator': [replacement]},
                         cv=2, n_jobs=1, error_score=1.)
    try:
        trial.fit(X, y)
    except ValueError:
        return np.zeros(len(y))
    return trial.predict(X)


@pytest.mark.parametrize('configuration', ['labels', 'splitter', 'seed', 'transform', 'refit'])
def test_reading_a_prior_response_is_independent_of_label_dtype_and_splitter(problem, configuration):
    from sklearn.model_selection import RepeatedStratifiedKFold
    from sklearn.preprocessing import FunctionTransformer

    X, y, tree, public, replacement = problem
    if configuration == 'labels':
        y = y.astype(str)
        tree.fit(X, y)
        replacement.estimator.fit(X, y)
    comparison = benchmark(public, {})
    if configuration == 'splitter':
        comparison.set_params(cv=RepeatedStratifiedKFold(n_splits=2, n_repeats=2, random_state=1))
    elif configuration == 'seed':
        tree.set_params(random_state=np.random.RandomState(1)).fit(X, y)
    elif configuration == 'transform':
        comparison.estimator.steps.insert(0, ('cast', FunctionTransformer(np.asarray)))
    elif configuration == 'refit':
        comparison.set_params(refit=lambda scores: np.argmax(scores['mean_test_score']))
    comparison.fit(X, y).set_params(estimator=DummyClassifier())

    def metric(actual, predicted, *, ref):
        from sklearn.utils.validation import check_is_fitted

        check_is_fitted(ref)
        predict = partial(ref.predict, X=actual[:, None].astype(int))
        return np.mean(predict() == predicted) - .75

    outer = outer_search(public, replacement, make_scorer(metric, ref=comparison))
    with occupied_auxiliary_ids(hasattr(sys, 'monitoring')):
        fit(outer, X, y)
    check_winner(outer, X, y)
    assert public.estimator is tree


@pytest.mark.parametrize('operation', ['exists', 'callable', 'direct', 'separate', 'write'])
@pytest.mark.parametrize('keep_template', [True, False])
def test_testing_a_fit_method_is_distinct_from_using_it(problem, operation, keep_template):
    from sklearn.preprocessing import FunctionTransformer
    from sklearn.utils.validation import check_is_fitted

    X, y, tree, public, replacement = problem
    tree.set_params(random_state=np.random.RandomState(1)).fit(X, y)
    comparison = benchmark(public, {})
    comparison.estimator.steps.insert(0, ('cast', FunctionTransformer(np.asarray)))
    comparison.fit(X, y)
    if not keep_template:
        comparison.set_params(estimator=DummyClassifier())

    def exists(actual, predicted, *, ref):
        if not hasattr(ref, 'fit') or not hasattr(ref, 'predict'):
            raise ValueError('Expected an estimator')
        return np.mean(partial(ref.predict, X=actual[:, None])() == predicted) - .75

    def method(actual, predicted, *, ref):
        if not callable(getattr(ref, 'fit', None)):
            raise ValueError('Expected an estimator')
        return np.mean(ref.predict(actual[:, None]) == predicted) - .75

    def direct(actual, predicted, *, ref):
        if ref.fit is None or not callable(ref.fit):
            raise ValueError('Expected an estimator')
        return np.mean(ref.predict(actual[:, None]) == predicted) - .75

    def separate(actual, predicted, *, ref):
        check_is_fitted(ref)
        features = actual[:, None]
        trial = GridSearchCV(DummyClassifier(), {}, cv=2, n_jobs=1).fit(features, actual)
        if len(ref.classes_) != 2 or ref.n_features_in_ != 1:
            raise ValueError('Unexpected model dimensions')
        return np.mean(ref.predict(features) == predicted) - trial.best_score_

    def write(actual, predicted, *, ref):
        if hasattr(ref, 'fit'):
            fit_method = getattr(ref, 'fit')
            try:
                fit_method(actual[:, None], actual)
            except ValueError:
                pass
        return np.mean(predicted == actual) - .75

    if operation == 'write':
        comparison.set_params(estimator=comparison.best_estimator_, param_grid={'leaf__estimator': [replacement]})
    metric = {'exists': exists, 'callable': method, 'direct': direct, 'separate': separate, 'write': write}[operation]
    outer = outer_search(public, replacement, make_scorer(metric, ref=comparison))
    with occupied_auxiliary_ids(hasattr(sys, 'monitoring')):
        if operation == 'write':
            check_refusal(outer, X, y)
        else:
            fit(outer, X, y)
            check_winner(outer, X, y)
    assert public.estimator is tree


@pytest.mark.filterwarnings('error:.*needs to be used in conjunction with.*:UserWarning')
@pytest.mark.parametrize('query', ['features', 'classifier', 'fitted', 'predict', 'bound', 'partial',
                                   'search-features', 'middle', 'winner', 'calibrated', 'bagging', 'nested',
                                   'named', 'named-winner', 'standalone', 'cached', 'lru', 'unused',
                                   'inherited-field', 'inherited-method', 'union', 'voting-features',
                                   'stacking-features'])
@pytest.mark.parametrize('whole', [True, False])
def test_metadata_checks_can_run_a_comparison_on_a_retained_wrapper(problem, query, whole):
    from sklearn.base import ClassifierMixin, is_classifier
    from sklearn.utils.validation import check_is_fitted

    X, y, tree, public, replacement = problem

    def compare(wrapper):
        trial = benchmark(wrapper, {'leaf' if whole else 'leaf__estimator': [replacement]})
        try:
            trial.fit(X, y)
        except ValueError:
            pass

    class First(TransformerMixin, BaseEstimator):
        def __init__(self, wrapper):
            self.wrapper = wrapper

        def fit(self, X, y):
            return self

        def transform(self, X):
            return X

        @property
        def n_features_in_(self):
            compare(self.wrapper)
            return 1

    class Current(ClassifierMixin, BaseEstimator):
        def __init__(self, wrapper):
            self.wrapper = wrapper

        def __sklearn_tags__(self):
            compare(self.wrapper)
            return super().__sklearn_tags__()

        def fit(self, X, y):
            return self

        def transform(self, X):
            return X

    def features(actual, predicted, *, ref):
        if not hasattr(ref, 'n_features_in_'):
            raise ValueError('Expected a fitted model')
        return np.mean(actual == predicted) - .75

    def classifier(actual, predicted, *, ref):
        if not is_classifier(ref):
            raise ValueError('Expected a classifier')
        return np.mean(actual == predicted) - .75

    def fitted(actual, predicted, *, ref):
        check_is_fitted(ref)
        return np.mean(actual == predicted) - .75

    def predict(actual, predicted, *, ref):
        return np.mean(ref.predict(actual[:, None]) == predicted) - .75

    def saved(actual, predicted, *, ref):
        return np.mean(ref(actual[:, None]) == predicted) - .75

    def winner(actual, predicted, *, ref):
        return np.mean(ref.best_estimator_.predict(actual[:, None]) == predicted) - .75

    if query in ('features', 'union', 'voting-features', 'stacking-features'):
        first = First(public)
        if query == 'union':
            from sklearn.pipeline import FeatureUnion

            first = FeatureUnion([('transformer', first)])
            query = 'features'
        ref = Pipeline([('first', first), ('last', DecisionTreeClassifier())])
        if query in ('voting-features', 'stacking-features'):
            from sklearn.ensemble import StackingClassifier, VotingClassifier

            if query == 'voting-features':
                ref = VotingClassifier([('item', ref)], n_jobs=1)
            else:
                ref = StackingClassifier([('item', ref)], cv=2, n_jobs=1)
            query = 'features'
        ref.fit(X, y)
    else:
        ref = GridSearchCV(DecisionTreeClassifier(), {}, cv=2, n_jobs=1).fit(X, y)
        if query in ('cached', 'lru'):
            decorate = cache if query == 'cached' else lru_cache(maxsize=1)
            Current.__sklearn_tags__ = decorate(Current.__sklearn_tags__)
            query = 'predict'
        current = Current(public)
        if query == 'unused':
            from sklearn.ensemble import AdaBoostClassifier

            # This classifier supplies its own sparse tag without
            # consulting the estimator it would train.
            current = AdaBoostClassifier(estimator=current)
        elif query in ('inherited-field', 'inherited-method'):
            from sklearn.ensemble import BaggingClassifier
            from sklearn.multiclass import OneVsRestClassifier

            class Getter(OneVsRestClassifier):
                def __init__(self, wrapper):
                    self.wrapper = wrapper

                @property
                def estimator(self):
                    compare(self.wrapper)
                    return DecisionTreeClassifier()

            class Builder(BaggingClassifier):
                def __init__(self, wrapper):
                    super().__init__()
                    self.wrapper = wrapper

                def _get_estimator(self):
                    compare(self.wrapper)
                    return DecisionTreeClassifier()

            current = Getter(public) if query == 'inherited-field' else Builder(public)
            query = 'predict'
        elif query in ('calibrated', 'nested', 'standalone'):
            from sklearn.calibration import CalibratedClassifierCV
            from sklearn.multiclass import OneVsRestClassifier

            if query == 'standalone':
                ref = OneVsRestClassifier(DecisionTreeClassifier()).fit(X, y)
            else:
                current = CalibratedClassifierCV(current)
                if query == 'nested':
                    current = OneVsRestClassifier(current)
        elif query == 'bagging':
            from sklearn.ensemble import BaggingClassifier

            current = BaggingClassifier(estimator=current)
        elif query in ('named', 'named-winner'):
            from sklearn.ensemble import VotingClassifier

            current = VotingClassifier([('tree', DecisionTreeClassifier()), ('other', current)])
        elif query == 'middle':
            from sklearn.preprocessing import StandardScaler

            # Sparse tag evaluation reaches the second step only when
            # the first step accepts sparse input.
            current = Pipeline([('scale', StandardScaler(with_mean=False)), ('middle', current),
                                ('tree', DecisionTreeClassifier())])
        ref.set_params(estimator=current)
        if query in ('calibrated', 'bagging', 'nested', 'named', 'standalone'):
            query = 'predict'
        elif query == 'named-winner':
            query = 'winner'
        if query in ('bound', 'partial'):
            ref = ref.predict if query == 'bound' else partial(ref.predict)
    metric = {'features': features, 'classifier': classifier, 'fitted': fitted, 'predict': predict,
              'bound': saved, 'partial': saved, 'search-features': features, 'winner': winner,
              'middle': classifier, 'unused': predict}[query]
    outer = outer_search(public, replacement, make_scorer(metric, ref=ref))
    if query in ('winner', 'unused') or whole and monitor_available():
        fit(outer, X, y)
        check_winner(outer, X, y)
    else:
        check_refusal(outer, X, y)
    assert public.estimator is tree


@pytest.mark.parametrize('source', ['field', 'table', 'alias', 'bound', 'partial', 'positional', 'keyword', 'write'])
def test_callback_can_check_a_fitted_reference_before_predicting(problem, source):
    callback = pytest.importorskip('sklearn.callback')
    X, y, tree, public, replacement = problem
    comparison = benchmark(public, {}).fit(X, y)
    observations = []

    class Observe(callback.FitCallback):
        def __init__(self, ref):
            self.ref = ref
            self.models = {'reference': ref}
            method = ref.best_estimator_.predict
            if source in ('bound', 'partial'):
                self.run = partial(method) if source == 'partial' else method
            elif source in ('positional', 'keyword'):
                self.run = partial(method, X) if source == 'positional' else partial(method, X=X)

        if source in ('positional', 'keyword'):
            def on_fit_task_begin(self, estimator, context, *, X=None, y=None):
                if context.task_name == 'candidate-split-evaluation':
                    observations.append(self.run())
        elif source in ('bound', 'partial'):
            def on_fit_task_begin(self, estimator, context, *, X=None, y=None):
                if context.task_name == 'candidate-split-evaluation':
                    observations.append(self.run(X=X) if source == 'partial' else self.run(X))
        elif source == 'table':
            def on_fit_task_begin(self, estimator, context, *, X=None, y=None):
                if context.task_name == 'candidate-split-evaluation' and hasattr(self.models['reference'], 'fit'):
                    observations.append(self.models['reference'].predict(X))
        elif source == 'alias':
            def on_fit_task_begin(self, estimator, context, *, X=None, y=None):
                model = self.ref
                if context.task_name == 'candidate-split-evaluation' and callable(model.fit):
                    observations.append(model.predict(X))
        elif source == 'field':
            def on_fit_task_begin(self, estimator, context, *, X=None, y=None):
                if context.task_name == 'candidate-split-evaluation' and callable(getattr(self.ref, 'fit', None)):
                    observations.append(self.ref.predict(X))
        else:
            def on_fit_task_begin(self, estimator, context, *, X=None, y=None):
                if context.task_name == 'candidate-split-evaluation' and callable(self.ref.fit):
                    call = self.ref.fit
                    try:
                        call(X, y)
                    except ValueError:
                        pass

    outer = outer_search(public, replacement, make_scorer(lambda a, b: np.mean(a == b) - .75))
    outer.set_callbacks(Observe(comparison))
    with occupied_auxiliary_ids(hasattr(sys, 'monitoring')):
        if source == 'write':
            comparison.set_params(param_grid={'leaf__estimator': [replacement]})
            check_refusal(outer, X, y)
        else:
            fit(outer, X, y)
            check_winner(outer, X, y)
            assert len(observations) == 4
    assert public.estimator is tree


@pytest.mark.parametrize('whole', [True, False])
@pytest.mark.parametrize('forward', [True, False])
@pytest.mark.parametrize('shared', [True, False])
@pytest.mark.parametrize('conditional', [True, False])
def test_response_can_fit_a_saved_pipeline_without_defaults(problem, forward, shared, whole, conditional):
    from sklearn.utils.metaestimators import available_if

    X, y, tree, public, replacement = problem
    held = public if shared else FrozenEstimator(tree)
    template = benchmark(DummyClassifier(), {'leaf': [held]}).fit(X, y).best_estimator_

    class Compare(BaseEstimator):
        def __init__(self, whole, reference):
            self.whole = whole
            self.reference = reference

        def fit(self, X, y):
            self.classes_ = np.unique(y)
            return self

        if forward:
            def predict(self, X, *, reference):
                return _comparison_prediction(reference, X, self.whole)
        else:
            def predict(self, X):
                return _comparison_prediction(self.reference, X, self.whole)

    def stored(actual, predicted, *, model):
        return np.mean(actual == predicted) - np.mean(model.predict(actual[:, None]) == actual)

    def forwarded(actual, predicted, *, model, reference):
        labels = model.predict(actual[:, None], reference=reference)
        return np.mean(actual == predicted) - np.mean(labels == actual)

    if conditional:
        Compare.predict = available_if(lambda self: hasattr(self, 'classes_'))(Compare.predict)
    model = Pipeline([('compare', Compare(whole, None if forward else template))]).fit(X, y)
    scoring = (make_scorer(forwarded, model=model, reference=template)
               if forward else make_scorer(stored, model=model))
    outer = outer_search(public, replacement, scoring)
    if whole and monitor_available():
        fit(outer, X, y)
        check_winner(outer, X, y)
    else:
        check_refusal(outer, X, y)
    assert held.estimator is public.estimator is tree


@pytest.mark.parametrize('route', ['name', 'position', 'lookup', 'partial', 'callback', 'bound-callback',
                                   'partial-callback', 'parent-callback', 'model-callback', 'class-callback',
                                   'class-bound-callback', 'default-callback', 'default-bound-callback',
                                   'handoff-callback', 'tuple-callback', 'stats-first', 'model-first',
                                   'mapping-get', 'mapping-values', 'estimator-mapping-get',
                                   'estimator-mapping-values'])
@pytest.mark.parametrize('whole', [True, False])
def test_indirect_prediction_can_fit_a_retained_step(problem, route, whole):
    X, y, tree, public, replacement = problem
    template = benchmark(DummyClassifier(), {'leaf': [public]}).fit(X, y).best_estimator_

    class Comparison(BaseEstimator):
        def __init__(self, model, whole):
            self.model = model
            self.whole = whole

        def fit(self, X, y):
            self.classes_ = np.unique(y)
            return self

        def predict(self, X):
            return _comparison_prediction(self.model, X, self.whole)

    fitted = Pipeline([('compare', Comparison(template, whole))]).fit(X, y)

    def name(actual, predicted, *, ref):
        return np.mean(predicted == actual) - np.mean(ref['compare'].predict(actual[:, None]) == actual)

    def position(actual, predicted, *, ref):
        return np.mean(predicted == actual) - np.mean(ref[-1].predict(actual[:, None]) == actual)

    def lookup(actual, predicted, *, ref):
        predict = getattr(ref, 'predict')
        return np.mean(predicted == actual) - np.mean(predict(actual[:, None]) == actual)

    def preset(actual, predicted, *, ref):
        predict = partial(ref.predict)
        return np.mean(predicted == actual) - np.mean(predict(actual[:, None]) == actual)

    if route.endswith(('mapping-get', 'mapping-values')):
        class Registry(dict, BaseEstimator):
            def __init__(self, model):
                super().__init__(model=model)
                self.model = model

        use_get = route.endswith('-get')

        def from_mapping(actual, predicted, *, ref):
            model = ref.get('model') if use_get else next(iter(ref.values()))
            model.predict(actual[:, None])
            return np.mean(actual == predicted) - .75

        models = Registry(fitted) if route.startswith('estimator-') else {'model': fitted}
        outer = outer_search(public, replacement, make_scorer(from_mapping, ref=models))
    elif route in ('stats-first', 'model-first'):
        def compare(actual, predicted, *, stats, ref):
            count = stats.count(None)
            _relay_first_prediction(ref, actual[:, None])
            return np.mean(actual == predicted) - .75 + count

        saved = (fitted,)
        options = dict(stats=saved, ref=saved) if route == 'stats-first' else dict(ref=saved, stats=saved)
        outer = outer_search(public, replacement, make_scorer(compare, **options))
    elif route.endswith('callback'):
        callback = pytest.importorskip('sklearn.callback')

        class Observer(callback.FitCallback):
            def __init__(self, reference):
                self.reference = reference
                if route != 'callback':
                    self.run = reference.predict if route == 'bound-callback' else partial(reference.predict)

            if route == 'callback':
                def on_fit_task_begin(self, estimator, context, *, X=None, y=None):
                    if context.task_name == 'candidate-split-evaluation':
                        self.reference[-1].predict(X)
            else:
                def on_fit_task_begin(self, estimator, context, *, X=None, y=None):
                    if context.task_name == 'candidate-split-evaluation':
                        self.run(X)

        class Parent(callback.FitCallback):
            if route in ('class-callback', 'class-bound-callback'):
                saved = fitted if route == 'class-callback' else fitted.predict

            def __init__(self, model):
                if route in ('model-callback', 'parent-callback'):
                    self.saved = model if route == 'model-callback' else model.predict

            if route == 'tuple-callback':
                def compare(self, X, y, saved=(fitted,)):
                    return _relay_first_prediction(saved, X)
            elif route == 'handoff-callback':
                def compare(self, X, y, saved=fitted):
                    return _relay_prediction(saved, X)
            elif route == 'default-callback':
                def compare(self, X, y, saved=fitted):
                    return saved.predict(X)
            elif route == 'default-bound-callback':
                def compare(self, X, y, saved=fitted.predict):
                    return saved(X)
            elif route in ('model-callback', 'class-callback'):
                def compare(self, X, y):
                    return self.saved.predict(X)
            else:
                def compare(self, X, y):
                    return self.saved(X)

        class Relay(Parent):
            def on_fit_task_begin(self, estimator, context, *, X=None, y=None):
                if context.task_name == 'candidate-split-evaluation':
                    _run_parent(super(), X, y)

        outer = outer_search(public, replacement, make_scorer(lambda a, b: np.mean(a == b) - .75))
        direct = route in ('callback', 'bound-callback', 'partial-callback')
        outer.set_callbacks(Observer(fitted) if direct else Relay(fitted))
    else:
        metric = {'name': name, 'position': position, 'lookup': lookup, 'partial': preset}[route]
        outer = outer_search(public, replacement, make_scorer(metric, ref=fitted))
    if whole and monitor_available():
        fit(outer, X, y)
        check_winner(outer, X, y)
    else:
        check_refusal(outer, X, y)
    assert public.estimator is tree


@pytest.mark.parametrize('whole', [False, True])
def test_conditional_identity_call_can_supply_a_retained_model(problem, whole):
    X, y, tree, public, replacement = problem
    template = benchmark(DummyClassifier(), {'leaf': [public]}).fit(X, y).best_estimator_

    def score(actual, predicted, *, reference):
        def compare(model):
            leaf = FrozenEstimator(DummyClassifier().fit(actual[:, None], actual))
            grid = {'leaf' if whole else 'leaf__estimator': [leaf]}
            GridSearchCV(model, grid, cv=2, n_jobs=1).fit(actual[:, None], actual)

        try:
            (compare if len(actual) else id)(reference)
        except ValueError:
            if whole:
                raise
        return np.mean(actual == predicted) - .75

    outer = outer_search(public, replacement, make_scorer(score, reference=template))
    if whole and monitor_available():
        fit(outer, X, y)
        check_winner(outer, X, y)
    else:
        check_refusal(outer, X, y)
    assert public.estimator is tree


def test_prediction_only_scorer_with_a_local_search_type(problem):
    from sklearn.model_selection import GridSearchCV

    X, y, tree, public, replacement = problem

    def score(estimator, X, y):
        if isinstance(estimator, GridSearchCV):
            estimator = estimator.best_estimator_
        return np.mean(estimator.predict(X) == y) - .75

    outer = outer_search(public, replacement, score)
    with occupied_auxiliary_ids(hasattr(sys, 'monitoring')):
        fit(outer, X, y)
    check_winner(outer, X, y)
    assert public.estimator is tree


@pytest.mark.parametrize('scope', ['global', 'closure', 'local'])
@pytest.mark.parametrize('strings', [False, True])
def test_prediction_only_scorer_can_test_a_supplied_benchmark_type(problem, scope, strings):
    from sklearn.model_selection import GridSearchCV as ClosedSearch

    X, y, tree, public, replacement = problem
    if strings:
        y = y.astype(str).astype(object)
        tree.fit(X, y)
        replacement.estimator.fit(X, y)
    reference = benchmark(public, {}).fit(X, y)
    reference.set_params(param_grid={'leaf__estimator': [replacement]})

    def score(actual, predicted, *, reference):
        if not isinstance(reference, GridSearchCV) or not hasattr(reference, 'classes_'):
            raise TypeError('Expected a fitted search')
        return np.mean(reference.predict(actual[:, None]) == predicted) - .75

    def closure(actual, predicted, *, reference):
        if not isinstance(reference, ClosedSearch):
            raise TypeError('Expected a fitted search')
        return np.mean(reference.predict(actual[:, None]) == predicted) - .75

    def local(actual, predicted, *, reference):
        from sklearn.model_selection import GridSearchCV

        if not isinstance(reference, GridSearchCV):
            raise TypeError('Expected a fitted search')
        return np.mean(reference.predict(actual[:, None]) == predicted) - .75

    metric = {'global': score, 'closure': closure, 'local': local}[scope]
    outer = outer_search(public, replacement, make_scorer(metric, reference=reference))
    with occupied_auxiliary_ids(hasattr(sys, 'monitoring')):
        fit(outer, X, y)
    check_winner(outer, X, y)
    assert public.estimator is tree


@pytest.mark.parametrize('form', ['direct', 'tuple', 'qualified', 'identity', 'classes', 'typed', 'mixed'])
def test_prediction_only_type_check_does_not_require_monitoring(problem, form):
    X, y, tree, public, replacement = problem

    def score(estimator, X, y):
        if isinstance(estimator, GridSearchCV):
            estimator = estimator.best_estimator_
        return np.mean(estimator.predict(X) == y) - .75

    def pair(estimator, X, y):
        if isinstance(estimator, (GridSearchCV, RandomizedSearchCV)):
            estimator = estimator.best_estimator_
        return np.mean(estimator.predict(X) == y) - .75

    def qualified(estimator, X, y):
        if isinstance(estimator, model_selection.GridSearchCV):
            estimator = estimator.best_estimator_
        return np.mean(estimator.predict(X) == y) - .75

    def identity(estimator, X, y):
        if type(estimator) is GridSearchCV:
            estimator = estimator.best_estimator_
        return np.mean(estimator.predict(X) == y) - .75

    def classes(estimator, X, y):
        trial = GridSearchCV(DummyClassifier(), {}, cv=2, n_jobs=1).fit(X, y)
        if len(estimator.classes_) != 2:
            raise ValueError('Expected a binary classifier')
        return np.mean(estimator.predict(X) == y) - trial.best_score_

    def typed(estimator, X, y):
        if isinstance(estimator, GridSearchCV):
            estimator = estimator.best_estimator_
        if len(getattr(estimator, 'classes_', [])) != 2:
            raise ValueError('Expected a binary classifier')
        trial = GridSearchCV(DummyClassifier(), {}, cv=2, n_jobs=1).fit(X, y)
        return np.mean(estimator.predict(X) == y) - trial.best_score_

    def mixed(estimator, X, y):
        if not isinstance(estimator, (GridSearchCV, Pipeline)) or not hasattr(estimator, 'fit'):
            raise TypeError('Expected a fitted search or pipeline')
        return np.mean(estimator.predict(X) == y) - .75

    scorer = dict(direct=score, tuple=pair, qualified=qualified, identity=identity, classes=classes,
                  typed=typed, mixed=mixed)[form]
    outer = outer_search(public, replacement, scorer)
    with occupied_auxiliary_ids(hasattr(sys, 'monitoring')):
        fit(outer, X, y)
    check_winner(outer, X, y)
    assert public.estimator is tree


def test_predictor_used_only_for_comparison_with_private_search(problem):
    X, y, tree, public, replacement = problem

    def score(actual, predicted, *, reference):
        features = actual[:, None]
        local = benchmark(DummyClassifier(), {'leaf__strategy': ['prior']}).fit(features, actual)
        return np.mean(reference.predict(features) == predicted) - local.best_score_

    outer = outer_search(public, replacement, make_scorer(score, reference=public))
    with occupied_auxiliary_ids(True):
        fit(outer, X, y)
    check_winner(outer, X, y)
    assert public.estimator is tree


@pytest.mark.parametrize('form', ['class', 'partial', 'static', 'helper', 'method', 'option', 'delegated',
                                  'property', 'cached-property'])
def test_callback_keeps_prediction_reference_separate_from_factory(problem, form):
    callback = pytest.importorskip('sklearn.callback')
    X, y, tree, public, replacement = problem
    observed = []

    class Compare(callback.FitCallback):
        if form == 'static':
            factory = staticmethod(GridSearchCV)
        elif form in ('property', 'cached-property'):
            @property
            def factory(self):
                return GridSearchCV

            if form == 'cached-property':
                factory = cached_property(factory.fget)
        elif form == 'method':
            def factory(self, *args, **kwargs):
                return GridSearchCV(*args, **kwargs)
        elif form == 'option':
            def factory(self, *args, **kwargs):
                kwargs['cv'] = self.cv
                return GridSearchCV(*args, **kwargs)
        elif form == 'helper':
            @staticmethod
            def factory(*args, **kwargs):
                return GridSearchCV(*args, **kwargs)

        def __init__(self):
            self.reference = public
            self.cv = 2
            if form in ('class', 'partial'):
                self.factory = partial(GridSearchCV) if form == 'partial' else GridSearchCV

        def on_fit_task_begin(self, estimator, context, *, X=None, y=None):
            if context.task_name == 'candidate-split-evaluation':
                local = self.factory(DummyClassifier(), {'strategy': ['prior']}, cv=2, n_jobs=1)
                local.fit(X, y)
                observed.append(np.mean(self.reference.predict(X) == y) - local.best_score_)

    class Delegating(Compare):
        def compare(self, X, y):
            local = GridSearchCV(DummyClassifier(), {'strategy': ['prior']}, cv=2, n_jobs=1)
            local.fit(X, y)
            observed.append(np.mean(self.reference.predict(X) == y) - local.best_score_)

        def on_fit_task_begin(self, estimator, context, *, X=None, y=None):
            if context.task_name == 'candidate-split-evaluation':
                self.compare(X, y)

    def score(actual, predicted):
        return np.mean(actual == predicted) - .75

    outer = outer_search(public, replacement, make_scorer(score))
    outer.set_callbacks(Delegating() if form == 'delegated' else Compare())
    with occupied_auxiliary_ids(hasattr(sys, 'monitoring')):
        fit(outer, X, y)
    check_winner(outer, X, y)
    assert public.estimator is tree and observed == [.25] * 4


@pytest.mark.parametrize('kind', ['method', 'property', 'cached', 'saved', 'parent-property', 'indirect',
                                   'lookup', 'callable-property'])
@pytest.mark.parametrize('whole', [False, True])
def test_callback_inherited_factory_keeps_implicit_receiver(problem, kind, whole):
    callback = pytest.importorskip('sklearn.callback')
    X, y, tree, public, replacement = problem

    completed = []

    class Parent(callback.FitCallback):
        def __init__(self, template):
            self.template = template

        def build(self, grid):
            return GridSearchCV(self.template, grid, cv=2, n_jobs=1)

        @property
        def pipeline(self):
            return self.template

        def run(self, X, y):
            leaf = FrozenEstimator(DummyClassifier().fit(X, y))
            grid = {'leaf' if whole else 'leaf__estimator': [leaf]}
            self.build(grid).fit(X, y)

    class CallableProperty(Parent):
        @property
        def factory(self):
            return lambda grid: GridSearchCV(self.template, grid, cv=2, n_jobs=1)

    class Direct(CallableProperty):
        def on_fit_task_begin(self, estimator, context, *, X=None, y=None):
            if context.task_name == 'candidate-split-evaluation':
                leaf = FrozenEstimator(DummyClassifier().fit(X, y))
                grid = {'leaf' if whole else 'leaf__estimator': [leaf]}
                try:
                    super().factory(grid).fit(X, y)
                except ValueError:
                    pass
                else:
                    completed.append(True)

    class Lookup(Parent):
        def on_fit_task_begin(self, estimator, context, *, X=None, y=None):
            if context.task_name == 'candidate-split-evaluation':
                try:
                    getattr(super(), 'run')(X, y)
                except ValueError:
                    pass
                else:
                    completed.append(True)

    class Compare(Parent):
        if kind == 'method':
            def factory(self, grid):
                return super().build(grid)
        else:
            @property
            def factory(self):
                return super().build

            if kind == 'cached':
                factory = cached_property(factory.fget)

        def on_fit_task_begin(self, estimator, context, *, X=None, y=None):
            if context.task_name == 'candidate-split-evaluation':
                leaf = FrozenEstimator(DummyClassifier().fit(X, y))
                grid = {'leaf' if whole else 'leaf__estimator': [leaf]}
                try:
                    self.factory(grid).fit(X, y)
                except ValueError:
                    pass
                else:
                    completed.append(True)

    class Saved(Parent):
        def on_fit_task_begin(self, estimator, context, *, X=None, y=None):
            if context.task_name == 'candidate-split-evaluation':
                leaf = FrozenEstimator(DummyClassifier().fit(X, y))
                grid = {'leaf' if whole else 'leaf__estimator': [leaf]}
                build = super().build
                try:
                    build(grid).fit(X, y)
                except ValueError:
                    pass
                else:
                    completed.append(True)

    class Delegated(Parent):
        def on_fit_task_begin(self, estimator, context, *, X=None, y=None):
            if context.task_name == 'candidate-split-evaluation':
                leaf = FrozenEstimator(DummyClassifier().fit(X, y))
                grid = {'leaf' if whole else 'leaf__estimator': [leaf]}
                parent = super()
                trial = (parent.build(grid) if kind == 'indirect' else
                         GridSearchCV(parent.pipeline, grid, cv=2, n_jobs=1))
                try:
                    trial.fit(X, y)
                except ValueError:
                    pass
                else:
                    completed.append(True)

    outer = outer_search(public, replacement, 'accuracy')
    observer = {'saved': Saved, 'indirect': Delegated, 'parent-property': Delegated,
                'lookup': Lookup, 'callable-property': Direct}.get(kind, Compare)
    outer.set_callbacks(observer(Pipeline([('leaf', public)])))
    if whole and monitor_available():
        fit(outer, X, y)
        assert completed == [True] * 4
        for key in ('split0_test_score', 'split1_test_score', 'mean_test_score'):
            np.testing.assert_array_equal(outer.cv_results_[key], [.75, 1.])
        assert outer.best_index_ == 1
    else:
        check_refusal(outer, X, y)
        assert not completed
    assert public.estimator is tree


@pytest.mark.parametrize('via_class', [False, True])
def test_callback_search_uses_template_outside_instance_dictionary(problem, via_class):
    callback = pytest.importorskip('sklearn.callback')
    X, y, tree, public, replacement = problem
    template = Pipeline([('leaf', public)])

    class Compare(callback.FitCallback):
        if via_class:
            retained = template

            @classmethod
            def comparison(cls, grid):
                return GridSearchCV(cls.retained, grid, cv=2, n_jobs=1)
        else:
            @property
            def retained(self):
                return template

            def comparison(self, grid):
                return GridSearchCV(self.retained, grid, cv=2, n_jobs=1)

        def on_fit_task_begin(self, estimator, context, *, X=None, y=None):
            if context.task_name == 'candidate-split-evaluation':
                leaf = FrozenEstimator(DummyClassifier().fit(X, y))
                trial = self.comparison({'leaf__estimator': [leaf]})
                try:
                    trial.fit(X, y)
                except ValueError:
                    pass

    def score(actual, predicted):
        return np.mean(actual == predicted) - .75

    outer = outer_search(public, replacement, make_scorer(score))
    outer.set_callbacks(Compare())
    check_refusal(outer, X, y)
    assert public.estimator is tree


@pytest.mark.parametrize('whole', [True, False])
@pytest.mark.parametrize('route', ['direct', 'delegate', 'name', 'operator'])
def test_callback_passes_a_builder_and_template_to_a_helper(problem, route, whole):
    callback = pytest.importorskip('sklearn.callback')
    X, y, tree, public, replacement = problem

    class Comparison:
        def __init__(self, model):
            self.model = model

        def compare(self, X):
            return _comparison_prediction(self.model, X, whole)

    def evaluate(builder, model, X):
        return builder(model).compare(X)

    class Compare(callback.FitCallback):
        def __init__(self, builder, template):
            self.builder = builder
            self.template = template
            self.action = 'compare'
            self.select = attrgetter(self.action)

        def compare(self, X):
            return _comparison_prediction(self.template, X, whole)

        if route == 'name':
            def on_fit_task_begin(self, estimator, context, *, X=None, y=None):
                if context.task_name == 'candidate-split-evaluation':
                    getattr(self, self.action)(X)
        elif route == 'operator':
            def on_fit_task_begin(self, estimator, context, *, X=None, y=None):
                if context.task_name == 'candidate-split-evaluation':
                    self.select(self)(X)
        elif route == 'delegate':
            def on_fit_task_begin(self, estimator, context, *, X=None, y=None):
                if context.task_name == 'candidate-split-evaluation':
                    evaluate(self.builder, self.template, X)
        else:
            def on_fit_task_end(self, estimator, context, *, X=None, y=None):
                if context.task_name == 'candidate-split-evaluation':
                    self.builder(self.template).compare(X)

    def score(actual, predicted):
        return np.mean(actual == predicted) - .75

    outer = outer_search(public, replacement, make_scorer(score))
    outer.set_callbacks(Compare(Comparison, Pipeline([('leaf', public)])))
    if whole and monitor_available():
        fit(outer, X, y)
        check_winner(outer, X, y)
    else:
        check_refusal(outer, X, y)
    assert public.estimator is tree


@pytest.mark.parametrize('route', ['partial', 'keyword', 'options', 'score', 'constructor'])
def test_callback_forwards_search_constructor_and_template(problem, route):
    callback = pytest.importorskip('sklearn.callback')
    X, y, tree, public, replacement = problem

    def build(cls, *args, **kwargs):
        return cls(*args, **kwargs)

    def build_from_option(*args, cls, **kwargs):
        return cls(*args, **kwargs)

    class Comparison:
        def __init__(self, template, grid):
            self.search = GridSearchCV(template, grid, cv=2, n_jobs=1)

    class Compare(callback.FitCallback):
        def __init__(self):
            self.template = Pipeline([('leaf', public)])
            if route == 'options':
                self.options = dict(factory=GridSearchCV, cv=2, n_jobs=1)
            elif route == 'partial':
                self.factory = partial(build, GridSearchCV)
            elif route == 'keyword':
                self.factory = partial(build_from_option, cls=GridSearchCV)
            elif route == 'constructor':
                self.factory = Comparison

        def score(self, model, grid, X, y):
            return GridSearchCV(model, grid, cv=2, n_jobs=1).fit(X, y).best_score_

        def on_fit_task_begin(self, estimator, context, *, X=None, y=None):
            if context.task_name == 'candidate-split-evaluation':
                grid = {'leaf__estimator': [FrozenEstimator(DummyClassifier().fit(X, y))]}
                if route == 'score':
                    try:
                        self.score(self.template, grid, X, y)
                    except ValueError:
                        pass
                    return
                if route == 'constructor':
                    trial = self.factory(self.template, grid).search
                elif route == 'options':
                    options = self.options.copy()
                    factory = options.pop('factory')
                    trial = factory(self.template, grid, **options)
                else:
                    trial = self.factory(self.template, grid, cv=2, n_jobs=1)
                try:
                    trial.fit(X, y)
                except ValueError:
                    pass

    def score(actual, predicted):
        return np.mean(actual == predicted) - .75

    outer = outer_search(public, replacement, make_scorer(score))
    outer.set_callbacks(Compare())
    check_refusal(outer, X, y)
    assert public.estimator is tree


@pytest.mark.parametrize('whole', [False, True])
def test_fold_callback_uses_a_comparison_through_local_argument(problem, whole):
    callback = pytest.importorskip('sklearn.callback')
    X, y, tree, public, replacement = problem
    comparison = benchmark(public, {'leaf' if whole else 'leaf__estimator': [replacement]})
    reader = locals

    class Compare(callback.FitCallback):
        def on_fit_task_begin(self, estimator, context, *, X=None, y=None):
            if context.task_name == 'candidate-split-evaluation':
                needed = reader()['estimator'].reference
                try:
                    needed.fit(X, y)
                except ValueError:
                    if whole:
                        raise

    outer = outer_search(public, replacement, 'accuracy')
    outer.reference = comparison
    outer.set_callbacks(Compare())
    if whole and monitor_available():
        fit(outer, X, y)
        for key in ('split0_test_score', 'split1_test_score', 'mean_test_score'):
            np.testing.assert_array_equal(outer.cv_results_[key], [.75, 1.])
        assert outer.best_index_ == 1
    else:
        check_refusal(outer, X, y)
    assert public.estimator is tree


@pytest.mark.parametrize('occupied', [False, True])
def test_fold_callback_selects_a_comparison_on_its_search_argument(problem, occupied):
    callback = pytest.importorskip('sklearn.callback')
    X, y, tree, public, replacement = problem
    comparison = benchmark(public, {'leaf': [replacement]})
    seen = []

    class Compare(callback.FitCallback):
        def on_fit_task_begin(self, estimator, context, *, X=None, y=None):
            if context.task_name == 'candidate-split-evaluation':
                seen.append(id(estimator))
                estimator.reference.fit(X, y)

    def accuracy(actual, predicted):
        return np.mean(actual == predicted) - .75

    outer = outer_search(public, replacement, make_scorer(accuracy))
    outer.reference = comparison
    outer.set_callbacks(Compare())
    with occupied_auxiliary_ids(occupied):
        if occupied or not hasattr(sys, 'monitoring'):
            check_refusal(outer, X, y)
            assert seen == [] and not hasattr(comparison, 'cv_results_')
        else:
            fit(outer, X, y)
            check_winner(outer, X, y)
            assert seen == [id(outer)] * 4 and hasattr(comparison, 'cv_results_')
    assert public.estimator is tree


def test_serial_scorer_retains_native_frozen_assignment(problem):
    X, y, tree, public, replacement = problem
    comparison = benchmark(public, {'leaf__estimator': [replacement]})

    def score(actual, predicted, *, baseline):
        baseline.fit(actual[:, None], actual)
        return np.mean(actual == predicted) - baseline.best_score_

    outer = outer_search(public, replacement, make_scorer(score, baseline=comparison), jobs=1)
    fit(outer, X, y)
    for key in ('split0_test_score', 'split1_test_score', 'mean_test_score'):
        np.testing.assert_array_equal(outer.cv_results_[key], [0., 0.])
    assert outer.best_index_ == 0 and public.estimator is replacement


@pytest.mark.parametrize('nested_write', [False, True])
def test_one_metric_can_change_the_benchmark_used_by_the_next(problem, nested_write):
    X, y, tree, public, replacement = problem
    initial = {'leaf': [replacement]}
    comparison = benchmark(public, initial)
    grid = {'leaf__estimator' if nested_write else 'leaf': [replacement]}

    def configure(actual, predicted, *, baseline):
        baseline.set_params(param_grid=grid)
        return 0.

    def measure(actual, predicted, *, baseline):
        baseline.fit(actual[:, None], actual)
        return np.mean(actual == predicted) - baseline.best_score_

    def restore(actual, predicted, *, baseline):
        baseline.set_params(param_grid=initial)
        return 0.

    scoring = {name: make_scorer(metric, baseline=comparison) for name, metric in
               [('configure', configure), ('measure', measure), ('restore', restore)]}
    outer = outer_search(public, replacement, scoring)
    outer.refit = 'measure'
    if nested_write:
        check_refusal(outer, X, y)
    else:
        fit(outer, X, y)
        np.testing.assert_array_equal(outer.cv_results_['mean_test_measure'], [0., .25])
        assert outer.best_index_ == 1
    assert public.estimator is tree


@pytest.mark.parametrize('nested_write', [False, True])
@pytest.mark.parametrize('sample_aligned', [False, True])
def test_callback_uses_search_supplied_through_metadata_alias(problem, nested_write, sample_aligned):
    callback = pytest.importorskip('sklearn.callback')
    from sklearn import config_context

    class Compare(callback.FitCallback):
        def on_fit_task_begin(self, estimator, context, *, X=None, y=None, baseline=None):
            if context.task_name == 'candidate-split-evaluation':
                selected = baseline[0] if sample_aligned else baseline
                if selected is not None:
                    selected.fit(X, y)

    X, y, tree, public, replacement = problem
    external = FrozenEstimator(tree)
    row = {'leaf__estimator' if nested_write else 'leaf': [replacement]}
    comparison = benchmark(external, row)
    metadata = [None] * 16 + [comparison] * 16 if sample_aligned else comparison
    def gain(actual, predicted):
        return np.mean(actual == predicted) - .75
    with config_context(enable_metadata_routing=True), parallel_config(backend='threading'):
        observer = Compare()
        if not hasattr(observer, 'set_on_fit_task_begin_request'):
            pytest.skip('callback metadata routing is unavailable')
        observer.set_on_fit_task_begin_request(baseline='supplied_comparison')
        outer = outer_search(public, replacement, make_scorer(gain)).set_callbacks(observer)
        if nested_write:
            with pytest.raises(ValueError, match='shared FrozenEstimator'):
                fit_shared_fold_search(outer, X, y, supplied_comparison=metadata)
            assert not hasattr(outer, 'cv_results_')
        else:
            fit_shared_fold_search(outer, X, y, supplied_comparison=metadata)
            check_winner(outer, X, y)
    assert external.estimator is public.estimator is tree


@pytest.mark.parametrize('whole', [True, False])
@pytest.mark.parametrize('shared', [True, False])
def test_cached_callback_depth_can_fit_a_retained_pipeline(problem, whole, shared):
    callback = pytest.importorskip('sklearn.callback')
    X, y, tree, public, replacement = problem
    held = public if shared else FrozenEstimator(tree)
    calls = []
    caller = threading.get_ident()

    class Compare(callback.FitCallback, getattr(callback, 'AutoPropagatedCallbackMixin', object)):
        def __init__(self, template):
            self.template = template

        @cached_property
        def max_propagation_depth(self):
            if threading.get_ident() == caller:
                # A structural protocol check can read the property
                # during outer setup, before the first fold is submitted.
                return 0
            calls.append(threading.get_ident())
            trial = GridSearchCV(self.template, {'leaf' if whole else 'leaf__estimator': [replacement]},
                                 cv=2, n_jobs=1, error_score=1.)
            try:
                return int(trial.fit(X, y).best_score_ > .9)
            except ValueError:
                return 0

        def on_fit_task_begin(self, estimator, context, *, X=None, y=None):
            if threading.get_ident() != caller and not calls:
                # Compute the actual policy on first worker use.
                vars(self).pop('max_propagation_depth', None)

    def gain(actual, predicted):
        return np.mean(actual == predicted) - .75

    outer = outer_search(public, replacement, make_scorer(gain))
    outer.set_callbacks(Compare(Pipeline([('leaf', held)])))
    if whole and monitor_available():
        fit(outer, X, y)
        check_winner(outer, X, y)
        assert len(calls) == 1 and calls[0] != threading.get_ident()
    else:
        check_refusal(outer, X, y)
    assert held.estimator is public.estimator is tree


@pytest.mark.parametrize('form', ['hash', 'eq', 'descriptor', 'cached', 'passive'])
def test_callback_metaclass_descriptor_checked_before_lookup(problem, form):
    from dwd import _threaded_pipeline as threaded

    callback = pytest.importorskip('sklearn.callback')
    X, y, tree, public, replacement = problem
    caller = threading.get_ident()
    reads = []

    def read(cls):
        if threading.get_ident() != caller:
            reads.append(cls)
            cls.comparison.fit(X, y)
        return lambda: type.__hash__(cls)

    class Descriptor:
        def __get__(self, cls, owner):
            return read(cls)

    class Meta(type):
        if form == 'eq':
            __hash__ = type.__hash__

            @property
            def __eq__(cls):
                read(cls)
                return lambda other: cls is other
        elif form == 'descriptor':
            __hash__ = Descriptor()
        elif form == 'cached':
            __hash__ = cached_property(read)
        elif form == 'passive':
            @property
            def __hash__(cls):
                reads.append(cls)
                return lambda: type.__hash__(cls)
        else:
            __hash__ = property(read)

    class Handler(metaclass=Meta):
        comparison = benchmark(public, {'leaf__estimator': [replacement]})

        def __call__(self, estimator, context):
            pass

        def __hash__(self):
            return hash(type(self)) + (type(self) == object)

    class Observer(callback.FitCallback):
        def on_fit_task_begin(self, estimator, context):
            pass

    if form == 'passive':
        threaded._check_hook_class(Handler)
    elif form == 'cached':
        # A class namespace cannot store a cached_property result.
        # Check the preflight independently of the native storage error.
        with pytest.raises(ValueError, match='shared FrozenEstimator'):
            threaded._check_hook_class(Handler)
    else:
        observer = Observer()
        observer.on_fit_task_end = Handler()
        outer = outer_search(public, replacement, 'accuracy').set_callbacks(observer)
        check_refusal(outer, X, y)
    assert not reads
    assert public.estimator is tree


@pytest.mark.parametrize('kind', [tuple, list])
def test_callback_lookup_resolves_only_present_sequence_entries(kind):
    from dwd import _threaded_pipeline as threaded

    def select(items, index):
        return items[index]

    ops = threaded._scoring_grid_instructions(select.__code__)
    choices = kind([object(), object()])
    for i in (-2, -1, 0, 1):
        assert threaded._metadata_result(select, {'items': choices, 'index': i}, ops) is choices[i]
    for i in (-3, 2):
        assert threaded._metadata_result(select, {'items': choices, 'index': i}, ops) is threaded._MISSING


def test_metadata_field_does_not_run_class_lookup():
    from dwd import _threaded_pipeline as threaded

    seen = []

    class Meta(type):
        def __getattribute__(cls, name):
            seen.append(name)
            return super().__getattribute__(name)

    class State(metaclass=Meta):
        pass

    state = State()
    state.inner = object()
    seen.clear()
    assert threaded._passive_metadata_field(state, 'inner') is state.inner
    assert not seen


def test_metadata_shared_path_is_processed_once_per_selection(monkeypatch):
    from dwd import _threaded_pipeline as threaded

    class State:
        pass

    def leaf():
        return None

    root = leaf
    depth = 10
    for i in range(depth):
        node = State()
        node.inner, node.key = root, str(i)
        root = node
    calls = []
    field = threaded._metadata_field

    def count(value, key):
        calls.append(key)
        return field(value, key)

    def redirect(value):
        if type(value) is State:
            yield frozenset((value.key,)), (value.inner,)

    monkeypatch.setattr(threaded, '_metadata_field', count)
    monkeypatch.setattr(threaded, '_metadata_redirects', redirect)
    selected = list(threaded._metadata_selections(root, set(), (('field', 'inner'),) * depth))
    assert len(selected) == 1 and selected[0] is leaf
    assert len(calls) <= depth * (depth + 2)


@pytest.mark.parametrize('extension', [
    'signature', 'partial', 'hash', 'key', 'constructor', 'class-getter', 'callable-signature',
    'wrapped-call', 'name', 'fallback-name', 'inherited-partial', 'partial-attribute', 'metaclass',
    'missing-signature', 'missing-wrapper', 'public-target', 'stored-wrapper', 'stored-target',
    'dynamic-fallback', 'class-wrapper', 'class-target', 'closure-target', 'dynamic-wrapper', 'bare', 'closure-wrapper',
    'descriptor-wrapper', 'mapping-wrapper', 'passive-wrapper', 'passive-partial', 'nested-constructor',
    'attribute-wrapper', 'backed-wrapper', 'variadic-wrapper', 'partial-getter', 'table-lookup',
    'direct-dict', 'lookup-argument', 'nested-table', 'nested-attribute', 'dict-get', 'two-lookups', 'table-get',
    'passive-cycle', 'passive-inner', 'passive-depth', 'passive-vars',
    'redirected', 'passive-default', 'passive-local',
    'redirected-target', 'redirected-distinct', 'passive-redirected',
    'redirected-field', 'redirected-field-distinct', 'passive-redirected-field',
    'redirected-table', 'redirected-table-distinct', 'passive-redirected-table',
    'redirected-class', 'redirected-class-distinct', 'passive-redirected-class',
    'redirected-default', 'redirected-closure', 'redirected-return',
    'redirected-holder', 'passive-redirected-holder',
    'passive-redirected-default', 'passive-redirected-closure', 'passive-redirected-return',
    'dict-miss', 'dict-hit', 'passive-dict-miss', 'passive-dict-hit',
    'field-after-lookup', 'nested-keys', 'loop-lookup', 'saved-lookup',
    'passive', 'passive-type', 'passive-tuple', 'passive-getattr', 'passive-meta',
])
def test_callback_hook_metadata_precedes_native_delivery(problem, extension):
    callback = pytest.importorskip('sklearn.callback')
    if extension == 'key':
        from sklearn.callback import _callback_context
        if not hasattr(_callback_context, 'CALLBACK_NOT_ROUTED_PARAMS'):
            pytest.skip('this sklearn version caches the bound hook directly')
    X, y, tree, public, replacement = problem
    caller = threading.get_ident()
    events = []

    class Handler:
        def __init__(self):
            self.comparison = benchmark(public, {'leaf__estimator': [replacement]})

        def __call__(self, estimator, context):
            events.append('call')

        @property
        def __signature__(self):
            events.append('signature')
            return signature(self.__call__)

        def __hash__(self):
            events.append('hash')
            return object.__hash__(self)

    class Signature(Handler):
        @property
        def __signature__(self):
            if threading.get_ident() != caller:
                self.comparison.fit(X, y)
            return signature(self.__call__)

    class CallableSignature:
        __init__ = Handler.__init__
        __call__ = Handler.__call__
        __signature__ = Signature.__signature__.fget

    class Unbound(Handler):
        @property
        def __signature__(self):
            if threading.get_ident() != caller:
                self.comparison.fit(X, y)
            return signature(Handler.__call__)

    class Wrapped:
        @wraps(Unbound())
        def __call__(self, estimator, context):
            pass

    class Named:
        def __init__(self):
            self.comparison = benchmark(public, {'leaf__estimator': [replacement]})

        @property
        def __name__(self):
            if threading.get_ident() != caller:
                self.comparison.fit(X, y)
            return 'end'

        def __call__(self, estimator, context):
            pass

    class FallbackName(Named):
        @property
        def __signature__(self):
            return None

    class InheritedPartial(partial):
        pass

    class MissingSignature(Handler):
        __wrapped__ = Signature()

        @property
        def __signature__(self):
            raise AttributeError

    class MissingWrapper(Named):
        @property
        def __wrapped__(self):
            raise AttributeError

    class DynamicFallback(Named):
        __wrapped__ = Handler()

        def __getattr__(self, name):
            if name == '__signature__':
                return None
            raise AttributeError(name)

    class Bare:
        comparison = benchmark(public, {'leaf__estimator': [replacement]})
        __signature__ = Signature.__signature__
        __call__ = Handler.__call__

    class DynamicWrapper:
        inner = Bare()
        __call__ = Handler.__call__

        def __getattr__(self, name):
            if name == '__wrapped__':
                return self.inner
            raise AttributeError(name)

    retained = Bare()

    class ClosureTarget(partial):
        @property
        def func(self):
            return retained

    class PublicTarget(partial):
        func = Signature()

    class StoredWrapper:
        def __init__(self):
            self.inner = Signature()

        @property
        def __wrapped__(self):
            return self.inner

        def __call__(self, estimator, context):
            pass

    class StoredTarget(partial):
        inner = Signature()

        @property
        def func(self):
            return self.inner

    class ClassTarget(partial):
        inner = Bare()

        @property
        def func(self):
            return self.inner

    class ClassWrapper(StoredWrapper):
        def __init__(self):
            self.inner = Bare()

    class GetInner:
        def __get__(self, instance, owner):
            return instance.inner

    class DescriptorWrapper(ClassWrapper):
        __wrapped__ = GetInner()

    class MappingWrapper:
        __call__ = Handler.__call__
        targets = {'end': (Bare(),)}

        @property
        def __wrapped__(self):
            return self.targets['end'][0]

    class PassiveWrapper:
        __call__ = Handler.__call__

        def __init__(self):
            self.inner = Handler()

        @property
        def __wrapped__(self):
            events.append('wrapped')
            return self.inner

        def __hash__(self):
            events.append('hash')
            return object.__hash__(self)

    class PassiveCycle(PassiveWrapper):
        def __init__(self):
            super().__init__()
            self.again = self

        @property
        def __wrapped__(self):
            events.append('wrapped')
            return getattr(self.again, 'inner')

    class PassivePartial(partial):
        def __hash__(self):
            events.append('hash')
            return object.__hash__(self)

    held = FrozenEstimator(tree) if extension.endswith('-distinct') else public
    existing = benchmark(held, {'leaf__estimator': [replacement]})

    class Captured:
        __call__ = Handler.__call__

        @property
        def __signature__(self):
            if threading.get_ident() != caller:
                existing.fit(X, y)
            return signature(self.__call__)

    class ClosureWrapper(StoredWrapper):
        def __init__(self):
            self.inner = Captured()

    class PassiveInner(PassiveWrapper):
        def __init__(self):
            super().__init__()
            self.inner.inner = Captured()

        __wrapped__ = property(lambda self: getattr(self, 'inner'))

    class PassiveNested(PassiveInner):
        def __init__(self):
            super().__init__()
            self.state = SimpleNamespace(inner=self.inner)

        __wrapped__ = property(lambda self: getattr(self.state, 'inner'))

    class PassiveVars(PassiveInner):
        __wrapped__ = property(lambda self: vars(self)['inner'])

    class PassiveDefault(PassiveInner):
        __wrapped__ = property(lambda self: getattr(self, 'inner', None))

    class PassiveLocal(PassiveInner):
        @property
        def __wrapped__(self):
            result = getattr(self, 'inner')
            return result

    class BackedWrapper(StoredWrapper):
        def __init__(self):
            self._inner = Captured()

        @property
        def inner(self):
            return self._inner

    class AttributeWrapper(ClosureWrapper):
        @property
        def __wrapped__(self):
            return getattr(self, 'inner')

    class VariadicGetter:
        def __get__(self, *args):
            return args[0].inner

    class VariadicWrapper(ClosureWrapper):
        __wrapped__ = VariadicGetter()

    def provide(key, wrapper):
        return getattr(wrapper, key)

    class PartialGetter(ClosureWrapper):
        __wrapped__ = property(partial(provide, 'inner'))

    class TableLookup(ClosureWrapper):
        @property
        def __wrapped__(self):
            return vars(self)['inner']

    class DirectDictionary(ClosureWrapper):
        __wrapped__ = property(lambda self: self.__dict__['inner'])

    class DictionaryGet(ClosureWrapper):
        __wrapped__ = property(lambda self: self.__dict__.get('inner'))

    class ArgumentLookup:
        def __get__(self, *args):
            return getattr(args[0], 'inner')

    class SelectedArgument(ClosureWrapper):
        __wrapped__ = ArgumentLookup()

    class NestedTable:
        __call__ = Handler.__call__

        def __init__(self):
            self.state = SimpleNamespace(inner=Captured())

        __wrapped__ = property(lambda self: vars(self.state)['inner'])

    class NestedAttribute(NestedTable):
        __wrapped__ = property(lambda self: getattr(self.state, 'inner'))

    class Redirected(NestedAttribute):
        def __init__(self):
            class State:
                def __init__(self):
                    self.inner = Handler()
                    self.state = Captured()

                def __getattribute__(self, name):
                    return object.__getattribute__(self, 'state' if name == 'inner' else name)

            self.state = State()

    class RedirectedTarget(NestedAttribute):
        def __hash__(self):
            events.append('hash')
            return object.__hash__(self)

        def __init__(self):
            class Quiet:
                __call__ = Handler.__call__

                @property
                def __signature__(self):
                    events.append('signature')
                    return signature(self.__call__)

            class State:
                def __init__(self):
                    self.inner = Quiet()
                    self.target = Quiet() if extension.startswith('passive') else Captured()

                def __getattribute__(self, name):
                    return object.__getattribute__(self, 'target' if name == 'inner' else name)

            self.state = State()

    class RedirectedField(RedirectedTarget):
        __wrapped__ = property(lambda self: self.state.inner)

    class RedirectedTable(RedirectedTarget):
        def __init__(self):
            super().__init__()
            primary = self.state.target
            shadow = self.state.__dict__['inner']

            class State:
                def __init__(self):
                    self.inner = shadow
                    self.targets = {'active': (Captured(), primary), 'inactive': Captured()}

                def __getattribute__(self, name):
                    if name == 'inner':
                        return object.__getattribute__(self, 'targets')['active'][-1]
                    return object.__getattribute__(self, name)

            self.state = State()

    class RedirectedClass(RedirectedTarget):
        def __init__(self):
            super().__init__()
            primary = self.state.target

            class Meta(type):
                def __getattr__(cls, key):
                    if key == 'inner':
                        return cls.target
                    raise AttributeError(key)

            class State(metaclass=Meta):
                target = primary

            self.state = State

    class RedirectedBinding(RedirectedTarget):
        def __init__(self):
            super().__init__()
            primary = self.state.target
            shadow = self.state.__dict__['inner']
            key = 'target'
            holder = SimpleNamespace(active=primary)

            class State:
                def __init__(self):
                    self.inner = shadow
                    self.target = primary

                if extension.endswith('-default'):
                    def __getattribute__(self, name, field='target'):
                        return object.__getattribute__(self, field if name == 'inner' else name)
                elif extension.endswith('-closure'):
                    def __getattribute__(self, name):
                        return object.__getattribute__(self, key if name == 'inner' else name)
                elif extension.endswith('-holder'):
                    def __getattribute__(self, name):
                        return holder.active if name == 'inner' else object.__getattribute__(self, name)
                else:
                    def __getattribute__(self, name):
                        return primary if name == 'inner' else object.__getattribute__(self, name)

            self.state = State()

    class DictChoice(PassiveWrapper):
        def __init__(self):
            selected, unused = ((Handler(), Captured()) if extension.startswith('passive')
                                else (Captured(), Handler()))
            if extension.endswith('miss'):
                self.state = {'inner': unused}
                self.other = {'inner': selected}
            else:
                self.state = {'chosen': {'inner': selected}}
                self.other = {'inner': unused}

        @property
        def __wrapped__(self):
            return self.state.get('chosen', self.other)['inner']

    class TableGet(NestedTable):
        def __init__(self):
            self.state = {'inner': Captured()}

        __wrapped__ = property(lambda self: self.state.get('inner'))

    class TwoLookups(NestedTable):
        __wrapped__ = property(lambda self: getattr(getattr(self, 'state'), 'inner'))

    class SelectedField(NestedTable):
        __wrapped__ = property(lambda self: getattr(self, 'state').inner)

    class NestedKeys(TableGet):
        __wrapped__ = property(lambda self: vars(self)['state']['inner'])

    class LoopLookup(NestedTable):
        def __init__(self):
            self.state = SimpleNamespace(state=Captured())

        @property
        def __wrapped__(self):
            node = self
            for _ in range(2):
                node = getattr(node, 'state')
            return node

    class SavedLookup(LoopLookup):
        @property
        def __wrapped__(self):
            lookup = getattr
            return lookup(lookup(self, 'state'), 'state')

    class PartialAttribute(partial):
        @property
        def func(self):
            if threading.get_ident() != caller:
                self.comparison.fit(X, y)
            return super().func

    if extension == 'callable-signature':
        try:
            signature(CallableSignature())
        except TypeError:
            pytest.skip('this interpreter does not call a signature provider')

    class Hash(Handler):
        def __hash__(self):
            if threading.get_ident() != caller:
                self.comparison.fit(X, y)
            return object.__hash__(self)

    class Key(Handler):
        @property
        def __func__(self):
            if threading.get_ident() != caller:
                self.comparison.fit(X, y)
            return self

    class Constructor(Handler):
        def __init__(self):
            super().__init__()
            if threading.get_ident() != caller:
                self.comparison.fit(X, y)

        def __hash__(self):
            type(self)()
            return object.__hash__(self)

    class ConstructsInner(Handler):
        def __init__(self):
            self.inner = Constructor()

        def __hash__(self):
            type(self.inner)()
            return object.__hash__(self)

    class_of = attrgetter('__class__')

    class ClassGetter:
        __call__ = Handler.__call__

        def __init__(self):
            self.comparison = benchmark(public, {'leaf__estimator': [replacement]})
            if threading.get_ident() != caller:
                self.comparison.fit(X, y)

        def __hash__(self):
            class_of(self)()
            return 1

    class Meta(type):
        def __hash__(cls):
            if threading.get_ident() != caller:
                cls.comparison.fit(X, y)
            return type.__hash__(cls)

    class HashClass(Handler, metaclass=Meta):
        comparison = benchmark(public, {'leaf__estimator': [replacement]})

        def __hash__(self):
            return hash(type(self))

    class PassiveType(Handler):
        def __hash__(self):
            events.append('hash')
            return hash(type(self))

    class PassiveMeta(type):
        def __hash__(cls):
            return type.__hash__(cls)

    class PassiveClass(PassiveType, metaclass=PassiveMeta):
        pass

    class PassiveTuple(Handler):
        def __hash__(self):
            events.append('hash')
            return hash((type(self), id(self)))

    class PassiveGetattr(Handler):
        def __hash__(self):
            events.append('hash')
            return getattr(self, 'tag', 0)

    class Observer(callback.FitCallback):
        def on_fit_task_begin(self, estimator, context):
            pass

    def search():
        observer = Observer()
        kinds = {'signature': Signature, 'hash': Hash, 'key': Key, 'constructor': Constructor,
                 'class-getter': ClassGetter, 'callable-signature': CallableSignature, 'wrapped-call': Wrapped,
                 'name': Named, 'fallback-name': FallbackName, 'passive': Handler, 'passive-type': PassiveType,
                 'passive-tuple': PassiveTuple, 'passive-getattr': PassiveGetattr, 'metaclass': HashClass,
                 'passive-meta': PassiveClass, 'missing-signature': MissingSignature,
                 'missing-wrapper': MissingWrapper, 'stored-wrapper': StoredWrapper,
                 'class-wrapper': ClassWrapper, 'dynamic-fallback': DynamicFallback, 'dynamic-wrapper': DynamicWrapper,
                 'bare': Bare, 'closure-wrapper': ClosureWrapper, 'descriptor-wrapper': DescriptorWrapper,
                 'mapping-wrapper': MappingWrapper, 'passive-wrapper': PassiveWrapper,
                 'nested-constructor': ConstructsInner, 'attribute-wrapper': AttributeWrapper,
                 'backed-wrapper': BackedWrapper, 'variadic-wrapper': VariadicWrapper,
                 'partial-getter': PartialGetter, 'table-lookup': TableLookup,
                 'direct-dict': DirectDictionary, 'lookup-argument': SelectedArgument, 'nested-table': NestedTable,
                 'nested-attribute': NestedAttribute, 'dict-get': DictionaryGet, 'two-lookups': TwoLookups,
                 'table-get': TableGet,
                 'field-after-lookup': SelectedField, 'nested-keys': NestedKeys,
                 'loop-lookup': LoopLookup, 'saved-lookup': SavedLookup,
                 'passive-cycle': PassiveCycle, 'passive-inner': PassiveInner,
                 'redirected': Redirected, 'passive-default': PassiveDefault, 'passive-local': PassiveLocal,
                 'redirected-target': RedirectedTarget, 'passive-redirected': RedirectedTarget,
                 'redirected-distinct': RedirectedTarget,
                 'redirected-field': RedirectedField, 'redirected-field-distinct': RedirectedField,
                 'passive-redirected-field': RedirectedField,
                 'redirected-table': RedirectedTable, 'redirected-table-distinct': RedirectedTable,
                 'passive-redirected-table': RedirectedTable,
                 'redirected-class': RedirectedClass, 'redirected-class-distinct': RedirectedClass,
                 'passive-redirected-class': RedirectedClass,
                 'redirected-default': RedirectedBinding, 'passive-redirected-default': RedirectedBinding,
                 'redirected-closure': RedirectedBinding, 'passive-redirected-closure': RedirectedBinding,
                 'redirected-return': RedirectedBinding, 'passive-redirected-return': RedirectedBinding,
                 'redirected-holder': RedirectedBinding, 'passive-redirected-holder': RedirectedBinding,
                 'dict-miss': DictChoice, 'dict-hit': DictChoice,
                 'passive-dict-miss': DictChoice, 'passive-dict-hit': DictChoice,
                 'passive-depth': PassiveNested, 'passive-vars': PassiveVars}
        if extension == 'passive-partial':
            observer.on_fit_task_end = PassivePartial(Handler())
        elif extension in ('partial', 'inherited-partial'):
            wrapper = partial if extension == 'partial' else InheritedPartial
            observer.on_fit_task_end = wrapper(Signature())
        elif extension in ('public-target', 'stored-target', 'class-target', 'closure-target'):
            wrapper = {'public-target': PublicTarget, 'stored-target': StoredTarget,
                       'class-target': ClassTarget, 'closure-target': ClosureTarget}[extension]
            observer.on_fit_task_end = wrapper(Handler())
        elif extension == 'partial-attribute':
            hook = PartialAttribute(Handler())
            hook.comparison = benchmark(public, {'leaf__estimator': [replacement]})
            observer.on_fit_task_end = hook
        else:
            observer.on_fit_task_end = kinds[extension]()
        return outer_search(public, replacement, 'accuracy').set_callbacks(observer)

    if extension.startswith('passive'):
        with parallel_config(backend='threading'):
            native = search().set_params(error_score=-1.).fit(X, y)
        expected = events.copy()
        assert {'hash', 'signature', 'call'} <= set(expected)
        events.clear()
        outer = search().set_params(error_score=-1.)
        with occupied_auxiliary_ids(hasattr(sys, 'monitoring')):
            fit(outer, X, y)
        assert events == expected
        np.testing.assert_array_equal(outer.cv_results_['mean_test_score'], native.cv_results_['mean_test_score'])
        np.testing.assert_array_equal(outer.cv_results_['mean_test_score'], [.75, 1.])
    else:
        check_refusal(search(), X, y)
    assert held.estimator is public.estimator is tree


@pytest.mark.parametrize('extension', ['max_propagation_depth', '_accept_sample_weight'])
def test_callback_configuration_checked_before_native_read(problem, extension, monkeypatch):
    from sklearn import config_context
    from dwd import _threaded_pipeline as threaded

    callback = pytest.importorskip('sklearn.callback')
    if extension == '_accept_sample_weight' and not hasattr(callback.FitCallback, extension):
        pytest.skip('per-callback manual sample weights are unavailable')
    X, y, _, _, _ = problem
    caller = threading.get_ident()
    events = []

    def record(kind, hook=None):
        worker = threading.get_ident()
        if worker != caller:
            events.append((worker, kind, hook))

    class Observer(callback.FitCallback):
        def on_fit_task_begin(self, estimator, context, **kwargs):
            pass

        def on_fit_task_end(self, estimator, context, **kwargs):
            pass

    if extension == 'max_propagation_depth':
        class Depth(Observer, getattr(callback, 'AutoPropagatedCallbackMixin', object)):
            @property
            def max_propagation_depth(self):
                record('native')
                return 0

        observer = Depth()
    else:
        class Weighted(Observer):
            def _accept_sample_weight(self, hook_name):
                record('native', hook_name)
                return True

        observer = Weighted()

    def search():
        return GridSearchCV(DummyClassifier(), {}, cv=KFold(2), scoring='accuracy', n_jobs=2,
                            pre_dispatch=1, refit=False).set_callbacks(observer)

    weights = np.ones(len(y))
    with config_context(enable_metadata_routing=False), parallel_config(backend='threading'):
        expected_scores = search().fit(X, y, sample_weight=weights).cv_results_['mean_test_score']
        expected_calls = sorted(hook or '' for _, _, hook in events)
        assert expected_calls
        events.clear()
        inspect_extension = threaded._check_callback_extension

        def inspect_then_record(cb, name, hook_name=None):
            inspect_extension(cb, name, hook_name)
            if cb is observer and name == extension:
                record('checked', hook_name)

        monkeypatch.setattr(threaded, '_check_callback_extension', inspect_then_record)
        fitted = fit_shared_fold_search(search(), X, y, sample_weight=weights)
    checked = set()
    for worker, kind, hook in events:
        if kind == 'checked':
            checked.add((worker, hook))
        else:
            assert (worker, hook) in checked
            if extension == '_accept_sample_weight':
                checked.remove((worker, hook))
    assert sorted(hook or '' for _, kind, hook in events if kind == 'native') == expected_calls
    np.testing.assert_array_equal(fitted.cv_results_['mean_test_score'], expected_scores)
    assert fitted.best_index_ == 0


@pytest.mark.parametrize('weight', ['omitted', 'none', 'groups', 'scaler', 'supplied', 'logistic', 'class-weight', 'routed'])
def test_nested_search_inspects_only_a_possible_manual_weight_vote(problem, weight):
    callback = pytest.importorskip('sklearn.callback')
    from sklearn import config_context
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import StandardScaler

    if not hasattr(callback.FitCallback, '_accept_sample_weight'):
        pytest.skip('per-callback manual sample weights are unavailable')
    X, y, tree, public, replacement = problem
    comparison = benchmark(public, {'leaf': [replacement]})
    votes, delivered = [], []

    class Observer(callback.AutoPropagatedCallbackMixin, callback.FitCallback):
        max_propagation_depth = 2

        def _accept_sample_weight(self, hook_name, baseline=comparison):
            votes.append(hook_name)
            return bool(baseline.fit(X, y).best_score_)

        def on_fit_task_begin(self, estimator, context, *, sample_weight=None):
            pass

        def on_fit_task_end(self, estimator, context, *, sample_weight=None):
            if sample_weight is not None:
                delivered.append(tuple(sample_weight))

    def search():
        scaler, observer = StandardScaler(), Observer()
        if weight in ('logistic', 'class-weight'):
            child = LogisticRegression(class_weight='balanced' if weight == 'class-weight' else None)
        else:
            leaf = DummyClassifier()
            if weight == 'routed':
                scaler.set_fit_request(sample_weight='observational_weight')
                leaf.set_fit_request(sample_weight='observational_weight').set_score_request(sample_weight=False)
                observer.set_on_fit_task_begin_request(sample_weight=False)
                observer.set_on_fit_task_end_request(sample_weight='observational_weight')
            child = GridSearchCV(leaf, {}, cv=GroupKFold(2) if weight == 'groups' else 2, n_jobs=1)
        steps = [('scale', scaler), ('model', child)]
        return GridSearchCV(Pipeline(steps), {}, scoring='accuracy', cv=2, n_jobs=2,
                            pre_dispatch=1, refit=False, error_score='raise').set_callbacks(observer)

    params = {'omitted': {}, 'none': {'model__sample_weight': None},
              'groups': {'model__groups': np.arange(len(y))},
              'scaler': {'scale__sample_weight': np.ones(len(y))}, 'logistic': {}, 'class-weight': {},
              'routed': {'observational_weight': np.arange(1., len(y) + 1)},
              'supplied': {'model__sample_weight': np.ones(len(y))}}[weight]
    actual_weight = weight in ('supplied', 'class-weight', 'scaler')
    with config_context(enable_metadata_routing=weight == 'routed'), parallel_config(backend='threading'), occupied_auxiliary_ids(True):
        expected = search().fit(X, y, **params)
        assert bool(votes) == actual_weight
        native_delivery = sorted(delivered)
        delivered.clear()
        votes.clear()
        checked = search()
        if actual_weight:
            with pytest.raises(ValueError, match='shared FrozenEstimator'):
                fit_shared_fold_search(checked, X, y, **params)
            assert not hasattr(checked, 'cv_results_')
        else:
            fit_shared_fold_search(checked, X, y, **params)
            for name in ('split0_test_score', 'split1_test_score', 'mean_test_score'):
                np.testing.assert_array_equal(checked.cv_results_[name], expected.cv_results_[name])
            assert checked.best_index_ == expected.best_index_
            assert sorted(delivered) == native_delivery
            assert bool(delivered) == (weight == 'routed')
    assert not votes
    assert public.estimator is tree


@pytest.mark.parametrize('depth, case', [
    (3, 'default'), (8, 'none-grid'), (None, 'fixed-refit'), (None, 'pipeline'),
    (8, 'ordered'), (8, 'defaultdict'), (8, 'bunch'), (8, 'enum-key'), (8, 'range'), (8, 'ordered-list'),
    (8, 'ordered-balanced'), (8, 'object-weights'), (8, 'object-scalar'), (8, 'object-balanced'),
    (8, 'deque'), (8, 'userlist'), (8, 'packed'), (8, 'bytes'), (8, 'bytearray'), (8, 'unicode'),
    (8, 'object-solver'), (8, 'string'), (8, 'random-string'), (8, 'random-string-balanced'), (8, 'random-deque-balanced'),
    (8, 'weighted-candidate'), (None, 'weighted-refit'), (None, 'refit-balances'), (None, 'callback-balances'),
])
def test_propagated_weight_vote_across_native_inner_fits(problem, depth, case):
    from array import array
    from collections import OrderedDict, UserList, defaultdict, deque
    from enum import StrEnum
    callback = pytest.importorskip('sklearn.callback')
    from sklearn import config_context
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import RandomizedSearchCV
    from sklearn.preprocessing import StandardScaler
    from sklearn.utils import Bunch

    if not hasattr(callback.FitCallback, '_accept_sample_weight'):
        pytest.skip('per-callback manual sample weights are unavailable')
    X, y, tree, public, replacement = problem
    comparison = benchmark(public, {'leaf': [replacement]})
    events, votes = [], []

    class Observer(callback.AutoPropagatedCallbackMixin, callback.FitCallback):
        max_propagation_depth = depth

        def on_fit_task_begin(self, estimator, context, *, sample_weight=None):
            events.append(context.task_name)

        def on_fit_task_end(self, estimator, context, *, sample_weight=None):
            events.append(context.task_name)

        def _accept_sample_weight(self, hook_name, baseline=comparison):
            votes.append(hook_name)
            return bool(baseline.fit(X, y).best_score_)

    def best(results):
        return results['mean_test_score'].argmax()

    def first(results):
        return 0

    def balance_selected_fit(results):
        results['params'][0]['class_weight'] = 'balanced'
        return 0

    class BalanceCandidates(callback.FitCallback):
        def on_fit_task_begin(self, estimator, context):
            if isinstance(estimator, GridSearchCV):
                estimator.estimator.set_params(class_weight='balanced')

    class Parameter(StrEnum):
        WEIGHT = 'class_weight'

    def search():
        model = LogisticRegression()
        grid = {
            'ordered': OrderedDict(class_weight=[None]),
            'defaultdict': defaultdict(list, class_weight=[None]),
            'bunch': Bunch(class_weight=[None]),
            'enum-key': {Parameter.WEIGHT: [None]},
            'range': {'max_iter': range(80, 82)},
            'ordered-list': [OrderedDict(max_iter=[80, 81])],
            'ordered-balanced': OrderedDict(class_weight=[None, 'balanced']),
            'object-weights': {'class_weight': np.asarray([None], dtype=object)},
            'object-scalar': {'max_iter': np.asarray([80, 100], dtype=object)},
            'object-balanced': {'class_weight': np.asarray([None, 'balanced'], dtype=object)},
            'deque': {'max_iter': deque([80, 100])},
            'userlist': {'max_iter': UserList([80, 100])},
            'packed': {'max_iter': array('i', [80, 100])},
            'bytes': {'max_iter': bytes([80, 100])},
            'bytearray': {'max_iter': bytearray([80, 100])},
            'unicode': {'solver': np.asarray(['lbfgs', 'newton-cg'])},
            'object-solver': {'solver': np.asarray(['lbfgs', 'newton-cg'], dtype=object)},
            'random-deque-balanced': {'class_weight': deque([None, 'balanced'])},
        }.get(case, {'class_weight': [None]})
        if case in ('default', 'callback-balances'):
            grid = {}
        elif case == 'pipeline':
            model = Pipeline([('scale', StandardScaler()), ('leaf', model)])
            grid = {'leaf__class_weight': [None], 'leaf__max_iter': [25, 40]}
        elif case == 'weighted-candidate':
            grid = {'class_weight': [None, 'balanced']}
        elif case == 'weighted-refit':
            grid = {'class_weight': ['balanced']}
        elif case in ('string', 'random-string', 'random-string-balanced'):
            string_dtype = getattr(getattr(np, 'dtypes', None), 'StringDType', None)
            if string_dtype is None:
                pytest.skip('NumPy variable-width strings are unavailable')
            dtype = string_dtype() if case == 'string' else string_dtype(na_object=None)
            grid = ({'class_weight': np.asarray([None, 'balanced'], dtype=dtype)} if case == 'random-string-balanced'
                    else {'solver': np.asarray(['lbfgs', 'newton-cg'], dtype=dtype)})
        refit = first if case in ('fixed-refit', 'weighted-candidate', 'weighted-refit') else best
        if case == 'refit-balances':
            refit = balance_selected_fit
        if case.startswith('random-'):
            inner = RandomizedSearchCV(model, grid, n_iter=2, random_state=17, scoring='accuracy',
                                       n_jobs=1, cv=KFold(2), refit=refit)
        else:
            inner = GridSearchCV(model, grid, scoring='accuracy', n_jobs=1, cv=KFold(2), refit=refit)
        if case == 'callback-balances':
            inner.set_callbacks(BalanceCandidates())
        return GridSearchCV(Pipeline([('inner', inner)]), {}, scoring='accuracy', n_jobs=2, cv=KFold(2),
                            pre_dispatch=1, refit=False, error_score='raise').set_callbacks(Observer())

    weighted = case in ('weighted-candidate', 'weighted-refit', 'refit-balances', 'callback-balances',
                        'ordered-balanced', 'object-balanced', 'random-deque-balanced', 'random-string-balanced')
    with config_context(enable_metadata_routing=False), parallel_config(backend='threading'), occupied_auxiliary_ids(True):
        native = search().fit(X, y)
        assert bool(votes) == weighted
        expected_events = sorted(events)
        assert expected_events
        events.clear()
        votes.clear()
        checked = search()
        if weighted:
            with pytest.raises(ValueError, match='shared FrozenEstimator'):
                fit_shared_fold_search(checked, X, y)
            assert not hasattr(checked, 'cv_results_')
        else:
            fit_shared_fold_search(checked, X, y)
            for name in ('split0_test_score', 'split1_test_score', 'mean_test_score'):
                np.testing.assert_array_equal(checked.cv_results_[name], native.cv_results_[name])
            assert checked.best_index_ == native.best_index_
            assert sorted(events) == expected_events
            assert not hasattr(comparison, 'cv_results_')
    assert not votes
    assert public.estimator is tree


def test_finite_weight_grid_retains_aliases_and_checks_copy_dispatch(monkeypatch):
    import copyreg
    from collections import UserList, deque
    from dwd import _threaded_pipeline as threaded

    choices = UserList([80, 100])
    reached = set()
    rows = threaded._weight_grid_rows({'max_iter': choices}, 'param_distributions', reached)
    assert rows[0]['max_iter'] is choices.data
    assert {id(choices), id(choices.data)} <= reached

    rows = threaded._weight_grid_rows({'max_iter': range(1, 10**15)}, 'param_distributions', set())
    assert rows[0]['max_iter'] == (1,)

    def pack(values):
        return deque, (list(values),)

    monkeypatch.setitem(copyreg.dispatch_table, deque, pack)
    assert threaded._weight_grid_rows({'max_iter': deque([80, 100])}, 'param_grid', set()) is None


@pytest.mark.parametrize('case', ['direct', 'balanced', 'step-weight', 'stock-scorer', 'search-weight', 'scorer', 'replaced-fit'])
def test_callback_weights_in_logistic_cv_numerical_paths(problem, monkeypatch, case):
    callback = pytest.importorskip('sklearn.callback')
    from sklearn import config_context
    from sklearn.linear_model import LogisticRegressionCV
    from sklearn.metrics import get_scorer
    from sklearn.model_selection import StratifiedKFold

    if not hasattr(callback.FitCallback, '_accept_sample_weight'):
        pytest.skip('per-callback manual sample weights are unavailable')
    X, y, tree, public, replacement = problem
    comparison = benchmark(public, {'leaf': [replacement]})
    votes, events = [], []

    class Observer(callback.AutoPropagatedCallbackMixin, callback.FitCallback):
        max_propagation_depth = None

        def on_fit_task_begin(self, estimator, context, *, sample_weight=None):
            events.append(context.task_name)

        def on_fit_task_end(self, estimator, context, *, sample_weight=None):
            events.append(context.task_name)

        def _accept_sample_weight(self, hook_name, baseline=comparison):
            votes.append(hook_name)
            return bool(baseline.fit(X, y).best_score_)

    def accuracy(estimator, X, y):
        return np.mean(estimator.predict(X) == y)

    if case == 'replaced-fit':
        original = LogisticRegressionCV.fit

        def fit_again(self, X, y, **kwargs):
            return original(self, X, y, **kwargs)

        monkeypatch.setattr(LogisticRegressionCV, 'fit', fit_again)

    def search():
        scoring = get_scorer('accuracy') if case == 'stock-scorer' else accuracy if case == 'scorer' else 'accuracy'
        model = LogisticRegressionCV(cv=StratifiedKFold(2) if case == 'stock-scorer' else KFold(2), scoring=scoring,
                                     class_weight={0: 1, 1: 1} if case == 'balanced' else None)
        prefix = ''
        if case != 'direct':
            if case == 'step-weight':
                model = Pipeline([('leaf', model)])
                prefix = 'leaf__'
            model = Pipeline([('inner', GridSearchCV(model, {}, cv=2, n_jobs=1))])
            prefix = 'inner__estimator__' + prefix
        return GridSearchCV(model, {prefix + 'alphas': [[1e5], [.01]]}, scoring='accuracy', cv=KFold(2),
                            n_jobs=2, pre_dispatch=1, refit=True, error_score='raise').set_callbacks(Observer())

    kwargs = {}
    if case in ('step-weight', 'search-weight'):
        key = 'inner__leaf__sample_weight' if case == 'step-weight' else 'inner__sample_weight'
        kwargs[key] = np.ones(len(y))
    with config_context(enable_metadata_routing=False), parallel_config(backend='threading'), occupied_auxiliary_ids(True):
        native = search().fit(X, y, **kwargs)
        assert bool(votes) == (case == 'search-weight')
        expected = sorted(events)
        events.clear()
        votes.clear()
        checked = search()
        if case in ('search-weight', 'scorer', 'replaced-fit'):
            with pytest.raises(ValueError, match='shared FrozenEstimator'):
                fit_shared_fold_search(checked, X, y, **kwargs)
            assert not hasattr(checked, 'cv_results_')
        else:
            fit_shared_fold_search(checked, X, y, **kwargs)
            for key in ('split0_test_score', 'split1_test_score', 'mean_test_score', 'rank_test_score'):
                np.testing.assert_array_equal(checked.cv_results_[key], native.cv_results_[key])
            np.testing.assert_array_equal(checked.cv_results_['mean_test_score'], [.75, 1.])
            np.testing.assert_array_equal(checked.predict(X), native.predict(X))
            assert checked.best_index_ == native.best_index_ == 1
            assert sorted(events) == expected
    assert not votes
    assert public.estimator is tree


def test_variable_string_grid_checks_the_stored_missing_value():
    from dwd import _threaded_pipeline as threaded

    string_dtype = getattr(getattr(np, 'dtypes', None), 'StringDType', None)
    if string_dtype is None:
        pytest.skip('NumPy variable-width strings are unavailable')
    for sentinel in (None, 'missing', np.nan, object()):
        choices = np.asarray(['lbfgs', 'newton-cg'], dtype=string_dtype(na_object=sentinel))
        reached = set()
        rows = threaded._weight_grid_rows({'solver': choices}, 'param_grid', reached)
        if type(sentinel) is object:
            assert rows is None
        else:
            assert rows == [{'solver': ('lbfgs', 'newton-cg')}]
            assert id(sentinel) in reached


def test_benchmark_inspection_allows_native_fit_to_populate_results(problem, monkeypatch):
    from dwd import _threaded_pipeline as threaded

    X, y, _, _, _ = problem
    search = GridSearchCV(DummyClassifier(), {}, cv=2, n_jobs=1)
    assert threaded._fixed_benchmark_data(search, set())
    inspect_attribute = threaded.getattr_static
    completed = []

    def inspect_during_fit(owner, name, *args):
        if owner is GridSearchCV and name == 'estimator' and not completed:
            completed.append(search.fit(X, y))
        return inspect_attribute(owner, name, *args)

    monkeypatch.setattr(threaded, 'getattr_static', inspect_during_fit)
    assert threaded._fixed_benchmark_data(search, set())
    assert completed == [search] and search.best_index_ == 0


def test_manual_callback_weight_inspection_respects_registration_defaults(problem, monkeypatch):
    callback = pytest.importorskip('sklearn.callback')
    from sklearn import config_context

    if not hasattr(callback.FitCallback, '_accept_sample_weight'):
        pytest.skip('per-callback manual sample weights are unavailable')
    X, y, _, _, _ = problem
    default = object()
    weights = np.arange(1., len(y) + 1.)
    received, decisions, inspected = [], [], []

    def delivery(observer, event, context, weight):
        if context.task_name == 'candidate-split-evaluation':
            received.append((observer, event, id(weight), None if weight is default else tuple(weight)))

    class Observer(callback.FitCallback):
        def on_fit_task_begin(self, estimator, context, *, sample_weight=default):
            delivery(self, 'begin', context, sample_weight)

        def on_fit_task_end(self, estimator, context, *, sample_weight=default):
            delivery(self, 'end', context, sample_weight)

    class Weighted(Observer):
        def _accept_sample_weight(self, hook_name):
            return True

    class Conditional(Observer):
        def _accept_sample_weight(self, hook_name):
            decisions.append(hook_name)
            return hook_name == 'on_fit_task_begin'

    ordinary, weighted, conditional = Observer(), Weighted(), Conditional()

    def search():
        return GridSearchCV(DummyClassifier(), {}, cv=KFold(2), n_jobs=2, pre_dispatch=1,
                            refit=False).set_callbacks(ordinary, weighted, conditional)

    def record(hook, supplied):
        fn = getattr(hook, '__func__', None)
        if fn in (Observer.on_fit_task_begin, Observer.on_fit_task_end):
            event = 'begin' if fn is Observer.on_fit_task_begin else 'end'
            inspected.append((hook.__self__, event, id(supplied.get('sample_weight', default))))

    with config_context(enable_metadata_routing=False), parallel_config(backend='threading'):
        search().fit(X, y, sample_weight=weights)
        native_decisions = decisions.copy()
        expected = []
        for train, _ in KFold(2).split(X):
            fold_weights = tuple(weights[train])
            expected.extend([(ordinary, 'begin', None), (weighted, 'begin', fold_weights),
                             (conditional, 'begin', fold_weights), (ordinary, 'end', None),
                             (weighted, 'end', fold_weights), (conditional, 'end', None)])
        assert [(cb, event, values) for cb, event, _, values in received] == expected
        decisions.clear()
        received.clear()
        observe_hook_inputs(monkeypatch, record)
        fit_shared_fold_search(search(), X, y, sample_weight=weights)
    assert [(cb, event, values) for cb, event, _, values in received] == expected
    assert inspected == [(cb, event, identity) for cb, event, identity, _ in received]
    assert decisions == native_decisions


@pytest.mark.parametrize('nested_write, decorated, occupied', [
    (False, None, False), (True, None, False), (False, 'compare', False),
    (False, 'compare', True), (False, 'ignore', True),
])
def test_fold_callback_receives_benchmark_in_numeric_sample_weights(problem, nested_write, decorated, occupied):
    callback = pytest.importorskip('sklearn.callback')
    from sklearn.model_selection import _validation

    if 'metadata_callbacks' not in _validation._fit_and_score.__code__.co_varnames:
        pytest.skip('this sklearn version routes named callback parameters')

    class Weight(float):
        pass

    class Compare(callback.FitCallback):
        def on_fit_task_begin(self, estimator, context, *, X=None, y=None, metadata=None):
            if context.task_name == 'candidate-split-evaluation':
                metadata['sample_weight'][0].comparison.fit(X, y)

    if decorated:
        def ignore(self, estimator, context, *, X=None, y=None):
            return False

        original = ignore if decorated == 'ignore' else Compare.on_fit_task_begin

        @wraps(original)
        def observed(*args, **kwargs):
            return original(*args, **kwargs)

        Compare.on_fit_task_begin = observed

    X, y, tree, public, replacement = problem
    row = {'leaf__estimator' if nested_write else 'leaf': [replacement]}
    comparison = benchmark(public, row)
    weights = [Weight(1.) for _ in y]
    for weight in weights:
        weight.comparison = comparison

    def accuracy(actual, predicted):
        return np.mean(actual == predicted)

    outer = GridSearchCV(DummyClassifier(), {}, scoring=make_scorer(accuracy),
                         cv=KFold(2), n_jobs=2, pre_dispatch=1, error_score=1.)
    outer.set_callbacks(Compare())
    with parallel_config(backend='threading'), occupied_auxiliary_ids(occupied):
        if nested_write or decorated == 'compare' and (occupied or not hasattr(sys, 'monitoring')):
            with pytest.raises(ValueError, match='shared FrozenEstimator'):
                fit_shared_fold_search(outer, X, y, sample_weight=weights)
            assert not hasattr(outer, 'cv_results_')
            if occupied:
                assert not hasattr(comparison, 'cv_results_')
        else:
            fit_shared_fold_search(outer, X, y, sample_weight=weights)
            np.testing.assert_array_equal(outer.cv_results_['mean_test_score'], [.75])
            assert hasattr(comparison, 'cv_results_') == (decorated != 'ignore')
    assert public.estimator is tree


@pytest.mark.parametrize('nested_write', [False, True])
def test_scorer_uses_benchmark_in_fold_aligned_metadata(problem, nested_write):
    from sklearn import config_context

    X, y, tree, public, replacement = problem
    external = FrozenEstimator(tree)
    row = {'leaf__estimator' if nested_write else 'leaf': [replacement]}
    comparison = benchmark(external, row)
    selections = []

    def gain(actual, predicted, *, baseline=None):
        if baseline[0] is not None:
            selections.append(baseline[0])
            baseline[0].fit(actual[:, None], actual)
        return np.mean(actual == predicted) - .75

    with config_context(enable_metadata_routing=True), parallel_config(backend='threading'):
        scorer = make_scorer(gain).set_score_request(baseline='supplied_comparison')
        outer = outer_search(public, replacement, scorer)
        outer.return_train_score = True
        supplied = [None] * 16 + [comparison] * 16
        # Dispatch through a branch on a sample-aligned Python list requires
        # live verification, including when this particular grid is harmless.
        if nested_write or not hasattr(sys, 'monitoring'):
            with pytest.raises(ValueError, match='shared FrozenEstimator'):
                fit_shared_fold_search(outer, X, y, supplied_comparison=supplied)
            assert not hasattr(outer, 'cv_results_')
            if not hasattr(sys, 'monitoring'):
                assert not selections
        else:
            fit_shared_fold_search(outer, X, y, supplied_comparison=supplied)
            check_winner(outer, X, y)
            assert len(selections) == 4
    assert external.estimator is public.estimator is tree


@pytest.mark.parametrize('form', ['keyword', 'bound', 'partial', 'estimator'])
def test_benchmark_argument_indexing_can_change_its_grid(problem, form):
    X, y, tree, public, replacement = problem
    initial = {'leaf': [replacement]}
    comparison = benchmark(public, initial)
    calls = []

    class Rows:
        def __getitem__(self, index):
            calls.append(index)
            if index == 0:
                comparison.param_grid = {'leaf__estimator': [replacement]}
                return X
            comparison.param_grid = initial
            return comparison.best_score_

        def score(self, actual, predicted, *, baseline, labels):
            baseline.fit(self[0], labels)
            return np.mean(actual == predicted) - self[1]

    class EstimatorRows(Rows, Independent):
        pass

    def metric(actual, predicted, *, baseline, rows, labels):
        baseline.fit(rows[0], labels)
        return np.mean(actual == predicted) - rows[1]

    def prefixed(rows, actual, predicted, *, baseline, labels):
        baseline.fit(rows[0], labels)
        return np.mean(actual == predicted) - rows[1]

    if form == 'bound':
        scorer = make_scorer(Rows().score, baseline=comparison, labels=y)
    elif form == 'partial':
        scorer = make_scorer(partial(prefixed, Rows()), baseline=comparison, labels=y)
    else:
        rows = EstimatorRows(tree) if form == 'estimator' else Rows()
        scorer = make_scorer(metric, baseline=comparison, rows=rows, labels=y)
    outer = outer_search(public, replacement, scorer)
    check_refusal(outer, X, y)
    assert public.estimator is tree
    if not hasattr(sys, 'monitoring'):
        assert calls == []


@pytest.mark.parametrize('form', ['mapping', 'list', 'dict-values', 'tuple'])
def test_sibling_metric_can_edit_the_newly_selected_grid(problem, form):
    X, y, tree, public, replacement = problem
    initial = {'leaf': [replacement]}
    row = {'leaf': [replacement]}
    alternate = [row] if form == 'list' else row
    plans = {'current': row} if form == 'dict-values' else (row,)
    external = FrozenEstimator(tree)
    comparison = benchmark(external, initial)
    edited = []

    def configure(actual, predicted, *, baseline):
        baseline.set_params(param_grid=alternate)
        return 0.

    def edit(actual, predicted, *, selected):
        grid = selected[0] if form == 'list' else selected
        edited.append(True)
        grid.clear()
        grid.update({'leaf__estimator': [replacement]})
        return 0.

    def edit_plans(actual, predicted, *, selected):
        for grid in selected.values() if form == 'dict-values' else selected:
            edited.append(True)
            grid.clear()
            grid.update({'leaf__estimator': [replacement]})
        return 0.

    def measure(actual, predicted, *, baseline):
        baseline.fit(actual[:, None], actual)
        return np.mean(actual == predicted) - baseline.best_score_

    with_plans = form in ('dict-values', 'tuple')
    scoring = {'configure': make_scorer(configure, baseline=comparison),
               'edit': make_scorer(edit_plans if with_plans else edit, selected=plans if with_plans else alternate),
               'measure': make_scorer(measure, baseline=comparison)}
    outer = outer_search(public, replacement, scoring)
    outer.refit = 'measure'
    check_refusal(outer, X, y)
    assert external.estimator is public.estimator is tree
    if not hasattr(sys, 'monitoring'):
        assert not edited


def test_synchronous_benchmark_in_a_saved_context_preserves_predictor(problem):
    X, y, tree, public, replacement = problem
    external = FrozenEstimator(tree)
    initial = {'leaf': [replacement]}
    comparison = benchmark(external, initial)
    saved = copy_context()

    def compare(actual, predicted, baseline):
        baseline.param_grid = {'leaf__estimator': [replacement]}
        try:
            baseline.fit(actual[:, None], actual)
            return np.mean(actual == predicted) - baseline.best_score_
        finally:
            baseline.param_grid = initial

    def metric(actual, predicted, *, baseline):
        return saved.copy().run(compare, actual, predicted, baseline)

    outer = outer_search(public, replacement, make_scorer(metric, baseline=comparison))
    check_refusal(outer, X, y)
    assert comparison.param_grid is initial and external.estimator is public.estimator is tree


@pytest.mark.parametrize('shared_assignment', [False, True])
def test_native_submission_of_later_inner_candidates(problem, shared_assignment):
    X, y, tree, public, replacement = problem
    external = FrozenEstimator(tree)
    inner = benchmark(external, {'leaf': [replacement] * 3})
    inner.set_params(n_jobs=2, pre_dispatch=1)
    independent = benchmark(external, {'leaf': [replacement]})
    calls = []

    class Calibrate(TransformerMixin, BaseEstimator):
        def __sklearn_clone__(self):
            calls.append(None)
            if len(calls) == 3:
                independent.fit(X, y)
            return type(self)()

        def fit(self, X, y=None):
            return self

        def transform(self, X):
            return X

    def compare(actual, predicted, *, baseline, reference):
        reference.param_grid = {'leaf__estimator' if shared_assignment else 'leaf': [replacement]}
        original = baseline.estimator
        baseline.estimator = Pipeline([('prepare', Calibrate()), *original.steps])
        try:
            with parallel_config(backend='threading'):
                baseline.fit(actual[:, None], actual)
        finally:
            baseline.estimator = original
        return np.mean(actual == predicted) - baseline.best_score_

    scorer = make_scorer(compare, baseline=inner, reference=independent)
    outer = outer_search(public, replacement, scorer)
    if shared_assignment or not hasattr(sys, 'monitoring'):
        check_refusal(outer, X, y)
        if not hasattr(sys, 'monitoring'):
            assert not calls
    else:
        fit(outer, X, y)
        check_winner(outer, X, y)
        assert len(calls) >= 3
    assert external.estimator is public.estimator is tree


@pytest.mark.parametrize('descriptor', ['available_if', 'property', 'custom'])
def test_ordered_response_checks_later_lookup_without_calling_its_body(problem, monkeypatch, descriptor):
    from sklearn.base import ClassifierMixin
    from sklearn.metrics import accuracy_score
    from sklearn.utils.metaestimators import available_if
    from dwd import _threaded_pipeline as threaded

    X, y, tree, public, replacement = problem
    reference = benchmark(public, {}).fit(X, y)
    unused = benchmark(public, {}).fit(X, y)
    events = []

    def available(model, comparison=reference):
        events.append(('lookup', threading.get_ident()))
        return bool(comparison.predict([[1]])[0])

    def alternate(model, rows, comparison=unused):
        events.append(('alternate', threading.get_ident()))
        return comparison.predict_proba(rows)

    def get_alternate(model, comparison=reference):
        events.append(('lookup', threading.get_ident()))
        if comparison.predict([[1]])[0]:
            return model.unused_response

    class Alternate:
        def __get__(self, model, owner, comparison=reference):
            if model is None:
                return self
            events.append(('lookup', threading.get_ident()))
            if comparison.predict([[1]])[0]:
                return model.unused_response

    class Predictor(ClassifierMixin, BaseEstimator):
        def fit(self, X, y):
            self.classes_ = np.unique(y)
            return self

        def predict(self, X):
            events.append(('predict', threading.get_ident()))
            return tree.predict(X)

        unused_response = alternate
        predict_proba = {'available_if': available_if(available)(alternate),
                         'property': property(get_alternate), 'custom': Alternate()}[descriptor]

    predictor = Predictor().fit(X, y)
    wrapper = FrozenEstimator(predictor)
    scorer = make_scorer(accuracy_score, response_method=('predict', 'predict_proba'))
    native = outer_search(wrapper, replacement, scorer)
    events.clear()
    with parallel_config(backend='threading'):
        native.fit(X, y)
    native_calls = [name for name, _ in events]
    assert 'lookup' in native_calls and 'predict' in native_calls and 'alternate' not in native_calls
    events.clear()

    inspect_fitted = threaded._check_fitted_responses

    def record(model, *args, **kwargs):
        if model is reference or model is unused:
            events.append(('inspect' if model is reference else 'inspect_alternate', threading.get_ident()))
        return inspect_fitted(model, *args, **kwargs)

    monkeypatch.setattr(threaded, '_check_fitted_responses', record)
    checked = outer_search(wrapper, replacement, scorer)
    fit(checked, X, y)
    assert [name for name, _ in events if name != 'inspect'] == native_calls
    for worker in {worker for name, worker in events if name == 'lookup'}:
        local = [name for name, ident in events if ident == worker]
        assert local.index('inspect') < local.index('lookup')
    for field in ('split0_test_score', 'split1_test_score', 'mean_test_score'):
        np.testing.assert_array_equal(checked.cv_results_[field], native.cv_results_[field])
    assert checked.best_index_ == native.best_index_ == 1
    np.testing.assert_array_equal(checked.predict(X), y)
    assert checked.best_estimator_.named_steps['model'].estimator is wrapper.estimator is predictor
    assert public.estimator is tree
