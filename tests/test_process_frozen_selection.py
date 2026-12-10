from collections import OrderedDict, namedtuple
from functools import partial
from os import getpid

import numpy as np
import pytest
from joblib import parallel_config
from sklearn.base import BaseEstimator, ClassifierMixin, MetaEstimatorMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import BaggingClassifier, StackingClassifier, VotingClassifier
from sklearn.feature_selection import RFE
from sklearn.frozen import FrozenEstimator
from sklearn.model_selection import FixedThresholdClassifier, GridSearchCV, KFold, RandomizedSearchCV
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from dwd.kern_md import KernMD
from dwd.labels import single_estimator_fold_delegate
from dwd.model_selection import fit_shared_fold_search


Step = namedtuple('Step', 'name estimator')


class _Pipeline(Pipeline):
    pass


class _Frozen(FrozenEstimator):
    pass


class _Steps(list):
    pass


class _Grid(dict):
    pass


class _Name(str):
    pass


@single_estimator_fold_delegate
class _DelegatingClassifier(ClassifierMixin, MetaEstimatorMixin, BaseEstimator):
    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X, y):
        self.estimator_ = clone(self.estimator).fit(X, y)
        self.classes_ = self.estimator_.classes_
        return self

    def predict(self, X):
        return self.estimator_.predict(X)


def test_public_single_estimator_declaration_checks_its_concrete_methods(monkeypatch):
    from dwd.labels import _declared_fold_delegate

    @single_estimator_fold_delegate
    class Concrete(_DelegatingClassifier):
        pass

    class Changed(Concrete):
        pass

    adapter = Concrete(KernMD())
    assert _declared_fold_delegate(adapter)
    assert not _declared_fold_delegate(Changed(adapter.estimator))
    def unexpected(obj):
        pytest.fail('application accessor invoked during fold inspection')
    for field in ('fit', 'predict', 'score', 'estimator', 'estimator_'):
        with monkeypatch.context() as patcher:
            patcher.setattr(Concrete, field, property(unexpected), raising=False)
            assert not _declared_fold_delegate(adapter)
    with pytest.raises(TypeError, match='MetaEstimatorMixin'):
        single_estimator_fold_delegate(KernMD)
    class CustomClone(_DelegatingClassifier):
        def __sklearn_clone__(self):
            return self
    with pytest.raises(TypeError, match='clone methods'):
        single_estimator_fold_delegate(CustomClone)

    class CustomReducer(_DelegatingClassifier):
        def __reduce_ex__(self, protocol):
            return type(self), (KernMD(),)

    class CustomGetter(_DelegatingClassifier):
        def __getattribute__(self, name):
            return super().__getattribute__(name)

    for kind in (CustomReducer, CustomGetter):
        with pytest.raises(TypeError, match='ordinary instance storage and serialization'):
            single_estimator_fold_delegate(kind)

    class Persistence:
        def __getstate__(self):
            return {'estimator': KernMD()}

    class Cooperative(_DelegatingClassifier, Persistence):
        pass

    assert Cooperative.__getstate__ is BaseEstimator.__getstate__
    with pytest.raises(TypeError, match='mixins before BaseEstimator'):
        single_estimator_fold_delegate(Cooperative)
    Concrete.__bases__ = (_DelegatingClassifier, Persistence)
    assert not _declared_fold_delegate(adapter)


def test_changed_delegate_reducer_cannot_discard_a_disjoint_fitted_store(monkeypatch):
    X = np.tile([-2., 2.], 12)[:, None]
    y = np.fromiter([_ReducedName('blue'), _ReducedName('red')] * 12, dtype=object)
    disjoint = np.fromiter([_ReducedName('red'), _ReducedName('blue')] * 12, dtype=object)
    model = _DelegatingClassifier(FrozenEstimator(KernMD().fit(X, disjoint)))
    monkeypatch.setattr(_DelegatingClassifier, '__reduce_ex__', lambda self, protocol: (type(self), (KernMD(),)))
    def search(jobs):
        return GridSearchCV(model, {}, scoring='accuracy', n_jobs=jobs, cv=KFold(2), refit=False)
    assert search(1).fit(X, y).best_score_ == 0.
    result = search(2)
    with parallel_config(backend='loky', inner_max_num_threads=1):
        with pytest.raises(ValueError, match='class representative.*jobs=1'):
            fit_shared_fold_search(result, X, y)
    assert 'cv_results_' not in vars(result)


class _CopiedControl(str):
    def __deepcopy__(self, memo):
        return self.selected


class _ComparedControl(str):
    def __eq__(self, other):
        raise RuntimeError('application control equality')

    __ne__ = __eq__
    __hash__ = str.__hash__


def test_projection_reads_only_native_control_words():
    from copy import deepcopy
    from dwd._process_frozen import _control_word

    class ComparedType(type):
        def __eq__(self, other):
            raise AssertionError('compared an estimator class')

    class EstimatorClass(metaclass=ComparedType):
        pass

    class Slots(tuple):
        def __bool__(self):
            raise AssertionError('evaluated a custom slot declaration')

    class Mixin:
        __slots__ = Slots()

        @property
        def __dict__(self):
            raise AssertionError('read a custom dictionary property')

    class Mixed(str, Mixin):
        __slots__ = ()

    class ForeignStorage(str):
        __dict__ = vars(_Name)['__dict__']

    for word in ('drop', 'passthrough'):
        for kind in (str, np.str_, _Name):
            observed = _control_word(kind(word))
            assert type(observed) is str and observed == word
        copied = _CopiedControl(word)
        copied.selected = KernMD
        assert deepcopy(copied) is KernMD
        for value in (_ComparedControl(word), copied, EstimatorClass, Mixed(word), ForeignStorage(word), np.bytes_(word),
                      np.str_(word + '\0'), np.str_(word + ' ')):
            assert _control_word(value) is None


class _PassiveLabel(str):
    __hash__ = object.__hash__

    def __eq__(self, other):
        return self is other

    def __ne__(self, other):
        return self is not other


def _score(estimator, X, y):
    return np.mean([a is b for a, b in zip(estimator.predict(X), y)])


@pytest.mark.parametrize('shape', ['boxed-name', 'boxed-key', 'passive', 'nested-search', 'rfe', 'threshold-fitted'])
@pytest.mark.parametrize('opaque', [False, True])
def test_selected_frozen_process_classifier(shape, opaque):
    class LocalIdentifier(_PassiveLabel):
        pass

    cls = LocalIdentifier if opaque else _PassiveLabel
    y = np.fromiter([cls('neg'), cls('pos')] * 8, dtype=object)
    column = np.tile([-2., 2.], 8)
    X = np.column_stack([column, column])
    fitted = KernMD().fit(X, y)
    if shape == 'nested-search':
        fitted = GridSearchCV(KernMD(), {}, cv=KFold(2), scoring=_score, n_jobs=1).fit(X, y)
    elif shape == 'rfe':
        fitted = RFE(KernMD(), n_features_to_select=2).fit(X, y)
    elif shape == 'threshold-fitted':
        fitted = FixedThresholdClassifier(KernMD(), threshold=0, response_method='decision_function').fit(X, y)
    frozen = _Frozen(fitted) if shape == 'passive' else FrozenEstimator(fitted)
    name = np.str_('leaf') if shape == 'boxed-name' else _Name('leaf') if shape == 'passive' else 'leaf'
    pipeline = _Pipeline(_Steps([Step(name, KernMD())])) if shape == 'passive' else Pipeline([(name, KernMD())])
    key = np.str_('leaf') if shape == 'boxed-key' else 'leaf'
    search = GridSearchCV(pipeline, {key: [frozen, KernMD()]}, cv=KFold(2), scoring=_score,
                          error_score=0., n_jobs=2)
    with parallel_config(backend='loky', inner_max_num_threads=1):
        if opaque:
            with pytest.raises(ValueError, match='class representative shared.*threading backend'):
                fit_shared_fold_search(search, X, y)
            assert 'cv_results_' not in vars(search)
        else:
            serial = GridSearchCV(pipeline, {key: [frozen, KernMD()]}, cv=KFold(2), scoring=_score,
                                  error_score='raise', n_jobs=1).fit(X, y)
            fit_shared_fold_search(search, X, y)
            for i in range(2):
                key = f'split{i}_test_score'
                np.testing.assert_array_equal(search.cv_results_[key], serial.cv_results_[key])
            assert search.best_index_ == serial.best_index_
            assert search.score(X, y) == serial.score(X, y) == 1.


@pytest.mark.parametrize('replace', [True, False])
@pytest.mark.parametrize('mapping', [dict, OrderedDict, _Grid])
@pytest.mark.parametrize('randomized', [True, False])
def test_outer_process_checks_the_selected_inner_grid(replace, mapping, randomized):
    class LocalIdentifier(_PassiveLabel):
        pass

    y = np.fromiter([LocalIdentifier('neg'), LocalIdentifier('pos')] * 8, dtype=object)
    X = np.tile([-2., 2.], 8)[:, None]
    frozen = FrozenEstimator(KernMD().fit(X, y))
    template, choice = (frozen, KernMD()) if replace else (KernMD(), frozen)
    cls = RandomizedSearchCV if randomized else GridSearchCV
    options = dict(n_iter=1, random_state=3) if randomized else {}
    inner = cls(Pipeline([('leaf', template)]), {}, n_jobs=1, cv=KFold(2),
                scoring=_score, error_score='raise', **options)
    field = 'inner__param_distributions' if randomized else 'inner__param_grid'
    outer = GridSearchCV(Pipeline([('inner', inner)]), {field: [mapping(leaf=[choice])]},
                         n_jobs=2, cv=KFold(2), scoring=_score, error_score=0.)
    with parallel_config(backend='loky', inner_max_num_threads=1):
        if replace:
            fit_shared_fold_search(outer, X, y)
            assert outer.best_score_ == outer.score(X, y) == 1.
        else:
            # sklearn deepcopies subclassed parameter dictionaries and can
            # create a separate fitted array while applying the outer grid.
            with pytest.raises(ValueError, match='class representative.*threading backend'):
                fit_shared_fold_search(outer, X, y)
            assert 'cv_results_' not in vars(outer)


@pytest.mark.parametrize('route', ['empty', 'prep', 'leaf', 'branch__leaf', 'branch'])
def test_process_checks_an_active_class_layout_discarded_by_a_reducer(route):
    class LocalIdentifier(_PassiveLabel):
        pass

    class DiscardingPipeline(Pipeline):
        def __getstate__(self):
            state = super().__getstate__()
            state['steps'] = [*state['steps'][:-1], ('leaf', KernMD())]
            return state

    y = np.fromiter([LocalIdentifier('neg'), LocalIdentifier('pos')] * 8, dtype=object)
    X = np.tile([-2., 2.], 8)[:, None]
    model = DiscardingPipeline([('prep', FunctionTransformer()), ('leaf', FrozenEstimator(KernMD().fit(X, y[::-1])))])
    if route.startswith('branch'):
        model = Pipeline([('branch', model)])
    grid = {} if route == 'empty' else {route: [FunctionTransformer() if route == 'prep' else KernMD()] * 2}
    search = GridSearchCV(model, grid, n_jobs=2, cv=KFold(2), scoring=_score, error_score=0.)
    with parallel_config(backend='loky', inner_max_num_threads=1):
        if route in ('empty', 'prep'):
            with pytest.raises(ValueError, match='cannot verify.*threading backend'):
                fit_shared_fold_search(search, X, y)
            assert 'cv_results_' not in vars(search)
        else:
            fit_shared_fold_search(search, X, y)
            for fold in range(2):
                np.testing.assert_array_equal(search.cv_results_[f'split{fold}_test_score'], [1., 1.])
            assert search.best_index_ == 0 and search.score(X, y) == 1.


def test_excluded_frozen_reducer_owns_its_discarded_state(tmp_path):
    from threading import Lock

    class Identifier(_PassiveLabel):
        pass

    class ProcessLocalFrozen(FrozenEstimator):
        def __reduce_ex__(self, protocol):
            with (tmp_path / 'calls').open('a', encoding='ascii') as stream:
                stream.write('reduce\n')
            return KernMD, ()

    X = np.tile([-2., 2.], 8)[:, None]
    y = np.fromiter([Identifier('neg'), Identifier('pos')] * 8, dtype=object)
    template = ProcessLocalFrozen(KernMD().fit(X, y))
    template.lock_ = Lock()
    search = GridSearchCV(Pipeline([('leaf', template)]), {'leaf': [KernMD(), KernMD()]},
                          n_jobs=2, cv=KFold(2), scoring=_score, error_score='raise')
    with parallel_config(backend='loky', inner_max_num_threads=1):
        fit_shared_fold_search(search, X, y)
    for fold in range(2):
        np.testing.assert_array_equal(search.cv_results_[f'split{fold}_test_score'], [1., 1.])
    assert search.best_index_ == 0 and search.score(X, y) == 1.
    assert (tmp_path / 'calls').read_text(encoding='ascii').splitlines() == ['reduce'] * 4


class _OpaqueIdentity(_PassiveLabel):
    def __reduce__(self):
        return type(self), (str(self),)


class _ForwardVoting(VotingClassifier):
    def predict(self, X):
        return super().predict(X)


class _ForwardBagging(BaggingClassifier):
    def predict(self, X):
        return super().predict(X)


def test_custom_predictor_exposes_both_stored_vectors_without_binding_predict():
    from dwd._process_frozen import class_sources
    from sklearn.preprocessing import LabelEncoder

    class CustomPredict:
        def __get__(self, instance, owner):
            raise AssertionError('inspection bound predict')

    class CustomVoting(VotingClassifier):
        predict = CustomPredict()

    fitted = CustomVoting([('base', KernMD())])
    fitted.classes_ = np.asarray([_OpaqueIdentity('a'), _OpaqueIdentity('b')], dtype=object)
    fitted.le_ = LabelEncoder()
    fitted.le_.classes_ = np.asarray([_OpaqueIdentity('a'), _OpaqueIdentity('b')], dtype=object)
    arrays = class_sources(FrozenEstimator(fitted), {}).arrays
    assert {id(array) for array in arrays.values()} == {id(fitted.classes_), id(fitted.le_.classes_)}


def _set_voting_method(model, family):
    if family == 'instance-voting':
        model.predict = partial(VotingClassifier.predict, model)
    elif family == 'instance-encoder':
        encoder = model.le_
        encoder.inverse_transform = partial(type(encoder).inverse_transform, encoder)


@pytest.mark.parametrize('family', ['bagging', 'voting', 'calibrated', 'stacking', 'ovr',
                                    'forward-voting', 'forward-bagging', 'instance-voting', 'instance-encoder'])
@pytest.mark.parametrize('shared,opaque', [(False, True), (True, False), (True, True)])
def test_stock_output_labels_on_a_frozen_process_classifier(family, shared, opaque):
    from sklearn.base import clone

    kind = _OpaqueIdentity if opaque else _PassiveLabel
    X = np.tile([-2., 2.], 12)[:, None]
    y = np.fromiter([kind('neg'), kind('pos')] * 12, dtype=object)
    other = np.fromiter([kind('neg'), kind('pos')] * 12, dtype=object)
    if family in ('bagging', 'forward-bagging'):
        cls = BaggingClassifier if family == 'bagging' else _ForwardBagging
        model = cls(KernMD(), n_estimators=2, bootstrap=False, random_state=1)
    elif family in ('voting', 'forward-voting', 'instance-voting', 'instance-encoder'):
        cls = _ForwardVoting if family == 'forward-voting' else VotingClassifier
        model = cls([('base', KernMD())])
    elif family == 'stacking':
        model = StackingClassifier([('base', KernMD())], cv=KFold(2), n_jobs=1)
    elif family == 'ovr':
        model = OneVsRestClassifier(KernMD())
    else:
        model = CalibratedClassifierCV(KernMD(), cv=KFold(2))
    wrong = FrozenEstimator(clone(model).fit(X, y[::-1] if shared else other[::-1]))
    right = FrozenEstimator(clone(model).fit(X, y)) if shared else KernMD()
    _set_voting_method(wrong.estimator, family)
    if shared:
        _set_voting_method(right.estimator, family)
    grid = {'leaf': [wrong, right]}
    def search(jobs):
        return GridSearchCV(Pipeline([('leaf', KernMD())]), grid, scoring='accuracy',
                            n_jobs=jobs, cv=KFold(2), error_score='raise')
    serial = search(1).fit(X, y)
    result = search(2)
    # LabelBinarizer can normalize its class vector to fixed-width text.
    # Such a vector does not contain the original Python representatives.
    classes = wrong.estimator.label_binarizer_.classes_ if family == 'ovr' else wrong.estimator.classes_
    shares_labels = any(value is original for value in classes for original in y)
    with parallel_config(backend='loky', inner_max_num_threads=1):
        if shares_labels and opaque:
            with pytest.raises(ValueError, match='class representative.*threading backend'):
                fit_shared_fold_search(result, X, y)
            assert 'cv_results_' not in vars(result)
        else:
            fit_shared_fold_search(result, X, y)
            for fold in range(2):
                key = f'split{fold}_test_score'
                np.testing.assert_array_equal(result.cv_results_[key], serial.cv_results_[key])
            assert result.best_index_ == serial.best_index_
            assert result.score(X, y) == serial.score(X, y)


@pytest.mark.parametrize('route', ['renamed', 'discard-grid', 'nested', 'deeper', 'tuple-active',
                                   'tuple-ignored', 'tuple-nested-active', 'tuple-nested-ignored', 'active', 'prep-only'])
def test_composed_final_replacements_follow_sklearn_setter_order(route):
    class LocalOnlyTemplate(FrozenEstimator):
        def __reduce_ex__(self, protocol):
            return KernMD, ()

    X = np.tile([-2., 2.], 12)[:, None]
    y = np.fromiter([_OpaqueIdentity('neg'), _OpaqueIdentity('pos')] * 12, dtype=object)
    held = KernMD().fit(X, y[::-1])
    template = Pipeline([('leaf', LocalOnlyTemplate(held))])
    frozen = FrozenEstimator(held)
    if route == 'renamed':
        grid = {'steps': [[('renamed', frozen)]], 'renamed': [KernMD(), KernMD()]}
    elif route == 'discard-grid':
        template = Pipeline([('leaf', KernMD())])
        grid = {'steps': [[('leaf', LocalOnlyTemplate(held))]], 'leaf': [KernMD(), KernMD()]}
    elif route == 'nested':
        template = Pipeline([('branch', template)])
        grid = {'branch__steps': [[('leaf', frozen)]], 'branch__leaf': [KernMD(), KernMD()]}
    elif route == 'deeper':
        grid = {'steps': [[('branch', frozen)]], 'branch': [Pipeline([('leaf', frozen)])],
                'branch__leaf': [KernMD(), KernMD()]}
    elif route == 'tuple-active':
        grid = {'steps': [(('leaf', frozen),)], 'leaf': [KernMD(), KernMD()]}
    elif route == 'tuple-ignored':
        grid = {'steps': [(('leaf', KernMD()),)], 'leaf': [LocalOnlyTemplate(held), LocalOnlyTemplate(held)]}
    elif route in ('tuple-nested-active', 'tuple-nested-ignored'):
        stored = frozen if route == 'tuple-nested-active' else KernMD()
        other = KernMD() if route == 'tuple-nested-active' else frozen
        grid = {'steps': [(('branch', Pipeline([('leaf', stored)])),)],
                'branch': [Pipeline([('leaf', KernMD())])], 'branch__leaf': [other, other]}
    elif route == 'prep-only':
        grid = {'steps': [[('prep', FunctionTransformer()), ('leaf', LocalOnlyTemplate(held))]],
                'prep': [FunctionTransformer(), FunctionTransformer()]}
    else:
        grid = {'steps': [[('renamed', frozen)]], 'verbose': [False, False]}
    def search(jobs):
        return GridSearchCV(template, grid, n_jobs=jobs, cv=KFold(2), scoring=_score, error_score='raise')
    serial = search(1).fit(X, y)
    result = search(2)
    with parallel_config(backend='loky', inner_max_num_threads=1):
        if route in ('tuple-active', 'tuple-nested-active', 'active', 'prep-only'):
            assert serial.best_score_ == 0.
            with pytest.raises(ValueError, match='class representative.*threading backend'):
                fit_shared_fold_search(result, X, y)
            assert 'cv_results_' not in vars(result)
        else:
            fit_shared_fold_search(result, X, y)
            for fold in range(2):
                key = f'split{fold}_test_score'
                np.testing.assert_array_equal(serial.cv_results_[key], [1., 1.])
                np.testing.assert_array_equal(result.cv_results_[key], serial.cv_results_[key])
            assert result.best_index_ == serial.best_index_ == 0
            assert result.score(X, y) == serial.score(X, y) == 1.


class _DropFrozen(FrozenEstimator):
    def __reduce_ex__(self, protocol):
        return KernMD, ()


class _ReducedName(str):
    def __reduce__(self):
        return type(self), (str(self),)


@pytest.mark.parametrize('wrapper', ['direct', 'threshold', 'numpy-passthrough'])
@pytest.mark.parametrize('relation', ['disjoint', 'partial', 'shared', 'changing'])
def test_only_the_selected_fitted_store_can_require_shared_classes(wrapper, relation):
    X = np.tile([-2., 2.], 12)[:, None]
    y = np.fromiter([_ReducedName('blue'), _ReducedName('red')] * 12, dtype=object)
    if relation in ('disjoint', 'partial'):
        first = y[0] if relation == 'partial' else _ReducedName('blue')
        target = np.fromiter([first, _ReducedName('red')] * 12, dtype=object)
    else:
        target = y
    candidates = [(_DropFrozen if relation == 'changing' else FrozenEstimator)(KernMD().fit(X, target[::-1])),
                  FrozenEstimator(KernMD().fit(X, target))]
    if wrapper == 'threshold':
        candidates = [FixedThresholdClassifier(model, threshold=0., response_method='decision_function')
                      for model in candidates]
    elif wrapper == 'numpy-passthrough':
        candidates = [Pipeline([('pre', np.str_('passthrough')), ('leaf', model)]) for model in candidates]
    pipeline = Pipeline([('leaf', _DropFrozen(KernMD().fit(X, y)))])
    def search(jobs):
        return GridSearchCV(pipeline, {'leaf': candidates}, scoring='accuracy', n_jobs=jobs,
                            cv=KFold(2), error_score=0.)
    serial = search(1).fit(X, y)
    result = search(2)
    with parallel_config(backend='loky', inner_max_num_threads=1):
        if relation != 'disjoint':
            with pytest.raises(ValueError, match='class representative.*threading backend'):
                fit_shared_fold_search(result, X, y)
            assert 'cv_results_' not in vars(result)
        else:
            fit_shared_fold_search(result, X, y)
            for fold in range(2):
                field = f'split{fold}_test_score'
                np.testing.assert_array_equal(serial.cv_results_[field], [0., 1.])
                np.testing.assert_array_equal(result.cv_results_[field], serial.cv_results_[field])
            assert result.best_index_ == serial.best_index_ == 1
            assert result.score(X, y) == serial.score(X, y) == 1.


class _Depth:
    def __init__(self, log):
        self.log = log

    def rvs(self, random_state=None):
        value = int(random_state.randint(1, 6))
        with self.log.with_name(f'{self.log.name}-{getpid()}').open('a') as stream:
            print('draw', value, file=stream)
        return value


def _inner_frozen_score(estimator, X, y):
    return estimator.named_steps['selected'].cv_results_['mean_test_score'][0]


@pytest.mark.parametrize('shared', [False, True])
def test_nested_selected_store_checks_each_partially_shared_representative(shared):
    X = np.tile([-2., 2.], 12)[:, None]
    y = np.fromiter([_ReducedName('blue'), _ReducedName('red')] * 12, dtype=object)
    first = y[0] if shared else _ReducedName('blue')
    other = np.fromiter([first, _ReducedName('red')] * 12, dtype=object)
    frozen = FrozenEstimator(KernMD().fit(X, other))
    inner = GridSearchCV(Pipeline([('base', KernMD())]), {'base': [frozen, KernMD()]},
                         cv=KFold(2), n_jobs=1, scoring=_score, error_score='raise')
    model = Pipeline([('selected', _DropFrozen(KernMD().fit(X, y)))])
    def search(jobs):
        return GridSearchCV(model, {'selected': [inner]}, n_jobs=jobs, cv=KFold(2),
                            scoring={'outer': _score, 'frozen': _inner_frozen_score}, refit='outer', error_score=0.)
    serial = search(1).fit(X, y)
    result = search(2)
    with parallel_config(backend='loky', inner_max_num_threads=1):
        if shared:
            np.testing.assert_array_equal(serial.cv_results_['mean_test_frozen'], [.5])
            with pytest.raises(ValueError, match='class representative shared.*threading backend'):
                fit_shared_fold_search(result, X, y)
            assert 'cv_results_' not in vars(result)
        else:
            fit_shared_fold_search(result, X, y)
            for fold in range(2):
                for metric, expected in [('outer', 1.), ('frozen', 0.)]:
                    key = f'split{fold}_test_{metric}'
                    np.testing.assert_array_equal(result.cv_results_[key], [expected])
                    np.testing.assert_array_equal(result.cv_results_[key], serial.cv_results_[key])


class _Refit:
    def __init__(self, log):
        self.log = log

    def __call__(self, results):
        with self.log.with_name(f'{self.log.name}-{getpid()}').open('a') as stream:
            print('refit', file=stream)
        return int(np.argmax(results['mean_test_score']))


@pytest.mark.parametrize('randomized', [False, True])
@pytest.mark.parametrize('active', [False, True])
def test_nested_tree_parameter_uses_actual_configuration_and_native_callbacks(tmp_path, randomized, active):
    from sklearn.tree import DecisionTreeClassifier, ExtraTreeClassifier

    X = np.tile([-2., 2.], 16)[:, None]
    y = np.fromiter([_ReducedName('blue'), _ReducedName('red')] * 16, dtype=object)
    stale = _DropFrozen(KernMD().fit(X, y[::-1]))
    def search(jobs, log):
        name = 'scale__validate' if active else 'base__max_depth'
        pipeline = Pipeline([('scale', FunctionTransformer()), ('base', stale)])
        opts = dict(n_jobs=1, cv=KFold(2), refit=_Refit(log), scoring='accuracy', error_score='raise')
        if randomized:
            # Use a legal scalar setting when the fitted child remains active.
            choices = [True, False] if active else _Depth(log)
            inner = RandomizedSearchCV(pipeline, {name: choices}, n_iter=2, random_state=1, **opts)
        else:
            inner = GridSearchCV(pipeline, {name: [True, False] if active else [1, 2]}, **opts)
        outer = Pipeline([('leaf', inner)])
        params = {'leaf__estimator__scale': [FunctionTransformer()]} if active else {
            'leaf__estimator__base': [DecisionTreeClassifier(random_state=1), ExtraTreeClassifier(random_state=1)]}
        return GridSearchCV(outer, params, n_jobs=jobs, cv=KFold(2), scoring='accuracy', error_score='raise')
    serial_log, process_log = tmp_path / 'serial', tmp_path / 'workers'
    serial = search(1, serial_log).fit(X, y)
    result = search(2, process_log)
    with parallel_config(backend='loky', inner_max_num_threads=1):
        if active:
            assert serial.best_score_ == 0.
            with pytest.raises(ValueError, match='class representative.*threading backend'):
                fit_shared_fold_search(result, X, y)
            assert 'cv_results_' not in vars(result)
        else:
            fit_shared_fold_search(result, X, y)
            for fold in range(2):
                field = f'split{fold}_test_score'
                np.testing.assert_array_equal(serial.cv_results_[field], [1., 1.])
                np.testing.assert_array_equal(result.cv_results_[field], serial.cv_results_[field])
            assert result.best_index_ == serial.best_index_ == 0
            assert result.score(X, y) == serial.score(X, y) == 1.
            def events(prefix):
                return sorted(line for path in tmp_path.glob(prefix + '-*') for line in path.read_text().splitlines())
            assert events('workers') == events('serial')


def test_unknown_scalar_constraint_or_custom_setter_does_not_probe_distribution():
    from dwd._process_frozen import _scalar_grid
    from sklearn.tree import DecisionTreeClassifier

    class Distribution:
        def rvs(self, *args, **kwargs):
            raise AssertionError('projection sampled a distribution')

    class Missing(DecisionTreeClassifier):
        _parameter_constraints = None

    class Unrecognized(DecisionTreeClassifier):
        _parameter_constraints = {'max_depth': [object()]}

    class OwnSetter(DecisionTreeClassifier):
        def set_params(self, **params):
            raise AssertionError('projection called a setter')

    grid = {'base__max_depth': Distribution()}
    for kind in (Missing, Unrecognized, OwnSetter):
        assert not _scalar_grid(Pipeline([('base', kind())]), grid, '', {}, {})


@pytest.mark.parametrize('randomized', [False, True])
@pytest.mark.parametrize('integer,real', [(np.int16, np.float32), (np.int64, np.float64)])
def test_prior_grid_numpy_parameters_retain_nested_process_scores(tmp_path, integer, real, randomized):
    from sklearn.tree import DecisionTreeClassifier, ExtraTreeClassifier

    X = np.tile([-2., 2.], 16)[:, None]
    y = np.fromiter([_ReducedName('blue'), _ReducedName('red')] * 16, dtype=object)
    numeric = {'max_depth': np.array([1, 2], dtype=integer),
               'min_impurity_decrease': np.array([0., .125], dtype=real)}
    prior = GridSearchCV(DecisionTreeClassifier(random_state=1), numeric, cv=KFold(2)).fit(X, y)
    assert type(prior.best_params_['max_depth']) is integer
    assert type(prior.best_params_['min_impurity_decrease']) is real

    def search(jobs, log):
        base = Pipeline([('base', _DropFrozen(KernMD().fit(X, y[::-1])))])
        options = dict(cv=KFold(2), scoring='accuracy', refit=_Refit(log), n_jobs=1, error_score='raise')
        if randomized:
            inner = RandomizedSearchCV(base, {'base__max_depth': _Depth(log)},
                                       n_iter=2, random_state=1, **options)
        else:
            inner = GridSearchCV(base, {'base__max_depth': list(numeric['max_depth']),
                                        'base__min_impurity_decrease': list(numeric['min_impurity_decrease'])}, **options)
        values = [prior.best_estimator_, ExtraTreeClassifier(**prior.best_params_, random_state=1)]
        return GridSearchCV(Pipeline([('leaf', inner)]), {'leaf__estimator__base': values},
                            n_jobs=jobs, cv=KFold(2), scoring='accuracy', error_score='raise')
    serial = search(1, tmp_path / 'serial').fit(X, y)
    result = search(2, tmp_path / 'workers')
    with parallel_config(backend='loky', inner_max_num_threads=1):
        fit_shared_fold_search(result, X, y)
    for fold in range(2):
        field = f'split{fold}_test_score'
        np.testing.assert_array_equal(result.cv_results_[field], [1., 1.])
        np.testing.assert_array_equal(result.cv_results_[field], serial.cv_results_[field])
    assert result.best_index_ == serial.best_index_ == 0
    assert result.score(X, y) == serial.score(X, y) == 1.
    def events(prefix):
        return sorted(line for path in tmp_path.glob(prefix + '-*') for line in path.read_text().splitlines())
    assert events('workers') == events('serial')


def test_finite_scalar_fallback_uses_native_numpy_types_and_preserves_stock_domains():
    from fractions import Fraction
    from dwd._process_frozen import _scalar_grid
    from sklearn.tree import DecisionTreeClassifier

    class NoConstraints(DecisionTreeClassifier):
        _parameter_constraints = None

    class Distribution:
        def rvs(self):
            raise AssertionError('sampled while checking the field')

    class AppFloat(np.float64):
        def __eq__(self, other):
            raise AssertionError('compared an application value')

    class CustomSlot(DecisionTreeClassifier):
        min_impurity_decrease = property(lambda self: self._value, lambda self, value: setattr(self, '_value', value))

    def scalar(model, choices):
        return _scalar_grid(model, {'min_impurity_decrease': choices}, '', {}, {})

    assert scalar(NoConstraints(min_impurity_decrease=np.float32(.125)), [np.float16(0), np.float64(.25)])
    assert not scalar(NoConstraints(), [AppFloat(.25)])
    assert not scalar(NoConstraints(), Distribution())
    assert scalar(DecisionTreeClassifier(min_impurity_decrease=Fraction(1, 8)), Distribution())
    assert not scalar(CustomSlot(min_impurity_decrease=Fraction(1, 8)), Distribution())
    assert not scalar(DecisionTreeClassifier(min_impurity_decrease=KernMD()), Distribution())
    assert not scalar(DecisionTreeClassifier(), [KernMD()])
    assert not scalar(DecisionTreeClassifier(), KernMD())
    assert not scalar(NoConstraints(), [range(3)])


@pytest.mark.parametrize('value', [np.int32(2), np.uint64(2)])
def test_outer_numpy_setting_with_inner_estimator_choices(value):
    from sklearn.tree import DecisionTreeClassifier, ExtraTreeClassifier

    X = np.tile([-2., 2.], 12)[:, None]
    y = np.fromiter([_ReducedName('blue'), _ReducedName('red')] * 12, dtype=object)
    stale = _DropFrozen(KernMD().fit(X, y[::-1]))
    inner = GridSearchCV(Pipeline([('base', DecisionTreeClassifier())]),
                         {'base': [DecisionTreeClassifier(random_state=1), ExtraTreeClassifier(random_state=1)]},
                         scoring='accuracy', cv=KFold(2), n_jobs=1)
    params = {'leaf': [inner], 'leaf__estimator__base__max_depth': [value]}
    def search(jobs):
        return GridSearchCV(Pipeline([('leaf', stale)]), params, n_jobs=jobs, cv=KFold(2),
                            scoring='accuracy', error_score='raise')
    serial = search(1).fit(X, y)
    result = search(2)
    with parallel_config(backend='loky', inner_max_num_threads=1):
        fit_shared_fold_search(result, X, y)
    np.testing.assert_array_equal(result.cv_results_['mean_test_score'], serial.cv_results_['mean_test_score'])
    assert result.best_score_ == result.score(X, y) == 1.


@pytest.mark.parametrize('where', ['preprocessor', 'voting', 'inner-stored', 'inner-named'])
@pytest.mark.parametrize('wrapper', ['numpy', 'passive', 'local-python', 'local-numpy'])
def test_prior_numpy_control_word_keeps_the_selected_process_predictor(where, wrapper):
    from sklearn.preprocessing import StandardScaler
    from sklearn.tree import DecisionTreeClassifier

    X = np.tile([0., 1., 2., 3.], 8)[:, None]
    y = np.fromiter([_ReducedName('alpha'), _ReducedName('beta')] * 16, dtype=object)
    def tree(depth):
        return DecisionTreeClassifier(max_depth=depth, random_state=1)
    def vote(depth, member):
        return VotingClassifier([('tree', tree(depth)), ('optional', member)], n_jobs=1)
    if where == 'preprocessor':
        prior_model = Pipeline([('pre', StandardScaler()), ('tree', tree(3))])
        key, word = 'pre', 'passthrough'
    else:
        prior_model = vote(3, tree(1))
        key, word = 'optional', 'drop'
    prior = GridSearchCV(prior_model, {key: np.array([word])}, cv=KFold(2), n_jobs=1,
                         scoring='accuracy').fit(X, y)
    token = prior.best_params_[key]
    assert type(token) is np.str_
    if wrapper == 'passive':
        token = _Name(token)
    elif wrapper.startswith('local-'):
        class LocalSetting(np.str_ if wrapper == 'local-numpy' else str):
            pass
        token = LocalSetting(token)
    candidates = []
    for depth in (1, 3):
        if where == 'preprocessor':
            candidate = Pipeline([('pre', token), ('tree', tree(depth))])
        elif where == 'voting':
            candidate = vote(depth, token)
        else:
            grid = {'optional': [token]} if where == 'inner-named' else {'tree': [tree(depth)]}
            candidate = GridSearchCV(vote(depth, tree(1) if where == 'inner-named' else token), grid,
                                     n_jobs=1, cv=KFold(2), scoring='accuracy', error_score='raise')
        candidates.append(candidate)
    outer = Pipeline([('model', _DropFrozen(KernMD().fit(X, y)))])
    def search(jobs):
        return GridSearchCV(outer, {'model': candidates}, n_jobs=jobs, cv=KFold(2),
                            scoring='accuracy', error_score='raise')
    serial = search(1).fit(X, y)
    result = search(2)
    with parallel_config(backend='loky', inner_max_num_threads=1):
        fit_shared_fold_search(result, X, y)
    for fold in range(2):
        field = f'split{fold}_test_score'
        np.testing.assert_array_equal(serial.cv_results_[field], [.75, 1.])
        np.testing.assert_array_equal(result.cv_results_[field], serial.cv_results_[field])
    assert result.best_index_ == serial.best_index_ == 1
    assert result.score(X, y) == serial.score(X, y) == 1.


class _PassiveCalibration(CalibratedClassifierCV):
    pass


class _CloneToFrozen(KernMD):
    def __init__(self, selected):
        self.selected = selected

    def __sklearn_clone__(self):
        return self.selected


@pytest.mark.parametrize('shape', ['calibrated', 'voting', 'bagging', 'nested',
                                   'replace-child', 'replace-member', 'inner-fresh', 'existing-child', 'deep-child',
                                   'keep-frozen', 'change-child', 'change-member', 'inner-frozen',
                                   'inner-voting-fresh', 'inner-voting-frozen', 'existing-inner',
                                   'passive', 'custom-clone', 'copied-control', 'inner-scalar'])
def test_fresh_replacement_meta_estimator_checks_retained_children(shape):
    from sklearn.dummy import DummyClassifier

    X = np.tile([-2., 2.], 12)[:, None]
    y = np.fromiter([_OpaqueIdentity('a'), _OpaqueIdentity('b')] * 12, dtype=object)
    fitted = KernMD().fit(X, y[::-1])
    template = Pipeline([('leaf', _DropFrozen(fitted))])
    fresh = KernMD()
    if shape == 'bagging':
        model = BaggingClassifier(fresh, n_estimators=2, bootstrap=False, random_state=3)
    elif shape in ('voting', 'replace-member', 'change-member'):
        model = VotingClassifier([('base', _DropFrozen(fitted) if shape == 'replace-member' else fresh)])
    elif shape in ('inner-fresh', 'inner-frozen'):
        leaf = FrozenEstimator(fitted)
        model = GridSearchCV(Pipeline([('base', leaf if shape == 'inner-fresh' else fresh)]),
                             {'base': [fresh if shape == 'inner-fresh' else leaf]},
                             scoring=_score, cv=KFold(2), n_jobs=1)
    elif shape in ('inner-voting-fresh', 'inner-voting-frozen'):
        excluded = shape == 'inner-voting-fresh'
        vote = VotingClassifier([('base', _DropFrozen(fitted) if excluded else fresh)])
        model = GridSearchCV(vote, {'base': [fresh if excluded else _DropFrozen(fitted)]},
                             scoring='accuracy', cv=KFold(2), n_jobs=1)
    elif shape in ('calibrated', 'nested', 'passive'):
        cls = _PassiveCalibration if shape == 'passive' else CalibratedClassifierCV
        model = cls(fresh, cv=KFold(2), n_jobs=1)
    else:
        child = (FrozenEstimator(fitted) if shape == 'keep-frozen' else
                 _DropFrozen(fitted) if shape == 'replace-child' else fresh)
        model = FixedThresholdClassifier(child, threshold=0., response_method='decision_function')
    if shape == 'custom-clone':
        model = FixedThresholdClassifier(_CloneToFrozen(FrozenEstimator(fitted)), threshold=0.,
                                         response_method='decision_function')
    elif shape == 'copied-control':
        step = _CopiedControl('passthrough')
        step.selected = FrozenEstimator(fitted)
        model = Pipeline([('final', step)])
    grid = {'leaf': [DummyClassifier(strategy='most_frequent'), model]}
    if shape == 'existing-child':
        template = Pipeline([('leaf', FixedThresholdClassifier(_DropFrozen(fitted), threshold=0.,
                                                               response_method='decision_function'))])
        grid = {'leaf__estimator': [fresh, KernMD()]}
    elif shape == 'existing-inner':
        model = GridSearchCV(Pipeline([('base', _DropFrozen(fitted))]), {}, scoring='accuracy', cv=KFold(2), n_jobs=1)
        grid = {'leaf': [model], 'leaf__estimator__base': [fresh, KernMD()]}
    elif shape == 'inner-scalar':
        model = GridSearchCV(KernMD(), {'kernel': ['linear']}, scoring='accuracy', cv=KFold(2), n_jobs=1)
        grid = {'leaf': [model, model], 'leaf__estimator__naive_bayes': [False]}
    elif shape == 'deep-child':
        model = FixedThresholdClassifier(Pipeline([('model', _DropFrozen(fitted))]), threshold=0.,
                                         response_method='decision_function')
        grid = {'leaf': [model], 'leaf__estimator__model': [fresh, KernMD()]}
    elif shape in ('change-child', 'replace-child'):
        grid = {'leaf': [model], 'leaf__estimator': [_DropFrozen(fitted) if shape == 'change-child' else fresh]}
    elif shape in ('change-member', 'replace-member'):
        grid = {'leaf': [model], 'leaf__base': [_DropFrozen(fitted) if shape == 'change-member' else fresh]}
    elif shape == 'nested':
        template = Pipeline([('branch', template)])
        grid = {'branch__leaf': [DummyClassifier(strategy='most_frequent'), model],
                'branch__steps': [[('leaf', FrozenEstimator(fitted))]]}
    def search(jobs):
        return GridSearchCV(template, grid, n_jobs=jobs, cv=KFold(2), error_score='raise', scoring='accuracy')
    result = search(2)
    with parallel_config(backend='loky', inner_max_num_threads=1):
        if shape in ('change-member', 'change-child', 'keep-frozen', 'inner-frozen', 'inner-voting-frozen',
                     'custom-clone', 'copied-control'):
            with pytest.raises(ValueError, match='class representative.*threading backend'):
                fit_shared_fold_search(result, X, y)
            assert 'cv_results_' not in vars(result)
        else:
            serial = search(1).fit(X, y)
            fit_shared_fold_search(result, X, y)
            for fold in range(2):
                field = f'split{fold}_test_score'
                np.testing.assert_array_equal(result.cv_results_[field], serial.cv_results_[field])
            assert result.best_index_ == serial.best_index_
            assert result.score(X, y) == serial.score(X, y)
