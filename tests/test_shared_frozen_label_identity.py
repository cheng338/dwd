import copyreg
import os
import pickle
import sys
from collections import UserList, deque
from datetime import date, datetime, time, timedelta, timezone, tzinfo
from decimal import Decimal
from fractions import Fraction
from importlib import resources
from pathlib import Path
from uuid import UUID
from zoneinfo import TZPATH, ZoneInfo

import numpy as np
import pytest
from joblib import Parallel, delayed, parallel_config
from sklearn.frozen import FrozenEstimator
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from dwd.kern_md import KernMD
from dwd.model_selection import _WorkerFoldArgument, _passive_label_references, fit_shared_fold_search


class _Identifier(np.str_):
    def __eq__(self, other):
        return self is other

    def __ne__(self, other):
        return self is not other

    __hash__ = object.__hash__


class _PythonIdentifier(str):
    def __eq__(self, other):
        return self is other

    def __ne__(self, other):
        return self is not other

    __hash__ = object.__hash__


class _Code:
    def __init__(self, key):
        self.key = key

    def __lt__(self, other):
        return self.key < (other.key if type(other) is _Code else other)

    def __gt__(self, other):
        return self.key > (other.key if type(other) is _Code else other)


def _score(estimator, X, y):
    return estimator.score(X, y)


def _code_accuracy(estimator, X, y):
    return np.mean([bool(a == b) for a, b in zip(estimator.predict(X), y)])


def _identity_accuracy(estimator, X, y):
    return np.mean([a is b for a, b in zip(estimator.predict(X), y)])


def _process(estimator, X, y):
    return os.getpid()


@pytest.mark.parametrize('pair,metric,expected', [
    ((Fraction(3, 2), Fraction(5, 2)), 'neg_mean_absolute_error', 0.),
    ((Decimal('1.5'), Decimal('2.5')), 'neg_mean_absolute_error', 0.),
    ((Fraction(1), Fraction(2)), _score, 1.),
    ((Decimal(1), Decimal(2)), _score, 1.),
    ((date(2000, 1, 1), date(2000, 1, 2)), _code_accuracy, 1.),
    ((datetime(2000, 1, 1, tzinfo=timezone.utc), datetime(2000, 1, 2, tzinfo=timezone.utc)), _code_accuracy, 1.),
    ((timedelta(days=1), timedelta(days=2)), _code_accuracy, 1.),
    ((time(1), time(2)), _code_accuracy, 1.),
    ((UUID(int=1), UUID(int=2)), _code_accuracy, 1.),
])
def test_frozen_standard_scalar_scores(pair, metric, expected):
    _check_standard_scores(pair, metric, expected)


@pytest.mark.parametrize('kind', ['Timestamp', 'Timedelta', 'Period', 'Interval'])
def test_frozen_pandas_scalar_scores(kind):
    pd = pytest.importorskip('pandas')
    pairs = {
        'Timestamp': tuple(pd.Timestamp(2000, 1, day, tz=timezone(timedelta(hours=5, minutes=30)))
                           for day in (1, 2)),
        'Timedelta': (pd.Timedelta('1 day'), pd.Timedelta('2 days')),
        'Period': (pd.Period('2000-01', freq='M'), pd.Period('2000-02', freq='M')),
        'Interval': (pd.Interval(0, 1), pd.Interval(1, 2)),
    }
    _check_standard_scores(pairs[kind], _code_accuracy, 1.)


def _check_standard_scores(pair, metric, expected):
    X = np.tile([-2., 2.], 8).reshape(-1, 1)
    y = np.fromiter(pair * 8, dtype=object)
    model = KernMD().fit(X, y)
    assert _identity_accuracy(model, X, y) == 1.
    for jobs in (1, 2):
        search = GridSearchCV(make_pipeline(FrozenEstimator(model)), {}, cv=KFold(2), n_jobs=jobs,
                              scoring={'metric': metric, 'identity': _identity_accuracy, 'process': _process},
                              refit='metric', error_score='raise')
        with parallel_config(backend='loky', inner_max_num_threads=1):
            fit_shared_fold_search(search, X, y)
        for fold in range(2):
            assert search.cv_results_[f'split{fold}_test_metric'][0] == expected
            assert search.cv_results_[f'split{fold}_test_identity'][0] == 1.
            assert (search.cv_results_[f'split{fold}_test_process'][0] == os.getpid()) == (jobs == 1)
        assert search.score(X, y) == expected


def test_standard_scalar_aliases_respect_opaque_timezone_and_reducer_state(monkeypatch):
    class ApplicationZone(tzinfo):
        def utcoffset(self, when):
            raise AssertionError('transport admission invoked a timezone hook')

    class ZoneName(str):
        pass

    zone = timezone(timedelta(hours=3), 'east')
    label = datetime(2000, 1, 1, tzinfo=zone)
    assert _passive_label_references(label, {})[id(zone)] is zone
    for custom in (ApplicationZone(), timezone(timedelta(hours=3), ZoneName('east'))):
        assert _passive_label_references(label.replace(tzinfo=custom), {}) is None

    def forbidden(value):
        raise AssertionError('transport admission invoked a registered reducer')

    monkeypatch.setitem(copyreg.dispatch_table, timezone, forbidden)
    assert _passive_label_references(label, {}) is None
    monkeypatch.setitem(copyreg.dispatch_table, Decimal, forbidden)
    assert _passive_label_references(Decimal('1.5'), {}) is None


def test_registered_standard_scalar_keeps_existing_process_identity_check(monkeypatch):
    def application_reduce(value):
        return Decimal, (str(value),)

    X = np.tile([-2., 2.], 8).reshape(-1, 1)
    y = np.fromiter((Decimal('1.5'), Decimal('2.5')) * 8, dtype=object)
    model = FrozenEstimator(KernMD().fit(X, y))
    monkeypatch.setitem(copyreg.dispatch_table, Decimal, application_reduce)
    with parallel_config(backend='loky', inner_max_num_threads=1):
        search = GridSearchCV(model, {}, cv=KFold(2), n_jobs=2,
                              scoring=_identity_accuracy, error_score='raise')
        with pytest.raises(ValueError, match='class representative shared.*threading backend'):
            fit_shared_fold_search(search, X, y)


@pytest.mark.parametrize('provider,layout', [
    ('utc', 'list'), ('iso-offset', 'object'), ('named', 'object'), ('local', 'list'),
    ('zoneinfo', 'object'), ('iso-offset', 'series'), ('named', 'pandas-timestamp'),
    ('iso-offset', 'masked'),
])
def test_frozen_parser_timezones_keep_value_and_identity_scores(provider, layout):
    pd = pytest.importorskip('pandas')
    tz = pytest.importorskip('dateutil.tz')
    isoparse = pytest.importorskip('dateutil.parser').isoparse
    X = np.tile([-2., 2.], 8).reshape(-1, 1)
    zones = {'named': tz.gettz('America/New_York'), 'local': tz.tzlocal(), 'zoneinfo': ZoneInfo('America/New_York')}
    rows = [(isoparse(f'2025-05-{day:02d}T11:00:00' + ('Z' if provider == 'utc' else '+05:30'))
             if provider in ('utc', 'iso-offset') else datetime(2025, 5, day, 11, tzinfo=zones[provider]))
            for day in (1, 2) * 8]
    if layout == 'series':
        y = pd.Series(rows)
    elif layout == 'pandas-timestamp':
        y = np.asarray([pd.Timestamp(value) for value in rows], dtype=object)
    elif layout == 'masked':
        y = np.ma.array(rows, dtype=object, mask=False)
    else:
        y = rows if layout == 'list' else np.asarray(rows, dtype=object)
    model = make_pipeline(FrozenEstimator(KernMD().fit(X, y)))
    cv = KFold(2)
    expected = []
    for _, test in cv.split(X):
        truth = [y[i] for i in test]
        expected.append(_identity_accuracy(model, X[test], truth))
    scoring = {'ari': 'adjusted_rand_score', 'identity': _identity_accuracy, 'pid': _process}
    with parallel_config(backend='loky', inner_max_num_threads=1):
        search = GridSearchCV(model, {}, cv=cv, n_jobs=2, scoring=scoring, refit='ari', error_score='raise')
        fit_shared_fold_search(search, X, y)
    for i, identity in enumerate(expected):
        assert search.cv_results_[f'split{i}_test_ari'][0] == 1.
        assert search.cv_results_[f'split{i}_test_identity'][0] == identity
        assert search.cv_results_[f'split{i}_test_pid'][0] != os.getpid()
    assert search.score(X, y) == 1.


def test_parser_timezone_admission_keeps_opaque_state_guarded(monkeypatch):
    tz = pytest.importorskip('dateutil.tz')

    class ZoneName(str):
        pass

    def forbidden(value):
        raise AssertionError('admission invoked the custom timezone reducer')

    zone = tz.tzoffset.instance('east', timedelta(hours=4))
    value = datetime(2025, 1, 1, tzinfo=zone)
    assert _passive_label_references(value, {})[id(zone)] is zone
    with monkeypatch.context() as changed:
        changed.delattr(tz, 'tzfile')
        assert _passive_label_references(value, {})[id(zone)] is zone
    monkeypatch.setattr(zone, '_name', ZoneName('east'))
    assert _passive_label_references(value, {}) is None
    monkeypatch.setattr(zone, '_name', 'east')
    monkeypatch.setattr(zone, '__reduce__', forbidden)
    assert _passive_label_references(value, {}) is None
    monkeypatch.delattr(zone, '__reduce__')
    monkeypatch.setitem(copyreg.dispatch_table, type(zone), forbidden)
    assert _passive_label_references(value, {}) is None


@pytest.mark.parametrize('source', ['file', 'bundled'])
def test_named_dateutil_zones_keep_fold_scores_and_guard_their_transitions(source, monkeypatch):
    tz = pytest.importorskip('dateutil.tz')
    name = 'America/New_York'
    if source == 'bundled':
        bundled = pytest.importorskip('dateutil.zoneinfo')
        if not hasattr(bundled, 'get_zonefile_instance') or not hasattr(bundled, 'tzfile'):
            pytest.skip('This dateutil build uses OS or tzdata TZif files')
        zone = bundled.get_zonefile_instance().get(name)
    else:
        path = next((Path(root) / name for root in TZPATH if (Path(root) / name).is_file()), None)
        if path is None:
            package = pytest.importorskip('tzdata')
            path = resources.files(package).joinpath('zoneinfo', 'America', 'New_York')
        with path.open('rb') as file:
            zone = tz.tzfile(file, name)

    first = datetime(2025, 1, 1, tzinfo=zone)
    second = datetime(2025, 5, 1, tzinfo=zone)
    _check_standard_scores((first, second), 'adjusted_rand_score', 1.)
    if hasattr(type(zone), '_UNPICKLE_ATTRS'):
        if '_utcoff_raw' in type(zone)._UNPICKLE_ATTRS:
            raw = tuple(int(entry.utcoff.total_seconds()) for entry in zone._ttinfo_list)
            monkeypatch.setattr(zone, '_utcoff_raw', raw, raising=False)
            assert _passive_label_references(first, {})[id(raw)] is raw
            _check_standard_scores((first, second), 'adjusted_rand_score', 1.)
            monkeypatch.setattr(zone, '_utcoff_raw', object())
            assert _passive_label_references(first, {}) is None
    else:
        record = zone._ttinfo_list[0]
        assert _passive_label_references(first, {})[id(record)] is record
        def forbidden(*args):
            raise AssertionError('admission called an application reducer')
        with monkeypatch.context() as changed:
            changed.setitem(copyreg.dispatch_table, type(record), forbidden)
            assert _passive_label_references(first, {}) is None
        with monkeypatch.context() as changed:
            changed.setattr(type(record), '__reduce_ex__', forbidden)
            assert _passive_label_references(first, {}) is None
        monkeypatch.setattr(zone, 'external_state', object(), raising=False)
        assert _passive_label_references(first, {}) is None


class _ApplicationTimezone(tzinfo):
    def utcoffset(self, dt):
        return timedelta(hours=4)

    def dst(self, dt):
        return timedelta(0)


def test_frozen_unrecognized_zone_reports_its_process_boundary_for_stock_value_scoring():
    zone = _ApplicationTimezone()
    X = np.tile([-2., 2.], 8).reshape(-1, 1)
    rows = [datetime(2025, 1, day, tzinfo=zone) for day in (1, 2) * 8]
    model = make_pipeline(FrozenEstimator(KernMD().fit(X, rows)))
    with parallel_config(backend='threading'):
        shared = GridSearchCV(model, {}, cv=KFold(2), n_jobs=2, scoring='adjusted_rand_score', error_score='raise')
        fit_shared_fold_search(shared, X, rows)
        assert shared.best_score_ == 1.
    with parallel_config(backend='loky', inner_max_num_threads=1):
        external = GridSearchCV(model, {}, cv=KFold(2), n_jobs=2, scoring='adjusted_rand_score', error_score='raise')
        with pytest.raises(ValueError, match='class representative shared.*threading backend'):
            fit_shared_fold_search(external, X, rows)


@pytest.mark.parametrize('freq', ['W-MON', 'Q-DEC'])
def test_standard_calendar_period_scores(freq):
    pd = pytest.importorskip('pandas')
    _check_standard_scores((pd.Period('2024-01-01', freq=freq), pd.Period('2024-06-01', freq=freq)), _code_accuracy, 1.)


@pytest.mark.parametrize('kind,mixed', [(_Identifier, False), (_PythonIdentifier, False),
                                         (_Code, True), (_Code, False), (np.str_, False)])
def test_shared_frozen_score_keeps_identity_with_the_direct_target(kind, mixed):
    X = np.tile([-2., 2.], 8).reshape(-1, 1)
    low = 'alpha' if mixed else kind('alpha')
    high = kind('zulu\0')
    if kind is _Identifier:
        high.metadata = {'measurements': [np.arange(1024.)]}
    y = np.fromiter((low, high) * 8, dtype=object)
    if kind is _PythonIdentifier:
        y = y.view()
    model = KernMD().fit(X, y)
    if kind is _Code:
        y = tuple(y) if mixed else list(y)
    scorer = _code_accuracy if kind is _Code else _score
    assert scorer(model, X, y) == 1.
    for backend, jobs in [('loky', 1), ('threading', 2), ('loky', 2)]:
        options = {'inner_max_num_threads': 1} if backend == 'loky' else {}
        with parallel_config(backend=backend, **options):
            search = GridSearchCV(make_pipeline(FrozenEstimator(model)), {}, cv=KFold(2), n_jobs=jobs,
                                  scoring={'accuracy': scorer, 'process': _process}, refit='accuracy',
                                  error_score='raise')
            fit_shared_fold_search(search, X, y)
        for i in range(2):
            assert search.cv_results_[f'split{i}_test_accuracy'][0] == 1.
            child = search.cv_results_[f'split{i}_test_process'][0] != os.getpid()
            assert child == (backend == 'loky' and jobs == 2)
        assert search.score(X, y) == 1.


class _EmitsState(str):
    calls = 0

    def __reduce__(self):
        type(self).calls += 1
        return type(self), (str(self),)


class _SavedRows(UserList):
    calls = 0

    def __init__(self, metadata, rows):
        super().__init__(rows)
        self.metadata = metadata

    def __reduce__(self):
        type(self).calls += 1
        # Metadata precedes its original label in the serialized representation.
        return type(self), (self.metadata, self.data)


def test_custom_target_hook_retains_the_guarded_serializer():
    text = _EmitsState('sample')
    y = np.fromiter((text, text), dtype=object)
    _EmitsState.calls = 0
    wrapped = _WorkerFoldArgument(y, y, True, native_buffers=True)
    restored = pickle.loads(pickle.dumps(wrapped))
    assert type(restored) is np.ndarray and type(restored[0]) is _EmitsState
    assert restored[0] is restored[1] and _EmitsState.calls == 1


def _compare_buffers(model, target, measurements):
    fitted = model.classes_[1]
    return (os.getpid(), type(target) is _SavedRows, fitted is target[1],
            target.metadata is fitted.metadata, target.metadata['values'] is fitted.metadata['values'],
            target.metadata['values'][0] is measurements, isinstance(measurements, np.memmap))


def test_direct_fold_target_reuses_the_native_numerical_memmap():
    X = np.tile([-2., 2.], 8).reshape(-1, 1)
    low, high = _Identifier('a'), _Identifier('b')
    measurements = np.arange(16384.)
    high.metadata = {'values': [measurements]}
    y = np.fromiter((low, high) * 8, dtype=object)
    model = KernMD().fit(X, y)
    rows = _SavedRows(high.metadata, list(y))
    _SavedRows.calls = 0
    arg = _WorkerFoldArgument(rows, rows, True, native_buffers=True, frozen_classes=model.classes_, native_labels=True)
    with parallel_config(backend='loky', inner_max_num_threads=1):
        result, = Parallel(n_jobs=2, max_nbytes=1024)([delayed(_compare_buffers)(model, arg, measurements)])
    assert result[0] != os.getpid() and all(result[1:])
    assert _SavedRows.calls == 1


def test_shared_opaque_value_label_requires_identity_before_custom_scoring():
    X = np.tile([-2., 2.], 8).reshape(-1, 1)
    y = np.fromiter((_EmitsState('a'), _EmitsState('b')) * 8, dtype=object)
    model = KernMD().fit(X, y)
    assert all(a is b for a, b in zip(model.predict(X), y))
    with parallel_config(backend='loky', inner_max_num_threads=1):
        search = GridSearchCV(make_pipeline(FrozenEstimator(model)), {}, cv=KFold(2), n_jobs=2,
                              scoring=_code_accuracy, error_score=0.)
        with pytest.raises(ValueError, match='class representative shared.*threading backend'):
            fit_shared_fold_search(search, X, y)


def test_incompatible_frozen_identity_is_reported_before_process_scoring(monkeypatch):
    from test_shared_fold_backend_selection import _ChangingLoky

    kind = type('NotebookID', (_PythonIdentifier,), {'__module__': '__main__'})
    monkeypatch.setattr(sys.modules['__main__'], 'NotebookID', kind, raising=False)
    X = np.tile([-2., 2.], 8).reshape(-1, 1)
    y = np.fromiter((kind('alpha'), kind('beta')) * 8, dtype=object)
    model = KernMD().fit(X, y)
    target = y
    frozen = make_pipeline(FrozenEstimator(model))
    assert model.score(X, target) == 1.
    with parallel_config(backend='threading'):
        threaded = GridSearchCV(frozen, {}, n_jobs=2, cv=KFold(2), scoring=_score, error_score='raise')
        fit_shared_fold_search(threaded, X, target)
        assert threaded.best_score_ == 1.
    with parallel_config(backend=_ChangingLoky(2, 1), inner_max_num_threads=1):
        inline = GridSearchCV(frozen, {}, n_jobs=2, cv=KFold(2),
                              scoring={'acc': _score, 'pid': _process}, refit='acc', error_score='raise')
        fit_shared_fold_search(inline, X, target)
        assert inline.best_score_ == 1.
        assert inline.cv_results_['mean_test_pid'][0] == os.getpid()
    with parallel_config(backend='loky', inner_max_num_threads=1):
        search = GridSearchCV(frozen, {}, n_jobs=2, cv=KFold(2), scoring=_score, error_score=0.)
        with pytest.raises(ValueError, match='class representative shared.*threading backend'):
            fit_shared_fold_search(search, X, target)


@pytest.mark.parametrize('layout', ['predict', 'classes', 'view', 'deque', 'userlist', 'series', 'index',
                                   'string-array', 'categorical', 'categorical-series', 'categorical-index'])
def test_frozen_model_target_representations_share_the_original_labels(layout):
    pd = pytest.importorskip('pandas')
    X = np.tile([-2., 2.], 8).reshape(-1, 1)
    y = np.fromiter((_Identifier('alpha'), _Identifier('beta')) * 8, dtype=object)
    model = KernMD().fit(X, y)
    if layout == 'classes':
        X, target = X[:2], model.classes_
    else:
        target = {'predict': lambda: model.predict(X), 'view': lambda: y.view(),
                  'deque': lambda: deque(y), 'userlist': lambda: UserList(list(y)),
                  'series': lambda: pd.Series(y, dtype=object),
                  'index': lambda: pd.Index(y, dtype=object),
                  'string-array': lambda: pd.array(y, dtype=pd.StringDtype(storage='python')),
                  'categorical': lambda: pd.Categorical(y),
                  'categorical-index': lambda: pd.CategoricalIndex(y),
                  'categorical-series': lambda: pd.Series(pd.Categorical(y))}[layout]()
    # Use public predictions directly for sequences: the estimator's default
    # score can normalize a list of text subclasses to a NumPy text dtype.
    assert _code_accuracy(model, X, target) == 1.
    with parallel_config(backend='loky', inner_max_num_threads=1):
        search = GridSearchCV(make_pipeline(FrozenEstimator(model)), {}, cv=KFold(2), n_jobs=2,
                              scoring={'acc': _code_accuracy, 'pid': _process}, refit='acc', error_score='raise')
        fit_shared_fold_search(search, X, target)
    for i in range(2):
        assert search.cv_results_[f'split{i}_test_acc'][0] == 1.
        assert search.cv_results_[f'split{i}_test_pid'][0] != os.getpid()


def test_value_labels_and_unshared_identifiers_remain_scorable_in_process_folds():
    pd = pytest.importorskip('pandas')
    X = np.tile([-2., 2.], 8).reshape(-1, 1)
    with parallel_config(backend='loky', inner_max_num_threads=1):
        for kind, shared, frozen, expected in [(np.str_, True, True, 1.),
                                                (_PythonIdentifier, False, True, 0.),
                                                (_PythonIdentifier, True, False, 1.)]:
            y = np.fromiter((kind('alpha'), kind('beta\0')) * 8, dtype=object)
            model = KernMD()
            if frozen:
                model = make_pipeline(FrozenEstimator(model.fit(X, y)))
            target = pd.Series(y if shared else np.fromiter((kind('alpha'), kind('beta\0')) * 8, dtype=object))
            search = GridSearchCV(model, {}, n_jobs=2, cv=KFold(2), scoring={'acc': _score, 'pid': _process},
                                  refit='acc', error_score='raise')
            fit_shared_fold_search(search, X, target)
            for i in range(2):
                assert search.cv_results_[f'split{i}_test_acc'][0] == expected
                assert search.cv_results_[f'split{i}_test_pid'][0] != os.getpid()


@pytest.mark.parametrize('layout', ['named', 'nested', 'steps', 'steps-and-name', 'nested-steps', 'estimator'])
def test_process_fold_uses_the_grid_selected_frozen_classifier(layout):
    X = np.tile([-2., 2.], 8).reshape(-1, 1)
    y = np.fromiter((_PythonIdentifier('alpha'), _PythonIdentifier('beta')) * 8, dtype=object)
    selected = FrozenEstimator(KernMD().fit(X, y))
    final = KernMD()
    if layout == 'named':
        grid = {'classifier': [selected]}
    elif layout == 'steps':
        grid = {'steps': [[('scale', StandardScaler()), ('classifier', selected)]]}
    elif layout == 'steps-and-name':
        grid = {'new': [selected], 'steps': [[('scale', StandardScaler()), ('new', KernMD())]]}
    elif layout == 'estimator':
        final = FrozenEstimator(KernMD().fit(X, y.copy()))
        grid = {'classifier__estimator': [selected]}
    else:
        final = Pipeline([('model', KernMD())])
        grid = ({'classifier__model': [selected]} if layout == 'nested' else
                {'classifier__steps': [[('other', selected)]]})
    model = Pipeline([('scale', StandardScaler()), ('classifier', final)])
    with parallel_config(backend='loky', inner_max_num_threads=1):
        search = GridSearchCV(model, grid, cv=KFold(2), n_jobs=2, scoring={'acc': _score, 'pid': _process},
                              refit='acc', error_score='raise')
        fit_shared_fold_search(search, X, y)
    for i in range(2):
        assert search.cv_results_[f'split{i}_test_acc'][0] == 1.
        assert search.cv_results_[f'split{i}_test_pid'][0] != os.getpid()
    np.testing.assert_array_equal(search.best_estimator_.named_steps['scale'].transform(X), X / 2)


def test_replaced_opaque_frozen_classifier_does_not_refuse_new_candidates():
    X = np.tile([-2., 2.], 8).reshape(-1, 1)
    y = np.fromiter((_EmitsState('a'), _EmitsState('b')) * 8, dtype=object)
    alternate = np.fromiter((_EmitsState('a'), _EmitsState('b')) * 8, dtype=object)
    template = Pipeline([('classifier', FrozenEstimator(KernMD().fit(X, y)))])
    candidates = [KernMD(), FrozenEstimator(KernMD().fit(X, alternate))]
    with parallel_config(backend='loky', inner_max_num_threads=1):
        search = GridSearchCV(template, {'classifier': candidates}, cv=KFold(2), n_jobs=2, scoring=_score,
                              error_score='raise')
        fit_shared_fold_search(search, X, y)
        np.testing.assert_array_equal(search.cv_results_['mean_test_score'], [1., 1.])
        selected = GridSearchCV(Pipeline([('classifier', KernMD())]), {'classifier': [template]}, cv=KFold(2),
                                n_jobs=2, scoring=_score, error_score=0.)
        with pytest.raises(ValueError, match='class representative shared.*threading backend'):
            fit_shared_fold_search(selected, X, y)


def test_process_folds_share_passive_target_labels_with_a_stock_threshold_classifier():
    from sklearn.model_selection import FixedThresholdClassifier

    X = np.tile([-2., 2.], 8).reshape(-1, 1)
    y = np.fromiter((_PythonIdentifier('alpha'), _PythonIdentifier('beta')) * 8, dtype=object)
    frozen = FrozenEstimator(KernMD().fit(X, y))
    model = FixedThresholdClassifier(KernMD(), threshold=0, response_method='decision_function')
    with parallel_config(backend='loky', inner_max_num_threads=1):
        search = GridSearchCV(model, {'estimator': [frozen]}, cv=KFold(2), n_jobs=2,
                              scoring={'acc': _code_accuracy, 'pid': _process}, refit='acc', error_score='raise')
        fit_shared_fold_search(search, X, y)
    for i in range(2):
        assert search.cv_results_[f'split{i}_test_acc'][0] == 1.
        assert search.cv_results_[f'split{i}_test_pid'][0] != os.getpid()


def test_stock_estimator_parameter_checks_only_the_active_opaque_representatives():
    from sklearn.model_selection import FixedThresholdClassifier

    X = np.tile([-2., 2.], 8).reshape(-1, 1)
    y = np.fromiter((_EmitsState('alpha'), _EmitsState('beta')) * 8, dtype=object)
    frozen = FrozenEstimator(KernMD().fit(X, y))
    def threshold(estimator):
        return FixedThresholdClassifier(estimator, threshold=0, response_method='decision_function')

    serial = GridSearchCV(threshold(KernMD()), {'estimator': [frozen]}, n_jobs=1, cv=KFold(2),
                          scoring=_identity_accuracy, error_score='raise')
    fit_shared_fold_search(serial, X, y)
    assert serial.best_score_ == 1.
    with parallel_config(backend='loky', inner_max_num_threads=1):
        selected = GridSearchCV(threshold(KernMD()), {'estimator': [frozen]}, n_jobs=2, cv=KFold(2),
                                scoring=_identity_accuracy, error_score=0.)
        with pytest.raises(ValueError, match='class representative shared.*threading backend'):
            fit_shared_fold_search(selected, X, y)
        fresh = GridSearchCV(threshold(frozen), {'estimator': [KernMD()]}, n_jobs=2, cv=KFold(2),
                             scoring=_score, error_score='raise')
        fit_shared_fold_search(fresh, X, y)
        assert fresh.best_score_ == 1.
