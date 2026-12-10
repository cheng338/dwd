"""Protect feature, target and fit-parameter values in public search folds."""
from collections import ChainMap, OrderedDict, UserDict, UserList, deque
from collections.abc import Mapping, Sequence
from abc import ABCMeta
from os import getpid

import numpy as np
import pytest
from joblib import parallel_config
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.model_selection import GridSearchCV, KFold

from dwd.kern_md import KernMD
from dwd.model_selection import fit_shared_fold_search

pd = pytest.importorskip('pandas')
pytestmark = pytest.mark.usefixtures('search_parent_native_thread')


class _CheckTargets(RegressorMixin, BaseEstimator):
    def _values(self, X, y):
        rows = X[:, 0]
        assert y.index.name == 'row' and y.attrs == {'unit': 'target'}
        np.testing.assert_array_equal(y.index, rows + 71)
        values = y.to_numpy()
        expected = rows + 31
        if type(y) is pd.DataFrame:
            assert y.columns.name == 'outcomes'
            expected = np.column_stack((expected, -expected))
        else:
            assert y.name == 'class'
        np.testing.assert_array_equal(values, expected)
        return float(np.mean(values))

    def _weights(self, X, sample_weight):
        assert type(sample_weight) is pd.Series and sample_weight.name == 'weight'
        assert sample_weight.attrs == {'unit': 'weight'}
        np.testing.assert_array_equal(sample_weight.index, X[:, 0] + 71)
        np.testing.assert_array_equal(sample_weight, X[:, 0] + 23)

    def fit(self, X, y, sample_weight):
        self._values(X, y)
        self._weights(X, sample_weight)
        self.target_ = y
        self.weights_ = sample_weight
        return self

    def score(self, X, y, sample_weight=None):
        if sample_weight is not None:
            self._weights(X, sample_weight)
        return self._values(X, y)


def _private_array(tmp_path, name, values):
    path = tmp_path / (name + '.npy')
    np.save(path, np.zeros_like(values))
    result = np.load(path, mmap_mode='c')
    result[:] = values
    return result


@pytest.mark.parametrize('table', [False, True])
@pytest.mark.parametrize('backend,jobs,private', [('loky', 2, True), ('loky', 2, False),
                                                  ('threading', 2, True), ('loky', 1, True)])
def test_pandas_target_and_sample_weight_keep_fold_values_and_parent_ownership(tmp_path, table, backend, jobs, private):
    rows = np.arange(12)
    def buffer(name, values):
        return _private_array(tmp_path, name, values) if private else values.copy()

    index = pd.Index(buffer('index', rows + 71), name='row', copy=False)
    labels = rows + 31
    if table:
        y = pd.DataFrame(buffer('y', np.column_stack((labels, -labels))), index=index,
                         columns=pd.Index(['first', 'second'], name='outcomes'), copy=False)
    else:
        y = pd.Series(buffer('y', labels), index=index, name='class', copy=False)
    y.attrs['unit'] = 'target'
    weights = pd.Series(buffer('weights', rows + 23), index=index, name='weight', copy=False)
    weights.attrs['unit'] = 'weight'
    opts = {'inner_max_num_threads': 1} if backend == 'loky' else {}
    with parallel_config(backend=backend, n_jobs=jobs, **opts):
        search = GridSearchCV(_CheckTargets(), {}, cv=KFold(2), n_jobs=None, error_score='raise')
        fit_shared_fold_search(search, rows[:, None], y, sample_weight=weights)
    np.testing.assert_array_equal([search.cv_results_['split0_test_score'][0],
                                   search.cv_results_['split1_test_score'][0]],
                                  [0., 0.] if table else [33.5, 39.5])
    assert search.best_estimator_.target_ is y
    assert search.best_estimator_.weights_ is weights


@pytest.mark.parametrize('container', ['array', 'series'])
def test_mapped_object_targets_and_weights_stay_on_caller(tmp_path, monkeypatch, container):
    from joblib.parallel import LokyBackend
    def unexpected(*args, **kwargs):
        pytest.fail('Attempted to submit a file-backed object target or weight.')

    monkeypatch.setattr(LokyBackend, 'submit', unexpected)
    values = np.memmap(tmp_path / 'objects.bin', mode='w+', dtype=object, shape=(12,))
    values[:] = ['a', 'b'] * 6
    argument = pd.Series(values, dtype=object, copy=False) if container == 'series' else values
    X = np.arange(12.)[:, None]
    try:
        with parallel_config(backend='loky', inner_max_num_threads=1):
            for y, params in ((argument, {}), (np.arange(12), {'sample_weight': argument})):
                search = GridSearchCV(_CheckTargets(), {}, cv=KFold(2), n_jobs=2, error_score='raise')
                with pytest.raises(ValueError, match='file-backed object'):
                    fit_shared_fold_search(search, X, y, **params)
    finally:
        values._mmap.close()


class _PassiveText(np.str_):
    pass


class _TextWithState(np.str_):
    __slots__ = ('tag',)


class _CustomConstruction(np.str_):
    def __new__(cls, payload):
        return super().__new__(cls, payload)


@pytest.mark.parametrize('container', ['array', 'series', 'list-column', 'tuple-column', 'array-column',
                                      'masked', 'extension', 'subclass'])
def test_boxed_numpy_unicode_survives_serial_and_process_scoring(container):
    values = np.empty(12, dtype=object)
    values[::2] = np.str_('a')
    values[1::2] = np.str_('a\0')
    X = np.tile([-2., 2.], 6).reshape(-1, 1)
    if container == 'series':
        y = pd.Series(values, dtype=object)
    elif container == 'extension':
        y = pd.Series(pd.array(values, dtype=pd.StringDtype(storage='python'), copy=False))
    elif container == 'list-column':
        y = [[value] for value in values]
    elif container == 'tuple-column':
        y = tuple((value,) for value in values)
    elif container == 'array-column':
        y = [values[i:i+1] for i in range(len(values))]
    elif container == 'masked':
        y = np.ma.array(values, mask=False)
    elif container == 'subclass':
        y = np.fromiter((_PassiveText(str.__getitem__(v, slice(None))) for v in values), dtype=object)
    else:
        y = values
    for jobs in (1, 2):
        with parallel_config(backend='loky', inner_max_num_threads=1):
            search = GridSearchCV(KernMD(), {}, cv=KFold(2), n_jobs=jobs, error_score='raise')
            fit_shared_fold_search(search, X, y)
        np.testing.assert_array_equal(search.cv_results_['mean_test_score'], [1.])
        assert all(isinstance(value, str) for value in search.best_estimator_.classes_)
        np.testing.assert_array_equal(search.predict(X), values)


class _ReadBoxedBytes(RegressorMixin, BaseEstimator):
    def fit(self, X, y):
        assert self.score(X, y) == 1.
        return self

    def score(self, X, y):
        assert type(y) is pd.Index and y.name == 'id'
        return float(all(type(value) is np.bytes_ and bytes.__getitem__(value, slice(None))
                         == (b'x\0' if row % 2 else b'x') for row, value in zip(X[:, 0], y)))


def test_process_folds_keep_numpy_byte_scalar_type_and_payload_in_index():
    rows = np.arange(12)
    values = np.empty(12, dtype=object)
    values[::2] = np.bytes_(b'x')
    values[1::2] = np.bytes_(b'x\0')
    y = pd.Index(values, dtype=object, name='id')
    with parallel_config(backend='loky', n_jobs=2, inner_max_num_threads=1):
        search = GridSearchCV(_ReadBoxedBytes(), {}, cv=KFold(2), error_score='raise')
        fit_shared_fold_search(search, rows[:, None], y)
    assert search.best_score_ == 1.


class _CheckTextState(RegressorMixin, BaseEstimator):
    def fit(self, X, y):
        assert self.score(X, y) == 1.
        return self

    def score(self, X, y):
        names = (y.name, y.index.name)
        expected = ((np.str_, str, 'dependent\0'), (np.bytes_, bytes, b'index\0'))
        for name, (cls, base, payload) in zip(names, expected):
            value = name[1] if type(name) is tuple else name
            assert type(value) is cls and base.__getitem__(value, slice(None)) == payload
        if y.dtype.kind == 'i':
            return float(np.array_equal(y, X[:, 0]))
        return float(all(type(value) is _TextWithState and value.tag == row and
                         str.__getitem__(value, slice(None)) == ('a\0' if row % 2 else 'a')
                         for row, value in zip(X[:, 0], y)))


@pytest.mark.parametrize('tuple_names', [False, True])
@pytest.mark.parametrize('scalar_state', [False, True])
def test_worker_preserves_subclass_state_and_pandas_names(tuple_names, scalar_state):
    rows = np.arange(12)
    values = np.empty(len(rows), dtype=object)
    for i, row in enumerate(rows):
        value = _TextWithState('a\0' if row % 2 else 'a')
        value.tag = row
        values[i] = value
    series_name, index_name = np.str_('dependent\0'), np.bytes_(b'index\0')
    if tuple_names:
        series_name, index_name = ('column', series_name), ('axis', index_name)
    y = pd.Series(values if scalar_state else rows, name=series_name, index=pd.Index(rows, name=index_name),
                  dtype=object if scalar_state else rows.dtype)
    with parallel_config(backend='loky', n_jobs=2, inner_max_num_threads=1):
        search = GridSearchCV(_CheckTextState(), {}, cv=KFold(2), error_score='raise')
        fit_shared_fold_search(search, rows[:, None], y)
    assert search.best_score_ == 1.


def test_opaque_numpy_text_subclass_reports_public_process_guidance():
    values = np.fromiter((_CustomConstruction('a\0' if i % 2 else 'a') for i in range(12)), dtype=object)
    rows = np.tile([-1., 1.], 6).reshape(-1, 1)
    search = GridSearchCV(KernMD(), {}, cv=KFold(2), n_jobs=2, error_score='raise')
    with parallel_config(backend='threading'):
        fit_shared_fold_search(search, rows, values)
        assert search.best_score_ == 1.
    fresh = GridSearchCV(KernMD(), {}, cv=KFold(2), n_jobs=2, error_score='raise')
    with parallel_config(backend='loky', inner_max_num_threads=1):
        with pytest.raises(ValueError, match='NumPy text subclass.*shared-memory'):
            fit_shared_fold_search(fresh, rows, values)


@pytest.mark.parametrize('reused', [False, True])
def test_opaque_fold_input_is_rejected_only_on_process_submission(reused):
    from pickle import PicklingError
    from test_shared_fold_backend_selection import _ChangingLoky

    rows = np.tile([-1., 1.], 6)[:, None]
    values = np.fromiter((_CustomConstruction('a\0' if i % 2 else 'a') for i in range(12)), dtype=object)
    search = GridSearchCV(KernMD(), {}, cv=KFold(2), n_jobs=2, error_score='raise')
    native_failure = None
    if reused:
        with parallel_config(backend=_ChangingLoky(2, 1), inner_max_num_threads=1):
            fit_shared_fold_search(search, rows, values)
        assert search.best_score_ == 1.
        previous = search.best_estimator_
        stock = GridSearchCV(KernMD(), {}, cv=KFold(2), n_jobs=2, error_score='raise')
        with parallel_config(backend='threading'):
            stock.fit(rows, values)
        with parallel_config(backend='loky', inner_max_num_threads=1):
            try:
                stock.fit(rows, np.arange(12) % 2)
            except PicklingError as error:
                native_failure = type(error), error.args, type(error.__cause__)
    with parallel_config(backend='loky', inner_max_num_threads=1):
        if native_failure is None:
            with pytest.raises(ValueError, match='NumPy text subclass.*shared-memory'):
                fit_shared_fold_search(search, rows, values)
        else:
            with pytest.raises(PicklingError) as caught:
                fit_shared_fold_search(search, rows, values)
            error = caught.value
            assert (type(error), error.args, type(error.__cause__)) == native_failure
            assert any('direct fold input' in note and 'shared-memory backend' in note for note in error.__notes__)
    if reused:
        assert search.best_estimator_ is previous
    with parallel_config(backend='threading'):
        fit_shared_fold_search(search, rows, values)
    assert search.best_score_ == 1.


class _UnpicklableScore:
    def __call__(self, estimator, X, y):
        return estimator.score(X, y)

    def __reduce__(self):
        raise RuntimeError('Unpicklable scorer state')


@pytest.mark.parametrize('scalar', [_PassiveText, _CustomConstruction])
def test_fold_input_preserves_native_unrelated_pickle_error(scalar):
    from pickle import PicklingError

    rows = np.tile([-1., 1.], 6)[:, None]
    values = np.fromiter((scalar('left' if i % 2 else 'right') for i in range(12)), dtype=object)
    outcomes = []
    for method in (GridSearchCV.fit, fit_shared_fold_search):
        search = GridSearchCV(KernMD(), {}, cv=KFold(2), n_jobs=2, error_score='raise', scoring=_UnpicklableScore())
        with parallel_config(backend='loky', inner_max_num_threads=1):
            with pytest.raises(PicklingError) as caught:
                method(search, rows, values)
        error = caught.value
        outcomes.append((type(error), error.args, type(error.__cause__)))
        has_direct_note = any('direct fold input' in note for note in getattr(error, '__notes__', ()))
        assert has_direct_note == (method is fit_shared_fold_search and scalar is _CustomConstruction)
    assert outcomes[0] == outcomes[1]


@pytest.mark.parametrize('opaque_history', [False, True])
def test_reused_search_with_supported_new_input_matches_native_search(opaque_history):
    from pickle import PicklingError

    rows = np.tile([-1., 1.], 6)[:, None]
    numeric = np.arange(12) % 2
    scalar = _CustomConstruction if opaque_history else _PassiveText
    old = np.fromiter((scalar('a\0' if i % 2 else 'a') for i in range(12)), dtype=object)
    outcomes = []
    for method in (GridSearchCV.fit, fit_shared_fold_search):
        search = GridSearchCV(KernMD(), {}, cv=KFold(2), n_jobs=2, error_score='raise')
        with parallel_config(backend='threading'):
            method(search, rows, old)
        assert search.best_score_ == 1.
        with parallel_config(backend='loky', inner_max_num_threads=1):
            try:
                method(search, rows, numeric)
            except PicklingError as error:
                assert not any('direct fold input' in note for note in getattr(error, '__notes__', ()))
                outcomes.append((type(error), error.args))
            else:
                outcomes.append(search.best_score_)
    # sklearn versions that capture a prior opaque best estimator can fail
    # when sending their callback state even though the new input is valid.
    assert outcomes[0] == outcomes[1]
    if not opaque_history:
        assert outcomes[1] == 1.


def test_target_and_weight_snapshots_include_edits_made_by_splitter(tmp_path):
    rows = np.arange(12)
    target = _private_array(tmp_path, 'target', -rows)
    weights = _private_array(tmp_path, 'weights', -rows)
    index = pd.Index(rows + 71, name='row')
    y = pd.Series(target, index=index, name='class', copy=False)
    y.attrs['unit'] = 'target'
    w = pd.Series(weights, index=index, name='weight', copy=False)
    w.attrs['unit'] = 'weight'

    def splits():
        target[:] = rows + 31
        weights[:] = rows + 23
        yield rows[:6], rows[6:]
        yield rows[6:], rows[:6]

    with parallel_config(backend='loky', n_jobs=2, inner_max_num_threads=1):
        search = GridSearchCV(_CheckTargets(), {}, cv=splits(), n_jobs=None, error_score='raise')
        fit_shared_fold_search(search, rows[:, None], y, sample_weight=w)
    assert search.best_score_ == 36.5
    assert search.best_estimator_.target_ is y and search.best_estimator_.weights_ is w


class _CheckFeatureText(RegressorMixin, BaseEstimator):
    def __init__(self, component):
        self.component = component

    def fit(self, X, y):
        assert self.score(X, y) == 1.
        self.original_ = X
        return self

    def score(self, X, y):
        if self.component == 'column':
            value = X.columns[1]
        elif self.component == 'column-name':
            value = X.columns.name
        elif self.component == 'index-name':
            value = X.index.name[1]
        elif self.component == 'ordinary':
            return float(type(X.columns.name) is str and X.columns.name == 'features'
                         and list(X.columns) == ['noise', 'signal'])
        else:
            cells = X.iloc[:, 1] if type(X) is pd.DataFrame else X[:, 1]
            return float(all(type(item) is np.str_ and str.__getitem__(item, slice(None)) == 'signal\0'
                             for item in cells))
        return float(type(value) is np.str_ and str.__getitem__(value, slice(None)) == 'signal\0')


@pytest.mark.parametrize('component', ['ordinary', 'column', 'column-name', 'index-name', 'frame-data', 'array-data'])
def test_feature_text_preserves_fold_scores_and_native_numeric_buffers(monkeypatch, component):
    from dwd import model_selection as helper
    from joblib._memmapping_reducer import ArrayMemmapForwardReducer

    rows = np.arange(12)
    data = np.column_stack((rows, -rows))
    text = np.str_('signal\0')
    if component.endswith('data'):
        data = data.astype(object)
        data[:, 1] = text
    columns = pd.Index(['noise', text if component == 'column' else 'signal'], dtype=object,
                       name=text if component == 'column-name' else 'features')
    index = pd.Index(rows, name=('axis', text) if component == 'index-name' else 'rows')
    X = data if component == 'array-data' else pd.DataFrame(data, index=index, columns=columns, copy=False)
    transfers, protected = [], []
    original_reduce = ArrayMemmapForwardReducer.__call__
    original_pickle = helper._portable_fold_pickle

    def observe_transfer(self, array):
        reduction = original_reduce(self, array)
        if array.size == data.size and np.shares_memory(array, data):
            transfers.append(reduction[0].__name__)
        return reduction

    def observe_pickle(*args):
        protected.append(True)
        return original_pickle(*args)

    monkeypatch.setattr(ArrayMemmapForwardReducer, '__call__', observe_transfer)
    monkeypatch.setattr(helper, '_portable_fold_pickle', observe_pickle)
    for jobs in (1, 2):
        with parallel_config(backend='loky', n_jobs=jobs, inner_max_num_threads=1, max_nbytes=32):
            search = GridSearchCV(_CheckFeatureText(component), {}, cv=KFold(2), error_score='raise')
            fit_shared_fold_search(search, X, rows)
        np.testing.assert_array_equal([search.cv_results_[f'split{i}_test_score'][0] for i in range(2)], [1., 1.])
        assert search.best_estimator_.original_ is X
        if jobs == 1:
            assert not protected
    if not component.endswith('data'):
        assert 'load_temporary_memmap' in transfers
    assert bool(protected) is (component != 'ordinary')


def test_process_capable_backend_running_inline_receives_original_boxed_feature_frame(monkeypatch):
    from dwd import model_selection as helper
    from test_shared_fold_backend_selection import _ChangingLoky

    rows = np.arange(12)
    X = pd.DataFrame({'signal': rows})
    X.columns.name = np.str_('signal\0')
    original_bind = helper._call_with_fold_arguments
    local_folds = []

    def observed(function, estimator, features, target, *args, **kwargs):
        assert features.original is X
        local_folds.append(True)
        return original_bind(function, estimator, features, target, *args, **kwargs)

    monkeypatch.setattr(helper, '_call_with_fold_arguments', observed)
    with parallel_config(backend=_ChangingLoky(2, 1), inner_max_num_threads=1):
        search = GridSearchCV(_CheckFeatureText('column-name'), {}, cv=KFold(2), n_jobs=2, error_score='raise')
        fit_shared_fold_search(search, X, rows)
    assert len(local_folds) == 2 and search.best_score_ == 1. and search.best_estimator_.original_ is X


def test_mapped_object_in_feature_metadata_is_refused_before_submit(tmp_path, monkeypatch):
    from joblib.parallel import LokyBackend

    def unexpected(*args, **kwargs):
        pytest.fail('Attempted to submit a file-backed object feature attribute.')

    monkeypatch.setattr(LokyBackend, 'submit', unexpected)
    rows = np.arange(12)
    X = pd.DataFrame({'signal': rows})
    X.columns.name = np.str_('signal\0')
    values = np.memmap(tmp_path / 'attr.bin', mode='w+', dtype=object, shape=(1,))
    try:
        values[0] = 'caller'
        X.attrs['extra'] = {'array': [values]}
        with parallel_config(backend='loky', inner_max_num_threads=1):
            search = GridSearchCV(_CheckFeatureText('column-name'), {}, cv=KFold(2), n_jobs=2, error_score='raise')
            with pytest.raises(ValueError, match='file-backed object'):
                fit_shared_fold_search(search, X, rows)
    finally:
        X.attrs.clear()
        values._mmap.close()


@pytest.mark.parametrize('container', ['series', 'index', 'extension'])
def test_one_dimensional_text_pipeline_preserves_pandas_documents(container):
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.pipeline import make_pipeline
    from sklearn.tree import DecisionTreeClassifier

    y = np.arange(16) % 2
    values = np.fromiter((np.str_('word\0' if label else 'word') for label in y), dtype=object)
    if container == 'series':
        X = pd.Series(values, dtype=object)
    elif container == 'index':
        X = pd.Index(values, dtype=object)
    else:
        X = pd.array(values, dtype=pd.StringDtype(storage='python'), copy=False)
    model = make_pipeline(CountVectorizer(analyzer='char'), DecisionTreeClassifier(random_state=0))
    for jobs in (1, 2):
        with parallel_config(backend='loky', n_jobs=jobs, inner_max_num_threads=1):
            search = GridSearchCV(model, {}, cv=KFold(2), error_score='raise')
            fit_shared_fold_search(search, X, y)
        assert search.best_score_ == 1. and search.score(X, y) == 1.


class _CheckNumericFeature(RegressorMixin, BaseEstimator):
    def fit(self, X, y):
        assert self.score(X, y) == 1.
        self.original_ = X
        return self

    def score(self, X, y):
        assert type(X.name) is np.str_ and str.__getitem__(X.name, slice(None)) == 'value\0'
        if type(X) is pd.Series:
            assert type(X.index.name) is np.str_ and str.__getitem__(X.index.name, slice(None)) == 'rows\0'
        return float(np.array_equal(np.asarray(X), y + 31))


@pytest.mark.parametrize('container', ['series', 'index'])
def test_private_named_numeric_features_for_one_dimensional_estimator(tmp_path, container):
    rows = np.arange(12)
    values = _private_array(tmp_path, 'features', rows + 31)
    name = np.str_('value\0')
    X = (pd.Series(values, name=name, index=pd.Index(rows, name=np.str_('rows\0')), copy=False)
         if container == 'series' else pd.Index(values, name=name, copy=False))
    with parallel_config(backend='loky', n_jobs=2, inner_max_num_threads=1):
        search = GridSearchCV(_CheckNumericFeature(), {}, cv=KFold(2), error_score='raise')
        fit_shared_fold_search(search, X, rows)
    assert search.best_score_ == 1. and search.best_estimator_.original_ is X
    np.testing.assert_array_equal(np.load(tmp_path / 'features.npy'), np.zeros(12))


@pytest.mark.parametrize('container', ['list', 'tuple', 'csr', 'csc'])
def test_composite_numeric_features_preserve_private_and_owning_values(tmp_path, container):
    from scipy.sparse import csr_matrix
    from sklearn.tree import DecisionTreeClassifier

    y = np.arange(16) % 2
    signs = 4. * y - 2.
    for private in (False, True):
        values = _private_array(tmp_path, 'signal', signs) if private else signs.copy()
        if container in ('csr', 'csc'):
            X = csr_matrix((values, np.zeros(16, dtype='i4'), np.arange(17, dtype='i4')), shape=(16, 1), copy=False)
            if container == 'csc':
                X = X.tocsc()
                X.data = values
            model = DecisionTreeClassifier(random_state=0)
        else:
            X = [values[i:i + 1] for i in range(len(values))]
            if container == 'tuple':
                X = tuple(X)
            model = KernMD()
        for backend in ('threading', 'loky'):
            opts = {'inner_max_num_threads': 1} if backend == 'loky' else {}
            with parallel_config(backend=backend, n_jobs=2, **opts):
                search = GridSearchCV(model, {}, cv=KFold(2), error_score='raise')
                fit_shared_fold_search(search, X, y)
            assert search.best_score_ == 1. and search.score(X, y) == 1.


class _CheckSparseArgument(RegressorMixin, BaseEstimator):
    def fit(self, X, y, calibration=None):
        values = y if calibration is None else calibration
        np.testing.assert_array_equal(values.toarray().ravel(), X[:, 0] + 31)
        self.original_ = values
        return self

    def score(self, X, y):
        values = y.toarray().ravel() if hasattr(y, 'toarray') else y
        return float(np.array_equal(values, X[:, 0] + 31))


@pytest.mark.parametrize('role', ['target', 'fit-param'])
def test_ordinary_sparse_target_and_direct_fit_parameter_keep_private_numeric_values(tmp_path, role):
    from scipy.sparse import csr_matrix

    rows = np.arange(12)
    values = _private_array(tmp_path, 'private-sparse', rows + 31)
    sparse = csr_matrix((values, np.zeros(12, dtype='i4'), np.arange(13, dtype='i4')), shape=(12, 1), copy=False)
    y, params = (sparse, {}) if role == 'target' else (rows + 31, {'calibration': sparse})
    with parallel_config(backend='loky', n_jobs=2, inner_max_num_threads=1):
        search = GridSearchCV(_CheckSparseArgument(), {}, cv=KFold(2), error_score='raise')
        fit_shared_fold_search(search, rows[:, None], y, **params)
    assert search.best_score_ == 1. and search.best_estimator_.original_ is sparse


def test_nested_object_feature_mapping_is_refused_before_submit(tmp_path, monkeypatch):
    from joblib.parallel import LokyBackend

    def unexpected(*args, **kwargs):
        pytest.fail('Attempted to submit a nested file-backed object feature array.')

    monkeypatch.setattr(LokyBackend, 'submit', unexpected)
    values = np.memmap(tmp_path / 'nested-objects.bin', mode='w+', dtype=object, shape=12)
    try:
        values[:] = list(range(12))
        X = [values[i:i + 1] for i in range(12)]
        with parallel_config(backend='loky', n_jobs=2, inner_max_num_threads=1):
            search = GridSearchCV(KernMD(), {}, cv=KFold(2), error_score='raise')
            with pytest.raises(ValueError, match='file-backed object'):
                fit_shared_fold_search(search, X, np.arange(12) % 2)
    finally:
        values._mmap.close()


@pytest.mark.parametrize('container', [UserList, deque])
@pytest.mark.parametrize('argument', ['features', 'target'])
def test_standard_sequences_keep_boxed_text_in_public_search(container, argument):
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.pipeline import make_pipeline
    from sklearn.tree import DecisionTreeClassifier

    y = np.arange(16) % 2
    values = container(np.str_('word\0' if label else 'word') for label in y)
    if argument == 'features':
        X = values
        model = make_pipeline(CountVectorizer(analyzer='char'), DecisionTreeClassifier(random_state=0))
    else:
        X = (2. * y - 1.)[:, None]
        y = values
        model = KernMD()
    for jobs in (1, 2):
        with parallel_config(backend='loky', n_jobs=jobs, inner_max_num_threads=1):
            search = GridSearchCV(model, {}, cv=KFold(2), error_score='raise')
            fit_shared_fold_search(search, X, y)
        assert search.best_score_ == 1. and search.score(X, y) == 1.


class _CheckSequenceParameter(RegressorMixin, BaseEstimator):
    def fit(self, X, y, observations):
        for row, observed in zip(y, observations, strict=True):
            item = observed[0]
            assert type(item) is np.str_
            assert str.__getitem__(item, slice(None)) == ('word\0' if row % 2 else 'word')
        self.original_ = observations
        return self

    def score(self, X, y):
        return 1.


@pytest.mark.parametrize('outer,inner', [(deque, UserList), (UserList, deque)])
def test_nested_standard_sequence_fit_parameters_retain_values_and_parent_identity(outer, inner):
    rows = np.arange(12)
    values = outer(inner([np.str_('word\0' if row % 2 else 'word')]) for row in rows)
    with parallel_config(backend='loky', n_jobs=2, inner_max_num_threads=1):
        search = GridSearchCV(_CheckSequenceParameter(), {}, cv=KFold(2), error_score='raise')
        fit_shared_fold_search(search, rows[:, None], rows, observations=values)
    assert search.best_score_ == 1. and search.best_estimator_.original_ is values


@pytest.mark.parametrize('argument', ['features', 'target', 'fit-param'])
def test_nested_standard_sequence_object_mapping_is_refused_before_submit(tmp_path, monkeypatch, argument):
    from joblib.parallel import LokyBackend

    def unexpected(*args, **kwargs):
        pytest.fail('Attempted to submit file-backed object storage in a standard sequence.')

    monkeypatch.setattr(LokyBackend, 'submit', unexpected)
    rows = np.arange(12)
    mapped = np.memmap(tmp_path / 'sequence-objects.bin', mode='w+', dtype=object, shape=12)
    try:
        mapped[:] = list(rows)
        wrapped = UserList(deque([mapped[i:i + 1]]) for i in range(12))
        X = wrapped if argument == 'features' else rows[:, None]
        y = wrapped if argument == 'target' else rows
        params = {'observations': wrapped} if argument == 'fit-param' else {}
        with parallel_config(backend='loky', n_jobs=2, inner_max_num_threads=1):
            search = GridSearchCV(_CheckSequenceParameter(), {}, cv=KFold(2), error_score='raise')
            with pytest.raises(ValueError, match='file-backed object'):
                fit_shared_fold_search(search, X, y, **params)
    finally:
        mapped._mmap.close()


class _IndexedDocuments:
    def __init__(self, values):
        self.values = list(values)
        self.iterations = 0

    def __len__(self):
        return len(self.values)

    def __getitem__(self, i):
        return self.values[i]

    def __iter__(self):
        self.iterations += 1
        return iter(self.values)


class _ReadOnlyDocuments(_IndexedDocuments, Sequence):
    pass


class _NamedDocuments(_ReadOnlyDocuments):
    def keys(self):
        raise AssertionError('Positional access does not use document keys.')


class _UnhashableMeta(ABCMeta):
    __hash__ = None


class _UnhashableDocuments(_ReadOnlyDocuments, metaclass=_UnhashableMeta):
    pass


class _RegisteredDocuments(_IndexedDocuments):
    pass


Sequence.register(_RegisteredDocuments)


@pytest.mark.parametrize('container', [_IndexedDocuments, _ReadOnlyDocuments, _NamedDocuments, _RegisteredDocuments])
def test_sized_positional_targets_keep_worker_values_without_parent_iteration(container):
    labels = container(np.str_('word\0' if row % 2 else 'word') for row in range(12))
    X = np.tile([-1., 1.], 6)[:, None]
    with parallel_config(backend='loky', n_jobs=2, inner_max_num_threads=1):
        search = GridSearchCV(KernMD(), {}, cv=KFold(2), refit=False, error_score='raise')
        fit_shared_fold_search(search, X, labels)
    assert search.best_score_ == 1. and labels.iterations == 0


def test_unhashable_sequence_keeps_native_search_admission():
    from dwd.model_selection import _application_sequence

    labels = _UnhashableDocuments(np.str_('word\0' if row % 2 else 'word') for row in range(12))
    assert _application_sequence(labels)
    X = np.tile([-1., 1.], 6)[:, None]
    stock = GridSearchCV(KernMD(), {}, cv=KFold(2), n_jobs=1, refit=False, error_score='raise')
    try:
        stock.fit(X, labels)
    except TypeError as original:
        # Some SciPy versions require the class to be hashable when
        # sklearn.indexable checks it against the SparseABC.
        assert 'unhashable' in str(original)
        for jobs in (1, 2):
            search = stock.set_params(n_jobs=jobs)
            with pytest.raises(TypeError) as actual:
                fit_shared_fold_search(search, X, labels)
            assert str(actual.value) == str(original)
    else:
        with parallel_config(backend='loky', n_jobs=2, inner_max_num_threads=1):
            search = stock.set_params(n_jobs=None)
            fit_shared_fold_search(search, X, labels)
        assert search.best_score_ == 1.


class _ArrayDocuments(_IndexedDocuments):
    def __array__(self, dtype=None, copy=None):
        raise AssertionError('No NumPy conversion is needed to serialize these observations.')


def test_application_sequence_features_and_nested_fit_parameters_preserve_native_calls():
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.pipeline import make_pipeline
    from sklearn.tree import DecisionTreeClassifier

    rows = np.arange(12)
    values = [np.str_('word\0' if row % 2 else 'word') for row in rows]
    X = _ArrayDocuments(values)
    observations = _ArrayDocuments([_IndexedDocuments([value]) for value in values])
    with parallel_config(backend='loky', n_jobs=2, inner_max_num_threads=1):
        model = make_pipeline(CountVectorizer(analyzer='char'), DecisionTreeClassifier(random_state=0))
        search = GridSearchCV(model, {}, cv=KFold(2), refit=False, error_score='raise')
        fit_shared_fold_search(search, X, rows % 2)
        assert search.best_score_ == 1.
        search = GridSearchCV(_CheckSequenceParameter(), {}, cv=KFold(2), refit=False, error_score='raise')
        fit_shared_fold_search(search, rows[:, None], rows, observations=observations)
        assert search.best_score_ == 1.
    assert X.iterations == observations.iterations == 0


def _scoring_pid(estimator, X, y):
    return getpid()


@pytest.mark.parametrize('container, outer', [
    (dict, list), (OrderedDict, list), (UserDict, list), (ChainMap, list),
    (set, list), (frozenset, list), (set, tuple), (frozenset, tuple),
])
@pytest.mark.parametrize('scalar', [str, np.str_])
def test_public_vectorizers_preserve_composite_features(container, scalar, outer):
    from sklearn.feature_extraction import DictVectorizer, FeatureHasher
    from sklearn.pipeline import make_pipeline
    from sklearn.tree import DecisionTreeClassifier

    y = np.arange(16) % 2
    keys = [scalar('field\0' if label else 'field') for label in y]
    if container in (set, frozenset):
        X = outer(container([key]) for key in keys)
        vectorizer = FeatureHasher(input_type='string', n_features=1024)
    else:
        X = [container({key: 1}) for key in keys]
        vectorizer = DictVectorizer()
    model = make_pipeline(vectorizer, DecisionTreeClassifier(random_state=0))
    scoring = {'accuracy': 'accuracy', 'pid': _scoring_pid}
    for backend, jobs in [('loky', 1), ('threading', 2), ('loky', 2)]:
        opts = {'inner_max_num_threads': 1} if backend == 'loky' else {}
        with parallel_config(backend=backend, n_jobs=jobs, **opts):
            search = GridSearchCV(model, {}, cv=KFold(2), scoring=scoring, refit='accuracy', error_score='raise')
            fit_shared_fold_search(search, X, y)
        assert search.best_score_ == 1. and search.score(X, y) == 1.
        for fold in range(2):
            assert search.cv_results_[f'split{fold}_test_accuracy'][0] == 1.
            pid = search.cv_results_[f'split{fold}_test_pid'][0]
            assert bool(pid != getpid()) == (backend == 'loky' and jobs == 2)


class _StoredMapping(Mapping):
    def __init__(self, payload):
        self.payload = payload
        self.reads = 0

    def __getitem__(self, key):
        self.reads += 1
        return self.payload[key]

    def __iter__(self):
        self.reads += 1
        return iter(self.payload)

    def __len__(self):
        return len(self.payload)

    def items(self):
        self.reads += 1
        return self.payload.items()


class _CompositeParameter:
    def __init__(self, observations):
        self.observations = observations


class _CheckComposite(RegressorMixin, BaseEstimator):
    def __init__(self, role):
        self.role = role

    def _check(self, observations, rows):
        for observation, row in zip(observations, rows, strict=True):
            mapping = observation.payload
            key, = mapping.keys()
            values, categories = mapping[key]
            expected = 'field\0' if row % 2 else 'field'
            assert type(key) is np.str_ and str.__getitem__(key, slice(None)) == expected
            category, = categories
            assert type(category) is np.str_ and str.__getitem__(category, slice(None)) == expected
            np.testing.assert_array_equal(values, [row + 31])

    def fit(self, X, y, metadata=None):
        if self.role == 'parameter':
            self._check(metadata.observations, range(12))
            self.original_ = metadata
        else:
            observations, rows = (X, y) if self.role == 'features' else (y, X[:, 0])
            self._check(observations, rows)
            self.original_ = observations
        return self

    def score(self, X, y):
        if self.role != 'parameter':
            observations, rows = (X, y) if self.role == 'features' else (y, X[:, 0])
            self._check(observations, rows)
        return 1.


@pytest.mark.parametrize('role', ['features', 'target', 'parameter'])
def test_opaque_composite_data_uses_actual_scalar_and_numeric_storage_without_extra_access(tmp_path, role):
    rows = np.arange(12)
    private = _private_array(tmp_path, 'rows', rows + 31)
    observations = []
    for row in rows:
        key = np.str_('field\0' if row % 2 else 'field')
        observations.append(_StoredMapping(OrderedDict([(key, (private[row:row + 1], frozenset([key])))])))
    metadata = _CompositeParameter(observations)
    X = observations if role == 'features' else rows[:, None]
    y = observations if role == 'target' else rows
    params = {'metadata': metadata} if role == 'parameter' else {}
    with parallel_config(backend='loky', n_jobs=2, inner_max_num_threads=1, max_nbytes=1):
        search = GridSearchCV(_CheckComposite(role), {}, cv=KFold(2), error_score='raise')
        fit_shared_fold_search(search, X, y, **params)
    assert search.best_score_ == 1.
    assert search.best_estimator_.original_ is (metadata if role == 'parameter' else observations)
    assert all(item.reads == 0 for item in observations)
    np.testing.assert_array_equal(np.load(tmp_path / 'rows.npy'), np.zeros(12))


class _ArrayOnly:
    def __init__(self, values):
        self.values = values
        self.conversions = 0

    def __array__(self, dtype=None, copy=None):
        self.conversions += 1
        return np.asarray(self.values, dtype=dtype)


def test_sklearn_normalized_target_is_protected_without_reinvoking_its_array_provider():
    rows = np.arange(12)
    X = np.where(rows % 2, 1., -1.)[:, None]
    values = np.fromiter((np.str_('sample\0' if row % 2 else 'sample') for row in rows), dtype=object)
    for jobs in (1, 2):
        y = _ArrayOnly(values)
        with parallel_config(backend='loky', n_jobs=jobs, inner_max_num_threads=1):
            search = GridSearchCV(KernMD(), {}, cv=KFold(2), error_score='raise')
            fit_shared_fold_search(search, X, y)
        assert search.best_score_ == 1. and y.conversions == 1


def test_opaque_pickle_state_refuses_mapped_object_array_in_caller(tmp_path):
    from pickle import dumps
    from dwd.model_selection import _WorkerFoldArgument

    mapped = np.memmap(tmp_path / 'opaque-objects.bin', mode='w+', dtype=object, shape=1)
    try:
        mapped[0] = 'caller'
        value = _StoredMapping({'payload': _CompositeParameter(mapped)})
        guarded = _WorkerFoldArgument(value, value, True, native_buffers=True)
        with pytest.raises(ValueError, match='file-backed object'):
            dumps(guarded)
        assert value.reads == 0
    finally:
        mapped._mmap.close()


def test_earlier_fold_scalar_state_pickle_global_still_loads():
    from pickle import loads
    from dwd._label_array import _restore_fold_scalar_state

    assert loads(b'cdwd.model_selection\n_restore_fold_scalar_state\n.') is _restore_fold_scalar_state


def test_set_feature_stream_preserves_native_order_and_builtin_buffers():
    from pickle import PickleBuffer, loads
    from dwd.model_selection import _portable_fold_pickle

    sparse_row = {str(index) for index in range(19)}
    for index in range(0, 19, 2):
        sparse_row.remove(str(index))
    rows = [sparse_row, sparse_row, frozenset([frozenset(['token']), b'end\0']),
            bytearray(b'bytes'), PickleBuffer(b'buffer')]
    ordinary = _portable_fold_pickle(rows, 5, [])
    guarded = _portable_fold_pickle(rows, 5, [], None, True)
    assert guarded == ordinary
    restored = loads(guarded)
    assert restored[0] is restored[1]


def test_set_feature_transfer_observes_live_row_after_an_earlier_capture():
    from pickle import dumps, loads
    from joblib import Parallel
    from dwd.model_selection import _WorkerFoldArgument

    row = {'current'}
    rows = [row, row]

    class Replace:
        def __init__(self, value):
            self.value = value

        def __reduce__(self):
            row.clear()
            row.add(self.value)
            return tuple, ()

    with parallel_config(backend='loky', inner_max_num_threads=1), Parallel(n_jobs=2) as parallel:
        direct = _WorkerFoldArgument(rows, rows, True, native_buffers=True, set_backend=parallel._backend)
        _, earlier, _, received = loads(dumps((Replace(np.str_('earlier\0')), rows, Replace('current'), direct)))
        assert next(iter(earlier[0])) != 'current'
        assert received == [{'current'}, {'current'}] and received[0] is received[1]
        assert received[0] is not earlier[0]
        row.clear()
        row.add(np.str_('late\0'))
        received = loads(dumps(direct))
        label, = received[0]
        assert type(label) is np.str_ and str.__getitem__(label, slice(None)) == 'late\0'
        assert received[0] is received[1]


def test_set_feature_fallback_preserves_registered_member_and_pickler_hooks(monkeypatch):
    from copyreg import dispatch_table
    from pickle import loads
    from joblib.externals.loky.backend.reduction import get_loky_pickler
    from dwd.model_selection import _portable_fold_pickle

    class Token:
        pass

    calls = []

    def reduce_token(value):
        calls.append(value)
        return str, ('registered',)

    token = Token()
    monkeypatch.setitem(dispatch_table, Token, reduce_token)
    assert loads(_portable_fold_pickle([{'ordinary'}, {token}], 5, [], None, True)) == [{'ordinary'}, {'registered'}]
    assert calls == [token]

    def fail_dump(self, value):
        raise ValueError('custom set dump')

    monkeypatch.setattr(get_loky_pickler(), 'dump', fail_dump)
    with pytest.raises(ValueError, match='custom set dump'):
        _portable_fold_pickle([{'ordinary'}], 5, [], None, True)


@pytest.mark.parametrize('change', ['renamed-setup', 'checked-dump', 'fast-descriptor'])
def test_set_feature_stream_honors_changed_pickler_implementations(monkeypatch, change):
    from inspect import getattr_static
    from pickle import loads
    from sys import modules
    from types import FunctionType
    from joblib.externals.loky.backend.reduction import get_loky_pickler
    from dwd.model_selection import _portable_fold_pickle

    base = get_loky_pickler()
    rows = [{'token'}]
    if change == 'renamed-setup':
        # A working initializer can use a differently named setup helper.
        init = getattr_static(base, '__init__', None)
        setup = getattr_static(base, '_set_dispatch_table', None)
        if (type(init) is not FunctionType or type(setup) is not FunctionType
                or '_set_dispatch_table' not in init.__code__.co_names):
            pytest.skip('Renaming the old table installer requires that private loky layout.')
        names = tuple('_install_table' if name == '_set_dispatch_table' else name for name in init.__code__.co_names)
        changed = FunctionType(init.__code__.replace(co_names=names), init.__globals__,
                               init.__name__, init.__defaults__, init.__closure__)
        monkeypatch.setattr(base, '__init__', changed)
        monkeypatch.setattr(base, '_install_table', setup, raising=False)
        monkeypatch.delattr(base, '_set_dispatch_table')
    elif change == 'checked-dump':
        parent = base.__bases__[0] if len(base.__bases__) == 1 else None
        dump = getattr_static(parent, 'dump', None)
        if (parent is None or parent.__module__ != 'cloudpickle.cloudpickle' or type(dump) is not FunctionType
                or dump.__code__.co_freevars != ('__class__',) or not dump.__closure__):
            pytest.skip('Replacing the cloudpickle driver requires its stock class closure.')
        namespace = vars(modules[parent.__module__])
        scope = {}
        exec("class Pickler:\n    def dump(self, obj):\n        if obj[0] == {'token'}:\n"
             "            raise ValueError('explicit dump check')\n        return super().dump(obj)", namespace, scope)
        changed = FunctionType(scope['Pickler'].dump.__code__, namespace, 'dump', closure=dump.__closure__)
        monkeypatch.setattr(parent, 'dump', changed)
        for accelerated in (False, True):
            with pytest.raises(ValueError, match='explicit dump check'):
                _portable_fold_pickle(rows, 5, [], None, accelerated)
        return
    else:
        def fail_fast(self):
            raise AssertionError('set transfer read a shadowing fast property')
        monkeypatch.setattr(base, 'fast', property(fail_fast))
    ordinary = _portable_fold_pickle(rows, 5, [])
    accelerated = _portable_fold_pickle(rows, 5, [], None, True)
    assert ordinary == accelerated and loads(accelerated) == rows


def test_set_feature_unknown_pickler_layout_uses_its_actual_dump(monkeypatch):
    from pickle import Pickler, loads
    from joblib.externals.loky.backend import reduction
    from dwd.model_selection import _portable_fold_pickle

    calls = []

    class Writer(Pickler):
        def dump(self, value):
            calls.append(value)
            return super().dump(value)

    monkeypatch.setattr(reduction, 'get_loky_pickler', lambda: Writer)
    rows = [{'token'}]
    assert loads(_portable_fold_pickle(rows, 5, [], None, True)) == rows
    assert len(calls) == 1 and calls[0] is rows


@pytest.mark.parametrize('change', ['callable', 'unbound', 'other-receiver', 'protocol'])
def test_set_feature_uses_configured_instance_dump_and_protocol(monkeypatch, change):
    from inspect import getattr_static
    from io import BytesIO
    from pickle import PickleBuffer, PicklingError
    from types import FunctionType
    from joblib.externals.loky.backend.reduction import get_loky_pickler
    from dwd.model_selection import _portable_fold_pickle

    base = get_loky_pickler()
    init = getattr_static(base, '__init__', None)
    if (type(init) is not FunctionType or len(base.__bases__) != 1
            or init.__code__.co_varnames[:4] != ('self', 'writer', 'reducers', 'protocol')
            or init.__code__.co_freevars != ('loky_pickler_cls',) or not init.__closure__):
        pytest.skip('This dependency variant changes the stock loky initializer signature and closure.')
    parent, = base.__bases__
    original_dump = getattr_static(parent, 'dump', None)
    if original_dump is None:
        pytest.skip('This variant selects an inherited pickler dump.')
    foreign = BytesIO()
    receiver = parent(foreign, protocol=5)
    calls = []

    def reject(value):
        calls.append(value)
        raise ValueError('configured instance dump')

    def configured(self, writer, reducers=None, protocol=5):
        init(self, writer, reducers=reducers, protocol=protocol)
        if change == 'callable':
            self.dump = reject
        elif change == 'unbound':
            self.dump = original_dump
        elif change == 'other-receiver':
            self.dump = receiver.dump

    if change == 'protocol':
        def driver(loky_pickler_cls):
            def configured_protocol(self, writer, reducers=None, protocol=5):
                loky_pickler_cls.__init__(self, writer, protocol=4)
            return configured_protocol
        code = driver(parent).__code__.replace(co_qualname=init.__code__.co_qualname)
        changed = FunctionType(code, init.__globals__, init.__name__, init.__defaults__, init.__closure__)
    else:
        code = configured.__code__.replace(co_qualname=init.__code__.co_qualname)
        changed = FunctionType(code, init.__globals__, init.__name__, configured.__defaults__, configured.__closure__)
    monkeypatch.setattr(base, '__init__', changed)
    rows = [{'token'}, PickleBuffer(b'data')] if change == 'protocol' else [{'token'}]
    for accelerated in (False, True):
        if change == 'other-receiver':
            assert _portable_fold_pickle(rows, 5, [], None, accelerated) == b''
            assert foreign.tell() > 0
        else:
            expected = {'callable': ValueError, 'unbound': TypeError, 'protocol': PicklingError}[change]
            with pytest.raises(expected) as caught:
                _portable_fold_pickle(rows, 5, [], None, accelerated)
            if accelerated:
                assert caught.value.args == baseline
            else:
                baseline = caught.value.args
    if change == 'callable':
        assert len(calls) == 2 and all(value is rows for value in calls)


def test_set_feature_search_with_stdlib_loky_pickler_in_subprocess():
    import json
    from pathlib import Path
    import subprocess
    import sys

    # Isolate the native binding so a regression reports the child's exit code.
    script = """
import json, sys
sys.path[:] = json.loads(sys.argv[1])
from joblib.externals.loky.backend.reduction import set_loky_pickler
from threadpoolctl import threadpool_limits
from test_pandas_worker_targets import test_public_vectorizers_preserve_composite_features
set_loky_pickler('pickle')
with threadpool_limits(limits=1):
    test_public_vectorizers_preserve_composite_features(set, str, list)
"""
    roots = [str(Path(__file__).resolve().parent), *sys.path]
    result = subprocess.run([sys.executable, '-IB', '-X', 'faulthandler', '-c', script, json.dumps(roots)],
                            capture_output=True, text=True, errors='replace', timeout=180)
    assert result.returncode == 0, f'Child exit {result.returncode}\n{result.stdout}{result.stderr}'
