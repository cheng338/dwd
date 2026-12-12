"""Public linear mean-difference scores, fitted-state replay and shared folds."""
from enum import IntEnum
from io import BytesIO
import pickle

import joblib
import numpy as np
import pytest
from joblib.parallel import ThreadingBackend
from scipy.sparse import coo_matrix, csr_matrix, lil_matrix
from sklearn import config_context
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from dwd import kernel_utils
from dwd.kern_md import KernMD, kern_md
from dwd.model_selection import fit_shared_fold_search


def _round_trip(model):
    stream = BytesIO()
    joblib.dump(model, stream)
    stream.seek(0)
    return joblib.load(stream)


def _pickle4(model):
    return pickle.loads(pickle.dumps(model, protocol=4))


class _BatchWidth(int):
    def __int__(self):
        return 1


@pytest.mark.parametrize('as_sparse', [False, True])
def test_centered_batch_width_scores_each_row_once(monkeypatch, as_sparse):
    from dwd._linear_kernmd import LinearMeanDifference

    model = KernMD().fit([[0.], [2.]], [0, 1])
    rows = np.arange(5.)[:, None]
    query = csr_matrix(rows) if as_sparse else rows
    batches = []
    original = LinearMeanDifference.score

    def record(plane, batch, basis):
        values = batch.toarray() if as_sparse else batch
        batches.append(values[:, 0].tolist())
        return original(plane, batch, basis)

    monkeypatch.setattr(LinearMeanDifference, 'score', record)
    width = _BatchWidth(2)
    scores = model.decision_function(query, prediction_batch_size=width)
    assert batches == [[0, 1], [2, 3], [4]]
    np.testing.assert_array_equal(scores, [-2., 0., 2., 4., 6.])
    batches.clear()
    model.prediction_batch_size = width
    labels = model.predict(query)
    assert batches == [[0, 1], [2, 3], [4]]
    np.testing.assert_array_equal(labels, [0, 0, 1, 1, 1])


def test_centered_batch_width_validates_every_string_row(string_dtype):
    model = KernMD().fit([[0.], [2.]], [0, 1])
    rows = np.array([['0'], ['invalid'], ['2']], dtype=string_dtype())
    with pytest.raises(ValueError):
        model.decision_function(rows, prediction_batch_size=_BatchWidth(2))


def test_batch_width_validation_uses_index_value():
    from dwd.gen_kern_dwd import KernGDWD

    class Width(int):
        def __le__(self, other):
            raise AssertionError('Compared the original width')

        def __ge__(self, other):
            raise AssertionError('Compared the original width')

    X, y = [[0.], [2.]], [0, 1]
    centered = KernMD().fit(X, y)
    width = Width(2)
    kernel = KernGDWD(kernel='linear', stopping='fixed', max_iter=2,
                      prediction_batch_size=width).fit(X, y)
    assert kernel.prediction_batch_size is width
    for model in (centered, kernel):
        rows = [[0.], [1.], [2.]]
        expected = model.decision_function(rows, prediction_batch_size=2)
        np.testing.assert_array_equal(model.decision_function(rows, prediction_batch_size=width), expected)
        for invalid in (Width(0), Width(-2)):
            with pytest.raises(ValueError, match='positive integer'):
                model.decision_function(rows, prediction_batch_size=invalid)
    with pytest.raises(ValueError, match='positive integer'):
        kernel.set_params(prediction_batch_size=Width(-2)).fit(X, y)


@pytest.mark.parametrize('dtype', [np.float64, np.int64, np.uint64])
@pytest.mark.parametrize('transport', [_round_trip, _pickle4])
def test_nonnative_training_basis_preserves_scores_after_reload(dtype, transport):
    X = np.array([[100000000], [100000001]], dtype=np.dtype(dtype).newbyteorder('S'))
    model = KernMD().fit(X, [0, 1])
    for fitted in (model, transport(model)):
        np.testing.assert_array_equal(fitted.decision_function(X), [-0.5, 0.5])
        np.testing.assert_array_equal(fitted.predict(X), [0, 1])


@pytest.mark.parametrize('name', ['dual_coef_', 'intercept_'])
@pytest.mark.parametrize('transport', [_round_trip, _pickle4])
def test_coefficient_byte_order_preserves_values_and_real_edits(name, transport):
    X = np.array([[1e8], [1e8 + 1.]])
    model = KernMD().fit(X, [0, 1])
    coef = getattr(model, name)
    setattr(model, name, coef.astype(coef.dtype.newbyteorder()))
    for fitted in (model, transport(model)):
        np.testing.assert_array_equal(fitted.decision_function(X), [-0.5, 0.5])
    getattr(model, name)[:] = 0.
    expected = (X @ X.T @ model.dual_coef_.T + model.intercept_).ravel()
    for fitted in (model, transport(model)):
        np.testing.assert_array_equal(fitted.decision_function(X), expected)


@pytest.mark.parametrize('sparse_type', [csr_matrix, coo_matrix])
@pytest.mark.parametrize('transport', [_round_trip, _pickle4])
@pytest.mark.parametrize('native', [True, False])
def test_reload_preserves_sparse_duplicate_working_precision(sparse_type, transport, native):
    dtype = np.dtype(np.float32).newbyteorder('=' if native else 'S')
    X = np.array([[0, 1], [1, 0]], dtype=dtype)
    terms = np.array([2**24, 1, -2**24], dtype=np.float32)
    rows = csr_matrix((terms, [0, 0, 0], [0, 3]), shape=(1, 2))
    query = sparse_type(rows)
    model = KernMD().fit(X, [0, 1])
    expected = 0 if native else 1
    for fitted in (model, transport(model)):
        np.testing.assert_array_equal(fitted.decision_function(query), [expected])
        np.testing.assert_array_equal(fitted.predict(query), [expected])


@pytest.mark.parametrize('name,value,query,expected', [
    ('intercept_', [-10000.25], [[10001]], [0.75]),
    ('dual_coef_', [[-2., 2.]], [[5000.5]], [0.5]),
])
@pytest.mark.parametrize('transport', [_round_trip, _pickle4])
def test_reload_preserves_kernel_precision_after_coefficient_edit(name, value, query, expected, transport):
    X = np.array([[10000], [10001]], dtype=np.dtype(np.float32).newbyteorder('S'))
    model = KernMD().fit(X, [0, 1])
    getattr(model, name)[:] = value
    dense = np.array(query, dtype=np.float32)
    for fitted in (model, transport(model)):
        for rows in (dense, csr_matrix(dense)):
            np.testing.assert_array_equal(fitted.decision_function(rows), expected)
            np.testing.assert_array_equal(fitted.predict(rows), [1])


def test_reload_interprets_basis_byte_order_relative_to_writer():
    X = np.array([[0, 1], [1, 0]], dtype=np.float32)
    query = csr_matrix((np.array([2**24, 1, -2**24], dtype=np.float32),
                        [0, 0, 0], [0, 3]), shape=(1, 2))
    model = KernMD().fit(X, [0, 1])
    # Emulate the stored arrays and dtype of a native-float32 fit written on
    # an opposite-endian host. The writer-relative flag stays true.
    plane, alpha, native, shape, dtype = model._mean_difference
    model._Xfit = model._Xfit.astype(dtype.newbyteorder())
    model._mean_difference = (plane, alpha, native, shape, dtype.newbyteorder())
    restored = pickle.loads(pickle.dumps(model, protocol=5))
    np.testing.assert_array_equal(restored.decision_function(query), [0.])


@pytest.mark.parametrize('dtype', ['datetime64[D]', 'timedelta64[D]', 'datetime64[2ns]',
                                   'timedelta64[2ns]'])
def test_temporal_queries_use_working_tick_counts_for_exact_recovery(dtype):
    model = KernMD().fit([[0., 1.], [1., 0.]], [0, 1])
    X = np.array([[7, 6], [7, 7], [8, 9], [2**53 + 1, 2**53]], dtype=dtype)
    # Binary64 conversion rounds the last pair to equal coordinates.
    for batch_size in (None, 1):
        scores = model.decision_function(X, prediction_batch_size=batch_size)
        np.testing.assert_array_equal(scores, [1., 0., -1., 0.])
    np.testing.assert_array_equal(model.predict(X), [1, 0, 0, 0])


@pytest.mark.parametrize('assume_finite', [False, True])
def test_temporal_nat_query_preserves_pairwise_tick_conversion(assume_finite):
    model = KernMD().fit([[0., 1.], [1., 0.]], [0, 1])
    X = np.array([['NaT', 'NaT'], ['NaT', 0]], dtype='timedelta64[D]')
    with config_context(assume_finite=assume_finite):
        np.testing.assert_array_equal(model.decision_function(X), [0., -2.**63])


@pytest.fixture
def string_dtype():
    if not hasattr(np.dtypes, 'StringDType'):
        pytest.skip('Variable-width string arrays require NumPy 2.')
    return np.dtypes.StringDType


def test_variable_width_features_without_numpy_dtype_classification(string_dtype, monkeypatch):
    # NumPy 2.4 rejects the floating-point dtype query on a StringDType.
    # Keep exercising that combination on newer NumPy releases.
    original = np.isdtype

    def classify(dtype, kind):
        if isinstance(dtype, string_dtype):
            raise TypeError('StringDType is not supported by this dtype query')
        return original(dtype, kind)

    monkeypatch.setattr(np, 'isdtype', classify)
    X = np.array([['1'], ['3']], dtype=string_dtype())
    model = KernMD().fit(X, [0, 1])
    rows = np.array([['1'], ['2'], ['3']], dtype=X.dtype)
    np.testing.assert_array_equal(model.decision_function(rows, prediction_batch_size=2), [-2., 0., 2.])
    with pytest.raises(ValueError):
        model.decision_function(np.array([['1'], ['inf']], dtype=X.dtype), prediction_batch_size=1)
    with pytest.raises(ValueError):
        model.predict(np.array([['1', '2']], dtype=X.dtype))
    with pytest.raises(ValueError):
        KernMD().fit(X, [0., np.nan])


@pytest.mark.parametrize('dtype', [np.float64, object, 'U4', 'S4'])
def test_invalid_numeric_and_fixed_width_string_features_still_rejected(dtype):
    # Ordinary numeric arrays require a finite check. Fixed-width text
    # remains outside the accepted input types even with numeric content.
    bad = np.array([['1'], ['3']] if dtype in ('U4', 'S4') else [[1.], [np.inf]], dtype=dtype)
    with pytest.raises(ValueError):
        KernMD().fit(bad, [0, 1])
    model = KernMD().fit([[1.], [3.]], [0, 1])
    with pytest.raises(ValueError):
        model.decision_function(bad)


def test_variable_width_subclass_converted_during_validation(string_dtype):
    class ObjectView(np.ndarray):
        @property
        def dtype(self):
            # sklearn converts an apparent object array before its finite check.
            return np.dtype(object)

    bad = np.array([['1'], ['nan']], dtype=string_dtype()).view(ObjectView)
    model = KernMD().fit([[1.], [1.]], [0, 1])
    with pytest.raises(ValueError, match='NaN'):
        model.decision_function(bad)
    with pytest.raises(ValueError, match='NaN'):
        model.fit(bad, [0, 1])
    with pytest.raises(NotFittedError):
        model.predict([[1.]])


@pytest.mark.parametrize('kernel', ['rbf', 'callable'])
def test_variable_width_features_reach_kernel_evaluator(string_dtype, kernel):
    def linear(X, Y):
        assert X.dtype.kind == Y.dtype.kind == 'T'
        return X.astype(float) @ Y.astype(float).T

    X = np.array([['1'], ['3']], dtype=string_dtype())
    query = np.array([['1'], ['2'], ['3']], dtype=X.dtype)
    model = KernMD(kernel=linear if kernel == 'callable' else kernel).fit(X, [0, 1])
    if kernel == 'callable':
        expected = [-2., 0., 2.]
    else:
        numeric = KernMD(kernel=kernel).fit(X.astype(float), [0, 1])
        expected = numeric.decision_function(query.astype(float))
    np.testing.assert_array_equal(model.decision_function(query), expected)


def test_variable_width_callable_keeps_ordinary_comparison_order(string_dtype):
    def events(dtype):
        calls = []

        class Linear:
            def __ne__(self, other):
                calls.append(('compare', other))
                return True

            def __call__(self, X, Y):
                calls.append(('evaluate', X.shape, Y.shape))
                return X.astype(float) @ Y.astype(float).T

        X = np.array([[1], [3]], dtype=dtype)
        model = KernMD(kernel=Linear()).fit(X, [0, 1])
        np.testing.assert_array_equal(model.decision_function(X), [-2., 2.])
        return calls

    assert events(string_dtype()) == events(float)


def test_variable_width_exception_excludes_other_kernel_inputs(string_dtype):
    X = np.array([['1'], ['3']], dtype=string_dtype())
    assert not kernel_utils._string_features(kernel_utils.KernelClfMixin(), X, 'linear')
    assert not kernel_utils._string_features(KernMD(kernel='precomputed'), X, 'precomputed')


@pytest.fixture(params=['strings', 'datetime64[2ns]', 'timedelta64[3D]'])
def converted_dtype(request):
    if request.param == 'strings':
        return request.getfixturevalue('string_dtype')()
    return np.dtype(request.param)


def test_converted_training_scores_use_binary64_coordinates(converted_dtype):
    start = 2**53
    X = np.array([[start + 1], [start + 4]]).astype(converted_dtype)
    query = np.array([[start], [start + 2], [start + 4]]).astype(converted_dtype)
    model = KernMD().fit(X, [0, 1])
    # The first training coordinate rounds to start. The midpoint exercises
    # lazy exact recovery after a fit with a large, well-resolved intercept.
    # Each loaded model first encounters the midpoint after deserialization.
    for fitted in (model, _round_trip(model), _pickle4(model)):
        for batch in (None, 1):
            np.testing.assert_array_equal(
                fitted.decision_function(query, prediction_batch_size=batch), [-8., 0., 8.])
        np.testing.assert_array_equal(fitted.predict(query), [0, 0, 1])
        # Integer sparse queries retain low bits even though the training
        # coordinates used the pairwise kernel's binary64 conversion.
        unequal = csr_matrix(np.array([[start + 1], [start + 3]], dtype=np.int64))
        np.testing.assert_array_equal(fitted.decision_function(unequal), [-4., 4.])


@pytest.mark.parametrize('shared', [False, True], ids=['grid-search', 'shared-fold-search'])
def test_converted_training_scores_in_translated_folds(converted_dtype, shared):
    offsets = np.array([-4, -2, 2, 4, -3, 3, -1, 1])
    X = (2**36 + offsets[:, None]).astype(converted_dtype)
    y = offsets > 0
    folds = list(StratifiedKFold(2).split(X, y))
    search = GridSearchCV(KernMD(), {'kernel': ['linear']}, cv=folds, n_jobs=1,
                          error_score='raise')
    with joblib.parallel_config(backend='sequential', n_jobs=1):
        if shared:
            fit_shared_fold_search(search, X, y)
        else:
            search.fit(X, y)
    for i in range(len(folds)):
        np.testing.assert_array_equal(search.cv_results_[f'split{i}_test_score'], [1.])
    # Full-data class means are 2**36 - 2.5 and 2**36 + 2.5.
    np.testing.assert_array_equal(search.decision_function(X), 5. * offsets)
    np.testing.assert_array_equal(search.predict(X), y)


def test_replaced_evaluator_receives_original_converted_basis(converted_dtype, monkeypatch):
    original = np.array([[1], [3]]).astype(converted_dtype)
    X = original.copy()
    model = KernMD().fit(X, [0, 1])
    X[:] = X[0]
    query = np.array([[2], [3]]).astype(converted_dtype)

    def replacement(X, Y, metric, **kwargs):
        assert metric == 'linear'
        assert X.dtype == original.dtype
        np.testing.assert_array_equal(X, original)
        assert Y.dtype == query.dtype
        np.testing.assert_array_equal(Y, query)
        return 3. * X.astype(np.float64) @ Y.astype(np.float64).T

    monkeypatch.setattr(kernel_utils, 'pairwise_kernels', replacement)
    for fitted in (model, _round_trip(model)):
        np.testing.assert_array_equal(fitted.decision_function(query), [8., 14.])


@pytest.mark.parametrize('dtype', ['datetime64[ns]', 'timedelta64[2ns]'])
@pytest.mark.parametrize('assume_finite', [False, True])
def test_nat_training_uses_pairwise_tick_count(dtype, assume_finite):
    low = -(2**63)
    X = np.array([['NaT'], [low + 2048]], dtype=dtype)
    query = np.array([['NaT'], [low + 1024], [low + 2048]], dtype=dtype)
    with config_context(assume_finite=assume_finite):
        model = KernMD().fit(X, [0, 1])
        np.testing.assert_array_equal(model.decision_function(query), [-2.**21, 0., 2.**21])


@pytest.mark.parametrize('assume_finite', [False, True])
def test_invalid_string_training_fails_during_fit(string_dtype, assume_finite):
    nonfinite_error = FloatingPointError if assume_finite else ValueError
    with config_context(assume_finite=assume_finite):
        for value, error in [('oops', ValueError), (None, ValueError), ('nan', nonfinite_error),
                             ('-inf', nonfinite_error), ('1e400', nonfinite_error)]:
            model = KernMD().fit([[0.], [1.]], [0, 1])
            X = np.array([['1'], [value]], dtype=string_dtype(na_object=None))
            with pytest.raises(error):
                model.fit(X, [0, 1])
            with pytest.raises(NotFittedError):
                model.predict([[0.]])


@pytest.mark.parametrize('assume_finite', [False, True])
def test_string_queries_use_binary64_coordinates(string_dtype, assume_finite):
    model = KernMD().fit([[0., 1.], [1., 0.]], [0, 1])
    rows = np.array([['7.5', '6.25'], ['1e2', '0'],
                     ['9007199254740993', '9007199254740992']], dtype=string_dtype())[::-1]
    with config_context(assume_finite=assume_finite):
        for batch in (None, 1, 2):
            np.testing.assert_array_equal(
                model.decision_function(rows, prediction_batch_size=batch), [0., 100., 1.25])
            model.prediction_batch_size = batch
            np.testing.assert_array_equal(model.predict(rows), [0, 1, 1])

        translated = KernMD().fit([[1e8], [1e8 + 1.]], [0, 1])
        rows = np.array([['1e8'], ['100000000.5'], ['100000001']], dtype=string_dtype())
        np.testing.assert_array_equal(translated.decision_function(rows), [-0.5, 0., 0.5])


@pytest.mark.parametrize('count', [0, np.int16(0)])
@pytest.mark.parametrize('custom', [False, True])
def test_centered_fit_and_prediction_respect_inherited_job_count(count, custom):
    class Pool(ThreadingBackend):
        pass

    X = [[1e8], [1e8 + 1.]]
    model = KernMD().fit(X, [0, 1])
    with joblib.parallel_config(backend=Pool() if custom else 'threading', n_jobs=count):
        with pytest.raises(ValueError, match='n_jobs'):
            KernMD().fit(X, [0, 1])
        with pytest.raises(ValueError, match='n_jobs'):
            model.predict(X)
        override = KernMD(kernel_kws={'n_jobs': 1}).fit(X, [0, 1])
        np.testing.assert_array_equal(override.decision_function(X), [-0.5, 0.5])


def test_inherited_job_counts_preserve_centered_scores():
    class Count(IntEnum):
        TWO = 2

    X = [[1e8], [1e8 + 1.]]
    fitted = KernMD().fit(X, [0, 1])
    for count in (1.0, Count.TWO, np.bool_(True), np.array(2, dtype=np.int64)):
        with joblib.parallel_config(backend='threading', n_jobs=count):
            for model in (fitted, KernMD().fit(X, [0, 1])):
                np.testing.assert_array_equal(model.decision_function(X), [-0.5, 0.5])


def test_centered_dispatch_respects_inner_threading_configuration():
    class FixedPool(ThreadingBackend):
        def effective_n_jobs(self, n_jobs):
            return 2

    X = [[1e8], [1e8 + 1.]]
    fitted = KernMD().fit(X, [0, 1])
    for config in (dict(backend=FixedPool(), n_jobs=0),
                   dict(backend='threading', n_jobs=2, max_nbytes='bad')):
        with joblib.parallel_config(**config):
            with pytest.raises(ValueError):
                KernMD().fit(X, [0, 1])
            with pytest.raises(ValueError):
                fitted.predict(X)
    with joblib.parallel_config(backend='threading', n_jobs=1, max_nbytes='bad'):
        np.testing.assert_array_equal(fitted.predict(X), [0, 1])


@pytest.mark.parametrize('training,query,batch', [(130, 2, None), (2, 130, None), (2, 130, 65)])
def test_inherited_narrow_count_partitions_query_batches(training, query, batch):
    from sklearn.metrics.pairwise import pairwise_kernels

    def rows(n):
        return (1e8 + np.arange(n) % 2)[:, None]

    X, Q = rows(training), rows(query)
    model = KernMD().fit(X, np.arange(training) % 2)
    size = batch or query
    with joblib.parallel_config(backend='threading', n_jobs=np.array(2, dtype=np.int8)):
        # NumPy versions differ in arithmetic between a narrow scalar and a
        # large Python integer. Use the installed evaluator's slice behavior.
        try:
            for start in range(0, query, size):
                pairwise_kernels(X, Q[start:start + size], metric='linear')
        except OverflowError:
            with pytest.raises(OverflowError):
                model.decision_function(Q, prediction_batch_size=batch)
        else:
            np.testing.assert_array_equal(model.decision_function(Q, prediction_batch_size=batch),
                                          np.arange(query) % 2 - 0.5)


def test_centered_dispatch_checks_each_query_batch():
    class ChangingPool(ThreadingBackend):
        calls = 0

        def effective_n_jobs(self, n_jobs):
            self.calls += 1
            if self.calls == 3:
                raise RuntimeError('Second batch unavailable')
            return 2

    X = [[1e8], [1e8 + 1.]]
    fitted = KernMD().fit(X, [0, 1])
    with joblib.parallel_config(backend=ChangingPool(), n_jobs=2):
        with pytest.raises(RuntimeError, match='Second batch unavailable'):
            fitted.decision_function(X, prediction_batch_size=1)


@pytest.mark.parametrize('count', [65, 500_001, 10**35])
@pytest.mark.parametrize('fixed_outer', [False, True])
def test_centered_dispatch_preserves_joblib_predispatch_validation(count, fixed_outer, monkeypatch):
    from sklearn.utils.parallel import Parallel

    class FixedPool(ThreadingBackend):
        def effective_n_jobs(self, n_jobs):
            return 2

    def unexpected_pool(self):
        pytest.fail('Centered validation started a worker pool.')

    monkeypatch.setattr(ThreadingBackend, '_get_pool', unexpected_pool)
    X = [[1e8], [1e8 + 1.]]
    fitted = KernMD().fit(X, [0, 1])
    with joblib.parallel_config(backend=FixedPool() if fixed_outer else 'threading', n_jobs=count):
        # Installed joblib versions can impose different pre-dispatch limits.
        try:
            Parallel(backend='threading', n_jobs=None)(())
        except (ValueError, OverflowError) as error:
            for call in (lambda: KernMD().fit(X, [0, 1]), lambda: fitted.predict(X)):
                with pytest.raises(type(error)) as observed:
                    call()
                assert str(observed.value) == str(error)
        else:
            for model in (fitted, KernMD().fit(X, [0, 1])):
                np.testing.assert_array_equal(model.decision_function(X), [-0.5, 0.5])


@pytest.mark.parametrize('length', [6, 1, 0])
@pytest.mark.parametrize('as_sparse', [False, True])
def test_centered_dispatch_rejects_invalid_custom_partitions(length, as_sparse):
    class Count(int):
        def __rfloordiv__(self, rows):
            return length

    X = (1e8 + np.arange(6))[:, None]
    y = [0, 0, 0, 1, 1, 1]
    fitted = KernMD().fit(X, y)
    query = csr_matrix(X) if as_sparse else X
    with joblib.parallel_config(backend='threading', n_jobs=Count(2)):
        with pytest.raises(ValueError, match='partition every row'):
            KernMD().fit(X, y)
        with pytest.raises(ValueError, match='partition every row'):
            fitted.predict(query)


def test_centered_dispatch_validates_the_final_partial_batch():
    class Count(int):
        def __rfloordiv__(self, rows):
            return rows if rows == 1 else rows // int(self)

    X = np.array([[1e8], [1e8 + 1.]])
    query = X[[0, 1, 0, 1, 0]]
    with joblib.parallel_config(backend='threading', n_jobs=Count(2)):
        model = KernMD().fit(X, [0, 1])
        full_batches = model.decision_function(query[:-1], prediction_batch_size=2)
        np.testing.assert_array_equal(full_batches, [-0.5, 0.5, -0.5, 0.5])
        with pytest.raises(ValueError, match='partition every row'):
            model.decision_function(query, prediction_batch_size=2)


@pytest.mark.parametrize('requested, resolved', [(2, 0), (65, np.array(-2, dtype=np.int8))])
def test_centered_dispatch_rejects_no_partitions_from_backend(requested, resolved):
    class Pool(ThreadingBackend):
        def effective_n_jobs(self, n_jobs):
            return resolved

    X = [[1e8], [1e8 + 1.]]
    model = KernMD().fit(X, [0, 1])
    with joblib.parallel_config(backend=Pool(), n_jobs=requested):
        with pytest.raises(ValueError, match='partition every row'):
            model.predict(X)


def test_centered_dispatch_accepts_complete_unequal_partitions():
    class Count(int):
        def __rfloordiv__(self, rows):
            return 4

    X = (1e8 + np.arange(6))[:, None]
    y = [0, 0, 0, 1, 1, 1]
    with joblib.parallel_config(backend='threading', n_jobs=Count(2)):
        # The second slice extends past the end and covers the remaining two rows.
        model = KernMD().fit(X, y)
        np.testing.assert_array_equal(model.decision_function(X), 3 * (np.arange(6) - 2.5))


@pytest.mark.parametrize('second_start', [1, 3])
def test_custom_partitions_cannot_overlap_or_skip_rows(second_start):
    from dwd._linear_dispatch import _check_partitions

    partitions = (slice(0, 2), slice(second_start, 4))
    with pytest.raises(ValueError, match='partition every row'):
        _check_partitions(partitions, 4, plain_count=False)


def test_centered_dispatch_exhausts_custom_slice_arithmetic():
    class Count(int):
        def __rfloordiv__(self, rows):
            self.divisions += 1
            if self.divisions == 3:
                raise RuntimeError('Failed after the last nonempty slice')
            return rows // int(self)

    class Pool(ThreadingBackend):
        def effective_n_jobs(self, n_jobs):
            count = Count(5)
            count.divisions = 0
            return count

    X = [[1e8], [1e8 + 1.]]
    fitted = KernMD().fit(X, [0, 1])
    with joblib.parallel_config(backend=Pool(), n_jobs=2):
        for call in (lambda: KernMD().fit(X, [0, 1]), lambda: fitted.predict(X)):
            with pytest.raises(RuntimeError, match='Failed after the last nonempty slice'):
                call()


@pytest.mark.parametrize('custom_backend', [False, True])
def test_numpy_worker_subclass_controls_its_own_arithmetic(custom_backend):
    class Count(np.int64):
        @property
        def dtype(self):
            pytest.fail('Worker dispatch inspected a user-defined dtype property.')

        def __rfloordiv__(self, rows):
            self.divisions += 1
            if self.divisions == 4:
                raise RuntimeError('Custom fourth division')
            return rows // int(self)

    count = Count(5)

    class Pool(ThreadingBackend):
        def effective_n_jobs(self, n_jobs):
            return count

    X = [[1e8], [1e8 + 1.]]
    fitted = KernMD().fit(X, [0, 1])
    with joblib.parallel_config(backend=Pool() if custom_backend else 'threading',
                                n_jobs=2 if custom_backend else count):
        for call in (lambda: KernMD().fit(X, [0, 1]), lambda: fitted.predict(X)):
            count.divisions = 0
            with pytest.raises(RuntimeError, match='Custom fourth division'):
                call()


@pytest.mark.parametrize('count', [np.array(100_000, dtype=np.int64), np.int64(100_000)])
def test_large_native_worker_count_checks_one_slice(monkeypatch, count):
    from dwd import _linear_dispatch

    original = _linear_dispatch._validate_without_tasks
    visited = []

    def observe(partitions, rows, plain_count):
        def slices():
            for part in partitions:
                visited.append(part)
                yield part
        return original(slices(), rows, plain_count)

    X = [[1e8], [1e8 + 1.]]
    fitted = KernMD().fit(X, [0, 1])
    monkeypatch.setattr(_linear_dispatch, '_validate_without_tasks', observe)
    with joblib.parallel_config(backend='threading', n_jobs=count):
        np.testing.assert_array_equal(fitted.decision_function(X), [-0.5, 0.5])
    assert visited == [slice(0, 1)]


def test_centered_dispatch_checks_the_outer_pool_again_for_slicing():
    class ChangingPool(ThreadingBackend):
        calls = 0

        def effective_n_jobs(self, n_jobs):
            self.calls += 1
            if self.calls == 2:
                raise RuntimeError('Pool unavailable for slicing')
            return 2

    X = [[1e8], [1e8 + 1.]]
    fitted = KernMD().fit(X, [0, 1])
    for method in (lambda: KernMD().fit(X, [0, 1]), lambda: fitted.predict(X)):
        with joblib.parallel_config(backend=ChangingPool(), n_jobs=2):
            with pytest.raises(RuntimeError, match='Pool unavailable for slicing'):
                method()


def test_centered_dispatch_delegates_to_replaced_threading_backend(monkeypatch):
    class Passive(ThreadingBackend):
        pass

    class Unavailable(ThreadingBackend):
        def configure(self, *args, **kwargs):
            raise RuntimeError('Registered pool unavailable')

    X = [[1e8], [1e8 + 1.]]
    fitted = KernMD().fit(X, [0, 1])
    monkeypatch.setitem(joblib.parallel.BACKENDS, 'threading', Passive)
    with joblib.parallel_config(backend='threading', n_jobs=2):
        for model in (fitted, KernMD().fit(X, [0, 1])):
            np.testing.assert_array_equal(model.decision_function(X), [-0.5, 0.5])
    monkeypatch.setitem(joblib.parallel.BACKENDS, 'threading', Unavailable)
    with joblib.parallel_config(backend='threading', n_jobs=1):
        for model in (fitted, KernMD().fit(X, [0, 1])):
            np.testing.assert_array_equal(model.decision_function(X), [-0.5, 0.5])
    with joblib.parallel_config(backend='loky', n_jobs=2):
        with pytest.raises(RuntimeError, match='Registered pool unavailable'):
            KernMD().fit(X, [0, 1])
        with pytest.raises(RuntimeError, match='Registered pool unavailable'):
            fitted.predict(X)


@pytest.mark.parametrize('case', ['offset', 'overflow', 'string'])
def test_lazy_default_sequential_factory_preserves_centered_batches(monkeypatch, case):
    from joblib.parallel import SequentialBackend

    values = np.array([[1e8], [1e8 + 1.]])
    if case == 'overflow':
        values = np.array([[1e200, 0.], [1e200, 1.]])
    elif case == 'string':
        if not hasattr(np, 'dtypes') or not hasattr(np.dtypes, 'StringDType'):
            pytest.skip('NumPy StringDType is unavailable.')
        values = np.asarray([['100000000'], ['100000001']], dtype=np.dtypes.StringDType())
    labels = np.array([0, 1])
    original = KernMD().fit(values, labels)
    calls = []

    def sequential(**options):
        calls.append(options)
        return SequentialBackend(**options)

    monkeypatch.setitem(joblib.parallel.BACKENDS, 'threading', sequential)
    monkeypatch.setattr(joblib.parallel, 'DEFAULT_BACKEND', 'threading')
    with np.errstate(over='raise', invalid='raise'):
        fitted = KernMD().fit(values, labels)
        assert len(calls) == 1
        for model in (original, fitted, _round_trip(fitted)):
            for batch in (None, 1):
                calls.clear()
                np.testing.assert_array_equal(model.decision_function(values, prediction_batch_size=batch), [-.5, .5])
                assert len(calls) == (1 if batch is None else 2)
            calls.clear()
            np.testing.assert_array_equal(model.predict(values), labels)
            assert len(calls) == 1


@pytest.mark.parametrize('wide', [False, True], ids=['large-int', 'extended-float'])
def test_opaque_backend_prepares_only_actual_threaded_sparse_batches(monkeypatch, wide):
    from joblib.parallel import SequentialBackend
    from sklearn.metrics import pairwise

    if wide and np.finfo(np.longdouble).max <= np.finfo(np.float64).max:
        pytest.skip('The ABI has no wider floating-point exponent range.')
    dtype = np.longdouble if wide else np.int64
    large = np.longdouble('1e400') if wide else 2**60
    basis = np.array([[1., 0.], [1., 1.]])
    model = KernMD().fit(basis, [0, 1])
    query = csr_matrix(np.array([[large, 1], [0, 2], [large, 0]], dtype=dtype))
    np.testing.assert_array_equal(model.decision_function(query), [.5, 1.5, -.5])
    events = []
    first_inline = threaded_done = False

    def factory(**options):
        inline = (first_inline and not events) or threaded_done
        events.append('inline' if inline else 'thread')
        return SequentialBackend(**options) if inline else ThreadingBackend(**options)

    class ChangedParallel(pairwise.Parallel):
        def __call__(self, tasks):
            nonlocal threaded_done
            events.append('execute')
            tasks = list(tasks)
            result = super().__call__(tasks)
            tasks[0][1][1].flat[0] += 5.
            threaded_done = True
            return result

    monkeypatch.setitem(joblib.parallel.BACKENDS, 'threading', factory)
    monkeypatch.setattr(joblib.parallel, 'DEFAULT_BACKEND', 'threading')
    monkeypatch.setattr(pairwise, 'Parallel', ChangedParallel)
    with joblib.parallel_config(n_jobs=2):
        public = pairwise.pairwise_kernels(basis, query[1:2].astype(np.float64), metric='linear')
        delegated = events.copy()
        assert delegated.count('execute') == 1
        expected = (public.T @ model.dual_coef_.T + model.intercept_).item()
        assert expected != 1.5
        events.clear()
        first_inline, threaded_done = True, False
        scores = model.decision_function(query, prediction_batch_size=1)
        np.testing.assert_array_equal(scores, [.5, expected, -.5])
        assert events == ['inline', *delegated, 'inline']
        if wide:
            events.clear()
            first_inline, threaded_done = False, False
            with pytest.raises(ValueError, match='infinity|too large'):
                model.decision_function(query[:1])
            assert events == ['thread']


def test_lazy_default_parallel_factory_consumes_changed_kernel_once(monkeypatch):
    from sklearn.metrics import pairwise

    values = np.array([[2., 4.], [3., -1.], [1., 2.], [-1., -2.]])
    labels = np.array([0, 1, 1, 0])
    centered = KernMD().fit(values, labels)
    calls = []
    fail = False

    def factory(**options):
        calls.append('factory')
        return ThreadingBackend(**options)

    class ChangedParallel(pairwise.Parallel):
        def __call__(self, tasks):
            calls.append('execute')
            if fail:
                raise RuntimeError('application kernel executor')
            tasks = list(tasks)
            result = super().__call__(tasks)
            matrix = tasks[0][1][1]
            matrix.flat[0] += 37.
            return result

    monkeypatch.setitem(joblib.parallel.BACKENDS, 'threading', factory)
    monkeypatch.setattr(joblib.parallel, 'DEFAULT_BACKEND', 'threading')
    monkeypatch.setattr(pairwise, 'Parallel', ChangedParallel)
    with joblib.parallel_config(n_jobs=2):
        gram = pairwise.pairwise_kernels(values, values, metric='linear')
        expected = calls.copy()
        assert expected.count('execute') == 1
        calls.clear()
        fitted = KernMD().fit(values, labels)
        assert calls == expected
        assert not hasattr(fitted, '_mean_difference')
        alpha, intercept = kern_md(gram, labels)
        np.testing.assert_array_equal(fitted.dual_coef_.ravel(), alpha)
        np.testing.assert_array_equal(fitted.intercept_, [intercept])
        for model in (fitted, centered):
            calls.clear()
            scores = model.decision_function(values)
            assert calls == expected
            np.testing.assert_array_equal(scores, (gram.T @ model.dual_coef_.T + model.intercept_).ravel())
        fail = True
        calls.clear()
        with pytest.raises(RuntimeError, match='application kernel executor'):
            pairwise.pairwise_kernels(values, values, metric='linear')
        expected = calls.copy()
        for operation in (lambda: KernMD().fit(values, labels), lambda: centered.predict(values)):
            calls.clear()
            with pytest.raises(RuntimeError, match='application kernel executor'):
                operation()
            assert calls == expected


def test_replaced_job_resolver_is_called(monkeypatch):
    from sklearn.metrics import pairwise

    X = [[0.], [1.]]
    model = KernMD().fit(X, [0, 1])

    def unavailable(n_jobs):
        raise RuntimeError('Worker pool unavailable.')

    monkeypatch.setattr(pairwise, 'effective_n_jobs', unavailable)
    with pytest.raises(RuntimeError, match='Worker pool unavailable'):
        KernMD().fit(X, [0, 1])
    with pytest.raises(RuntimeError, match='Worker pool unavailable'):
        model.predict(X)


@pytest.mark.parametrize('basis', [[[1.], [1.]], [[0.], [1.]], [[0.], [2.], [1.], [1.]]],
                         ids=['constant', 'distinct-means', 'equal-means'])
@pytest.mark.parametrize('assume_finite', [False, True])
def test_invalid_string_queries_raise_before_scoring(string_dtype, basis, assume_finite):
    labels = [0, 1] if len(basis) == 2 else [0, 0, 1, 1]
    model = KernMD().fit(basis, labels)
    nonfinite_error = FloatingPointError if assume_finite else ValueError
    with config_context(assume_finite=assume_finite):
        for value, error in [('oops', ValueError), (None, ValueError), ('nan', nonfinite_error),
                             ('-inf', nonfinite_error), ('1e400', nonfinite_error)]:
            rows = np.array([['1'], [value]], dtype=string_dtype(na_object=None))
            for batch in (None, 1):
                with pytest.raises(error):
                    model.decision_function(rows, prediction_batch_size=batch)


@pytest.mark.parametrize('mode', ['r', 'c', 'r+'])
def test_memory_mapped_reload_preserves_scores(tmp_path, mode):
    X = np.array([[1e8], [1e8 + 1.]])
    path = tmp_path / 'model.joblib'
    joblib.dump(KernMD().fit(X, [0, 1]), path)
    model = joblib.load(path, mmap_mode=mode)
    np.testing.assert_array_equal(model.decision_function(X), [-0.5, 0.5])
    if mode != 'r':
        model.dual_coef_[:] = 0.
        np.testing.assert_array_equal(model.decision_function(X), np.repeat(model.intercept_, 2))


@pytest.mark.parametrize('options', [None, {}, {'n_jobs': 1}, {np.str_('n_jobs'): np.int16(1)},
                                     {'n_jobs': np.uint64(1)}, {'filter_params': False}])
def test_numpy_grid_matches_plain_linear_fit(options):
    X = (1e8 + np.tile([0., 1.], 5))[:, None]
    y = np.tile([0, 1], 5)
    model = KernMD(naive_bayes=np.bool_(False), kernel_kws=options)
    search = GridSearchCV(model, {'kernel': np.array(['linear'])}, cv=2).fit(X, y)
    assert search.best_score_ == 1.
    np.testing.assert_array_equal(search.predict(X), y)


@pytest.mark.parametrize('bad', [np.nan, np.inf, -np.inf])
def test_nonfinite_data_never_reaches_exact_reduction(bad):
    with config_context(assume_finite=True):
        with pytest.raises(FloatingPointError):
            KernMD().fit([[0.], [bad]], [0, 1])
        constant = KernMD().fit([[1.], [1.]], [0, 1])
        with pytest.raises(FloatingPointError):
            constant.predict([[bad]])


def test_sparse_integer_outlier_preserves_ordinary_rows(monkeypatch):
    from dwd._linear_exact import Plane
    X = np.array([[0, 1], [1, 0]])
    query = np.tile([4, 0], (32, 1)).astype(np.uint64)
    query[-1] = [2**60 + 1, 2**60]
    model = KernMD().fit(X, [0, 1])
    exact_rows = []
    original = Plane.score

    def count(self, values, columns=None):
        exact_rows.append(len(values))
        return original(self, values, columns)

    monkeypatch.setattr(Plane, 'score', count)
    scores = model.decision_function(csr_matrix(query), prediction_batch_size=8)
    np.testing.assert_array_equal(scores, [4.] * 31 + [1.])
    assert len(exact_rows) == 1


def test_changed_arithmetic_mode_fails_before_scoring(monkeypatch):
    from dwd import _linear_kernmd
    X = np.array([[-1.], [1.]])
    model = KernMD().fit(X, [0, 1])
    monkeypatch.setattr(_linear_kernmd, '_round_to_nearest_now', lambda: False)
    with pytest.raises(FloatingPointError, match='round-to-nearest'):
        model.predict(X)
    with pytest.raises(FloatingPointError, match='round-to-nearest'):
        KernMD().fit(X, [0, 1])


def test_opaque_backend_applies_centered_rounding_check_only_on_inline_batches(monkeypatch):
    from joblib.parallel import SequentialBackend
    from sklearn.metrics.pairwise import pairwise_kernels
    from dwd import _linear_kernmd

    X = np.array([[1., 0.], [1., 1.]])
    model = KernMD().fit(X, [0, 1])
    calls = []
    backend = ThreadingBackend
    def factory(**options):
        calls.append(backend)
        return backend(**options)

    monkeypatch.setitem(joblib.parallel.BACKENDS, 'threading', factory)
    monkeypatch.setattr(joblib.parallel, 'DEFAULT_BACKEND', 'threading')
    monkeypatch.setattr(_linear_kernmd, '_round_to_nearest_now', lambda: False)
    with joblib.parallel_config(n_jobs=2):
        matrix = pairwise_kernels(X, X, metric='linear')
        expected_calls = calls.copy()
        assert expected_calls
        calls.clear()
        np.testing.assert_array_equal(model.decision_function(X), model._kernel_decision_product(matrix).ravel())
        assert calls == expected_calls
        calls.clear()
        backend = SequentialBackend
        with pytest.raises(FloatingPointError, match='round-to-nearest'):
            model.decision_function(X)
        assert calls == [SequentialBackend]


@pytest.mark.parametrize('explicit', [False, True])
def test_registered_backend_selecting_inline_preserves_centered_labels(monkeypatch, explicit):
    from joblib.parallel import SequentialBackend

    X = np.array([[1.e8], [1.e8 + 1.]])
    original = KernMD().fit(X, [0, 1])
    calls = []
    class LoggingSequential(SequentialBackend):
        def effective_n_jobs(self, n_jobs):
            calls.append(n_jobs)
            return super().effective_n_jobs(n_jobs)

    monkeypatch.setitem(joblib.parallel.BACKENDS, 'threading', LoggingSequential)
    monkeypatch.setattr(joblib.parallel, 'DEFAULT_BACKEND', 'threading')
    options = {'backend': 'threading'} if explicit else {}
    with joblib.parallel_config(n_jobs=2, **options):
        fresh = KernMD().fit(X, [0, 1])
        assert calls == [2]
        for model in (original, fresh, _pickle4(fresh)):
            for query in (X, csr_matrix(X)):
                calls.clear()
                np.testing.assert_array_equal(model.decision_function(query, prediction_batch_size=1), [-.5, .5])
                assert calls == [2, 2]
                calls.clear()
                np.testing.assert_array_equal(model.predict(query), [0, 1])
                assert calls == [2]


def test_python_monitor_can_change_the_worker_width_between_centered_batches():
    from contextlib import ExitStack
    import sys

    monitor = getattr(sys, 'monitoring', None)
    if monitor is None:
        pytest.skip('Python monitoring is unavailable.')
    tool = next((i for i in range(6) if monitor.get_tool(i) is None), None)
    if tool is None:
        pytest.skip('All Python monitoring tools are in use.')
    X = np.arange(4.)[:, None]
    model = KernMD().fit(X, [0, 1, 0, 1])
    code = model._mean_difference[0].score.__code__
    calls = []
    with ExitStack() as stack:
        def change_width(*args):
            if not calls:
                calls.append(True)
                stack.enter_context(joblib.parallel_config(n_jobs=0))
        monitor.use_tool_id(tool, 'centered batch worker count')
        stack.callback(monitor.free_tool_id, tool)
        monitor.register_callback(tool, monitor.events.PY_START, change_width)
        stack.callback(monitor.register_callback, tool, monitor.events.PY_START, None)
        monitor.set_local_events(tool, code, monitor.events.PY_START)
        stack.callback(monitor.set_local_events, tool, code, 0)
        with pytest.raises(ValueError, match='n_jobs'):
            model.decision_function(X, prediction_batch_size=1)
    assert calls == [True]


@pytest.mark.parametrize('named_factory', [False, True])
@pytest.mark.parametrize('inherited', [1, np.int8(1), np.int8(2), -1])
def test_sparse_slicing_can_change_the_worker_setting_between_batches(monkeypatch, named_factory, inherited):
    from contextlib import ExitStack

    monkeypatch.setenv('LOKY_MAX_CPU_COUNT', '2')
    basis = np.array([[1.e8], [1.e8 + 1.]])
    model = KernMD().fit(basis, [0, 1])
    model.prediction_batch_size = 1
    if named_factory:
        monkeypatch.setitem(joblib.parallel.BACKENDS, 'threading', lambda **opts: ThreadingBackend(**opts))
    for method in (model.predict, model.decision_function):
        with joblib.parallel_config(backend=ThreadingBackend(), n_jobs=inherited), ExitStack() as contexts:
            class ReconfiguringCSR(csr_matrix):
                def __getitem__(self, key):
                    if isinstance(key, slice) and key.start == 1:
                        contexts.enter_context(joblib.parallel_config(backend='threading', n_jobs=0))
                    return super().__getitem__(key)
            with pytest.raises(ValueError, match='n_jobs'):
                method(ReconfiguringCSR(basis))


@pytest.mark.parametrize('activation', [1, 2])
def test_registered_executor_change_during_selection_or_slicing_is_executed(monkeypatch, activation):
    from sklearn.metrics import pairwise

    basis = np.array([[1.e8], [1.e8 + 1.]])
    model = KernMD().fit(basis, [0, 1])
    model.prediction_batch_size = 1
    calls = []
    class RejectingThreading(ThreadingBackend):
        def submit(self, *args, **kwargs):
            calls.append('submit')
            raise RuntimeError('Registered pool rejected a task')

    def select(**kwargs):
        calls.append('select')
        if calls.count('select') == activation:
            joblib.register_parallel_backend('threading', RejectingThreading)
        return ThreadingBackend(**kwargs)

    # Restore all registrations, including changes made by application callbacks.
    monkeypatch.setitem(joblib.parallel.BACKENDS, 'threading', ThreadingBackend)
    monkeypatch.setitem(joblib.parallel.BACKENDS, 'select-on-use', select)
    monkeypatch.setattr(joblib.parallel, 'DEFAULT_BACKEND', 'select-on-use')
    with joblib.parallel_config(n_jobs=2):
        reference_calls = None
        for operation in (lambda: pairwise.pairwise_kernels(basis, basis, metric='linear'),
                          lambda: KernMD().fit(basis, [0, 1]),
                          lambda: model.decision_function(basis), lambda: model.predict(basis)):
            joblib.register_parallel_backend('threading', ThreadingBackend)
            calls.clear()
            with pytest.raises(RuntimeError, match='Registered pool rejected'):
                operation()
            if reference_calls is None:
                reference_calls = calls.copy()
                assert 'select' in reference_calls and 'submit' in reference_calls
            assert calls == reference_calls

    class ReconfiguringCSR(csr_matrix):
        def __getitem__(self, key):
            if isinstance(key, slice) and key.start == 1:
                joblib.register_parallel_backend('threading', RejectingThreading)
            return super().__getitem__(key)

    with joblib.parallel_config(backend=ThreadingBackend(), n_jobs=2):
        for method in (model.decision_function, model.predict):
            joblib.register_parallel_backend('threading', ThreadingBackend)
            calls.clear()
            with pytest.raises(RuntimeError, match='Registered pool rejected'):
                method(ReconfiguringCSR(basis))
            assert calls == ['submit']


def test_registered_thread_dispatch_uses_normalized_inherited_numpy_count(monkeypatch):
    X = np.arange(20.).reshape(10, 2)
    rows = np.arange(260.).reshape(130, 2)
    model = KernMD().fit(X, np.arange(len(X)) % 2)
    monkeypatch.setitem(joblib.parallel.BACKENDS, 'threading', lambda **opts: ThreadingBackend(**opts))
    with joblib.parallel_config(backend=ThreadingBackend(), n_jobs=2):
        # The final matrix product can round differently for 130 and 65 rows.
        # Compare worker counts exactly at each width and check batch assembly
        # against two independent calls with the same shape.
        expected = model.decision_function(rows)
        expected_batched = model.decision_function(rows, prediction_batch_size=65)
        separate = [model.decision_function(block) for block in np.split(rows, 2)]
        np.testing.assert_array_equal(expected_batched, np.concatenate(separate))
        reference = KernMD().fit(rows, np.arange(len(rows)) % 2)
    with joblib.parallel_config(backend=ThreadingBackend(), n_jobs=np.int8(2)):
        np.testing.assert_array_equal(model.decision_function(rows), expected)
        np.testing.assert_array_equal(model.decision_function(rows, prediction_batch_size=65), expected_batched)
        fresh = KernMD().fit(rows, np.arange(len(rows)) % 2)
        np.testing.assert_array_equal(fresh.intercept_, reference.intercept_)


@pytest.mark.parametrize('sparse', [False, True])
def test_translation_and_tie_survive_batching_and_serialization(sparse):
    X = np.array([[1e8], [1e8 + 1.]])
    query = np.array([[1e8], [1e8 + 0.5], [1e8 + 1.]])
    query = csr_matrix(query) if sparse else query
    model = _round_trip(KernMD().fit(X, ['first', 'second']))
    for batch in (None, 1, 2):
        scores = model.decision_function(query, prediction_batch_size=batch, prediction_jobs=2)
        np.testing.assert_array_equal(scores, [-0.5, 0., 0.5])
    np.testing.assert_array_equal(model.predict(query), ['first', 'first', 'second'])


def test_prior_linear_state_replays_gram_arithmetic():
    X = np.array([[1e8], [1e8 + 1.]])
    gram = X @ X.T
    alpha, offset = kern_md(gram, [0, 1])
    model = KernMD()
    model._Xfit = X
    model.classes_ = np.array([0, 1])
    model.dual_coef_ = alpha[None, :]
    model.intercept_ = np.atleast_1d(offset)
    replay = _round_trip(model)
    np.testing.assert_array_equal(replay.decision_function(X), gram.T @ alpha + offset)


def test_borrowed_fold_agrees_with_direct_translated_fit():
    raw = np.array([-4., -2., 2., 4., -3., 3., -1., 1.])
    X, y = (2.**36 + raw)[:, None], raw > 0
    folds = list(StratifiedKFold(2).split(X, y))
    search = GridSearchCV(KernMD(), {'kernel': ['linear']}, cv=folds, n_jobs=1,
                          error_score='raise')
    with joblib.parallel_config(backend='sequential', n_jobs=1):
        fit_shared_fold_search(search, X, y)
    assert search.shared_fold_info['borrowed_fits'] == len(folds)
    for i, (train, test) in enumerate(folds):
        expected = KernMD().fit(X[train], y[train]).score(X[test], y[test])
        assert expected == search.cv_results_[f'split{i}_test_score'][0] == 1.
    np.testing.assert_array_equal(search.predict(X), y)


@pytest.mark.parametrize('name', ['dual_coef_', 'intercept_'])
@pytest.mark.parametrize('replace', [True, False])
def test_score_respects_edited_fitted_coefficients(name, replace):
    X = np.array([[-2.], [-1.], [1.], [2.]])
    query = np.array([[-1.], [0.], [1.]])
    model = KernMD().fit(X, [-1, -1, 1, 1])
    value = getattr(model, name)
    if replace:
        value = value.astype(np.float32)
        setattr(model, name, value)
    value[...] = 0. if name == 'dual_coef_' else 4.
    expected = (query @ X.T @ model.dual_coef_.T + model.intercept_).ravel()
    for rows in (query, csr_matrix(query)):
        np.testing.assert_array_equal(model.decision_function(rows), expected)


@pytest.mark.parametrize('replace_before', [True, False])
def test_replaced_pairwise_evaluator_is_called(monkeypatch, replace_before):
    X = np.array([[-2.], [-1.], [1.], [2.]])
    model = KernMD()
    if not replace_before:
        model.fit(X, [0, 0, 1, 1])
    calls = []

    def replacement(X, Y, metric, **kwargs):
        calls.append(metric)
        return 2. * X @ Y.T

    monkeypatch.setattr(kernel_utils, 'pairwise_kernels', replacement)
    if replace_before:
        model.fit(X, [0, 0, 1, 1])
    np.testing.assert_array_equal(model.decision_function([[1.]]), [6.])
    assert calls == ['linear'] * (2 if replace_before else 1)


def test_replaced_kernel_product_is_called(monkeypatch):
    model = KernMD().fit([[-1.], [1.]], [0, 1])

    def product(left, right, dense_output):
        return np.full((left.shape[0], right.shape[1]), 17.)

    monkeypatch.setattr(kernel_utils, 'safe_sparse_dot', product)
    np.testing.assert_array_equal(model.decision_function([[0.], [1.]]), [17., 17.])


def test_refit_clears_linear_state_even_after_failure():
    model = KernMD().fit([[-1.], [1.]], [0, 1])
    model.set_params(kernel='rbf').fit([[-1.], [1.]], [0, 1])
    scores = model.decision_function([[-1.], [1.]])
    np.testing.assert_allclose(scores, [-1 + np.exp(-4), 1 - np.exp(-4)])
    with pytest.raises(ValueError):
        model.set_params(kernel='linear').fit([[1.], [1.]], [0, 0])
    with pytest.raises(NotFittedError):
        model.predict([[0.]])


def test_large_integer_sparse_coordinates_retain_low_bits():
    start = 2**60
    X = np.array([[start], [start+1]], dtype=np.uint64)
    query = coo_matrix((np.array([start, start, 1], dtype=np.uint64),
                        ([0, 1, 1], [0, 0, 0])), shape=(2, 1))
    model = KernMD().fit(X, [0, 1])
    np.testing.assert_array_equal(model.decision_function(query), [-.5, .5])


@pytest.mark.skipif(np.finfo(np.longdouble).nmant <= 52,
                    reason='Requires precision beyond binary64.')
def test_extended_sparse_query_preserves_a_one_unit_difference():
    X = [[0., 1.], [1., 0.]]
    start = np.longdouble(2)**60
    query = lil_matrix(np.array([[start+1, start], [start, start+1]],
                                dtype=np.longdouble))
    np.testing.assert_array_equal(KernMD().fit(X, [0, 1]).decision_function(query), [1., -1.])


@pytest.mark.parametrize('sparse', [False, True])
def test_subnormal_training_mean_amplified_by_finite_query(sparse):
    unit = float.fromhex('0x0.0000000000001p-1022')
    scale = 2.**1020
    model = KernMD().fit([[0., 0.], [unit, 3*unit], [0., 0.], [0., 0.]], [0, 1, 1, 1])
    query = np.array([[scale, -scale/8.], [-scale, scale/8.]])
    query = csr_matrix(query) if sparse else query
    # The first mean coordinate rounds to zero in binary64. Its contribution
    # still determines the sign after multiplication by the large query.
    margin = (unit*scale) * (5./24.)
    np.testing.assert_array_equal(model.decision_function(query), [margin, -margin])


def test_exact_tie_within_unequal_class_means():
    X = [[-1., -1.], [-1., 0.], [-1., 0.]] + [[1., 1.], [1., 0.], [1., 0.]]*2
    model = KernMD().fit(X, [0]*3 + [1]*6)
    q = np.array([[1., -3.], [1., np.nextafter(-3., np.inf)],
                  [1., np.nextafter(-3., -np.inf)]])
    np.testing.assert_array_equal(model.predict(q), [0, 1, 0])
