"""Estimator capability metadata must describe the supported input contracts."""
from dataclasses import asdict

import numpy as np
import pytest
from scipy import sparse
from sklearn.base import ClassifierMixin, clone, is_classifier
from sklearn.utils import get_tags
from sklearn.utils.estimator_checks import (
    check_classifier_not_supporting_multiclass,
    check_classifiers_regression_target,
    check_fit2d_1sample,
    check_n_features_in_after_fitting,
)
from sklearn.utils.extmath import safe_sparse_dot

from dwd._validation import _binary_class_error, _feature_count_error
from dwd.gen_dwd import GenDWD, GenDWDCV
from dwd.gen_kern_dwd import KernGDWD, KernGDWDCV
from dwd.kern_md import KernMD, kern_md
from dwd.kernel_utils import KernelScaler


SPARSE_KERNELS = ('linear', 'poly', 'polynomial', 'rbf', 'laplacian',
                  'sigmoid', 'cosine')
DENSE_KERNELS = ('precomputed', 'chi2', 'additive_chi2', 'not_a_known_kernel')
KERNEL_CLASSES = (KernGDWD, KernGDWDCV)
BINARY_CLASSES = (GenDWD, GenDWDCV, KernGDWD, KernGDWDCV, KernMD)


@pytest.fixture(params=(*BINARY_CLASSES, 'DWD', 'SVM'),
                ids=lambda value: value if isinstance(value, str) else value.__name__)
def classifier_class(request):
    """Keep the conic dependency optional without skipping the core estimators."""
    if not isinstance(request.param, str):
        return request.param
    pytest.importorskip('cvxpy', reason='Optional conic dependency is not installed',
                        exc_type=ImportError)
    if request.param == 'DWD':
        from dwd.socp_dwd import DWD
        return DWD
    from dwd.svm import SVM
    return SVM


def test_all_classifiers_advertise_binary_targets(classifier_class):
    obj = classifier_class()
    tags = get_tags(obj)
    assert is_classifier(obj)
    assert tags.estimator_type == 'classifier'
    assert tags.target_tags.required is True
    assert tags.classifier_tags.multi_class is False


def test_default_sparse_and_pairwise_contracts(classifier_class):
    tags = get_tags(classifier_class())
    assert tags.input_tags.sparse is (classifier_class is not KernMD)
    assert tags.input_tags.pairwise is False


@pytest.mark.parametrize('cls', (GenDWD, GenDWDCV))
@pytest.mark.parametrize('implicit', [True, False])
def test_linear_sparse_tag_covers_both_supported_algorithms(cls, implicit):
    tags = get_tags(cls(implicit_P=implicit))
    assert tags.input_tags.sparse is True
    assert tags.input_tags.pairwise is False


@pytest.mark.parametrize('cls', KERNEL_CLASSES)
@pytest.mark.parametrize('kernel', (*SPARSE_KERNELS, *DENSE_KERNELS))
def test_kernel_sparse_and_pairwise_tags_follow_configured_input(cls, kernel):
    tags = get_tags(cls(kernel=kernel))
    assert tags.input_tags.sparse is (kernel in SPARSE_KERNELS)
    assert tags.input_tags.pairwise is (kernel == 'precomputed')


@pytest.mark.parametrize('cls', KERNEL_CLASSES)
@pytest.mark.parametrize('backend', ['auto', 'cholesky', 'spectral', 'lbfgs'])
@pytest.mark.parametrize('computation', ['standard', 'direct'])
def test_rbf_sparse_tag_is_independent_of_solver_and_arithmetic_route(cls, backend, computation):
    tags = get_tags(cls(kernel='rbf', backend=backend, rbf_computation=computation))
    assert tags.input_tags.sparse is True
    assert tags.input_tags.pairwise is False


@pytest.mark.parametrize('kernel', (*SPARSE_KERNELS, *DENSE_KERNELS))
def test_kernmd_does_not_advertise_sparse_training_from_query_support(kernel):
    tags = get_tags(KernMD(kernel=kernel))
    assert tags.input_tags.sparse is False
    assert tags.input_tags.pairwise is (kernel == 'precomputed')


@pytest.mark.parametrize('cls', KERNEL_CLASSES)
def test_tags_refresh_after_parameter_changes_without_mutating_old_tags(cls):
    obj = cls(kernel='linear')
    before = get_tags(obj)
    obj.set_params(kernel='precomputed')
    assert get_tags(obj).input_tags.pairwise is True
    assert get_tags(obj).input_tags.sparse is False
    assert before.input_tags.pairwise is False
    assert before.input_tags.sparse is True
    obj.set_params(kernel='chi2')
    assert get_tags(obj).input_tags.sparse is False
    assert get_tags(obj).input_tags.pairwise is False
    obj.set_params(kernel='rbf')
    assert get_tags(obj).input_tags.sparse is True
    assert get_tags(obj).input_tags.pairwise is False


@pytest.mark.parametrize('cls', (*KERNEL_CLASSES, KernMD))
def test_callable_policy_does_not_execute_or_replace_the_callback(cls):
    calls = []

    def matrix_callback(X, Y, **kwargs):
        calls.append((X, Y, kwargs))
        raise AssertionError('A metadata request must never call the user kernel')

    obj = cls(kernel=matrix_callback)
    tags = get_tags(obj)
    # DWD accepts and forwards CSR features. The callable is responsible for
    # supporting them and returning a valid dense training Gram matrix.
    # KernMD rejects sparse training features before invoking its callable.
    assert tags.input_tags.sparse is (cls in KERNEL_CLASSES)
    assert tags.input_tags.pairwise is False
    copied = clone(obj)
    assert asdict(get_tags(copied)) == asdict(tags)
    assert copied.get_params(deep=False)['kernel'] is matrix_callback
    assert obj.get_params(deep=False)['kernel'] is matrix_callback
    assert calls == []


def test_each_tag_request_returns_independent_metadata(classifier_class):
    obj, other = classifier_class(), classifier_class()
    expected = asdict(get_tags(obj))
    changed = get_tags(obj)
    changed.input_tags.sparse = not changed.input_tags.sparse
    changed.input_tags.pairwise = not changed.input_tags.pairwise
    changed.classifier_tags.multi_class = not changed.classifier_tags.multi_class
    assert asdict(get_tags(obj)) == expected
    assert asdict(get_tags(other)) == expected


def test_capability_tags_preserve_unrelated_classifier_metadata(classifier_class):
    obj = classifier_class()
    actual = asdict(get_tags(obj))
    inherited = asdict(ClassifierMixin.__sklearn_tags__(obj))
    for metadata in (actual, inherited):
        metadata['classifier_tags'].pop('multi_class')
        metadata['input_tags'].pop('sparse')
        metadata['input_tags'].pop('pairwise')
    assert actual == inherited


def test_clone_and_tag_queries_do_not_mutate_parameters_or_fit(classifier_class):
    obj = classifier_class()
    before = obj.get_params(deep=False)
    expected = asdict(get_tags(obj))
    copied = clone(obj)
    assert asdict(get_tags(copied)) == expected
    after = obj.get_params(deep=False)
    assert set(after) == set(before)
    assert all(after[key] is value for key, value in before.items())
    assert not any(name.endswith('_') for name in vars(obj))
    assert not any(name.endswith('_') for name in vars(copied))


def test_kernel_scaler_remains_a_dense_transformer():
    obj = KernelScaler()
    tags = get_tags(obj)
    assert not is_classifier(obj)
    assert tags.classifier_tags is None
    assert tags.input_tags.sparse is False
    assert tags.input_tags.pairwise is False
    assert tags.transformer_tags is not None
    obj.fit(np.eye(3))
    with pytest.raises(ValueError, match='fitted square shape'):
        obj.transform(np.ones((2, 3)))


@pytest.fixture
def small_binary_data():
    X = np.array([[-2., 0.], [-1., 1.], [-1., 0.],
                  [1., 0.], [1., -1.], [2., 0.]])
    return X, np.array([-1, -1, -1, 1, 1, 1])


@pytest.mark.parametrize('cls', (GenDWD, KernGDWD))
def test_sparse_training_tag_corresponds_to_accepted_fit_and_query(cls, small_binary_data):
    X, y = small_binary_data
    obj = cls(max_iter=3, stopping='fixed', random_state=23)
    assert get_tags(obj).input_tags.sparse is True
    obj.fit(sparse.csr_matrix(X), y)
    scores = obj.decision_function(sparse.csr_matrix(X))
    assert scores.shape == y.shape
    assert np.isfinite(scores).all()
    np.testing.assert_array_equal(obj.predict(sparse.csr_matrix(X)),
                                  obj.classes_[(scores > 0).astype(int)])


def test_callable_sparse_tag_corresponds_to_forwarded_csr_features(small_binary_data):
    X, y = small_binary_data
    calls = []

    def sparse_linear_kernel(A, B):
        calls.append((sparse.issparse(A), sparse.issparse(B)))
        return safe_sparse_dot(A, B.T, dense_output=True)

    obj = KernGDWD(kernel=sparse_linear_kernel, max_iter=3, stopping='fixed')
    assert get_tags(obj).input_tags.sparse is True
    assert calls == []
    obj.fit(sparse.csr_matrix(X), y)
    assert np.isfinite(obj.decision_function(sparse.csr_matrix(X))).all()
    assert calls and all(left and right for left, right in calls)


@pytest.mark.parametrize('cls', (GenDWD, KernGDWD, KernMD))
def test_binary_tag_corresponds_to_multiclass_refusal(cls, small_binary_data):
    X, _ = small_binary_data
    obj = cls()
    assert get_tags(obj).classifier_tags.multi_class is False
    with pytest.raises(ValueError, match='exactly two classes'):
        obj.fit(X, np.array([0, 1, 2, 0, 1, 2]))


@pytest.mark.parametrize('cls', (GenDWDCV, KernGDWDCV))
def test_binary_cv_tag_corresponds_to_multiclass_refusal(cls, small_binary_data):
    X, _ = small_binary_data
    # GenDWDCV delegates this rejection to its binary base estimator. Use a
    # valid small split so the test reaches that boundary rather than failing
    # because the default fold count exceeds the observations per class.
    obj = cls(cv=2, lambd_vals=(1.0,), q_vals=(1.0,),
              max_iter=3, stopping='fixed', random_state=23)
    assert get_tags(obj).classifier_tags.multi_class is False
    with pytest.raises(ValueError, match='exactly two classes'):
        obj.fit(X, np.array([0, 1, 2, 0, 1, 2]))


@pytest.mark.parametrize('check', (
    check_n_features_in_after_fitting,
    check_classifiers_regression_target,
    check_classifier_not_supporting_multiclass,
    check_fit2d_1sample,
))
def test_sklearn_classifier_input_diagnostics(classifier_class, check):
    estimator = classifier_class()
    if classifier_class in (GenDWDCV, KernGDWDCV):
        # A single candidate is sufficient to reach the fitted prediction path.
        estimator.set_params(lambd_vals=(1.0,), q_vals=(1.0,), cv=2)
    if classifier_class is KernGDWD:
        estimator.set_params(kernel='rbf')
    check(classifier_class.__name__, estimator)


@pytest.mark.parametrize('cls', (GenDWD, KernGDWD, KernMD))
@pytest.mark.parametrize('classes,dtype', (
    ((0.2, 0.7), float),
    ((2**53, 2**53 + 1), object),
))
def test_binary_label_diagnostics_preserve_exact_classes(cls, classes, dtype, small_binary_data):
    X, signs = small_binary_data
    y = np.array([classes[int(s > 0)] for s in signs], dtype=dtype)
    fitted = cls().fit(X, y)
    assert fitted.classes_.tolist() == list(classes)
    assert fitted.predict(X).tolist() == y.tolist()


@pytest.mark.parametrize('cls', (GenDWD, KernMD))
def test_feature_width_diagnostic_uses_legacy_fitted_shape(cls, small_binary_data):
    X, y = small_binary_data
    fitted = cls().fit(X, y)
    del fitted.n_features_in_
    assert fitted.predict(X).tolist() == y.tolist()
    message = rf'X has 1 features, but {cls.__name__} is expecting 2 features as input'
    with pytest.raises(ValueError, match=message):
        fitted.predict(X[:, :1])


def test_repeated_class_is_reported_as_one_class(small_binary_data):
    X, y = small_binary_data
    with pytest.raises(ValueError, match=r'\b(one|1) class\b') as error:
        KernMD().fit(X, np.ones_like(y))
    assert 'one sample' not in str(error.value) and '1 sample' not in str(error.value)


def test_integral_float_multiclass_target_is_not_called_continuous(small_binary_data):
    X, _ = small_binary_data
    with pytest.raises(ValueError, match='Only binary classification is supported') as error:
        KernMD().fit(X, np.array([1., 2., 3., 1., 2., 3.]))
    assert 'continuous' not in str(error.value).lower()


def test_rejected_fit_observes_classes_and_count_once(small_binary_data):
    observations = []

    class Labels:
        def __len__(self):
            observations.append('count')
            return 3

    class ObservedGenDWD(GenDWD):
        def __getattribute__(self, name):
            if name == 'classes_':
                observations.append('classes_')
                return Labels()
            return super().__getattribute__(name)

    X, _ = small_binary_data
    estimator = ObservedGenDWD()
    with pytest.raises(ValueError, match='exactly two classes'):
        estimator.fit(X, np.array([0, 1, 2, 0, 1, 2]))
    assert observations == ['classes_', 'count']
    assert 'classes_' not in vars(estimator)


def test_class_diagnostic_skips_nonvector_representatives(small_binary_data):
    class MatrixClasses(GenDWD):
        def __getattribute__(self, name):
            value = super().__getattribute__(name)
            return value.reshape(-1, 2) if name == 'classes_' else value

    X, _ = small_binary_data
    with pytest.raises(ValueError, match='exactly two classes') as error:
        MatrixClasses().fit(X, np.arange(len(X)) + 0.5)
    assert 'continuous' not in str(error.value)


def test_diagnostics_do_not_format_custom_counts():
    class Count(int):
        def __format__(self, spec):
            raise RuntimeError('custom count formatting')

    assert 'exactly two classes' in str(_binary_class_error('DWD', None, Count(3)))
    for observed, expected in ((Count(1), 2), (1, Count(2))):
        assert str(_feature_count_error(GenDWD(), observed, expected)) == (
            'Feature count differs from training data.')


def test_kernel_mean_difference_diagnostic_avoids_custom_dtype_equality():
    class Guard(type):
        __hash__ = type.__hash__

        def __eq__(cls, other):
            raise RuntimeError('custom scalar type comparison')

    class Record(np.void, metaclass=Guard):
        pass

    labels = np.array([(1,), (2,), (3,)], dtype=np.dtype((Record, [('n', 'i4')])))
    with pytest.raises(ValueError, match='exactly two classes'):
        kern_md(np.eye(3), labels)


def test_feature_diagnostic_does_not_invoke_custom_name_hooks():
    class Name(str):
        def __format__(self, spec):
            raise RuntimeError('custom class name formatting')

    class NameGuard(type):
        @property
        def __name__(cls):
            raise RuntimeError('custom metaclass name lookup')

    estimator = NameGuard(Name('GuardedEstimator'), (), {})()
    assert str(_feature_count_error(estimator, 1, 2)) == (
        'X has 1 features, but GuardedEstimator is expecting 2 features as input.')
