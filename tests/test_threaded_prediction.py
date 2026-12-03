"""The fitted model, including its prediction hooks, owns admission."""
from copy import copy

import numpy as np
import pytest
from sklearn import config_context

from dwd import _guarded_rbf, _prediction_norms, kernel_utils
from dwd.gen_kern_dwd import KernGDWD
from dwd.prediction import supports_threaded_prediction_v1


@pytest.fixture
def model():
    X = np.arange(12, dtype=float).reshape(-1, 2)
    return KernGDWD(kernel="rbf", stopping="fixed", max_iter=4).fit(X, [-1, 1] * 3)


def test_model_capability_follows_current_state(model):
    assert supports_threaded_prediction_v1(model) is True
    assert supports_threaded_prediction_v1(KernGDWD(kernel="rbf")) is False
    assert supports_threaded_prediction_v1(object()) is False
    for field, value in [("kernel_", "linear"), ("kernel_computation_", "sklearn"),
                         ("prediction_precision_", "unknown"), ("affine_computation_", "unknown"),
                         ("_Xfit", model._Xfit.astype(np.float32)), ("dual_coef_", np.ones((2, 2))),
                         ("classes_", np.array([-1, 1], dtype=object))]:
        changed = copy(model)
        setattr(changed, field, value)
        assert supports_threaded_prediction_v1(changed) is False, field
    assert supports_threaded_prediction_v1(model) is True


def test_missing_constructor_state_and_replaced_parent_tags(model, monkeypatch):
    invalid = copy(model)
    del invalid.kernel_kws
    assert supports_threaded_prediction_v1(invalid) is False
    monkeypatch.setattr(kernel_utils.KernelClfMixin, "__sklearn_tags__",
                        lambda self: pytest.fail("Parent tags hook executed on admission"))
    assert supports_threaded_prediction_v1(model) is False


@pytest.mark.parametrize("name", ["predict", "decision_function", "_compute_training_kernel",
                                 "_known_psd_kernel", "__sklearn_tags__"])
def test_method_replacement_declines_without_invoking_hook(model, name, monkeypatch):
    class CallerHook:
        def __get__(self, instance, owner):
            pytest.fail("The eligibility query executed a replacement descriptor")

    with monkeypatch.context() as patch:
        patch.setattr(KernGDWD, name, CallerHook())
        assert supports_threaded_prediction_v1(model) is False
    setattr(model, name, CallerHook())
    assert supports_threaded_prediction_v1(model) is False


@pytest.mark.parametrize(("module", "name"), [
    (_guarded_rbf, "guarded_rbf"), (kernel_utils, "_fitted_guarded_rbf"),
    (_prediction_norms, "prepare_norm_kernel"), (_prediction_norms, "prepare_public_norm_kernel")])
def test_custom_kernel_implementations_stay_on_caller(model, module, name, monkeypatch):
    monkeypatch.setattr(module, name, lambda *a, **kw: pytest.fail("Hook executed during admission"))
    assert supports_threaded_prediction_v1(model) is False


@pytest.mark.parametrize(("module", "name"), [
    (kernel_utils, "check_array"), (kernel_utils, "check_is_fitted"),
    (_guarded_rbf, "check_array"), (_prediction_norms._validation_module, "_assert_all_finite")])
def test_pair_eligibility_rechecks_validators_without_calling_them(model, module, name, monkeypatch):
    class CallerValidator:
        def __eq__(self, other):
            pytest.fail("Worker admission compared a validator by value")

        def __call__(self, *args, **kwargs):
            pytest.fail("Worker admission executed a validator")

    with config_context(assume_finite=True):
        assert supports_threaded_prediction_v1(model)
        with monkeypatch.context() as patch:
            patch.setattr(module, name, CallerValidator())
            assert not supports_threaded_prediction_v1(model)
        assert supports_threaded_prediction_v1(model)
