"""The fitted model, including its prediction hooks, owns admission."""
from copy import copy
from threading import current_thread
from types import FunctionType

import numpy as np
import pytest
from sklearn import config_context

from dwd import _guarded_rbf, _prediction_norms, kernel_utils, prediction
from dwd.gen_kern_dwd import KernGDWD
from dwd.prediction import supports_threaded_prediction_v1
from test_aligned_prediction import worker_context, worker_fitted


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


def test_positional_worker_skips_schema_and_declines_name_descriptors(model, monkeypatch):
    query = model._Xfit[:2].copy()
    expected = model.predict(query)
    assert supports_threaded_prediction_v1(model)

    def unexpected(*args, **kwargs):
        pytest.fail("Positional child prediction invoked feature-name validation")

    monkeypatch.setattr(kernel_utils, "_validate_feature_schema", unexpected)
    np.testing.assert_array_equal(model.predict(query), expected)
    # Admission must inspect descriptors without executing them on the caller.
    monkeypatch.setattr(KernGDWD, "feature_names_in_", property(unexpected), raising=False)
    assert not supports_threaded_prediction_v1(model)


@pytest.mark.parametrize("hook", ["__getattr__", "__getattribute__"])
def test_pair_capability_declines_dynamic_names_without_attribute_lookup(model, monkeypatch, hook):
    assert supports_threaded_prediction_v1(model)
    reads = []

    def lookup(self, name):
        reads.append(name)
        if name == "feature_names_in_":
            return np.array(["a", "b"])
        return object.__getattribute__(self, name)

    monkeypatch.setattr(KernGDWD, hook, lookup, raising=False)
    np.testing.assert_array_equal(model.feature_names_in_, ["a", "b"])
    reads.clear()
    assert not supports_threaded_prediction_v1(model)
    assert not reads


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


@pytest.mark.parametrize("role", ["selector", "implementation"])
def test_einsum_defaults_are_checked_without_executing_hooks(model, monkeypatch, role):
    implementation = np.einsum._implementation
    function = implementation if role == "implementation" else implementation.__globals__["_einsum_dispatcher"]
    defaults = function.__kwdefaults__

    class Hook:
        def __eq__(self, other):
            pytest.fail("Worker admission compared a custom default or dictionary key")

        def __bool__(self):
            pytest.fail("Worker admission evaluated a custom default")

        def __array_function__(self, *args):
            pytest.fail("Worker admission invoked an array callback")

        def __hash__(self):
            return hash("out")

    class CustomDict(dict):
        def get(self, *args):
            pytest.fail("Worker admission consulted a custom dictionary")

    hook = Hook()
    for changed in (None, {}, {"out": None}, {"optimize": defaults["optimize"]},
                    dict(defaults, out=hook), dict(defaults, optimize=hook),
                    CustomDict(defaults), {hook: None, "optimize": defaults["optimize"]}):
        with monkeypatch.context() as patch:
            patch.setattr(function, "__kwdefaults__", changed)
            assert not supports_threaded_prediction_v1(model)
        assert supports_threaded_prediction_v1(model)


def test_einsum_selector_out_callback_preserves_serial_query_order(
        worker_fitted, worker_context, monkeypatch):
    model, query = worker_fitted
    model.set_params(prediction_batch_size=8)
    query = query[:12]
    implementation = np.einsum._implementation
    selector = implementation.__globals__["_einsum_dispatcher"]
    calls = []

    class Observer:
        def __array_function__(self, function, types, args, kwargs):
            if np.shares_memory(args[1], query):
                calls.append((args[1].ctypes.data, len(args[1]), current_thread()))
            return function._implementation(*args, **kwargs)

    blocks = [(part.ctypes.data, len(part), current_thread()) for part in (query[:8], query[8:])]
    references = [method(query) for method in (model.predict, model.decision_function)]
    with monkeypatch.context() as patch:
        patch.setitem(selector.__kwdefaults__, "out", Observer())
        assert not supports_threaded_prediction_v1(model)
        for method, reference in zip((model.predict, model.decision_function), references):
            for jobs in (1, 2):
                calls.clear()
                assert method(query, prediction_jobs=jobs).tobytes() == reference.tobytes()
                assert calls == blocks
    assert supports_threaded_prediction_v1(model)


def test_provider_alias_cannot_identify_a_second_einsum_selector(monkeypatch):
    provider = np.einsum._implementation.__globals__
    original = provider["_einsum_dispatcher"]
    # NumPy's native dispatcher continues to use the original function.
    other = FunctionType(original.__code__.replace(), provider, original.__name__)
    other.__kwdefaults__ = original.__kwdefaults__.copy()
    monkeypatch.setitem(provider, "_einsum_dispatcher", other)
    assert not prediction._unique_einsum_selector.__wrapped__(other)
