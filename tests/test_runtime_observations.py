"""Public residual and fitted-basis observations on real and simulated bindings."""
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from dwd import _compiled_residual, _native_residual
from dwd.gen_kern_dwd import KernGDWD
from dwd.kernel_state import dense_training_basis_matches_v1, kernel_fit_comparison_sha256_v1
from dwd.runtime import residual_runtime_observation_v1


@pytest.mark.parametrize("screen", (False, True))
def test_current_residual_binding_and_independent_screen(monkeypatch, tmp_path, screen):
    monkeypatch.setattr(_native_residual, "_native_supported", lambda: screen)
    monkeypatch.setattr(_compiled_residual, "_ACCEL", None)
    assert residual_runtime_observation_v1() == (None, screen, ())
    module = ModuleType("fixture")
    module.__file__ = tmp_path / "fixture.pyd"
    module.evaluate = lambda: None
    monkeypatch.setattr(_compiled_residual, "_ACCEL", module)
    path, supported, tokens = residual_runtime_observation_v1()
    assert path == str(module.__file__) and supported is screen
    assert tokens[0] is module and tokens[1] is module.evaluate
    module.evaluate = lambda: None
    again = residual_runtime_observation_v1()
    assert again[:2] == (path, screen) and again[2][1] is not tokens[1]


def test_unknown_binding_or_missing_origin_refuses(monkeypatch):
    module = ModuleType("fixture")
    for invalid in (SimpleNamespace(evaluate=lambda: None), module):
        monkeypatch.setattr(_compiled_residual, "_ACCEL", invalid)
        with pytest.raises(ValueError, match="identity"):
            residual_runtime_observation_v1()
    module.evaluate = lambda: None
    with pytest.raises(ValueError, match="origin"):
        residual_runtime_observation_v1()


def test_dense_training_basis_uses_all_rows_in_order_without_exposing_storage():
    X = np.arange(16, dtype=float).reshape(8, 2)
    model = KernGDWD(kernel="linear", stopping="fixed", max_iter=1)
    assert not dense_training_basis_matches_v1(model, X)
    model.fit(X, np.tile([-1, 1], 4))
    assert dense_training_basis_matches_v1(model, X.copy(order="F"))
    assert not dense_training_basis_matches_v1(model, X[::-1])
    assert not dense_training_basis_matches_v1(model, X[:, :1])
    change = X.copy()
    change[-1, -1] = np.nextafter(change[-1, -1], np.inf)
    assert not dense_training_basis_matches_v1(model, change)


def test_kernel_fit_comparison_declared_state_and_required_fields():
    X = np.arange(16, dtype=float).reshape(8, 2)
    y = np.tile([-1, 1], 4)
    model = KernGDWD(kernel="rbf", kernel_kws={"gamma": .1}, stopping="fixed", max_iter=2).fit(X, y)
    digest = kernel_fit_comparison_sha256_v1(model)
    model._future_storage = slice(1, 2)
    model.diagnostics_["future_group"] = {"unknown": slice(3, 4)}
    model.diagnostics_["total_seconds"] = 4e5
    model.diagnostics_.setdefault("spectral_restart", {})["successful_attempt_timing"] = {
        "total_seconds": 1.0}
    assert kernel_fit_comparison_sha256_v1(model) == digest
    model.converged_ = not model.converged_
    assert kernel_fit_comparison_sha256_v1(model) != digest
    del model.dual_coef_
    with pytest.raises(ValueError, match="Missing core"):
        kernel_fit_comparison_sha256_v1(model)
    with pytest.raises(ValueError, match="fitted RBF"):
        kernel_fit_comparison_sha256_v1(KernGDWD())
