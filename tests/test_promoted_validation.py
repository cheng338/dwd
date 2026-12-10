"""Batched Gaussian prediction uses the operands returned by validation."""
import importlib
import sys
import warnings
from copy import deepcopy
from unittest.mock import patch

import numpy as np
import pytest

from dwd import _prediction_norms
from dwd.gen_kern_dwd import KernGDWD, KernGDWDCV


def fitted_query(cv=False):
    rng = np.random.default_rng(15927)
    train = rng.normal(size=(24, 7))
    options = dict(kernel="rbf", stopping="fixed", max_iter=3, prediction_batch_size=3)
    if cv:
        model = KernGDWDCV(lambd_vals=(.05,), q_vals=(1,), kernel_kws_vals=({"gamma": .17},),
                           cv=2, random_state=19, **options)
    else:
        model = KernGDWD(lambd=.05, kernel_kws={"gamma": .17}, **options)
    model.fit(train, np.tile([-1, 1], 12))
    return model, rng.normal(size=(13, 7)).astype(np.float32)


@pytest.mark.parametrize("cv", [False, True])
@pytest.mark.parametrize("method", ["decision_function", "predict"])
def test_prediction_uses_converted_basis(cv, method, monkeypatch):
    model, query = fitted_query(cv)
    basis = getattr(model, "best_estimator_", model)._Xfit
    shifted = deepcopy(model)
    getattr(shifted, "best_estimator_", shifted)._Xfit[:] += 2.
    expected = getattr(shifted, method)(query, prediction_jobs=2)
    operation = getattr(model, method)
    assert expected.tobytes() != operation(query, prediction_jobs=2).tobytes()

    asarray = np.asarray

    def convert(value, *args, **kwargs):
        return asarray(value + 2. if value is basis else value, *args, **kwargs)

    monkeypatch.setattr(np, "asarray", convert)
    actual = operation(query, prediction_jobs=2)
    assert actual.dtype == expected.dtype and actual.shape == expected.shape
    assert actual.tobytes() == expected.tobytes()


def test_prediction_propagates_basis_conversion_error(monkeypatch):
    model, query = fitted_query()
    asarray = np.asarray

    def convert(value, *args, **kwargs):
        if value is model._Xfit:
            raise ValueError("converter rejected fitted basis")
        return asarray(value, *args, **kwargs)

    monkeypatch.setattr(np, "asarray", convert)
    with pytest.raises(ValueError, match="^converter rejected fitted basis$"):
        model.predict(query)


def ordinary_batches():
    return patch.object(_prediction_norms, "prepare_norm_kernel", return_value=None)


@pytest.mark.parametrize("method", ["predict", "decision_function"])
def test_prediction_preserves_per_batch_warning_delivery(method):
    model, query = fitted_query()
    model.intercept_ = model.intercept_.astype(complex)

    def observe():
        with warnings.catch_warnings(record=True) as messages:
            warnings.simplefilter("default")
            result = getattr(model, method)(query)
        return result.tobytes(), [(item.category, str(item.message)) for item in messages]

    with ordinary_batches():
        expected = observe()
    assert any(kind is np.exceptions.ComplexWarning for kind, _ in expected[1])
    assert observe() == expected


def test_prediction_observes_registered_dataframe_plugin(tmp_path, monkeypatch):
    from sklearn.utils import validation

    if not hasattr(validation, "_nw_into_df_or_series"):
        pytest.skip("This scikit-learn validator does not delegate to Narwhals")
    plugins = pytest.importorskip("narwhals.plugins")
    discover = getattr(plugins, "_discover_entrypoints", None)
    if not hasattr(discover, "cache_clear"):
        pytest.skip("This Narwhals version uses a different plugin registry")

    model, query = fitted_query()
    name = "dwd_test_numpy_frame_plugin"
    assert name not in sys.modules
    (tmp_path / (name + ".py")).write_text(
        "NATIVE_PACKAGE = 'numpy'\nbasis = None\ncalls = 0\n"
        "def is_native(value):\n    global calls\n    if value is basis:\n"
        "        calls += 1\n    return False\n", encoding="utf-8")
    dist = tmp_path / (name + "-1.0.dist-info")
    dist.mkdir()
    (dist / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: 1.0\n", encoding="utf-8")
    (dist / "entry_points.txt").write_text(f"[narwhals.plugins]\n{name} = {name}\n", encoding="utf-8")
    try:
        with monkeypatch.context() as changes:
            changes.syspath_prepend(tmp_path)
            discover.cache_clear()
            plugin = importlib.import_module(name)
            plugin.basis = model._Xfit
            with ordinary_batches():
                expected = model.predict(query)
            expected_calls = plugin.calls
            assert expected_calls > 0
            plugin.calls = 0
            assert model.predict(query).tobytes() == expected.tobytes()
            assert plugin.calls == expected_calls
    finally:
        discover.cache_clear()
        sys.modules.pop(name, None)
