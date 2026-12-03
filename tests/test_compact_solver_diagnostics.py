"""The public v1 projection retains bounded, independently owned solver facts."""

import json
import math
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pytest

from dwd.diagnostics import _SOLVER_DIAGNOSTIC_FIELDS, compact_solver_diagnostics_v1


def test_v1_preserves_complete_original_field_set():
    # Captured from the original Ensemble projection. Each path has its own
    # sentinel so moving a value between fields also fails this comparison.
    fixture = Path(__file__).parent / "fixtures" / "compact_solver_diagnostics_v1.json"
    original = json.loads(fixture.read_text(encoding="utf-8"))

    def check_names(fields, record):
        names = {field if isinstance(field, str) else field[0] for field in fields}
        assert names == record.keys()
        for field in fields:
            if isinstance(field, tuple):
                name, children = field
                check_names(children, record[name])

    check_names(_SOLVER_DIAGNOSTIC_FIELDS, original)
    assert compact_solver_diagnostics_v1(original) == original


def test_v1_uses_concrete_scalar_and_dictionary_types():
    class ClaimsInt(type):
        def __eq__(cls, other):
            return other is int

    class Custom(metaclass=ClaimsInt):
        @property
        def __class__(self):
            raise AssertionError("compact reports must use the concrete type")

    custom = Custom()
    assert compact_solver_diagnostics_v1(custom) == {}
    assert compact_solver_diagnostics_v1({"total_seconds": custom, "dual_certificate": custom}) == {}


def test_v1_copies_reported_solver_facts_at_each_depth():
    raw = {
        "total_seconds": np.float32(0.25),
        "auto_fallback": np.bool_(False),
        "fallback_reason": None,
        "linear_system_diagnostics": {"linear_solves": np.int64(3)},
        "dual_certificate": {"dual_quadratic_method": np.str_("direct")},
        "mm_function_recovery": {
            "certificate": {"certified": True, "rank": 0, "matrix": np.eye(2)},
            "last_action": {"candidate_history": [1, 2]},
        },
        "spectral_restart": {
            "failed_attempt": {"acceleration_counts": {"acceleration_proposals": 4}},
        },
        "objective_history": [1.0],
        "unknown_scalar": 5,
    }
    result = compact_solver_diagnostics_v1(raw)
    assert result == {
        "total_seconds": 0.25, "auto_fallback": False, "fallback_reason": None,
        "linear_system_diagnostics": {"linear_solves": 3},
        "dual_certificate": {"dual_quadratic_method": "direct"},
        "mm_function_recovery": {"certificate": {"certified": True, "rank": 0}},
        "spectral_restart": {
            "failed_attempt": {"acceleration_counts": {"acceleration_proposals": 4}},
        },
    }
    assert type(result["total_seconds"]) is float
    assert result["auto_fallback"] is False
    assert type(result["linear_system_diagnostics"]["linear_solves"]) is int
    assert type(result["dual_certificate"]["dual_quadratic_method"]) is str
    raw["mm_function_recovery"]["certificate"]["rank"] = 8
    assert result["mm_function_recovery"]["certificate"]["rank"] == 0
    result["spectral_restart"]["failed_attempt"]["acceleration_counts"].clear()
    assert raw["spectral_restart"]["failed_attempt"]["acceleration_counts"] == {
        "acceleration_proposals": 4}


def test_v1_preserves_nan_and_bounded_text_and_omits_unsupported_values():
    class CustomInt(int):
        pass

    text = "x" * 1024
    raw = {
        "fallback_reason": text,
        "requested_backend": text + "x",
        "setup_seconds": CustomInt(1),
        "optimization_seconds": np.array(0.5),
        "total_seconds": np.float32("nan"),
        "prediction_precision": np.bytes_("double"),
        "dual_certificate": {"feasibility": [True]},
        "spectral_restart": {"failed_attempt": "cholesky"},
    }
    result = compact_solver_diagnostics_v1(raw)
    assert set(result) == {"fallback_reason", "total_seconds"}
    assert result["fallback_reason"] == text
    assert type(result["total_seconds"]) is float and math.isnan(result["total_seconds"])


@pytest.mark.parametrize("raw", [None, {}, [], MappingProxyType({"auto_fallback": False})])
def test_v1_empty_results_are_independent(raw):
    first = compact_solver_diagnostics_v1(raw)
    second = compact_solver_diagnostics_v1(raw)
    assert first == second == {}
    assert first is not second
