"""Observations of fitted kernel DWD state for trusted model recovery."""

import hashlib
import json

import numpy as np


def dense_training_basis_matches_v1(model, X):
    """Check a KernGDWD dense training basis against the supplied rows.

    Supply finite training rows as a plain 2-D NumPy array of booleans,
    integers or real floats. Compare the float64 basis in row and column order. A match
    requires exact numeric equality, including at integer precision limits.
    Array subclasses and missing or malformed bases return False.
    Fitted status, ordered classes and coefficients are separate observations.
    """
    from .gen_kern_dwd import KernGDWD

    if type(model) is not KernGDWD or type(X) is not np.ndarray:
        return False
    basis = getattr(model, "_Xfit", None)
    if (type(basis) is not np.ndarray or basis.dtype.kind != "f" or basis.itemsize != 8
            or X.dtype.kind not in "biuf" or X.ndim != 2 or basis.shape != X.shape
            or X.shape[0] < 2 or X.shape[1] == 0 or not np.array_equal(basis, X)):
        return False
    if X.dtype.kind in "iu" and X.itemsize >= 8:
        # Forward comparison can round large integers to the same float64.
        # The exclusive upper endpoint is an exact power of two. Once it is
        # excluded, every float that compared equal is in the integer range.
        if basis.max() >= float(int(np.iinfo(X.dtype).max) + 1):
            return False
        return np.array_equal(basis.astype(X.dtype), X)
    return True


_FIT_FIELDS = (
    "kernel_computation_", "kernel_self_construction_", "kernel_symmetry_correction_",
    "prediction_precision_", "affine_computation_", "exact_recovery_",
    "objective_history_", "obj_vals_", "returned_iteration_", "final_objective_",
    "n_iter_", "total_iterations_", "iterations_per_attempt_", "converged_",
    "criterion_reached_", "termination_reason_", "C_", "C_conversion_finite_",
    "gradient_inf_norm_", "rkhs_gradient_norm_", "dual_gap_", "dual_equality_residual_",
    "stationarity_residual_", "stationarity_checked_", "optimality_met_",
    "objective_tolerance_met_", "backend_", "requested_linear_action_", "linear_action_",
    "requested_acceleration_", "acceleration_", "requested_residual_check_order_",
    "residual_check_order_",
)


def _fit_state_value(value):
    """Encode selected values with type, shape and exact array bytes."""
    kind = type(value)
    if kind is np.ndarray and not value.dtype.hasobject:
        return ["array", value.dtype.str, value.shape,
                hashlib.sha256(np.ascontiguousarray(value)).hexdigest()]
    if isinstance(value, np.generic) and value.dtype.kind in "biuf":
        return ["numpy_scalar", value.dtype.str, str(value)]
    if kind is float:
        return ["float", value.hex()]
    if value is None or kind is str or kind is int or kind is bool:
        return value
    if kind is list or kind is tuple:
        return [kind.__name__, [_fit_state_value(item) for item in value]]
    if kind is dict and all(type(name) is str for name in value):
        return {name: _fit_state_value(item) for name, item in value.items()}
    raise ValueError("Unsupported value in kernel fit comparison state")


def _untimed_report(report):
    result = {}
    for name, value in report.items():
        if name == "seconds" or name.endswith("_seconds"):
            continue
        if type(value) is dict:
            value = _untimed_report(value)
            if not value:
                continue
        result[name] = value
    return result


def kernel_fit_comparison_sha256_v1(model):
    """Fingerprint a dense binary RBF KernGDWD fit for trusted pair recovery.

    The v1 digest covers the fitted basis, ordered classes, coefficients,
    kernel and prediction controls, reported stopping and objective history,
    and nontiming compact solver diagnostics. Only declared fields participate.
    Pair recovery supplies signed binary labels. Object-backed class arrays
    are outside this operation's domain. The caller binds constructor
    parameters and verifies the full pickle bytes.
    """
    from dwd.gen_kern_dwd import KernGDWD
    from .diagnostics import compact_solver_diagnostics_v1

    if type(model) is not KernGDWD or getattr(model, "kernel_", None) != "rbf":
        raise ValueError("Kernel fit comparison requires an exact fitted RBF KernGDWD")
    # Pair recovery supports the class's built-in prediction implementation.
    prediction_hooks = ("_prediction_input_dtype", "predict", "decision_function",
                        "_compute_kernel", "_kernel_decision_product",
                        "_compute_training_kernel", "_known_psd_kernel")
    if any(name in vars(model) for name in prediction_hooks):
        raise ValueError("Per-instance kernel prediction overrides cannot be compared")
    required = ("classes_", "n_features_in_", "dual_coef_", "intercept_", "kernel_kws_")
    if any(not hasattr(model, name) for name in required):
        raise ValueError("Missing core kernel fit comparison state")
    basis = getattr(model, "_Xfit", None)
    if (type(basis) is not np.ndarray or basis.dtype.kind != "f" or basis.itemsize != 8
            or basis.ndim != 2 or basis.shape[0] < 2 or basis.shape[1] < 1
            or basis.shape[1] != model.n_features_in_
            or np.shape(model.classes_) != (2,)
            or np.shape(model.dual_coef_) != (1, len(basis)) or np.shape(model.intercept_) != (1,)):
        raise ValueError("Malformed dense binary kernel fit comparison state")
    state = {name: getattr(model, name) for name in required}
    state.update({name: getattr(model, name) for name in _FIT_FIELDS if hasattr(model, name)})
    state.update(training_basis=basis, kernel=model.kernel_,
                 solver=_untimed_report(compact_solver_diagnostics_v1(getattr(model, "diagnostics_", None))))
    if hasattr(model, "validation_history_"):
        state["validation_history_"] = [
            {name: row[name] for name in ("iteration", "score", "prediction_precision") if name in row}
            for row in model.validation_history_]
    encoded = json.dumps(_fit_state_value(state), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()
