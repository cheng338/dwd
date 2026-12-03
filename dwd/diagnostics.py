"""Versioned compact reports from DWD solver diagnostics."""
import numpy as np


_TIMING_FIELDS = ("setup_seconds", "optimization_seconds", "total_seconds")
_SOLVER_DIAGNOSTIC_FIELDS = (
    *_TIMING_FIELDS, "requested_backend", "initial_backend", "effective_backend",
    "auto_fallback", "fallback_reason", "prediction_precision",
    "score_reconstruction_max_error", "objective_reconstruction_error",
    "optimality_criterion", "optimality_tolerance", "coefficient_representation",
    "returned_state_uses_certified_columns", "residual_check_order",
    "requested_residual_check_order", "initial_residual_check_order",
    "requested_linear_action", "linear_action", "initial_linear_action",
    "requested_acceleration", "acceleration",
    ("linear_system_diagnostics", (
        "linear_system", "factor_representation", "linear_solves", "linear_recoveries",
        "requested_linear_action", "effective_linear_action", "inverse_ever_built",
        "inverse_matrix_bytes", "inverse_build_attempts", "inverse_build_seconds",
        "inverse_build_failure", "inverse_candidate_calls",
        "refinement_steps", "max_linear_residual", "max_constraint_residual",
        "max_estimated_rkhs_solve_error", "added_objective_regularization",
        "positive_eigenvalues_discarded", "residual_checks_are_interval_certificates",
        "native_refinement_trials", "native_refinement_discarded",
        "native_refinement_acceptances", "native_refinement_seconds",
        "compensated_residual_checks", "compensated_residual_seconds",
        "native_residual_checks", "native_residual_seconds",
        "adaptive_residual_probes", "adaptive_residual_probe_errors",
        "last_adaptive_residual_probe_error", "adaptive_residual_probe_seconds",
        "adaptive_residual_probe_invalidations", "adaptive_residual_probe_acceptances",
        "adaptive_native_trials_skipped", "adaptive_residual_probe_fallbacks",
        "adaptive_residual_probe_reuses", "adaptive_residual_history_resets")),
    ("dual_certificate", (
        "feasibility", "slope_quantum", "dual_quadratic_method", "fallback_reason",
        "dual_objective_lower_bound", "dual_objective_is_lower_bound",
        "kernel_assumption", "primal_objective_and_gap_are_estimates",
        "arithmetic_assumptions")),
    ("mm_function_recovery", (
        "attempted", "accepted_actions", "native_small_spectral_actions",
        "rounded_exact_actions", "reduced_coefficient_gauge_checked",
        "true_mm_function_checked", "kernel_approximation_used",
        "positive_directions_discarded", "certificate_status", "exact_recovery",
        "initial_numerical_failure", "total_seconds",
        ("resource_caps", ("max_entries", "max_rank", "max_bits", "max_operations")),
        ("certificate", ("certified", "rank", "n", "seconds", "max_entries",
                         "max_rank", "max_bits", "max_operations")),
        ("preparation", ("status", "n", "rank", "delta", "gauge",
                         "positive_directions_discarded", "original_kernel_unchanged",
                         "preparation_seconds", "budget_scope")),
        ("last_action", ("status", "accepted_candidate", "absolute_offset_checked",
                         "exact_Kalpha_scores_rounded", "reduced_A_gauge_checked",
                         "true_MM_function_checked", "rkhs_norm_squared")))),
    ("spectral_restart", (
        "attempts", "restarts", "discarded_completed_updates", "failed_attempted_iteration",
        "successful_updates", "total_completed_updates", "total_attempted_updates",
        "max_iter_per_attempt", "initialization_reused", "original_kernel_reused",
        "history_scope",
        ("successful_attempt_timing", _TIMING_FIELDS),
        ("failed_attempt", ("completed_iterations", "failed_iteration", "setup_seconds",
                            "optimization_seconds", "elapsed_seconds", "failed_backend",
                            "mm_function_recovery_attempted",
                            "mm_function_recovery_accepted_actions",
                            "mm_function_certificate_status",
                            ("acceleration_counts", (
                                "acceleration_restarts", "acceleration_numerical_restarts",
                                "acceleration_proposals", "acceleration_accepted_updates")))))),
)


def _compact_diagnostic_fields(source, fields):
    """Copy an explicit, bounded scalar summary; absent/omitted facts stay unknown."""
    result = {}
    if not issubclass(type(source), dict):
        return result
    for field in fields:
        if isinstance(field, tuple):
            name, children = field
            value = _compact_diagnostic_fields(source.get(name), children)
            if value:
                result[name] = value
        elif field in source:
            value = source[field]
            if issubclass(type(value), np.generic):
                value = value.item()
            # No arrays, histories or custom objects survive lean storage.
            # Long text is omitted, not clipped into a misleading partial fact.
            kind = type(value)
            if value is None or kind is bool or kind is int or kind is float:
                result[field] = value
            elif kind is str and len(value) <= 1024:
                result[field] = value
    return result


def compact_solver_diagnostics_v1(raw):
    """Return the v1 scalar subset of a fitted solver's diagnostics_ dictionary.

    Each call returns a fresh dictionary. Missing fields and empty groups are
    omitted. Explicit None, booleans, integers and floats are preserved, as
    are strings up to 1,024 characters. NumPy scalars are unboxed before
    applying these rules. Passing None or another non-dict value returns an empty dict.
    """
    return _compact_diagnostic_fields(raw, _SOLVER_DIAGNOSTIC_FIELDS)
