"""Automatic SOCP penalties use the median of represented cross-class distances."""

from decimal import Decimal, localcontext
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.sparse import csr_matrix
from scipy.spatial.distance import cdist

pytest.importorskip("cvxpy")
from dwd._auto_penalty import _middle_distances, _screened_middle
from dwd.socp_dwd import DWD, auto_dwd_C


STORAGE = pytest.mark.parametrize("store", [np.asarray, csr_matrix], ids=["dense", "csr"])


def reference_penalty(X, y, const):
    """Evaluate each distance separately, using the exact stored input floats."""
    with localcontext() as context:
        context.prec = 90
        rows = [[Decimal.from_float(float(value)) for value in row] for row in X]
        first, second = np.unique(y)
        distances = []
        for i in np.flatnonzero(y == first):
            for j in np.flatnonzero(y == second):
                squared = sum((a - b) ** 2 for a, b in zip(rows[i], rows[j]))
                distances.append(squared.sqrt())
        distances.sort()
        count = len(distances)
        median = (distances[(count - 1) // 2] + distances[count // 2]) / 2
        return float(Decimal.from_float(float(const)) / median ** 2)


@STORAGE
@pytest.mark.parametrize("gap", [1, 17])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_represented_gap_survives_translation(store, gap, dtype):
    # For float32, translate the other coordinate so the original gap remains
    # representable even though the common offset dominates both squared norms.
    if dtype == np.float32:
        centered = np.array([[0, 0], [0, gap]], dtype=dtype)
        translated = centered + np.array([2**30, 0], dtype=dtype)
    else:
        centered = np.array([[0], [gap]], dtype=dtype)
        translated = centered + 2.0**30

    for X in (centered, translated):
        assert auto_dwd_C(store(X), ["a", "b"]) == pytest.approx(
            100 / gap**2, rel=3 * float(np.finfo(dtype).eps), abs=0
        )


@STORAGE
def test_true_ties_count_toward_a_translated_even_median(store):
    # Distances are 0, 0, 3, 17. The two middle distances are 0 and 3.
    origin = 2.0**30
    X = origin + np.array([[0.], [0.], [0.], [3.], [17.]])
    actual = auto_dwd_C(store(X), [0, 1, 1, 1, 1], const=9.)
    assert actual == pytest.approx(4., rel=1e-14)

    # One more genuinely coincident row makes the middle distance zero.
    X = np.vstack([X, [[origin]]])
    with pytest.raises(ValueError, match="positive median"):
        auto_dwd_C(store(X), [0, 1, 1, 1, 1, 1])


@STORAGE
@pytest.mark.parametrize("unit", [1., 2.0**-400])
def test_distant_outlier_does_not_erase_the_median(store, unit):
    # Four of six distances come from the local cluster. In units of its
    # spacing, their sorted values are 1, 2, 2, 3. Both other distances are huge.
    cluster = unit * (2.0**30 + np.arange(4))
    X = np.r_[2.0**900, cluster][:, None]
    actual = auto_dwd_C(store(X), [0, 0, 0, 1, 1])
    assert actual == pytest.approx(16 / unit**2, rel=2e-14, abs=0)


@STORAGE
@pytest.mark.parametrize(
    "left, right, const, expected",
    [
        (0., 2.0**537, 1., 2.0**-1074),
        (0., 2.0**700, 2.0**450, 2.0**-950),
        (0., 2.0**-700, 2.0**-450, 2.0**950),
        (-2.0**1023, 2.0**1023, 2.0**1023, 2.0**-1025),
    ],
    ids=["subnormal-C", "squared-overflow", "squared-underflow", "distance-overflow"],
)
def test_representable_penalty_survives_intermediate_range_limits(
    store, left, right, const, expected
):
    X = store(np.array([[left], [right]]))
    actual = auto_dwd_C(X, [-1, 1], const=const)
    assert actual == pytest.approx(expected, rel=2e-14, abs=0)


@STORAGE
@pytest.mark.parametrize("n_a, n_b, p", [(3, 5, 2), (2, 7, 13), (5, 4, 33)])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_mixed_shape_cross_pairs_match_decimal_reference(store, n_a, n_b, p, dtype):
    rng = np.random.default_rng(134)
    y = np.repeat(["left", "right"], [n_a, n_b])
    X = rng.integers(-31, 32, size=(len(y), p)).astype(dtype) / 8
    X[rng.random(X.shape) < .5] = 0
    X[y == "right", -1] += 8
    # This coordinate cancels for every pair. Its scale overwhelms the
    # remaining coordinates in an uncentered norm/dot-product calculation.
    X[:, 0] = 2.0**32
    order = rng.permutation(len(y))
    X, y = X[order], y[order]
    expected = reference_penalty(X, y, const=7.25)
    tolerance = 5e-7 if dtype == np.float32 else 2e-13
    assert auto_dwd_C(store(X), y, const=7.25) == pytest.approx(
        expected, rel=tolerance, abs=0
    )


@STORAGE
def test_auto_fit_passes_accurate_penalty_to_solver(monkeypatch, store):
    X = store(np.array([[2.0**30], [2.0**30 + 17]]))
    solver = Mock(return_value=(np.zeros(1), 0., np.zeros(2), np.ones(2),
                                SimpleNamespace(status="optimal")))
    monkeypatch.setattr("dwd.socp_dwd.solve_dwd_socp", solver)
    fitted = DWD(C="auto").fit(X, [-1, 1])
    solver.assert_called_once()
    assert solver.call_args.kwargs["C"] == fitted.C_
    assert fitted.C_ == pytest.approx(100 / 17**2, rel=2e-14)


@pytest.mark.skipif(np.finfo(np.longdouble).maxexp == 1024,
                    reason="requires a wider floating-point exponent")
def test_finite_extended_feature_must_fit_working_dtype():
    far = np.ldexp(np.longdouble(1), 2000)
    X = np.array([[0], [1], [2], [far]], dtype=np.longdouble)
    with pytest.raises(ValueError):
        auto_dwd_C(X, [0, 1, 1, 1])


@STORAGE
def test_tiny_gap_with_shared_huge_coordinate(store):
    X = np.array([[2.**900, 0], [2.**900, 2.**-550]])
    assert auto_dwd_C(store(X), [0, 1], const=2.**-600) == 2.**500


def test_wide_csr_distinguishes_columns_with_matching_low_bits():
    columns = np.array([0, 2**32], dtype=np.int64)
    X = csr_matrix(([3., 4.], columns, [0, 1, 2]), shape=(2, 2**32 + 1))
    assert auto_dwd_C(X, [0, 1]) == 4.


@STORAGE
@pytest.mark.parametrize("invalid", [np.nan, np.inf])
def test_invalid_middle_distance_when_input_checks_are_disabled(store, invalid):
    from sklearn import config_context

    with config_context(assume_finite=True), pytest.raises(ValueError, match="positive median"):
        auto_dwd_C(store([[0.], [invalid]]), [-1, 1])


def central_ranks(n_a, n_b):
    count = n_a * n_b
    return np.array([(count - 1) // 2, count // 2])


@STORAGE
@pytest.mark.parametrize("n_a, n_b, p", [(391, 49, 128), (1025, 1024, 2)],
                         ids=["skewed-classes", "replay-over-8-MiB"])
def test_screened_ranks_match_full_direct_evaluation(store, n_a, n_b, p):
    rng = np.random.default_rng(1931)
    A = rng.normal(size=(n_a, p))
    B = rng.normal(size=(n_b, p))
    if p > 2:
        A[rng.random(A.shape) < .85] = 0
        B[rng.random(B.shape) < .85] = 0
    ranks = central_ranks(n_a, n_b)
    expected = np.partition(cdist(A, B).ravel(), ranks)[ranks]
    A, B = store(A), store(B)
    for left, right in ((A, B), (B, A)):
        selected = _screened_middle(left, right, ranks)
        assert selected is not None
        np.testing.assert_allclose(selected, expected, rtol=5e-15, atol=0)


@STORAGE
def test_screened_near_ties_use_direct_order_of_central_pairs(store):
    # Row i contributes 64 distances i+1, ..., i+1+63/64. Move the next
    # row to put the two middle distances a few input ULPs apart. The
    # translation makes their Gram squared distances indistinguishably close.
    offset = 2.0**11
    A = np.zeros((256, 128))
    B = np.zeros((64, 128))
    A[:, 0] = offset + np.arange(1, 257)
    B[:, 0] = offset - np.arange(64) / 64
    first = 128 + 63 / 64
    second = first + 4 * np.spacing(offset)
    A[128, 0] = offset + second
    selected = _screened_middle(store(A), store(B), central_ranks(len(A), len(B)))
    assert selected is not None
    np.testing.assert_allclose(selected, [first, second], rtol=1e-15, atol=0)


@STORAGE
@pytest.mark.parametrize("scenario", ["broad-tie", "large-offset"])
def test_ambiguous_screen_falls_back_to_direct_distances(store, scenario):
    A = np.zeros((256, 128))
    B = np.zeros((64, 128))
    if scenario == "broad-tie":
        A[:, 0] = 3
    else:
        A[:, 0] = 2.0**42 + np.arange(len(A))
        B[:, 0] = 2.0**42 - np.arange(len(B)) / 64
    ranks = central_ranks(len(A), len(B))
    expected = np.partition(cdist(A, B).ravel(), ranks)[ranks]
    A, B = store(A), store(B)
    assert _screened_middle(A, B, ranks) is None
    np.testing.assert_array_equal(_middle_distances(A, B, ranks), expected)


@STORAGE
def test_finite_extremes_in_strict_mode_preserve_auto_fit_and_input_checks(monkeypatch, store):
    maximum = np.finfo(float).max
    # The outlying row contains opposing extremes. Every other cross-class
    # distance is exactly one, irrespective of any overflow in validation sums.
    X = np.zeros((10, 16))
    X[1:-1, 0] = 1
    X[-1] = [maximum] * 8 + [-maximum] * 8
    y = [0] + [1] * (len(X) - 1)
    solver = Mock(return_value=(np.zeros(X.shape[1]), 0., np.zeros(len(X)),
                                np.ones(len(X)), SimpleNamespace(status="optimal")))
    monkeypatch.setattr("dwd.socp_dwd.solve_dwd_socp", solver)
    model = DWD(C="auto")
    with np.errstate(all="raise"):
        assert auto_dwd_C(store(X), y) == 100.
        assert model.fit(store(X), y).C_ == 100.
        for value in (np.inf, np.nan):
            invalid = X.copy()
            invalid[-1, 0] = value
            with pytest.raises(ValueError):
                auto_dwd_C(store(invalid), y)
            with pytest.raises(ValueError):
                model.fit(store(invalid), y)
            assert not hasattr(model, "C_")
    solver.assert_called_once()
    assert solver.call_args.kwargs["C"] == 100.
