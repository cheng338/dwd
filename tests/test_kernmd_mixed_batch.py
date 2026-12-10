"""A query's extreme coordinates should not force exact scoring of its neighbors."""
import numpy as np
import pytest
from scipy.sparse import csr_matrix

from dwd._linear_exact import Plane
from dwd.kern_md import KernMD


@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("magnitude", [2.0**60, 2.0**500])
def test_large_companion_refines_only_ambiguous_rows(monkeypatch, sparse, magnitude):
    model = KernMD().fit([[0., 1.], [1., 0.]], [0, 1])
    query = np.tile([4., 1.], (32, 1))
    query[3] = [0., 0.]  # Empty CSR row also needs its exact tie.
    query[17] = [magnitude, magnitude]
    query[24] = [0., 2.]
    expected = np.full(32, 3.)
    expected[[3, 17, 24]] = [0., 0., -2.]
    exact_calls = []
    score = Plane.score

    def record(self, row, columns=None):
        exact_calls.append(len(row))
        return score(self, row, columns)

    monkeypatch.setattr(Plane, "score", record)
    rows = csr_matrix(query) if sparse else query
    np.testing.assert_array_equal(model.decision_function(rows), expected)
    assert len(exact_calls) == 2


@pytest.mark.parametrize("dtype,large", [(np.int64, -(2**60)), (np.uint64, 2**60)])
def test_large_dense_integer_keeps_ordinary_rows_on_float_path(monkeypatch, dtype, large):
    model = KernMD().fit([[0., 1.], [1., 0.]], [0, 1])
    query = np.tile(np.array([1, 4], dtype=dtype), (32, 1))
    query[13] = [large + 1, large]
    expected = np.full(32, -3.)
    expected[13] = 1.
    exact_calls = []
    score = Plane.score

    def record(self, row, columns=None):
        exact_calls.append(len(row))
        return score(self, row, columns)

    monkeypatch.setattr(Plane, "score", record)
    np.testing.assert_array_equal(model.decision_function(query), expected)
    assert len(exact_calls) == 1
