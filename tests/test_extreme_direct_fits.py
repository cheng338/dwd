"""Direct binary DWD fits and solvers preserve extreme finite class IDs."""
import warnings

import numpy as np
import pytest
from scipy.sparse import csr_matrix
from sklearn.exceptions import NotFittedError

from dwd.gen_dwd import GenDWD, solve_gen_dwd
from dwd.kern_md import KernMD, kern_md


X = np.array([[-3.], [-2.], [-1.5], [-1.], [-.75], [-.5], [1.], [2.]])
CODES = np.array([0] * 6 + [1] * 2)


@pytest.mark.parametrize("estimator,storage", [
    (GenDWD, np.asarray), (GenDWD, csr_matrix), (KernMD, np.asarray),
])
@pytest.mark.parametrize("dtype,adjacent", [(np.float64, False), (np.float32, True)])
@pytest.mark.parametrize("policy", ["raise", "warn"])
def test_direct_fits_preserve_extreme_class_membership(estimator, storage, dtype, adjacent, policy):
    largest = dtype(np.finfo(dtype).max)
    lower = np.nextafter(largest, dtype(0)) if adjacent else -largest
    classes = np.array([lower, largest], dtype=dtype)
    rows = storage(X)
    with warnings.catch_warnings(), np.errstate(all=policy):
        warnings.simplefilter("error", RuntimeWarning)
        ordinary = estimator().fit(rows, CODES)
        fitted = estimator().fit(rows, classes[CODES])
        np.testing.assert_array_equal(fitted.classes_, classes)
        assert fitted.classes_.dtype == classes.dtype
        np.testing.assert_array_equal(fitted.decision_function(rows), ordinary.decision_function(rows))
        predictions = fitted.predict(rows)
        np.testing.assert_array_equal(predictions, classes[ordinary.predict(rows)])
        assert predictions.dtype == classes.dtype
        assert fitted.score(rows, classes[CODES]) == ordinary.score(rows, CODES)
        assert np.geterr()["invalid"] == policy


@pytest.mark.parametrize("storage", [np.asarray, csr_matrix])
def test_standalone_solvers_depend_on_class_membership(storage):
    maximum = np.finfo(float).max
    y = np.where(CODES, maximum, -maximum)
    with np.errstate(all="raise"):
        reference = solve_gen_dwd(storage(X), CODES, lambd=1.)
        actual = solve_gen_dwd(storage(X), y, lambd=1.)
        for result, expected in zip(actual, reference, strict=True):
            np.testing.assert_array_equal(result, expected)
        gram = X @ X.T
        for result, expected in zip(kern_md(gram, y), kern_md(gram, CODES), strict=True):
            np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("estimator", [GenDWD, KernMD])
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_nonfinite_refit_clears_direct_estimator(estimator, bad):
    maximum = np.finfo(float).max
    y = np.where(CODES, maximum, -maximum)
    with np.errstate(all="raise"):
        model = estimator().fit(X, y)
        y[-1] = bad
        with pytest.raises(ValueError, match="NaN|infinity"):
            model.fit(X, y)
        with pytest.raises(NotFittedError):
            model.predict(X)
