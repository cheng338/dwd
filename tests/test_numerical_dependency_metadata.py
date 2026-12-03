"""Public fits tolerate missing implementation metadata on working NumPy operations."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest


def fit_summary(kernel):
    from dwd.gen_kern_dwd import KernGDWD

    X = np.array([[-2.], [-1.], [1.], [2.]])
    y = [-1, -1, 1, 1]
    model = KernGDWD(kernel=kernel, lambd=.1, stopping='fixed', max_iter=5,
                     initialization='zero').fit(X, y)
    return [model.predict(X).tolist(), model.decision_function(X).tolist(),
            model.n_iter_, model.converged_]


def without_metadata(case):
    if case == 'dispatcher':
        del np.iscomplexobj.__wrapped__
        assert not np.iscomplexobj([1., 2.])
        summary = fit_summary('linear')
        from dwd import _feature_report_optimization as reporting
        assert not reporting._standard_input_bindings()
    else:
        owner = sys.modules['numpy._core._ufunc_config']
        del owner.__file__
        with np.errstate(under='ignore'):
            assert np.geterr()['under'] == 'ignore'
        summary = fit_summary('rbf')
        from dwd import _ordinary_residual_bounds as residual
        assert residual._scale_dots_unobserved is None
    return summary


@pytest.mark.parametrize('case,kernel', [('dispatcher', 'linear'), ('errstate', 'rbf')])
def test_public_fit_without_private_numpy_metadata(case, kernel):
    import dwd

    if case == 'dispatcher' and '__wrapped__' not in getattr(np.iscomplexobj, '__dict__', {}):
        pytest.skip('NumPy does not expose this dispatcher metadata')
    if case == 'errstate' and not hasattr(sys.modules.get('numpy._core._ufunc_config'), '__file__'):
        pytest.skip('NumPy does not expose this errstate layout')
    root = str(Path(dwd.__file__).resolve().parents[1])
    script = ("import json, runpy, sys\nsys.path.insert(0, sys.argv[1])\n"
              "print(json.dumps(runpy.run_path(sys.argv[2])['without_metadata'](sys.argv[3])))")
    proc = subprocess.run([sys.executable, '-IB', '-c', script, root, __file__, case],
                          capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    labels, scores, updates, converged = json.loads(proc.stdout)
    expected_labels, expected_scores, expected_updates, expected_converged = fit_summary(kernel)
    assert labels == expected_labels == [-1, -1, 1, 1]
    np.testing.assert_allclose(scores, expected_scores, rtol=1.e-13, atol=1.e-14)
    assert (updates, converged) == (expected_updates, expected_converged)
