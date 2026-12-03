"""The caller-owned reporting limit is nested and confined to the current context."""
from concurrent.futures import CancelledError
from contextvars import Context
import os
from unittest.mock import Mock

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from dwd import _compiled_scores, _kernel_scores, _wide_scores
from dwd.reporting import serial_reporting


def test_reporting_scope_restores_nested_context_on_cancellation():
    active = _wide_scores._SERIAL_REPORTING.get
    assert not active()
    with serial_reporting():
        assert active()
        assert not Context().run(active)
        with pytest.raises(CancelledError):
            with serial_reporting():
                raise CancelledError('base fit cancelled')
        assert active()
    assert not active()


@pytest.mark.skipif(os.environ.get('DWD_TEST_NATIVE_WIDE_SCORES') != '1',
                    reason='Requires a qualified native wide-scoring environment')
def test_reporting_scope_respects_geometry_and_restores_discovery(monkeypatch):
    matrix = np.full((256, 2731), 0.5)
    alpha = np.full(matrix.shape[1], 0.5)
    splits = _kernel_scores._split_operand(alpha)
    result = np.empty(len(matrix))
    lookup = Mock(return_value=2)
    monkeypatch.setattr(_wide_scores, '_band_worker_count', lookup)

    def plan(count):
        return _wide_scores.pair_worker_plan(
            _compiled_scores._WIDE_SCORER, _kernel_scores, matrix, alpha,
            range(count), result, splits)

    # Warm the normal platform validation used by the public facade.
    assert _compiled_scores._supported(reporting=True)
    with threadpool_limits(1), serial_reporting():
        assert plan(256) == 1
        assert plan(255) == 0
        lookup.assert_not_called()
    assert plan(256) == 2
    lookup.assert_called_once_with(32, 256, 2731)
