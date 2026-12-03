"""Controls for DWD numerical reporting."""
from contextlib import contextmanager

from ._wide_scores import _SERIAL_REPORTING


@contextmanager
def serial_reporting():
    """Use one worker for paired reporting in the calling context.

    Applies to eligible dense score matrices with 2,731 to 4,096 columns.
    The number of selected rows must be between 256 and the column count,
    inclusive. Enter the scope in each worker that owns the reporting budget
    and has established its native one-thread limit.
    """
    token = _SERIAL_REPORTING.set(True)
    try:
        yield
    finally:
        _SERIAL_REPORTING.reset(token)
