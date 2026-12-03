"""Observe cache reuse without replacing the construction method under test."""
from contextlib import contextmanager
import sys

from dwd.gen_kern_dwd import KernGDWD


@contextmanager
def assert_no_training_kernel_calls():
    code = KernGDWD._compute_training_kernel.__code__
    calls = []

    def observe(frame, event, arg):
        if event == 'call' and frame.f_code is code:
            calls.append(event)

    previous = sys.getprofile()
    try:
        sys.setprofile(observe)
        yield
    finally:
        sys.setprofile(previous)
    assert not calls, 'The prepared training kernel was reconstructed.'
