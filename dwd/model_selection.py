"""Explicit search helpers for DWD estimators.

fit_shared_fold_search shares private, immutable fold snapshots between
eligible serial KernMD candidates. KernMD.fit and sklearn search algorithms
remain unchanged.
"""

import builtins
from array import array as BufferArray
from collections import OrderedDict, UserList, deque, namedtuple
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from copy import deepcopy
from copyreg import __newobj_ex__, dispatch_table as registered_reducers
from datetime import date, datetime, time, timedelta, timezone, tzinfo
from decimal import Decimal
from dis import Bytecode, get_instructions, hasname
from fractions import Fraction
from functools import lru_cache, partial, update_wrapper
from hashlib import sha256
from inspect import CO_VARARGS, CO_VARKEYWORDS, currentframe, getattr_static, isdatadescriptor
from io import BytesIO
from itertools import zip_longest
from marshal import dumps as marshal_dumps
from mmap import mmap
from numbers import Integral
from os import environ, urandom
from pickle import HIGHEST_PROTOCOL, Pickler, PicklingError, Unpickler, UnpicklingError, dumps, loads
from sys import implementation, modules, version_info
from threading import Lock
from types import (CellType, CodeType, FunctionType, GetSetDescriptorType, MemberDescriptorType, MethodType,
                   ModuleType, SimpleNamespace)
from uuid import UUID, SafeUUID
from weakref import WeakValueDictionary, ref
from zoneinfo import ZoneInfo

import joblib
import numpy as np
from joblib import Parallel
from numpy.ma.mrecords import MaskedRecords
from sklearn import get_config, model_selection
from sklearn.base import BaseEstimator, MetaEstimatorMixin
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GridSearchCV, ParameterGrid
from sklearn.utils import Bunch

from ._fit_state import fit_with_cleanup
from ._kernel_workers import _process_fallback, joblib_definition, safe_backend_lookup
from ._label_array import (_StoredText, _UnsupportedNumpyText, _needs_outer_pickle,
                           _reduce_numpy_text, _stored_value, _supports_numpy_text_class)
# Existing pickles reference this module-level state restoration function.
from ._label_array import _restore_fold_scalar_state as _restore_fold_scalar_state
from ._sparse_search import _check_sparse_search_target, _exact_fold_sparse_values
from ._validation import _PLAIN_INTEGER_TYPES, _indexed_sequence_kind, check_real_X_y
from .kern_md import KernMD, kern_md


__all__ = ['fit_shared_fold_search', 'process_fold_calls']
_MISSING = object()
_UNVERIFIED_EXECUTOR = object()
_CONTEXTMANAGER_CODE = contextmanager(lambda: None).__code__
# Only a recognized native temporary reconstruction uses the copy-on-write optimization.
_JOBLIB_TEMP_LOADER = getattr(getattr(joblib, 'numpy_pickle', None), 'load_temporary_memmap', None)
_JOBLIB_MAP_OPENER = getattr(getattr(joblib, '_memmapping_reducer', None), '_strided_from_memmap', None)
# These classes qualify a specific joblib worker protocol. Serial search
# and ordinary GridSearchCV inputs also work with an unfamiliar joblib.
_joblib_parallel = modules.get('joblib.parallel')


def _joblib_backend_type(name):
    cls = getattr(_joblib_parallel, name, None)
    return cls if isinstance(cls, type) else ()


LokyBackend = _joblib_backend_type('LokyBackend')
MultiprocessingBackend = _joblib_backend_type('MultiprocessingBackend')
BatchedCalls = getattr(_joblib_parallel, 'BatchedCalls', None)


# joblib 1.6.0 Parallel.dispatch_one_batch on CPython 3.11 through 3.15.
# Each pair covers the released class method and the same definition compiled
# at module scope. Regenerate with sha256(marshal_dumps(_fold_code_data(code), 2)).
_BATCH_SENDERS = frozenset((
    'ba42d97a5ea0e4e16d0b25b0f8f91a03e88970db8274b11fbad45cc84d818e19',
    '68306787445712e88a58398c6eb30e4c9cad945935d2d0659f40eaec44bc1e9c',
    'd68b89c05a6e8ebef87732eac78356a3fc59e7e36dac2cab867638c2ee4e693d',
    'd7a6379a8222c3144bb48c8c9d15a0e6e8eb33c4d4c929610dccf59700f350ad',
    '153380b2605a223737480a097f4c8b29b394e147ed28995ae3db87237ae24514',
    '4e2622ee932025ffac4e90fa1b8b2115325298f0c70b730d52d51983256310ba',
    'e67354a9f3de9f46a33d0b6d86648ecd9db4e2f8d6e6087e7b642f474eb9b85a',
    'f23c902abd21f85ff0466c248a22dbfe5d5e0a4f72fb438c705cc9018c47e978',
    '071efd9d2228bc174b4c357e1b67048fe02b8191f193f46cfe43417fe7c1057a',
    'cf55cae085d4ca4a65972f981ef11f434b86f89052b24df955a526267f938db3',
))
_LAST_BATCH_SENDER = None


def _calls_declared_batch(code):
    # Admit simple positional/keyword additions to the released call. A
    # retained reference to the previous method is not a batch submission.
    ops = tuple(get_instructions(code))
    uses = [i for i, op in enumerate(ops) if op.argval == '_dispatch']
    if len(uses) != 1:
        return False
    i, = uses
    if (i == 0 or ops[i - 1].opname not in ('LOAD_FAST', 'LOAD_FAST_BORROW')
            or ops[i - 1].arg != 0 or not (ops[i].opname == 'LOAD_METHOD'
                                            or ops[i].opname == 'LOAD_ATTR' and ops[i].arg & 1)):
        return False
    i += 1
    has_batch = False
    while i < len(ops) and ops[i].opname in ('LOAD_FAST', 'LOAD_FAST_BORROW', 'LOAD_CONST', 'LOAD_COMMON_CONSTANT',
                                            'LOAD_SMALL_INT', 'KW_NAMES', 'PRECALL'):
        has_batch |= ops[i].opname in ('LOAD_FAST', 'LOAD_FAST_BORROW') and ops[i].argval == 'tasks'
        i += 1
    return has_batch and i + 1 < len(ops) and ops[i].opname in ('CALL', 'CALL_KW') and ops[i + 1].opname == 'POP_TOP'


def _batch_method(sender):
    global _LAST_BATCH_SENDER
    code = sender.__code__
    if (not code.co_names or type(_joblib_parallel) is not ModuleType
            or sender.__globals__ is not vars(_joblib_parallel) or sender.__closure__ is not None
            or sender.__builtins__ is not vars(builtins)):
        return None
    cached = _LAST_BATCH_SENDER
    if cached is not None and cached[0] is code:
        return cached[1]
    try:
        name = code.co_names[-1]
        if name == '_dispatch':
            known = _calls_declared_batch(code)
        else:
            # The final name in this exact driver is the actual recipient.
            # Qualify its whole body allowing only that lookup to be renamed.
            original = code.replace(co_names=(*code.co_names[:-1], '_dispatch'))
            known = sha256(marshal_dumps(_fold_code_data(original), 2)).hexdigest() in _BATCH_SENDERS
    except (ValueError, RuntimeError, PermissionError):
        known = False
    name = code.co_names[-1] if known else None
    _LAST_BATCH_SENDER = code, name
    return name


def _joblib_dispatch_protocol(executor_type):
    """Identify the submission method, its batch parameter and optional arguments."""
    if not isinstance(executor_type, type) or not issubclass(executor_type, Parallel):
        return None
    dispatch_one_batch = getattr_static(executor_type, 'dispatch_one_batch', None)
    if type(dispatch_one_batch) is not FunctionType:
        return None
    name = _batch_method(dispatch_one_batch)
    dispatch = getattr_static(executor_type, name, None) if name is not None else None
    if type(dispatch) is not FunctionType:
        return None
    code = dispatch.__code__
    if code.co_argcount < 2 or code.co_flags & (CO_VARARGS | CO_VARKEYWORDS):
        return None
    if code.co_argcount - len(dispatch.__defaults__ or ()) > 2:
        return None
    options = code.co_varnames[2:code.co_argcount + code.co_kwonlyargcount]
    keywords = options[code.co_argcount - 2:]
    defaults = dispatch.__kwdefaults__
    if keywords and (type(defaults) is not dict or any(name not in defaults for name in keywords)):
        return None
    return name, code.co_varnames[1], options


def _entered_shared_executor(parallel):
    # Both stock backends run the whole managed call in this address space,
    # including a threading executor with more than one effective worker.
    sklearn_parallel = modules.get('sklearn.utils.parallel')
    if type(parallel) is not Parallel and not (
            type(sklearn_parallel) is ModuleType and type(parallel) is vars(sklearn_parallel).get('Parallel')
            and type(parallel).__module__ == sklearn_parallel.__name__ and isinstance(parallel, Parallel)):
        return False
    backend = getattr_static(parallel, '_backend', None)
    return (getattr_static(parallel, '_managed_backend', None) is True
            and type(backend) in (_joblib_backend_type('SequentialBackend'), _joblib_backend_type('ThreadingBackend'))
            and getattr_static(backend, 'supports_sharedmem', None) is True)


def _joblib_fold_protocol_available(backend):
    """Check the selected worker transport, both before fit and after executor setup."""
    if _joblib_dispatch_protocol(Parallel) is None:
        return False
    if backend is _MISSING:
        get_backend = getattr(_joblib_parallel, 'get_active_backend', None)
        owner = modules.get(GridSearchCV.__module__)
        executor = getattr(owner, 'Parallel', None)
        if not callable(get_backend) or (isinstance(executor, type) and _joblib_dispatch_protocol(executor) is None):
            return False
        backend = get_backend()[0]
    # External backends can delegate to either transport.
    loky_only = isinstance(backend, LokyBackend)
    multiprocessing_only = isinstance(backend, MultiprocessingBackend)
    reduction = modules.get('joblib.externals.loky.backend.reduction')
    if not multiprocessing_only and not (
            isinstance(LokyBackend, type) and getattr(_joblib_parallel, 'LokyBackend', None) is LokyBackend
            and callable(getattr_static(LokyBackend, 'submit', None))
            and isinstance(getattr(modules.get('joblib.executor'), 'MemmappingExecutor', None), type)
            and isinstance(getattr(modules.get('joblib.externals.loky.process_executor'),
                                   '_SafeQueue', None), type)
            and isinstance(getattr(reduction, '_dispatch_table', None), Mapping)
            and callable(getattr(reduction, 'get_loky_pickler', None))
            and callable(getattr(reduction, 'get_loky_pickler_name', None))):
        return False
    if not loky_only and not (
            isinstance(MultiprocessingBackend, type)
            and getattr(_joblib_parallel, 'MultiprocessingBackend', None) is MultiprocessingBackend
            and callable(getattr_static(MultiprocessingBackend, 'submit', None))
            and isinstance(getattr(modules.get('joblib._utils'), '_TracebackCapturingWrapper', None), type)
            and all(isinstance(getattr(modules.get('joblib.pool'), name, None), type)
                    for name in ('CustomizablePicklingQueue', 'MemmappingPool', 'CustomizablePickler'))):
        return False
    return (isinstance(getattr(modules.get('joblib._memmapping_reducer'), 'ArrayMemmapForwardReducer', None), type)
            and modules.get('joblib.parallel') is _joblib_parallel
            and isinstance(BatchedCalls, type)
            and getattr(_joblib_parallel, 'BatchedCalls', None) is BatchedCalls)


def _kernel_supported(kernel, kwargs):
    if type(kernel) is not str or kernel not in ('linear', 'rbf'):
        return False
    if kwargs is None:
        return True
    if type(kwargs) is not dict:
        return False
    if not kwargs:
        return True
    if kernel != 'rbf' or set(kwargs) != {'gamma'} or type(kwargs['gamma']) not in (int, float):
        return False
    try:
        return bool(np.isfinite(float(kwargs['gamma'])) and kwargs['gamma'] > 0)
    except (OverflowError, TypeError, ValueError):
        return False


@lru_cache(maxsize=4)
def _callback_references(routed, *, checked_depth=False):
    # Qualify the native context constructor and the events a candidate job
    # can dispatch. These bodies are adapted from scikit-learn (BSD-3-Clause,
    # LICENSE.txt) and compiled on the running interpreter. Only a matching
    # native propagation body can use the variant that checks depth reads.
    if routed:
        site = '''        lambda: (self, X, y, routed_params)
        root_callback_ctx = self.initialize(max_subtasks=1 + (self.refit is not False))
        X, y = indexable(X, y)
        params = _check_method_params(X, params=params)
        routed_params = self._get_routed_params_for_fit(params)
        return root_callback_ctx.call_on_fit_task_begin()'''
        routing = '''        new_ctx._callbacks_routing = (
            get_routing_for_object(new_ctx._callbacks)
            if new_ctx._callbacks and _routing_enabled() else None
        )
'''
        metadata = '''        if not metadata:
            metadata = {{}}
        elif _routing_enabled():
            metadata = self._route_metadata(metadata, "{hook}")
        else:
            metadata = self._get_manual_routing_params(metadata, "{hook}")
'''
        automatic = 'AutoPropagatedCallbackMixin'
        setter = '_set_callbacks(%s)'
        warning = '''            sub_estimator_name = sub_estimator.__class__.__name__
            warning_message = (
                f"The auto-propagated callbacks attached to {self.estimator_name} will "
                f"not be propagated to {sub_estimator_name} because the latter does "
                "not support callbacks."
            )
            root_context = get_context_path(self)[0]
            key = (self.estimator_name, sub_estimator_name)
            if key not in root_context._subestimator_support_warnings:
                warnings.warn(warning_message)
                root_context._subestimator_support_warnings.add(key)'''
    else:
        site = '''        lambda: self
        return self.initialize(max_subtasks=1 + (self.refit is not False)).call_on_fit_task_begin()'''
        routing = ''
        metadata = ''
        automatic = 'AutoPropagatedCallback'
        setter = 'set_callbacks(*%s)'
        warning = '''            warnings.warn(
                f"The estimator {sub_estimator.__class__.__name__} does not support "
                f"callbacks. The callbacks attached to {self.estimator_name} will not "
                f"be propagated to this estimator."
            )'''
    source = """
import uuid
import warnings
from datetime import datetime, timezone
from sklearn.callback import CallbackContext

class Readers:
    def site(self, X, y, params):
%(site)s

    def initialize(self, task_name, task_id, max_subtasks, sequential_subtasks):
        'Reference.'
        self._callback_fit_ctx = CallbackContext._from_estimator(
            estimator=self,
            task_name=task_name,
            task_id=task_id,
            max_subtasks=max_subtasks,
            sequential_subtasks=sequential_subtasks,
        )
        self._skl_callbacks_to_teardown = []
        for callback in getattr(self, '_skl_callbacks', []):
            if not (
                isinstance(callback, %(automatic)s)
                and hasattr(self, '_parent_callback_ctx')
            ):
                self._skl_callbacks_to_teardown.append(callback)
                callback.setup(estimator=self, context=self._callback_fit_ctx)
        return self._callback_fit_ctx

    def create(cls, estimator, task_name, task_id, max_subtasks, sequential_subtasks):
        'Reference.'
        new_ctx = cls.__new__(cls)
        new_ctx._callbacks = getattr(estimator, '_skl_callbacks', [])
%(routing)s        new_ctx.estimator_name = estimator.__class__.__name__
        new_ctx.task_name = task_name
        new_ctx.task_id = task_id
        new_ctx.max_subtasks = max_subtasks
        new_ctx.sequential_subtasks = sequential_subtasks
        new_ctx.parent = None
        new_ctx.root_uuid = uuid.uuid4()
        new_ctx.init_time = datetime.now(timezone.utc)
        new_ctx.%(children)s
        new_ctx.source_estimator_name = None
        new_ctx.source_task_name = None
%(warnings)s
        if hasattr(estimator, '_parent_callback_ctx'):
            parent_ctx = estimator._parent_callback_ctx
            new_ctx._merge_with(parent_ctx)
            new_ctx._propagation_depth = parent_ctx._propagation_depth + 1
        else:
            new_ctx._propagation_depth = 0
        return new_ctx

    def begin(self, *, estimator, X=None, y=None, metadata=None, reconstruction_attributes=None):
        'Reference.'
%(begin)s        self._call_hooks(
            estimator,
            hook_name="on_fit_task_begin",
            X=X,
            y=y,
            metadata=metadata,
            reconstruction_attributes=reconstruction_attributes,
        )
        return self

    def end(self, *, estimator, X=None, y=None, metadata=None, reconstruction_attributes=None):
        'Reference.'
%(end)s        return self._call_hooks(
            estimator,
            hook_name="on_fit_task_end",
            X=X,
            y=y,
            metadata=metadata,
            reconstruction_attributes=reconstruction_attributes,
        )

    def propagate(self, sub_estimator):
        'Reference.'
        bad_callbacks = [
            callback.__class__.__name__
            for callback in getattr(sub_estimator, "_skl_callbacks", [])
            if %(probe)s(callback, %(automatic)s)
        ]
        if bad_callbacks:
            raise TypeError(
                f"The sub-estimator ({sub_estimator.__class__.__name__}) of a"
                f" meta-estimator ({self.estimator_name}) can't have"
                f" auto-propagated callbacks ({bad_callbacks})."
                " Register them directly on the meta-estimator."
            )

        sub_estimator._parent_callback_ctx = self

        callbacks_to_propagate = [
            callback
            for callback in self._callbacks
            if %(probe)s(callback, %(automatic)s)
            and (
                %(depth)s is None
                or self._propagation_depth < %(limit)s
            )
        ]
        if callbacks_to_propagate and not hasattr(sub_estimator, "set_callbacks"):
%(warning)s
            callbacks_to_propagate = []

        if callbacks_to_propagate:
            self._propagated_callbacks = callbacks_to_propagate
            curr_callbacks = getattr(sub_estimator, "_skl_callbacks", [])
            sub_estimator.%(attach)s

        try:
            yield
        finally:
            if callbacks_to_propagate:
                kept_callbacks = [
                    cb
                    for cb in sub_estimator._skl_callbacks
                    if cb not in callbacks_to_propagate
                ]
                sub_estimator.%(restore)s
            del sub_estimator._parent_callback_ctx
""" % dict(begin=metadata.format(hook='on_fit_task_begin'), end=metadata.format(hook='on_fit_task_end'),
           site=site, routing=routing, children='_children_ids = tuple()' if routed else '_children_map = {}',
           warnings='        new_ctx._subestimator_support_warnings = set()' if routed else '',
           automatic=automatic, warning=warning.replace('warnings.warn(', '_dwd_warn(') if checked_depth else warning,
           attach=setter % '(curr_callbacks + callbacks_to_propagate)',
           restore=setter % 'kept_callbacks', probe='_dwd_probe' if checked_depth else 'isinstance',
           depth='_dwd_depth(callback)' if checked_depth else 'callback.max_propagation_depth',
           limit='_dwd_depth(callback, compare=True)' if checked_depth else 'callback.max_propagation_depth')
    module = compile(source, '<sklearn callback readers>', 'exec', dont_inherit=True)
    readers = next(item for item in module.co_consts if type(item) is CodeType)
    return tuple(item for item in readers.co_consts if type(item) is CodeType)


@lru_cache(maxsize=4)
def _search_callback_initializer(fit):
    # Bind the method the fit body actually calls to create its root context.
    # An unrelated old method can still be present after an upstream rename.
    # Since 1.10 fit stores the root context across input and metadata
    # preparation. Match the whole interval, including which local is read.
    ops = list(get_instructions(fit))
    end = next((i for i, op in enumerate(ops) if op.argval == 'call_on_fit_task_begin'), -1)
    if end < 1:
        return None
    routed = ops[end - 1].argval == 'root_callback_ctx'
    site = _callback_references(routed)[0]
    pattern = list(get_instructions(site))
    start = next(i for i, op in enumerate(pattern) if op.argval == 'initialize') - 1
    stop = next(i for i, op in enumerate(pattern) if op.argval == 'call_on_fit_task_begin')
    pattern = pattern[start:stop + 1]
    window = ops[end + 1 - len(pattern):end + 1]
    if len(window) == len(pattern) and all(
            a.opname == b.opname and (b.argval == 'initialize' or a.argval == b.argval)
            for a, b in zip(window, pattern)):
        return window[1].argval, routed
    return None


@lru_cache(maxsize=8)
def _callback_storage_fields(start, *codes, routed=False):
    pending = list(zip(codes, _callback_references(routed)[start:start + len(codes)], strict=True))
    fields = {}
    while pending:
        code, known = pending.pop()
        if (code.co_code != known.co_code or not _callback_cleanup_matches(code, known)
                or code.co_argcount != known.co_argcount or code.co_flags != known.co_flags
                or code.co_freevars != known.co_freevars or code.co_cellvars != known.co_cellvars
                or code.co_kwonlyargcount != known.co_kwonlyargcount or code.co_posonlyargcount or code.co_varnames != known.co_varnames
                or len(code.co_names) != len(known.co_names) or len(code.co_consts) != len(known.co_consts)):
            return None
        for expected, actual in zip(known.co_names + known.co_consts, code.co_names + code.co_consts):
            if type(expected) is CodeType:
                if type(actual) is not CodeType:
                    return None
                pending.append((actual, expected))
                continue
            if type(expected) is not type(actual):
                return None
            if expected in ('_skl_callbacks', '_parent_callback_ctx'):
                if fields.setdefault(expected, actual) != actual:
                    return None
            elif expected != 'Reference.' and actual != expected:
                return None
    return fields['_skl_callbacks'], fields['_parent_callback_ctx']


def _callback_cleanup_matches(code, known):
    if code.co_exceptiontable == known.co_exceptiontable:
        return True
    # On CPython 3.15 the installed sklearn bytecode can omit coverage for
    # NOT_TAKEN and the jumps around a comprehension's boolean filter.
    # Reproduce that whole encoding from the reference, preserving every
    # handler target, stack depth and all other protected instructions.
    from ._named_dispatch import encode_cleanup_table
    ops = list(get_instructions(known))
    gaps = []
    for i, op in enumerate(ops):
        if op.opname == 'NOT_TAKEN':
            start, end = op.offset, op.offset + 2
            if (i > 0 and i + 2 < len(ops) and ops[i-1].opname == 'POP_JUMP_IF_TRUE'
                    and ops[i+1].opname == 'JUMP_BACKWARD' and ops[i-1].argval == ops[i+2].offset):
                start, end = ops[i-1].offset, ops[i+2].offset
            gaps.append((start, end))
    entries = list(Bytecode(known).exception_entries)
    if not gaps or encode_cleanup_table(entries) != known.co_exceptiontable:
        return False
    result = []
    for entry in entries:
        begin = entry.start
        for start, end in gaps:
            if end <= begin or start >= entry.end:
                continue
            if begin < start:
                result.append(entry._replace(start=begin, end=start))
            begin = end
        if begin < entry.end:
            result.append(entry._replace(start=begin))
    return encode_cleanup_table(result) == code.co_exceptiontable


def _callback_event_fields(context_type, *, threaded=False, routed=False):
    begin = getattr_static(context_type, 'call_on_fit_task_begin', None)
    end = getattr_static(context_type, 'call_on_fit_task_end', None)
    propagate = getattr_static(context_type, 'propagate_callback_context', None)
    if (type(begin) is not FunctionType or type(end) is not FunctionType
            or type(propagate) is not FunctionType or propagate.__code__ is not _CONTEXTMANAGER_CODE
            or not propagate.__closure__ or len(propagate.__closure__) != 1):
        return None
    # Use the generator actually captured by contextlib. Its public metadata
    # can still point to an old method after a wrapper replacement.
    try:
        generator = propagate.__closure__[0].cell_contents
    except ValueError:
        return None
    if type(generator) is not FunctionType:
        return None
    functions = (begin, end, generator)
    # Threaded fits can use either stock protocol. For serial sharing the
    # fold contract specifies which event bodies must be present.
    if threaded:
        routed = '_set_callbacks' in generator.__code__.co_names
    if routed:
        owner = modules.get('sklearn.callback._callback_context')
        if (type(owner) is not ModuleType or context_type is not vars(owner).get('CallbackContext')
                or any(fn.__globals__ is not vars(owner) for fn in functions)):
            return None
    for fn in functions:
        if any(fn.__globals__.get(key, fn.__builtins__.get(key)) is not vars(builtins)[key]
               for key in ('getattr', 'hasattr', 'list')):
            return None
    return _callback_storage_fields(3, *(fn.__code__ for fn in functions), routed=routed)


def _search_has_callbacks(search, stock_fit, evaluator):
    # The floor fit has no callback phase. An unfamiliar callback-capable
    # implementation must keep the public estimator and arguments intact.
    if (evaluator[1].co_argcount == 3 and getattr_static(GridSearchCV, 'set_callbacks', _MISSING) is _MISSING
            and 'call_on_fit_task_begin' not in stock_fit.__code__.co_names):
        return False
    site = _search_callback_initializer(stock_fit.__code__)
    if site is None:
        return True
    name, routed = site
    initializer = getattr_static(search, name, None)
    if type(initializer) is not FunctionType or getattr_static(type(search), name, None) is not initializer:
        return True
    context_type = initializer.__globals__.get('CallbackContext')
    public = modules.get('sklearn.callback')
    if (type(public) is not ModuleType or type(context_type) is not type
            or vars(public).get('CallbackContext') is not context_type):
        return True
    creator = getattr_static(context_type, '_from_estimator', None)
    if type(creator) is not classmethod or type(creator.__func__) is not FunctionType:
        return True
    functions = (initializer, creator.__func__)
    for fn in functions:
        if any(fn.__globals__.get(key, fn.__builtins__.get(key)) is not vars(builtins)[key]
               for key in ('getattr', 'hasattr')):
            return True
    fields = _callback_storage_fields(1, *(fn.__code__ for fn in functions), routed=routed)
    if fields is None:
        return True
    registered, parent = fields
    estimator = getattr_static(search, 'estimator', _MISSING)
    for obj in (search, estimator) if type(estimator) is KernMD else (search,):
        if (getattr_static(type(obj), '__getattribute__') is not object.__getattribute__
                or getattr_static(type(obj), '__getattr__', _MISSING) is not _MISSING
                or getattr_static(obj, parent, _MISSING) is not _MISSING):
            return True
        callbacks = getattr_static(obj, registered, _MISSING)
        if callbacks is not _MISSING and (type(callbacks) is not list or len(callbacks)):
            return True
    return False


def _eligibility(search, X, y, fit_params, has_callbacks):
    if (type(search) is not GridSearchCV
            or getattr_static(GridSearchCV, '__getattribute__') is not object.__getattribute__
            or getattr_static(search, 'fit', _MISSING) is not getattr_static(GridSearchCV, 'fit')
            or type(search.estimator) is not KernMD):
        return 'search_or_estimator_type'
    jobs = getattr_static(search, 'n_jobs', _MISSING)
    if (type(jobs) is not int or jobs != 1
            or not (search.scoring is None or type(search.scoring) is str
                    and search.scoring == 'accuracy')
            or type(search.refit) is not bool):
        return 'search_options'
    if (fit_params or get_config().get('enable_metadata_routing', False)
            or get_config().get('array_api_dispatch', False)
            or has_callbacks):
        return 'callbacks_or_metadata'
    # Keep unsupported array-like validation on the ordinary sklearn path.
    if (type(X) is not np.ndarray or X.ndim != 2 or X.dtype != np.dtype('float64')
            or not all(X.shape) or not np.isfinite(X).all()
            or type(y) is not np.ndarray or y.ndim != 1 or len(y) != len(X)
            or y.dtype.kind not in 'biuf' or not np.isfinite(y).all()):
        return 'input_scope'
    if type(search.cv) not in (list, tuple) or not search.cv:
        return 'explicit_folds_required'
    for pair in search.cv:
        if type(pair) not in (list, tuple) or len(pair) != 2:
            return 'fold_scope'
        for rows in pair:
            if (type(rows) is not np.ndarray or rows.ndim != 1
                    or rows.dtype.kind not in 'iu' or not rows.size
                    or np.any(rows >= len(X)) or np.any(rows < 0)):
                return 'fold_scope'
    grids = search.param_grid
    if type(grids) is dict:
        grids = [grids]
    if (type(grids) is not list or not grids
            or any(type(grid) is not dict for grid in grids)
            or any(type(key) is not str or type(values) not in (list, tuple)
                   for grid in grids for key, values in grid.items())):
        return 'grid_scope'
    try:
        candidates = list(ParameterGrid(search.param_grid))
    except (TypeError, ValueError):
        return 'grid_scope'
    base = search.estimator.get_params(deep=False)
    if (base['naive_bayes'] is not False
            or not _kernel_supported(base['kernel'], base['kernel_kws'])):
        return 'kernel_or_parameter_scope'
    for candidate in candidates:
        if not set(candidate).issubset({'kernel', 'kernel_kws', 'naive_bayes'}):
            return 'parameter_scope'
        params = dict(base, **candidate)
        if (params['naive_bayes'] is not False
                or not _kernel_supported(params['kernel'], params['kernel_kws'])):
            return 'kernel_or_parameter_scope'
    return None


class _FrozenMatrix:
    """Bytes own the data; every access gets its own ndarray shape metadata."""

    def __init__(self, X):
        self.shape = tuple(X.shape)
        self.dtype = X.dtype
        # tobytes makes an immutable snapshot even for readonly caller aliases.
        self._bytes = X.tobytes(order='C')

    @classmethod
    def _try_contiguous_rows(cls, root, indices):
        """Return one immutable root span, or decline to ordinary row gathering."""
        if (type(root._bytes) is not bytes or len(root.shape) != 2
                or root.dtype != np.dtype('float64')
                or type(indices) is not np.ndarray or indices.ndim != 1
                or indices.dtype != np.dtype(np.intp) or not indices.size):
            return None
        first, last = int(indices[0]), int(indices[-1])
        if first < 0 or last >= root.shape[0] or last - first != len(indices) - 1:
            return None
        # Endpoints alone do not prove order, uniqueness or interior bounds.
        if not np.array_equal(indices, np.arange(first, last + 1, dtype=np.intp)):
            return None
        row_bytes = root.shape[1] * root.dtype.itemsize
        frozen = cls.__new__(cls)
        frozen.shape = (len(indices), root.shape[1])
        frozen.dtype = root.dtype
        frozen._bytes = memoryview(root._bytes)[first * row_bytes:(last + 1) * row_bytes]
        return frozen

    def view(self):
        return np.frombuffer(self._bytes, dtype=self.dtype).reshape(self.shape)

    def as_array(self, dtype, copy):
        array = self.view()
        if dtype is not None and np.dtype(dtype) != array.dtype:
            if copy is False:
                raise ValueError('A dtype conversion requires a copy.')
            return array.astype(dtype)
        return array.copy() if copy else array


class _FoldToken:
    """Unexported, registered capability for one private cached row subset."""

    def __init__(self, store, key, frozen):
        self._store = store
        self._key = key
        self._frozen = frozen
        self.shape = frozen.shape
        self.dtype = frozen.dtype
        self.ndim = 2

    def __len__(self):
        return self.shape[0]

    def __array__(self, dtype=None, copy=None):
        return self._frozen.as_array(dtype, copy)

    def _borrow(self):
        if self._store._tokens.get(self._key) is not self:
            raise ValueError('Unregistered private fold token.')
        return self._frozen.view()


class _FoldDataset:
    """Share full-row gathers and let NumPy evaluate other selectors."""

    def __init__(self, X):
        self._root = _FrozenMatrix(X)
        self.shape = self._root.shape
        self.dtype = self._root.dtype
        self.ndim = 2
        self._tokens = {}
        self._index_calls = 0
        self._cache_hits = 0
        self._borrows = 0

    def __len__(self):
        return self.shape[0]

    def __array__(self, dtype=None, copy=None):
        return self._root.as_array(dtype, copy)

    def __getitem__(self, key):
        rows = key
        if type(key) is tuple and len(key) == 1:
            rows, = key
        elif type(key) is tuple and len(key) == 2:
            rows, columns = key
            if columns is not Ellipsis:
                width = self._root.shape[1]
                # Leave custom slice endpoints to NumPy. Their __index__ can
                # have side effects and must run only once.
                if not (type(columns) is slice and all(
                        v is None or type(v) is int for v in (columns.start, columns.stop, columns.step))
                        and columns.indices(width) == (0, width, 1)):
                    return self._root.view()[key]
        if type(rows) is np.ndarray and rows.ndim == 1 and rows.dtype.kind in 'iu':
            return self._gather_rows(rows)
        return self._root.view()[key]

    def take(self, indices, axis=None, out=None, mode='raise'):
        # ndarray.take requires a safe cast to intp, unlike advanced indexing.
        if (out is None and type(axis) is int and axis in (0, -2) and type(mode) is str and mode == 'raise'
                and type(indices) is np.ndarray and indices.ndim == 1 and indices.dtype.kind in 'iu'
                and np.can_cast(indices.dtype, np.intp, casting='safe')):
            return self._gather_rows(indices)
        return self._root.view().take(indices, axis=axis, out=out, mode=mode)

    def _gather_rows(self, rows):
        # Canonical intp keys retain order and duplicates. No value-based matching.
        indices = rows.astype(np.intp, copy=False)
        cache_key = (len(indices), indices.tobytes())
        self._index_calls += 1
        token = self._tokens.get(cache_key)
        if token is not None:
            self._cache_hits += 1
            return token
        frozen = _FrozenMatrix._try_contiguous_rows(self._root, indices)
        if frozen is None:
            subset = self._root.view()[indices, :]
            frozen = _FrozenMatrix(subset)
        token = _FoldToken(self, cache_key, frozen)
        self._tokens[cache_key] = token
        return token

    def info(self):
        return {
                'index_calls': self._index_calls, 'cache_hits': self._cache_hits,
                'cached_subsets': len(self._tokens), 'borrowed_fits': self._borrows,
                'root_bytes': len(self._root._bytes),
                'cached_bytes': sum(len(t._frozen._bytes) for t in self._tokens.values()),
                'storage_scope': ('Logical root and cached-subset payload bytes during this call; '
                                  'cached subsets may share immutable root storage; '
                                  'not distinct allocations, retained memory or process peak')}


class _SharedFoldKernMD(KernMD):
    """Only trusted fold tokens bypass a copy; public fit still owns storage."""

    @fit_with_cleanup
    def fit(self, X, y):
        if type(X) is not _FoldToken or not _kernel_supported(self.kernel, self.kernel_kws):
            return super().fit(X, y)
        basis = X._borrow()
        checked, y = check_real_X_y(basis, y, dtype='numeric')
        if checked is not basis:
            # Unexpected validator conversion has no private adoption contract.
            return super().fit(checked, y)
        X._store._borrows += 1
        return self._fit_basis(checked, y, kern_md)


def _empty_hooks(self, estimator, hook_name, **kwargs):
    # Only the path for an empty list matters. The loop body is never run.
    result = False
    evaluated_args = {}
    for callback in self._callbacks:
        result |= callback(self, estimator, hook_name, evaluated_args, **kwargs)
    return result


def _empty_indexed_hooks(self, estimator, hook_name, **kwargs):
    result = False
    evaluated_args = {}
    for i, callback in enumerate(self._callbacks):
        result |= callback(self, estimator, hook_name, evaluated_args, **kwargs)
    return result


@lru_cache(maxsize=8)
def _empty_hook_dispatch(code, routed):
    def empty_path(body):
        ops = list(get_instructions(body))
        loop = next((i for i, op in enumerate(ops) if op.opname == 'FOR_ITER'), None)
        if loop is None:
            return None
        target = ops[loop].argval
        end = next((i for i, op in enumerate(ops) if op.offset == target), None)
        if end is None or end <= loop:
            return None
        path = []
        handlers = Bytecode(body).exception_entries
        for i, op in enumerate(ops):
            if loop < i < end:
                continue
            if any(e.start <= op.offset < e.end for e in handlers):
                return None
            if op.opname != 'EXTENDED_ARG':
                path.append((op.opname.replace('LOAD_FAST_BORROW', 'LOAD_FAST'),
                             None if i == loop else op.argval))
            if op.opname == 'RETURN_VALUE':
                return path
        return None

    known = _empty_indexed_hooks.__code__ if routed else _empty_hooks.__code__
    if (code.co_argcount != known.co_argcount or code.co_posonlyargcount or code.co_kwonlyargcount
            or not code.co_flags & CO_VARKEYWORDS or code.co_flags & CO_VARARGS
            or code.co_varnames[:4] != known.co_varnames[:4]):
        return False
    reference = empty_path(known)
    return reference is not None and empty_path(code) == reference


def _fold_code_data(value):
    # Marshal only plain immutable data. In particular, even a nested code
    # object's exception handlers and resolved constant/name tables matter.
    if type(value) is CodeType:
        return (b'code', value.co_argcount, value.co_posonlyargcount, value.co_kwonlyargcount,
                value.co_nlocals, value.co_stacksize, value.co_flags, value.co_code, value.co_exceptiontable,
                value.co_names, value.co_varnames, value.co_freevars, value.co_cellvars,
                _fold_code_data(value.co_consts))
    if type(value) is tuple:
        return b'tuple', tuple(_fold_code_data(item) for item in value)
    if type(value) is slice:
        return b'slice', _fold_code_data((value.start, value.stop, value.step))
    if value is None or type(value) in (str, bytes, int, float, bool):
        return value
    raise ValueError('Unrecognized fold implementation constant')


_FOLD_ARRAY_OPERATIONS = (
    ('get_namespace', 'sklearn.utils._array_api'), ('device', 'sklearn.utils._array_api'),
)
_FOLD_INPUT_OPERATIONS = (
    ('_check_method_params', 'sklearn.utils.validation'), ('_safe_split', 'sklearn.utils.metaestimators'),
    ('_score', 'sklearn.model_selection._validation'), ('_num_samples', 'sklearn.utils.validation'),
)


def _fold_codes(run, fold):
    # These are the direct sklearn consumers of private X, fold subsets or
    # candidate estimators in the admitted fold implementation.
    codes = [run, fold.__code__]
    # 1.10 no longer queries the namespace and device in _fit_and_score.
    # Pin the exact remaining consumers as part of that release's digest.
    operations = _FOLD_INPUT_OPERATIONS
    if vars(modules['sklearn']).get('__version__') != '1.10.0':
        operations = _FOLD_ARRAY_OPERATIONS + operations
    for name, provider in operations:
        operation = fold.__globals__.get(name)
        module = modules.get(provider)
        if (type(module) is not ModuleType or type(operation) is not FunctionType
                or operation is not vars(module).get(name) or operation.__globals__ is not vars(module)
                or operation.__closure__ is not None or operation.__builtins__ is not vars(builtins)):
            return None
        codes.append(operation.__code__)
    return tuple(codes)


def _fold_release_digest(release, codes):
    return sha256(marshal_dumps((release, _fold_code_data(codes)), 2)).hexdigest()


# On a clean release, import sklearn.model_selection._validation as validation, then
# _fold_release_digest(sklearn.__version__, _fold_codes(GridSearchCV._run_search.__code__,
#                                                     validation._fit_and_score)).
# Admit a new distribution only after reviewing its private-input consumers and
# checking the public score, callback and ownership controls. Unknown releases
# still use ordinary search. Runtime qualification requires no source files.
_FOLD_RELEASES = frozenset({
    # CPython 3.11.15
    '3cec3f465c1fd952c63d42e8e840180a322234594f079cfe76a7ace3a28cd064',  # sklearn 1.6.1
    '3e12e1a7846cc91c591b5bc9943bfcbfd530cdca1e4bc2d6b23109b40f5dc0de',  # sklearn 1.7.0
    '2cb542a323b06d67f4103b82d1c0317d84957f94f2ae543280ae70cf659ab174',  # sklearn 1.8.0
    '493215f173cbe5d97ee0c6e7ca2f05ff913fe17ed83f36e26cc2278f75163084',  # sklearn 1.9.1
    # CPython 3.12.16
    'c64237ffa69eb8422d34736d00b5477d5fb712176307ca818eac91900332c3f4',  # sklearn 1.6.1
    '6de5e671f69c0d0743ccdaf3fb7211e05ff6a2bb45c5660e7f3d58d6de652467',  # sklearn 1.7.0
    'cc02a5937e918a23c778e44a9cbd51f835da2ed4313e4f8e9390c7e2333eaacd',  # sklearn 1.8.0
    '08f457ee4a011d58a11a77664ac1872ef5f09d78bf8dafc5180c4b78febc1b4d',  # sklearn 1.9.1
    '58c7df5ce0040ae19e2f0cffa94b5e8730304d5e7495301f739d554879a418b8',  # sklearn 1.10.0
    # CPython 3.13.15
    '912509325df319b5bf273cc8c25c8107aefcdd5d062317ea8334f6fe037f5d1c',  # sklearn 1.6.1
    '797f62b99e1aaab66c70039e651629477874643b62dcd4427f465575d0681318',  # sklearn 1.7.0
    '0f8f2ba83a1d60ffacc5b3b7bf1b7745d6121810f2ef88ed91765e3f2a4c8045',  # sklearn 1.8.0
    '3ea65d4814f51dcf9ad019323c8d7766cb0dbe431c5579170369de74fe3e4469',  # sklearn 1.9.1
    # CPython 3.14.9
    'ee0e292fd89e6204649988655b8ad815497574a87cf92529000d6736a4a4de53',  # sklearn 1.6.1
    '01a87585bd17ce1ef785bfb9fdd4b076234970724a6cecc037694a07f9f9a75b',  # sklearn 1.7.0
    'bca5f7f9dc90d5f303308d826c5098284488968817f9f4a13c16f34a6a931ef0',  # sklearn 1.8.0
    'e74a3d11c427c597968be6281109fdd2ddacedbe13b9d21f768b8970ff771232',  # sklearn 1.9.1
    # CPython 3.15.2
    '2dacb0606ad7ec8c8ac8e47b1c05a1b6daad055cab5140528e28b81bb5d0410d',  # sklearn 1.6.1
    '82b27210c52e1048febc19b3c54f4164b8928d3ef57c8a3e1526c83b0851e097',  # sklearn 1.7.0
    '003cf895a5e712349db89bdc17126a20e0ff57f09f3faef872ef5c3f6d45f92d',  # sklearn 1.8.0
    '41891ecddc86107a52f9971f741aed0a76bc8aad34a2df1ffb0122360912699f',  # sklearn 1.9.1
    'cbedad60338ccf078531f0c2b31625ca3193fedf920ec8b7dbd24375500fab85',  # precompiled sklearn 1.9.1
})
_LAST_FOLD_RELEASE = None


def _released_fold_operations(run, fold):
    global _LAST_FOLD_RELEASE
    release = vars(modules['sklearn']).get('__version__')
    if type(release) is not str or release not in ('1.6.1', '1.7.0', '1.8.0', '1.9.1', '1.10.0'):
        return False
    codes = _fold_codes(run, fold)
    if codes is None:
        return False
    cached = _LAST_FOLD_RELEASE
    if cached is not None and cached[0] == release and all(a is b for a, b in zip(codes, cached[1], strict=True)):
        return cached[2]
    try:
        known = _fold_release_digest(release, codes) in _FOLD_RELEASES
    except (ValueError, RuntimeError, PermissionError):
        known = False
    _LAST_FOLD_RELEASE = release, codes, known
    return known


_FOLD_DEFAULTS = dict(return_train_score=False, return_parameters=False, return_n_test_samples=False,
                      return_times=False, return_estimator=False, split_progress=None, candidate_progress=None,
                      error_score=np.nan)


def _ordinary_fold_defaults(function):
    options = function.__kwdefaults__
    if (function.__defaults__ is not None or type(options) is not dict
            or not all(type(key) is str for key in options)
            or any(options.get(key, _MISSING) is not value for key, value in _FOLD_DEFAULTS.items())):
        return False
    code = function.__code__
    arguments = code.co_varnames[:code.co_argcount + code.co_kwonlyargcount]
    if 'callback_ctx' in arguments:
        names = ('callback_ctx', 'caller')
        if 'callback_params' in arguments:
            names += ('callback_params',)
        return (len(options) == len(_FOLD_DEFAULTS) + len(names)
                and all(options.get(name, _MISSING) is None for name in names))
    return len(options) == len(_FOLD_DEFAULTS)


def _ordinary_fold_scorer(search, scorer):
    # Search setup can replace the scorer without changing search.scoring.
    # A custom scorer must receive the public estimator and ordinary arrays.
    module = modules.get('sklearn.metrics._scorer')
    if type(module) is not ModuleType:
        return False
    passthrough = search.scoring is None
    name = '_PassthroughScorer' if passthrough else '_Scorer'
    if type(scorer) is not vars(module).get(name):
        return False
    methods = ('__call__',) if passthrough else ('__call__', '_score')
    for method in methods:
        fn = getattr_static(type(scorer), method, None)
        # 1.10 wraps the accuracy scorer's call to deprecate positional
        # sample weights. Only follow the native wrapper's captured function.
        validation = modules.get('sklearn.utils.validation')
        if (not passthrough and method == '__call__' and type(fn) is FunctionType
                and type(validation) is ModuleType and fn.__globals__ is vars(validation)):
            if not fn.__closure__:
                return False
            try:
                wrapped = fn.__closure__[fn.__code__.co_freevars.index('f')].cell_contents
            except ValueError:
                return False
            if wrapped is not vars(fn).get('__wrapped__'):
                return False
            fn = wrapped
        if type(fn) is not FunctionType or fn.__globals__ is not vars(module):
            return False
    state = vars(scorer)
    if type(state) is not dict or any(type(key) is not str for key in state):
        return False
    if passthrough:
        return (state.keys() <= {'_estimator', '_metadata_request'}
                and state.get('_estimator') is search.estimator)
    return (state.keys() <= {'_score_func', '_kwargs', '_sign', '_response_method', '_deprecation_msg'}
            and state.get('_score_func') is accuracy_score and state.get('_deprecation_msg') is None
            and type(state.get('_kwargs')) is dict and not state['_kwargs']
            and type(state.get('_sign')) is int and state['_sign'] == 1
            and type(state.get('_response_method')) is str and state['_response_method'] == 'predict')


def _empty_fold_metadata(function, kwargs):
    # With routing disabled 1.10 builds a Bunch of plain keyword dictionaries.
    # Check what reaches the task, even if the search received no fit parameters.
    for key in ('fit_params', 'score_params'):
        values = kwargs.get(key)
        if type(values) is not dict or values:
            return False
    params = kwargs.get('callback_params')
    hooks = function.__globals__.get('CALLBACK_METHODS')
    return (function.__globals__.get('Bunch') is Bunch
            and type(hooks) is list and all(type(name) is str for name in hooks)
            and hooks == ['on_fit_task_begin', 'on_fit_task_end']
            and type(params) is Bunch
            # The fold tests truth and calls .get() before dispatching hooks.
            # A custom lookup can return metadata absent from stored entries.
            and getattr_static(Bunch, '__getattribute__') is dict.__getattribute__
            and getattr_static(Bunch, '__len__') is dict.__len__
            and getattr_static(Bunch, '__bool__', _MISSING) is _MISSING
            and getattr_static(params, 'get', None) is dict.get
            and all(type(name) is str and type(value) is dict and not value
                    for name, value in dict.items(params))
            and all(name in dict.keys(params) for name in hooks))


class _SharedCandidates:
    def __init__(self, search, X, y, info):
        self.search, self.X, self.y, self.info = search, X, y, info
        self.store = None
        self.run_code = None
        release = vars(modules['sklearn']).get('__version__')
        self.routed = type(release) is str and release == '1.10.0'

    def match_dispatch(self, fit_code, bindings):
        run = getattr_static(self.search, '_run_search', None)
        search_owner = modules.get(GridSearchCV.__module__)
        owner = modules.get('sklearn.model_selection._validation')
        fold = vars(owner).get('_fit_and_score') if type(owner) is ModuleType else None
        if (type(search_owner) is not ModuleType or not _standard_run_search(run) or type(fold) is not FunctionType
                or run.__globals__ is not vars(search_owner) or run.__defaults__ is not None
                or run.__closure__ is not None or run.__builtins__ is not vars(builtins)
                or fold.__globals__ is not vars(owner) or fold.__closure__ is not None
                or fold.__builtins__ is not vars(builtins) or not _ordinary_fold_defaults(fold)
                or not _released_fold_operations(run.__code__, fold)):
            return False
        if run.__code__.co_kwonlyargcount:
            options = run.__kwdefaults__
            if (type(options) is not dict or len(options) != 1 or type(next(iter(options))) is not str
                    or options.get('callback_ctx', _MISSING) is not None):
                return False
        elif run.__kwdefaults__ is not None:
            return False
        # Verify the caller that actually supplied the candidate context. A
        # wrapper can keep the released class method under its historical name.
        frame = None
        try:
            frame = currentframe()
            # match_dispatch <- local evaluate <- generated evaluator <- run
            for _ in range(3):
                frame = frame.f_back if frame is not None else None
            if (frame is None or frame.f_code is not run.__code__ or frame.f_globals is not run.__globals__
                    or frame.f_back is None or frame.f_back.f_code is not fit_code
                    or frame.f_back.f_globals is not bindings):
                return False
        except (RuntimeError, PermissionError):
            # An interpreter audit policy can disable this optional inspection.
            return False
        finally:
            del frame
        self.run_code = run.__code__
        return True

    def quiet_context(self, context, parent):
        # Inspect the actual task context, after sklearn constructs it. An
        # unfamiliar event dispatcher or an inherited context keeps stock data.
        api = modules.get('sklearn.callback')
        cls = vars(api).get('CallbackContext') if type(api) is ModuleType else None
        if (cls is None or type(context) is not cls or type(parent) is not cls
                or getattr_static(cls, '__getattribute__') is not object.__getattribute__
                or getattr_static(cls, '__getattr__', _MISSING) is not _MISSING
                or _callback_event_fields(cls, routed=self.routed) is None):
            return False
        for obj in (context, parent):
            callbacks = getattr_static(obj, '_callbacks', _MISSING)
            if (type(callbacks) is not list or callbacks
                    or self.routed and getattr_static(obj, '_callbacks_routing', _MISSING) is not None
                    or getattr_static(obj, 'source_estimator_name', _MISSING) is not None):
                return False
        dispatcher = getattr_static(context, '_call_hooks', None)
        return (getattr_static(context, 'parent', _MISSING) is parent
                and type(dispatcher) is FunctionType
                and (not self.routed or dispatcher.__globals__.get(
                    'enumerate', dispatcher.__builtins__.get('enumerate')) is builtins.enumerate)
                and _empty_hook_dispatch(dispatcher.__code__, self.routed)
                and not any(key in vars(context) for key in
                            ('call_on_fit_task_begin', 'call_on_fit_task_end', '_call_hooks',
                             'propagate_callback_context')))

    def fit_fold(self, function, context, estimator, features, targets, *args, **kwargs):
        candidate_context = kwargs.get('callback_ctx', _MISSING)
        owner = modules.get('sklearn.model_selection._validation')
        task = vars(owner).get('_fit_and_score') if type(owner) is ModuleType else None
        known = (type(function) is FunctionType and function is task and function.__globals__ is vars(owner)
                 and _ordinary_fold_defaults(function) and _released_fold_operations(self.run_code, function))
        if (not known or features is not self.X or targets is not self.y or type(estimator) is not KernMD
                or vars(estimator).keys() != {'kernel', 'kernel_kws', 'naive_bayes'}
                or not _ordinary_fold_scorer(self.search, kwargs.get('scorer'))
                or self.routed and not _empty_fold_metadata(function, kwargs)
                or context is not _MISSING and not self.quiet_context(candidate_context, context)):
            if self.store is None:
                self.info['reason'] = 'callbacks_or_metadata' if known else 'unrecognized_fold_task'
            return function(estimator, features, targets, *args, **kwargs)
        if self.store is None:
            self.store = _FoldDataset(features)
            self.info.update(route='shared', reason=None)
        candidate = _SharedFoldKernMD(**estimator.get_params(deep=False))
        return function(candidate, self.store, targets, *args, **kwargs)

    def finish(self):
        if self.store is not None:
            try:
                self.info.update(self.store.info())
            finally:
                self.store._tokens.clear()


def _note_cleanup_error(error, cleanup_error):
    # A secondary cleanup problem must not replace the original fit error.
    try:
        error.add_note('Shared-fold cleanup also raised '
                       + type(cleanup_error).__name__ + '; the original exception is retained.')
    except BaseException:
        pass


def _shared_search_transport(backend):
    capability = getattr_static(backend, 'supports_sharedmem', False)
    if capability is True:
        return True
    # Joblib can read a caller's capability property during its own selection.
    # Verify the actual stock threading submission without invoking it again.
    if (not isinstance(backend, _joblib_backend_type('ThreadingBackend'))
            or getattr_static(type(capability), '__get__', None) is None
            or getattr_static(type(backend), '__getattribute__') is not object.__getattribute__
            or getattr_static(type(backend), '__setattr__') is not object.__setattr__):
        return False
    owner = modules.get('joblib._parallel_backends')
    pool = getattr_static(backend, '_pool', _MISSING)
    threads = getattr(modules.get('multiprocessing.pool'), 'ThreadPool', None)
    return (type(owner) is ModuleType and isinstance(threads, type) and vars(owner).get('ThreadPool') is threads
            and (pool is None or type(pool) is threads)
            and joblib_definition(getattr_static(backend, 'submit', None), owner, 'PoolManagerMixin.submit')
            and joblib_definition(getattr_static(backend, '_get_pool', None), owner, 'ThreadingBackend._get_pool'))


def _uses_worker_processes(parallelism):
    if parallelism is _UNVERIFIED_EXECUTOR:
        return True  # An entered executor can differ from the active joblib context.
    if isinstance(parallelism, Parallel):
        # Calls with a live executor inspect storage for an already selected
        # process evaluation. Never consume a backend's count or descriptor.
        backend = getattr_static(parallelism, '_backend', None)
        return not _shared_search_transport(backend)
    if not safe_backend_lookup(require_stock_count=True):
        return None  # Only sklearn's actual executor may select this backend.
    backend, configured_jobs = _joblib_parallel.get_active_backend()
    if getattr(backend, 'supports_sharedmem', False):
        return False
    requested_jobs = configured_jobs if parallelism is None else parallelism
    if requested_jobs is None:
        requested_jobs = getattr_static(backend, 'default_n_jobs', None)
    # Parallel converts a context count to int before configuring its backend.
    if type(requested_jobs) not in (int, bool, float, str) and id(type(requested_jobs)) not in _PLAIN_INTEGER_TYPES:
        return None  # Leave an application's conversion to the real executor.
    try:
        jobs = int(requested_jobs)
    except (TypeError, ValueError, OverflowError):
        return False  # Let the stock fit report invalid settings in its usual order.
    if jobs not in (0, 1) and _process_fallback(backend):
        return None  # Joblib itself must emit any nested-process warning.
    return jobs not in (0, 1) and backend.effective_n_jobs(jobs) > 1


def _backing_memmap(value):
    """Follow the same array base links joblib uses to reopen a NumPy map."""
    root = value
    seen = set()
    while not isinstance(base := getattr(root, 'base', None), mmap):
        if base is None or id(base) in seen:
            return None
        seen.add(id(base))
        root = base
    return root if isinstance(root, np.memmap) else None


class _FileBackedObjectError(ValueError):
    def __init__(self, message='Process search cannot use file-backed object arrays. '
                 'Use an in-memory object array, or supply folds as a list '
                 'or tuple of numeric train/test index arrays.'):
        super().__init__(message)


def _reject_mapped_objects(value, n_jobs):
    # Read storage metadata only. Object slots in a file cannot safely be
    # interpreted as Python references by a process reopening that file.
    if (isinstance(value, np.ndarray) and value.dtype.hasobject and value.base is not None
            and _backing_memmap(value) is not None and _uses_worker_processes(n_jobs)):
        raise _FileBackedObjectError()


def _map_mode_text(mode):
    """Read a plain mode string without invoking custom string comparisons."""
    kind = type(mode)
    if kind is str:
        return mode
    if kind is np.str_:
        return str.__str__(mode)
    if issubclass(kind, str):
        base = np.str_ if issubclass(kind, np.str_) else str
        equal = getattr_static(kind, '__eq__')
        unequal = getattr_static(kind, '__ne__')
        if ((equal is str.__eq__ or equal is base.__eq__)
                and (unequal is str.__ne__ or unequal is base.__ne__)):
            return str.__str__(mode)
    return None


def _unsafe_mapped_layout(value, root, *, mode=_MISSING, fortran=None):
    # Reopening a copy-on-write mapping loses parent-private edits in any layout.
    # For other mappings joblib omits strides for contiguous views and uses the
    # backing mapping's order.
    if (root.mode if mode is _MISSING else mode) != 'c':
        if value.flags.c_contiguous or value.flags.f_contiguous:
            mapped_fortran = root.ndim > 1 and root.flags.f_contiguous if fortran is None else fortran
            if (value.flags.c_contiguous == value.flags.f_contiguous
                    or value.flags.f_contiguous == mapped_fortran):
                return False
        elif min(value.strides) >= 0 or not any(
                stride < 0 and size > 1 for stride, size in zip(value.strides, value.shape)):
            return False

    return True


def _needs_process_snapshot(value, n_jobs, mapped_modes=None):
    """Check the mapping against the executor that would transport it."""
    if type(value) not in (np.ndarray, np.memmap) or value.base is None:
        return False
    root = _backing_memmap(value)
    if root is None:
        return False
    mode = root.mode
    if not _unsafe_mapped_layout(value, root, mode=mode) or not _uses_worker_processes(n_jobs):
        return False
    if mapped_modes is not None:
        mapped_modes[id(root)] = _map_mode_text(mode)
    return True


def _snapshot_search_input(value):
    detached = np.array(value, order='K', copy=True)
    detached.flags.writeable = value.flags.writeable
    return detached


def _parallel_search_input(value, n_jobs, mapped_modes=None):
    """Detach mapped arrays that reopening the file in a worker cannot reproduce."""
    if isinstance(value, np.ndarray) and value.dtype.hasobject:
        _reject_mapped_objects(value, n_jobs)
        return value
    return _snapshot_search_input(value) if _needs_process_snapshot(value, n_jobs, mapped_modes) else value


def _parallel_pandas_values(values, pd, n_jobs, check_only, bind=None, parents=()):
    if isinstance(values, np.ndarray):
        if bind is not None:
            bind(values, parents)
            return values
        if check_only:
            _reject_mapped_objects(values, n_jobs)
            return values
        return _parallel_search_input(values, n_jobs)
    if bind is not None:
        parents += (values,)
    kind = type(values)
    if kind is pd.arrays.IntervalArray:
        left = _parallel_pandas_values(values._left, pd, n_jobs, check_only, bind, parents)
        right = _parallel_pandas_values(values._right, pd, n_jobs, check_only, bind, parents)
        if left is values._left and right is values._right:
            return values
        return kind._simple_new(left, right, values.dtype)
    if kind is pd.arrays.SparseArray:
        from pandas._libs.sparse import BlockIndex, IntIndex

        data = _parallel_pandas_values(values.sp_values, pd, n_jobs, check_only, bind, parents)
        index = values.sp_index
        if bind is not None:
            parents += (index,)
        # Inspect the compressed buffers themselves. BlockIndex.indices would
        # materialize every non-fill position and hide the original mapping.
        if type(index) is IntIndex:
            buffers = (index.indices,)
        elif type(index) is BlockIndex:
            buffers = (index.blocs, index.blengths)
        else:
            buffers = ()
        positions = tuple(_parallel_pandas_values(buf, pd, n_jobs, check_only, bind, parents) for buf in buffers)
        if any(new is not old for new, old in zip(positions, buffers)):
            index = type(index)(index.length, *positions)
        if data is values.sp_values and index is values.sp_index:
            return values
        return kind._simple_new(data, index, values.dtype)
    if kind is pd.Categorical:
        codes = _parallel_pandas_values(values._ndarray, pd, n_jobs, check_only, bind, parents)
        if bind is not None:
            parents += (values.dtype,)
        categories = _parallel_pandas_index(values.categories, pd, n_jobs, check_only, bind, parents)
        if codes is values._ndarray and categories is values.categories:
            return values
        if codes is values._ndarray:
            codes = _snapshot_search_input(codes)
        return pd.Categorical.from_codes(codes, categories=categories, ordered=values.ordered)

    if kind in (pd.arrays.IntegerArray, pd.arrays.FloatingArray, pd.arrays.BooleanArray):
        fields = ('_data', '_mask')
    elif kind in (pd.arrays.DatetimeArray, pd.arrays.TimedeltaArray,
                  pd.arrays.PeriodArray, pd.arrays.StringArray):
        fields = ('_ndarray',)
    else:
        return values
    buffers = tuple(getattr(values, field) for field in fields)
    if bind is not None:
        for buffer in buffers:
            bind(buffer, parents)
        return values
    for buffer in buffers:
        _reject_mapped_objects(buffer, n_jobs)
    if check_only or not any(_needs_process_snapshot(buffer, n_jobs) for buffer in buffers):
        return values
    # Copy a masked array as one unit so that pandas ownership is independent
    # for both its data and mask, even when only one was a private mapping.
    detached = values.copy()
    for field, original in zip(fields, buffers):
        buffer = getattr(detached, field)
        buffer.flags.writeable = original.flags.writeable
    return detached


def _parallel_pandas_index(index, pd, n_jobs, check_only, bind=None, parents=()):
    kind = type(index)
    if bind is not None:
        parents += (index,)
        if kind is pd.IntervalIndex:
            # IntervalIndex pickles these two Index objects directly.
            for endpoint in (index.left, index.right):
                _parallel_pandas_index(endpoint, pd, n_jobs, check_only, bind, parents)
            return index
    if kind is pd.MultiIndex:
        levels = [_parallel_pandas_index(level, pd, n_jobs, check_only, bind, parents) for level in index.levels]
        codes = [_parallel_pandas_values(code, pd, n_jobs, check_only, bind, parents) for code in index.codes]
        if (all(left is right for left, right in zip(levels, index.levels))
                and all(left is right for left, right in zip(codes, index.codes))):
            return index
        # Match pandas' pickle reconstruction of an existing MultiIndex.
        # Revalidation recodes real NA levels produced by groupby(dropna=False).
        return pd.MultiIndex(levels=levels, codes=codes, sortorder=index.sortorder,
                             names=index.names, verify_integrity=False)
    if kind in (pd.Index, pd.DatetimeIndex, pd.TimedeltaIndex, pd.PeriodIndex,
                pd.CategoricalIndex, pd.IntervalIndex):
        values = _parallel_pandas_values(index._data, pd, n_jobs, check_only, bind, parents)
        if values is not index._data:
            result = kind._simple_new(values, name=index.name)
            # Match pandas' copy of newer temporal indexes. Earlier versions
            # already carried the frequency in the copied array.
            if kind in (pd.DatetimeIndex, pd.TimedeltaIndex) and hasattr(index, '_freq'):
                result._freq = index._freq
            return result
    # In particular, never materialize a RangeIndex to inspect its storage.
    return index


def _parallel_search_features(value, n_jobs, *, check_only=False, process=True):
    """Prepare supported feature storage for transport and fold selection."""
    pd = modules.get('pandas')
    if type(value) is not getattr(pd, 'DataFrame', None):
        if process and _pandas_search_argument(value, pd):
            return _prepare_pandas_argument(value, pd, n_jobs, check_only=check_only)
        return _parallel_search_input(value, n_jobs)
    if process:
        _check_pandas_attrs(value, n_jobs, check_only)
    return _parallel_pandas_table(value, pd, n_jobs, check_only, process, features=True)


def _parallel_pandas_table(value, pd, n_jobs, check_only, process, *, features=False):
    """Preserve the table's native state, substituting only affected arrays."""
    kind = type(value)
    series = kind is pd.Series
    manager = value._mgr
    blocks = getattr(manager, 'blocks', None)
    if not process and (blocks is None or not manager.any_extension_types):
        # ArrayManager takes native row positions without fill promotion.
        return value
    if blocks is None:
        # Older pandas also has a manager with one stored array per column.
        arrays = getattr(manager, 'arrays', None)
        if arrays is None or len(arrays) != (1 if series else value.shape[1]):
            raise ValueError('Cannot inspect this pandas storage manager for process search.')
    else:
        arrays = (block.values for block in blocks)

    replacements = {}
    for position, values in enumerate(arrays):
        prepared = _parallel_pandas_values(values, pd, n_jobs, check_only) if process else values
        if features and blocks is not None and not check_only:
            prepared = _exact_fold_sparse_values(prepared, pd)
        if prepared is not values:
            replacements[position] = prepared
    index = _parallel_pandas_index(value.index, pd, n_jobs, check_only) if process else value.index
    columns = None if series else value.columns
    prepared_columns = _parallel_pandas_index(columns, pd, n_jobs, check_only) if process and not series else columns
    if not replacements and index is value.index and prepared_columns is columns:
        return value

    # Preserve pandas' pickle metadata. DataFrame.copy(deep=False) also
    # deep-copies attrs, which can reject objects that loky can serialize.
    state = kind.__getstate__(value)
    state['_mgr'] = manager.copy(deep=False)
    result = object.__new__(kind)
    kind.__setstate__(result, state)
    if index is not value.index:
        result.index = index
    if prepared_columns is not columns:
        result.columns = prepared_columns
    if replacements:
        if blocks is None:
            for position, prepared in replacements.items():
                if series:
                    result._mgr.arrays[position] = prepared
                else:
                    result.isetitem(position, prepared)
        else:
            result_blocks = list(result._mgr.blocks)
            for position, prepared in replacements.items():
                result_blocks[position] = blocks[position].make_block_same_class(prepared)
            result._mgr.blocks = tuple(result_blocks)
    return result


def _pandas_search_argument(value, pd):
    if pd is None:
        return False
    kind = type(value)
    return (kind in (pd.Series, pd.DataFrame) or issubclass(kind, pd.Index)
            or (type.__subclasscheck__(pd.api.extensions.ExtensionArray, kind) and kind in (
                pd.Categorical, pd.arrays.IntervalArray, pd.arrays.SparseArray, pd.arrays.StringArray,
                pd.arrays.IntegerArray, pd.arrays.FloatingArray, pd.arrays.BooleanArray,
                pd.arrays.DatetimeArray, pd.arrays.TimedeltaArray, pd.arrays.PeriodArray)))


def _check_pandas_attrs(value, jobs, check_only):
    # Opaque metadata retains its own transport. Check arrays explicitly
    # stored in ordinary metadata containers before submitting the frame.
    pending = [vars(value).get('_attrs')]
    seen = set()
    while pending:
        item = pending.pop()
        if id(item) in seen:
            continue
        seen.add(id(item))
        if issubclass(type(item), np.ndarray):
            _reject_mapped_objects(item, jobs)
            if not check_only and _needs_process_snapshot(item, jobs):
                raise ValueError('Use owning arrays for mapped pandas attrs.')
        elif type(item) is dict:
            pending.extend(dict.values(item))
        elif _standard_sequence(type(item)):
            pending.extend(_sequence_storage(item))


def _prepare_pandas_argument(value, pd, jobs, *, check_only=False):
    if type(value) in (pd.Series, pd.DataFrame):
        _check_pandas_attrs(value, jobs, check_only)
        return _parallel_pandas_table(value, pd, jobs, check_only, True)
    if issubclass(type(value), pd.Index):
        return _parallel_pandas_index(value, pd, jobs, check_only)
    return _parallel_pandas_values(value, pd, jobs, check_only)


def _standard_sequence(kind):
    # Range, string and buffer sequences cannot contain boxed object slots.
    # Opaque indexables retain their own iteration and pickle protocols.
    return issubclass(kind, (list, tuple, deque)) or kind is UserList


def _application_sequence(value):
    # Use the classifier's sequence admission without evaluating a wrapper's
    # iterator, positional access, NumPy conversion or Array API namespace.
    kind = type(value)
    return (not issubclass(kind, (np.ndarray, np.generic, str, bytes, bytearray, memoryview, BufferArray, range))
            and getattr_static(kind, '__getitem__', None) is not None
            and getattr_static(kind, '__len__', None) is not None
            and getattr_static(kind, '__array_namespace__', None) is None
            and _indexed_sequence_kind(kind) is not None)


def _sequence_storage(value):
    kind = type(value)
    if kind is UserList:
        # The stored data and any ordinary attributes travel with UserList.
        return (vars(value),)
    if issubclass(kind, list):
        return list.__iter__(value)
    if issubclass(kind, tuple):
        return tuple.__iter__(value)
    return deque.__iter__(value)


_NATIVE_FOLD_ATOMS = frozenset(map(id, (type(None), str, bytes, bool, int, float, complex, range,
                                         bytearray, memoryview, BufferArray)))


def _native_fold_atom(value):
    kind = type(value)
    if id(kind) in _NATIVE_FOLD_ATOMS:
        return True
    if issubclass(kind, np.generic):
        dtype = np.generic.dtype.__get__(value)
        return kind is dtype.type and dtype.kind in 'biufcmMSU' and dtype.metadata is None
    return False


def _fold_input_candidate(value):
    """Skip direct primitive inputs and plain non-object NumPy buffers in constant time."""
    if type(value) in (np.ndarray, np.memmap):
        return value.dtype.hasobject or value.dtype.metadata is not None
    return _boxed_text_scalar(value) or not _native_fold_atom(value)


def _boxed_text_target(value, pd, *, inspect_buffers=False, text_classes=None, target_labels=None):
    """Inspect native containers when deciding whether an opaque transport is safe."""
    seen = set()
    requires_transport = False
    stack = [iter((value,))]
    while stack:
        item = next(stack[-1], _MISSING)
        if item is _MISSING:
            stack.pop()
            continue
        kind = type(item)
        if kind is set or kind is frozenset:
            # Set members are checked by the lossless pickler at transfer,
            # including members changed after the splitter submitted the job.
            if inspect_buffers:
                requires_transport = True
                if target_labels is not None and len(stack) > 1:
                    target_labels[id(item)] = item
            continue
        if _boxed_text_scalar(item):
            if target_labels is not None:
                target_labels[id(item)] = item
            if text_classes is not None and kind is not np.str_ and kind is not np.bytes_:
                text_classes[id(kind)] = kind
            if not inspect_buffers:
                return True
            requires_transport = True
            continue
        if _native_fold_atom(item):
            continue
        if id(item) in seen:
            continue
        if issubclass(kind, np.ndarray):
            dtype = np.ndarray.dtype.__get__(item)
            if inspect_buffers and (kind not in (np.ndarray, np.memmap) or dtype.metadata is not None):
                requires_transport = True
            if inspect_buffers and _needs_process_snapshot(item, _UNVERIFIED_EXECUTOR):
                requires_transport = True
            if not dtype.hasobject:
                continue
            _reject_mapped_objects(item, _UNVERIFIED_EXECUTOR)
            if np.ndarray.dtype.__get__(item).fields is not None:
                requires_transport = True
                continue
            children = np.ndarray.flat.__get__(item)
        elif _standard_sequence(kind):
            if kind not in (list, tuple, deque, UserList):
                requires_transport = True
            children = _sequence_storage(item)
        elif kind is dict:
            children = (part for pair in dict.items(item) for part in pair)
        elif pd is not None and _pandas_search_argument(item, pd):
            children = _pandas_storage_items(item, pd)
            if children is None:
                requires_transport = True
                continue
        elif target_labels is not None and pd is not None and kind is getattr(pd.arrays, 'NumpyExtensionArray', None):
            # This pandas array owns an ordinary ndarray. Keep the existing
            # portable reduction while observing its actual scalar entries.
            children = (item._ndarray,)
            requires_transport = True
        elif inspect_buffers and _stock_sparse_input(item):
            # Standard SciPy matrices/arrays retain data and positions in
            # ordinary attributes. Never densify the matrix to examine them.
            children = (vars(item),)
        elif inspect_buffers or _application_sequence(item):
            # An opaque object can contribute any mixture of scalars and
            # arrays to its native reduction. Guard what it actually emits
            # without pre-calling iteration, items(), providers or pickle hooks.
            requires_transport = True
            if target_labels is not None and len(stack) > 1 and not _application_sequence(item):
                target_labels[id(item)] = item
            continue
        else:
            continue
        seen.add(id(item))
        stack.append(iter(children))
    return requires_transport


def _boxed_text_scalar(value):
    kind = type(value)
    if issubclass(kind, np.str_):
        return kind is not np.str_ or str.endswith(value, '\0')
    if issubclass(kind, np.bytes_):
        return kind is not np.bytes_ or bytes.endswith(value, b'\0')
    return False


@lru_cache(maxsize=1)
def _scipy_sparse_types(sparse):
    return tuple(cls for format_ in ('csr', 'csc', 'bsr', 'coo', 'dia', 'lil', 'dok')
                 for suffix in ('matrix', 'array')
                 if isinstance(cls := getattr(sparse, f'{format_}_{suffix}', None), type))


def _stock_sparse_input(value):
    sparse = modules.get('scipy.sparse')
    return sparse is not None and type(value) in _scipy_sparse_types(sparse)


def _pandas_storage_items(value, pd):
    """Expose only the supported storage, labels and names to a finite graph walk."""
    kind = type(value)
    if kind in (pd.Series, pd.DataFrame):
        return (*value.axes, *value._mgr.arrays, value.name if kind is pd.Series else None,
                vars(value).get('_attrs'))
    if kind is pd.RangeIndex:
        return (value.name,)
    if kind is pd.MultiIndex:
        return (*value.names, *value.levels, *value.codes)
    if kind is pd.IntervalIndex:
        return value.name, value.left, value.right
    if kind in (pd.Index, pd.DatetimeIndex, pd.TimedeltaIndex, pd.PeriodIndex, pd.CategoricalIndex):
        return value.name, value._data
    if issubclass(kind, pd.Index):
        return None
    if kind is pd.Categorical:
        return value._ndarray, value.categories
    items = [value.fill_value] if kind is pd.arrays.SparseArray else []
    _parallel_pandas_values(value, pd, _UNVERIFIED_EXECUTOR, True,
                            bind=lambda array, parents: items.append(array))
    return items


def _composite_transport_required(value, pd, *, text_classes=None, target_labels=None):
    return _boxed_text_target(value, pd, inspect_buffers=True, text_classes=text_classes, target_labels=target_labels)


def _backend_scatter_array(value):
    """Can a backend transfer this direct numeric array with its own reducer?"""
    kind = type(value)
    if type(kind) is not type or kind in (np.ndarray, np.memmap) or not issubclass(kind, np.ndarray):
        return False
    dtype = np.ndarray.dtype.__get__(value)
    if dtype.kind not in 'biufcmM' or dtype.metadata is not None:
        return False
    # A subclass can carry boxed scalars or private mappings outside its
    # numeric buffer. Read only native storage, never an application hook.
    for cls in type.__getattribute__(kind, '__mro__'):
        if cls is np.ndarray:
            break
        fields = type.__getattribute__(cls, '__dict__')
        slots = fields.get('__slots__', ())
        if type(slots) is not tuple or slots:
            return False
        if '__dict__' in fields:
            storage = fields['__dict__']
            if (type(storage) is not GetSetDescriptorType or storage.__objclass__ is not cls
                    or storage.__name__ != '__dict__' or storage.__get__(value)):
                return False
    while issubclass(type(value), np.ndarray):
        base = np.ndarray.base.__get__(value)
        if base is None:
            return np.ndarray.flags.__get__(value).owndata
        value = base
    return False


class _OpaqueFoldText(ValueError):
    """A worker cannot reconstruct the caller's NumPy scalar subclass safely."""


def _reduce_text_scalar(value):
    try:
        return _reduce_numpy_text(value)
    except _UnsupportedNumpyText as error:
        raise _OpaqueFoldText('Cannot preserve this NumPy text subclass in process folds. Use a shared-memory '
                              'backend or supply ordinary text labels with the intended payload.') from error


class _NonBuiltinFoldValue(Exception):
    pass


class _BuiltinFoldPickler(Pickler):
    # CPython serializes its exact built-in containers and atoms before
    # consulting reducers. Reject everything else before running a user hook.
    def reducer_override(self, value):
        raise _NonBuiltinFoldValue


# The separate CPython stream needs the same writer, effective protocol and
# buffer configuration as the initialized loky pickler. Hash the actual
# loky initializer and table setup, plus cloudpickle's initializer and dump
# when selected. Unrecognized implementations use the configured stream.
# Generated on CPython 3.11, 3.12 and 3.14 with joblib 1.6:
# sha256(marshal_dumps(_fold_code_data(tuple(fn.__code__ for fn in methods)), 2))
_BUILTIN_FOLD_DRIVERS = frozenset({
    '17ee5958c64dd5ab605380b183d1ead9d010be47b06d06304c7a40fd52331b5d',
    '078f0ccd0e1a490263718c1bcc9c8bd8dcc41a1a0ccfcb9dbb4f243414e3069c',
    '0bc1fa9289302f60ee0197ceda3cbcac47f22e0a7591f46eab4383f2615e8437',
    'e0f47e42845f53058432d4bcfc8bc7d1ceb43557e3ed7890f5661353ff76f4f7',
    '10e64f4fc482ca2120ec25e64cb63c1f40331d8c7b61bb334b20c86587675fab',
    'ebf77caaca77d3bf0d9e17ba665b739f57d22251b126b2104f96b65804c03173',
})
_LAST_BUILTIN_FOLD_DRIVERS = (), False


def _builtin_fold_driver(*methods):
    global _LAST_BUILTIN_FOLD_DRIVERS
    codes = tuple(method.__code__ for method in methods)
    known, supported = _LAST_BUILTIN_FOLD_DRIVERS
    if len(codes) == len(known) and all(code is previous for code, previous in zip(codes, known)):
        return supported
    try:
        digest = sha256(marshal_dumps(_fold_code_data(codes), 2)).hexdigest()
    except (ValueError, RuntimeError, PermissionError):
        return False
    supported = digest in _BUILTIN_FOLD_DRIVERS
    _LAST_BUILTIN_FOLD_DRIVERS = codes, supported
    return supported


def _stock_builtin_fold_stream(base, pickler, selected_dump):
    if implementation.name != 'cpython' or not _stock_loky_pickler(base):
        return False
    reduction = modules['joblib.externals.loky.backend.reduction']
    parent, = base.__bases__
    prefix = 'set_loky_pickler.<locals>.CustomizablePickler.'
    init = getattr_static(base, '__init__', None)
    setup = getattr_static(base, '_set_dispatch_table', None)
    if (not joblib_definition(init, reduction, prefix + '__init__')
            or not joblib_definition(setup, reduction, prefix + '_set_dispatch_table')
            or any(getattr_static(base, name, None) is not getattr_static(Pickler, name, None)
                   for name in ('__new__', '__getattribute__', '__getattr__', '__setattr__', 'persistent_id', 'fast'))
            or getattr_static(base, '_loky_pickler_cls', None) is not parent
            or not init.__closure__ or init.__builtins__ is not vars(builtins) or setup.__builtins__ is not vars(builtins)
            or not init.__defaults__ or init.__defaults__[0] is not None):
        return False
    try:
        if init.__closure__[0].cell_contents is not parent:
            return False
    except ValueError:
        return False
    if parent is Pickler:
        if pickler is None:
            return selected_dump is Pickler.dump and _builtin_fold_driver(init, setup)
        original = Pickler.dump.__get__(pickler, type(pickler))
        return (type(selected_dump) is type(original) and selected_dump == original
                and _builtin_fold_driver(init, setup))
    if pickler is None:
        dump = selected_dump
    elif type(selected_dump) is MethodType and selected_dump.__self__ is pickler:
        dump = selected_dump.__func__
    else:
        return False
    module = modules.get(parent.__module__)
    parent_init = getattr_static(parent, '__init__', None)
    if (type(module) is not ModuleType or parent.__bases__ != (Pickler,)
            or not joblib_definition(parent_init, module, 'Pickler.__init__') or not parent_init.__closure__
            or parent_init.__defaults__ is None or len(parent_init.__defaults__) != 2
            or any(default is not None for default in parent_init.__defaults__) or parent_init.__builtins__ is not vars(builtins)
            or not joblib_definition(dump, module, 'Pickler.dump') or not dump.__closure__
            or dump.__builtins__ is not vars(builtins) or vars(module).get('super', super) is not super):
        return False
    try:
        return (dump.__closure__[0].cell_contents is parent and parent_init.__closure__[0].cell_contents is parent
                and _builtin_fold_driver(init, setup, parent_init, dump))
    except ValueError:
        return False


_PLAIN_FOLD_TYPES = frozenset((str, int, bytes, float, bool, type(None), tuple, list, dict, OrderedDict,
                              set, frozenset, type))

# Some platforms provide distinct NumPy scalar classes with the same storage
# code. NumPy pickles the storage code of their dtype, including in the
# reduction of a scalar. Its single-character type code preserves the class.
_ALIASED_FOLD_NUMBERS = frozenset(
    id(dtype.type) for dtype in map(np.dtype, np.typecodes['AllInteger'] + np.typecodes['AllFloat'])
    if dtype.type is not np.dtype(dtype.str).type
)
_NUMPY_FOLD_VIEWS = frozenset(map(id, (np.ma.MaskedArray, MaskedRecords, np.matrix, np.recarray)))
_FOLD_OBJECT_DTYPES = (type(np.dtype(object)), type(np.dtype('V0')))
_FOLD_STRING_DTYPE = getattr(np.dtypes, 'StringDType', None)


def _fold_view_mapping_fields(array, view_states):
    # MaskedArray imports a memmap's live OS handle into its instance dict
    # and option dictionaries. Only inherited fields follow the worker's map.
    attributes = vars(array)
    handle = attributes.get('_mmap')
    if type(handle) is not mmap:
        return ()
    root = _backing_memmap(array)
    if root is None or root._mmap is not handle:
        return ()
    mapping_fields = []
    for fields in (attributes, attributes.get('_optinfo'), attributes.get('_basedict')):
        if (type(fields) is not dict or fields.get('_mmap') is not handle
                or any(fields is previous for previous, _ in mapping_fields)):
            continue
        keys = tuple(k for k in ('_mmap', 'mode', 'offset', 'filename')
                     if fields.get(k, _MISSING) is getattr(root, k))
        if id(fields) not in view_states:
            view_states[id(fields)] = {k: v for k, v in fields.items() if k not in keys}
        mapping_fields.append((fields, keys))
    return mapping_fields


def _set_fold_view_state(array, state):
    # Assign the dictionary itself. Its values, or the dictionary, can also
    # occur elsewhere in this fold (e.g. a calibration object or the mask).
    attributes, readonly, mapping_fields = state
    object.__setattr__(array, '__dict__', attributes)
    if mapping_fields:
        root = _backing_memmap(array)
        for fields, keys in mapping_fields:
            fields.update((key, getattr(root, key, None)) for key in keys)
    for member in readonly:
        np.ndarray.setflags(member, write=False)


def _new_object_fold_array(shape, dtype, strides, offset, count, owner_dtype):
    # NumPy initializes and releases every Python reference in this owner,
    # including slots between selected records and in packed object fields.
    owner = np.empty(count, dtype=owner_dtype)
    return np.ndarray(shape, dtype=dtype, buffer=owner, strides=strides, offset=offset)


def _set_object_fold_values(array, state):
    values, writable = state
    array[...] = values
    if not writable:
        array.setflags(write=False)


def _reduce_object_fold_array(array):
    # Serialize only selected elements, in this pickle's memo. Applying the
    # state after construction lets a cell refer back to its own array.
    strides = array.strides
    width = array.itemsize
    owner_dtype = array.dtype
    active = [(size, step) for size, step in zip(array.shape, strides) if size > 1]
    if array.size and any(step % width for _, step in active):
        owner = array
        while isinstance(owner.base, np.ndarray):
            owner = owner.base
        pitch = owner.itemsize or width
        inner = [(size, step) for size, step in active if step % pitch]
        field_width = width + sum((size - 1) * abs(step) for size, step in inner)
        if field_width <= pitch and all(step % width == 0 for _, step in inner):
            # Place a typed field at the start of each fresh record. Outer
            # steps advance by whole records, and every inner position is a
            # whole typed slot in the field. No caller bytes supply references.
            field = (array.dtype, (field_width // width,))
            owner_dtype = np.dtype(dict(names=['values'], formats=[field], offsets=[0], itemsize=pitch))
        else:
            # For an irregular layout with no such typed record, preserve
            # NumPy's compact physical iteration order using independent slots.
            layout = np.empty_like(array, dtype=np.uint8, order='K')
            strides = tuple(step * width for step in layout.strides)
    steps = [(size - 1) * step for size, step in zip(array.shape, strides)] if array.size else ()
    low, high = sum(min(0, step) for step in steps), sum(max(0, step) for step in steps)
    record_width = owner_dtype.itemsize
    offset = -low
    count = (offset + high + width + record_width - 1) // record_width
    distinct = tuple(slice(0, 1) if step == 0 else slice(None) for step in strides)
    values = np.array(array[distinct] if distinct else array, order='C', copy=True)
    args = array.shape, array.dtype, strides, offset, count, owner_dtype
    return _new_object_fold_array, args, (values, array.flags.writeable), None, None, _set_object_fold_values


def _new_string_fold_array(shape, dtype, axes, reversed_axes, full_shape):
    # StringDType must allocate its own string arena. NumPy axis operations
    # on that allocation are valid for both inline and heap-backed strings.
    owner = np.empty(tuple(shape[axis] for axis in axes), dtype=dtype)
    array = owner.transpose(tuple(axes.index(axis) for axis in range(len(shape))))
    if reversed_axes:
        array = np.flip(array, axis=reversed_axes)
    if shape != full_shape:
        array = np.broadcast_to(array, full_shape)
        array.setflags(write=True)
    return array


def _set_string_fold_values(array, state):
    values, writable, typed_na = state
    if typed_na:
        # A typed assignment carries NumPy's actual missing bit through to
        # the destination, even for a legitimate string equal to its sentinel.
        values = np.asarray(values, dtype=_FOLD_STRING_DTYPE(na_object=None, coerce=False))
    # Populate each broadcast element once.
    indices = tuple(slice(0, size) for size in values.shape)
    array[indices if indices else Ellipsis] = values
    if not writable:
        array.setflags(write=False)


def _reduce_string_fold_array(array):
    distinct = tuple(slice(0, 1) if step == 0 else slice(None) for step in array.strides)
    selected = array[distinct] if distinct else array
    # NumPy can generate a real string equal to a string-like sentinel. A
    # custom non-string marker can also compare equal to text on assignment.
    typed_na = getattr(array.dtype, 'na_object', None) is not None
    if typed_na:
        selected = selected.astype(_FOLD_STRING_DTYPE(na_object=None, coerce=False), order='C')
    values = np.asarray(selected, dtype=object, order='C')
    axes = tuple(sorted(range(array.ndim), key=lambda i: abs(array.strides[i]), reverse=True))
    reversed_axes = tuple(i for i, step in enumerate(array.strides) if step < 0)
    args = values.shape, array.dtype, axes, reversed_axes, array.shape
    return _new_string_fold_array, args, (values, array.flags.writeable, typed_na), None, None, _set_string_fold_values


def _portable_fold_pickle(value, protocol, buffers=None, frozen=None, set_features=False, share_text=False,
                          prepare_buffer=None):
    from joblib.externals.loky.backend.reduction import get_loky_pickler
    base = get_loky_pickler()
    native = getattr(base, 'reducer_override', None)
    view_states = {}
    class FoldPickler(base):
        def reducer_override(self, item):
            if _boxed_text_scalar(item):
                return _reduce_text_scalar(item)
            if prepare_buffer is not None and issubclass(type(item), np.dtype):
                if item.isbuiltin == 1:
                    return np.dtype, (item.char,)
                if id(item.type) in _ALIASED_FOLD_NUMBERS:
                    # Keep the original byte order, metadata and non-builtin
                    # descriptor state, changing only the lossy constructor code.
                    make, args, state = item.__reduce__()
                    return make, (item.char, *args[1:]), state
            if issubclass(type(item), np.ndarray):
                _reject_mapped_objects(item, _UNVERIFIED_EXECUTOR)
                plain = prepare_buffer is not None and type(item) is np.ndarray
                string_layout = plain and type(item.dtype) is _FOLD_STRING_DTYPE
                object_layout = (plain and item.dtype.hasobject and type(item.dtype) in _FOLD_OBJECT_DTYPES
                                 and (not item.flags.writeable or
                                      not (item.flags.c_contiguous or item.flags.f_contiguous)))
                if (object_layout or string_layout or
                        prepare_buffer is not None and id(type(item)) in _NUMPY_FOLD_VIEWS):
                    if native is not None:
                        reduced = native(self, item)
                        if reduced is not NotImplemented:
                            return reduced
                    registered = _registered_reducer(self, type(item), _MISSING)
                    if registered is not _MISSING:
                        return registered(item)
                    if object_layout:
                        return _reduce_object_fold_array(item)
                    if string_layout:
                        return _reduce_string_fold_array(item)
                    # NumPy's subclass pickle can byteswap the buffer and
                    # omit mask flags or application attributes. Rebuild only
                    # these stock views, then attach their state in this memo.
                    attributes = vars(item)
                    if '__reduce_ex__' in attributes or '__reduce__' in attributes:
                        return NotImplemented
                    members = [item]
                    mapping_fields = ()
                    if type(item) in (np.ma.MaskedArray, MaskedRecords):
                        members.extend((attributes.get('_mask'), attributes.get('_fill_value')))
                        mapping_fields = _fold_view_mapping_fields(item, view_states)
                    readonly = tuple(member for member in members
                                     if (type(member) in (np.ndarray, np.memmap) or member is item)
                                     and not member.flags.writeable)
                    return (np.ndarray.view, (prepare_buffer(item, plain_view=True), type(item)),
                            (attributes, readonly, mapping_fields), None, None, _set_fold_view_state)
            return NotImplemented if native is None else native(self, item)

    stream = BytesIO()
    pickler = FoldPickler(stream, protocol=protocol)
    if buffers is not None:
        positions = {}
        # Fixed-width text arrays contain raw code units; individual boxed text
        # values still take the lossless scalar path in the fold pickler.
        buffer_kinds = 'biufcmMSUV' if prepare_buffer is not None else 'biufcmM'

        def native_buffer(item):
            kind = type(item)
            if kind is dict and view_states and id(item) in view_states:
                return None, view_states[id(item)]
            # Leave these values to pickle, including traversal of their contents.
            # Only ordinary metaclasses can use this lookup without calling user hooks.
            if type(kind) is type and kind in _PLAIN_FOLD_TYPES:
                return None
            if (share_text and (kind is np.str_ or kind is np.bytes_ or share_text != 'base'
                                and _boxed_text_scalar(item) and _supports_numpy_text_class(kind))):
                # This representative also occurs outside this argument's
                # private stream, for example in the scorer's keyword dict.
                key = id(item)
                if key not in positions:
                    positions[key] = item, len(buffers)
                    buffers.append(item)
                return positions[key][1]
            if (kind not in (np.ndarray, np.memmap) or item.dtype.kind not in buffer_kinds
                    or item.dtype.kind == 'V' and (item.dtype.hasobject or not item.itemsize)
                    or prepare_buffer is None and item.dtype.metadata is not None):
                return None
            # Keep numeric feature blocks on the actual queue's native
            # memmapping path, even when one axis needs lossless scalar pickle.
            key = id(item)
            if key not in positions:
                prepared = (_parallel_search_input(item, _UNVERIFIED_EXECUTOR)
                            if prepare_buffer is None else prepare_buffer(item))
                index = len(buffers)
                # Keep the dtype in the argument memo, including references
                # to it from a fitted estimator or an explicit parameter.
                if prepare_buffer is not None:
                    index = index, item.dtype
                positions[key] = item, index
                buffers.append(prepared)
            return positions[key][1]

        if frozen is None:
            pickler.persistent_id = native_buffer
        else:
            def shared_object(item):
                shared = frozen.reference(item)
                if shared is _MISSING:
                    return native_buffer(item)
                if (share_text and type(shared) is _StoredText
                        and (share_text != 'base' or type(shared.value) in (np.str_, np.bytes_))):
                    shared = shared.value
                key = id(shared)
                if key not in positions:
                    positions[key] = shared, len(buffers)
                    buffers.append(shared)
                return positions[key][1]

            pickler.persistent_id = shared_object
    # A constructor or descriptor may select a different callable on this
    # instance. Resolve it once, after installing the ordinary buffer policy.
    dump = pickler.dump
    if (set_features and frozen is None and _stock_builtin_fold_stream(base, pickler, dump)
            and not Pickler.fast.__get__(pickler)):
        # Use one private memo for the actual graph at transfer. Its mutable
        # rows can previously have appeared in another part of the batch.
        with BytesIO() as ordinary:
            try:
                _BuiltinFoldPickler(ordinary, protocol=protocol).dump(value)
            except (_NonBuiltinFoldValue, RecursionError, PicklingError):
                pass
            else:
                return ordinary.getvalue()
    dump(value)
    if frozen is not None and frozen.unresolved:
        # Reuse this pickler's memo. Asking the original target or label
        # for a second reduction could repeat user hooks or change its state.
        pickler.dump(tuple(frozen.unresolved.values()))
    return stream.getvalue()


def _restore_fold_buffers(data, buffers, layout=None, typed_views=False):
    stream = Unpickler(BytesIO(data))
    if typed_views:
        arrays = list(buffers)

        def resolve(key):
            index, dtype = key
            if index is None:
                return dtype  # A masked array's worker-side option dictionary.
            array = arrays[index]
            if array.dtype is not dtype:
                arrays[index] = array = array.view(dtype)
            return array

        stream.persistent_load = resolve
    else:
        stream.persistent_load = buffers.__getitem__
    value = stream.load()
    return _RestoredFoldTarget(value, stream.load(), layout) if layout is not None else value


_RestoredFoldTarget = namedtuple('_RestoredFoldTarget', 'value labels layout')
_FoldClassSources = namedtuple('_FoldClassSources', 'arrays uncertain kinds replacement', defaults=(None,))


def _dateutil_zone_kind(kind):
    tz = modules.get('dateutil.tz')
    implementation = modules.get('dateutil.tz.tz')
    if type(tz) is ModuleType and type(implementation) is ModuleType:
        for name in ('tzutc', 'tzoffset', 'tzfile', 'tzlocal'):
            if kind is vars(tz).get(name) and kind is vars(implementation).get(name):
                return name
        bundled = modules.get('dateutil.zoneinfo')
        if (type(bundled) is ModuleType and kind is vars(bundled).get('tzfile')
                and kind.__bases__ == (vars(implementation).get('tzfile'),)
                and vars(implementation).get('tzfile') is vars(tz).get('tzfile')):
            return 'tzfile'
    return None


def _native_label_reducer(kind, *, extra_metaclass=None, require_reference=True):
    """Check process reducer overrides and, when needed, by-reference class transfer."""
    if (type(kind) is not type and type(kind) is not extra_metaclass and kind is not Fraction and _dateutil_zone_kind(kind) is None
            or any(kind is cls for cls in registered_reducers)):
        return False
    # An interactive or by-value class can itself emit arbitrary captured
    # objects. Leave that complete class definition to the guarded pickler.
    if require_reference:
        if type(kind.__module__) is not str or type(kind.__qualname__) is not str:
            return False
        module = modules.get(kind.__module__)
        if (type(module) is not ModuleType or kind.__module__ == '__main__'
                or vars(module).get(kind.__qualname__) is not kind):
            return False
    loky = modules.get('joblib.externals.loky.backend.reduction')
    if any(kind is cls for cls in getattr(loky, '_dispatch_table', ())):
        return False
    cloud = getattr(loky, 'cloudpickle', None)
    cloud_reducers = getattr_static(getattr(cloud, 'CloudPickler', None), '_dispatch_table', None)
    if type(cloud_reducers) is not dict or any(kind is cls for cls in cloud_reducers):
        return False
    if not require_reference:
        return True
    by_value = getattr(cloud, 'list_registry_pickle_by_value', None)
    return callable(by_value) and not any(kind.__module__ == name or kind.__module__.startswith(name + '.')
                                          for name in by_value())


def _passive_target_class(kind):
    """Whether native instance state can be inspected without application hooks."""
    if type(kind) is not type:
        return False
    if issubclass(kind, (np.str_, np.bytes_)):
        if not _supports_numpy_text_class(kind):
            return False
        base = np.str_ if issubclass(kind, np.str_) else np.bytes_
    else:
        base = kind.__base__
        if base is not object and base is not str and base is not bytes and base is not int:
            return False
        hooks = ('__new__', '__reduce__', '__reduce_ex__', '__getstate__', '__setstate__',
                 '__getnewargs__', '__getnewargs_ex__', '__getattribute__', '__getattr__')
        if any(getattr_static(kind, name, _MISSING) is not getattr_static(base, name, _MISSING)
               for name in hooks):
            return False
    slotnames = set()
    for cls in kind.__mro__:
        if cls is base:
            break
        members = vars(cls)
        if '__dict__' in members and type(members['__dict__']) is not GetSetDescriptorType:
            return False
        slots = members.get('__slots__', ())
        if type(slots) is str:
            slots = (slots,)
        if type(slots) not in (tuple, list) or any(
                type(name) is not str or name not in ('__dict__', '__weakref__')
                and type(members.get(name)) is not MemberDescriptorType for name in slots):
            return False
        slotnames.update(name for name in slots if name not in ('__dict__', '__weakref__'))
    cached = vars(kind).get('__slotnames__', _MISSING)
    if cached is not _MISSING and (type(cached) is not list or any(type(s) is not str for s in cached)
                                    or set(cached) != slotnames):
        return False
    return True


def _dateutil_stock_hooks(kind, owners):
    """Check the actual methods, including a bundled class's inherited TZif reducer."""
    if any(getattr_static(kind, hook, _MISSING) is not _MISSING for hook in
           ('__getattr__', '__getnewargs__', '__getnewargs_ex__', '__getinitargs__')):
        return False
    for name in ('__reduce__', '__reduce_ex__', '__getstate__', '__setstate__'):
        method = getattr_static(kind, name, _MISSING)
        if method is getattr_static(object, name, _MISSING):
            continue
        if type(method) is not FunctionType or not any(
                method.__globals__ is vars(modules[owner.__module__])
                and method.__code__.co_qualname == owner.__qualname__ + '.' + name for owner in owners):
            return False
    return True


def _legacy_dateutil_record(value):
    """The older TZif format pickles these records, including their individual slots."""
    kind = type(value)
    module = modules.get('dateutil.tz.tz')
    if (type(module) is not ModuleType or kind is not vars(module).get('_ttinfo')
            or getattr_static(kind, '__getattribute__') is not object.__getattribute__
            or getattr_static(kind, '__new__') is not object.__new__
            or getattr_static(kind, '__setattr__') is not object.__setattr__
            or not _dateutil_stock_hooks(kind, (kind,))):
        return None
    slots = vars(kind).get('__slots__')
    if type(slots) not in (list, tuple):
        return None
    result = []
    for name in slots:
        if type(name) is not str:
            return None
        field = vars(kind).get(name)
        if type(field) is not MemberDescriptorType or field.__objclass__ is not kind or field.__name__ != name:
            return None
        try:
            result.append(field.__get__(value))
        except AttributeError:
            pass  # The stock reduction writes None for an uninitialized slot.
    return result


def _dateutil_zone_parts(value):
    """State of the installed dateutil parser, fixed-offset and TZif reductions."""
    kind = type(value)
    name = _dateutil_zone_kind(kind)
    if name is None:
        return None
    if getattr_static(kind, '__getattribute__') is not tzinfo.__getattribute__:
        return None
    attrs = object.__getattribute__(value, '__dict__')
    if type(attrs) is not dict or any(type(key) is not str or key.startswith('__') for key in attrs):
        return None
    # Custom reductions may produce objects absent from the instance fields.
    # Leave replacements, including instance-level hooks, to the guarded path.
    file_type = vars(modules['dateutil.tz']).get('tzfile') if name == 'tzfile' else None
    owners = (kind, file_type) if file_type is not None and kind is not file_type else (kind,)
    if not _dateutil_stock_hooks(kind, owners):
        return None
    if name == 'tzutc':
        return (attrs,) if not attrs else None
    if name == 'tzoffset':
        if (attrs.keys() == {'_name', '_offset'} and type(attrs['_name']) in (type(None), str)
                and type(attrs['_offset']) is timedelta):
            # Older dateutil versions pickle the instance dictionary itself.
            return (attrs,)
    elif name == 'tzlocal':
        return (attrs,)
    elif name == 'tzfile':
        if file_type.__module__ == 'dateutil.tz.tz':
            # 2.9's actual __reduce_ex__ sends the whole instance dictionary,
            # including for its bundled zoneinfo subclass. Check every entry.
            return (attrs,) if type(attrs.get('_filename')) is str else None
        # TZif readers reconstruct derived transition caches and abbreviations.
        # Certify the fields the stock reducer actually emits, without invoking
        # a timezone method or asking the reducer for a speculative second run.
        fields = getattr_static(kind, '_UNPICKLE_ATTRS', None)
        info = vars(modules[file_type.__module__]).get('_ttinfo')
        entries = attrs.get('_ttinfo_list')
        saved = ('_key', '_filename', '_trans_idx', '_trans_utc', '_isdst', '_tz_str')
        if (type(fields) is not frozenset or any(type(key) is not str for key in fields)
                or not attrs.keys() <= fields or not all(key in attrs for key in saved) or type(entries) is not list
                or type(info) is not type or getattr_static(info, '__getattribute__') is not object.__getattribute__):
            return None
        offset, abbr = (getattr_static(info, field, None) for field in ('utcoff', 'tzname'))
        if (type(offset) is MemberDescriptorType and offset.__objclass__ is info and offset.__name__ == 'utcoff'
                and type(abbr) is MemberDescriptorType and abbr.__objclass__ is info and abbr.__name__ == 'tzname'
                and all(type(entry) is info and type(offset.__get__(entry)) is timedelta
                        and type(abbr.__get__(entry)) is str for entry in entries)):
            # Only derived caches are rebuilt. Check all remaining source
            # fields, including optional original offsets in dateutil 3.
            derived = ('_ttinfo_list', '_fixed_offset', '_trans_local', '_tti_before', '_ttinfos', '_tz_after')
            return tuple(item for key, item in attrs.items() if key not in derived)
    return None


def _standard_label_parts(value):
    """References in exact standard scalar reductions, without invoking application hooks."""
    kind = type(value)
    if kind is Decimal or kind is date or kind is timedelta:
        return ()
    if kind is Fraction:
        parts = value.numerator, value.denominator
        return parts if all(id(type(x)) in _PLAIN_INTEGER_TYPES for x in parts) else None
    if kind is UUID:
        return () if type(value.int) is int and type(value.is_safe) is SafeUUID else None
    if kind is datetime or kind is time:
        return (value.tzinfo,)
    if kind is timezone:
        parts = timezone.__getinitargs__(value)
        return parts if (type(parts[0]) is timedelta and (len(parts) == 1 or type(parts[1]) is str)) else None
    if kind is ZoneInfo:
        return () if type(value.key) is str else None
    if issubclass(kind, tzinfo):
        return _dateutil_zone_parts(value)
    if kind.__module__ == 'dateutil.tz.tz':
        return _legacy_dateutil_record(value)
    pd = modules.get('pandas')
    if pd is not None:
        if kind in (pd.Timedelta, pd.Timestamp, pd.Interval, pd.Period):
            attrs = getattr(value, '__dict__', None)
            if attrs and any(name in attrs for name in ('__reduce__', '__reduce_ex__', '__getstate__')):
                return None
        if kind is pd.Timedelta:
            return ()
        if kind is pd.Timestamp:
            return (value.tzinfo,)
        if kind is pd.Interval:
            return (value.left, value.right, value.closed)
        if kind is pd.Period:
            return (value.freq,)
        # These Period frequencies serialize native count/calendar fields.
        # Other offsets can carry a holiday calendar or application state.
        if (type(kind) is type and kind.__module__ == 'pandas._libs.tslibs.offsets'
                and vars(pd.offsets).get(kind.__name__) is kind):
            if issubclass(kind, pd.offsets.Tick) or kind in (pd.offsets.Week, pd.offsets.MonthEnd,
                                                            pd.offsets.QuarterEnd, pd.offsets.YearEnd):
                return ()
            if kind is pd.offsets.BusinessDay and type(value.offset) is timedelta:
                return (value.offset,)
    return None


def _passive_label_references(label, eligible, known=()):
    """Find ordinary shared state that may travel through the outer joblib memo."""
    if type(label) in (str, bytes, np.str_, np.bytes_):
        return {}
    def policy(kind):
        if id(kind) not in eligible:
            native = _native_label_reducer(kind)
            eligible[id(kind)] = native, native and _passive_target_class(kind)
        return eligible[id(kind)]

    kind = type(label)
    native, passive = policy(kind)
    if not native:
        return None
    parts = _standard_label_parts(label)
    if parts is None:
        if not passive:
            return None
        state = [object.__getstate__(label)]
    else:
        state = list(parts)
    references = {}
    while state:
        item = state.pop()
        key = id(item)
        if key in references or key in known:
            continue
        kind = type(item)
        if (_native_fold_atom(item) and kind not in (bytearray, memoryview, BufferArray)
                and not _boxed_text_scalar(item)):
            if isinstance(item, np.generic) and not policy(kind)[0]:
                return None
            continue
        if kind is dict:
            state.extend(dict.keys(item))
            state.extend(dict.values(item))
        elif kind is list or kind is tuple:
            state.extend(item)
        elif (kind is np.ndarray and item.dtype.kind in 'biufcmM' and item.dtype.metadata is None
              and item.flags.owndata):
            pass
        else:
            parts = _standard_label_parts(item) if policy(kind)[0] else None
            if parts is None:
                return None
            state.extend(parts)
        references[key] = item
    return references


class _FoldLabelReferences:
    """Share passive target objects and check opaque aliases of a selected frozen classifier."""
    def __init__(self, classes, native, target_labels):
        self.labels = {}
        self.state = {}
        self.unresolved = {}
        self.stored = {}
        eligible = {}
        # Passive objects observed in the target itself can share the enclosing
        # joblib memo regardless of where a stock estimator holds those labels.
        unknown = classes is not None and classes.uncertain
        observed = ({key: (() if unknown else None, value) for key, value in target_labels.items()}
                    if target_labels and (native or unknown) else {})
        if classes is not None:
            # Each occurrence belongs to a specific fitted array. Parameter
            # replacements and their constructor templates may both travel.
            positions = {}
            for group, array in classes.arrays.items():
                for index, label in enumerate(np.ndarray.view(array, np.ndarray)):
                    if type(label) in (str, bytes, np.str_, np.bytes_) or _needs_outer_pickle(label):
                        slots = positions.setdefault(id(label), [])
                        slots.append((group, index))
                        observed[id(label)] = slots, label
        for key, (index, label) in observed.items():
            references = _passive_label_references(label, eligible, self.state) if native else None
            if references is not None or index is not None:
                self.labels[key] = index, label, references is not None
            if references:
                self.state.update(references)

    def reference(self, item):
        label = item.value if type(item) is _StoredText else item
        match = self.labels.get(id(label))
        if match is not None:
            index, original, native = match
            if native:
                return _stored_value(original, self.stored)
            if index is not None and not _native_fold_atom(original):
                self.unresolved[id(item)] = index, item
        return self.state.get(id(item), _MISSING)


class _WorkerFoldArgument:
    def __init__(self, original, worker_value, portable, *, native_buffers=False, frozen_classes=None,
                 native_labels=False, target_labels=None, set_backend=None, prepare_buffer=None):
        self.original = original
        self.worker_value = worker_value
        self.portable = portable
        self.native_buffers = native_buffers
        self.frozen_classes = (_FoldClassSources({(): frozen_classes}, False, ()) if isinstance(frozen_classes, np.ndarray)
                               else frozen_classes)
        self.native_labels = native_labels
        self.target_labels = target_labels
        self.set_backend = set_backend
        self.prepare_buffer = prepare_buffer

    def __reduce_ex__(self, protocol):
        return self._worker_reduction(protocol)

    def _worker_reduction(self, protocol, share_text=False):
        if self.portable:
            try:
                buffers = [] if self.native_buffers else None
                frozen = None
                if self.frozen_classes is not None or self.native_labels and self.target_labels:
                    frozen = _FoldLabelReferences(self.frozen_classes, self.native_labels, self.target_labels)
                    data = _portable_fold_pickle(self.worker_value, protocol, buffers, frozen, False, share_text)
                elif self.set_backend is not None and _fold_serializer(self.set_backend, dispatch=True)[0] == 'native':
                    data = _portable_fold_pickle(self.worker_value, protocol, buffers, None, True, share_text)
                else:
                    data = _portable_fold_pickle(self.worker_value, protocol, buffers, None, False, share_text,
                                                 self.prepare_buffer)
            except _OpaqueFoldText as error:
                # A backend which ultimately executes locally never needs
                # this conversion. On a real transfer send only the refusal
                # and surface it outside sklearn's per-fit scoring policy.
                return type(error), error.args
            if frozen is not None and frozen.unresolved:
                from ._process_frozen import standard_layout
                paths = {path: len(array) for path, array in self.frozen_classes.arrays.items()}
                trusted = (self.native_labels and not self.frozen_classes.uncertain
                           and standard_layout(self.frozen_classes.kinds))
                projected = self.frozen_classes.replacement
                if not self.native_labels and any(key[:1] == ('selected',) for key in paths):
                    projected = None
                layout = paths, trusted, projected
                return _restore_fold_buffers, (data, tuple(buffers), layout)
            if self.prepare_buffer is not None:
                return _restore_fold_buffers, (data, tuple(buffers), None, True)
            return (_restore_fold_buffers, (data, tuple(buffers))) if buffers else (loads, (data,))
        return _as_is, (self.worker_value,)


def _run_process_fold(payload):
    if type(payload) is _OpaqueFoldText:
        raise payload
    if type(payload) is _WorkerFoldArgument:  # Joblib selected an in-process fallback.
        payload = payload.original
    function, X, y, args = payload
    return function(X, y, *args)


def _fold_layout_view(storage, shape, strides, offset, width):
    view = np.ndarray(shape, dtype=f'V{width}', buffer=storage, offset=offset, strides=strides)
    if type(storage) is np.memmap:
        # Attach the file and mode of the buffer that owns these worker bytes.
        view = view.view(np.memmap)
        view.__array_finalize__(storage)
    return view


def _fill_fold_layout(storage, values, strides, offset):
    view = _fold_layout_view(storage, values.shape, strides, offset, values.itemsize)
    view[...] = values
    return storage


def _restore_strided_fold_buffer(packet, shape, strides, offset, span, width, packed, writable):
    if packed:
        # Only the logical elements crossed the queue. NumPy zero-initializes
        # gaps without reading unrelated data from the caller's backing array.
        storage = _fill_fold_layout(np.zeros(span, dtype=np.uint8), packet, strides, offset)
        if not packet.flags.writeable:
            storage.setflags(write=False)
    else:
        storage = packet
    view = _fold_layout_view(storage, shape, strides, offset, width)
    if not writable:
        view.setflags(write=False)
    return view


class _StridedFoldBuffer:
    def __init__(self, array):
        # Reduction order can change when NumPy packs a strided calibration
        # table in C order. Keep positive, negative and broadcast strides.
        self.shape, self.strides = array.shape, array.strides
        self.width, self.writable = array.itemsize, array.flags.writeable
        distances = [(size - 1) * stride for size, stride in zip(array.shape, array.strides)]
        self.offset = -sum(min(0, step) for step in distances)
        self.span = self.offset + sum(max(0, step) for step in distances) + self.width
        root = _backing_memmap(array)
        if (type(root) is np.memmap and _map_mode_text(root.mode) in ('r', 'r+', 'w+')
                and (root.flags.c_contiguous or root.flags.f_contiguous)
                and not root.dtype.hasobject):
            # Joblib reopens the existing file. Even a widely spaced slice
            # can retain its strides without transferring or allocating gaps.
            backing = root.ravel(order='K').view(np.uint8)
            start = array.ctypes.data - backing.ctypes.data - self.offset
            if 0 <= start <= backing.size - self.span:
                self.packet = backing[start:start + self.span]
                self.packed = False
                return
        distinct = tuple(slice(0, 1) if stride == 0 else slice(None) for stride in array.strides)
        values = array[distinct].view(f'V{self.width}')
        # Share one staged buffer when the gaps cost at most the size of the
        # values. For widely separated slices, send only the selected elements.
        self.packed = self.span > 2 * values.nbytes
        if self.packed:
            self.packet = np.array(values, order='C', copy=True)
        else:
            self.packet = _fill_fold_layout(np.zeros(self.span, dtype=np.uint8), values,
                                            self.strides, self.offset)

    def __reduce__(self):
        return (_restore_strided_fold_buffer, (self.packet, self.shape, self.strides, self.offset,
                                               self.span, self.width, self.packed, self.writable))


def process_fold_calls(function, X, y, fold_args):
    """Yield delayed calls to `function(X, y, *args)` for sklearn's loky Parallel.

    Each item of `fold_args` supplies one call's positional arguments. Supply
    indexable training data, keep them fixed until Parallel finishes, and
    perform row selection inside the function. The function, data and arguments
    travel in a single pickle graph per task, including boxed NumPy text and
    privately edited numerical mappings in estimator state. Repeated references
    to the same object share its pickle memo. Distinct NumPy views can acquire
    separate storage in another process. Plain numeric and fixed-width text
    buffers use joblib's native transport after any necessary mapping snapshot.
    Strided numeric and fixed-width text arrays keep their iteration layout.
    In-memory object arrays retain their strides when their elements fit a
    typed storage layout. Other object views use NumPy's compact iteration order.
    Variable-width NumPy strings use compact typed storage in physical axis
    order, retaining reversed and broadcast axes.
    For a widely spaced view backed by ordinary memory or a private mapping,
    each worker needs enough address space for the span between its elements.
    Use a serial call if that span is too large to reconstruct.
    Stock NumPy masked arrays, masked records, matrices and record arrays
    retain their values and instance state, with mapping fields local to the worker.

    This prepares caller-to-worker arguments. Results use the executor's
    normal return transport. Custom objects retain their own pickle behavior.
    Mapped object pointers require owning arrays. Use ordinary text labels
    or a serial call when a NumPy text subclass cannot be reconstructed.
    Use a serial call for data that must share live state with the caller.
    """
    from sklearn.utils.parallel import delayed

    # Reuse each snapshot or untyped view throughout the stage, so joblib can
    # memmap a large input once across all its fits.
    snapshots = {}

    def prepare_buffer(array, *, plain_view=False):
        key = id(array)
        if key in snapshots:
            return snapshots[key][1]
        if plain_view:
            base = array.base
            if (type(base) in (np.ndarray, np.memmap) and array.dtype is base.dtype
                    and array.shape == base.shape and array.strides == base.strides
                    and array.ctypes.data == base.ctypes.data):
                return base
            prepared = np.asarray(array)
        elif not array.flags.c_contiguous and not array.flags.f_contiguous:
            prepared = _StridedFoldBuffer(array)
        else:
            # Keep scientific metadata in the argument pickle so its references
            # share that memo. A raw view also prevents opposite-endian buffers
            # from being byteswapped by NumPy when they cross the joblib queue.
            transport = array
            if not array.dtype.isnative or array.dtype.metadata is not None or array.dtype.fields is not None:
                transport = array.view(np.dtype(f'V{array.itemsize}'))
            prepared = _parallel_search_input(transport, _UNVERIFIED_EXECUTOR)
        if prepared is not array:
            snapshots[key] = array, prepared
        return prepared

    for args in fold_args:
        call = function, X, y, tuple(args)
        payload = _WorkerFoldArgument(call, call, True, native_buffers=True, prepare_buffer=prepare_buffer)
        yield delayed(_run_process_fold)(payload)


def _call_with_fold_arguments(function, estimator, X, y, *args, **kwargs):
    # A process-capable backend can execute the original task inline. That
    # call sees the original pandas objects and scalar types, as does refit.
    def local(value):
        if type(value) is _OpaqueFoldText:
            raise value
        if type(value) is _RestoredFoldTarget:
            return value.value
        return value.original if type(value) is _WorkerFoldArgument else value

    if type(y) is _RestoredFoldTarget:
        from ._process_frozen import checked_fold
        function = checked_fold(function, y.labels, y.layout, estimator, kwargs.get('parameters'))
    X, y = local(X), local(y)
    for key in ('fit_params', 'score_params'):
        params = kwargs.get(key)
        if type(params) is dict and any(type(v) in (_WorkerFoldArgument, _OpaqueFoldText, _RestoredFoldTarget)
                                        for v in params.values()):
            kwargs[key] = {k: local(v) for k, v in params.items()}
    return function(estimator, X, y, *args, **kwargs)


def _frozen_fold_classes(estimator, parameters=None):
    """Record candidate class arrays only when sklearn's frozen wrapper is in use."""
    frozen = getattr(modules.get('sklearn.frozen'), 'FrozenEstimator', None)
    pipeline = getattr(modules.get('sklearn.pipeline'), 'Pipeline', MetaEstimatorMixin)
    if frozen is None or not issubclass(type(estimator), (frozen, MetaEstimatorMixin, pipeline)):
        return None
    from ._process_frozen import class_sources
    return class_sources(estimator, parameters)


def _explicit_folds(cv):
    return (isinstance(cv, Iterable) and not isinstance(cv, (Integral, str, bytes))
            and not hasattr(cv, 'split') and not hasattr(cv, 'get_metadata_routing'))


def _inspect_pandas_selector(value, pd, n_jobs, bind=None):
    """Visit an exact Index or Series without replacing its public identity."""
    parents = ()
    if type(value) is pd.Series:
        if bind is not None:
            parents = (value, value._mgr)
        blocks = getattr(value._mgr, 'blocks', ()) if bind is not None else ()
        _parallel_pandas_values(value._values, pd, n_jobs, True, bind, parents + tuple(blocks))
        value = value.index
    _parallel_pandas_index(value, pd, n_jobs, True, bind, parents)


def _stored_fold_items(value):
    # Inspect only stored references, without calling an iterator supplied by
    # a custom container. tuple.__iter__ also covers ordinary named tuples.
    if isinstance(value, tuple):
        return tuple.__iter__(value)
    if isinstance(value, list):
        return list.__iter__(value)
    if isinstance(value, deque):
        return deque.__iter__(value)
    if type(value) in (np.ndarray, np.memmap) and value.dtype == object and value.ndim:
        return iter(value)
    return ()


def _reject_mapped_fold_pair(pair, n_jobs):
    _reject_mapped_objects(pair, n_jobs)
    pd = modules.get('pandas')
    for row in _stored_fold_items(pair):
        if pd is not None and (type(row) is pd.Index or type(row) is pd.Series):
            _inspect_pandas_selector(row, pd, n_jobs)
        else:
            _reject_mapped_objects(row, n_jobs)


def _reject_mapped_fold_contents(cv, n_jobs, checked_pairs=()):
    # Check each container before reading the references it holds.
    _reject_mapped_objects(cv, n_jobs)
    for index, pair in enumerate(_stored_fold_items(cv)):
        if index >= len(checked_pairs) or pair is not checked_pairs[index]:
            _reject_mapped_fold_pair(pair, n_jobs)


def _record_init(self, cv):
    self.cv = list(cv)


def _record_count(self, X=None, y=None, groups=None):
    """Reference for the direct stored-record protocol."""
    return len(self.cv)


def _record_split(self, X=None, y=None, groups=None):
    """Reference for the direct stored-record protocol."""
    for train, test in self.cv:
        yield train, test


# These public splitters generate their own indices. A new sklearn wrapper
# for supplied records needs qualification even if it becomes a public class.
_GENERATED_CV = {
    name: vars(model_selection).get(name) for name in (
        'BaseCrossValidator', 'BaseShuffleSplit', 'GroupKFold', 'GroupShuffleSplit',
        'KFold', 'LeaveOneGroupOut', 'LeaveOneOut', 'LeavePGroupsOut', 'LeavePOut',
        'PredefinedSplit', 'RepeatedKFold', 'RepeatedStratifiedKFold', 'ShuffleSplit',
        'StratifiedGroupKFold', 'StratifiedKFold', 'StratifiedShuffleSplit', 'TimeSeriesSplit',
    )
}


def _stored_cv(cv):
    """Recognize prechecked records without constructing or iterating a splitter."""
    has_count = False
    for cls in type.__getattribute__(type(cv), '__mro__'):
        namespace = type.__getattribute__(cls, '__dict__')
        has_count |= 'get_n_splits' in namespace
        module = namespace.get('__module__')
        if type(module) is str and module.startswith('sklearn.'):
            # Stop at the nearest sklearn owner. KFold, for example, also
            # has a private base, but a user's KFold subclass generates rows.
            if _GENERATED_CV.get(type.__getattribute__(cls, '__name__')) is not cls:
                return (getattr_static(cls, 'get_n_splits', None) is not None
                        and getattr_static(cls, 'split', None) is not None)
            if cls is type(cv):
                return False
            break
    # An external wrapper can implement the same stored count and split,
    # including on a public sklearn base. Its constructor is qualified
    # separately before copying any records.
    if not has_count:
        return False
    count = getattr_static(cv, 'get_n_splits', None)
    split = getattr_static(cv, 'split', None)
    return (type(count) is FunctionType and type(split) is FunctionType
            and _record_field(None, count.__code__, split.__code__) is not None)


def _record_field(init, count, split):
    # Compare code produced by this interpreter. Only a uniform field rename
    # can vary. In particular a constructor can normalize just mapped inputs
    # or retain a second record graph only for a particular fold count.
    if len(split.co_names) != 1:
        return None
    field, = split.co_names
    methods = ((count, _record_count), (split, _record_split))
    if init is not None:
        methods += ((init, _record_init),)
    for code, reference in methods:
        expected = reference.__code__
        if (code.co_argcount != expected.co_argcount or code.co_kwonlyargcount or code.co_posonlyargcount
                or code.co_code != expected.co_code or code.co_consts[1:] != expected.co_consts[1:]
                or code.co_names != tuple(field if name == 'cv' else name for name in expected.co_names)
                or code.co_freevars or code.co_cellvars or code.co_exceptiontable != expected.co_exceptiontable):
            return None
    return field


_direct_record_field = lru_cache(maxsize=8)(_record_field)


def _unfamiliar_splitter(cv):
    cls = type(cv)
    # PredefinedSplit can itself be loaded from a copy-on-write joblib file.
    # Its generated rows are owning arrays, but split() still reads test_fold.
    return ((cls is _GENERATED_CV['PredefinedSplit']
             or _GENERATED_CV.get(type.__getattribute__(cls, '__name__')) is not cls)
            and getattr_static(cv, 'split', None) is not None)


def _needs_splitter_check(cv, *, selected=False):
    if _unfamiliar_splitter(cv):
        return True
    cls = type(cv)
    if (cv is None or issubclass(cls, Integral)
            or _GENERATED_CV.get(type.__getattribute__(cls, '__name__')) is cls):
        return False
    # A checked splitter or evaluate_candidates override already passed
    # sklearn's selection. It can forward split without a static method.
    if selected or getattr_static(cls, '__getattr__', None) is not None:
        return True
    lookup = getattr_static(cls, '__getattribute__', None)
    # A public replacement may not have been selected. Recognize a custom
    # lookup without calling it, including one defined by an extension.
    for base in type.__getattribute__(cls, '__mro__'):
        namespace = type.__getattribute__(base, '__dict__')
        if namespace.get('__getattribute__', _MISSING) is lookup:
            return (type.__getattribute__(base, '__module__') != 'builtins'
                    and base not in (np.ndarray, np.memmap, deque))
    return False


def _plain_cv_delegate(value):
    # Native instance storage accounts for a plain delegate with normal
    # object reduction. An extension object or a custom reduction can
    # send additional state that is invisible to this traversal.
    cls = type(value)
    return (getattr_static(cls, '__new__') is object.__new__
            and getattr_static(cls, '__reduce__') is object.__reduce__
            and getattr_static(cls, '__reduce_ex__') is object.__reduce_ex__
            and getattr_static(cls, '__getstate__', None) is object.__getstate__
            and getattr_static(cls, '__setstate__', None) is None
            and getattr_static(cls, '__getnewargs__', None) is None
            and getattr_static(cls, '__getnewargs_ex__', None) is None)


def _checked_fold_field(wrapper):
    """Recognize the exact three-method protocol on the actual checked wrapper."""
    cls = type(wrapper)
    if (getattr_static(cls, '__getattribute__') is not object.__getattribute__
            or getattr_static(cls, '__setattr__') is not object.__setattr__
            or getattr_static(cls, '__new__') is not object.__new__
            or any(vars(base).get('__slots__') for base in cls.__mro__)):
        return None
    init, count, split = (getattr_static(wrapper, name, None)
                          for name in ('__init__', 'get_n_splits', 'split'))
    if not all(type(method) is FunctionType for method in (init, count, split)):
        return None
    if (init.__globals__.get('list', init.__builtins__.get('list')) is not list
            or count.__globals__.get('len', count.__builtins__.get('len')) is not len):
        return None
    field = _direct_record_field(init.__code__, count.__code__, split.__code__)
    dictionary = getattr_static(wrapper, '__dict__', None)
    if (field is not None and getattr_static(cls, field, _MISSING) is _MISSING
            and type(dictionary) is GetSetDescriptorType and field in dictionary.__get__(wrapper)):
        return field
    return None


_UNKNOWN_FOLD_STORAGE = ('Cannot verify the stored records of this scikit-learn splitter for '
                         'process workers. Fit with n_jobs=1 or a threading backend.')


def _checked_fold_records(wrapper, field):
    state = getattr(wrapper, '__dict__', None)
    if type(state) is dict and field is not None and field in state:
        return state[field]
    raise ValueError(_UNKNOWN_FOLD_STORAGE)


def _check_record_metadata(wrapper, records, n_jobs, search, pairs=()):
    # A pre-checked instance might have been constructed by a different
    # implementation. Retained source folds can be distinct from the records
    # read by its current split. Preserve stock metadata and its real aliases.
    state = vars(wrapper)
    if len(state) <= 1:
        return
    seen = {id(wrapper), id(search), id(records)}
    _reject_mapped_objects(records, n_jobs)
    for pair in _stored_fold_items(records):
        seen.add(id(pair))
        _reject_mapped_objects(pair, n_jobs)
        seen.update(id(row) for row in _stored_fold_items(pair))
    seen.update(id(row) for pair in pairs for row in pair)
    _check_plain_fold_state([state], seen, _UNKNOWN_FOLD_STORAGE)


def _fold_instance_state(value, guidance, container_base=None):
    # Native descriptors expose physical storage without calling user lookup
    # or iteration. A container subclass also has to account for everything
    # it adds to the native class, including additional reduction hooks.
    for cls in type.__getattribute__(type(value), '__mro__'):
        namespace = type.__getattribute__(cls, '__dict__')
        if cls is container_base:
            container_base = None
        for name, member in namespace.items():
            if name == '__dict__':
                if type(member) not in (GetSetDescriptorType, MemberDescriptorType):
                    raise ValueError(guidance)
                yield member.__get__(value)
            elif type(member) is MemberDescriptorType and '__slots__' in namespace:
                try:
                    yield member.__get__(value)
                except AttributeError:
                    pass  # Unset native slot.
            elif container_base is not None and not (
                    name == '__weakref__' and type(member) is GetSetDescriptorType):
                # Plain class metadata is inspectable. Methods, descriptors
                # and other opaque additions will decline the whole graph.
                yield member


def _check_plain_splitter_state(wrapper, guidance=_UNKNOWN_FOLD_STORAGE, search=None, *, seen=None, visit=None):
    if seen is None:
        seen = set()
    seen.update((id(wrapper), id(search)))
    _check_plain_fold_state(list(_fold_instance_state(wrapper, guidance)),
                            seen, guidance, visit)


def _check_plain_fold_state(pending, seen, guidance, visit=None):
    """Prove every unbound node is safe for native transport, or decline the graph."""
    while pending:
        item = pending.pop()
        if id(item) in seen:
            continue
        seen.add(id(item))
        if visit is not None and visit(item, pending):
            continue
        kind = type(item)
        if type(kind) is not type:
            raise ValueError(guidance)
        if item is None or kind in (object, int, float, complex, bool, str, bytes, range):
            continue
        if issubclass(kind, np.generic):
            dtype = np.generic.dtype.__get__(item)
            if dtype.type is kind and dtype.kind in 'biufc' and dtype.metadata is None:
                continue
            raise ValueError(guidance)
        if kind is np.ndarray:
            if item.dtype.metadata is not None:
                raise ValueError(guidance)
            if item.dtype == object:
                # A view's backing allocation does not establish which bytes
                # hold initialized Python references. Inspect only the exact
                # array's own ordinary, aligned object slots.
                flags = item.flags
                if (item.base is not None or not flags.owndata or not flags.aligned
                        or not (flags.c_contiguous or flags.f_contiguous)):
                    raise ValueError(guidance)
                pending.extend(item.flat)
            elif item.dtype.kind not in 'biufc' or _backing_memmap(item) is not None:
                raise ValueError(guidance)
            continue
        if kind is SimpleNamespace:
            pending.extend(_fold_instance_state(item, guidance))
            continue
        if issubclass(kind, dict):
            pending.extend(dict.keys(item))
            pending.extend(dict.values(item))
            base = OrderedDict if issubclass(kind, OrderedDict) else dict
        else:
            base = next((cls for cls in (list, tuple, deque, set, frozenset) if issubclass(kind, cls)), None)
            if base is None:
                raise ValueError(guidance)
            pending.extend(base.__iter__(item))
        # OrderedDict has an instance dictionary. The other exact native
        # shells have no additional user storage. Subclasses may add both
        # attributes and slots, independent of their stored entries.
        if kind is not base or base is OrderedDict:
            pending.extend(_fold_instance_state(item, guidance, base))


_SPLITTER_RNG_TYPES = tuple(
    vars(np.random)[name] for name in (
        'RandomState', 'Generator', 'SeedSequence', 'MT19937', 'PCG64', 'PCG64DXSM', 'Philox', 'SFC64',
    ) if type(vars(np.random).get(name)) is type
)


def _numpy_rng_global(value):
    module = getattr(value, '__module__', None)
    if type(module) is not str or not (module == 'numpy.random' or module.startswith('numpy.random.')):
        return False
    name = getattr(value, '__name__', None)
    owner = modules.get(module)
    return (owner is not None and type(name) is str and vars(owner).get(name) is value
            and getattr(value, '__qualname__', None) == name)


def _splitter_rng_state(rng, reductions):
    # Inspect exactly what NumPy will serialize. Earlier releases reconstruct
    # from a name and state. Later releases also send the generator and seed.
    reduced = rng.__reduce_ex__(HIGHEST_PROTOCOL)
    if (type(reduced) is not tuple or len(reduced) != 3 or type(reduced[1]) is not tuple
            or not _numpy_rng_global(reduced[0])):
        raise ValueError(_UNKNOWN_FOLD_STORAGE)
    # Some native reductions create temporary state arrays and dictionaries.
    # Keep them alive while the surrounding graph uses their identities.
    reductions.append(reduced)
    for arg in reduced[1]:
        if any(arg is cls for cls in _SPLITTER_RNG_TYPES):
            continue
        if type(arg) is FunctionType and _numpy_rng_global(arg):
            continue
        yield arg
    yield reduced[2]


def _splitter_frame_state(frame, pd):
    # Check the numeric blocks, row/column labels and user metadata that
    # pandas serializes. Index lookup caches do not travel with the axes.
    blocks = getattr(frame._mgr, 'blocks', None)
    metadata = frame._metadata
    if (blocks is None or type(metadata) is not list
            or any(type(key) is not str or key not in vars(frame) for key in metadata)):
        raise ValueError(_UNKNOWN_FOLD_STORAGE)
    for block in blocks:
        values = block.values
        if type(values) not in (np.ndarray, np.memmap) or values.dtype.kind not in 'biufc':
            raise ValueError(_UNKNOWN_FOLD_STORAGE)
        yield values
        placement = getattr(getattr(block, 'mgr_locs', None), 'indexer', _MISSING)
        if placement is _MISSING:
            raise ValueError(_UNKNOWN_FOLD_STORAGE)
        if type(placement) is slice:
            yield from (placement.start, placement.stop, placement.step)
        else:
            yield placement
    for axis in (frame.index, frame.columns):
        if type(axis) is pd.RangeIndex:
            yield from (axis.start, axis.stop, axis.step)
        elif type(axis) is pd.Index:
            labels = axis._data
            if type(labels) is pd.arrays.StringArray:
                labels = labels._ndarray
            yield labels
        else:
            raise ValueError(_UNKNOWN_FOLD_STORAGE)
        yield axis.name
    yield frame.flags.allows_duplicate_labels
    yield from (item for key, item in vars(frame).items() if key not in ('_mgr', '_flags', '_item_cache'))


def _check_external_splitters(splitters, search, bind_array, records=(), prepared=(), *, backend,
                              native_fallback=False):
    """Check retained inputs even when public split() returns detached copies."""
    pd = modules.get('pandas')
    seen = {id(search), *prepared}
    rng_reductions = []

    def visit(value, pending):
        kind = type(value)
        if kind is np.ndarray or kind is np.memmap:
            return bind_array(value)
        if type(kind) is type and kind in _SPLITTER_RNG_TYPES:
            pending.extend(_splitter_rng_state(value, rng_reductions))
            return True
        if pd is not None and kind is pd.DataFrame:
            pending.extend(_splitter_frame_state(value, pd))
            return True
        # RepeatedKFold and RepeatedStratifiedKFold store a public class as
        # their split factory. Workers import the same class by name.
        if value is _GENERATED_CV['KFold'] or value is _GENERATED_CV['StratifiedKFold']:
            return True
        if kind is type and vars(builtins).get(type.__getattribute__(value, '__name__')) is value:
            # A standard annotation such as int is imported by name.
            return True
        if pd is not None and (kind is pd.Index or kind is pd.RangeIndex or kind is pd.Series):
            # Compact RangeIndex metadata and ordinary numeric selectors are
            # fully inspectable. Include labels, names and user metadata.
            state = vars(value)
            if kind is pd.Series:
                values = value._values
                if type(values) not in (np.ndarray, np.memmap):
                    raise ValueError(_UNKNOWN_FOLD_STORAGE)
                pending.extend((values, value.index, value.name))
                internal = ('_mgr', '_flags')
            else:
                pending.append(value.name)
                internal = ('_references',)
                data = state.get('_data')
                if type(data) is np.ndarray and data.dtype.kind in 'biufc' and data.dtype.metadata is None:
                    # Index.to_numpy can cache the exact backing array dtype.
                    seen.add(id(data.dtype))
            pending.extend(item for name, item in state.items() if name not in internal)
            return True
        if _GENERATED_CV.get(type.__getattribute__(kind, '__name__')) is kind:
            # A custom splitter can delegate to a standard generator.
            pending.extend(_fold_instance_state(value, _UNKNOWN_FOLD_STORAGE))
            return True
        if _plain_cv_delegate(value):
            if native_fallback or not _needs_splitter_check(value):
                # Ordinary configuration records, including sklearn's routing
                # requests, use dictionary and slot storage like delegates.
                if (type(kind) is not type or kind is object
                        or getattr_static(kind, '__getattribute__') is not object.__getattribute__
                        or not native_fallback and _joblib_queue(backend) is None
                        or _custom_search_reducer(backend, kind, native_fallback=native_fallback)):
                    return False
                # A locally defined class can travel with the instance. Check
                # its data attributes as well. Code captures have the same
                # owning-array requirement as custom split methods.
                for cls in type.__getattribute__(kind, '__mro__'):
                    if cls is object:
                        break
                    for name, member in type.__getattribute__(cls, '__dict__').items():
                        if (name not in ('__dict__', '__weakref__') and type(member) not in (
                                FunctionType, staticmethod, classmethod, property, MemberDescriptorType)):
                            pending.append(member)
            pending.extend(_fold_instance_state(value, _UNKNOWN_FOLD_STORAGE))
            return True
        return False

    for cv in splitters:
        if id(cv) in seen:
            continue
        if getattr_static(cv, 'split', None) is None and not _plain_cv_delegate(cv):
            raise ValueError(_UNKNOWN_FOLD_STORAGE)
        _check_plain_splitter_state(cv, search=search, seen=seen, visit=visit)
    _check_plain_fold_state(list(records), seen, _UNKNOWN_FOLD_STORAGE, visit)


def _check_unadapted_folds(cv, n_jobs, search=None, *, backend=None):
    """Verify stored folds without consuming an iterator or changing search.cv."""
    guidance = ('This scikit-learn/joblib search implementation cannot prepare these '
                'folds for process workers. Use owning numeric fold arrays in a list '
                'or tuple, or run the search with n_jobs=1.')
    if _GENERATED_CV.get(type.__getattribute__(type(cv), '__name__')) is type(cv):
        # Native evaluation leaves the selected serializer in charge. Ordinary
        # records need no queue adapter, but their full stored graph, including
        # group-routing requests, must still be safe to send to workers.
        def native_array(array):
            return (array.dtype.kind in 'biufc' and array.dtype.metadata is None
                    and not _needs_process_snapshot(array, _UNVERIFIED_EXECUTOR))

        _check_external_splitters((cv,), search, native_array, backend=backend, native_fallback=True)
        return
    if _stored_cv(cv):
        # With no worker adapter we cannot verify the emitted task indices.
        # Reject a private mapping anywhere in the wrapper's plain state,
        # including a stale secondary record list that a scorer could read.
        _check_plain_splitter_state(cv, guidance, search)
        field = _checked_fold_field(cv)
        if field is None:
            raise ValueError(guidance)
        cv = _checked_fold_records(cv, field)
    if cv is None or isinstance(cv, Integral):
        return

    def check_array(array):
        _reject_mapped_objects(array, n_jobs)
        if _needs_process_snapshot(array, n_jobs):
            raise ValueError(guidance)

    if type(cv) in (np.ndarray, np.memmap) and not cv.dtype.hasobject:
        check_array(cv)
        return
    if type(cv) not in (list, tuple):
        raise ValueError(guidance)
    for pair in cv:
        if type(pair) in (np.ndarray, np.memmap) and not pair.dtype.hasobject:
            check_array(pair)
            continue
        if type(pair) not in (list, tuple):
            raise ValueError(guidance)
        for row in pair:
            if type(row) in (np.ndarray, np.memmap) and not row.dtype.hasobject:
                check_array(row)
            elif type(row) not in (tuple, list) or not all(isinstance(i, Integral) for i in row):
                raise ValueError(guidance)


def _unchanged_checked_pair(pair, train, test, parallel):
    if type(pair) in (tuple, list, deque):
        return len(pair) == 2 and pair[0] is train and pair[1] is test
    if (isinstance(pair, tuple) and type(pair).__iter__ is tuple.__iter__
            and isinstance(getattr(type(pair), '_fields', None), tuple)):
        # Named tuples store the same two references as plain tuples.
        return (tuple.__len__(pair) == 2 and tuple.__getitem__(pair, 0) is train
                and tuple.__getitem__(pair, 1) is test)
    if (type(pair) not in (np.ndarray, np.memmap) or pair.ndim != 2
            or pair.shape[0] != 2 or pair.dtype.hasobject or _needs_process_snapshot(pair, parallel)):
        return False
    # Indexing a numeric matrix creates new row views. Compare their storage
    # descriptions, including offsets and strides, without reading the values.
    return all(type(row) in (np.ndarray, np.memmap)
               and row.__array_interface__ == view.__array_interface__
               for row, view in zip((train, test), pair))


def _direct_cv_property(search):
    return search.cv


def _live_search_cv(search, name, previous, may_change, splits=None):
    """Read a native CV field after split without rebinding a user getter."""
    cls = type(search)
    missing = _MISSING
    value = getattr_static(search, name, missing)
    declared = getattr_static(cls, name, missing)
    if getattr_static(cls, '__getattribute__') is object.__getattribute__:
        if type(declared) is property and value is declared:
            getter = declared.fget
            if type(getter) is FunctionType:
                code = getter.__code__
                if (code.co_code == _direct_cv_property.__code__.co_code and len(code.co_names) == 1
                        and not code.co_exceptiontable and not code.co_freevars):
                    field, = code.co_names
                    value = getattr_static(search, field, missing)
                    declared = getattr_static(cls, field, missing)
        if value is not missing:
            if value is not declared or getattr_static(type(declared), '__get__', None) is None:
                return value
            if type(declared) is MemberDescriptorType:
                return declared.__get__(search)
        elif getattr_static(cls, '__getattr__', missing) is missing:
            return None
    if splits is not None and splits.rows is not None:
        # A custom record can change public state while sklearn unpacks it.
        records = splits.checked_records
        may_change |= (type(records) not in (list, tuple) or
                       any(type(pair) not in (list, tuple, np.ndarray, np.memmap) for pair in records))
    if may_change:
        raise ValueError('Cannot verify dynamically computed CV after a custom splitter runs. '
                         'Use an ordinary CV field, n_jobs=1 or a threading backend.')
    return previous


class _SelectedSplits:
    """Delegate split after the selected override has already been truth-tested."""

    def __init__(self, selected, frame_executor=None, check_state=None):
        self.selected = selected
        self.frame_executor = frame_executor
        self.check_state = check_state

    def split(self, *args, **kwargs):
        if self.frame_executor is not None:
            _parallel_search_features(args[0], self.frame_executor, check_only=True)
        rows = self.selected.split(*args, **kwargs)
        if self.check_state is not None:
            # Both supported evaluators collect the split before dispatch. A
            # generator can retain new state even after its last yield.
            if type(self.selected) is not _ProcessSplits:
                rows = list(rows)
            self.check_state(rows)
        return rows


@lru_cache(maxsize=8)
def _joblib_methods(cls):
    # Only joblib's known classes are cached, never a user subclass.
    return frozenset(name for base in cls.__mro__ for name, value in vars(base).items()
                     if callable(value) or isinstance(value, (staticmethod, classmethod, property)))


def _joblib_queue(backend):
    """Return the expected backend, pool and live queue for joblib's process transports."""
    loky = isinstance(backend, LokyBackend)
    if loky:
        backend_type, pool_name, queue_name = LokyBackend, '_workers', '_call_queue'
        pool_type = getattr(modules.get('joblib.executor'), 'MemmappingExecutor', None)
        queue_type = getattr(modules.get('joblib.externals.loky.process_executor'), '_SafeQueue', None)
    elif isinstance(backend, MultiprocessingBackend):
        backend_type, pool_name, queue_name = MultiprocessingBackend, '_pool', '_inqueue'
        pool_type = getattr(modules.get('joblib.pool'), 'MemmappingPool', None)
        queue_type = getattr(modules.get('joblib.pool'), 'CustomizablePicklingQueue', None)
    else:
        return None
    if not isinstance(pool_type, type) or not isinstance(queue_type, type):
        return None
    pool = vars(backend).get(pool_name)
    if pool is None:
        return (backend_type, None, None) if type(backend) is backend_type else None
    if getattr_static(backend, pool_name) is not pool:
        return None
    if type(pool) is _SubmissionPool:
        pool = pool.pool
    if type(pool) is not pool_type:
        return None
    queue = vars(pool).get(queue_name)
    if type(queue) is not queue_type or getattr_static(pool, queue_name, _MISSING) is not queue:
        return None
    return backend_type, pool, queue


def _custom_search_reducer(backend, cls, *, native_fallback=False):
    if cls in registered_reducers:
        return True
    if native_fallback:
        # An opaque executor may still inherit explicit joblib configuration.
        # Check its declarations for custom serialization without treating the
        # surrounding context as proof of which backend will submit a job.
        configured = backend
        if configured is None:
            if not safe_backend_lookup():
                return True  # An opaque executor cannot certify its worker reducer here.
            active = getattr(_joblib_parallel, 'get_active_backend', None)
            configured = active()[0] if callable(active) else None
        options = getattr_static(configured, 'backend_kwargs', None)
        if type(options) is dict:
            reducers = options.get('forward_reducers')
            if isinstance(reducers, Mapping) and cls in reducers:
                return True
    transport = _joblib_queue(backend)
    if transport is None and not native_fallback:
        return False
    if transport is not None:
        backend_type, _, queue = transport
        # These hooks run after split collection and can replace the reducer
        # mapping before the batch is sent. Joblib permits a backend without
        # start_call. An instance or subclass can still supply that optional hook.
        for name in ('start_call', 'submit'):
            if getattr_static(backend, name, _MISSING) is not getattr_static(backend_type, name, _MISSING):
                return True
        reducers = getattr_static(queue, '_reducers', None)
        if isinstance(reducers, Mapping) and cls in reducers:
            return True
    if (isinstance(backend, LokyBackend)
            or native_fallback and not isinstance(backend, MultiprocessingBackend)):
        reduction = modules.get('joblib.externals.loky.backend.reduction')
        get_name = getattr(reduction, 'get_loky_pickler_name', None)
        if callable(get_name) and get_name() not in ('cloudpickle', 'pickle'):
            return True
        get_pickler = getattr(reduction, 'get_loky_pickler', None)
        pickler = get_pickler() if callable(get_pickler) else None
        if not callable(get_name) and isinstance(pickler, type):
            cloud = getattr(getattr(reduction, 'cloudpickle', None), 'CloudPickler', None)
            if pickler.__bases__ not in ((Pickler,), (cloud,)):
                return True
        for table in (getattr(reduction, '_dispatch_table', None), getattr_static(pickler, 'dispatch_table', None)):
            if isinstance(table, Mapping) and cls in table:
                return True
    return False


def _fold_serializer(backend, *, dispatch=False):
    """Distinguish an explicit custom policy from an unrecognized joblib queue."""
    transport = _joblib_queue(backend)
    if transport is None:
        joblib_backend = isinstance(backend, LokyBackend) or isinstance(backend, MultiprocessingBackend)
        return ('unknown' if joblib_backend else 'external'), None
    backend_type, pool, queue = transport
    loky = backend_type is LokyBackend
    reducers = None
    if pool is None:
        # Some executors create their pool after collecting the splits. An
        # actual submission must identify the pool and its physical queue.
        if dispatch:
            return 'unknown', None
    else:
        # Never qualify a stale instance entry shadowed by a data descriptor,
        # or guess where a new queue implementation stores its reducer table.
        reducers = vars(queue).get('_reducers')
        if type(reducers) is not dict or getattr_static(queue, '_reducers') is not reducers:
            return 'unknown', None
    pickler_policy = 'native'
    if loky:
        from joblib.externals.loky.backend import reduction

        base = reduction.get_loky_pickler()
        name = reduction.get_loky_pickler_name()
        cloud = getattr(getattr(reduction, 'cloudpickle', None), 'CloudPickler', None)
        parents = base.__bases__ if isinstance(base, type) else ()
        if len(parents) != 1 or type(name) is not str:
            return 'unknown', None
        parent = parents[0]
        if not ((name == 'cloudpickle' and parent is cloud) or (name == 'pickle' and parent is Pickler)):
            # set_loky_pickler(module) selects that module's Pickler as its
            # immediate base. A renamed default alone is not a custom policy.
            selected = getattr_static(modules.get(name), 'Pickler', None)
            if selected is Pickler or selected is cloud or parent is not selected:
                return 'unknown', None
            # On the supported loky configuration, a no-argument selection
            # uses the startup environment's choice (by default, its library
            # default). The module/base match above is not evidence that a
            # caller selected this class if loky itself now defaults to it.
            default = getattr_static(reduction, 'DEFAULT_ENV', None)
            startup = getattr_static(reduction, 'ENV_LOKY_PICKLER', None)
            if (type(default) is not str or default not in ('cloudpickle', 'pickle') or type(startup) is not str
                    or (name == startup and environ.get('LOKY_PICKLER') != name)):
                return 'unknown', None
            pickler_policy = 'custom'
    native_methods = _joblib_methods(backend_type) | {'start_call'}
    state = vars(backend)
    forward = not native_methods.isdisjoint(state)
    for cls in type(backend).__mro__:
        if cls is backend_type:
            break
        forward |= not native_methods.isdisjoint(vars(cls))
    # A backend can expose native methods on the instance, or customize
    # submission while still delivering to the standard process pool.
    # Show it the original batch and require that its pool actually gets it.
    policy = 'forward' if forward and pickler_policy == 'native' else pickler_policy
    if pool is None:
        return policy, None
    if not _joblib_methods(type(pool)).isdisjoint(vars(pool)) or not _joblib_methods(type(queue)).isdisjoint(vars(queue)):
        return 'unknown', None
    if not loky and getattr_static(pool, '_quick_put', None) is not getattr_static(queue, '_send', _MISSING):
        return 'unknown', None
    # Joblib fills even a caller's empty forward_reducers in place. Verify
    # its actual array reducers while writing the batch. Dictionary identity
    # cannot distinguish an unfamiliar default from a caller's own reducer.
    return policy, reducers


def _native_fold_serializer(backend):
    return _fold_serializer(backend)[0] == 'native'


def _standard_search_reduction(search, *, allow_getstate=False):
    names = ('__getattribute__', '__reduce__', '__reduce_ex__', '__getstate__', '__setstate__',
             '__getnewargs__', '__getnewargs_ex__')
    return all(getattr_static(search, name, _MISSING) is getattr_static(GridSearchCV, name, _MISSING)
               for name in names if not (allow_getstate and name == '__getstate__'))


def _restore_fold_ndarray(value, writeable):
    # A process that writes must neither mutate a shared joblib temporary nor
    # fail because the queue selected a read-only temporary for this payload.
    if writeable and (not value.flags.writeable or getattr(value, 'mode', None) in ('r+', 'w+')):
        return np.array(value, copy=True, order='K', subok=False)
    array = np.asarray(value)
    array.flags.writeable = writeable
    return array


def _fold_from_bytes(data, dtype, shape, writeable):
    array = np.frombuffer(data, dtype=dtype).reshape(shape)
    return array.copy() if writeable else array


def _reject_fold_job(*args, **kwargs):
    # Raise as an ordinary job error, outside both queue unpickling and
    # sklearn's scorer/error_score handling.
    raise PicklingError(_UNVERIFIED_FOLD_QUEUE)


class _FoldNdarrayPayload:
    def __init__(self, source, detached):
        # Keep both identities alive through the queue feeder. This distinct
        # ndarray view goes through joblib's original size and mode policy.
        self.source = source
        self.detached = detached
        self.transport = None if detached is None else detached.view()
        self.lock = Lock() if detached is None else None

    def snapshot(self):
        # A separately captured source can be serialized ahead of search.cv.
        # Either request must use the same snapshot, including concurrent
        # state requests. Unused whole stacks and numeric pairs stay lazy.
        if self.transport is None:
            with self.lock:
                if self.transport is None:
                    self.detached = _snapshot_search_input(self.source)
                    self.transport = self.detached.view()
        return self.detached

    def __reduce__(self):
        detached = self.snapshot()
        return _restore_fold_ndarray, (self.transport, detached.flags.writeable)


class _FoldArrays(dict):
    """Identify detached folds and numeric aliases from the same open mapping."""

    def __init__(self):
        super().__init__()
        self.sources = {}
        self.modes = {}
        self.views = {}
        self.selector_buffers = set()
        self.selector_carriers = {}
        self.custom_selector_state = False

    def bind(self, source, detached):
        payload = self.get(id(source))
        if payload is None:
            owner = _backing_memmap(source)
            payload = self[id(source)] = _FoldNdarrayPayload(source, detached)
            self.sources.setdefault(id(owner), []).append(source)
        if detached is not None:
            self[id(detached)] = payload
        return payload

    def overlapping_map(self, view):
        # Indexing a 3-D stack twice makes two row objects. Recognize the
        # scorer's view by its memory, keeping the identity of each object.
        if view.base is None or view.dtype.hasobject:
            return None
        owner = _backing_memmap(view)
        sources = self.sources.get(id(owner))
        if not sources:
            return None
        # Bound the stride-overlap calculation. NumPy conservatively returns
        # True if complex strides exceed the budget within the same mapping.
        return owner if any(np.may_share_memory(view, source, max_work=256) for source in sources) else None

    def selector_capture(self, value):
        """Does an unverified reducer control a selector or an overlapping capture?"""
        if not self.selector_buffers:
            return False
        if type(value) is _FoldNdarrayPayload:
            # A detached view can be a scorer's independent alias. Its source
            # is intentionally held weakly, so the payload alone cannot prove
            # that a custom reduction of it is independent of the selector.
            return value.source is None or id(value.source) in self.selector_buffers
        if id(value) in self.selector_buffers:
            return True
        if value.base is None or value.dtype.hasobject:
            return False
        sources = self.sources.get(id(_backing_memmap(value)), ())
        return any(id(source) in self.selector_buffers
                   and np.may_share_memory(value, source, max_work=256) for source in sources)

    def detached_view(self, view):
        key = id(view)
        cached = self.views.get(key)
        if cached is not None and cached[0]() is view:
            _, strides, payload = cached
            saved = payload.detached
            if (view.shape == saved.shape and view.strides == strides and view.dtype is saved.dtype
                    and view.flags.writeable == saved.flags.writeable and view.dtype.kind in 'biufc'
                    and view.dtype.metadata is None):
                # Reuse joblib's temporary only when the logical element bytes
                # still match, including NaN payloads and the sign of zero.
                element = (np.dtype(f'u{view.itemsize}') if view.itemsize in (1, 2, 4, 8)
                           else np.dtype((np.uint8, (view.itemsize,))))
                if np.array_equal(view.view(element), saved.view(element)):
                    return payload

        def discard(dead, registry=ref(self)):
            bound = registry()
            if bound is not None and bound.views.get(key, (None,))[0] is dead:
                del bound.views[key]

        payload = _FoldNdarrayPayload(None, _snapshot_search_input(view))
        self.views[key] = ref(view, discard), view.strides, payload
        return payload

    @staticmethod
    def reopen_needs_snapshot(view, reduced):
        # The queue already read the custom map's mode and storage order.
        # Inspect only a recognized native recipe, leaving opaque results alone.
        if (type(reduced) is tuple and len(reduced) == 2 and reduced[0] is _JOBLIB_MAP_OPENER
                and type(reduced[1]) is tuple and len(reduced[1]) == 9):
            args = reduced[1]
            mode = _map_mode_text(args[2])
            if mode is not None and type(args[4]) is str:
                return _unsafe_mapped_layout(view, None, mode=mode, fortran=args[4] == 'F')
        return None

    def raw_overlap(self, view, reduced):
        if view.base is None or view.dtype.hasobject or self.reopen_needs_snapshot(view, reduced) is False:
            return False
        return any(np.may_share_memory(view, source, max_work=256)
                   for sources in self.sources.values() for source in sources)


class _ProcessSplits:
    """Prepare sklearn's actual splits at dispatch without consuming public cv again."""

    def __init__(self, checked, parallel, cv=_MISSING, search=None, install_worker_state=None,
                 native_checked=False, checked_field=None):
        self.checked = checked
        self.native_checked = native_checked
        self.cv = cv
        self.parallel = parallel
        self.search = search
        self.install_worker_state = install_worker_state
        self.make_checked = None
        self.rows = None
        self.fold_arrays = _FoldArrays()
        self.fold_arrays.checked_field = checked_field

    def _bind_fold_ndarray(self, source, detached=None):
        if type(source) not in (np.ndarray, np.memmap):
            return None
        # Both kinds already become owning ndarrays when DWD detaches them.
        # Keep track even before the pool exists or its layout is known. A
        # scorer may refer to the original, independently of the task indices.
        return self.fold_arrays.bind(source, detached)

    def _deferred_fold_array(self, source):
        payload = self._bind_fold_ndarray(source)
        if payload is None:
            return lambda: _snapshot_search_input(source)
        bindings = self.fold_arrays

        def make():
            detached = payload.snapshot()
            # Publish the identity before the native state hook or a custom
            # deepcopy hook can expose the detached array to this queue.
            bindings[id(detached)] = payload
            return detached

        return make

    def _defer_worker_cv(self, make_cv):
        self._worker_cv_lock = Lock()
        self._make_worker_cv = make_cv

    def _prepare_container_cv(self, memo, pending):
        # Only defer a full pair when its references can all be replaced in the
        # native outer shell. Custom records can also refer to that pair in
        # metadata. Give their deepcopy hooks the complete memo on this thread.
        simple_outer = (type(self.cv) in (list, tuple, deque)
                        or self.cv.ndim == 1 and self.cv.dtype == object)
        pending_snapshots = {id(pair): self._deferred_fold_array(pair) for pair in pending}
        if not (pending and simple_outer and all(
                id(pair) in memo or (type(pair) in (list, tuple, deque)
                                     and all(id(row) in memo and id(row) not in pending_snapshots
                                             for row in pair))
                for pair in self.cv)):
            for pair in pending:
                memo[id(pair)] = pending_snapshots[id(pair)]()
            self._worker_cv = deepcopy(self.cv, memo)
            return

        # The memo already pins every direct row and numeric pair. This copy
        # freezes the owned shells, preserving repeated records and row aliases.
        template = deepcopy(self.cv, memo)

        def make_cv():
            # Every top-level item is memoized. Only the native outer shell and
            # the pending numeric payloads are copied by the serialization thread.
            replacements = {id(pair): pair for pair in template}
            for pair in pending:
                replacements[id(pair)] = pending_snapshots[id(pair)]()
            return deepcopy(template, replacements)

        self._defer_worker_cv(make_cv)

    @property
    def worker_cv(self):
        # A scorer may carry the search even when sklearn omits caller=search.
        # Materialize at its first state request, including on a joblib feeder.
        if self._worker_cv_error is not None:
            raise BaseException.with_traceback(self._worker_cv_error, None)
        if self._make_worker_cv is not None:
            with self._worker_cv_lock:
                if self._make_worker_cv is not None:
                    self._worker_cv = self._make_worker_cv()
                    self._make_worker_cv = None
        return self._worker_cv

    def needs_worker_cv(self, cv):
        return (self._worker_cv_error is not None or self._make_worker_cv is not None
                or self._worker_cv is not cv)

    @property
    def checked_records(self):
        return _checked_fold_records(self.checked, self.fold_arrays.record_field)

    def _normalized_wrapper(self, records, pairs, memo):
        # Reuse the actual splitter class, its scoring metadata and any pairs
        # already prepared for the worker's public CV. A custom source record
        # can yield different rows when visited at two positions.
        projected = self.rows.copy()
        repeated = {}
        replacements = {**memo, id(self.search): self.search}
        pending = {}
        for i, (record, source, row) in enumerate(zip(_stored_fold_items(records), pairs, self.rows)):
            key = id(record)
            pair = row
            if type(record) in (np.ndarray, np.memmap) and key in memo:
                if memo[key] is not record:
                    pair = memo[key]
                elif key in self.fold_arrays:
                    # The public CV defers this entire matrix until pickle
                    # requests it. The checked CV needs the same snapshot.
                    pending[key] = self._deferred_fold_array(record)
                    pair = record
            if pair is row and _unchanged_checked_pair(record, *source, self.parallel):
                pair = record if source[0] is row[0] and source[1] is row[1] else row
                pair = memo.get(key, pair)
            projected[i] = repeated.setdefault((key, id(row[0]), id(row[1])), pair)
            replacements[key] = projected[i]

        state = vars(self.checked).copy()

        def copy_wrapper():
            resolved = {key: make() for key, make in pending.items()}
            worker_records = [resolved.get(id(pair), pair) for pair in projected] if resolved else projected
            prepared = object.__new__(type(self.checked))
            graph = {**replacements, **resolved, id(records): worker_records, id(self.checked): prepared}
            vars(prepared).update(deepcopy(state, graph))
            return prepared

        return copy_wrapper if pending else partial(_as_is, copy_wrapper())

    def _prepare_wrappers(self, memo, prepare, checked_changed, pairs):
        # Only the selected splitter was unpacked. Its yielded rows are in
        # the memo already, including references stored by custom records.
        # For an independent public wrapper inspect native storage only.
        pd = modules.get('pandas')

        def needs_copy(value):
            if isinstance(value, np.ndarray):
                if not value.dtype.hasobject:
                    return prepare(value) is not value
                _reject_mapped_objects(value, self.parallel)
            elif pd is not None and (type(value) is pd.Index or type(value) is pd.Series):
                return prepare(value) is not value
            return False

        # The checked and public splitters may compare equal or be unhashable.
        # Only identical objects share the same records and prepared copy.
        wrappers = [self.checked] if self.native_checked else []
        if _stored_cv(self.cv) and (not wrappers or self.cv is not self.checked):
            wrappers.append(self.cv)
        changed_pairs = set()
        if checked_changed and self.cv is not self.checked:
            changed_pairs = {id(pair) for pair, (train, test) in zip(self.checked_records, pairs)
                             if memo[id(train)] is not train or memo[id(test)] is not test}
        unchanged = []
        to_copy = []
        for wrapper in wrappers:
            records = (self.checked_records if wrapper is self.checked
                       else _checked_fold_records(wrapper, self.fold_arrays.record_field))
            if wrapper is not self.checked:
                _check_record_metadata(wrapper, records, self.parallel, self.search)
            changed = needs_copy(records)
            for pair in _stored_fold_items(records):
                changed |= needs_copy(pair) or id(pair) in changed_pairs
                for row in _stored_fold_items(pair):
                    changed |= needs_copy(row)
            if changed or (wrapper is self.checked and self.native_checked and checked_changed):
                to_copy.append(wrapper)
            else:
                unchanged.append((wrapper, records))
        if not to_copy:
            return {}

        # Preserve the wrappers, their shared records and metadata as one graph.
        # Prepare all numeric leaves before invoking either wrapper's hooks. A
        # custom copy hook runs on the fitting thread. Only a consumer of
        # the prepared wrapper should observe a failure from that hook.
        graph = {**memo, id(self.search): self.search}
        factories = {}
        for wrapper, records in unchanged:
            graph[id(wrapper)] = wrapper
            graph[id(records)] = records
            for pair in _stored_fold_items(records):
                graph[id(pair)] = pair
        for wrapper in to_copy:
            copied = graph.copy()
            try:
                prepared = deepcopy(wrapper, copied)
            except Exception as error:
                def failed(failure=BaseException.with_traceback(error, None)):
                    raise BaseException.with_traceback(failure, None)

                factories[id(wrapper)] = failed
            else:
                graph = copied
                factories[id(wrapper)] = lambda value=prepared: value
        return factories

    def split(self, *args, **kwargs):
        # The exact sklearn wrapper has already collected even a one-pass cv.
        # It unpacks each pair inside split(), before yielding the two indices.
        self.fold_arrays.record_field = _checked_fold_field(self.checked)
        if (self.fold_arrays.record_field is None
                or _stored_cv(self.cv) and self.cv is not self.checked
                and _checked_fold_field(self.cv) != self.fold_arrays.record_field):
            def check_stored():
                _check_plain_splitter_state(self.checked, search=self.search)
                public = self.search.cv
                if _stored_cv(public):
                    if public is not self.checked:
                        _check_plain_splitter_state(public, search=self.search)
                elif not isinstance(public, Iterator) and _explicit_folds(public):
                    _check_unadapted_folds(public, self.parallel)

            check_stored()
            # A public implementation can also generate new indices. Validate
            # its actual rows and any state it retained during iteration.
            pairs = list(self.checked.split(*args, **kwargs))
            _check_unadapted_folds(pairs, self.parallel)
            check_stored()
            return iter(pairs)
        records = self.checked_records
        _reject_mapped_objects(records, self.parallel)
        for pair in records:
            _reject_mapped_objects(pair, self.parallel)
        # Collect references before taking snapshots: records may reuse index
        # buffers. Check the yielded rows without iterating custom pairs again.
        pairs = list(self.checked.split(*args, **kwargs))
        _check_record_metadata(self.checked, records, self.parallel, self.search, pairs)
        self._make_worker_cv = None
        self._worker_cv_error = None
        self.rows = []
        memo = {}
        changed = False
        pd = modules.get('pandas')

        def bind_selector_buffer(source, parents):
            # Pandas reduces its own wrapper and metadata. Only its unsafe
            # stored arrays need a binding in the existing worker pickler.
            payload = self.fold_arrays.get(id(source))
            if payload is None:
                _reject_mapped_objects(source, self.parallel)
                if not _needs_process_snapshot(source, self.parallel, self.fold_arrays.modes):
                    return
            if not self.fold_arrays.selector_buffers:
                backend = self.parallel._backend
                if (self.search is None or not _native_fold_serializer(backend)
                        or not _standard_search_reduction(self.search, allow_getstate=True)
                        or _custom_search_reducer(backend, type(self.search))):
                    raise PicklingError(_PANDAS_SELECTOR_TRANSPORT)
                self.fold_arrays.custom_selector_state = (getattr_static(self.search, '__getstate__')
                                                          is not getattr_static(GridSearchCV, '__getstate__'))
            if payload is None:
                self.fold_arrays.bind(source, _snapshot_search_input(source))
            self.fold_arrays.selector_buffers.add(id(source))
            # A custom reducer on an intermediate pandas object can omit
            # the array entirely. Record only the path to an affected leaf.
            for parent in parents:
                self.fold_arrays.selector_carriers[id(parent)] = parent

        def prepare(value):
            nonlocal changed
            key = id(value)
            if key not in memo:
                if pd is not None and (type(value) is pd.Index or type(value) is pd.Series):
                    _inspect_pandas_selector(value, pd, self.parallel, bind_selector_buffer)
                    safe = value
                else:
                    payload = self.fold_arrays.get(key) if self.fold_arrays.selector_buffers else None
                    safe = (payload.snapshot() if payload is not None else
                            _parallel_search_input(value, self.parallel, self.fold_arrays.modes))
                memo[key] = safe
                if safe is not value:
                    changed = True
                    self._bind_fold_ndarray(value, safe)
            return memo[key]

        for train, test in pairs:
            self.rows.append((prepare(train), prepare(test)))
        checked_changed = changed
        if self.cv is _MISSING:
            # These indices came from a separate splitter selected for this
            # evaluation. The public and original checked cv keep their state.
            if self.fold_arrays:
                self.install_worker_state(self.parallel, prepare_state=False)
            return iter(self.rows)
        # A serialized caller can be inspected by a scorer in the worker.
        # Keep ordinary public containers and named fields in that copy too.
        containers = (list, tuple, deque, np.ndarray, np.memmap)
        if self.native_checked or _stored_cv(self.cv):
            factories = self._prepare_wrappers(memo, prepare, checked_changed, pairs)
            self.make_checked = factories.get(id(self.checked))
        if _stored_cv(self.cv):
            make_cv = factories.get(id(self.cv))
            self._worker_cv = self.cv
            if make_cv is not None:
                self._defer_worker_cv(make_cv)
        elif not _explicit_folds(self.cv):
            self._worker_cv = self.cv
        elif isinstance(self.cv, Iterator):
            self._worker_cv = ()
        elif type(self.cv) in (np.ndarray, np.memmap) and not self.cv.dtype.hasobject:
            # A reversed fold axis likewise disappears from the split rows.
            if _needs_process_snapshot(self.cv, self.parallel, self.fold_arrays.modes):
                self._defer_worker_cv(self._deferred_fold_array(self.cv))
            else:
                self._worker_cv = self.cv
        elif type(self.cv) in containers:
            numeric_pairs = []
            different_records = False
            custom_records = False
            for i, (pair, public_pair) in enumerate(zip_longest(
                    self.checked_records, _stored_fold_items(self.cv), fillvalue=_MISSING)):
                if public_pair is not pair:
                    different_records = True
                if public_pair is _MISSING:
                    continue
                if public_pair is not pair:
                    # sklearn already collected its fitting records. Prepare the
                    # currently stored public references without unpacking a
                    # custom record again or altering the separate fitting rows.
                    _reject_mapped_objects(public_pair, self.parallel)
                    for row in _stored_fold_items(public_pair):
                        prepare(row)
                if type(public_pair) in (np.ndarray, np.memmap) and not public_pair.dtype.hasobject:
                    numeric_pairs.append(public_pair)
                elif not isinstance(public_pair, containers) and public_pair is pair:
                    memo[id(pair)] = self.rows[i]
                    custom_records = True
            if custom_records and not different_records:
                self._worker_cv = self.rows
            else:
                pending = []
                for pair in numeric_pairs:
                    if id(pair) not in memo:
                        memo[id(pair)] = pair
                        if _needs_process_snapshot(pair, self.parallel, self.fold_arrays.modes):
                            pending.append(pair)
                if pending or changed or custom_records:
                    try:
                        # A fold may point back to this search. Let pickle bind
                        # that reference to the worker's search when it writes
                        # the graph. A deepcopy here would re-enter worker_cv.
                        if self.search is not None:
                            memo[id(self.search)] = self.search
                        self._prepare_container_cv(memo, pending)
                    except Exception as error:
                        # The checked rows are ready. An opaque record's copy
                        # hook must run on this thread, but some sklearn jobs
                        # never serialize the search. Deliver its failure only
                        # to a consumer of that state, without rerunning hooks.
                        self._worker_cv_error = BaseException.with_traceback(error, None)
                else:
                    self._worker_cv = self.cv
        else:
            self._worker_cv = self.rows
        field = self.fold_arrays.checked_field
        if not self.native_checked and field is not None and getattr(self.search, field, None) is self.checked:
            # Preserve sklearn's own checked folds when they transport the
            # same rows, including native two-element lists and matrix views.
            original = self.checked_records
            if (checked_changed or type(original) is not list or len(original) != len(self.rows)
                    or any(not _unchanged_checked_pair(pair, train, test, self.parallel)
                           for pair, (train, test) in zip(original, self.rows))):
                self.make_checked = self._normalized_wrapper(original, pairs, memo)
        if self.make_checked is not None or self.needs_worker_cv(self.search.cv):
            self.install_worker_state(self.parallel)
        elif self.fold_arrays:
            # The selected rows can still reach a scorer after a setup hook replaces public cv.
            self.install_worker_state(self.parallel, prepare_state=False)
        return iter(self.rows)


def _worker_pickle_state(state, make_replacements, saved_getstate, hook_ids):
    hook_error = ('Custom __getstate__ exposes a temporary search hook outside '
                  'an attribute dictionary or a sequence of (name, value) pairs. '
                  'Omit that hook from the state or fit this search with n_jobs=1.')
    if id(state) in hook_ids:
        if saved_getstate is _MISSING:
            raise TypeError(hook_error)
        return saved_getstate
    if id(state) in make_replacements:
        return make_replacements[id(state)]()
    shells = (dict, list, tuple)
    if type(state) not in shells:
        if (make_replacements and state is not None
                and type(state) not in (str, bytes, bool, int, float, complex)):
            raise TypeError('Preparing process folds requires __getstate__ to expose '
                            'fold references in a plain dict, list or tuple. Use a '
                            'standard pickle state or fit this search with n_jobs=1.')
        return state

    # Only copy paths that contain a replacement. The native hook may have
    # omitted the folds altogether. Keep unrelated containers, dictionary
    # keys and arbitrary objects (such as the scorer) with their own pickler.
    copies = {}
    containers = {}
    parents = {}
    changed = set()
    hook_owners = set()
    pending = [state]
    while pending:
        value = pending.pop()
        key = id(value)
        if key in containers:
            continue
        containers[key] = value
        for item in value.values() if type(value) is dict else value:
            child = id(item)
            if child in hook_ids:
                if saved_getstate is _MISSING:
                    hook_owners.add(key)
                else:
                    copies[child] = saved_getstate
                    changed.add(key)
            elif child in make_replacements:
                if child not in copies:
                    copies[child] = make_replacements[child]()
                changed.add(key)
            elif type(item) in shells:
                parents.setdefault(child, []).append(key)
                pending.append(item)

    # With no pre-existing instance hook there is no value to substitute.
    # Omit the synthetic attribute from a dict or a list/tuple of its items.
    # Any other visible alias would leave the worker with the live fit hook.
    omitted_records = set()
    for key in hook_owners:
        value = containers[key]
        if type(value) is dict:
            if any(type(name) is not str or name != '__getstate__'
                   for name, item in value.items() if id(item) in hook_ids):
                raise TypeError(hook_error)
            changed.add(key)
        else:
            if (value is state or len(value) != 2 or type(value[0]) is not str
                    or value[0] != '__getstate__' or id(value[1]) not in hook_ids):
                raise TypeError(hook_error)
            for parent in parents[key]:
                sequence = containers[parent]
                if (type(sequence) not in (tuple, list)
                        or not all(type(pair) in (tuple, list) and len(pair) == 2
                                   and type(pair[0]) is str for pair in sequence)):
                    raise TypeError(hook_error)
                changed.add(parent)
            omitted_records.add(key)
    if not changed:
        return state
    pending = list(changed)
    while pending:
        for parent in parents.get(pending.pop(), ()):
            if parent not in changed:
                changed.add(parent)
                pending.append(parent)

    # Allocate all affected mutable shells before filling any of them. Every
    # cycle among these native containers passes through a list or dictionary.
    for key in changed:
        value = containers[key]
        if type(value) is not tuple:
            copies[key] = value.copy()

    def worker_value(value):
        key = id(value)
        if key in changed and key not in copies:
            copies[key] = tuple(worker_value(item) for item in value if id(item) not in omitted_records)
        return copies.get(key, value)

    for key in changed:
        value = containers[key]
        if type(value) is list:
            copies[key][:] = [worker_value(item) for item in value if id(item) not in omitted_records]
        elif type(value) is dict:
            for name, item in value.items():
                if key in hook_owners and id(item) in hook_ids:
                    del copies[key][name]
                else:
                    replacement = worker_value(item)
                    if replacement is not item:
                        copies[key][name] = replacement
    return worker_value(state)


def _stored_search_method(search, name):
    # A data descriptor (in particular a named slot) takes precedence over
    # the instance dictionary, even if the dictionary contains the same key.
    if isdatadescriptor(getattr_static(type(search), name, None)):
        return getattr(search, name, _MISSING)
    return vars(search).get(name, _MISSING)


def _restore_search_method(search, name, saved):
    if saved is _MISSING:
        delattr(search, name)
    else:
        setattr(search, name, saved)


def _as_is(value):
    return value


_ATOMS = frozenset(map(id, (type(None), bool, int, float, str, bytes)))
_CONTAINERS = frozenset(map(id, (list, tuple, dict)))


def _scope_value(value, end):
    return value


class _ScopeReference:
    __slots__ = ('value',)

    def __init__(self, value, end):
        self.value = value


class _NativeMemoRef:
    def __init__(self, graph, value):
        self.graph = graph
        self.value = value

    def __reduce__(self):
        self.graph.pickler()._dwd_state.start = (self.value, None)
        return _as_is, (self.value,)


def _allocate_view(plan, key, original):
    return type(original)() if key in plan[0] else original


def _choose_tuple_view(plan, key, original, values):
    return values if key in plan[0] else original


def _populate_view(target, body):
    plan, key, ledger, entries, point = body
    changed, writes = plan
    if key in changed:
        saved, position = ledger
        saved.extend(entries)
        stop = len(saved) if point is None else min(len(saved), writes[point])
        if type(target) is list:
            target.extend(saved[position:stop])
        else:
            for name, value in saved[position:stop]:
                target[name] = value
        ledger[1] = stop
    return target


class _ReplayView:
    def __init__(self, graph, scope):
        self.graph = graph
        self.scope = scope
        self.ledger = [[], 0]
        self.sent = self.scheduled = 0
        self.points = []

    def body(self, complete):
        scope = self.scope
        active = not scope.active
        stop = len(scope.entries) if complete else scope.complete_entries
        entries = scope.entries[self.sent:stop]
        self.sent = stop
        if scope.mapping:
            entries = [(self.graph.replay(name, False), self.graph.replay(value, active))
                       for name, value in entries]
        else:
            entries = [self.graph.replay(value, active) for value in entries]
        point = None
        if not complete:
            point = self.graph.next_point.to_bytes(8, 'little')
            self.graph.next_point += 1
            self.points.append(point)
        return self.graph.plan, id(scope.source), self.ledger, entries, point

    def __reduce__(self):
        scope = self.scope
        args = self.graph.plan, id(scope.source), _NativeMemoRef(self.graph, scope.source)
        if type(scope.source) is tuple:
            # A tuple cannot change its immediate children.
            values = tuple(self.graph.replay(value, not scope.active) for value in scope.source)
            return _choose_tuple_view, (*args, values)
        return _allocate_view, args, self.body(not scope.open), None, None, _populate_view


class _SyncView:
    def __init__(self, view, complete):
        self.view = view
        self.complete = complete

    def __reduce__(self):
        return _populate_view, (self.view, self.view.body(self.complete))


def _after_sync(syncs, value):
    return value


class _BeforeScope:
    def __init__(self, value, updates):
        self.value = value
        self.updates = updates

    def __reduce__(self):
        self.value.graph.pickler()._dwd_state.start = (self.updates, None)
        return _after_sync, (self.updates, self.value)


class _FinishReplay:
    def __init__(self, graph, view, parent):
        self.graph = graph
        self.view = view
        self.parent = parent

    def __reduce__(self):
        state = self.graph.pickler()._dwd_state
        update = _SyncView(self.view, True)
        state.start = (update, None)
        state.ends.append((self.parent, None))
        return _ScopeReference, (update, state.end_marker)


class _WorkerScope:
    """Let the queue write the original object, including its native memo."""

    def __init__(self, graph, value, *, parent=None, reference=False, active=True, state=False):
        self.graph = graph
        self.value = value
        self.parent = parent
        self.reference = reference
        self.active = active
        self.state = state

    def __reduce__(self):
        graph = self.graph
        state = graph.pickler()._dwd_state
        value = self.value
        scope = None
        make = graph.replacements.get(id(value)) if self.active else None
        if make is not None:
            value = make()
        elif id(type(value)) in _CONTAINERS:
            value, scope = graph.enter(value, self.active)
        elif self.state:
            value = _worker_pickle_state(value, graph.replacements, _MISSING, ())
        # Suspend observation of this helper's reduction args up to the
        # actual value. Native pickle visits the private final argument
        # depth-first, even when that argument is already in its memo.
        state.start = (value, scope)
        state.ends.append((self.parent, scope))
        restore = _ScopeReference if self.reference else _scope_value
        return restore, (value, state.end_marker)


class _ContainerScope:
    def __init__(self, source, active):
        self.source = source
        self.active = active
        self.mapping = self.key = type(source) is dict
        # Tuple edges cannot be inserted, removed or reordered by pickle
        # callbacks. The native tuple itself preserves the complete record.
        self.entries = source if type(source) is tuple else []
        self.complete_entries = 0
        self.open = 0


class _WorkerReductionGraph:
    def __init__(self, pickler):
        self.replacements = {}
        self.pickler = ref(pickler)
        self.scopes = {}
        self.views = {}
        self.open_views = {}
        self.plan = object()
        self.next_point = 0

    def affected(self, source, include_open):
        pending = [source]
        seen = set()
        while pending:
            value = pending.pop()
            key = id(value)
            if key in self.replacements:
                return True
            if key not in seen:
                seen.add(key)
                scope = self.scopes.get(key)
                if scope is not None:
                    if include_open and scope.open:
                        return True
                    if scope.mapping:
                        pending.extend(value for _, value in scope.entries)
                    else:
                        pending.extend(scope.entries)
        return False

    def enter(self, source, active):
        key = id(source)
        scope = self.scopes.get(key)
        if scope is None:
            scope = self.scopes[key] = _ContainerScope(source, active)
        elif scope.active != active:
            view = self.views.get(key)
            if view is None:
                if not self.affected(source, include_open=True):
                    # Raw tuples use their immutable edges directly. A
                    # nonempty tuple can be revisited before its final memo
                    # entry, while a later mutable child is still unseen.
                    if type(source) is not tuple or not source or key in self.pickler().memo.copy():
                        return source, None
                view = self.views[key] = _ReplayView(self, scope)
                if scope.open and type(source) is not tuple:
                    self.open_views[key] = view
            return view, None
        if type(source) is tuple and not active:
            return source, None
        scope.open += 1
        return source, scope

    def replay(self, value, active):
        if id(type(value)) in _CONTAINERS or id(value) in self.replacements:
            return _WorkerScope(self, value, active=active)
        return value

    def defer(self, value, state=False):
        if state:
            return _WorkerScope(self, value, state=True)
        return self.replay(value, True)


def _source_fold_records(make, bindings, memo):
    """Use the original array identities in a standard worker search's prepared fold records."""
    prepared = make()
    if id(prepared) in memo:
        return memo[id(prepared)]
    checked = _stored_cv(prepared)
    records = _checked_fold_records(prepared, bindings.record_field) if checked else prepared
    if id(records) not in memo:
        # Stacked arrays and numeric two-row records can themselves be a
        # scorer's capture. Replace each bound leaf at its own position.
        # Only native shells are copied. Opaque rows and ordinary arrays
        # retain their existing serialization and identity.
        pending = [records]
        seen = set()
        while pending:
            item = pending.pop()
            key = id(item)
            if key in memo or key in seen:
                continue
            if type(item) in (list, tuple, deque):
                seen.add(key)
                pending.extend(item)
            else:
                payload = bindings.get(key)
                source = payload.source if payload is not None and item is payload.detached else None
                memo[key] = item if source is None else source
        records_copy = deepcopy(records, memo)
        memo[id(records)] = records_copy
    if not checked:
        return memo[id(records)]

    # The checked splitter and public CV may share entire records as well
    # as indices. Reuse the same memo for both. Its already prepared custom
    # metadata keeps its objects and remaps references in native containers.
    result = object.__new__(type(prepared))
    memo[id(prepared)] = result
    replacements = {key: partial(_as_is, value) for key, value in memo.items() if key != id(memo)}
    vars(result).update(_worker_pickle_state(vars(prepared), replacements, _MISSING, ()))
    return result


class _WorkerCVFactory:
    def __init__(self, splits):
        self.splits = splits

    def __call__(self):
        return self.splits.worker_cv

    def source_records(self):
        records = self.splits.cv if type(self.splits.cv) is tuple else self.splits.checked_records
        return records if type(records) in (tuple, list) else ()

    def constructor_cv(self):
        splits = self.splits
        prepared = self()
        records = splits.checked_records
        if prepared is not splits.rows or type(records) not in (tuple, list):
            return prepared
        # The normalized splitter creates a fresh pair at each position. A
        # constructor can also read the caller's repeated pair by identity.
        # Keep differing snapshots distinct, even for one source record.
        seen = {}
        result = prepared
        for i, (source, pair) in enumerate(zip(records, prepared)):
            key = id(source), id(pair[0]), id(pair[1])
            first = seen.setdefault(key, pair)
            if first is not pair:
                if result is prepared:
                    result = prepared.copy()
                result[i] = first
        return result

    def records(self, prepared):
        # sklearn already collected these records. Never call the public
        # CV's iterator again, even when it doubles as a keyword mapping.
        splits = self.splits
        yield splits.cv, prepared
        # A public tuple can contain separately copied pairs. A constructor
        # reading those pairs must see the same objects as the worker's cv.
        records = self.source_records()
        if type(prepared) in (tuple, list):
            pairs = {}
            for source, pair in zip(records, prepared):
                key = id(source)
                if pairs.setdefault(key, pair) is not pair:
                    # A repeatedly yielded record with different snapshots
                    # does not identify one prepared pair.
                    pairs[key] = _MISSING
            for source in records:
                pair = pairs.pop(id(source), _MISSING)
                if pair is not _MISSING:
                    yield source, pair
        for payload in splits.fold_arrays.values():
            if payload.source is not None and payload.detached is not None:
                yield payload.source, payload.detached


def _constructor_members(value, bindings):
    # NEWOBJ_EX expands the reconstructed container's stored members.
    # Its own reducer can reorder or omit fields, or create new ones.
    if isinstance(value, tuple):
        members = tuple(tuple.__iter__(value))
    elif isinstance(value, dict):
        members = {key: item for key, item in dict.items(value)}
    else:
        return value
    if not members:
        return value
    replacements = {id(source): partial(_as_is, prepared) for source, prepared in bindings
                    if prepared is not source}
    projected = _worker_pickle_state(members, replacements, _MISSING, ())
    return value if projected is members else projected


class _NativeConstructorArgs:
    def __new__(cls, /, *args, **kwargs):
        return args, kwargs

    @classmethod
    def capture(cls, positional, keywords):
        # Keep one tuple holding the original arguments. In older protocols
        # functools.partial can retain a fresh mapping and copy a shared one.
        capture = object.__new__(cls)
        capture.fields = cls, positional, keywords
        return capture

    def __reduce__(self):
        return __newobj_ex__, self.fields


class _ConstructorProjection:
    def __init__(self, native, bindings):
        self.native = native
        self.bindings = bindings

    def __reduce__(self):
        return _constructor_members, (self.native, self.bindings)

    def slot(self, index):
        bindings = self.bindings
        if bindings.selector.extended:
            return _constructor_arg, (self, index)
        return _as_is, (bindings.graph.defer(self.native.fields[index + 1]),)


def _constructor_arg(value, index):
    return value[index]


class _ConstructorBindings:
    def __init__(self, value, factory, graph, selector, positional, keywords, state):
        self.factory = factory
        self.graph = graph
        self.selector = selector
        self.prepare = lru_cache(maxsize=1)(factory.constructor_cv)
        self.roots = (state, *tuple.__iter__(positional), *dict.values(keywords))
        graph.replacements = _ConstructorReplacements(graph.replacements, value, factory, self.prepare, selector)

    def records(self):
        return self.factory.records(self.prepare())

    def __reduce__(self):
        # The original constructor container has just been saved by its
        # native reducer. Only send references it actually serialized.
        memo = self.graph.pickler().memo.copy()
        bindings = [(source, prepared) for source, prepared in self.records() if id(source) in memo]
        # A constructor reducer can reuse a list or tuple also exposed in
        # its companion arguments or plain search state. Reuse the graph's
        # active view of such a shell, including when it was saved first.
        pending = list(self.roots)
        seen = set()
        while pending:
            source = pending.pop()
            key = id(source)
            if key in seen or id(type(source)) not in _CONTAINERS or key in self.graph.replacements:
                continue
            seen.add(key)
            if key in memo and self.graph.affected(source, include_open=False):
                bindings.append((self.graph.replay(source, False), self.graph.defer(source)))
            pending.extend(source.values() if type(source) is dict else source)
        return _as_is, (bindings,)


class _ConstructorReplacements(dict):
    """Publish the whole CV's row bindings at the first use of a member."""

    def __init__(self, previous, value, factory, prepare, selector):
        super().__init__(previous)
        self[id(value)] = prepare
        self.factory = factory
        self.prepare = prepare
        self.selector = selector
        self.pending = {id(record) for record in factory.source_records()}
        self.pending.update(id(p.source) for p in factory.splits.fold_arrays.values() if p.source is not None)
        self.pending.difference_update(self)

    def resolve(self, key):
        if key in self.pending and self.selector.extended:
            for source, prepared in self.factory.records(self.prepare()):
                if source is not prepared:
                    self.setdefault(id(source), partial(_as_is, prepared))
            self.pending.clear()

    def __contains__(self, key):
        self.resolve(key)
        return super().__contains__(key)

    def get(self, key, default=None):
        self.resolve(key)
        return super().get(key, default)

    def clear(self):
        super().clear()
        self.pending.clear()
        self.factory = self.prepare = self.selector = None


def _call_constructor(new, cls, args, kwargs):
    return new(cls, *args, **kwargs)


class _ConstructorCallable:
    """Observe the opcode choice only when a CV is a whole argument container."""

    def __init__(self, function, cls, protocol):
        self.function = function
        self.cls = cls
        self.protocol = protocol
        self.extended = False

    @property
    def __name__(self):
        name = self.function.__name__
        self.extended = issubclass(type(name), str) and str.__eq__(name, '__newobj_ex__')
        if self.extended and self.protocol < 4:
            # The inner native pickle performs protocol 3's partial argument
            # expansion. Bind the real constructor once, as native pickle does.
            self.function = partial(_call_constructor, self.cls.__new__)
            return '_call_constructor'
        return name

    def __call__(self, *args):
        return self.function(*args)

    def __reduce__(self):
        return _as_is, (self.function,)


class _WorkerPositionalArgs(tuple):
    def __new__(cls, value, graph):
        result = super().__new__(cls, (graph.defer(item) for item in tuple.__iter__(value)))
        result.scoped = graph.defer(value)
        return result

    def __reduce__(self):
        return _as_is, (self.scoped,)


class _WorkerKeywordArgs(dict):
    def __init__(self, value, graph):
        super().__init__(value)
        self.scoped = graph.defer(value)

    def __reduce__(self):
        return _as_is, (self.scoped,)


class _FoldConstructorTuple(tuple):
    def __new__(cls, projected):
        result = super().__new__(cls)
        result.projected = projected
        return result

    def __reduce__(self):
        return self.projected.slot(0)


class _FoldConstructorDict(dict):
    def __init__(self, projected):
        self.projected = projected

    def __reduce__(self):
        return self.projected.slot(1)


def _constructor_slot(value, kind, graph):
    if type(value) is kind:
        wrapper = _WorkerPositionalArgs if kind is tuple else _WorkerKeywordArgs
        return wrapper(value, graph)
    return graph.defer(value)


def _worker_constructor_args(function, args, graph, state):
    if tuple.__len__(args) == 3:
        cls, positional, keywords = tuple.__getitem__(args, slice(None))
        # Pickle recognizes NEWOBJ_EX by the callable's name. Adapt valid
        # argument triples without a second, possibly observable name
        # lookup. Subclasses keep their own reduction and native memo.
        if (issubclass(type(cls), type) and issubclass(type(positional), tuple)
                and issubclass(type(keywords), dict)):
            factories = [getattr(graph.replacements.get(id(v)), '__wrapped__', None) for v in (positional, keywords)]
            for value, factory in zip((positional, keywords), factories):
                if isinstance(factory, _WorkerCVFactory) and callable(function):
                    selector = _ConstructorCallable(function, cls, graph.pickler()._dwd_state.protocol)
                    bindings = _ConstructorBindings(value, factory, graph, selector, positional, keywords, state)
                    projected = _ConstructorProjection(_NativeConstructorArgs.capture(positional, keywords), bindings)
                    return selector, (cls, _FoldConstructorTuple(projected), _FoldConstructorDict(projected))
            positional = _constructor_slot(positional, tuple, graph)
            keywords = _constructor_slot(keywords, dict, graph)
            return function, (cls, positional, keywords)
    if function is __newobj_ex__:
        return function, args  # Let the native pickler diagnose the malformed triple.
    return function, tuple(graph.defer(value) for value in tuple.__iter__(args))


def _worker_search_reduction(reduced, replacements, graph):
    if not replacements or not isinstance(reduced, tuple) or not 2 <= tuple.__len__(reduced) <= 6:
        return reduced
    # Pickle reads reduction fields directly, even on a tuple subclass.
    fields = tuple.__getitem__(reduced, slice(None))
    streams = [i for i in range(3, min(5, len(fields)))
               if getattr_static(type(fields[i]), '__next__', _MISSING) is not _MISSING]
    graph.replacements = {key: lru_cache(maxsize=1)(make) for key, make in replacements.items()}

    def worker_items(iterator, dictitems):
        # Pickle can fetch the next item before writing the previous one.
        # Retain the original reference until pickle actually writes it.
        while True:
            try:
                item = next(iterator)
            except StopIteration:
                return
            if not dictitems:
                yield graph.defer(item)
            elif isinstance(item, tuple) and tuple.__len__(item) == 2:
                key = tuple.__getitem__(item, 0)
                value = tuple.__getitem__(item, 1)
                yield key, graph.defer(value)
            else:
                yield item  # Let the native pickler diagnose a malformed pair.

    prepared = list(fields)
    args = fields[1]
    if isinstance(args, tuple):
        prepared[0], prepared[1] = _worker_constructor_args(fields[0], args, graph, fields[2] if len(fields) > 2 else None)
    if len(fields) > 2 and fields[2] is not None:
        # Native pickle writes state after consuming both item iterators.
        # They can legitimately update that state as their final action.
        prepared[2] = graph.defer(fields[2], state=True)
    for i in streams:
        prepared[i] = worker_items(fields[i], i == 4)
    return tuple(prepared)


class _WorkerPickleState:
    """Fold bindings belonging to one dump on a backend-owned pickler."""

    def __init__(self, batch, pickler, buffer, protocol):
        self.batch = batch.batch
        self.search = batch.search
        self.replacements = batch.replacements
        self.protocol = protocol
        self.buffer = buffer
        self.primary = None
        self.dump_started = False
        self.id_prefix = urandom(16)
        self.bindings = []
        self.graph = None
        self.array_policy = None
        self.share_text = False
        self.raw_captures = None
        self.applied_raw = None
        self.conflicting_captures = False
        self.unverified_array = False
        self.fold_checks = []
        self.checked_field = getattr(batch.fold_arrays, 'checked_field', None)
        self.bind_originals = batch.bind_originals
        self.deferred_replacements = batch.deferred_replacements
        if self.replacements is not None:
            self.track_search(pickler, self.replacements)

    def track_search(self, pickler, replacements):
        self.replacements = replacements
        self.graph = _WorkerReductionGraph(pickler)
        self.start = self.scope = None
        self.end_marker = bytes(2)
        self.ends = []
        self.scoped_ids = False

    def external_id(self, value):
        return None

    def capture_policy(self, pickler):
        if self.raw_captures is not None:
            return self.raw_captures
        if self.applied_raw is not None:
            return self.applied_raw
        table = _pickler_dispatch_table(pickler)
        # Inspect concrete keys by identity. A speculative mapping lookup
        # could run __missing__, or a user-defined metaclass hash, twice.
        return issubclass(type(table), dict) and any(key is type(self.search) for key in tuple(dict.keys(table)))

    def select_capture_policy(self, raw):
        # Fast picklers can revisit a search. Its choices only constrain a
        # mapped capture after the stream actually used that capture policy.
        if self.applied_raw is not None and self.applied_raw != raw:
            self.conflicting_captures = True
        self.raw_captures = raw

    def fold_id(self, value):
        # Delimit the native serialization of each immediate value.
        # Keys and opaque objects keep their own independent reductions.
        graph = self.graph
        if value is graph.plan:
            return self.id_prefix
        if value is self.end_marker:
            self.scope, finished = self.ends.pop()
            if finished is not None:
                finished.open -= 1
                if not finished.open:
                    view = graph.open_views.pop(id(finished.source), None)
                    if view is not None:
                        parent, self.scope = self.scope, None
                        return _FinishReplay(graph, view, parent)
            return None
        if self.start is not None:
            if value is self.start[0]:
                _, self.scope = self.start
                self.start = None
                return self.external_id(value)
            return None
        scope = self.scope
        if scope is None:
            if id(type(value)) not in _CONTAINERS:
                return self.external_id(value)
            if type(value) is tuple:
                # No wrapper or mutable traversal cursor is needed for
                # an ordinary tuple. Its children keep their own pickler.
                known = graph.scopes.get(id(value))
                if known is None:
                    graph.scopes[id(value)] = _ContainerScope(value, False)
                    return self.external_id(value)
                if not known.active:
                    return self.external_id(value)
        active = False
        if scope is not None:
            scope.complete_entries = len(scope.entries)
            if scope.key:
                scope.name = value
            else:
                active = scope.active
                if type(scope.source) is not tuple:
                    scope.entries.append((scope.name, value) if scope.mapping else value)
            if scope.mapping:
                scope.key = not scope.key
        if id(type(value)) in _ATOMS:
            return self.external_id(value)
        if not active or id(value) not in graph.replacements:
            external = self.external_id(value)
            if external is not None:
                return external
        if not graph.pickler().fast and not graph.open_views and (not active or id(value) not in graph.replacements):
            if type(value) is list or type(value) is dict:
                previous = graph.scopes.get(id(value))
                if previous is not None and not previous.open and previous.active == active:
                    # Native pickle has already memoized this exact
                    # mutable shell. Its GET emits no further children.
                    return None
        self.scope = None
        self.scoped_ids = True
        token = _WorkerScope(graph, value, parent=scope, reference=True, active=active)
        if graph.open_views:
            updates = []
            for view in graph.open_views.values():
                stop = view.scope.complete_entries
                if stop > max(view.sent, view.scheduled):
                    view.scheduled = stop
                    updates.append(_SyncView(view, False))
            if updates:
                return _BeforeScope(token, tuple(updates))
        return token


class _PayloadPickleState(_WorkerPickleState):
    def external_id(self, value):
        key = id(value)
        if key not in self.external and not (
                self.separate_bytes and type(value) is bytes and len(value) >= 64 * 1024):
            return None
        # Hold the actual objects for the outer pickler. Equal byte strings
        # can be distinct, and a direct backend substitution need not
        # apply to a separately captured reference.
        if key not in self.positions:
            self.positions[key] = self.id_prefix + len(self.bindings).to_bytes(8, 'big')
            self.bindings.append(value)
        return self.positions[key]


_PERSISTENT_ID = Pickler.persistent_id
_LIVE_PERSISTENT_ID = isdatadescriptor(_PERSISTENT_ID)
_WorkerArrayPolicy = namedtuple('_WorkerArrayPolicy', 'native wrappers bindings transports')
_PICKLER_EXACT_DICT_LOOKUP = implementation.name == 'cpython' and version_info >= (3, 13)


def _empty_persistent_id(value):
    return None


def _pickler_dispatch_table(pickler, default=registered_reducers):
    # A Python attribute can shadow the C slot that actually selects reducers.
    try:
        return Pickler.dispatch_table.__get__(pickler, type(pickler))
    except AttributeError:
        return default


def _registered_reducer(pickler, kind, missing):
    table = _pickler_dispatch_table(pickler, missing)
    if table is missing:
        # The C pickler's default dict lookup propagates hash/equality
        # failures, even a KeyError. Only an absent entry is a miss.
        return registered_reducers.get(kind, missing)
    if _PICKLER_EXACT_DICT_LOOKUP and type(table) is dict:
        # CPython 3.13+ also distinguishes a missing key from a failing hash
        # for an explicit plain dict. Other mappings use subscription below.
        return table.get(kind, missing)
    try:
        return table[kind]
    except KeyError:
        return missing


def _instance_reduction(value, protocol):
    method = getattr(value, '__reduce_ex__', _MISSING)
    return value.__reduce__() if method is _MISSING else method(protocol)


def _call_pickler_method(method, owner, value):
    return method(owner(), value)


class _WorkerPickleStream(Pickler):
    """Capture the native pickle of the submitted batch with its fold bindings."""

    _dwd_primary_active = False

    if _LIVE_PERSISTENT_ID:
        # Older C picklers consult a writable callback slot on every object.
        # A backend's own Python method or descriptor precedes this shim in the MRO.
        @property
        def persistent_id(self):
            native = _PERSISTENT_ID.__get__(self, type(self))
            if self._dwd_primary_active and native is self._dwd_installed_id:
                native = self._dwd_native_id
            if native is _MISSING or native is _empty_persistent_id:
                raise AttributeError('persistent_id')
            return native

        @persistent_id.setter
        def persistent_id(self, callback):
            wrapped = self._dwd_primary_active and _PERSISTENT_ID.__get__(self, type(self)) is self._dwd_installed_id
            _PERSISTENT_ID.__set__(self, callback)  # Preserve the native callable check.
            if wrapped:
                self._dwd_install_id(callback)

        @persistent_id.deleter
        def persistent_id(self):
            _PERSISTENT_ID.__delete__(self)

        def _dwd_install_id(self, native):
            self._dwd_native_id = native
            callback = self._dwd_local_id if native is _MISSING or native is _empty_persistent_id else self._dwd_live_id
            self._dwd_installed_id = callback
            _PERSISTENT_ID.__set__(self, callback)

        def _dwd_live_id(self, value):
            # The backend may read, decorate or replace the C slot directly
            # during its callback. Resume with its final binding before the
            # C pickler visits a child, including after a backend veto.
            native = self._dwd_native_id
            _PERSISTENT_ID.__set__(self, native)
            try:
                token = native(value)
            finally:
                self._dwd_native_id = _PERSISTENT_ID.__get__(self, type(self))
                _PERSISTENT_ID.__set__(self, self._dwd_installed_id)
            if token is not None:
                raise PicklingError('Custom persistent IDs require a matching backend unpickler.')
            return self._dwd_local_id(value)

    def _dwd_checked_id(self, value):
        if self._dwd_native_id(value) is not None:
            raise PicklingError('Custom persistent IDs require a matching backend unpickler.')
        return self._dwd_local_id(value)

    def _dwd_select_id(self, native):
        self._dwd_native_id = native
        callback = self._dwd_checked_id
        # The native persistent-ID lookup can itself inspect reducer_override.
        # Only the C pickler's next lookup selects the worker reducer.
        self._dwd_lookup_reducer = self._dwd_state.replacements is not None or self._dwd_state.share_text
        return callback

    def dump(self, value):
        state = vars(self).get('_dwd_state')
        if state is None or value is not state.batch:
            return super().dump(value)
        if state.dump_started or state.buffer.tell() or state.buffer.getvalue():
            raise PicklingError(_OWNING_FOLD_MESSAGE)
        state.dump_started = True
        if state.deferred_replacements is not None:
            if (state.deferred_replacements is dict and state.array_policy is not None
                    and state.array_policy.bindings.selector_buffers):
                # These batches bind selector buffers but have no CV container
                # to replace. Keep the live reducer checks; the native memo
                # already preserves the identity of every untouched container.
                state.replacements = dict
            else:
                state.track_search(self, state.deferred_replacements)
                self._dwd_local_id = state.fold_id
        if _LIVE_PERSISTENT_ID:
            try:
                native = _PERSISTENT_ID.__get__(self, type(self))
            except AttributeError:
                native = _MISSING
            # CPython can keep a class method as an unbound function and
            # manufacture a fresh bound method on each descriptor read.
            if (type(native) is MethodType and native.__self__ is self
                    and _PERSISTENT_ID.__get__(self, type(self)) is not native):
                self._dwd_unbound_id = native
            self._dwd_install_id(native)
        else:
            # Newer C picklers select this hook at dump entry, before reducer_override.
            self._dwd_lookup_id = True
        self._dwd_primary_active = True
        self._dwd_lookup_reducer = _LIVE_PERSISTENT_ID and (state.replacements is not None or state.share_text)
        try:
            result = super().dump(value)
            if _LIVE_PERSISTENT_ID and _PERSISTENT_ID.__get__(self, type(self)) is not self._dwd_installed_id:
                raise PicklingError(_OWNING_FOLD_MESSAGE)
            if not self._dwd_lookup_reducer and (_LIVE_PERSISTENT_ID or not self._dwd_lookup_id):
                state.primary = self._dwd_capture_primary(state)
            return result
        finally:
            self._dwd_lookup_reducer = False
            self._dwd_primary_active = False
            if _LIVE_PERSISTENT_ID:
                if _PERSISTENT_ID.__get__(self, type(self)) is self._dwd_installed_id:
                    native = self._dwd_native_id
                    _PERSISTENT_ID.__set__(self, _empty_persistent_id if native is _MISSING else native)
                self._dwd_installed_id = None
            else:
                self._dwd_lookup_id = False
            self._dwd_native_id = None

    def _dwd_capture_primary(self, state):
        # Capture the memo and external references before a backend can clear
        # them or write a trailer. The ordinary worker loader reads one object.
        serialized = state.buffer.getvalue()
        if not serialized:
            raise PicklingError(_OWNING_FOLD_MESSAGE)
        bindings = tuple(state.bindings)
        if state.graph is not None and (state.start is not None or state.ends):
            raise PicklingError(_OWNING_FOLD_MESSAGE)
        if state.unverified_array:
            raise PicklingError(_UNVERIFIED_FOLD_QUEUE)
        checks = []
        if state.fold_checks:
            memo = self.memo.copy()
            search = memo.get(id(state.search)) if state.bind_originals and state.raw_captures is False else None
            for original, payload in state.fold_checks:
                if id(original) not in memo:
                    raise PicklingError(_UNVERIFIED_FOLD_QUEUE)
                expected = payload.snapshot()
                aliases = None
                if search is not None and payload.source is not None:
                    source = memo.get(id(payload.source))
                    if source is not None:
                        # A late policy can separate the detached row from
                        # its own transport payload as well as from the raw
                        # source. Any of them may occur in the public graph.
                        prepared = tuple(memo[key][0] for key in (id(expected), id(payload)) if key in memo)
                        if prepared:
                            aliases = source[0], prepared
                checks.append((memo[id(original)][0], aliases,
                               expected.shape, expected.dtype.str, expected.tobytes()))
            checks = (None if search is None else search[0], checks, state.checked_field)
        if state.replacements is not None and (state.conflicting_captures
                                               or (state.applied_raw and state.raw_captures is None)):
            raise PicklingError("The mapped fold capture policy does not match the completed batch. "
                                "Build the folds from owning indices before creating the search and scorer.")
        if state.graph is None:
            if checks:
                return _load_worker_items, (serialized, bindings, state.id_prefix, (), None, checks)
            return (_load_worker_items, (serialized, bindings, state.id_prefix)) if bindings else (loads, (serialized,))
        if not bindings and not state.scoped_ids and not checks:
            return loads, (serialized,)
        views = state.graph.views
        plan = frozenset(key for key, view in views.items()
                         if state.graph.affected(view.scope.source, include_open=False))
        observations = {}
        partial_views = [views[key] for key in plan if views[key].points]
        if partial_views:
            memo = self.memo.copy()
            for view in partial_views:
                receiver = memo[id(view.scope.source)][0]
                for point in view.points:
                    observations[memo[id(point)][0]] = (point, receiver)
        return _load_worker_items, (serialized, bindings, state.id_prefix, plan, observations, checks)


_OWNING_FOLD_MESSAGE = ('Could not verify the original batch and its fold indices in the custom pickler\'s primary stream. '
                        'Build the folds from owning indices before creating the search and scorer.')
_UNVERIFIED_MAP_LAYOUT = ('Could not verify the native layout of an overlapping mapped view. '
                          'Build the folds and scorer from owning arrays before fitting.')
_PANDAS_SELECTOR_TRANSPORT = ('Cannot preserve mapped pandas fold indices with this worker serializer. '
                              'Build the folds and scorer with owning indices before fitting.')
_UNVERIFIED_FOLD_QUEUE = ('Cannot verify the joblib queue used to serialize mapped fold indices and scorer references. '
                          'Build the folds and scorer with owning indices or fit serially with n_jobs=1.')


def _stock_loky_pickler(base):
    from joblib.externals.loky.backend import reduction

    if base is not reduction.get_loky_pickler():
        return False
    name = reduction.get_loky_pickler_name()
    if name == 'pickle':
        return base.__bases__ == (Pickler,)
    cloudpickle = getattr(reduction, 'cloudpickle', None)
    return name == 'cloudpickle' and base.__bases__ == (getattr(cloudpickle, 'CloudPickler', None),)


def _cache_pickler_type(make):
    # A backend class can close over training data. Its adapter inherits
    # from it, so neither cache keys nor values may keep the classes alive.
    adapters = WeakValueDictionary()

    def reuse(base, *, loky):
        key = id(base), loky
        adapter = adapters.get(key)
        if adapter is None:
            adapter = adapters[key] = make(base, loky=loky)
        return adapter

    return reuse


@_cache_pickler_type
def _worker_pickler_type(base, *, loky):
    native_lookup = base.__getattribute__

    class BatchPickler(base, _WorkerPickleStream):
        def _dwd_reduce_worker_object(self, native, value):
            state = self._dwd_state
            search = value is state.search and state.replacements is not None
            arrays = state.array_policy
            bindings = arrays.bindings if arrays is not None else None
            selector = bindings and id(value) in bindings.selector_carriers
            if state.share_text and not selector:
                kind = type(value)
                text = _boxed_text_scalar(value)
                object_array = kind is np.ndarray and value.dtype.hasobject
                if text or object_array or kind is _WorkerFoldArgument or kind is _StoredText:
                    reduced = NotImplemented if native is _MISSING else native(value)
                    if reduced is not NotImplemented:
                        return reduced
                    registered = _registered_reducer(self, kind, _MISSING)
                    if object_array and _plain_object_array_reducer(registered):
                        # Joblib ordinarily nests a pickle of each object
                        # array. Its elements must use the same batch memo
                        # and scalar reducers as estimator and scorer state.
                        _reject_mapped_objects(value, _UNVERIFIED_EXECUTOR)
                        return np.ndarray.__reduce_ex__(value, state.protocol)
                    if registered is not _MISSING:
                        return registered(value)
                    if kind is _WorkerFoldArgument:
                        # Multiprocessing uses stdlib pickle for the batch.
                        # Its feature stream can still use cloudpickle for
                        # local classes and for state shared across labels.
                        return value._worker_reduction(state.protocol, 'base' if state.multiprocessing_text else True)
                    if kind is _StoredText and _supports_numpy_text_class(type(value.value)):
                        # Fitted class arrays use this proxy in independent
                        # pickle streams. Here its scalar has a lossless
                        # reducer and can share the enclosing batch memo.
                        return _as_is, (value.value,)
                    if text and _supports_numpy_text_class(kind):
                        return _reduce_text_scalar(value)
                    return _instance_reduction(value, state.protocol)
            if not search:
                if arrays is None or (not selector and type(value) is not np.ndarray and type(value) is not np.memmap
                                      and type(value) is not _FoldNdarrayPayload):
                    return NotImplemented if native is _MISSING else native(value)
            kind = type(value)
            replacements = state.replacements() if search else None
            reduced = NotImplemented if native is _MISSING else native(value)
            used_array_wrapper = False
            if reduced is NotImplemented:
                missing = object()
                registered = _registered_reducer(self, kind, missing)
                if search:
                    state.select_capture_policy(registered is not missing)
                elif selector:
                    if registered is not missing:
                        # Run the selected hook once so that its own failure
                        # wins. A replacement wrapper can omit its buffers.
                        registered(value)
                        raise PicklingError(_PANDAS_SELECTOR_TRANSPORT)
                elif ((kind is _FoldNdarrayPayload and registered is missing)
                      or (kind is not _FoldNdarrayPayload and registered is not None and registered is arrays.native[kind])):
                    # A dynamic table still gets its one native lookup. Only
                    # adapt the queue's own reducer or DWD's payload default.
                    registered = arrays.wrappers[kind]
                    used_array_wrapper = True
                reduced = (_instance_reduction(value, state.protocol) if registered is missing
                           else registered(value))
            elif search:
                state.select_capture_policy(True)
            elif selector:
                raise PicklingError(_PANDAS_SELECTOR_TRANSPORT)
            if (not search and not selector and not used_array_wrapper and arrays.bindings
                    and arrays.bindings.selector_capture(value)):
                # The backend's override or active dispatch table handled this
                # value. Its hook ran once and any exception already propagated.
                raise PicklingError(_PANDAS_SELECTOR_TRANSPORT)
            if not search and not selector and not used_array_wrapper and bindings:
                if kind is _FoldNdarrayPayload or id(value) in arrays.transports:
                    # The independent comparison itself must use its qualified
                    # transport even if an inner pickler replaces its table.
                    state.unverified_array = True
                else:
                    payload = bindings.get(id(value))
                    if state.bind_originals and not state.capture_policy(self):
                        if payload is None and bindings.overlapping_map(value) is not None:
                            payload = bindings.detached_view(value)
                    elif payload is not None and value is payload.source:
                        # Opaque user search state owns its raw captures.
                        payload = None
                    if payload is not None:
                        if value.dtype.kind not in 'biufc' or value.dtype.metadata is not None:
                            state.unverified_array = True
                        else:
                            # Preserve the real source as pickle's reduction
                            # target (including NEWOBJ's exact-class check).
                            # The worker verifies the actual restored object,
                            # including when no prepared alias was serialized.
                            state.fold_checks.append((value, payload))
            if reduced is NotImplemented:
                # A native reducer returned an invalid reduction. Let pickle
                # reject it without invoking that reducer again.
                return None
            if search and bindings and bindings.custom_selector_state:
                # Verify the state that the hook actually returned. A hook
                # can derive new captures that must retain its own meaning.
                public = vars(value)
                saved = reduced[2] if type(reduced) is tuple and len(reduced) >= 3 else None
                if (type(saved) is not dict or len(saved) != len(public)
                        or any(type(key) is not str for key in public)
                        or any(type(key) is not str or key not in public or public[key] is not item
                               for key, item in saved.items())):
                    raise PicklingError(_PANDAS_SELECTOR_TRANSPORT)
            if search and replacements and bindings and state.bind_originals and state.raw_captures is False:
                # The public and checked search folds can travel in the same
                # graph as a scorer's direct capture. Preserve that alias in
                # the native pickler even when its array policy reconstructs
                # a distinct, correctly valued (possibly read-only) array.
                table = _pickler_dispatch_table(self)
                if (state.fold_checks or type(table) is not dict or any(
                        reducer is None or dict.get(table, kind) is not reducer
                        for kind, reducer in arrays.native.items())):
                    memo = {}
                    replacements = {key: partial(_source_fold_records, make, bindings, memo)
                                    for key, make in replacements.items()}
            return _worker_search_reduction(reduced, replacements, state.graph) if search else reduced

    id_descriptor = getattr_static(base, 'persistent_id')
    if _LIVE_PERSISTENT_ID and id_descriptor is not _PERSISTENT_ID and isdatadescriptor(id_descriptor):
        # A backend descriptor may write the C slot from a reducer as well
        # as from persistent_id. Let its own setter run against the native
        # binding and then pick up its resulting slot.
        native_setattr = base.__setattr__

        def set_backend_attribute(pickler, name, value):
            if (name != 'persistent_id' or not pickler._dwd_primary_active
                    or _PERSISTENT_ID.__get__(pickler, type(pickler)) is not pickler._dwd_installed_id):
                return native_setattr(pickler, name, value)
            native = pickler._dwd_native_id
            _PERSISTENT_ID.__set__(pickler, _empty_persistent_id if native is _MISSING else native)
            try:
                return native_setattr(pickler, name, value)
            finally:
                pickler._dwd_install_id(_PERSISTENT_ID.__get__(pickler, type(pickler)))

        BatchPickler.__setattr__ = set_backend_attribute

    # Backend setup and subsequent callbacks see the backend's own hook. Only
    # the native stream receives the adapter, with the final binding.
    stock_lookup = (native_lookup is Pickler.__getattribute__
                    and getattr_static(base, '__getattr__', _MISSING) is _MISSING
                    and not isdatadescriptor(getattr_static(base, 'reducer_override', None)))
    if _LIVE_PERSISTENT_ID and stock_lookup and (not loky or _stock_loky_pickler(base)):
        def read_stock_reducer(pickler):
            state = vars(pickler)
            selected = state.get('_dwd_lookup_reducer', False)
            if selected:
                pickler._dwd_lookup_reducer = False
            if 'reducer_override' in state:
                native = state['reducer_override']
            else:
                parent = super(BatchPickler, pickler)
                if not selected:
                    return parent.reducer_override
                native = getattr(parent, 'reducer_override', _MISSING)
            return partial(pickler._dwd_reduce_worker_object, native) if selected else native

        def set_stock_reducer(pickler, native):
            vars(pickler)['reducer_override'] = native

        def delete_stock_reducer(pickler):
            try:
                del vars(pickler)['reducer_override']
            except KeyError:
                raise AttributeError('reducer_override') from None

        # Stock serializers use ordinary attribute lookup. Keep that fast path
        # for the many other attributes read while tracking fold references.
        BatchPickler.reducer_override = property(read_stock_reducer, set_stock_reducer, delete_stock_reducer)
    else:
        has_fallback = getattr_static(base, '__getattr__', _MISSING) is not _MISSING

        def read_custom_attribute(pickler, name):
            if name == 'persistent_id' and vars(pickler).get('_dwd_lookup_id'):
                pickler._dwd_lookup_id = False
                try:
                    native = native_lookup(pickler, name)
                except AttributeError:
                    # Let Python dispatch the backend's __getattr__ once.
                    # A lookup may have side effects even when it fails.
                    if has_fallback:
                        pickler._dwd_fallback_id = True
                    raise
                return pickler._dwd_select_id(native)
            if name != 'reducer_override' or not vars(pickler).get('_dwd_lookup_reducer'):
                return native_lookup(pickler, name)
            pickler._dwd_lookup_reducer = False
            try:
                native = native_lookup(pickler, name)
            except AttributeError:
                native = _MISSING
                fallback = getattr(super(BatchPickler, pickler), '__getattr__', None)
                if fallback is not None:
                    try:
                        native = fallback(name)
                    except AttributeError:
                        pass
            return partial(pickler._dwd_reduce_worker_object, native)

        BatchPickler.__getattribute__ = read_custom_attribute
        if not _LIVE_PERSISTENT_ID and has_fallback:
            def read_custom_fallback(pickler, name):
                selected = name == 'persistent_id' and vars(pickler).pop('_dwd_fallback_id', False)
                native = super(BatchPickler, pickler).__getattr__(name)
                if selected:
                    return pickler._dwd_select_id(native)
                return native

            BatchPickler.__getattr__ = read_custom_fallback
    return BatchPickler


_SUBMISSION_LOCK = Lock()


class _SubmissionPool:
    """Forward to joblib's pool, adapting only a registered native batch."""

    def __init__(self, pool):
        self.pool = pool
        self.batches = {}

    def __getattr__(self, name):
        return getattr(self.pool, name)

    def adapt(self, batch, outgoing):
        with _SUBMISSION_LOCK:
            worker = self.batches.get(id(batch))
            if worker is None and type(batch) is BatchedCalls:
                # A dispatcher may rebuild the call containers and reorder
                # keyword keys. Match calls in submission order by callable
                # and argument identity. Mapped folds require the original batch.
                for current in self.batches.values():
                    if current.allow_rebatch and _same_fold_arguments(current.batch, batch):
                        return _WorkerSearchBatch(outgoing, current.backend, current.search, None)
            if worker is not None and worker.batch is batch:
                worker.forwarded = True
                if outgoing is batch:
                    return worker
                # Multiprocessing submits a traceback wrapper around the
                # registered batch. Keep the fold bindings on that submission.
                wrapped = type(worker)(outgoing, worker.backend, worker.search, worker.replacements)
                wrapped.fold_arrays = worker.fold_arrays
                wrapped.bind_originals = worker.bind_originals
                wrapped.deferred_replacements = worker.deferred_replacements
                wrapped.result_token = worker.result_token
                return wrapped
        return outgoing

    def submit(self, fn, *args, **kwargs):
        return self.pool.submit(self.adapt(fn, fn), *args, **kwargs)

    def apply_async(self, func, *args, **kwargs):
        traceback_wrapper = getattr(modules.get('joblib._utils'), '_TracebackCapturingWrapper', None)
        if traceback_wrapper is None:
            raise RuntimeError('The joblib worker wrapper changed during search. Use n_jobs=1.')
        batch = func.func if type(func) is traceback_wrapper else func
        return self.pool.apply_async(self.adapt(batch, func), *args, **kwargs)


def _same_fold_arguments(original, submitted):
    expected = vars(original).get('items')
    actual = vars(submitted).get('items')
    return (type(expected) is list and type(actual) is list and bool(expected) and len(expected) == len(actual)
            and all(_same_fold_call(a, b) for a, b in zip(actual, expected)))


def _same_fold_call(actual, expected):
    if (type(actual) is not tuple or type(expected) is not tuple or len(actual) != 3 or len(expected) != 3
            or actual[0] is not expected[0]):
        return False
    _, args, kwargs = actual
    _, original_args, original_kwargs = expected
    if (type(args) is not tuple or type(original_args) is not tuple or len(args) != len(original_args)
            or any(a is not b for a, b in zip(args, original_args))):
        return False
    if type(kwargs) is not dict or type(original_kwargs) is not dict or len(kwargs) != len(original_kwargs):
        return False
    # Build a private index of exact strings. Looking up a name in a
    # caller dictionary could run a str subclass's equality or hash hook.
    names = {}
    for key, value in original_kwargs.items():
        if type(key) is not str:
            return False
        names[key] = value
    return all(type(key) is str and key in names and names[key] is value for key, value in kwargs.items())


def _dispatch_native_batch(parallel, dispatch, worker, *, required=True):
    # A custom submitter sees the real BatchedCalls. Its configured pickler
    # then reduces that same object inside the worker-state adapter, even if
    # the reducer copies the list of jobs or overrides the batch's methods.
    attr = '_workers' if isinstance(worker.backend, LokyBackend) else '_pool'
    state = vars(worker.backend)
    key = id(worker.batch)
    worker.forwarded = False
    worker.allow_rebatch = not required
    with _SUBMISSION_LOCK:
        pool = state[attr]
        if type(pool) is not _SubmissionPool:
            pool = state[attr] = _SubmissionPool(pool)
        existing = pool.batches.get(key)
        if existing is None:
            pool.batches[key] = worker
    if existing is not None:
        # A mapped-fold adapter already owns this physical submission.
        return dispatch(worker.batch)
    try:
        result = dispatch(worker.batch)
        if required and not worker.forwarded and not parallel._aborting:
            raise RuntimeError('The custom backend did not forward the batch to its joblib pool. '
                               'Build the folds and scorer with owning index arrays.')
        return result
    finally:
        with _SUBMISSION_LOCK:
            del pool.batches[key]
            if not pool.batches and state.get(attr) is pool:
                state[attr] = pool.pool


_UNVERIFIED_WORKER_RESULTS = ('Cannot verify every worker result passed through fold preparation. '
                              'Use owning fold and scorer arrays or fit with n_jobs=1.')
_PreparedResult = namedtuple('_PreparedResult', 'token index value')
_PreparedItems = namedtuple('_PreparedItems', 'token items')


class _LocalFoldCall:
    """Remember the actual result of a fold executed in this address space."""

    __slots__ = ('function', 'results', 'index', 'arguments')

    def __init__(self, function, results):
        self.function = function
        self.results = results
        self.index = len(results)
        self.arguments = None
        results.append(_MISSING)

    def __call__(self, *args, **kwargs):
        expected = self.arguments
        if (expected is None or len(args) != len(expected[0]) or len(kwargs) != len(expected[1])
                or any(left is not right for left, right in zip(args, expected[0]))
                or any(kwargs.get(key, _MISSING) is not value for key, value in expected[1].items())):
            raise ValueError(_UNVERIFIED_WORKER_RESULTS)
        result = self.function(*args, **kwargs)
        self.results[self.index] = result
        return result

    def __reduce__(self):
        # Transport the original fold. Only a local invocation may record its
        # result in the parent. Worker verification belongs to the real batch.
        return _as_is, (self.function,)


def _observe_inline_folds(parallel, tasks, expected, results):
    # Leave every submitted packet on sklearn's ordinary delayed-call path.
    # Joblib selects its sequential iterator only after resolving the actual
    # width. Instrument the calls in that iterator, never a backend submission.
    method = '_get_sequential_output'
    sequential = getattr_static(parallel, method, None)
    if not joblib_definition(sequential, _joblib_parallel, 'Parallel._get_sequential_output'):
        return parallel(tasks)

    def observe(iterable):
        def local_tasks():
            for index, (function, args, kwargs) in enumerate(iterable):
                if index >= len(expected) or expected[index] is None or expected[index][0] is not function:
                    raise ValueError(_UNVERIFIED_WORKER_RESULTS)
                call = _LocalFoldCall(function, results)
                call.arguments = expected[index][1:]
                expected[index] = None
                yield call, args, kwargs

        return sequential(parallel, local_tasks())

    state = vars(parallel)
    if method in state:
        return parallel(tasks)
    state[method] = observe
    try:
        return parallel(tasks)
    finally:
        if state.get(method) is observe:
            del state[method]


class _SharedMemoryFold:
    """Keep the complete fold, including any mapped object slots, in this process."""

    __slots__ = ('function', 'args', 'kwargs')

    def __init__(self, function):
        self.function = function

    def __call__(self):
        return self.function(*self.args, **self.kwargs)

    def __reduce__(self):
        raise _FileBackedObjectError()


class _PreparedBatch:
    """Mark results only when executing the batch restored by the worker serializer."""

    def __init__(self, token, loader, arguments):
        self.token = token
        self.batch = loader(*arguments)

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, 'batch'), name)

    def __call__(self, *args, **kwargs):
        results = self.batch(*args, **kwargs)
        if type(results) not in (list, tuple):
            # Multiprocessing returns a traceback object when a job raises.
            return results
        return [_PreparedResult(self.token, i, value) for i, value in enumerate(results)]


class _BatchTextReducers(dict):
    """Use the configured table first, including for NumPy text subclasses."""

    def __missing__(self, kind):
        if issubclass(kind, (np.str_, np.bytes_)) and _supports_numpy_text_class(kind):
            return _reduce_text_scalar
        raise KeyError(kind)


def _plain_object_array_reducer(reducer):
    module = modules.get('joblib._memmapping_reducer')
    return (type(module) is ModuleType and type(reducer) is vars(module).get('ArrayMemmapForwardReducer')
            and joblib_definition(getattr_static(type(reducer), '__call__'), module,
                                  'ArrayMemmapForwardReducer.__call__')
            and vars(module).get('dumps') is dumps and vars(module).get('loads') is loads
            and np.ndarray not in registered_reducers)


def _stock_text_batch(base, pickler, batch, stream, protocol):
    dump = pickler.dump
    table = _pickler_dispatch_table(pickler)
    if type(table) is not dict or not _stock_builtin_fold_stream(base, pickler, dump):
        dump(batch)
        return loads, (stream.getvalue(),)
    # Only this initialized pickler uses the local table. Its configured
    # reducer_override retains normal precedence. Numeric arrays continue
    # through the joblib reducer and temporary-file manager from this queue.
    table = _BatchTextReducers(table)
    array_reducer = table.get(np.ndarray)
    if _plain_object_array_reducer(array_reducer):
        def array(value):
            if value.dtype.hasobject and _plain_object_array_reducer(array_reducer):
                _reject_mapped_objects(value, _UNVERIFIED_EXECUTOR)
                return np.ndarray.__reduce_ex__(value, protocol)
            return array_reducer(value)
        table[np.ndarray] = array
    table.setdefault(_WorkerFoldArgument, lambda value: value._worker_reduction(protocol, True))
    table.setdefault(_StoredText, lambda item: (_as_is, (item.value,)) if _supports_numpy_text_class(type(item.value))
                     else item.__reduce_ex__(protocol))
    base._set_dispatch_table(pickler, table)
    dump(batch)
    return loads, (stream.getvalue(),)


class _WorkerSearchBatch:
    """Adapt one search's outgoing reduction without modifying the search."""

    def __init__(self, batch, backend, search, replacements, data=None):
        self.batch = batch
        self.backend = backend
        self.search = search
        self.replacements = replacements
        self.data = data
        self.fold_arrays = None
        self.bind_originals = False
        self.deferred_replacements = None
        self.result_token = None

    def __len__(self):
        return len(self.batch)

    def __getitem__(self, index):
        # Iterating an outgoing envelope would expose the unprepared jobs.
        raise ValueError(_UNVERIFIED_WORKER_RESULTS)

    def __call__(self):
        raise ValueError(_UNVERIFIED_WORKER_RESULTS)

    def __reduce_ex__(self, protocol):
        if self.data is not None:
            # Let the outer queue choose the serializer for external task
            # items. Its private marker also carries the actual protocol.
            if self.fold_arrays and self.fold_arrays.selector_buffers:
                raise PicklingError(_PANDAS_SELECTOR_TRANSPORT)
            items = _ExternalSerialization(self, protocol)
            return _PreparedItems, (self.result_token, items)
        if (not self.fold_arrays and self.replacements is None and self.deferred_replacements is None
                and _fold_serializer(self.backend, dispatch=True)[0] not in ('native', 'forward')):
            # The active loky pickler can change after split preparation.
            reduction = _as_is, (self.batch,)
        else:
            reduction = self.encode(protocol)
        if self.result_token is None:
            return reduction
        return _PreparedBatch, (self.result_token, *reduction)

    def _array_reducers(self, native, pickler, transports):
        fold_arrays = self.fold_arrays
        bind_originals = self.bind_originals
        owner = ref(pickler)

        # The outer caller's arrays retain their requested mapping mode.
        # Only a writable, detached fold temporary can use a private
        # mapping instead of eagerly copying that temporary in every task.
        mapping_disabled = getattr(native[np.ndarray], '_mmap_mode', _MISSING) is None

        def reduce_fold(payload):
            if native[np.ndarray] is None:
                # Supply the comparison and the shared worker alias through
                # immutable bytes independently of an unfamiliar array hook.
                value = payload.snapshot()
                return _fold_from_bytes, (value.tobytes(), value.dtype.str, value.shape, value.flags.writeable)
            restore, args = payload.__reduce__()
            transport, writeable = args
            if fold_arrays is not None:
                transports[id(transport)] = (transport, writeable or mapping_disabled)
            return restore, args

        def reduce_array(value):
            if fold_arrays is None:
                return native[type(value)](value)
            entry = transports.get(id(value))
            if entry is not None and entry[1]:
                if mapping_disabled:
                    # A finite size threshold can otherwise select joblib's
                    # temporary memmap loader even with mmap_mode=None.
                    return loads, (dumps(value, protocol=HIGHEST_PROTOCOL),)
                reduced = native[type(value)](value)
                if _JOBLIB_TEMP_LOADER is not None and len(reduced) == 2 and reduced[0] is _JOBLIB_TEMP_LOADER:
                    args = reduced[1]
                    if len(args) == 3 and args[1] in ('r', 'r+', 'w+'):
                        # Keep joblib's own file and resource-tracker reference.
                        return reduced[0], (args[0], 'c', args[2])
                return reduced
            payload = fold_arrays.get(id(value))
            if payload is None or value is payload.source:
                # A backend can install a search reducer in dump, including
                # through a mapping with a dynamic lookup. Preserve raw
                # captures in opaque state without probing that mapping.
                # A subclass can supply its own pickle state while sending
                # selected pandas buffers through joblib's native reducers.
                # Continue to honor its ordinary captures and its state hook.
                if (not bind_originals and not fold_arrays.selector_capture(value)
                        or payload is None and (value.base is None or value.dtype.hasobject)):
                    return native[type(value)](value)
                pickler = owner()
                state = vars(pickler).get('_dwd_state')
                if state.capture_policy(pickler):
                    if fold_arrays.selector_capture(value):
                        raise PicklingError(_PANDAS_SELECTOR_TRANSPORT)
                    # Joblib's actual recipe contains the mode and order it
                    # just read. Use it for both early and selected raw views.
                    reduced = native[type(value)](value)
                    if state.applied_raw is None and (payload is not None or fold_arrays.raw_overlap(value, reduced)):
                        state.applied_raw = True
                    return reduced
                if payload is None:
                    backing = fold_arrays.overlapping_map(value)
                    if backing is None:
                        return native[type(value)](value)
                    # A subclass can store an alias and expose its canonical
                    # mode through a getter. Prefer the mode the folds used.
                    mode = fold_arrays.modes.get(id(backing), _MISSING)
                    if mode is _MISSING:
                        mode = _map_mode_text(getattr_static(backing, 'mode', None))
                    if mode in ('r', 'r+', 'w+'):
                        fortran = (np.ndarray.ndim.__get__(backing) > 1
                                   and np.ndarray.flags.__get__(backing).f_contiguous)
                        if not _unsafe_mapped_layout(value, None, mode=mode, fortran=fortran):
                            reduced = native[type(value)](value)
                            if fold_arrays.reopen_needs_snapshot(value, reduced) is not False:
                                raise PicklingError(_UNVERIFIED_MAP_LAYOUT)
                            return reduced
                    if not _unsafe_mapped_layout(value, backing):
                        raise PicklingError(_UNVERIFIED_MAP_LAYOUT)
                    payload = fold_arrays.detached_view(value)
                state.applied_raw = False
            return _as_is, (payload,)

        def release():
            # A backend can save or wrap these reducers in a replacement table.
            nonlocal fold_arrays
            fold_arrays = None
            transports.clear()

        return {np.ndarray: reduce_array, np.memmap: reduce_array, _FoldNdarrayPayload: reduce_fold}, release

    def encode(self, protocol, forking=False, *, check_late_inputs=False):
        # The feeder supplies its protocol. Reuse the queue's exact reducers,
        # including joblib's memmapping policy and its temporary-file manager.
        native_arrays = None
        if self.fold_arrays:
            # Submission and serialization can run on different threads. A
            # batch admitted on the stock path must still have its qualified
            # array reducers here, even when only a scorer carries the folds.
            policy, reducers = _fold_serializer(self.backend, dispatch=True)
            if policy not in ('native', 'forward') or forking:
                raise PicklingError(_PANDAS_SELECTOR_TRANSPORT if self.fold_arrays.selector_buffers
                                    else _UNVERIFIED_FOLD_QUEUE)
            from joblib._memmapping_reducer import ArrayMemmapForwardReducer

            native_arrays = {kind: reducers.get(kind) for kind in (np.ndarray, np.memmap)}
            for kind, reducer in native_arrays.items():
                if type(reducer) is not ArrayMemmapForwardReducer:
                    native_arrays[kind] = None
        if forking:
            from multiprocessing.reduction import ForkingPickler

            base = ForkingPickler
            reducers = None
        elif isinstance(self.backend, MultiprocessingBackend):
            from joblib.pool import CustomizablePickler

            base = CustomizablePickler
            if not self.fold_arrays:
                pool = getattr(self.backend, '_pool', None)
                reducers = getattr(getattr(pool, '_inqueue', None), '_reducers', None)
        else:
            from joblib.externals.loky.backend.reduction import get_loky_pickler

            base = get_loky_pickler()
            if not self.fold_arrays:
                workers = getattr(self.backend, '_workers', None) if isinstance(self.backend, LokyBackend) else None
                reducers = getattr(getattr(workers, '_call_queue', None), '_reducers', None)
        stream = BytesIO()
        # Joblib can reduce an owning array to a large immutable pickle blob.
        # Hand those bytes to the original queue once instead of copying them
        # into this batch's metadata and then into the queue a second time.
        separate_bytes = self.data is None and (type(self.backend) is LokyBackend
                          or self.fold_arrays and isinstance(self.backend, LokyBackend))
        separate_values = separate_bytes or self.data is not None
        native_state = self.replacements is None
        share_text = (not forking and not check_late_inputs
                      and _fold_serializer(self.backend, dispatch=True)[0] in ('native', 'forward'))
        adapted = (separate_values or not native_state or self.deferred_replacements is not None
                   or check_late_inputs or share_text)
        if (share_text and isinstance(self.backend, LokyBackend) and self.data is None and not self.fold_arrays
                and native_state and self.deferred_replacements is None
                and not _PICKLER_EXACT_DICT_LOOKUP
                and _stock_builtin_fold_stream(base, None, getattr_static(base, 'dump'))):
            pickler = base(stream, reducers=reducers, protocol=protocol)
            return _stock_text_batch(base, pickler, self.batch, stream, protocol)
        cls = (_worker_pickler_type(base, loky=not forking and not isinstance(self.backend, MultiprocessingBackend))
               if adapted else base)
        pickler = cls(stream, protocol) if forking else cls(stream, reducers=reducers, protocol=protocol)
        release = None
        array_policy = None
        state = None
        try:
            if native_arrays is not None:
                transports = {}
                array_reducers, release = self._array_reducers(native_arrays, pickler, transports)
                array_policy = _WorkerArrayPolicy(native_arrays, array_reducers, self.fold_arrays, transports)
            if not adapted:
                if self.fold_arrays and self.fold_arrays.selector_buffers:
                    raise PicklingError(_PANDAS_SELECTOR_TRANSPORT)
                if self.fold_arrays:
                    raise PicklingError(_UNVERIFIED_FOLD_QUEUE)
                pickler.dump(self.batch)
                return loads, (stream.getvalue(),)

            state_type = _PayloadPickleState if separate_values else _WorkerPickleState
            state = state_type(self, pickler, stream, protocol)
            state.array_policy = array_policy
            state.share_text = share_text
            if share_text:
                state.multiprocessing_text = isinstance(self.backend, MultiprocessingBackend)
            if separate_values:
                state.external = self.data or {}
                state.separate_bytes = separate_bytes
                state.positions = {}
            vars(pickler)['_dwd_state'] = state
            local_id = state.external_id if native_state else state.fold_id
            if check_late_inputs:
                # Observe the actual primary serialization, including fold
                # records or their aliases reached only through the scorer.
                def checked_id(value):
                    if isinstance(value, np.ndarray):
                        try:
                            _reject_mapped_objects(value, _UNVERIFIED_EXECUTOR)
                        except ValueError:
                            raise _LateMappedInput from None
                        if _needs_process_snapshot(value, _UNVERIFIED_EXECUTOR):
                            raise _LateMappedInput
                        if _boxed_text_target(value, None):
                            raise _LateMappedInput
                    elif _boxed_text_scalar(value):
                        raise _LateMappedInput
                    return local_id(value)

                pickler._dwd_local_id = checked_id
            else:
                pickler._dwd_local_id = local_id
            pickler.dump(self.batch)
            # An ordinary unpickler consumes the first stream. A later dump or
            # a backend retry cannot certify bytes it wrote by another route.
            primary = state.primary
            if primary is None:
                raise PicklingError(_OWNING_FOLD_MESSAGE)
            serialized = primary[1][0]
            delivered = stream.getvalue()
            if delivered is not serialized and not delivered.startswith(serialized):
                raise PicklingError(_OWNING_FOLD_MESSAGE)
            return primary
        finally:
            if release is not None:
                release()
            if state is not None:
                fields = vars(pickler)
                fields.pop('_dwd_state', None)
                fields.pop('_dwd_local_id', None)
                unbound = fields.pop('_dwd_unbound_id', None)
                if unbound is not None and _PERSISTENT_ID.__get__(pickler, type(pickler)) is unbound:
                    # Restore CPython's non-owning class-method binding after
                    # the outer backend has completed its own post-dump work.
                    _PERSISTENT_ID.__set__(pickler, partial(_call_pickler_method, unbound.__func__, ref(pickler)))
                if state.graph is not None:
                    # The native memo can hold a private scope or replay view.
                    # Detach the graph's own references even after a veto.
                    state.graph.replacements.clear()
                    state.graph.scopes.clear()
                    state.graph.views.clear()
                    state.graph.open_views.clear()


_LATE_PROCESS_INPUTS = ('The executor selected process workers after serial fold preparation. '
                        'Use owning features, targets, fit parameters and fold indices, including '
                        'references retained by splitters or scorers, or a shared-memory backend.')


class _LateMappedInput(Exception):
    pass


def _reject_late_job():
    raise ValueError(_LATE_PROCESS_INPUTS)


class _LateProcessBatch(_WorkerSearchBatch):
    """Only a batch actually submitted after serial preparation needs this check."""

    def __reduce_ex__(self, protocol):
        if _fold_serializer(self.backend, dispatch=True)[0] not in ('native', 'forward'):
            raise PicklingError(_LATE_PROCESS_INPUTS)
        try:
            reduction = self.encode(protocol, check_late_inputs=True)
        except _LateMappedInput:
            # Deliver an ordinary job error outside sklearn's scoring policy.
            # No part of the rejected batch is sent to a worker.
            reduction = _as_is, (_reject_late_job,)
        return _PreparedBatch, (self.result_token, *reduction)


class _ExternalSerialization:
    def __init__(self, batch, protocol):
        self.batch = batch
        self.protocol = protocol

    def __reduce__(self):
        return self.batch.encode(self.protocol)


def _encode_forking_items(marker):
    return marker.batch.encode(marker.protocol, forking=True)


@lru_cache(maxsize=1)
def _register_external_marker():
    # A custom backend may hand its items to multiprocessing, which maintains
    # a separate native dispatch table. Register only our transport marker.
    from multiprocessing.reduction import ForkingPickler

    ForkingPickler.register(_ExternalSerialization, _encode_forking_items)


def _count_container_writes(serialized, observations):
    # A restore hook can change a partially populated list or dictionary.
    # Count the entries committed by pickle at each observation point from
    # the original stream, preserving the native order without rerunning hooks.
    from pickletools import genops, markobject, stackslice

    counts = dict.fromkeys((receiver for _, receiver in observations.values()), 0)
    points = {}
    stack = []
    marks = []
    memoized = set()
    for opcode, arg, _ in genops(serialized):
        name = opcode.name
        before, after = opcode.stack_before, opcode.stack_after
        if name == 'MARK':
            marks.append(len(stack))
            stack.append(None)
        elif name in ('MEMOIZE', 'PUT', 'BINPUT', 'LONG_BINPUT'):
            index = len(memoized) if name == 'MEMOIZE' else arg
            memoized.add(index)
            if index in counts:
                stack[-1] = index
            if index in observations:
                point, receiver = observations[index]
                points[point] = counts[receiver]
        elif name in ('GET', 'BINGET', 'LONG_BINGET'):
            stack.append(arg if arg in counts else None)
        elif name == 'DUP':
            stack.append(stack[-1])
        elif stackslice in before:
            mark = marks.pop()
            if name in ('SETITEMS', 'APPENDS', 'ADDITEMS'):
                receiver = stack[mark - 1]
                if receiver is not None and name != 'ADDITEMS':
                    items = len(stack) - mark - 1
                    counts[receiver] += items // 2 if name == 'SETITEMS' else items
                del stack[mark:]
            else:
                del stack[mark - before.index(markobject):]
                stack.extend([None] * len(after))
        elif name in ('SETITEM', 'APPEND', 'BUILD'):
            if name != 'BUILD' and stack[-len(before)] is not None:
                counts[stack[-len(before)]] += 1
            del stack[1 - len(before):]
        else:
            if name == 'POP' and marks and len(stack) == marks[-1] + 1:
                marks.pop()
            del stack[len(stack) - len(before):]
            stack.extend([None] * len(after))
    return points


def _search_uses_separate_fold(search, separate, checked_field):
    # A saving hook can replace the active array policy after the search was
    # written. Check its actual restored public and checked fold references.
    # Detached task arguments alone do not expose an alias through the search.
    fields = vars(search)
    pending = [fields.get('cv'), fields.get(checked_field)]
    seen = set()
    while pending:
        item = pending.pop()
        key = id(item)
        if key in separate:
            return True
        if key in seen:
            continue
        seen.add(key)
        if isinstance(item, list):
            pending.extend(list.__iter__(item))
        elif isinstance(item, tuple):
            pending.extend(tuple.__iter__(item))
        elif isinstance(item, deque):
            pending.extend(deque.__iter__(item))
        elif _stored_cv(item):
            pending.extend(vars(item).values())
        elif type(item) is dict:
            pending.extend(item.values())
        elif type(item) in (np.ndarray, np.memmap):
            if item.dtype.hasobject:
                pending.extend(item.flat)
        elif item is not None and type(item) not in (int, float, bool, str, bytes):
            # An opaque record can reveal a stored index through its own code.
            return True
    return False


def _load_worker_items(serialized, bindings, id_prefix, changed=(), observations=None, fold_checks=()):
    writes = _count_container_writes(serialized, observations) if observations else {}
    reader = Unpickler(BytesIO(serialized))

    def persistent_load(token):
        if type(token) is _ScopeReference:
            return token.value
        if type(token) is bytes and token.startswith(id_prefix):
            if token == id_prefix:
                return changed, writes
            if len(token) == len(id_prefix) + 8:
                index = int.from_bytes(token[-8:], 'big')
                if index < len(bindings):
                    return bindings[index]
        raise UnpicklingError('Custom persistent IDs require a matching backend unpickler.')

    reader.persistent_load = persistent_load
    batch = reader.load()
    if fold_checks:
        memo = reader.memo.copy()
        separate = set()
        search, checks, checked_field = fold_checks
        for index, aliases, shape, dtype, data in checks:
            value = memo.get(index)
            if (type(value) not in (np.ndarray, np.memmap) or value.shape != shape
                    or value.dtype.str != dtype or value.tobytes() != data):
                return _reject_fold_job
            if aliases is not None:
                source, prepared = aliases
                separate.update(id(memo[other]) for other in prepared if memo[source] is not memo[other])
        if separate and _search_uses_separate_fold(memo[search], separate, checked_field):
            return _reject_fold_job
    return batch


class _WorkerBatchItem:
    def __init__(self, items, index):
        self.items = items
        self.index = index

    def __call__(self, *visible_args, **visible_kwargs):
        if type(self.items) is not _PreparedItems:
            raise ValueError(_UNVERIFIED_WORKER_RESULTS)
        function, args, kwargs, positions = self.items.items[self.index]
        args = list(args)
        for position in positions:
            args[position] = visible_args[position]
        result = function(*args, **kwargs, **visible_kwargs)
        return _PreparedResult(self.items.token, self.index, result)


def _prepare_external_batch(batch, backend, search, replacements, result_token):
    _register_external_marker()
    data = {}
    packed = []
    items = _WorkerSearchBatch(packed, backend, search, replacements, data)
    items.result_token = result_token
    visible = []
    for index, (function, args, kwargs) in enumerate(batch.items):
        # External backends can substitute X/y and any direct array argument
        # (including train/test) by position or keyword before serialization.
        positions = [i for i, value in enumerate(args) if i in (1, 2) or isinstance(value, np.ndarray)]
        visible_args = [None] * len(args)
        packed_args = list(args)
        for position in positions:
            visible_args[position] = args[position]
            packed_args[position] = None
        visible_kwargs = {key: value for key, value in kwargs.items() if isinstance(value, np.ndarray)}
        packed_kwargs = {key: value for key, value in kwargs.items() if key not in visible_kwargs}
        for value in (*visible_args, *visible_kwargs.values()):
            if value is not None and type(value) not in (str, bytes, bool, int, float, complex):
                data[id(value)] = value
        packed.append((function, packed_args, packed_kwargs, positions))
        visible.append((_WorkerBatchItem(items, index), tuple(visible_args), visible_kwargs))
    batch.items = visible


def _checked_cv_source(code):
    # Compare the native "cv = cv or ..." selection to this
    # interpreter's two supported forms, ignoring the private slot names.
    if code.co_argcount < 2:
        return None
    cv_arg = code.co_varnames[1]
    checked = None

    def from_search(cv):
        cv = cv or checked.splitter
        return bool(cv)

    def from_cell(cv):
        cv = cv or checked
        return bool(cv)

    def selection(body):
        ops = iter(get_instructions(body))
        for op in ops:
            if op.opname == 'RESUME':
                break
        result = []
        for op in ops:
            if not result and op.opname == 'NOP':
                continue
            result.append(op)
            if op.opname.startswith('STORE_FAST'):
                break
        return result

    actual = selection(code)
    if not actual or actual[-1].argval != cv_arg:
        return None
    for field, example in ((True, from_search), (False, from_cell)):
        expected = selection(example.__code__)
        if len(actual) != len(expected):
            continue
        # Check the short-circuit target and stack operations, including
        # the assignment destination. Only a source cell/field may vary.
        for op, ref_op in zip(actual, expected):
            if op.opname != ref_op.opname:
                break
            if 'JUMP' in op.opname:
                if op.argval != actual[-1].offset or ref_op.argval != expected[-1].offset:
                    break
            elif ref_op.argval == 'cv' and ref_op.opname.startswith(('LOAD_FAST', 'STORE_FAST')):
                if op.argval != cv_arg:
                    break
            elif op.opname not in ('LOAD_DEREF', 'LOAD_ATTR') and op.argval != ref_op.argval:
                break
        else:
            source, = (op.argval for op in actual if op.opname == 'LOAD_DEREF')
            if source not in code.co_freevars:
                return None
            if field:
                attribute, = (op.argval for op in actual if op.opname == 'LOAD_ATTR')
                return source, attribute
            return source, None
    return None


@lru_cache(maxsize=4)
def _fit_with_local_evaluator(fit_code):
    # A descriptor can execute user code on every lookup or assignment. Leave
    # sklearn's method dispatch intact and adapt its local evaluator instead.
    # Only the nested function constant changes in this private copy of fit.
    evaluators = []
    for item in fit_code.co_consts:
        if (type(item) is CodeType and item.co_argcount in (3, 4) and not item.co_kwonlyargcount
                and not item.co_posonlyargcount and not item.co_flags & (CO_VARARGS | CO_VARKEYWORDS)):
            checked_source = _checked_cv_source(item)
            if checked_source is not None:
                evaluators.append((item, checked_source))
    if len(evaluators) != 1:
        return None
    (native, checked_source), = evaluators
    params = native.co_varnames[:native.co_argcount]
    # The supported evaluators pass these keywords to the fold job. Locate
    # its code independently of the function sklearn chooses to run there.
    task_codes = (native, *(item for item in native.co_consts if type(item) is CodeType))

    def binds_fold(code):
        names = {name for item in code.co_consts for name in (item if type(item) is tuple else (item,))
                 if type(name) is str}
        return {'train', 'test', 'parameters', 'split_progress', 'candidate_progress'} <= names

    tasks = [code for code in task_codes if binds_fold(code)]
    if len(tasks) != 1:
        return None
    # Let Python bind the original defaults and capture the original cells in
    # exactly their native order.
    arguments = ', '.join(f'argument_{i}' for i in range(len(params)))
    # Use positional slots so a private rename need not keep the cells in
    # alphabetic order. Python constructs both closures in the same order.
    captures = ', '.join(f'cell_{i:04d}' for i in range(len(native.co_freevars)))
    adapter = compile(
        f'def bind({captures}):\n'
        f'    def evaluate_candidates({arguments}):\n'
        f'        return _dwd_evaluate((lambda: ({captures})).__closure__, {arguments})\n',
        '<dwd candidate evaluator>', 'exec')
    bind, = (item for item in adapter.co_consts if type(item) is CodeType)
    wrapper, = (item for item in bind.co_consts if type(item) is CodeType)
    wrapper = wrapper.replace(co_qualname=native.co_qualname, co_freevars=native.co_freevars,
                              co_varnames=params + wrapper.co_varnames[len(params):])
    constants = tuple(wrapper if item is native else item for item in fit_code.co_consts)
    return fit_code.replace(co_consts=constants), native, tasks[0], checked_source


def _search_global(code, namespace, name, public):
    # Read only bindings actually referenced in the relevant code. A dormant
    # compatibility alias elsewhere in the module cannot identify a call.
    bindings = [key for key in code.co_names if callable(namespace.get(key))
                and (key == name or namespace[key] is public)]
    return bindings[0] if len(bindings) == 1 else None


@lru_cache(maxsize=4)
def _local_fold_task(evaluate, task, factory):
    # Give only the fold job's factory a private binding. A second use of
    # this name in the same code could be an unrelated task or attribute.
    uses = [op.opname for op in get_instructions(task) if op.opcode in hasname and op.argval == factory]
    if uses != ['LOAD_GLOBAL'] or '_dwd_delay_fold' in task.co_names:
        return None
    local = task.replace(co_names=tuple('_dwd_delay_fold' if name == factory else name for name in task.co_names))
    if evaluate is task:
        return local
    return evaluate.replace(co_consts=tuple(local if item is task else item for item in evaluate.co_consts))


def _verified_worker_results(results, count, protected):
    if type(results) not in (list, tuple) or count != len(results):
        raise ValueError(_UNVERIFIED_WORKER_RESULTS)
    verified = list(results)
    for start, size, token in protected:
        for i in range(size):
            result = results[start + i]
            if type(result) is not _PreparedResult or result.token != token or result.index != i:
                raise ValueError(_UNVERIFIED_WORKER_RESULTS)
            verified[start + i] = result.value
    return verified


def _intercept_batches(parallel, protocol, handle):
    name, batch_name, _ = protocol
    native = getattr(parallel, name)

    def dispatch(*args, **kwargs):
        if args:
            def forward(batch):
                return native(batch, *args[1:], **kwargs)
            return handle(args[0], forward)
        if batch_name not in kwargs:
            raise ValueError(_UNVERIFIED_WORKER_RESULTS)

        def forward(batch):
            # kwargs belongs to this invocation. Keep the sender's declared
            # keyword, its position, and every other supplied option.
            kwargs[batch_name] = batch
            return native(**kwargs)

        return handle(kwargs[batch_name], forward)

    setattr(parallel, name, dispatch)
    return native


def _guard_serial_dispatch(parallel, protocol, search, run, *, shared=False, local_objects=False, fold_evidence=None):
    # Joblib can recompute its worker count after the splitter finishes.
    # Its serial loop never submits a batch; leave those actual inputs alone.
    saved = vars(parallel).get(protocol[0], _MISSING)
    protected = []
    count = 0
    thread_guard = None

    def dispatch(batch, forward):
        nonlocal count, thread_guard
        if shared:
            raise ValueError('Shared fold snapshots require a serial executor throughout candidate evaluation.')
        backend = parallel._backend
        if _shared_search_transport(backend):
            if ('sklearn.frozen' in modules
                    and type(backend) is _joblib_backend_type('ThreadingBackend') and type(batch) is BatchedCalls):
                if thread_guard is None:
                    from ._threaded_pipeline import FrozenFoldLocks
                    context = getattr(modules.get('sklearn.callback'), 'CallbackContext', None)
                    callbacks = (context is not None and _callback_event_fields(context, threaded=True)
                                 == ('_skl_callbacks', '_parent_callback_ctx'))
                    thread_guard = FrozenFoldLocks(callbacks, fold_evidence, search)
                thread_guard.protect(batch)
            count += len(batch)
            return forward(batch)
        if local_objects:
            raise _FileBackedObjectError()
        if type(batch) is not BatchedCalls or not _joblib_fold_protocol_available(backend):
            raise ValueError(_LATE_PROCESS_INPUTS)
        policy, _ = _fold_serializer(backend, dispatch=True)
        if policy not in ('native', 'forward'):
            raise ValueError(_LATE_PROCESS_INPUTS)
        worker = _LateProcessBatch(batch, backend, search, None)
        worker.result_token = urandom(16)
        protected.append((count, len(batch), worker.result_token))
        count += len(batch)
        if policy == 'forward':
            return _dispatch_native_batch(parallel, forward, worker)
        return forward(worker)

    _intercept_batches(parallel, protocol, dispatch)
    try:
        results = run()
        return _verified_worker_results(results, count, protected) if protected else results
    finally:
        _restore_search_method(parallel, protocol[0], saved)


def _fit_process_search(search, X, y, fit_params, stock_fit, evaluator, *, defer_frame=False,
                        dynamic_jobs=False, has_callbacks=False, shared=None, defer_numpy=False):
    # BaseSearchCV calls _run_search with an evaluator accepting a cv override.
    # Keep both constructor parameters on the real search at every callback.
    input_cv = _MISSING
    fit_code, native_code, fold_code, normalizer, factory, executor_factory, checked_source = evaluator
    checked_slot, checked_field = checked_source
    namespace = stock_fit.__globals__
    saved_getstate = _MISSING
    native_getstate = _MISSING
    active_splits = None
    saved_dispatch = None
    dispatched_tasks = 0
    protected_batches = []
    bind_originals = False
    created_executor = _MISSING
    pd = modules.get('pandas')
    pandas_features = _pandas_search_argument(X, pd)
    feature_container = _fold_input_candidate(X)
    fold_arguments = {id(value): value for value in (y, *fit_params.values()) if _fold_input_candidate(value)}
    pandas_inputs = {id(value): value for value in fold_arguments.values()
                     if _pandas_search_argument(value, pd)}

    def check_argument_objects():
        for value in pandas_inputs.values():
            _prepare_pandas_argument(value, pd, _UNVERIFIED_EXECUTOR, check_only=True)
        for value in fold_arguments.values():
            _composite_transport_required(value, pd)

    def needs_argument_adapter(value):
        return _composite_transport_required(value, pd)

    def fold_replacements(splits):
        cv = search.cv
        make_replacements = {}
        if splits is not None and splits.cv is not _MISSING and splits.rows is not None:
            if splits.make_checked is not None:
                make_replacements[id(splits.checked)] = splits.make_checked
            if splits.needs_worker_cv(splits.cv):
                make_replacements[id(splits.cv)] = _WorkerCVFactory(splits)
        if isinstance(cv, Iterator) and id(cv) not in make_replacements:
            make_replacements[id(cv)] = tuple
        return make_replacements

    def worker_state():
        # Invoke the native bound hook on the actual object. It may use slots,
        # external identity checks, or return a self reference for the pickler.
        make_replacements = fold_replacements(active_splits)
        # A backend can wrap this hook while a batch is being serialized.
        # Restore the original attribute in the outgoing state in either case.
        active_getstate = search.__getstate__
        hook_ids = {id(worker_state)}
        if active_getstate is not saved_getstate and callable(active_getstate):
            hook_ids.add(id(active_getstate))
        return _worker_pickle_state(native_getstate(), make_replacements, saved_getstate, hook_ids)

    def install_worker_state(parallel, prepare_state=True):
        nonlocal saved_getstate, native_getstate, saved_dispatch, bind_originals
        if native_getstate is _MISSING and saved_dispatch is None:
            bind_originals = _standard_search_reduction(search)
        # A custom saving hook can derive metadata from the parent's fields.
        # Let it run on the untouched search and adapt its reduction in the batch.
        batch_state = (prepare_state and native_getstate is _MISSING
                       and (not bind_originals or _custom_search_reducer(parallel._backend, type(search))))
        deferred = (native_getstate is _MISSING and not batch_state and active_splits is not None
                    and (active_splits.fold_arrays or isinstance(search.cv, Iterator))
                    and _fold_serializer(parallel._backend)[0] in ('native', 'forward'))
        if saved_dispatch is None and (batch_state or deferred or (active_splits is not None and active_splits.fold_arrays)):
            # Only this evaluation's Parallel instance sees the envelope.
            # The search and its pickle descriptors remain native at callbacks.
            protocol = _joblib_dispatch_protocol(type(parallel))
            if protocol is None:
                raise ValueError(_UNVERIFIED_WORKER_RESULTS)
            saved = vars(parallel).get(protocol[0], _MISSING)

            def dispatch(batch, forward):
                nonlocal dispatched_tasks
                if type(batch) is not BatchedCalls:
                    raise ValueError(_UNVERIFIED_WORKER_RESULTS)
                start = dispatched_tasks
                size = len(batch)
                dispatched_tasks += size
                splits = active_splits
                backend = parallel._backend

                def register_results():
                    token = urandom(16)
                    protected_batches.append((start, size, token))
                    return token

                def replacements():
                    return fold_replacements(splits)

                policy, _ = _fold_serializer(backend, dispatch=True)
                native_backend = policy in ('native', 'forward')
                if splits is not None and splits.fold_arrays.selector_buffers and policy != 'native':
                    raise PicklingError(_PANDAS_SELECTOR_TRANSPORT)
                # An unfamiliar process frontend can delegate to the real
                # loky pool without inheriting its backend class. Its class
                # cannot certify scorer captures on a standard search. An
                # explicit custom search reduction still owns its opaque state
                # on the external backend's existing task-serialization path.
                if splits is not None and splits.fold_arrays and (
                        policy == 'unknown' or policy == 'external' and bind_originals):
                    raise PicklingError(_UNVERIFIED_FOLD_QUEUE)
                arrays = splits.fold_arrays if splits is not None and native_backend else None
                if arrays or ((batch_state or deferred) and native_backend):
                    batch = _WorkerSearchBatch(batch, backend, search, replacements if batch_state else None)
                    batch.result_token = register_results()
                    batch.fold_arrays = arrays
                    batch.bind_originals = bind_originals
                    if deferred:
                        batch.deferred_replacements = replacements if prepare_state else dict
                    elif arrays and not batch_state:
                        # A late-selected native transport still needs to bind
                        # the scorer's captured arrays in the primary stream.
                        batch.deferred_replacements = dict
                    if policy == 'forward':
                        return _dispatch_native_batch(parallel, forward, batch)
                elif batch_state or deferred:
                    queue = _joblib_queue(backend)
                    if queue is not None and queue[1] is not None:
                        worker = _WorkerSearchBatch(batch, backend, search, replacements)
                        worker.result_token = register_results()
                        return _dispatch_native_batch(parallel, forward, worker)
                    _prepare_external_batch(batch, backend, search, replacements, register_results())
                return forward(batch)

            _intercept_batches(parallel, protocol, dispatch)
            saved_dispatch = parallel, protocol[0], saved
        if prepare_state and not (batch_state or deferred) and native_getstate is _MISSING:
            saved_getstate = _stored_search_method(search, '__getstate__')
            native_getstate = search.__getstate__
            search.__getstate__ = worker_state

    def evaluate(cells, candidate_params, cv, *options):
        nonlocal active_splits, native_getstate, saved_dispatch, dispatched_tasks
        # Read the actual executor and checked splitter from sklearn's closure.
        fit_cells = dict(zip(native_code.co_freevars, cells, strict=True))
        executor_slots = [name for name, cell in fit_cells.items() if cell.cell_contents is created_executor]
        if (len(executor_slots) != 1 or created_executor is _MISSING
                or checked_field is not None and fit_cells[checked_slot].cell_contents is not search):
            raise ValueError('Cannot identify the search executor or checked folds. Use a shared-memory backend.')
        executor_slot, = executor_slots
        parallel = created_executor
        # sklearn may create the executor via a factory or replace it after
        # setup. Check the live protocol before reading or adapting its tasks.
        backend = getattr_static(parallel, '_backend', None)
        dispatch_protocol = _joblib_dispatch_protocol(type(parallel))
        known_executor = (backend is not None and dispatch_protocol is not None
                          and getattr_static(parallel, 'n_jobs', _MISSING) is not _MISSING)
        if shared is not None:
            context = options[-1] if native_code.co_argcount == 4 else _MISSING
            root = getattr_static(search, '_callback_fit_ctx', _MISSING)
            setup = getattr_static(search, '_skl_callbacks_to_teardown', _MISSING)
            quiet = (native_code.co_argcount == 3 and getattr_static(GridSearchCV, 'set_callbacks', _MISSING) is _MISSING
                     or type(setup) is list and not setup and shared.quiet_context(context, root)
                     and getattr_static(root, 'parent', _MISSING) is None)
            if not quiet:
                shared.info['reason'] = 'callbacks_or_metadata'
            elif not known_executor or dispatch_protocol[0] != '_dispatch' or dispatch_protocol[2]:
                # Extended or unfamiliar submission methods use public fold
                # inputs. The ordinary execution and transport checks follow.
                shared.info['reason'] = 'unrecognized_executor'
            elif fold_code is None or not shared.match_dispatch(fit_code, bindings):
                shared.info['reason'] = 'unrecognized_fold_task'
            elif type(backend) is not _joblib_backend_type('SequentialBackend'):
                # Stock one-worker pools enter their SequentialBackend fallback.
                # A configured count cannot certify a future submission.
                shared.info['reason'] = 'search_options'
            else:
                def delay_fold(function):
                    # Inspect the concrete clone, inputs and callback context
                    # when sklearn's configured callable actually executes.
                    execute = partial(shared.fit_fold, function, context)
                    return namespace[factory](execute)

                native = FunctionType(fold_code, dict(namespace, _dwd_delay_fold=delay_fold), closure=cells)
                return _guard_serial_dispatch(parallel, dispatch_protocol, search,
                                              lambda: native(candidate_params, cv, *options), shared=True)
            has_observers = not quiet
        else:
            has_observers = has_callbacks
        shared_memory = not known_executor and _entered_shared_executor(parallel)
        process = _uses_worker_processes(parallel) if known_executor else None
        if shared_memory:
            process = False
        mapped_inputs = {}
        local_objects = False
        if (known_executor and defer_numpy and fold_code is not None
                and getattr_static(backend, 'supports_sharedmem', False) is not True):
            # A custom process-capable backend can still execute entirely in
            # the caller. Only an actual submission needs to reject object maps.
            try:
                for value in (X, y, *fit_params.values()):
                    _reject_mapped_objects(value, _UNVERIFIED_EXECUTOR)
                check_argument_objects()
                if pandas_features:
                    _parallel_search_features(X, _UNVERIFIED_EXECUTOR, check_only=True)
                elif feature_container:
                    _composite_transport_required(X, pd)
                _reject_mapped_fold_contents(input_cv, _UNVERIFIED_EXECUTOR)
            except _FileBackedObjectError:
                local_objects = True
                process = False
        if process:
            # Setup, backend selection or an executor factory can schedule
            # processes after the validated fit began with serial inputs.
            inputs = (y, *fit_params.values()) if defer_frame else (X, y, *fit_params.values())
            for value in inputs:
                _reject_mapped_objects(value, _UNVERIFIED_EXECUTOR)
                if _needs_process_snapshot(value, _UNVERIFIED_EXECUTOR):
                    if not defer_numpy or fold_code is None:
                        raise ValueError('The selected worker processes need owning NumPy features, targets '
                                         'and fit parameters. Supply those arrays or use a shared-memory backend.')
                    mapped_inputs[id(value)] = value
            if fold_code is not None:
                # Only worker arguments use a detached pandas representation.
                # A splitter may edit the buffers before the first fold job.
                mapped_inputs.update(fold_arguments)
            elif (any(_prepare_pandas_argument(value, pd, _UNVERIFIED_EXECUTOR) is not value
                      for value in pandas_inputs.values())
                  or pandas_features and _parallel_search_features(X, _UNVERIFIED_EXECUTOR) is not X
                  or any(needs_argument_adapter(value) for value in fold_arguments.values())
                  or feature_container and _composite_transport_required(X, pd)):
                raise ValueError('Use owning inputs and portable feature and target values with this fold executor.')
        if process is None or process and not _joblib_fold_protocol_available(backend):
            # Native evaluation needs no worker adapter when the original
            # inputs and the actual splits are already safe for processes.
            # Never infer the entered executor's backend from a new context.
            guidance = ('This search executor cannot prepare worker inputs safely. '
                        'Use the stock joblib executor or fit serially with n_jobs=1.')
            run = getattr_static(search, '_run_search', None)
            if (has_observers or dynamic_jobs or cv is not None or not _standard_run_search(run)
                    or not _standard_search_reduction(search)):
                raise ValueError(guidance)
            checked = (fit_cells[checked_slot].cell_contents if checked_field is None
                       else getattr_static(search, checked_field, _MISSING))

            def check_originals(rows=None):
                if (checked is _MISSING or getattr_static(search, 'cv', _MISSING) is not input_cv
                        or (checked_field is not None
                            and getattr_static(search, checked_field, _MISSING) is not checked)):
                    raise ValueError(guidance)
                for splitter in ((input_cv,) if input_cv is checked else (input_cv, checked)):
                    _check_unadapted_folds(splitter, _UNVERIFIED_EXECUTOR, search, backend=backend)
                if rows is not None:
                    _check_unadapted_folds(rows, _UNVERIFIED_EXECUTOR, search)
                if pandas_features and _parallel_search_features(X, _UNVERIFIED_EXECUTOR) is not X:
                    raise ValueError(guidance)
                if feature_container and _composite_transport_required(X, pd):
                    raise ValueError(guidance)
                for value in (X, y, *fit_params.values()):
                    _reject_mapped_objects(value, _UNVERIFIED_EXECUTOR)
                    if _needs_process_snapshot(value, _UNVERIFIED_EXECUTOR):
                        raise ValueError(guidance)
                if any(_prepare_pandas_argument(value, pd, _UNVERIFIED_EXECUTOR) is not value
                       for value in pandas_inputs.values()):
                    raise ValueError(guidance)
                if any(needs_argument_adapter(value) for value in fold_arguments.values()):
                    raise ValueError(guidance)

            check_originals()
            evaluate_candidates = FunctionType(native_code, namespace, closure=cells)
            return evaluate_candidates(candidate_params, _SelectedSplits(checked, check_state=check_originals),
                                       *options)
        prepared = _MISSING
        worker_features = process and feature_container
        bound_text_classes = {}
        check_rows = False
        task_token = object()
        local_calls, local_results = [], []
        unverifiable = ('Cannot verify how this search binds the worker features or fold indices. '
                        'Use owning inputs and a standard splitter, or a shared-memory backend.')

        def needs_worker_transport(value, target_labels=None):
            # A custom submitter can scatter X/y by identity and can register
            # a reducer for captures of that same array in scorer state.
            if type(backend) not in (LokyBackend, MultiprocessingBackend) and _backend_scatter_array(value):
                return False
            return _composite_transport_required(value, pd, text_classes=bound_text_classes, target_labels=target_labels)

        def prepare_features(features):
            nonlocal prepared
            # sklearn can normalize a sparse matrix or array provider before
            # splitting. Bind only its actual native evaluator argument.
            if features is not X and not any(cell.cell_contents is features for cell in fit_cells.values()):
                raise ValueError(unverifiable)
            if prepared is _MISSING:
                prepared = (_parallel_search_features(features, parallel, process=process) if pandas_features else features)
                adapt_storage = worker_features and needs_worker_transport(prepared)
                if worker_features and (adapt_storage or prepared is not features):
                    local = (_parallel_search_features(features, parallel, process=False)
                             if defer_frame and prepared is not features else features)
                    set_backend = None
                    if type(backend) is LokyBackend and (type(prepared) is list or type(prepared) is tuple):
                        first = type(next(iter(prepared), None))
                        if first is set or first is frozenset:
                            set_backend = backend
                    prepared = _WorkerFoldArgument(local, prepared, adapt_storage, native_buffers=True,
                                                   set_backend=set_backend)
            return prepared

        def checked_tasks(tasks):
            # The public splitter can update its inputs before submission.
            snapshots = {key: _snapshot_search_input(value) for key, value in mapped_inputs.items()
                         if key not in fold_arguments}
            inspected = {}
            def prepare(value, *, target=False):
                key = id(value)
                if key in inspected or key in snapshots:
                    return
                inspected[key] = value
                # sklearn can normalize an array provider before binding the
                # fold's target or routed metadata. Inspect the bound value
                # without another conversion or a lookup in the provider.
                if not _fold_input_candidate(value):
                    if _needs_process_snapshot(value, _UNVERIFIED_EXECUTOR):
                        snapshots[key] = _WorkerFoldArgument(value, _snapshot_search_input(value), False)
                    return
                worker_value = (_prepare_pandas_argument(value, pd, _UNVERIFIED_EXECUTOR)
                                if _pandas_search_argument(value, pd) else value)
                labels = {} if target else None
                portable = needs_worker_transport(worker_value, labels)
                if portable or worker_value is not value:
                    snapshots[key] = _WorkerFoldArgument(value, worker_value, portable, native_buffers=True,
                                                        target_labels=labels)

            for item in tasks:
                if local_objects:
                    if (type(item) is not tuple or len(item) != 2 or item[0] is not task_token
                            or type(item[1]) is not tuple or len(item[1]) != 3
                            or type(item[1][1]) is not tuple or item[1][1]
                            or type(item[1][2]) is not dict or item[1][2]):
                        raise _FileBackedObjectError()
                    yield item[1]
                    continue
                if type(item) is tuple and len(item) == 4 and item[0] is task_token:
                    _, packet, features, rows = item
                    # Check the actual job as the executor consumes it.
                    if (type(packet) is not tuple or len(packet) != 3 or type(packet[1]) is not tuple
                            or len(packet[1]) < 2 or packet[1][1] is not features or type(packet[2]) is not dict
                            or any(packet[2].get(key, _MISSING) is not row
                                   for key, row in zip(('train', 'test'), rows))):
                        raise ValueError(unverifiable)
                    if process and fold_arguments:
                        if len(packet[1]) < 3:
                            raise ValueError(unverifiable)
                        prepare(packet[1][2], target=True)
                        for key in ('fit_params', 'score_params'):
                            params = packet[2].get(key)
                            if isinstance(params, dict):
                                for value in dict.values(params):
                                    prepare(value)
                    if snapshots:
                        # Bind process-safe values on the actual delayed fold.
                        # The splitter, callbacks and final refit keep their inputs.
                        function, args, kwargs = packet
                        if len(args) < 3:
                            raise ValueError(unverifiable)
                        estimator, X_fold, y_fold, *rest = args
                        kwargs = kwargs.copy()
                        bound = snapshots
                        target = snapshots.get(id(y_fold))
                        if type(target) is _WorkerFoldArgument and target.portable:
                            classes = _frozen_fold_classes(estimator, kwargs.get('parameters'))
                            if classes is not None or target.target_labels:
                                policy, reducers = _fold_serializer(backend)
                                native = getattr(modules.get('joblib._memmapping_reducer'),
                                                 'ArrayMemmapForwardReducer', None)
                                native_labels = (type(backend) in (LokyBackend, MultiprocessingBackend)
                                                 and policy == 'native' and type(reducers) is dict and all(
                                    (cls is np.ndarray or cls is np.memmap) and type(reducer) is native
                                    for cls, reducer in reducers.items()))
                                bound = snapshots.copy()
                                bound[id(y_fold)] = _WorkerFoldArgument(
                                    target.original, target.worker_value, True, native_buffers=True,
                                    frozen_classes=classes, native_labels=native_labels,
                                    target_labels=target.target_labels)
                        args = (estimator, bound.get(id(X_fold), X_fold), bound.get(id(y_fold), y_fold), *rest)
                        for key in ('fit_params', 'score_params'):
                            params = kwargs.get(key)
                            if isinstance(params, dict) and any(id(v) in snapshots for v in dict.values(params)):
                                kwargs[key] = {k: bound.get(id(v), v) for k, v in dict.items(params)}
                        packet = function, args, kwargs
                    if saved_dispatch is not None and not dispatched_tasks:
                        local_calls.append((packet[0], packet[1], packet[2].copy()))
                    yield packet
                    continue
                # A different task factory can bypass the binding above it
                # even when its expression also refers to the ordinary one.
                # Only unchanged inputs can go through an unobserved binder.
                if (snapshots or check_rows or (defer_frame or worker_features) and prepare_features(X) is not X
                        or process and fold_arguments):
                    raise ValueError(unverifiable)
                yield item

        if process:
            dispatched_tasks = 0
            protected_batches.clear()

        def checked_parallel(tasks):
            if defer_frame or worker_features or check_rows or mapped_inputs or saved_dispatch is not None or local_objects:
                tasks = checked_tasks(tasks)
            if shared_memory:
                # The splitter or a callback may have changed the entered
                # executor after evaluation began. Verify it at the call.
                if not _entered_shared_executor(parallel):
                    raise ValueError(_LATE_PROCESS_INPUTS)
                return parallel(tasks)
            if not process:
                return _guard_serial_dispatch(parallel, dispatch_protocol, search, lambda: parallel(tasks),
                                              local_objects=local_objects, fold_evidence=fold_evidence)
            try:
                results = (parallel(tasks) if saved_dispatch is None
                           else _observe_inline_folds(parallel, tasks, local_calls, local_results))
            except PicklingError as error:
                # A scorer or prior fitted estimator may fail before joblib
                # serializes our fold arguments. Preserve the native cause.
                if (type(backend) in (LokyBackend, MultiprocessingBackend)
                        and not all(map(_supports_numpy_text_class, bound_text_classes.values()))):
                    error.add_note('A direct fold input also contains a NumPy text subclass that process folds '
                                   'cannot preserve. Supply ordinary text with the intended payload, or use '
                                   'a shared-memory backend for that input.')
                raise
            if saved_dispatch is None:
                return results
            if (not dispatched_tasks and local_results and type(results) in (list, tuple)
                    and len(results) == len(local_calls) == len(local_results)
                    and all(seen is actual and seen is not _MISSING
                            for seen, actual in zip(local_results, results))):
                return results
            # A dispatcher can submit different jobs even after receiving a
            # protected batch of the same length. Verify the restored results.
            return _verified_worker_results(results, dispatched_tasks, protected_batches)

        cells = tuple(CellType(checked_parallel) if name == executor_slot else cell
                      for name, cell in zip(native_code.co_freevars, cells, strict=True))

        def check_array(array, parents=()):
            _reject_mapped_objects(array, parallel)
            if _needs_process_snapshot(array, parallel):
                raise ValueError(_UNKNOWN_FOLD_STORAGE)

        def delayed(function):
            original = function
            if process and fold_arguments:
                function = update_wrapper(partial(_call_with_fold_arguments, function), original)
            guarded = _SharedMemoryFold(function) if local_objects else None
            create_task = namespace[factory]
            # Select the callable once the concrete feature argument is bound.
            # Ordinary features retain sklearn's original delayed callable.
            task = None if worker_features and not fold_arguments else create_task(
                update_wrapper(partial(guarded), original) if guarded is not None else function)
            if not (defer_frame or worker_features or check_rows or mapped_inputs or saved_dispatch is not None or local_objects):
                return task

            def bind(estimator, features, *args, **kwargs):
                if check_rows:
                    for key in ('train', 'test'):
                        if key not in kwargs:
                            raise ValueError(_UNKNOWN_FOLD_STORAGE)
                        row = kwargs[key]
                        if pd is not None and type(row) in (pd.Index, pd.Series):
                            _inspect_pandas_selector(row, pd, parallel, bind=check_array)
                        else:
                            check_array(row)
                if defer_frame or worker_features:
                    features = prepare_features(features)
                if guarded is not None:
                    guarded.args, guarded.kwargs = (estimator, features, *args), kwargs
                    return task_token, task()
                bound_task = task
                if bound_task is None:
                    call = (update_wrapper(partial(_call_with_fold_arguments, original), original)
                            if type(features) is _WorkerFoldArgument else original)
                    bound_task = create_task(call)
                rows = (kwargs['train'], kwargs['test']) if check_rows else ()
                return task_token, bound_task(estimator, features, *args, **kwargs), features, rows

            return bind

        fold_evidence = None

        def evaluate_candidates(candidate_params, cv, *options):
            code, globals_ = native_code, namespace
            if fold_code is not None and (process or defer_frame or check_rows or mapped_inputs or local_objects):
                code, globals_ = fold_code, dict(namespace, _dwd_delay_fold=delayed)
            if fold_evidence is not None:
                globals_ = dict(globals_, clone=fold_evidence.clone)
            return FunctionType(code, globals_, closure=cells)(candidate_params, cv, *options)

        if not process:
            base = fit_cells.get('base_estimator')
            if (base is not None and 'sklearn.frozen' in modules
                    and type(parallel._backend) is _joblib_backend_type('ThreadingBackend')):
                from ._threaded_pipeline import FoldCloneEvidence
                fold_evidence = FoldCloneEvidence.for_template(base.cell_contents, namespace.get('clone'),
                                                              transfers=parallel.n_jobs != 1)
            try:
                return evaluate_candidates(candidate_params, cv, *options)
            finally:
                if fold_evidence is not None:
                    fold_evidence.folds.clear()

        # sklearn selects "cv or checked" before collecting candidates.
        # A subclass's truth test can mutate the checked splitter or raise.
        override = cv if cv else None
        # sklearn 1.6/1.7 keep the already-checked splitter local to fit.
        # Newer versions make it available directly on the search.
        checked = fit_cells[checked_slot].cell_contents if checked_field is None else getattr(search, checked_field)
        # A setup callback may have changed the public cv since fit entry.
        selected = checked if override is None else override
        custom_split = (type(selected) is not _GENERATED_CV['PredefinedSplit']
                        and _needs_splitter_check(selected, selected=True) and not _stored_cv(selected))
        public_cv = _live_search_cv(search, 'cv', _MISSING, custom_split)
        if public_cv is _MISSING:
            public_cv = search.cv
        _reject_mapped_objects(public_cv, parallel)
        native_checked = checked is input_cv or checked is public_cv
        # sklearn just normalized the real cv. Any new splitter it made for
        # explicit folds can retain their storage, regardless of its class.
        stored_checked = (_stored_cv(checked) or
                          (checked is not input_cv and input_cv is not None and not isinstance(input_cv, Integral)))
        if (override is not None and override is not checked) or not stored_checked:
            # An overriding splitter owns its generated indices. Separate
            # explicit folds can still travel with a serialized search.
            def stored(cv, checked_records=False):
                if not checked_records and not _stored_cv(cv):
                    return cv
                field = _checked_fold_field(cv)
                if field is None:
                    _check_plain_splitter_state(cv, search=search)
                    return ()
                records = _checked_fold_records(cv, field)
                _check_record_metadata(cv, records, parallel, search)
                return records

            checked_pairs = stored(checked, checked_records=True) if stored_checked else ()
            _reject_mapped_fold_contents(checked_pairs, parallel)
            public = checked_pairs if public_cv is checked and stored_checked else stored(public_cv)
            # sklearn already bound the selected splitter. An iterable
            # delegate can also have a stateful split lookup.
            if public is not checked and public is not override and _explicit_folds(public):
                _reject_mapped_fold_contents(public, parallel, checked_pairs)
            if override is None or override is checked:
                cv = None
            elif override is public_cv and _stored_cv(override):
                active_splits = cv = _ProcessSplits(override, parallel, public_cv, search,
                                                    install_worker_state, native_checked=True, checked_field=checked_field)
            elif _stored_cv(override):
                active_splits = cv = _ProcessSplits(override, parallel, search=search,
                                                    install_worker_state=install_worker_state, checked_field=checked_field)
            else:
                cv = override
        else:
            active_splits = cv = _ProcessSplits(checked, parallel, public_cv, search,
                                                install_worker_state, native_checked, checked_field)
        # check_cv and the override identify real splitters even if their
        # methods are delegated. A normalized raw input is a record source.
        unverified = {id(item): item for item in (checked, override)
                      if _needs_splitter_check(item, selected=True) and not _stored_cv(item)}
        if (public_cv is not input_cv and _needs_splitter_check(public_cv)
                and not _stored_cv(public_cv)):
            unverified[id(public_cv)] = public_cv
        # An external splitter can create private indices only as sklearn
        # binds each job. Check the actual rows before dispatch.
        check_rows = active_splits is None and _needs_splitter_check(selected, selected=True)

        def check_splitter_state(_rows):
            nonlocal active_splits
            # A splitter may edit a private feature column in the parent. If
            # its real buffer also reaches a worker through the splitter, bind
            # that array in the verified serializer, after the edit.
            def bind_array(value):
                nonlocal active_splits
                if value.dtype.kind not in 'biufc' or value.dtype.metadata is not None:
                    return False
                if not _needs_process_snapshot(value, parallel):
                    return True
                if not defer_frame:
                    return False
                blocks = getattr(X._mgr, 'blocks', ())
                if not any(type(block.values) in (np.ndarray, np.memmap)
                           and np.may_share_memory(value, block.values, max_work=256) for block in blocks):
                    return False
                if active_splits is None:
                    active_splits = _ProcessSplits(checked, parallel, search=search, checked_field=checked_field)
                active_splits._bind_fold_ndarray(value, _snapshot_search_input(value))
                return True

            # The selected splitter can replace public/checked CV or edit their
            # existing records. Inspect their current stored roots after the last
            # yield. Skip only objects already handled by this evaluation.
            prepared = set()
            if active_splits is not None and active_splits.rows is not None:
                prepared.add(id(active_splits.checked))
                if _stored_cv(active_splits.cv) or _explicit_folds(active_splits.cv):
                    prepared.add(id(active_splits.cv))
                prepared.update(active_splits.fold_arrays)
            retained = dict(unverified)
            records = {}
            may_change = custom_split or (active_splits is not None and active_splits.rows is None
                                          and _stored_cv(selected))
            live_public = _live_search_cv(search, 'cv', public_cv, may_change, active_splits)
            live_checked = (None if checked_field is None else
                            _live_search_cv(search, checked_field, checked, may_change, active_splits))
            for item in (public_cv, checked, live_public, live_checked):
                if id(item) in prepared or item is None:
                    continue
                if _needs_splitter_check(item) or _stored_cv(item):
                    retained[id(item)] = item
                elif not isinstance(item, Iterator) and _explicit_folds(item):
                    records[id(item)] = item
            _check_external_splitters(retained.values(), search, bind_array, records.values(), prepared,
                                      backend=parallel._backend)
            if active_splits is not None and active_splits.fold_arrays:
                install_worker_state(parallel, prepare_state=False)

        cv = _SelectedSplits(checked if cv is None else cv, parallel if pandas_features else None,
                             check_splitter_state)
        # A scorer, selected estimator, or candidate parameter can itself
        # carry boxed text even when X, y and all routed metadata are numeric.
        # Adapt the actual outgoing batch; serial evaluation and callbacks
        # continue to see the original objects and native task functions.
        saved_text_dispatch = _MISSING
        text_dispatch = _fold_serializer(backend)[0] in ('native', 'forward')
        if text_dispatch:
            saved_text_dispatch = vars(parallel).get(dispatch_protocol[0], _MISSING)
            native_dispatch = False
            def transfer_batch(batch, forward):
                if type(batch) is BatchedCalls:
                    policy, _ = _fold_serializer(backend, dispatch=True)
                    if policy == 'native' and native_dispatch:
                        batch = _WorkerSearchBatch(batch, backend, search, None)
                    elif policy in ('native', 'forward'):
                        return _dispatch_native_batch(parallel, forward, _WorkerSearchBatch(batch, backend, search, None),
                                                      required=False)
                return forward(batch)
            receiver = _intercept_batches(parallel, dispatch_protocol, transfer_batch)
            native_dispatch = (type(receiver) is MethodType and receiver.__self__ is parallel
                               and joblib_definition(receiver.__func__, _joblib_parallel, 'Parallel._dispatch'))
        # Reusable unused folds travel with the original search. Its
        # pickle hook may depend on the instance's identity or slots.
        try:
            if isinstance(public_cv, Iterator):
                install_worker_state(parallel)
            return evaluate_candidates(candidate_params, cv, *options)
        finally:
            if saved_dispatch is not None:
                executor, name, saved = saved_dispatch
                _restore_search_method(executor, name, saved)
                saved_dispatch = None
            if text_dispatch:
                _restore_search_method(parallel, dispatch_protocol[0], saved_text_dispatch)
            if native_getstate is not _MISSING:
                _restore_search_method(search, '__getstate__', saved_getstate)
                native_getstate = _MISSING
            if active_splits is not None:
                active_splits._worker_cv_error = None
                active_splits = None

    def checked_cv(cv, *args, **kwargs):
        nonlocal input_cv
        input_cv = cv
        jobs = 2 if dynamic_jobs else search.n_jobs
        _reject_mapped_objects(cv, jobs)
        if id(y) in pandas_inputs and _uses_worker_processes(jobs):
            _prepare_pandas_argument(y, pd, _UNVERIFIED_EXECUTOR, check_only=True)
        if pandas_features and _uses_worker_processes(jobs):
            # After setup, reject mapped object pointers before a splitter
            # can inspect X. Numeric snapshots wait for the worker tasks.
            _parallel_search_features(X, jobs, check_only=True)
        return namespace[normalizer](cv, *args, **kwargs)

    def make_executor(*args, **kwargs):
        nonlocal created_executor
        created_executor = namespace[executor_factory](*args, **kwargs)
        return created_executor

    bindings = dict(namespace, _dwd_evaluate=evaluate)
    bindings[normalizer] = checked_cv
    bindings[executor_factory] = make_executor
    fit = FunctionType(fit_code, bindings, stock_fit.__name__, stock_fit.__defaults__, stock_fit.__closure__)
    fit.__kwdefaults__ = stock_fit.__kwdefaults__
    return fit(search, X, y, **fit_params)


@lru_cache(maxsize=4)
def _validation_wrapper_matches(code, fit_slot, api_aliases=()):
    # Compile the supported validation wrapper bodies on this interpreter.
    # Reference logic adapted from scikit-learn (BSD-3-Clause, LICENSE.txt).
    # The installed wrapper itself runs, including validation and callbacks.
    fit, skip = ('a', 'b') if fit_slot == 0 else ('b', 'a')
    for callbacks in (False, True):
        callback_import = ('        from sklearn.callback._callback_support import callback_management_context\n'
                           if callbacks else '')
        context = (f'        with (\n'
                   f'            config_context(\n'
                   f'                skip_parameter_validation={skip} or global_skip_validation\n'
                   f'            ),\n'
                   f'            callback_management_context(estimator),\n'
                   f'        ):\n' if callbacks else
                   f'        with config_context(\n'
                   f'            skip_parameter_validation={skip} or global_skip_validation\n'
                   f'        ):\n')
        source = (
            'def outer(a, b):\n'
            '    def wrapper(estimator, *args, **kwargs):\n'
            + callback_import +
            '        global_skip_validation = get_config()["skip_parameter_validation"]\n'
            f'        partial_fit_and_fitted = {fit}.__name__ == "partial_fit" and _is_fitted(estimator)\n'
            '        if not global_skip_validation and not partial_fit_and_fitted:\n'
            '            estimator._validate_params()\n'
            + context +
            f'            return {fit}(estimator, *args, **kwargs)\n')
        module = compile(source, '<sklearn validation wrapper>', 'exec', dont_inherit=True)
        outer, = (item for item in module.co_consts if type(item) is CodeType)
        sample, = (item for item in outer.co_consts if type(item) is CodeType)
        if (code.co_code == sample.co_code and _wrapper_bindings_match(code, sample, callbacks, api_aliases)
                and _same_wrapper_cleanup(code, sample)
                and code.co_flags == sample.co_flags and code.co_argcount == sample.co_argcount
                and code.co_posonlyargcount == sample.co_posonlyargcount
                and code.co_kwonlyargcount == sample.co_kwonlyargcount
                and code.co_nlocals == sample.co_nlocals and code.co_stacksize == sample.co_stacksize
                and not code.co_cellvars):
            return True
    return False


def _wrapper_bindings_match(code, sample, callbacks, api_aliases):
    if len(code.co_names) != len(sample.co_names):
        return False
    # The partial_fit check is unreachable for this fit body. The installed
    # wrapper owns parameter validation and callback management before/after
    # its single delegation. The delegate sees the settings those hooks select.
    renamed = {'_is_fitted', '_validate_params'}
    constants = sample.co_consts
    if callbacks:
        renamed.add('callback_management_context')
        callback = code.co_names[sample.co_names.index('callback_management_context')]
        constants = tuple((callback,) if value == ('callback_management_context',) else value
                          for value in constants)
    for name, expected in zip(code.co_names, sample.co_names):
        if expected == 'sklearn.callback._callback_support':
            if not name.startswith('sklearn.'):
                return False
        elif expected not in renamed and name != expected and (name, expected) not in api_aliases:
            return False
    return code.co_consts == constants


def _same_wrapper_cleanup(code, sample):
    if code.co_exceptiontable == sample.co_exceptiontable:
        return True
    # Some CPython compilers omit one nonexecuting branch marker in each
    # with-context's exception cleanup. Generate only those variants of the
    # trusted reference; compare the installed table byte for byte.
    from ._named_dispatch import encode_cleanup_table
    entries = list(Bytecode(sample).exception_entries)
    if encode_cleanup_table(entries) != sample.co_exceptiontable:
        return False
    ops = list(get_instructions(sample))
    variants = [entries]
    for block in zip(ops, ops[1:], ops[2:], ops[3:], ops[4:]):
        if tuple(op.opname for op in block) != ('WITH_EXCEPT_START', 'TO_BOOL', 'POP_JUMP_IF_TRUE',
                                                 'NOT_TAKEN', 'RERAISE'):
            continue
        marker, resume = (op.offset for op in block[-2:])
        if resume != marker + 2:
            return False
        for table in tuple(variants):
            for i, entry in enumerate(table):
                if entry.start < marker and resume < entry.end:
                    changed = [entry._replace(end=marker), entry._replace(start=resume)]
                    variants.append(table[:i] + changed + table[i+1:])
                    break
                if entry.end == marker and i + 1 < len(table):
                    right = table[i+1]
                    if right.start == resume and right[2:] == entry[2:]:
                        variants.append(table[:i] + [entry._replace(end=right.end)] + table[i+2:])
                    break
    return any(encode_cleanup_table(table) == code.co_exceptiontable for table in variants[1:])


def _sklearn_function(function):
    if type(function) is not FunctionType:
        return False
    namespace = function.__globals__
    name = namespace.get('__name__')
    provider = modules.get(name) if type(name) is str and (name == 'sklearn' or name.startswith('sklearn.')) else None
    return isinstance(provider, ModuleType) and vars(provider) is namespace


def _standard_run_search(run):
    return (run is getattr_static(GridSearchCV, '_run_search', None) and _sklearn_function(run)
            and run.__code__.co_qualname == GridSearchCV.__qualname__ + '._run_search')


def _search_evaluator(function):
    """Qualify sklearn's bound validation wrapper without importing its private factory."""
    if not _sklearn_function(function) or len(function.__code__.co_freevars) != 2:
        return None
    body = getattr(function, '__wrapped__', None)
    # Anchor the delegate in the public class's actual fit declaration. Its
    # private defining class, decorator and implementation may move separately.
    declared = getattr_static(GridSearchCV, 'fit')
    if type(declared) is not FunctionType or body is not getattr(declared, '__wrapped__', None):
        return None
    sklearn = modules['sklearn']
    api_aliases = []
    for public in ('get_config', 'config_context'):
        public_api = vars(sklearn).get(public)
        if callable(public_api):
            api_aliases.extend((name, public) for name in function.__code__.co_names
                               if name != public and function.__globals__.get(name) is public_api)
    # The verified wrapper branches only on the special incremental-fit
    # name. The public fit declaration can forward to another private name.
    if (_sklearn_function(body) and type(body.__name__) is str and body.__name__ != 'partial_fit'
            and any(cell.cell_contents is body for cell in function.__closure__)
            and any(cell.cell_contents is False for cell in function.__closure__)
            and _validation_wrapper_matches(function.__code__, int(function.__closure__[0].cell_contents is not body),
                                            tuple(api_aliases))):
        evaluator = _fit_with_local_evaluator(body.__code__)
        if evaluator is not None:
            fit, native, task, checked_source = evaluator
            namespace = body.__globals__
            normalizer = _search_global(body.__code__, namespace, 'check_cv', model_selection.check_cv)
            parallel_module = modules.get('sklearn.utils.parallel')
            factory = _search_global(task, namespace, 'delayed', getattr(parallel_module, 'delayed', None))
            executor = _search_global(body.__code__, namespace, 'Parallel', getattr(parallel_module, 'Parallel', None))
            if normalizer is not None and executor is not None:
                fold_code = None if factory is None else _local_fold_task(native, task, factory)
                return fit, native, fold_code, normalizer, factory, executor, checked_source
    return None


def _custom_search_fit(search, fit, ordinary_lookup):
    """Recognize an explicit user override without rebinding a fit descriptor."""
    declared = getattr_static(GridSearchCV, 'fit')
    target = fit.func if type(fit) is partial else fit
    if type(target) is MethodType and target.__self__ is search:
        function = target.__func__
        if (function is declared
                or (type(function) is FunctionType and _search_evaluator(function) is not None)):
            return False
    elif type(fit) is partial and target is declared and fit.args and fit.args[0] is search:
        return False
    stored = getattr_static(search, 'fit', _MISSING)
    if ordinary_lookup and stored is not _MISSING:
        # An inherited (or explicitly aliased) sklearn descriptor can return
        # any callable. A distinct instance or subclass override owns its inputs.
        return stored is not declared
    if stored is declared and type(declared) is not FunctionType:
        # Dynamic lookup and the descriptor can both select a bound method.
        return False
    if type(fit) is MethodType:
        function = fit.__func__
        if (stored is fit
                or (type(function) is FunctionType and function is not declared
                    and getattr_static(type(search), function.__name__, None) is function)):
            # A user-supplied bound method owns its inputs and receiver.
            return True
    return stored is fit and type(fit) is FunctionType


def _require_shared_search_backend():
    if safe_backend_lookup():
        backend = _joblib_parallel.get_active_backend()[0]
    else:
        # An explicitly configured instance is already selected. An unknown
        # implicit factory cannot certify the transport of an opaque fit.
        config = getattr(_joblib_parallel._backend, 'config', None)
        backend = config.get('backend') if type(config) is dict else None
    if not _shared_search_transport(backend):
        raise ValueError('Use a shared-memory backend with this search implementation: '
                         "joblib.parallel_config(backend='threading') or backend='sequential'. "
                         'Keep that backend active throughout fit, even when n_jobs=1 on entry.')


def fit_shared_fold_search(search, X, y, **fit_params):
    """Fit a GridSearchCV with private reusable KernMD fold snapshots when safe.

    This is an explicit opt-in helper. Calling search.fit directly, or using
    dwd.cv.run_cv, does not activate it. The same search object is returned;
    sklearn performs all splitting, scoring, ranking and final refitting.

    Parameters
    ----------
    search : sklearn.model_selection.GridSearchCV
        Search to fit. Sharing requires an exact GridSearchCV containing an
        exact KernMD, n_jobs=1, Boolean refit and scoring=None or 'accuracy'.
        Search subclasses use their ordinary fit method.
    X : array-like
        Training data. Sharing requires a nonempty, finite, native float64
        ndarray with two dimensions. C, Fortran, strided and read-only arrays
        are accepted; their flags never prove private ownership.
    y : array-like
        Labels. Sharing requires a finite, one-dimensional numeric ndarray.
        A sparse pandas uint64 target that rounds class IDs during search
        conversion or row selection requires an exact owning target before fit.
        For a multi-output DataFrame this includes the common dtype used when
        pandas converts all target columns together.
        Keep its data and fill representation stable from entry through refit.
    **fit_params : dict
        Arguments forwarded to ordinary search.fit. Supplying any disables
        sharing, as do metadata routing and callbacks.

    Returns
    -------
    search : GridSearchCV
        The supplied object, fitted in place. A successful refit on the shared
        route produces a normal KernMD with independent, writable fitted
        feature storage. The search keeps its public constructor estimator throughout.
        On the fallback route, GridSearchCV refits the selected estimator
        when refitting is enabled.

    Notes
    -----
    Sharing also requires explicit train/test index pairs in a list or tuple,
    ordinary dict/list parameter grids with list/tuple values, and only named
    'linear' or 'rbf' kernels. The base estimator and every candidate must use
    naive_bayes=False and either no kernel keywords or a positive, finite scalar
    RBF gamma. Callable/precomputed kernels, arbitrary kernel configurations,
    custom scorers/refit callables, other input types and unsupported options
    take ordinary sklearn fit. With the stock GridSearchCV.fit implementation,
    the helper prepares NumPy X, y and directly supplied array-valued fit
    parameters when multiple process workers are configured on entry. For
    arrays of exact type numpy.ndarray or numpy.memmap whose dtype contains
    no Python objects, it copies copy-on-write inputs to preserve private
    edits. It also copies mapped views that reverse a non-singleton axis or whose
    contiguous memory order differs from the backing map. If a setup callback
    will switch a serial search to process workers, make owning copies of
    those affected inputs before calling the helper.
    An unrecognized public fit wrapper or an ambiguous fit binding requires
    a threading or sequential joblib backend throughout fit, even when n_jobs
    is initially one. A wrapper can change its worker count, folds or inputs
    before delegating to sklearn. It receives the original inputs. With a
    recognized sklearn fit and an unfamiliar joblib transport, simple process
    searches still snapshot direct NumPy inputs. Use integer CV, a standard
    sklearn splitter with process-safe state, or reusable owning fold indices.
    The helper checks the actual splits before submitting them. Explicit custom fit methods
    receive the caller's original arguments and handle their own worker inputs.
    Searches requiring callback-time or worker-only preparation must use a
    supported transport. When batch preparation is required, the helper checks
    that each result came from its prepared worker batch before sklearn
    accepts the scores or refits. Worker scorers may already have run if an
    executor bypasses that preparation. For an unfamiliar implementation with callbacks,
    use joblib.parallel_config(backend='threading') or
    backend='sequential' and keep that context effective throughout fitting.
    A callback can change n_jobs after this initial check.
    For an exact pandas DataFrame used as X, the helper checks the executor
    selected for candidate evaluation. With stock fit, it preserves integer
    values when selecting sparse uint64 feature folds. For an overridden fit
    or a DataFrame subclass, prepare exact features before calling the helper.
    The mapping checks apply to NumPy blocks,
    native datetime, timedelta and period buffers, nullable numeric and Boolean
    data and masks, categorical codes and categories, interval endpoints, and
    pandas sparse values and positions. Ordinary, categorical, interval,
    datetime-like and multilevel row and column indexes are checked. File-backed
    object buffers in these representations are rejected. Other extension
    buffers, custom index types and attrs must be suitable for native transport.
    The parent splitter and final refit receive the supplied frame. Each
    process evaluation prepares the worker frame when its first task is built.
    Keep training data stable during dispatch of that evaluation's tasks.
    The stock process route also preserves supported pandas Series, DataFrame
    and Index storage in targets and direct fit parameters such as sample
    weights. This includes one-dimensional pandas features for estimators
    accepting them. Fold workers preserve private edits to numeric buffers
    in ordinary nested sequences and standard SciPy sparse feature matrices.
    The splitter and final refit receive the original pandas objects.
    Use owning arrays for mapped values in custom metadata. Supported object
    inputs preserve the complete payload and types of boxed NumPy text scalars
    ending in a NUL during fold fitting and scoring. This includes feature
    cells, row and column labels, pandas names and passive scalar subclasses.
    On standard joblib process queues the complete text is also available
    in scorer options, estimator state and parameter-grid candidates, even
    when the features and target contain only ordinary values.
    Compound observations can contain mapping keys and values, sets and
    nested sequences. Their ordinary pickle state supplies the actual
    scalar and numeric data without extra iteration or array conversion.
    For containers with their own encoding or backend-specific reducers,
    supply ordinary values or use a shared-memory backend.
    Numeric feature blocks retain joblib's native memmapping path when
    feature labels require this protection. A custom scalar constructor or pickle
    hook requires a shared-memory backend or ordinary label values.
    Explicit folds can be an iterable of train/test pairs or a stacked numeric
    ndarray. The helper prepares supported mapped fold indices using the
    executor sklearn selects for candidate evaluation, including after a
    setup callback changes the worker count.
    Selected exact pandas Index and Series objects retain their pandas type,
    labels and metadata. On the standard joblib process path, their supported
    NumPy-backed values and Series index buffers receive the same mapping
    checks as DataFrame storage. Repeated references to a selector and
    overlapping NumPy views of buffers requiring a snapshot use the parent values.
    If a custom serializer prevents this protection, build the selectors
    and their scorer references from owning arrays before fitting.
    This includes explicit folds passed through sklearn's check_cv, either
    as the constructor cv or as a splitter selected for an evaluation.
    With unfamiliar iterable splitter storage, process workers require
    inspectable numeric folds and safely transportable stored state. Extra
    splitter metadata can refer to the search, its selected records and
    indices. Independent metadata must contain inspectable in-memory data.
    An unbound object array in extra splitter metadata must be an exact
    NumPy ndarray with its own aligned, C- or F-contiguous storage and no base.
    Use n_jobs=1 or a threading backend for opaque metadata or unbound maps.
    A scorer reading a separately retained alternate splitter should use
    owning indices in that splitter. When a different splitter supplies all
    the fitting rows, use owning indices for unrelated public folds read by
    the scorer as well. If a callback or subclass replaces a
    public fold record after sklearn checks the folds, workers use the
    checked rows for fitting and see the current public native records in cv.
    Keep object-valued inputs in ordinary in-memory arrays. When process
    workers are configured on entry, the helper rejects file-backed object
    arrays supplied directly as X, y or fit parameters. It also checks
    supported explicit folds for file-backed object arrays when evaluating
    candidates in processes. If a subclass selects a different splitter, workers
    can also receive the original folds. The helper leaves unused custom fold
    iterators alone. Keep all contents of those records, including train and
    test indices, free of file-backed object arrays. Plain (train, test) tuples
    of numeric index arrays are supported.
    Splitter objects and objects with metadata routing keep their own
    behavior. The parent search retains its public cv and refit parameters
    throughout fitting.

    A custom __getstate__ runs on the parent search with its original fields.
    For NumPy folds it may omit the folds. For affected pandas selectors,
    use owning inputs if the hook changes, adds or omits fields, or if the
    subclass supplies a custom restore method. The worker batch adapts its
    outgoing reduction.
    For worker serialization, references to cv and _checked_cv_orig can be
    replaced in plain dictionary values, lists and tuples, including nested
    or shared containers. The hook is responsible for references inside
    custom objects or dictionary keys. If a fold replacement is needed and
    the hook returns an opaque object as its entire state, use plain state
    or fit the search serially.

    Preserving custom fold metadata can invoke copy hooks on the fitting
    thread even when no task serializes the search. Hook side effects occur
    when the hook runs. If this worker-only preparation raises an Exception,
    it surfaces when the serialized search state needs the prepared public
    folds. Interrupts propagate immediately.

    X is snapshotted into immutable bytes and ordered row subsets are cached.
    Each temporary fold estimator gets independent shape metadata. Final refit
    still uses canonical KernMD.fit, including its ownership copy. No private
    store, token or estimator type is retained by this helper on a successfully
    returned search; serialization uses public estimator types. Kernel keyword
    copying and numerical formulas are unchanged.

    search.shared_fold_info contains data-only diagnostics for the latest
    attempt: route ('shared' or 'stock'), reason for a stock fallback, and
    completed (true only on successful return). Shared attempts also report
    cache counts and logical payload byte counts when available. cached_bytes
    sums subset lengths, including views sharing the immutable root; it does not
    count distinct allocations. A surviving borrowed subset view can retain the
    whole private root. These are not retained-memory or process-peak measures.
    This metadata has no trailing underscore so a failed
    attempt cannot itself mark an unfitted search as fitted. Each invocation
    replaces the diagnostics.

    The immutable copies can increase peak memory. Ordinary complete k-fold
    splitting can retain approximately k+1 feature matrices during search.
    Fewer repeated candidates may not amortize preparation. C-order snapshots
    can change memory layout and floating-point reduction order; this helper
    does not provide a general no-slowdown guarantee.

    Candidate snapshots are local to verified serial fold jobs. Callback setup,
    split selection, scoring configuration and final refit use sklearn's public
    search, estimator and data. On an error or interruption, the helper
    releases the fold cache and preserves the original exception. Sklearn may
    already have assigned fitted attributes when a fit fails.

    Raises
    ------
    TypeError
        If search is not a GridSearchCV instance.
    Exception
        Validation and fit exceptions propagate without changing their identity.

    Examples
    --------
    >>> from joblib import parallel_config
    >>> from sklearn.model_selection import GridSearchCV, StratifiedKFold
    >>> from threadpoolctl import threadpool_limits
    >>> from dwd.kern_md import KernMD
    >>> folds = list(StratifiedKFold(3).split(X, y))  # doctest: +SKIP
    >>> search = GridSearchCV(KernMD(kernel='rbf'),
    ...     {'kernel_kws': [{'gamma': 0.01}, {'gamma': 0.1}]},
    ...     cv=folds, n_jobs=1, scoring='accuracy')  # doctest: +SKIP
    >>> with parallel_config(backend='sequential', n_jobs=1), threadpool_limits(limits=1):  # doctest: +SKIP
    ...     fitted = fit_shared_fold_search(search, X, y)
    """
    if not isinstance(search, GridSearchCV):
        raise TypeError('search must be a GridSearchCV instance')
    info = {'route': 'stock', 'reason': None, 'completed': False}
    search.shared_fold_info = info
    _check_sparse_search_target(y)
    # Bind once, before either path can substitute an estimator or arguments.
    fit = search.fit
    evaluator = (_search_evaluator(fit.__func__)
                 if type(fit) is MethodType and fit.__self__ is search
                 and type(fit.__func__) is FunctionType else None)
    ordinary_lookup = (getattr_static(type(search), '__getattribute__') is object.__getattribute__
                       and getattr_static(type(search), '__getattr__', _MISSING) is _MISSING)
    defer_frame = type(X) is getattr(modules.get('pandas'), 'DataFrame', None)
    if evaluator is None:
        if _custom_search_fit(search, fit, ordinary_lookup):
            info['reason'] = 'custom_fit'
        else:
            # Entry settings say nothing about what an opaque wrapper will
            # pass to sklearn. Preserve its arguments in a shared-memory fit.
            info['reason'] = 'unrecognized_fit'
            _require_shared_search_backend()
            if defer_frame and _parallel_search_features(X, 1, process=False) is not X:
                raise ValueError('This search implementation needs owning, fold-safe DataFrame '
                                 'features. Supply those features before fit.')
        result = fit(X, y, **fit_params)
        info['completed'] = True
        return result

    wrapper = fit.__func__
    stock_fit = wrapper.__wrapped__
    # sklearn's validation or callback context may temporarily move a public
    # registration out of the search before it calls the fit body. It may
    # also register an observer during validation. Preserve both observations.
    entry_callbacks = _search_has_callbacks(search, stock_fit, evaluator)

    def validated_fit(search, X, y=None, **params):
        return _fit_validated_search(search, X, y, params, stock_fit, evaluator, ordinary_lookup, info,
                                     entry_callbacks)

    # Let sklearn validate the real constructor and run its context managers
    # once. Decide what can be shared or transported when it delegates, using
    # the arguments and worker policy that validation actually left in place.
    validated_fit.__name__ = stock_fit.__name__
    cells = tuple(CellType(validated_fit) if cell.cell_contents is stock_fit else cell for cell in wrapper.__closure__)
    fit = FunctionType(wrapper.__code__, wrapper.__globals__, wrapper.__name__, wrapper.__defaults__, cells)
    fit.__kwdefaults__ = wrapper.__kwdefaults__
    result = fit(search, X, y, **fit_params)
    info['completed'] = True
    return result


def _fit_validated_search(search, X, y, fit_params, stock_fit, evaluator, ordinary_lookup, info, entry_callbacks):
    defer_frame = type(X) is getattr(modules.get('pandas'), 'DataFrame', None)
    has_callbacks = entry_callbacks or _search_has_callbacks(search, stock_fit, evaluator)
    reason = _eligibility(search, X, y, fit_params, has_callbacks)
    if reason is None and not safe_backend_lookup(require_stock_count=True):
        reason = 'search_options'
    if reason is not None:
        info['reason'] = reason
        stored_jobs = getattr_static(search, 'n_jobs', _MISSING)
        dynamic_jobs = (not ordinary_lookup or stored_jobs is _MISSING
                        or getattr_static(type(stored_jobs), '__get__', None) is not None)
        # A dynamic n_jobs descriptor may select processes during sklearn's fit.
        jobs = 2 if dynamic_jobs else stored_jobs
        process = None
        if jobs is None or isinstance(jobs, Integral):
            # Read stored data without binding a possibly stateful cv descriptor.
            # The fit-local check_cv sees the actual value after callback setup.
            entry_cv = getattr_static(search, 'cv', _MISSING)
            process = _uses_worker_processes(jobs)
            # Callbacks may select the actual backend during sklearn setup.
            unadapted = process and not has_callbacks and not _joblib_fold_protocol_available(_MISSING)
            if unadapted:
                run_method = getattr_static(search, '_run_search', None)
                if (dynamic_jobs or entry_cv is _MISSING
                        or getattr_static(type(entry_cv), '__get__', None) is not None):
                    raise ValueError('This unfamiliar search implementation cannot verify dynamic '
                                     'worker or fold selection. Use a threading or sequential '
                                     'shared-memory backend.')
                if not _standard_run_search(run_method):
                    raise ValueError('This search implementation cannot prepare dynamically selected '
                                     'folds for process workers. Use n_jobs=1.')
                active = getattr(_joblib_parallel, 'get_active_backend', None)
                entry_backend = active()[0] if callable(active) else None
                _check_unadapted_folds(entry_cv, jobs, search, backend=entry_backend)
                if defer_frame and _parallel_search_features(X, jobs) is not X:
                    raise ValueError('This search implementation needs owning, fold-safe DataFrame '
                                     'features. Supply those features before fit.')
            if process:
                _reject_mapped_objects(entry_cv, _UNVERIFIED_EXECUTOR)
                if not defer_frame:
                    X = _parallel_search_input(X, _UNVERIFIED_EXECUTOR)
                elif has_callbacks:
                    _parallel_search_features(X, _UNVERIFIED_EXECUTOR, check_only=True)
                y = _parallel_search_input(y, _UNVERIFIED_EXECUTOR)
                fit_params = {key: _parallel_search_input(value, _UNVERIFIED_EXECUTOR)
                              for key, value in fit_params.items()}
        # Even after validation a factory or splitter can change which
        # executor is entered. Inspect the real one before worker submission.
        return _fit_process_search(search, X, y, fit_params, stock_fit, evaluator,
                                   defer_frame=defer_frame, dynamic_jobs=dynamic_jobs,
                                   has_callbacks=bool(has_callbacks), defer_numpy=process is None)

    candidates = _SharedCandidates(search, X, y, info)
    prior_scorer = vars(search).get('scorer_', _MISSING)
    try:
        result = _fit_process_search(search, X, y, {}, stock_fit, evaluator, shared=candidates)
    except BaseException as error:
        try:
            candidates.finish()
        except BaseException as cleanup_error:
            _note_cleanup_error(error, cleanup_error)
        raise
    try:
        candidates.finish()
    except BaseException:
        if prior_scorer is _MISSING:
            vars(search).pop('scorer_', None)
        else:
            search.scorer_ = prior_scorer
        raise
    return result
