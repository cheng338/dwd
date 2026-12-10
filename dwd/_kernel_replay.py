"""Execution and explicit backend handoff for fitted pairwise block writers."""

import builtins
import collections
from collections import UserList
from collections.abc import Sequence
from copy import copy
from dis import get_instructions, opmap
from functools import partial
from itertools import islice
from operator import index as integer_index
from sys import flags, implementation
from threading import Lock
from types import (BuiltinMethodType, FunctionType, GetSetDescriptorType, MemberDescriptorType,
                   MethodType, WrapperDescriptorType)
from weakref import ref

from numpy import str_ as numpy_string
from joblib import parallel
from sklearn.metrics import pairwise
from sklearn.utils import parallel as sklearn_parallel

from ._kernel_workers import joblib_definition


_CARRIER = getattr(sklearn_parallel, '_FuncWrapper', None)
_CALL = vars(_CARRIER).get('__call__') if type(_CARRIER) is type else None
_CALL_CODE = _CALL.__code__ if joblib_definition(_CALL, sklearn_parallel, '_FuncWrapper.__call__') else None
_BATCH = getattr(parallel, 'BatchedCalls', None)
_BATCH_CALL = getattr(_BATCH, '__call__', None)
_BATCH_CODE = _BATCH_CALL.__code__ if joblib_definition(_BATCH_CALL, parallel, 'BatchedCalls.__call__') else None
_RECORD_FIELDS = frozenset({'__module__', '__doc__', '__dict__', '__weakref__', '__annotations__',
                            '__annotate__', '__type_params__', '__firstlineno__', '__static_attributes__',
                            '__init__', '__call__', '__slotnames__'})
_BATCH_FIELDS = _RECORD_FIELDS | {'__reduce__', '__len__'}
_USER_GETITEM = vars(UserList).get('__getitem__')
_USER_GETITEM_CODE = (_USER_GETITEM.__code__ if joblib_definition(_USER_GETITEM, collections,
                                                                 'UserList.__getitem__') else None)
_USER_COPY = vars(UserList).get('copy')
_USER_COPY_CODE = _USER_COPY.__code__ if joblib_definition(_USER_COPY, collections, 'UserList.copy') else None
_USER_POP = vars(UserList).get('pop')
_USER_POP_CODE = _USER_POP.__code__ if joblib_definition(_USER_POP, collections, 'UserList.pop') else None


def _worker_bytecode(code):
    """Redirect the receiver of sklearn's direct writer call, keeping all offsets."""
    if code is None or implementation.name != 'cpython' or len(code.co_consts) > 255:
        return None

    def direct(self, *args, **kwargs):
        return self.function(*args, **kwargs)

    reference = list(get_instructions(direct))
    start = next((i for i, op in enumerate(reference)
                  if op.opname == 'LOAD_ATTR' and op.argval == 'function'), None)
    if start is None or 'LOAD_CONST' not in opmap:
        return None
    # Match through the call, before direct's RETURN_VALUE. Sklearn exits its
    # settings contexts at that point. The compiler supplies the call convention.
    pattern = [(op.opname, op.argval) for op in reference[start:-1]]
    if not pattern or pattern[-1][0] != 'CALL_FUNCTION_EX':
        return None
    ops = list(get_instructions(code.replace(co_consts=(None,) * len(code.co_consts))))
    sites = [i for i, op in enumerate(ops) if op.argval == 'function']
    if len(sites) != 1 or sites[0] == 0:
        return None
    i = sites[0]
    receiver = ops[i - 1]
    if (receiver.opname not in ('LOAD_FAST', 'LOAD_FAST_BORROW') or receiver.arg != 0
            or receiver.argval != 'self' or receiver.offset + 2 != ops[i].offset
            or [(op.opname, op.argval) for op in ops[i:i + len(pattern)]] != pattern):
        return None
    bytecode = bytearray(code.co_code)
    bytecode[receiver.offset:receiver.offset + 2] = opmap['LOAD_CONST'], len(code.co_consts)
    return bytes(bytecode)


_WORKER_BYTECODE = _worker_bytecode(_CALL_CODE)


def plain_worker_record(record, fields=_RECORD_FIELDS):
    """A shallow execution copy must not trigger application-owned object hooks."""
    kind = type(record)
    if type(kind) is not type:
        return False
    bases = kind.__bases__
    if len(bases) != 1 or bases[0] is not object:
        return False
    namespace = vars(kind)
    if any(type(name) is not str or name not in fields for name in namespace):
        return False
    # Python caches this empty list on a dictionary-backed class after
    # pickling it. That cache leaves the joblib worker's execution unchanged.
    if '__slotnames__' in namespace:
        slots = namespace['__slotnames__']
        if type(slots) is not list or slots:
            return False
    storage = namespace.get('__dict__')
    if (type(storage) is not GetSetDescriptorType
            or storage.__name__ != '__dict__' or storage.__objclass__ is not kind):
        return False
    state = storage.__get__(record)
    return type(state) is dict or all(type(name) is str for name in dict.keys(state))


def copy_worker_fields(destination, source):
    # dict.update may call an instrumented instance dictionary's keys() and
    # __getitem__(). Joblib's attribute reads bypass those callbacks.
    destination.update(source if type(source) is dict else dict.items(source))


def native_batch_call(batch):
    """Return the verified joblib worker method on this actual batch."""
    if type(batch) is _BATCH and _BATCH_CODE is not None and plain_worker_record(batch, _BATCH_FIELDS):
        call = vars(_BATCH).get('__call__')
        if (type(call) is FunctionType and call.__code__ is _BATCH_CODE
                and call.__globals__ is vars(parallel)):
            return call
    return None


def _native_carrier_call(carrier):
    kind = type(carrier)
    if _WORKER_BYTECODE is None or not issubclass(kind, _CARRIER):
        return None
    # Python resolves the special method on the type. The method itself
    # reads the selected writer on the physical carrier, whether the writer
    # is stored in a dictionary, a slot, or supplied by an application hook.
    call = vars(_CARRIER).get('__call__') if kind is _CARRIER else _class_slot(kind, '__call__')
    return call if type(call) is FunctionType and call.__code__ is _CALL_CODE else None


_ABSENT = object()


def _class_slot(kind, name, default=None):
    # Special method lookup bypasses a metaclass's attribute hooks. Inspect
    # the same class dictionaries without calling those hooks during replay.
    for base in type.__dict__['__mro__'].__get__(kind):
        fields = type.__dict__['__dict__'].__get__(base)
        if name in fields:
            return fields[name]
    return default


def _record_values(task):
    if type(task) is not UserList:
        return task
    return _user_list_data(task)


def _ordinary_field_keys(state):
    # Field lookups hash only the exact string being requested. A collision
    # can compare a stored key with that string. Trust built-in comparisons
    # with their native receiver, including inherited identity comparisons.
    for key in dict.keys(state):
        kind = type(key)
        if kind is str:
            continue
        equal = _class_slot(kind, '__eq__')
        if type(equal) is not WrapperDescriptorType or equal.__name__ != '__eq__':
            return False
        owner = equal.__objclass__
        if (type(owner) is not type or vars(builtins).get(owner.__name__) is not owner
                or not issubclass(kind, owner)
                or (flags.bytes_warning and (owner is bytes or owner is bytearray))):
            return False
    return True


def _stored_value(record, base, name, *, class_default=False, snapshot=False):
    """Read an ordinary field without calling or hashing application classes."""
    kind = type(record)
    bases = type.__dict__['__mro__'].__get__(kind)
    field = _class_slot(kind, name)
    if type(field) is MemberDescriptorType:
        if any(field.__objclass__ is parent for parent in bases):
            try:
                return field.__get__(record)
            except AttributeError:
                pass
        return None
    storage = _class_slot(base, '__dict__')
    if (type(storage) is not GetSetDescriptorType or not any(storage.__objclass__ is parent for parent in bases)
            or _class_slot(type(field), '__get__', _ABSENT) is not _ABSENT):
        return None
    state = storage.__get__(record)
    if not _ordinary_field_keys(state):
        # For comparing snapshots, an exact stored field can be inspected
        # without hashing or comparing any application metadata keys. Native
        # operations still perform their own attribute lookups and callbacks.
        if snapshot:
            for key, value in dict.items(state):
                if type(key) is str and key == name:
                    return value
        return None
    return dict.get(state, name, field if class_default else None)


def _user_list_sequence(kind):
    bases = type.__dict__['__mro__'].__get__(kind)
    if not any(base is UserList for base in bases):
        return False
    iterator = _class_slot(kind, '__iter__')
    return (_class_slot(kind, '__getattribute__') is object.__getattribute__
            and _class_slot(kind, '__class__') is object.__dict__['__class__']
            and iterator is Sequence.__iter__ and type(iterator) is FunctionType
            and iterator.__code__.co_qualname == 'Sequence.__iter__'
            and _USER_GETITEM_CODE is not None and _class_slot(kind, '__getitem__') is _USER_GETITEM
            and _USER_GETITEM.__code__ is _USER_GETITEM_CODE)


def _user_list_data(task, *, snapshot=False):
    # A customized UserList may expose different values through iteration.
    if not _user_list_sequence(type(task)):
        return None
    data = _stored_value(task, UserList, 'data', class_default=True, snapshot=snapshot)
    return data if type(data) is list else None


def _user_list_layout(data, writer_slot):
    # A snapshot can own fresh operands. Only its shape and selected writer
    # identify the callable to adapt. Do not retain it across the constructor.
    if data is None:
        return None
    size = len(data)
    if not 0 <= writer_slot < size:
        return size, None
    writer = data[writer_slot]
    witness = _weak(writer)
    return size, id(writer) if witness is None else witness


def _user_list_snapshot(result, kind, layout, writer_slot, replay):
    # A constructor can return a sentinel, an unrelated task, or storage
    # shared with another job. Keep the result intact and adapt on access.
    if writer_slot is None or type(result) is not kind:
        return result
    if layout is not None:
        data = _user_list_data(result, snapshot=True)
        size, witness = layout
        if data is None or len(data) != size:
            return result
        if witness is not None:
            writer = data[writer_slot]
            same = id(writer) == witness if type(witness) is int else witness() is writer
            if not same:
                return result
    return _iterable_task(result, replay, writer_slot)


def _ordinary_keyword(key):
    # str subclasses such as StrEnum use Python's ordinary keyword matching.
    # Keep a key with application-defined comparison or hashing on its native path.
    kind = type(key)
    return (kind is str or kind is numpy_string or (issubclass(kind, str)
            and _class_slot(kind, '__eq__') is str.__eq__
            and _class_slot(kind, '__hash__') is str.__hash__))


def _slice_bound(value):
    if value is None:
        return None
    if _class_slot(type(value), '__index__') is None:
        # Ask the slice implementation for its own exception and message.
        slice(value).indices(0)
    return integer_index(value)


class _WorkerCarrier:
    """Let sklearn load the actual worker settings before selecting its writer."""

    def __init__(self, carrier, replay):
        self.carrier = carrier
        self.replay = replay

    @property
    def function(self):
        return self.replay.writer(self.carrier.function)

    def __call__(self, /, *args, **options):
        call = _native_carrier_call(self.carrier)
        if call is not None:
            # Only the final .function reads this private adapter. Configuration
            # hooks and the body of sklearn's method see the actual receiver.
            code = _CALL_CODE.replace(co_code=_WORKER_BYTECODE, co_consts=_CALL_CODE.co_consts + (self,))
            worker = FunctionType(code, call.__globals__, call.__name__, call.__defaults__, call.__closure__)
            if worker.__builtins__ is call.__builtins__:
                worker.__kwdefaults__ = call.__kwdefaults__
                return worker(self.carrier, *args, **options)
        return self.carrier(*args, **options)


class _ReplayBlock:
    """Editable delayed task carrying just the fit-only names and writer family."""

    __slots__ = ('_carrier', '_replay')

    def __init__(self, carrier, replay):
        object.__setattr__(self, '_carrier', carrier)
        object.__setattr__(self, '_replay', replay)

    def __reduce__(self):
        return type(self), (self._carrier, self._replay)

    def __copy__(self):
        return type(self)(copy(self._carrier), self._replay)

    def __getattr__(self, name):
        value = getattr(self._carrier, name)
        if name in ('with_config', 'with_config_and_warning_filters'):
            return partial(self._configure, value)
        return value

    def __setattr__(self, name, value):
        setattr(self._carrier, name, value)

    def __delattr__(self, name):
        delattr(self._carrier, name)

    def _configure(self, configure, /, *args, **settings):
        configured = configure(*args, **settings)
        return self if configured is self._carrier else self._replay.block(configured)

    def __call__(self, /, *args, **options):
        return _WorkerCarrier(self._carrier, self._replay)(*args, **options)


class _IterableTask:
    """Keep the original record until the consumer releases its adapter."""

    __slots__ = ('_record', '_policy', '_writer_slot', '__weakref__')

    def __init__(self, task, replay, writer_slot=0):
        object.__setattr__(self, '_record', task)
        object.__setattr__(self, '_policy', replay)
        object.__setattr__(self, '_writer_slot', writer_slot)

    def __iter__(self):
        return _iterable_task(iter(self._record), self._policy, self._writer_slot)

    def __bool__(self):
        return bool(self._record)

    def __length_hint__(self):
        # list/tuple have already tried __len__. Ask only for the fallback
        # hint, without repeating a length callback that raised TypeError.
        record = self._record
        hint = _class_slot(type(record), '__length_hint__')
        if hint is None:
            return NotImplemented
        bind = _class_slot(type(hint), '__get__')
        return (bind(hint, record, type(record)) if bind is not None else hint)()

    def __getattr__(self, name):
        record = self._record
        value = getattr(record, name)
        if self._writer_slot is None:
            return value
        if type(value) is BuiltinMethodType and value.__self__ is record and value.__name__ == name:
            for base in (list, collections.deque):
                if issubclass(type(record), base):
                    if name == 'copy':
                        return partial(self._copy_sequence, value)
                    if name == 'reverse':
                        return partial(self._reverse, value, base)
                    if base is list and name == 'pop':
                        return partial(self._pop, value)
                    if base is collections.deque and name in ('pop', 'popleft'):
                        return partial(self._deque_pop, value)
        if type(value) is MethodType and value.__self__ is record:
            if (name == 'pop' and _USER_POP_CODE is not None and value.__func__ is _USER_POP
                    and _USER_POP.__code__ is _USER_POP_CODE):
                return partial(self._pop, value)
            if (name == 'copy' and _USER_COPY_CODE is not None and value.__func__ is _USER_COPY
                    and _USER_COPY.__code__ is _USER_COPY_CODE and _user_list_sequence(type(record))):
                return partial(self._copy_user_list, value)
        if issubclass(type(record), tuple):
            fields = _class_slot(type(record), '_fields')
            if type(fields) is tuple and fields and type(fields[0]) is str and name == fields[0]:
                return self._policy.block(value)
        return value

    def _copy_sequence(self, method, /, *args, **options):
        slot = self._writer_slot
        result = method(*args, **options)
        if slot is None:
            return result
        if result is self._record:
            return result if self._writer_slot is None else self
        if type(result) is type(self._record) or (issubclass(type(self._record), list) and type(result) is list):
            return _iterable_task(result, self._policy, slot)
        return result

    def _copy_user_list(self, method, /, *args, **options):
        slot = self._writer_slot
        if slot is None:
            return method(*args, **options)
        record = self._record
        layout = _user_list_layout(_user_list_data(record, snapshot=True), slot)
        result = method(*args, **options)
        if result is record:
            return result if self._writer_slot is None else self
        return _user_list_snapshot(result, type(record), layout, slot, self._policy)

    def _reverse(self, method, base, /, *args, **options):
        result = method(*args, **options)
        slot = self._writer_slot
        if slot is not None:
            object.__setattr__(self, '_writer_slot', base.__len__(self._record) - 1 - slot)
        return result

    def _deque_pop(self, method, /, *args, **options):
        value = method(*args, **options)
        if self._writer_slot is None:
            return value
        position = 0 if method.__name__ == 'popleft' else collections.deque.__len__(self._record)
        return self._removed(position, value)

    def _pop(self, method, /, *args, **options):
        # Execute the selected removal once. Adapting its return value also
        # works for snapshots whose storage belongs to another observer.
        if self._writer_slot is None:
            return method(*args, **options)
        if type(method) is MethodType:
            defaults = method.__func__.__defaults__
            if (method.__func__ is not _USER_POP or _USER_POP.__code__ is not _USER_POP_CODE
                    or type(defaults) is not tuple or len(defaults) != 1):
                return method(*args, **options)
            keyword = next(iter(options), None)
            if len(options) == 1 and type(keyword) is str and keyword == 'i' and not args:
                args = (options['i'],)
            elif options or len(args) > 1:
                return method(*args, **options)
            elif not args:
                args = defaults
            data = method.__self__.data
            method = data.pop
            if not (type(method) is BuiltinMethodType and method.__self__ is data
                    and method.__name__ == 'pop' and issubclass(type(data), list)):
                del data
                return method(args[0])
        else:
            if options or len(args) > 1:
                return method(*args, **options)
            data = method.__self__
        key = args[0] if args else -1
        if _class_slot(type(key), '__index__') is None:
            return method(key)
        i = integer_index(key)
        size = list.__len__(data)
        value = method(i)
        del data, method
        return self._removed(i if i >= 0 else size + i, value)

    def _removed(self, position, value):
        slot = self._writer_slot
        if slot is not None and position <= slot:
            object.__setattr__(self, '_writer_slot', None if position == slot else slot - 1)
            if position == slot:
                return self._policy.block(value)
        return value

    def __setattr__(self, name, value):
        setattr(self._record, name, value)

    def __delattr__(self, name):
        delattr(self._record, name)

    def __copy__(self):
        source = self._record
        slot = self._writer_slot
        if slot is None:
            return copy(source)
        record = copy(source)
        if record is source:
            return record if self._writer_slot is None else self
        if type(record) is not type(source):
            return record
        # The copy protocol may return an existing task. Adapt it only as
        # the executor reads it, without assigning to application storage.
        return type(self)(record, self._policy, slot)

    def __reduce__(self):
        return type(self), (self._record, self._policy, self._writer_slot)


class _IteratorTask(_IterableTask):
    __slots__ = ('_until_writer',)

    def __init__(self, task, replay, writer_slot=0):
        super().__init__(task, replay, writer_slot)
        object.__setattr__(self, '_until_writer', writer_slot)

    def __iter__(self):
        values = iter(self._record)
        return self if values is self._record else _iterable_task(values, self._policy, self._writer_slot)

    def __next__(self):
        value = next(self._record)
        remaining = self._until_writer
        if remaining >= 0:
            object.__setattr__(self, '_until_writer', remaining - 1)
        if remaining == 0:
            return self._policy.block(value)
        return value

    def __copy__(self):
        view = super().__copy__()
        if type(view) is type(self):
            object.__setattr__(view, '_until_writer', self._until_writer)
        return view

    def __reduce__(self):
        return (*super().__reduce__(), self._until_writer)

    def __setstate__(self, remaining):
        object.__setattr__(self, '_until_writer', remaining)


class _IndexedTask(_IterableTask):
    """Read or edit the live slots of a three-component delayed record."""

    __slots__ = ()

    def __getitem__(self, key):
        record = self._record
        if self._writer_slot is None:
            return record[key]
        kind = type(record)
        lookup = _class_slot(kind, '__getitem__')
        builtin = lookup is list.__getitem__ or lookup is tuple.__getitem__
        data = None if builtin else _user_list_data(record)
        slot = self._writer_slot
        if not builtin and data is None:
            # A custom index may use a key as metadata, even when that key
            # implements __index__. Pass it to the actual record untouched.
            if (type(key) is slice and key.start is None and key.stop is None and key.step is None
                    and _user_list_sequence(kind)):
                layout = _user_list_layout(_user_list_data(record, snapshot=True), slot)
                return _user_list_snapshot(record[key], kind, layout, slot, self._policy)
            value = record[key]
            if (type(key) is int or type(key) is bool) and (key == slot or key == slot - self._slot_count()):
                return self._policy.block(value)
            return value
        if type(key) is slice:
            # Coerce any __index__ values once, in Python's slice order.
            step = _slice_bound(key.step)
            if step == 0:
                raise ValueError('slice step cannot be zero')
            start = _slice_bound(key.start)
            stop = _slice_bound(key.stop)
            selected = slice(start, stop, step)
            if data is not None:
                # UserList selects its backing list before the slice bounds run.
                # Its constructor sees the native entries and can retain or edit them.
                entries = data[selected]
                positions = range(len(data))[selected]
                del data
                if slot not in positions:
                    return kind(entries)
                writer_slot = positions.index(slot)
                layout = _user_list_layout(entries, writer_slot)
                return _user_list_snapshot(kind(entries), kind, layout, writer_slot, self._policy)
            values = record[selected]
            positions = range(self._slot_count())[selected]
            if slot not in positions:
                return values
            i = positions.index(slot)
            if type(values) is tuple:
                return (*values[:i], self._policy.block(values[i]), *values[i + 1:])
            if type(values) is list:
                return _iterable_task(values, self._policy, i)
            return values
        if data is not None and type(key) is not int and type(key) is not bool:
            # UserList first checks isinstance(key, slice), which can consult
            # application code via key.__class__. Let that lookup run once.
            del data
            if isinstance(key, slice):
                return record.__class__(record.data[key])
            data = record.data
            value = data[key]
            # Do not repeat __index__ or replace the native error for an
            # invalid key. A unique live writer slot identifies the result.
            if (type(data) is list and slot < len(data) and data[slot] is value
                    and all(i == slot or item is not value for i, item in enumerate(data))):
                return self._policy.block(value)
            return value
        if _class_slot(type(key), '__index__') is None:
            return record[key] if data is None else data[key]
        i = integer_index(key)
        value = record[i] if data is None else data[i]
        if i < 0:
            i += self._slot_count() if data is None else len(data)
        return self._policy.block(value) if i == slot else value

    def _slot_count(self):
        # A backend may edit a list before finishing the three-slot record.
        # Normalizing negative indices must not trigger another user hook.
        record = self._record
        if issubclass(type(record), list):
            return list.__len__(record)
        if issubclass(type(record), tuple):
            return tuple.__len__(record)
        return 3

    def __setitem__(self, key, value):
        self._record[key] = value

    def __delitem__(self, key):
        del self._record[key]


class _IndexedIteratorTask(_IndexedTask, _IteratorTask):
    __slots__ = ()


class _RecordLength:
    __slots__ = ()

    def __len__(self):
        return len(self._record)


class _SizedIterableTask(_RecordLength, _IterableTask):
    __slots__ = ()


class _SizedIteratorTask(_RecordLength, _IteratorTask):
    __slots__ = ()


class _SizedIndexedTask(_RecordLength, _IndexedTask):
    __slots__ = ()


class _SizedIndexedIteratorTask(_RecordLength, _IndexedIteratorTask):
    __slots__ = ()


def _iterable_task(task, replay, writer_slot=0):
    if writer_slot is None:
        return task
    indexed = _class_slot(type(task), '__getitem__') is not None
    sized = _class_slot(type(task), '__len__') is not None
    if _class_slot(type(task), '__next__') is not None:
        if indexed:
            view = _SizedIndexedIteratorTask if sized else _IndexedIteratorTask
        else:
            view = _SizedIteratorTask if sized else _IteratorTask
    elif indexed:
        view = _SizedIndexedTask if sized else _IndexedTask
    else:
        view = _SizedIterableTask if sized else _IterableTask
    return view(task, replay, writer_slot)


class BlockReplay:
    """Preserve the live writer and rebind only verified fit-only collisions."""

    def __init__(self, family, restored):
        self.family = family
        self.restored = frozenset(restored)
        self.cached = None, frozenset()

    def __reduce__(self):
        return type(self), (self.family, self.restored)

    def writer(self, target):
        if type(target) is FunctionType and target.__globals__ is vars(pairwise):
            return partial(self._write, target)
        return target

    def block(self, carrier):
        if _native_carrier_call(carrier) is not None:
            return _ReplayBlock(carrier, self)
        return self.writer(carrier)

    def unconfigured_tasks(self, tasks):
        # The consumer controls the lifetime of each record it receives.
        yield from map(self._unconfigured_task, tasks)

    def _unconfigured_task(self, task):
        if type(task) is tuple and len(task) == 3:
            carrier = task[0]
            if (_native_carrier_call(carrier) is None
                    and (type(carrier) is not FunctionType or carrier.__globals__ is not vars(pairwise))):
                return task
        return _iterable_task(task, self)

    def _collisions(self, writer, args, options):
        if not args or type(writer) is not FunctionType or writer.__globals__ is not vars(pairwise):
            return ()
        code = writer.__code__
        entry = self.cached
        if entry[0] is not code:
            from ._named_dispatch import writer_matches
            from ._named_executor import _WRITER_CODE
            slots = code.co_varnames[code.co_posonlyargcount:code.co_argcount]
            names = self.restored.intersection(slots)
            if names and not writer_matches(code, _WRITER_CODE[self.family]):
                names = frozenset()
            entry = self.cached = code, names
        names = entry[1]
        if len(args) < code.co_argcount:
            names = names.intersection(code.co_varnames[:len(args)])
        return names.intersection(options)

    def _write(self, writer, /, *args, **options):
        collisions = self._collisions(writer, args, options) if all(_ordinary_keyword(key) for key in options) else ()
        if not collisions:
            return writer(*args, **options)

        remaining = {key: value for key, value in options.items() if key not in collisions}

        # Let the writer bind its own keyword arguments, including a destination
        # or slice supplied by name. Only restore collisions to the metric call.
        def metric(*arrays, **forwarded):
            metric_options = options
            if len(forwarded) != len(remaining):
                metric_options = {key: value for key, value in options.items()
                                  if key in forwarded or key in collisions}
            return args[0](*arrays, **metric_options)

        return writer(metric, *args[1:], **remaining)


_HANDOFFS = set()
_HANDOFF_LOCK = Lock()


def _weak(value):
    try:
        return ref(value)
    except TypeError:
        return None


def _row_identity(rows):
    # Preserve the actual bounds produced by the partitioner without invoking
    # numeric hooks or keeping application indices alive. These addresses only
    # supplement the live destination, operands and registered callable.
    return id(rows), id(rows.start), id(rows.stop), id(rows.step)


def _block_key(args):
    if (type(args) is tuple or type(args) is list) and len(args) == 5 and type(args[2]) is slice:
        return id(args[1]), id(args[3]), id(args[4])
    return None


class _NumericalBlock:
    """Identify the original kernel call after Python unpacks its operands."""

    def __init__(self, args):
        self.rows = _row_identity(args[2])
        self.arrays = tuple(_weak(args[i]) for i in (1, 3, 4))
        self.metric = _weak(args[0])
        self.metric_id = id(args[0])

    def matches(self, args):
        return (_row_identity(args[2]) == self.rows
                and id(args[0]) == self.metric_id and (self.metric is None or self.metric() is args[0])
                and all(witness is not None and args[i] is not None and witness() is args[i]
                        for witness, i in zip(self.arrays, (1, 3, 4))))


class _Operands:
    """Observe a block without owning its callable, containers or arrays."""

    def __init__(self, args, options):
        self.args = _weak(args)
        self.options = _weak(options)
        self.carriers = {}
        self.empty_args = type(args) is tuple and not args
        self.block = _NumericalBlock(args) if _block_key(args) is not None else None

    def add_carrier(self, carrier):
        observed = _weak(carrier)
        if observed is not None:
            self.carriers[id(carrier)] = observed
        return observed

    def has_carrier(self, carrier):
        observed = self.carriers.get(id(carrier))
        return observed is not None and observed() is carrier

    def matches(self, carrier, args, options):
        if self.options is not None:
            if self.options() is not options:
                return False
        if not self.has_carrier(carrier):
            return False
        if self.args is not None:
            return self.args() is args
        if self.empty_args:
            return type(args) is tuple and not args
        return self.block is not None and _block_key(args) is not None and self.block.matches(args)


def _ordinary_triple(task):
    kind = type(task)
    if kind is tuple or kind is list:
        return len(task) == 3
    if issubclass(kind, list):
        return _class_slot(kind, '__iter__') is list.__iter__ and list.__len__(task) == 3
    return (issubclass(kind, tuple) and _class_slot(kind, '__iter__') is tuple.__iter__
            and tuple.__len__(task) == 3)


class _WorkerTask:
    """Let joblib unpack an application record at its usual point of use."""

    def __init__(self, source, handoff):
        self.source = source
        self.handoff = handoff

    def __iter__(self):
        carrier, args, options = self.source
        return iter(self.handoff.worker_operands(carrier, args, options))


class KernelHandoff:
    """Associate native tasks with their exact per-block operands until submission ends."""

    def __init__(self, replay):
        self.replay = replay
        self.executor = None
        self.operands = {}
        self.blocks = {}
        self.input_tasks = None
        self.sources = {}
        self.callables = {}
        self.configuring = None
        self.capture_raw = False

    def __enter__(self):
        with _HANDOFF_LOCK:
            _HANDOFFS.add(self)
        return self

    def __exit__(self, *exc):
        with _HANDOFF_LOCK:
            _HANDOFFS.remove(self)
        self.operands.clear()
        self.blocks.clear()
        self.input_tasks = None
        self.sources.clear()
        self.callables.clear()
        self.configuring = None
        self.executor = None

    def _record(self, carrier, args, options, *, writer=None):
        with _HANDOFF_LOCK:
            if self in _HANDOFFS:
                # Addresses narrow the search. A live registered carrier and
                # independent operand evidence must still identify the job.
                key = id(args), id(options)
                record = _Operands(args, options)
                self._observe_carrier(record, carrier)
                if writer is not None:
                    record.add_carrier(writer)
                self.operands.setdefault(key, []).append(record)
                return record

    def _observe_carrier(self, record, carrier):
        observed = record.add_carrier(carrier)
        if observed is not None and callable(carrier):
            self.callables[id(carrier)] = observed

    def delayed(self, factory, writer, /):
        build = factory(writer)

        def task(*args, **options):
            raw = build(*args, **options)
            key = _block_key(args)
            if key is not None:
                with _HANDOFF_LOCK:
                    if self in _HANDOFFS:
                        self.blocks.setdefault(key, []).append(_NumericalBlock(args))
            if self.capture_raw:
                # A custom executor owns this record. Read the three original
                # objects only when we can do so without invoking its code.
                values = _record_values(raw)
                if _ordinary_triple(values):
                    carrier, original_args, original_options = values
                    # A configuration hook can extract exactly this writer.
                    # Foreign callables sharing its operands get no authority.
                    exposed = (writer if _native_carrier_call(carrier) is not None
                               and _class_slot(type(carrier), '__getattribute__') is object.__getattribute__
                               and _stored_value(carrier, _CARRIER, 'function') is writer else None)
                    self._record(carrier, original_args, original_options, writer=exposed)
            return raw

        return task

    def observe_inputs(self, tasks):
        for carrier, args, options in tasks:
            # The verified sklearn generator unpacks each input, configures
            # its carrier, then yields its three components. A one-shot record
            # is consumed here exactly once, at the original point of demand.
            self.configuring = self._record(carrier, args, options)
            yield carrier, args, options

    def configured(self, carrier):
        # sklearn has just configured the carrier yielded by observe_inputs.
        with _HANDOFF_LOCK:
            if self.configuring is not None and self in _HANDOFFS:
                self._observe_carrier(self.configuring, carrier)
        return carrier

    def owns(self, carrier, args, options):
        # A batch constructor may append independent work using the same
        # writer and keyword names. Only adapt a registered prediction task.
        return _task_replay(self.executor, carrier, args, options, worker=True) is not None

    def writer(self, target):
        if type(target) is FunctionType and target.__globals__ is vars(pairwise):
            return partial(self._write_if_owned, target)
        return target

    def _write_if_owned(self, target, /, *args, **options):
        # An opaque positional record must be consumed only by its worker.
        # At this point Python has already expanded it. Verify the live block
        # before redirecting a single fit-only keyword.
        key = _block_key(args)
        with _HANDOFF_LOCK:
            blocks = tuple(self.blocks.get(key, ())) if self in _HANDOFFS else ()
        owned = any(block.matches(args) for block in blocks)
        return self.replay._write(target, *args, **options) if owned else target(*args, **options)

    def worker_task(self, task):
        if not _ordinary_triple(task):
            # Unpacking inside map() would turn an application's StopIteration
            # into silent end-of-batch, possibly leaving the output unwritten.
            return _WorkerTask(task, self)
        carrier, args, options = task
        return self.worker_operands(carrier, args, options)

    def worker_operands(self, carrier, args, options):
        policy = _task_replay(self.executor, carrier, args, options, worker=True)
        if policy is not None:
            # sklearn may return a configured carrier or the writer itself.
            # Resolve the live writer and its fitted options at execution.
            if _native_carrier_call(carrier) is not None:
                carrier = _WorkerCarrier(carrier, policy)
            else:
                carrier = policy.writer(carrier)
        return carrier, args, options


def _active_handoff(executor):
    # Caller holds the lock. A shared executor cannot identify the prediction.
    selected = None
    for scope in _HANDOFFS:
        if scope.executor is executor:
            if selected is not None:
                return None
            selected = scope
    return selected


def has_active_executor(executor):
    with _HANDOFF_LOCK:
        return any(scope.executor is executor for scope in _HANDOFFS)


def task_sources(tasks, executor):
    if type(tasks) is _BATCH:
        from ._linear_dispatch import submitting_kernel_batch
        entries = tasks.items
        batch = _weak(tasks)
        submitted = (batch is not None and native_batch_call(tasks) is not None
                     and submitting_kernel_batch(executor, tasks))
    else:
        entries = tasks
        batch = None
        submitted = False
    with _HANDOFF_LOCK:
        owner = _active_handoff(executor)
        if owner is not None and not submitted and owner.input_tasks is not tasks:
            owner = None

    def identify(raw):
        source = None
        if submitted and not submitting_kernel_batch(executor, batch()):
            return raw, None
        with _HANDOFF_LOCK:
            if owner is not None and _active_handoff(executor) is owner:
                # The executor input or the backend's actual submission
                # supplied this entry. The token owns no application objects.
                source = object()
                owner.sources[id(source)] = source
        return raw, source

    # map releases each result to its consumer, including one-shot records.
    return map(identify, entries)


def _task_replay(executor, carrier=None, args=None, options=None, *, source=None, worker=False):
    with _HANDOFF_LOCK:
        selected = _active_handoff(executor)
        if selected is None:
            return None
        if source is not None:
            if selected.sources.get(id(source)) is source:
                return selected.replay
            observed = selected.callables.get(id(source))
        else:
            records = tuple(selected.operands.get((id(args), id(options)), ()))
    # Dereferencing a weak reference may temporarily own its last live
    # reference. Let application finalizers run outside the registry lock.
    if source is not None:
        return selected.replay if observed is not None and observed() is source else None
    if any(record.matches(carrier, args, options) for record in records):
        return selected.replay
    if worker and any(record.has_carrier(carrier) for record in records):
        return selected
    return None


def prepare_batch(batch, *, executor, original_tasks=None):
    """Build a native joblib batch with execution adapters for its owned tasks."""
    if native_batch_call(batch) is None:
        return batch
    jobs = batch.items
    if type(jobs) is not list and type(jobs) is not tuple:
        return batch
    sources = jobs
    if original_tasks is not None:
        sources = tuple(islice(original_tasks, len(jobs) + 1))
        if len(sources) != len(jobs):
            raise ValueError('original_tasks must contain one entry per batch item.')
    items = None
    for i, (task, source) in enumerate(zip(jobs, sources)):
        if source is None:
            continue
        replay = _task_replay(executor, source=source) if original_tasks is not None else None
        if replay is None:
            values = _record_values(source)
            if not _ordinary_triple(values):
                continue
            replay = _task_replay(executor, *values)
        if replay is None:
            continue
        final = replay._unconfigured_task(task)
        if final is task:
            continue
        if items is None:
            items = list(jobs)
        items[i] = final
    if items is None:
        return batch
    # copy.copy would run BatchedCalls.__reduce__ and its backend callback.
    prepared = object.__new__(_BATCH)
    copy_worker_fields(vars(prepared), vars(batch))
    prepared.items = tuple(items) if type(jobs) is tuple else items
    return prepared
