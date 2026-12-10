"""Preserve NumPy text class representatives in object arrays during transfer."""
from copy import deepcopy
from copyreg import dispatch_table
from inspect import getattr_static
import os
from threading import RLock
from types import GetSetDescriptorType
from weakref import WeakValueDictionary

import numpy as np


class _UnsupportedNumpyText(ValueError):
    """Inherited NumPy reduction cannot safely recreate this subclass."""


def _restore_fold_scalar_state(value, state):
    fields, slots = state if type(state) is tuple else (state, None)
    if fields:
        object.__getattribute__(value, '__dict__').update(fields)
    if slots:
        for name, item in slots.items():
            object.__setattr__(value, name, item)


def _supports_numpy_text_class(kind):
    """Whether DWD can reconstruct a NumPy text class from its full payload."""
    if kind is np.str_ or kind is np.bytes_:
        return True
    if type(kind) is not type or kind in dispatch_table:
        return False
    base = np.str_ if issubclass(kind, np.str_) else np.bytes_
    # An inherited NumPy reduction erases the subclass. Rebuild ordinary
    # instance dictionaries and slots only for the standard construction path.
    hooks = ('__new__', '__init__', '__reduce__', '__reduce_ex__', '__getstate__', '__setstate__',
             '__getnewargs__', '__getnewargs_ex__', '__getattribute__', '__getattr__', '__setattr__')
    missing = object()
    if any(getattr_static(kind, key, missing) is not getattr_static(base, key, missing) for key in hooks):
        return False
    return all('__dict__' not in vars(cls) or type(vars(cls)['__dict__']) is GetSetDescriptorType
               for cls in kind.__mro__ if cls is not base and issubclass(cls, base))


def _reduce_numpy_text(value):
    kind = type(value)
    base = np.str_ if issubclass(kind, np.str_) else np.bytes_
    payload = str if base is np.str_ else bytes
    args = (payload.__getitem__(value, slice(None)),)
    if kind is base:
        return kind, args
    if not _supports_numpy_text_class(kind):
        raise _UnsupportedNumpyText
    return kind, args, object.__getstate__(value), None, None, _restore_fold_scalar_state


_PLAIN_CLASS_TYPES = frozenset(id(kind) for kind in (
    type(None), bool, int, float, complex, str, bytes, np.bool_, np.datetime64, np.timedelta64,
    *(np.dtype(code).type for code in np.typecodes['AllInteger'] + np.typecodes['AllFloat']),
))


def _needs_outer_pickle(value):
    kind = type(value)
    if kind is np.str_:
        return str.endswith(value, '\0')
    if kind is np.bytes_:
        return bytes.endswith(value, b'\0')
    # joblib uses an independent pickle memo for each plain object ndarray.
    # Unfamiliar class objects can have mutable state or identity comparisons.
    # Pass them through the outer memo using their own reduction.
    return id(kind) not in _PLAIN_CLASS_TYPES


def _needs_text_reduction(value):
    if not _needs_outer_pickle(value):
        return False
    kind = type(value)
    if kind is np.str_ or kind is np.bytes_:
        return True
    if not issubclass(kind, (np.str_, np.bytes_)):
        return False
    base = np.str_ if issubclass(kind, np.str_) else np.bytes_
    # An application-defined reduction owns its representation. The inherited
    # NumPy reduction discards the Python subclass even without a trailing NUL.
    return (not any(kind is cls for cls in dispatch_table)
            and all(getattr_static(kind, method) is getattr_static(base, method)
                    for method in ('__reduce__', '__reduce_ex__')))


def _owns_object_storage(array):
    owner = array
    while type(owner) is np.ndarray and owner.base is not None:
        owner = owner.base
    return type(owner) is np.ndarray and owner.flags.owndata


def _check_nested_text(value, seen):
    # Keep shared mutable application containers in the outer pickle. Making
    # private copies to substitute labels in them would break caller aliases.
    # Inspect only ordinary container storage, without calling custom accessors.
    pending = [value]
    while pending:
        item = pending.pop()
        key = id(item)
        if key in seen:
            continue
        seen.add(key)
        kind = type(item)
        if _needs_text_reduction(item):
            raise ValueError('Fitted NumPy text has a nested state value that needs lossless '
                             'serialization. Supply a lossless pickle reducer for this class.')
        if kind is dict:
            pending.extend(item.keys())
            pending.extend(item.values())
        elif kind is list or kind is tuple or kind is set or kind is frozenset:
            pending.extend(item)
        elif (kind is np.ndarray or kind is np.memmap) and item.dtype.hasobject:
            if not _owns_object_storage(item):
                raise ValueError('Cannot inspect externally backed object-array state in a fitted NumPy '
                                 'text label. Supply an owning array or a lossless pickle reducer.')
            if item.dtype.kind != 'O':
                continue
            pending.extend(item.flat)


class _StoredText:
    __slots__ = ('value', '__weakref__')

    def __init__(self, value):
        self.value = value

    def __reduce_ex__(self, protocol):
        value = self.value
        # Keep the outer pickle's memo for shared mutable state. Use the same
        # scalar proxy for dictionary/slot references to another representative
        # or to the scalar itself. Application objects retain their own reducer.
        try:
            reduced = _reduce_numpy_text(value)
        except _UnsupportedNumpyText as error:
            raise ValueError('Cannot preserve a fitted NumPy text subclass with custom construction or '
                             'state hooks. Supply a lossless pickle reducer for this class.') from error
        if len(reduced) == 2:
            return reduced
        kind, args, state, _, _, setter = reduced
        return kind, args, self._map_state(state), None, None, setter

    def _map_state(self, state):
        seen = set()
        stored = {}

        def fields(values):
            if values is None:
                return None
            result = {}
            for name, value in values.items():
                _check_nested_text(name, seen)
                encoded = _stored_value(value, stored)
                if encoded is value:
                    _check_nested_text(value, seen)
                result[name] = encoded
            return result
        return tuple(map(fields, state)) if type(state) is tuple else fields(state)

    def __deepcopy__(self, memo):
        value = self.value
        if id(value) in memo:
            return memo[id(value)]
        if getattr_static(type(value), '__deepcopy__', None) is not np.generic.__deepcopy__:
            return deepcopy(value, memo)
        reduced = self.__reduce_ex__(4)
        constructor, args = reduced[:2]
        result = memo[id(value)] = memo[id(self)] = constructor(*args)
        if len(reduced) > 2 and reduced[2] is not None:
            reduced[-1](result, deepcopy(reduced[2], memo))
        return result


# An outer pickle memo retains the proxy it has serialized. Other fitted
# arrays in that same pickle must present that identical proxy for the same
# original scalar. Weak values release both proxy and label with the memo.
# A live proxy owns its scalar, so its id cannot be reused for another value.
_text_proxies = WeakValueDictionary()
_text_lock = RLock()


def _reset_text_lock():
    global _text_lock
    _text_lock = RLock()


if hasattr(os, 'register_at_fork'):
    os.register_at_fork(after_in_child=_reset_text_lock)


def _stored_value(value, stored):
    key = id(value)
    if key not in stored:
        proxy = value
        if _needs_text_reduction(value):
            with _text_lock:
                proxy = _text_proxies.get(key)
                if proxy is None:
                    proxy = _text_proxies.setdefault(key, _StoredText(value))
        stored[key] = proxy
    return stored[key]


class _ClassLabelArray(np.ndarray):
    """A label vector whose object entries keep their complete NumPy text."""

    __slots__ = ()

    def __reduce_ex__(self, protocol):
        reduction = super().__reduce_ex__(protocol)
        if self.dtype.kind != 'O':
            return reduction
        # The ndarray reducer already handles shape, dtype and C/F order.
        # Replace just its direct object entries affected by scalar reduction.
        rebuild, args, state = reduction
        objects = state[-1]
        stored = {}
        for i, value in enumerate(objects):
            objects[i] = _stored_value(value, stored)
        return rebuild, args, state

    def __deepcopy__(self, memo):
        if self.dtype.kind != 'O':
            return super().__deepcopy__(memo)
        result = self.copy(order='K')
        memo[id(self)] = result
        stored = {}
        for i, value in enumerate(self.flat):
            result.flat[i] = deepcopy(_stored_value(value, stored), memo)
        return result


def preserve_class_labels(classes):
    """Keep affected fitted class objects in the surrounding pickle memo.

    Pass the already discovered class representatives. For an object ndarray
    with NUL-terminated NumPy text or custom class objects, return a view with
    the same dtype, shape and scalar objects. NumPy text with inherited lossy
    reduction receives a full-payload scalar representation. Other objects
    use their native reducers. Indexing and copying the view retain its
    reduction. Explicit conversion to a base ndarray discards the reduction.
    Ordinary numeric and text arrays retain their native serialization.
    """
    if (type(classes) is np.ndarray and classes.dtype.kind == 'O' and _owns_object_storage(classes)
            and any(_needs_outer_pickle(value) for value in classes.flat)):
        return classes.view(_ClassLabelArray)
    return classes
