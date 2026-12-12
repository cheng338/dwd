"""Coordinate shared frozen callbacks and qualify threaded predictor assignments."""
import ast
import inspect
import warnings
from abc import ABCMeta
from array import array
from collections import OrderedDict, UserDict, UserList, defaultdict, deque
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import Field, fields as dataclass_fields
from dis import get_instructions, hasjabs, hasjrel, stack_effect
from enum import Enum, EnumType, StrEnum
from functools import cached_property, lru_cache, partial, partialmethod
from gc import get_referents
from inspect import CO_NEWLOCALS, Parameter, Signature, getattr_static
from itertools import chain
from numbers import Integral, Real
from operator import attrgetter, itemgetter, methodcaller
from re import Pattern
from sys import _getframe, getprofile, gettrace, modules, stdlib_module_names, version_info
from threading import Lock, RLock, Thread
from types import (AsyncGeneratorType, BuiltinMethodType, CellType, CodeType, CoroutineType, FrameType, FunctionType,
                   GeneratorType, GetSetDescriptorType, MemberDescriptorType, MethodDescriptorType, MethodType, MethodWrapperType,
                   ModuleType, SimpleNamespace, TracebackType, WrapperDescriptorType)
from weakref import ProxyTypes, WeakMethod, ref

import numpy as np
from sklearn import model_selection
from sklearn.base import BaseEstimator, ClassifierMixin, MetaEstimatorMixin, is_classifier, is_regressor
from sklearn.compose import ColumnTransformer
from sklearn.frozen import FrozenEstimator
from sklearn.model_selection._search import BaseSearchCV, GridSearchCV, RandomizedSearchCV
from sklearn.model_selection._split import KFold, StratifiedKFold
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.utils import Bunch, get_tags
from sklearn.utils.validation import check_is_fitted

from .model_selection import (_MISSING, _SPLITTER_RNG_TYPES, _callback_event_fields, _callback_references, _fold_code_data,
                              _map_mode_text)

_MUTATION_ERROR = ('A nested fit could set estimator= on a shared FrozenEstimator. '
                   'Replace the whole pipeline step for each candidate, store only the selected callable '
                   'in the transformer, or use n_jobs=1 for sequential behavior.')
_AMBIGUOUS_NAME = ('A threaded search cannot establish which frozen wrapper this application-defined name '
                   'selects. Use ordinary string names and parameter keys, replace the whole pipeline step '
                   'with a FrozenEstimator for each candidate, or use n_jobs=1.')
_UNKNOWN_CLONE = ('A threaded search cannot prove fold-local allocation before setting a possibly shared FrozenEstimator. '
                  'Use n_jobs=1, or replace the whole pipeline step with a FrozenEstimator for each candidate.')
_UNKNOWN_NESTED = ('A threaded search cannot verify whether a nested fit will change a shared FrozenEstimator. '
                   'Use n_jobs=1 for custom nested clones, or replace the whole pipeline step with a standard '
                   'FrozenEstimator for each candidate.')
_UNKNOWN_CALLBACK_DISPATCH = ('A threaded shared-fold search cannot verify how this scikit-learn callback dispatcher '
                              'delivers registered fold hooks. Use n_jobs=1 for native callback dispatch.')

# ColumnTransformer resolves public names through its _transformers property.
_NAMED_ROUTING = ('_get_params', '_set_params', '_replace_estimator', '_transformers')
_FOLD_TRANSFERS = ContextVar('dwd_fold_parameter_transfers', default=None)
_BENCHMARK_CHECKS = ContextVar('dwd_benchmark_checks', default=None)
_MODEL_OBSERVER = ContextVar('dwd_search_model_observer', default=False)
_MODEL_RESPONSES = ContextVar('dwd_search_model_responses', default=())
_NUMPY_MEAN = np.mean
_PIPELINE_NAMED_STEPS = getattr_static(Pipeline, 'named_steps')
_EMPTY_SCORING_INPUTS = ContextVar('dwd_empty_scoring_inputs', default=None)
_LOCAL_NAMESPACE_READS = ('locals', 'vars', 'eval', 'exec', '_getframe')
_BUILTIN_LOCALS = locals
_NONE_TEST_PATH = (None, None)
_PREPROCESSING = (('fit_transform',), ('transform',))
_DELEGATED_RESPONSES = _PREPROCESSING + (('predict',), ('predict_proba',), ('predict_log_proba',),
                                        ('decision_function',), ('score',))
_clone_parametrized = vars(modules['sklearn.base']).get('_clone_parametrized')


def _step_name(value):
    kind = type(value)
    if kind is str:
        return value
    if kind is np.str_:
        return str.__str__(value)
    if type(kind) not in (type, ABCMeta) and not (type(kind) is EnumType and issubclass(kind, StrEnum)):
        return _MISSING
    if not issubclass(kind, str):
        return _MISSING
    base = np.str_ if issubclass(kind, np.str_) else str
    # sklearn uses the name for equality, dictionary lookup and string routing.
    # Read a passive subclass's exact payload without calling any of its hooks.
    for name in ('__hash__', '__getattribute__', '__contains__', 'partition', '__str__', '__format__'):
        if getattr_static(kind, name, _MISSING) is not getattr_static(base, name):
            return _MISSING
    text = _map_mode_text(value)
    return text if text is not None else _MISSING


def _may_set_predictor(key):
    name = _step_name(key)
    return name is _MISSING or name == 'estimator' or name.endswith('__estimator')


def _stored_sequence(value):
    kind = type(value)
    if kind is list or kind is tuple or kind is deque:
        return value
    if kind is str or kind is bytes:
        return ()
    if kind is np.ndarray and value.ndim in (1, 2):
        return value
    if kind is UserList and type(vars(value).get('data')) is list:
        return vars(value)['data']
    if type(kind) in (type, ABCMeta):
        for base in (list, tuple, deque):
            if issubclass(kind, base) and all(getattr_static(kind, name) is getattr_static(base, name)
                                              for name in ('__iter__', '__len__', '__getitem__')):
                return value
    # Custom iterators may do work or expose different objects on each pass.
    # Leave this application-owned portion of the estimator graph to its owner.
    return ()


def _native_column_selection(item):
    if type(item) is not ColumnTransformer or _MODEL_OBSERVER.get() or _has_model_callbacks(item):
        return False
    # An application override may consult a transformer independently of
    # the native fit/transform iteration, including through a helper method.
    module = modules[ColumnTransformer.__module__]
    return (not any(type(name) is not str or getattr_static(ColumnTransformer, name, _MISSING) is not _MISSING
                    for name in vars(item))
            and all(_native_step_method(item, name, 'ColumnTransformer', module)
                    for name in ('fit', 'fit_transform', 'transform', '_iter', '_call_func_on_transformers',
                                 '_validate_column_callables', '_update_fitted_transformers')))


def _empty_column_row(table, index):
    if type(table) not in (list, tuple) or index >= len(table):
        return False
    row = table[index]
    if type(row) not in (list, tuple) or len(row) != 3:
        return False
    columns = row[2]
    kind = type(columns)
    if kind is np.ndarray:
        if columns.ndim != 1 or columns.size and columns.dtype.hasobject:
            return False
    elif kind is list or kind is tuple:
        if not all(type(column) is bool for column in columns):
            return False
    elif kind is not range:
        return False
    # Ask sklearn about explicitly stored selectors without executing an
    # application iterator, truth test or callable.
    module = modules[ColumnTransformer.__module__]
    predicate = vars(module).get('_is_empty_column_selection')
    return (type(predicate) is FunctionType and predicate.__globals__ is vars(module)
            and predicate.__code__.co_qualname == '_is_empty_column_selection' and predicate(columns))


def _steps(value, size=2, *, column_tables=()):
    # Physical members can retain a callable or search even when a subclass
    # overrides iteration. Only the exact native table and row prove routing.
    for index, entry in enumerate(_named_row_storage(value)):
        fields = _named_row_storage(entry)
        if len(fields) == size:
            plain = type(value) in (list, tuple) and type(entry) in (list, tuple)
            if plain and len(column_tables) and all(_empty_column_row(table, index) for table in column_tables):
                continue
            yield fields[0], fields[1], plain


def _stock_class(kind):
    if type(kind) not in (type, ABCMeta) or not issubclass(kind, BaseEstimator):
        return None
    for base in kind.__mro__:
        module = modules.get(base.__module__)
        if base.__module__.startswith('sklearn.') and module is not None and vars(module).get(base.__name__) is base:
            if kind is base:
                return base
            # Metadata request setters are generated even for an empty subclass.
            # Qualify the actual methods that select, clone and store the parameters.
            operations = ('__init__', '__getattribute__', '__getattr__', '__setattr__', 'get_params', 'set_params',
                          '__sklearn_clone__') + _NAMED_ROUTING
            if all(getattr_static(kind, name, _MISSING) is getattr_static(base, name, _MISSING)
                   for name in operations):
                return base
            return None
    return None


def _parameters(kind, item=None):
    # Read the declared constructor slots of actual sklearn classes. Looking for
    # estimator-valued arguments also covers regressor, transformer and remainder.
    # Do not invoke get_params, properties, selectors, or application getters.
    stock = _stock_class(kind)
    if stock is None and (type(kind) not in (type, ABCMeta) or not issubclass(kind, BaseEstimator)
                          or getattr_static(kind, 'get_params', None) is not BaseEstimator.get_params
                          or getattr_static(kind, 'set_params', None) is not BaseEstimator.set_params
                          or getattr_static(kind, '__getattribute__', None) is not object.__getattribute__):
        return ()
    return _constructor_fields(kind, item)


_STANDARD_PARAM_NAMES = getattr_static(BaseEstimator, '_get_param_names', None)
if type(_STANDARD_PARAM_NAMES) is not classmethod or type(_STANDARD_PARAM_NAMES.__func__) is not FunctionType:
    _STANDARD_PARAM_NAMES = _MISSING
# Older sklearn releases select deprecated_original before inspecting a wrapper.
_DEPRECATED_ORIGINAL = (_STANDARD_PARAM_NAMES is not _MISSING
                        and 'deprecated_original' in _STANDARD_PARAM_NAMES.__func__.__code__.co_consts)


def _same_param_method(first, second):
    return (first is second or type(first) is classmethod and type(second) is classmethod
            and first.__func__ is second.__func__)


def _constructor_fields(kind, item=None):
    init = getattr_static(kind, '__init__')
    if _same_param_method(getattr_static(kind, '_get_param_names', None), _STANDARD_PARAM_NAMES):
        if init is object.__init__:
            return ()
        names = _declared_constructor_fields(init)
        if names is not None:
            return names

    # A custom signature or parameter-name hook may expose a stored
    # estimator without naming it in the Python code. A leading underscore
    # is legal in a sklearn parameter name. Inspect stored fields without
    # invoking the hook or reading Python runtime attributes.
    return () if item is None else tuple(name for name, _ in _public_stored_fields(item, fitted_only=False))


def _declared_constructor_fields(init):
    seen = set()
    while type(init) is FunctionType:
        metadata = init.__dict__
        if type(metadata) is not dict:
            return None
        if not metadata:
            return _code_fields(init.__code__)
        if id(init) in seen or any(type(key) is not str for key in metadata):
            return None
        if not seen and _DEPRECATED_ORIGINAL and metadata.get('deprecated_original', init) is not init:
            seen.add(id(init))
            init = metadata['deprecated_original']
            continue
        seen.add(id(init))
        if '__signature__' in metadata:
            signature = dict.get(metadata, '__signature__')
            if type(signature) is Signature:
                parameters = signature.parameters.values()
                if all(type(p) is Parameter and type(p.name) is str for p in parameters):
                    return tuple(p.name for p in parameters if p.name != 'self'
                                 and p.kind is not Parameter.VAR_KEYWORD and p.kind is not Parameter.VAR_POSITIONAL)
            if signature is not None:
                return None
            # An explicit None also stops inspect.signature's unwrapping.
        elif '__wrapped__' in metadata:
            init = dict.get(metadata, '__wrapped__')
            continue
        if '__text_signature__' in metadata or '_partialmethod' in metadata:
            return None
        return _code_fields(init.__code__)
    return None


@lru_cache(maxsize=128)
def _code_fields(code):
    return tuple(name for name in code.co_varnames[:code.co_argcount + code.co_kwonlyargcount]
                 if name != 'self')


def _delegates(item, *, named=False):
    fields = _parameters(type(item), item)
    if fields:
        for name in fields:
            value = _stored_field(item, name)
            if _estimator_protocol(value):
                yield (name, value) if named else value


def _returns_self(self):
    return self


def _fixed_index(results):
    return 0


def _mean_score_index(results):
    return results['mean_test_score'].argmax()


def _numpy_mean_score_index(results):
    return int(np.argmax(results['mean_test_score']))


_RESULT_FORMATTER = getattr_static(BaseSearchCV, '_format_results')
_RESULT_SELECTOR = getattr_static(BaseSearchCV, '_select_best_index')
_RESULT_ARRAY = np.array
_RESULT_MEAN = np.average
_RESULT_FLOAT = np.float64


def _refit_may_use_rows(refit, search):
    if not callable(refit):
        return False
    if type(refit) is not FunctionType or refit.__code__.co_exceptiontable:
        return True
    code = refit.__code__
    if code.co_code == _fixed_index.__code__.co_code:
        return False
    # Match the complete body. An absent 'params' literal cannot rule out
    # aliases, param_* result columns, other functions or dynamic lookups.
    if (code.co_argcount != 1 or len(code.co_consts) != 2 or type(code.co_consts[1]) is not str
            or code.co_consts[1] != 'mean_test_score' or not _native_search_type(search)):
        return True
    if code.co_code == _numpy_mean_score_index.__code__.co_code and code.co_names == ('int', 'np', 'argmax'):
        fromnumeric = modules.get('numpy._core.fromnumeric') or modules.get('numpy.core.fromnumeric')
        reducer = vars(np).get('argmax')
        if (type(refit.__globals__) is not dict or type(refit.__builtins__) is not dict
                or refit.__globals__.get('int', refit.__builtins__.get('int')) is not int
                or refit.__globals__.get('np') is not np or fromnumeric is None
                or vars(fromnumeric).get('argmax') is not reducer or type(reducer) is not _ARRAY_FUNCTION
                or not _numpy_array_function(reducer)):
            return True
    elif code.co_code != _mean_score_index.__code__.co_code or code.co_names != ('argmax',):
        return True
    # An application formatter or search loop may put a raw grid object in
    # this slot. Only the installed search path produces the numeric mean.
    module = modules[BaseSearchCV.__module__]
    return not (getattr_static(search, '_format_results', None) is _RESULT_FORMATTER
                and getattr_static(search, '_select_best_index', None) is _RESULT_SELECTOR
                and type(_RESULT_SELECTOR) is staticmethod and type(_RESULT_SELECTOR.__func__) is FunctionType
                and _RESULT_SELECTOR.__func__.__globals__ is vars(module)
                and _RESULT_SELECTOR.__func__.__code__.co_qualname == 'BaseSearchCV._select_best_index'
                and vars(module).get('np') is np and type(np) is ModuleType
                and vars(np).get('array') is _RESULT_ARRAY and type(_RESULT_ARRAY) is BuiltinMethodType
                and vars(np).get('average') is _RESULT_MEAN and type(_RESULT_MEAN) is _ARRAY_FUNCTION
                and _numpy_array_function(_RESULT_MEAN) and vars(np).get('float64') is _RESULT_FLOAT
                and _native_step_method(search, '_format_results', 'BaseSearchCV', module)
                and _native_step_method(search, 'fit', 'BaseSearchCV', module)
                and _native_step_method(search, '_run_search', type(search).__name__, module))


def _new_frozen_wrapper(self):
    return type(self)(self.estimator)


def _native_frozen_method(name):
    method = getattr_static(FrozenEstimator, name, None)
    module = modules[FrozenEstimator.__module__]
    if (type(method) is FunctionType and method.__globals__ is vars(module)
            and method.__code__.co_qualname == 'FrozenEstimator.' + name):
        return method
    return _MISSING


def _frozen_clone_hook(item):
    kind = type(item)
    storage = getattr_static(kind, '__dict__', None)
    if (issubclass(kind, FrozenEstimator) and type(kind) in (type, ABCMeta)
            and getattr_static(type(kind), '__call__') is type.__call__
            and getattr_static(kind, '__getattribute__') is object.__getattribute__
            and getattr_static(kind, '__class__') is vars(object)['__class__']
            and type(storage) is GetSetDescriptorType and storage.__name__ == '__dict__'
            and storage.__objclass__ in kind.__mro__ and '__sklearn_clone__' not in storage.__get__(item)):
        hook = getattr_static(kind, '__sklearn_clone__', None)
        if type(hook) is FunctionType and hook.__code__.co_argcount == 1:
            return hook
    return None


def _shares_frozen_clone(item):
    hook = _frozen_clone_hook(item)
    return (hook is not None and not hook.__code__.co_names
            and hook.__code__.co_code == _returns_self.__code__.co_code)


def _fresh_frozen_clone(item):
    # This form allocates a new wrapper at each native clone, including the
    # inner refit. A different hook can return an unrelated shared object.
    kind = type(item)
    hook = _frozen_clone_hook(item)
    code = _new_frozen_wrapper.__code__
    return (hook is not None and hook.__code__.co_code == code.co_code and hook.__code__.co_names == code.co_names
            and not hook.__code__.co_exceptiontable
            and type(hook.__globals__) is dict and type(hook.__builtins__) is dict
            and hook.__globals__.get('type', hook.__builtins__.get('type')) is type
            and getattr_static(kind, '__new__') is getattr_static(object, '__new__')
            and getattr_static(kind, '__init__') is _native_frozen_method('__init__')
            and getattr_static(kind, '__setattr__') is object.__setattr__
            and getattr_static(kind, '__getattr__') is _native_frozen_method('__getattr__')
            and getattr_static(item, 'get_params', None) is _native_frozen_method('get_params')
            and getattr_static(item, 'set_params', None) is _native_frozen_method('set_params')
            and getattr_static(kind, 'estimator', _MISSING) is _MISSING)


def _named_field(item):
    if issubclass(type(item), Pipeline):
        return 'steps'
    kind = _stock_class(type(item))
    if kind is None:
        return None
    composition = getattr(modules.get('sklearn.utils.metaestimators'), '_BaseComposition', None)
    module = modules.get(kind.__module__)
    if (composition is not None and issubclass(kind, composition) and module is not None
            and kind.__module__.startswith('sklearn.') and vars(module).get(kind.__name__) is kind):
        for name in ('transformers', 'transformer_list', 'estimators'):
            if name in vars(item):
                return name
    return None


def _fitted_base(kind):
    # A different constructor need not change an inherited prediction path.
    if type(kind) in (type, ABCMeta) and issubclass(kind, BaseEstimator):
        for base in kind.__mro__:
            if base is BaseEstimator:
                break
            module = modules.get(base.__module__)
            if (base.__module__.startswith('sklearn.') and module is not None
                    and issubclass(base, BaseEstimator) and vars(module).get(base.__name__) is base):
                return base
    return None


def _public_stored_fields(item, *, fitted_only=True):
    # Read physical instance storage, including slots introduced by a base
    # class. Looking up arbitrary fitted attributes can run a property.
    for base in type.__dict__['__mro__'].__get__(type(item)):
        members = type.__dict__['__dict__'].__get__(base)
        storage = members.get('__dict__')
        if (type(storage) is GetSetDescriptorType and storage.__objclass__ is base
                and storage.__name__ == '__dict__'):
            # Another fold can publish fitted fields while we inspect them.
            for key, value in tuple(dict.items(storage.__get__(item))):
                name = key if type(key) is str else _step_name(key)
                if _stored_name(name, fitted_only):
                    yield name, value
        if '__slots__' in members:
            for name, slot in members.items():
                if (type(slot) is MemberDescriptorType and slot.__objclass__ is base
                        and _stored_name(name, fitted_only) and slot.__name__ == name):
                    try:
                        value = slot.__get__(item)
                    except AttributeError:
                        continue  # Unset slot.
                    yield name, value


def _stored_name(name, fitted_only):
    if type(name) is not str:
        return False
    if fitted_only:
        return not name.startswith('_') and name.endswith('_')
    return not (name.startswith('__') and name.endswith('__'))


def _estimator_protocol(item):
    # sklearn also accepts estimators implementing its protocol directly.
    # Inspect the fields they stored without invoking their parameter hooks.
    kind = type(item)
    return (issubclass(kind, BaseEstimator)
            or kind not in ProxyTypes and getattr_static(item, 'get_params', _MISSING) is not _MISSING
            and (getattr_static(item, 'fit', _MISSING) is not _MISSING
                 or getattr_static(item, 'fit_transform', _MISSING) is not _MISSING))


_ESTIMATOR_COLLECTIONS = (dict, list, tuple, set, frozenset, deque)
_FITTED_MEMBER_TYPES = (BaseEstimator, *_ESTIMATOR_COLLECTIONS)
_ARRAY_ESTIMATORS = (np.ndarray, np.generic)
_ESTIMATOR_PAYLOADS = _ESTIMATOR_COLLECTIONS + _ARRAY_ESTIMATORS


def _stored_estimator_inputs(item, retained=None):
    kind = type(item)
    if not issubclass(kind, _ESTIMATOR_PAYLOADS):
        return _stored_constructor_inputs(item, retained)
    # A collection or array can hold parameters both in its native payload
    # and in ordinary constructor storage, including descriptor closures.
    values = [value for value in get_referents(item) if value is not kind]
    values.extend(_stored_constructor_inputs(item, retained))
    if issubclass(kind, _ARRAY_ESTIMATORS):
        values.extend(_stored_array_inputs(item))
    return tuple(values)


def _stored_constructor_inputs(item, retained):
    kind = type(item)
    # A custom get_params can expose a private field even when the same
    # parameter name has an unrelated default on the class.
    backing = (getattr_static(item, 'get_params', None) is not BaseEstimator.get_params
               or getattr_static(kind, '__getattribute__', None) is not object.__getattribute__
               or getattr_static(kind, '__getattr__', _MISSING) is not _MISSING
               or not _same_param_method(getattr_static(kind, '_get_param_names', None), _STANDARD_PARAM_NAMES))
    names = _constructor_fields(kind, item)
    if backing:
        declared = _declared_constructor_fields(getattr_static(kind, '__init__', None))
        if declared:
            names = dict.fromkeys((*names, *declared))
    for name in names:
        value = _stored_field(item, name, _MISSING)
        if (value is _MISSING or getattr_static(kind, name, _MISSING) is value
                and getattr_static(type(value), '__get__', None) is not None):
            # A parameter getter can read a differently named attribute or slot.
            # Inspect the instance's physical storage without evaluating the getter.
            backing = True
            if value is not _MISSING and retained is not None:
                retained.append(value)
        else:
            yield value
    if backing:
        # Inspect the actual accessor with its bound receiver. An instance
        # override may also occur in native clone or deepcopy inputs.
        for hook in ('get_params', '_get_param_names', '__getattribute__', '__getattr__'):
            accessor = getattr_static(item, hook, _MISSING)
            if accessor is not _MISSING:
                if accessor is not getattr_static(kind, hook, _MISSING):
                    yield accessor
                if retained is not None:
                    retained.append(accessor)
        yield from (value for value in get_referents(item) if value is not kind)


def _uses_declared_fit_storage(item, layers=()):
    kind = type(item)
    # Search templates are evaluated after their own parameter grid is
    # applied. Inspecting the unconfigured child can report a dormant writer.
    if not issubclass(kind, BaseEstimator):
        return _estimator_protocol(item)
    if issubclass(kind, BaseSearchCV):
        return False
    if kind is not _stock_class(kind):
        return True
    # Native estimators can pass auxiliary constructor arguments to an
    # application callable, e.g. FunctionTransformer.func(**kw_args).
    return any(callable(value) for name in _parameters(kind, item)
               for value in _field_choices(item, name, layers)[0])


def _transferred_roots(item, searches_only):
    transfers = _FOLD_TRANSFERS.get()
    record = transfers.get(id(item)) if transfers else None
    if record is not None and record[0]() is item:
        roots = record[1][searches_only]
        if roots is None:
            raise ValueError(_UNKNOWN_NESTED)
        yield from (value for weak in roots if (value := weak()) is not None)


@lru_cache(maxsize=128)
def _provider_member_reads(code, argument=None, *, indexed=False, implicit=()):
    # An immediate member access selects one operation on this provider.
    # A field that is aliased, passed on, indexed or inspected dynamically
    # can supply any of its effective methods to application code.
    reads = {}
    paths = {}
    opaque = False
    if argument is None:
        argument = code.co_varnames[0]
    instructions = _receiver_instructions(code)
    for i, op in enumerate(instructions[:-1]):
        if op.offset in implicit:
            continue
        load, name = op.opname, op.argval
        if type(name) is tuple and load.endswith(('LOAD_FAST', 'LOAD_FAST_BORROW')):
            # In a fused local-variable instruction the last load supplies the
            # receiver of the next attribute access. Earlier loads remain
            # available to the surrounding expression.
            opaque |= load.startswith('LOAD_FAST') and argument in name[:-1]
            load, name = 'LOAD_FAST', name[-1]
        if (load not in ('LOAD_FAST', 'LOAD_FAST_BORROW', 'LOAD_FAST_CHECK', 'LOAD_DEREF', 'LOAD_CLOSURE')
                or name != argument):
            continue
        field = instructions[i + 1]
        if field.opname not in ('LOAD_ATTR', 'LOAD_METHOD'):
            opaque |= field.opname not in ('RETURN_VALUE', 'STORE_ATTR', 'DELETE_ATTR')
            continue
        member = instructions[i + 2] if i + 2 < len(instructions) else None
        if indexed:
            j = i + 2
            keys = []
            while j + 1 < len(instructions):
                key, subscript = instructions[j:j + 2]
                if (key.opname not in ('LOAD_CONST', 'LOAD_SMALL_INT') or type(key.argval) not in (str, int)
                        or not (subscript.opname == 'BINARY_SUBSCR'
                                or subscript.opname == 'BINARY_OP' and subscript.argrepr == '[]')):
                    break
                keys.append(key.argval)
                j += 2
            operation = (instructions[j].argval if j < len(instructions)
                         and instructions[j].opname in ('LOAD_ATTR', 'LOAD_METHOD') else None)
            if (operation in ('fit', 'fit_transform', 'transform', 'inverse_transform')
                    and _receiver_call_end(instructions, j + 1) is None):
                # Reading a bound method can expose its receiver again.
                # Only a direct call establishes a selected fitted response.
                operation = None
            # A None jump checks identity without invoking the value. Keep it
            # distinct from truth testing and passing the field to another call.
            none_test = (not keys and member is not None and member.opname.startswith('POP_JUMP')
                         and member.opname.endswith(('_IF_NONE', '_IF_NOT_NONE')))
            paths.setdefault(field.argval, set()).add(_NONE_TEST_PATH if none_test else (tuple(keys), operation))
        if member is None or member.opname not in ('LOAD_ATTR', 'LOAD_METHOD'):
            reads[field.argval] = None
        elif reads.setdefault(field.argval, set()) is not None:
            reads[field.argval].add(member.argval)
    opaque |= '__dict__' in reads
    return (reads, opaque, paths) if indexed else (reads, opaque)


def _provider_method_roots(provider, selected, options, seen):
    kind = type(provider)
    missing = any(_stored_field(provider, name, _MISSING) is _MISSING for name in selected or ())
    if (selected is None or getattr_static(kind, '__getattribute__', _MISSING) is not object.__getattribute__
            or missing and getattr_static(kind, '__getattr__', _MISSING) is not _MISSING):
        yield from _fit_objects_in_storage([provider], False, future=False, capabilities=True, find_transformers=True)
        return
    for name in selected:
        for method in _field_choices(provider, name, options)[0]:
            owner = provider
            kind = type(method)
            if kind is MethodType:
                owner, method = method.__self__, method.__func__
            elif kind is staticmethod or kind is classmethod:
                method = method.__func__
                if kind is classmethod:
                    owner = provider if issubclass(type(provider), type) else type(provider)
            elif kind is property:
                method = method.fget
            elif (kind not in (FunctionType, WrapperDescriptorType, MethodDescriptorType)
                  and getattr_static(kind, '__get__', None) is not None):
                yield from _fit_objects_in_storage([provider], False, future=False, capabilities=True,
                                                   find_transformers=True)
                continue
            key = id(owner), id(method)
            if (key in seen or id(type(method)) in _GRID_ATOMS or method is _MISSING
                    or kind is WrapperDescriptorType or kind is MethodDescriptorType):
                continue
            seen.add(key)
            yield from _fit_objects_in_storage([method], False, future=False, accessor_owner=owner,
                                               capabilities=type(method) is not FunctionType, find_transformers=True)


def _pipeline_entry(model, key):
    # A fitted pipeline exposes the same step by name and by position.
    # Read its stored pairs without invoking an application's __getitem__.
    if type(model) is Pipeline and _native_step_method(model, '__getitem__', 'Pipeline', modules[Pipeline.__module__]):
        rows = _scoring_field(model, 'steps')
        if type(rows) in (tuple, list) and all(type(row) in (tuple, list) and len(row) == 2
                                               and type(row[0]) is str for row in rows):
            if type(key) is int and -len(rows) <= key < len(rows):
                return rows[key]
            if type(key) is str:
                return key, dict(rows).get(key, _MISSING)
    return None, _MISSING


def _selected_fitted_members(value, paths):
    # Exact built-in lookups cannot invoke an application-supplied index or
    # mapping key. An unrecognized lookup leaves the full payload eligible.
    for keys, operation in paths or (((), None),):
        member = value
        for key in keys:
            kind = type(member)
            if kind is dict and all(type(k) in (str, int) for k in member) and key in member:
                member = member[key]
            elif kind in (list, tuple) and type(key) is int and -len(member) <= key < len(member):
                member = member[key]
            elif kind is Pipeline and (step := _pipeline_entry(member, key)[1]) is not _MISSING:
                member = step
            else:
                operation = None
                break
        yield member, operation


def _stored_fitted_members(value):
    # Traverse only physical, finite container payloads. A fitted composition
    # can store estimators inside rows or dictionaries, alongside numeric data.
    pending = [value]
    seen = set()
    while pending:
        member = pending.pop()
        kind = type(member)
        if id(member) in seen or id(kind) in _GRID_ATOMS:
            continue
        seen.add(id(member))
        if issubclass(kind, _ESTIMATOR_COLLECTIONS) and not issubclass(kind, BaseEstimator):
            # A collection subclass can also implement the operation itself.
            if kind not in _ESTIMATOR_COLLECTIONS:
                yield member
            pending.extend(part for part in get_referents(member) if part is not kind)
        elif kind is np.ndarray:
            if member.dtype.hasobject:
                for cells, _ in _array_object_fields(member):
                    pending.extend(cells.flat)
        else:
            yield member


def _fitted_field_payload(value):
    kind = type(value)
    return issubclass(kind, _FITTED_MEMBER_TYPES) or kind is np.ndarray and value.dtype.hasobject


def _check_response_operations(operations, ancestors, configured):
    if configured:
        # The configured provider walk below follows FunctionTransformer
        # arguments using the actual candidate layers. Do not inspect them
        # again as if their unfitted state were a fitted response.
        operations = ((value, op) for value, op in operations if not _has_transformer_keywords(value))
    _check_scoring_operations(operations, ancestors, False, ())


def _check_response_bindings(item, name, method, state, ancestors, call, *, configured):
    # Keep the defaults that a selected fitted method can actually receive.
    # An unknown caller supplies no proof that a default was replaced.
    available_if = getattr(modules.get('sklearn.utils._available_if'), '_AvailableIfDescriptor', None)
    if type(method) is available_if and getattr_static(type(item), name, _MISSING) is method:
        # Lookup checks availability. Only the selected response executes
        # the wrapped function with this estimator as its receiver.
        body = _stored_field(method, 'fn')
        if type(body) is FunctionType:
            method = MethodType(body, item)
    function = method.__func__ if type(method) in (MethodType, staticmethod, classmethod) else method
    if (type(function) is not FunctionType
            or type(module := function.__globals__.get('__name__')) is str and module.startswith('sklearn.')):
        return
    # Even without defaults a fitted step can fit a supplied template.
    # Preserve the actual argument bindings when following a child call,
    # including an explicit None that replaces a stored comparison.
    if (not call[1] and not configured
            and function.__defaults__ is None and function.__kwdefaults__ is None and function.__closure__ is None):
        code = function.__code__
        receiver = method.__self__ if type(method) is MethodType else item
        if not _may_fit_search(function, {code.co_varnames[0]: receiver} if code.co_argcount else {}):
            return
    if type(method) is staticmethod:
        method = function
    elif type(method) is classmethod:
        method = MethodType(function, type(item))
    elif (method is function and getattr_static(type(item), name, _MISSING) is method and type(state) is dict
          and not any(type(key) is str and key == name for key in state)):
        method = MethodType(function, item)
    positional, keywords = call[:2]
    supplied = call[4].arguments if len(call) == 5 else None
    routing = call[3] if len(call) >= 4 else None
    if configured:
        operations = _scoring_transformers(method, dict.fromkeys(keywords), positional, supplied,
                                            configured=configured, routing=routing)
        _check_response_operations(operations, ancestors, True)
    else:
        _check_scoring_inputs(method, dict.fromkeys(keywords), positional, ancestors, supplied, routing=routing)


def _check_response_lookup(item, name, entry, ancestors, *, discarded, configured):
    # getattr_static can also return an instance attribute. Only a descriptor
    # selected from the class executes code when sklearn looks up this name.
    if (entry is _MISSING or type(entry) in (FunctionType, MethodType, staticmethod, classmethod)
            or getattr_static(type(item), name, _MISSING) is not entry):
        return
    available_if = getattr(modules.get('sklearn.utils._available_if'), '_AvailableIfDescriptor', None)
    if type(entry) is available_if:
        function, args = _stored_field(entry, 'check'), (item,)
    elif type(entry) is property:
        function, args = entry.fget, (item,)
    else:
        function = getattr_static(type(entry), '__get__', None)
        if type(function) is not FunctionType:
            return
        args = (entry, item, type(item))
    if function is None:
        return
    if type(function) is FunctionType:
        module = function.__globals__.get('__name__')
        if (type(module) is str and module.startswith('sklearn.') and module in modules
                and function.__globals__ is vars(modules[module])):
            # Native checks delegate to the configured children, which the
            # composition-specific response traversal follows separately.
            return
    operations = _scoring_transformers(function, {}, 0, None, leading=args, configured=configured,
                                       discarded_response=discarded and type(entry) is not available_if)
    _check_response_operations(operations, ancestors, configured)


def _routed_transform_method(item, entry):
    # TransformerMixin can wrap transform for set_output. Its native
    # wrapper forwards the keywords unchanged to the function in cell f.
    module = modules.get('sklearn.utils._set_output')
    if (module is not None and type(entry) is FunctionType and entry.__globals__ is vars(module)
            and entry.__code__.co_qualname == '_wrap_method_output.<locals>.wrapped'
            and 'f' in entry.__code__.co_freevars and getattr_static(type(item), 'transform', None) is entry):
        try:
            body = entry.__closure__[entry.__code__.co_freevars.index('f')].cell_contents
        except ValueError:
            return entry
        if type(body) is FunctionType:
            return MethodType(body, item)
    return entry


def _provider_transformers(item, layers, *, fitted_only=False, fitted_delegates=None, fitted_calls=None,
                           response_calls=None, ancestors=()):
    # Follow declared providers from the operations which can receive this
    # estimator during the configured fit and scoring. An application scorer
    # can choose a different operation or access a provider directly.
    kind = type(item)
    observer = _MODEL_OBSERVER.get()
    mro = type.__dict__['__mro__'].__get__(kind)
    state = _instance_parameter_dict(item, mro)
    # A fitted response can delegate through an application-named field
    # such as self.model_.predict(X), even outside a sklearn meta-estimator.
    # Applications need not suffix every delegated predictor's name with "_".
    fitted = {}

    def remember_fitted(name, paths=()):
        if fitted_delegates is None or not _stored_name(name, fitted_only=False):
            return False
        # The same name may exist in a base slot, the instance dictionary,
        # and one or more classes. Use the value selected by Python lookup.
        value = (_passive_parameter_field(item, name, mro, state) if type(state) is dict
                 else _stored_field(item, name, _MISSING))
        if (value is not _MISSING and (_fitted_field_payload(value)
                or any(operation and _fitted_response_receiver(value, ((operation,),)) for _, operation in paths))):
            fitted[name] = value
            return True
        return False

    if fitted_delegates is not None:
        entries = (dict.items(state) if type(state) is dict and all('__slots__' not in vars(base) for base in mro)
                   else _public_stored_fields(item, fitted_only=False))
        for name, child in entries:
            if _fitted_field_payload(child):
                remember_fitted(name)
    stored_calls = () if type(state) is not dict else tuple(
        name for name, value in dict.items(state) if type(name) is str and callable(value))
    if _inherits_stock_methods(kind, _stock_class(kind)):
        if not stored_calls and not fitted:
            return
        # An unrelated stored scorer on a fitted search does not replace
        # its response. A delegated operation can still be shadowed even
        # when the native class implements it only through __getattr__.
        response_names = {name for group in _MODEL_RESPONSES.get() for name in group}
        fields = _constructor_fields(kind, item)
        if fitted_only and issubclass(kind, BaseSearchCV):
            # Response delegation uses the fitted winner and (for score)
            # scorer_. The constructor's scoring and refit already ran.
            fields = tuple(name for name in fields if name not in ('scoring', 'refit'))
        if not fitted and not observer and not any(name in response_names or name in fields or
                                    getattr_static(kind, name, _MISSING) is not _MISSING for name in stored_calls):
            return
    else:
        fields = _constructor_fields(kind, item)
    operations = {'__sklearn_tags__', '__sklearn_is_fitted__'}
    if not fitted_only:
        operations.add('fit')
    custom_lookup = getattr_static(type(item), '__getattribute__') is not object.__getattribute__
    fallback = getattr_static(type(item), '__getattr__', _MISSING)
    if custom_lookup:
        operations.add('__getattribute__')
    if fallback is not _MISSING:
        operations.add('__getattr__')
    if observer:
        # An application observer chooses the operation itself. Include its
        # receiver's own class members; read the effective value so an
        # override shadows the older implementation. Do not walk modules.
        for base in type.__dict__['__mro__'].__get__(type(item)):
            namespace = type.__dict__['__dict__'].__get__(base)
            module = namespace.get('__module__')
            if base is object or type(module) is str and module.startswith('sklearn.'):
                continue
            operations.update(name for name in namespace if type(name) is str and not name.startswith('__'))
        operations.update(stored_calls)
    response_ancestors = ancestors if id(item) in ancestors else (*ancestors, id(item))
    configured = None if fitted_only else (item, layers)
    for alternatives in _MODEL_RESPONSES.get():
        selected = False
        for name in alternatives:
            if fitted_only and name in ('fit', 'fit_transform'):
                continue
            entry = getattr_static(item, name, _MISSING)
            # A freshly fitted candidate can use a retained benchmark
            # from its response method just like a prefit predictor.
            if name in _SCORING_RESPONSES:
                _check_response_lookup(item, name, entry, response_ancestors, discarded=selected,
                                       configured=configured)
            if selected:
                # sklearn looks up every response before choosing the first
                # available one. Only the chosen method body receives rows.
                continue
            if fitted_only or name in _SCORING_RESPONSES:
                default_call = (0 if fitted_only else 1, ())
                call = response_calls.get(name, default_call) if response_calls else default_call
                method = _routed_transform_method(item, entry) if name == 'transform' else entry
                _check_response_bindings(item, name, method, state, response_ancestors, call,
                                         configured=configured)
                if name == 'score' and any(_native_step_method(item, name, owner, modules['sklearn.base'])
                                           for owner in ('ClassifierMixin', 'RegressorMixin')):
                    # Both mixins call self.predict(X). Its defaults and
                    # receiver belong to the selected candidate, and y and
                    # sample_weight are arguments to score alone.
                    predict = getattr_static(item, 'predict', _MISSING)
                    _check_response_lookup(item, 'predict', predict, response_ancestors,
                                           discarded=False, configured=configured)
                    _check_response_bindings(item, 'predict', predict, state, response_ancestors, (1, ()),
                                             configured=configured)
            operations.add(name)
            if name in ('decision_function', 'predict_proba', 'predict_log_proba', 'predict'):
                operations.add('classes_')
            selected = not custom_lookup and (type(entry) in (FunctionType, MethodType)
                         or type(entry) in (classmethod, staticmethod) and type(entry.__func__) is FunctionType)
    pending = [getattr_static(item, name, _MISSING) for name in operations]
    visited = set()
    seen = set()
    read_fields = {}
    fitted_paths = {}
    application_reads = set()
    opaque = _MODEL_OBSERVER.get() or custom_lookup
    while pending:
        function = pending.pop()
        if function is _MISSING or id(function) in visited:
            continue
        visited.add(id(function))
        if _has_transformer_keywords(function):
            yield function
            continue
        available_if = getattr(modules.get('sklearn.utils._available_if'), '_AvailableIfDescriptor', None)
        if type(function) is available_if:
            pending.extend((_stored_field(function, 'fn'), _stored_field(function, 'check')))
            continue
        if type(function) is property:
            function = function.fget
        elif type(function) in (staticmethod, classmethod, MethodType):
            function = function.__func__
        if type(function) is not FunctionType:
            # No application descriptor needs to run during inspection.
            if type(function) in (GetSetDescriptorType, MemberDescriptorType, WrapperDescriptorType, MethodDescriptorType):
                continue
            descriptor = getattr_static(type(function), '__get__', None) is not None or callable(function)
            if descriptor:
                opaque = True
                for root in _provider_method_roots(function, None, (), seen):
                    if _has_transformer_keywords(root):
                        yield root
            continue
        # CPython 3.12 loads self explicitly for super().method(). That
        # implicit receiver selects an ancestor method, without exposing
        # every displaced constructor field to an arbitrary consumer.
        implicit = ()
        code = function.__code__
        if ('__class__' in code.co_freevars and 'super' in code.co_names
                and type(function.__builtins__) is dict
                and function.__globals__.get('super', function.__builtins__.get('super')) is super):
            owner = dict(_stored_function_bindings(function)).get('__class__')
            for index, base in enumerate(mro):
                if base is owner:
                    for name, offsets, _, _ in _scoring_super_calls(code):
                        parent = _mro_field(mro[index + 1:], name)
                        if type(parent) is FunctionType:
                            pending.append(parent)
                            implicit += offsets
                    break
        bound_inputs = (function.__defaults__ is not None or function.__kwdefaults__ is not None
                        or function.__closure__ is not None)
        if bound_inputs:
            # A framework wrapper can invoke application code with this
            # receiver. Follow its actual stored callable, including through
            # stacked wrappers; __wrapped__ is only introspection metadata.
            for implementation in _method_implementations(function):
                if implementation is _MISSING:
                    # An opaque retained object need not receive this
                    # estimator. For example, an unrelated predictor can
                    # score the result of self.provider.run(rows). Preserve
                    # that selection unless the receiver itself is forwarded.
                    code = function.__code__
                    opaque |= not code.co_argcount or _provider_member_reads(code, implicit=implicit)[1]
                elif implementation is not function:
                    pending.append(implementation)
        module = function.__globals__.get('__name__')
        if type(module) is str and module.startswith('sklearn.'):
            # Native operations use the actual receiver. For example, the
            # forest's predict can call an application override of predict_proba.
            if function.__code__.co_argcount:
                reads, _, paths = _provider_member_reads(function.__code__, indexed=True)
                # A native response can invoke a constructor's callable
                # through a helper (for example a selector's importance_getter).
                for name, selected in reads.items():
                    if name in fitted or remember_fitted(name, paths[name]):
                        fitted_paths.setdefault(name, set()).update(paths[name])
                    elif name not in fields:
                        pending.append(_stored_field(item, name, _MISSING))
                    if name in fitted or (name in fields and name in stored_calls):
                        if selected is None:
                            read_fields[name] = None
                        elif read_fields.setdefault(name, set()) is not None:
                            read_fields[name].update(selected)
            continue
        if bound_inputs:
            # This function's used retained inputs survive cloning separately
            # from the estimator's (possibly replaced) constructor fields.
            for root in _fit_objects_in_storage([function], False, future=False,
                                               accessor_owner=_MISSING, find_transformers=True):
                if _has_transformer_keywords(root):
                    yield root
        if not function.__code__.co_argcount:
            opaque = True
            continue
        reads, indirect, paths = _provider_member_reads(function.__code__, indexed=True, implicit=implicit)
        opaque |= indirect
        application_reads.update(reads)
        for field, selected in reads.items():
            if field in fitted or remember_fitted(field, paths[field]):
                fitted_paths.setdefault(field, set()).update(paths[field])
            elif field not in fields:
                pending.append(getattr_static(item, field, _MISSING))
            if field in fitted or field in fields or (type(state) is dict and field in state and not callable(state[field])):
                if selected is None:
                    read_fields[field] = None
                elif read_fields.setdefault(field, set()) is not None:
                    read_fields[field].update(selected)
        if fitted_calls is not None and fitted.keys() & reads.keys() and not opaque:
            for path, operation, count, keywords in _scoring_uses(function.__code__, function.__code__.co_varnames[0]):
                if (operation not in _SCORING_RESPONSES or not path or path[0][0] != 'field' or path[0][1] not in fitted
                        or any(kind != 'key' for kind, _ in path[1:])):
                    continue
                keys = tuple(key for _, key in path[1:])
                for member, selected in _selected_fitted_members(fitted[path[0][1]], ((keys, operation),)):
                    if selected is not None:
                        calls = fitted_calls.setdefault(id(member), {})
                        previous = calls.get(selected, (count, keywords))
                        calls[selected] = min(previous[0], count), tuple(k for k in previous[1] if k in keywords)
    if opaque:
        if fitted_calls is not None:
            fitted_calls.clear()
        if fitted_delegates is not None:
            # A forwarded receiver or an application observer may select a
            # class-stored collection dynamically. Keep the effective value
            # for each application field, just as for a direct member read.
            for base in mro:
                namespace = type.__dict__['__dict__'].__get__(base)
                module = namespace.get('__module__')
                if base is object or type(module) is str and module.startswith('sklearn.'):
                    continue
                for name, value in namespace.items():
                    if _fitted_field_payload(value):
                        remember_fitted(name)
        # An opaque use permits ordinary delegated responses. It can coexist
        # with a direct call to fit(), which evaluates a search's current grid.
        for name, paths in fitted_paths.items():
            fitted_paths[name] = {path for path in paths if path[1] == 'fit'}
            fitted_paths[name].add(((), None))
        read_fields.update(dict.fromkeys(fields))
        read_fields.update(dict.fromkeys(fitted))
    # Native fitted transform/inverse calls already check their keyword
    # mappings in _transformer_search_roots. A scorer or an application
    # method that can inspect a mapping directly still needs both checks.
    native_keywords = (fitted_only and kind is FunctionTransformer and not opaque
                       and not _has_model_callbacks(item) and _native_transform_dispatch(item)
                       and type(state) is dict and all(type(name) is str for name in state)
                       and state.keys() <= {'func', 'inverse_func', 'validate', 'accept_sparse', 'check_inverse',
                                            'feature_names_out', 'kw_args', 'inv_kw_args',
                                            'n_features_in_', 'feature_names_in_'}
                       and not callable(state.get('feature_names_out')) and _MODEL_RESPONSES.get()
                       and all(group in (*_PREPROCESSING, ('inverse_transform',)) for group in _MODEL_RESPONSES.get()))
    for field, selected in read_fields.items():
        if field in fitted:
            if (native_keywords and field in ('kw_args', 'inv_kw_args') and field not in application_reads
                    and type(fitted[field]) is dict and all(type(key) is str for key in fitted[field])):
                continue
            paths = fitted_paths.get(field)
            if paths and _NONE_TEST_PATH in paths:
                paths = paths - {_NONE_TEST_PATH}
                # A presence check on a plain instance field adds no response
                # to its separately observed uses. Keep the full check for a
                # descriptor, dynamic lookup, or a field with no other use.
                if (not paths or opaque or type(state) is not dict or not all(type(key) is str for key in state)
                        or dict.get(state, field, _MISSING) is not fitted[field] or _mro_field(mro, field) is not _MISSING):
                    paths.add(((), None))
            for member, operation in _selected_fitted_members(fitted[field], paths):
                for child in _stored_fitted_members(member):
                    direct = operation if child is member else None
                    if direct is None and fitted_calls is not None:
                        # A separate handoff of this receiver can invoke the
                        # same response with different arguments.
                        fitted_calls.pop(id(child), None)
                    if (_estimator_protocol(child) or
                            direct and _fitted_response_receiver(child, ((direct,),))):
                        if (_has_transformer_keywords(child) and
                                direct not in ('fit', 'fit_transform', 'transform', 'inverse_transform')):
                            # An application can read a live mapping, keep a
                            # bound method, or pass the fitted transformer on.
                            # Its configured transform need not run at all.
                            yield child
                        responses = ((direct,),) if direct else (*_DELEGATED_RESPONSES, ('inverse_transform',))
                        if not observer and not stored_calls and _inherits_stock_methods(kind, _fitted_base(kind)):
                            # Native composition routing can resolve a stored
                            # collection more precisely than a bytecode read.
                            routed = _child_responses(item, field, None, layers)
                            if routed is not _DELEGATED_RESPONSES:
                                responses = routed
                        fitted_delegates.append((child, responses))
                    else:
                        # Providers stored beside fitted estimators can run
                        # configured transformers from ordinary methods.
                        for root in _provider_method_roots(child, (direct,) if direct else None, (), seen):
                            if _has_transformer_keywords(root):
                                yield root
            continue
        providers, start = _field_choices(item, field, layers)
        options = _descendant_layers(field, layers[start:])
        for provider in providers:
            if id(type(provider)) in _GRID_ATOMS:
                continue
            for root in _provider_method_roots(provider, selected, options, seen):
                if _has_transformer_keywords(root):
                    yield root


def _provider_transformer_searches(item, layers, ancestors, response_calls):
    for transformer in _provider_transformers(item, layers, ancestors=ancestors, response_calls=response_calls):
        yield from _supplied_argument_searches(transformer)


def _declared_fit_objects(item, layers=(), *, searches_only=False, future=False, ancestors=(), response_calls=None):
    # A custom fit can synchronously fit a pipeline in a declared container.
    # Callback coordination depends on the objects in this fold, even when
    # the constructor or parameter routing is unsuitable for proving ownership.
    kind = type(item)
    yield from _transferred_roots(item, searches_only)
    if _uses_declared_fit_storage(item, layers):
        if searches_only:
            yield from _provider_transformer_searches(item, layers, ancestors, response_calls)
        retained = []
        fields = _stored_estimator_inputs(item, retained)
        choices = (value for layer in layers for values in layer.values() for value in values)
        yield from _stored_fit_objects(chain(fields, choices), searches_only,
                                       check_future_copy=future and searches_only, exposed_transformers=searches_only)
        if retained:
            yield from _fit_objects_in_storage(retained, searches_only, future=False, accessor_owner=item,
                                               exposed_transformers=searches_only)
        if future and searches_only and issubclass(kind, _ESTIMATOR_PAYLOADS):
            # get_params may expose a member as a retained dictionary key.
            # Its original storage can then survive the next sklearn clone.
            yield from _stored_fit_objects(fields, True, exposed_transformers=True)
    elif (field := _named_field(item)) is not None:
        sequences, _ = _field_choices(item, field, layers)
        yield from _named_auxiliary_objects(sequences, field, searches_only, future)


def _inherits_stock_methods(kind, stock):
    if kind is stock:
        return True
    if stock is None or type(kind) not in (type, ABCMeta) or not issubclass(kind, stock):
        return False
    # Empty sklearn subclasses can acquire metadata request descriptors and
    # ABC bookkeeping from their base class during class construction.
    metadata = {'__module__', '__doc__', '__slots__', '__firstlineno__', '__static_attributes__',
                '__abstractmethods__', '_abc_impl', '_sklearn_auto_wrap_output_keys'}
    request = getattr(modules.get('sklearn.utils._metadata_requests'), 'RequestMethod', None)
    for base in kind.__mro__:
        if base is stock:
            return True
        if any(name not in metadata and not (name.startswith('set_') and name.endswith('_request')
                                              and type(member) is request)
               for name, member in vars(base).items()):
            return False
    return False


def _native_transformer_type(kind):
    return _inherits_stock_methods(kind, FunctionTransformer)


def _callable_factory(value):
    while issubclass(type(value), partial) and getattr_static(type(value), '__call__') is partial.__call__:
        value = partial.func.__get__(value)
    return value if issubclass(type(value), type) else None


def _has_transformer_keywords(item, layers=()):
    return issubclass(type(item), FunctionTransformer) and (
        any(value is not None for name in ('kw_args', 'inv_kw_args') for value in _field_choices(item, name, layers)[0])
        or any(_callable_factory(value) is not None for name in ('func', 'inverse_func')
               for value in _field_choices(item, name, layers)[0]))


def _native_step_method(item, name, owner, module, *, fit_target=False):
    method = getattr_static(item, name, None)
    descriptor = getattr(modules.get('sklearn.utils._available_if'), '_AvailableIfDescriptor', None)
    if type(method) is descriptor:
        # available_if runs its check with the receiver before binding fn.
        check = vars(method).get('check')
        if type(check) is not FunctionType or check.__globals__ is not vars(module):
            return False
        method = vars(method).get('fn')
    if type(method) is not FunctionType:
        return False
    # A native fit_transform can carry both the output and fit-context
    # decorators. Verify each wrapper's actual delegated function.
    for _ in range(2):
        wrapper = method.__code__.co_qualname
        if wrapper == '_fit_context.<locals>.decorator.<locals>.wrapper':
            source_name, target = 'sklearn.base', 'fit_method'
        elif wrapper == '_wrap_method_output.<locals>.wrapped':
            source_name, target = 'sklearn.utils._set_output', 'f'
        elif fit_target and wrapper == '_deprecate_positional_args.<locals>._inner_deprecate_positional_args.<locals>.inner_f':
            source_name, target = 'sklearn.utils.validation', 'f'
        else:
            break
        source = modules.get(source_name)
        if source is None or method.__globals__ is not vars(source):
            return False
        wrapped = vars(method).get('__wrapped__')
        cells = dict(zip(method.__code__.co_freevars, method.__closure__ or ()))
        if type(wrapped) is not FunctionType or target not in cells:
            return False
        try:
            delegated = cells[target].cell_contents
            if source_name == 'sklearn.utils.validation':
                # In sklearn 1.6 the native fold passes (self, X, y) through
                # this shim unchanged when it fits the positional argument list.
                factory = vars(source).get('_deprecate_positional_args')
                args = cells['all_args'].cell_contents
                if (type(factory) is not FunctionType or not any(
                        body is method.__code__ for body in _lexical_method_bodies(factory.__code__))
                        or type(method.__builtins__) is not dict
                        or method.__globals__.get('len', method.__builtins__.get('len')) is not len
                        or type(args) is not list or len(args) < 3):
                    return False
        except (KeyError, ValueError):
            return False
        if delegated is not wrapped:
            return False
        method = wrapped
    return method.__globals__ is vars(module) and method.__code__.co_qualname == owner + '.' + name


def _native_transform_dispatch(item):
    # Only the installed native dispatch establishes that the function is
    # the sole consumer of its keyword arguments.
    return (_native_step_method(item, 'fit_transform', 'TransformerMixin', modules['sklearn.base'])
            and all(_native_step_method(item, name, 'FunctionTransformer', modules[FunctionTransformer.__module__])
                    for name in ('fit', 'transform', 'inverse_transform', '_transform', '_check_inverse_transform',
                                 'get_feature_names_out')))


def _native_forward_parent(item):
    # A stock uncached pipeline fits and transforms intermediate steps, then
    # calls its final estimator for predictions or scoring. A different caller
    # (e.g. TransformedTargetRegressor) can explicitly invert a transformer.
    if _has_model_callbacks(item):
        return False
    methods = ('fit', 'transform', 'predict', 'predict_proba', 'decision_function', 'score')
    if type(item) is Pipeline:
        return all(_native_step_method(item, name, 'Pipeline', modules[Pipeline.__module__])
                   for name in (*methods, '_fit', '_iter', 'fit_transform'))
    # A native nested search fits the configured candidate and delegates each
    # response to its refitted winner. Its effective scorer is checked separately.
    module = modules[BaseSearchCV.__module__]
    return (_native_step_method(item, '_run_search', type(item).__name__, module)
            and all(_native_step_method(item, name, 'BaseSearchCV', module) for name in methods))


def _native_search_type(item):
    return type(item) is GridSearchCV or type(item) is RandomizedSearchCV


def _transform_ignores_keywords(function):
    # The only admitted Python body returns its first positional argument
    # directly. A missing keyword-name reference also occurs with **kwargs,
    # locals(), forwarding functions and arbitrary compiled callables.
    if function is None:
        function = vars(modules[FunctionTransformer.__module__]).get('_identity')
    return (type(function) is FunctionType and function.__code__.co_argcount >= 1
            and function.__code__.co_code == _returns_self.__code__.co_code
            and not function.__code__.co_exceptiontable)


def _factory_operations(factory):
    meta = type.__dict__['__mro__'].__get__(type(factory))
    classes = type.__dict__['__mro__'].__get__(factory)
    return [_mro_field(meta, '__call__'), _mro_field(classes, '__new__'), _mro_field(classes, '__init__')]


def _data_descriptor(member):
    slots = type.__dict__['__mro__'].__get__(type(member))
    return _mro_field(slots, '__get__') is not _MISSING and any(
        _mro_field(slots, name) is not _MISSING for name in ('__set__', '__delete__'))


def _exposed_class_members(kind, inspected):
    # A class and its metaclass expose each physical namespace through
    # __mro__ and __dict__, including constructors and shadowed descriptors.
    # Read each namespace directly without invoking application lookup.
    pending = [kind, type(kind)]
    while pending:
        start = pending.pop()
        for base in type.__dict__['__mro__'].__get__(start):
            if base is type or base is object or id(base) in inspected:
                continue
            inspected.add(id(base))
            for value in type.__dict__['__dict__'].__get__(base).values():
                if id(type(value)) not in _PASSIVE_MEMBER_TYPES:
                    yield value
                    if issubclass(type(value), type):
                        pending.extend((value, type(value)))


def _record_class_inputs(root, paths, selected):
    # Resolve literal paths without invoking a provider. An unresolved call
    # result, descriptor or dynamic lookup can expose its receiver's storage.
    for path in paths:
        pending = [(root, 0)]
        while pending:
            item, index = pending.pop()
            kind = type(item)
            if id(kind) in _GRID_ATOMS:
                continue
            if index < len(path):
                mode, key = path[index]
                if mode == 'items' and id(kind) in _BINDING_CONTAINERS:
                    pending.extend((part, index + 1) for part in get_referents(item))
                    continue
                if mode == 'key':
                    if kind is dict and all(type(name) in (int, str) for name in item):
                        pending.append((dict.get(item, key), index + 1))
                        continue
                    if (kind is tuple or kind is list) and type(key) is int and -len(item) <= key < len(item):
                        pending.append((item[key], index + 1))
                        continue
                if mode == 'field':
                    mro = type.__dict__['__mro__'].__get__(kind)
                    lookup = _mro_field(mro, '__getattribute__')
                    if kind is not SimpleNamespace and lookup is not object.__getattribute__ and lookup is not type.__getattribute__:
                        selected[id(item)] = item
                        continue
                    part = _stored_field(item, key, _MISSING)
                    entry = _mro_field(mro, key)
                    if part is not _MISSING and (entry is _MISSING or not _data_descriptor(entry)
                                                 or type(entry) is MemberDescriptorType):
                        if part is entry and type(part) in (FunctionType, classmethod):
                            # Taking an instance method can also expose its
                            # bound __self__ without that object being stored.
                            selected[id(item)] = item
                        pending.append((part, index + 1))
                        continue
                if mode == 'result':
                    part = _stored_field(item, key, _MISSING)
                    bound = type(part) is MethodType or type(part) is classmethod or (
                        type(part) is FunctionType and _mro_field(type.__dict__['__mro__'].__get__(kind), key) is part)
                    if type(part) in (MethodType, classmethod, staticmethod):
                        part = part.__func__
                    if type(part) is FunctionType:
                        code = part.__code__
                        ops = [op for op in _receiver_instructions(code) if op.opname not in ('RESUME', 'COPY_FREE_VARS')]
                        if len(ops) == 2 and ops[1].opname == 'RETURN_VALUE':
                            if (ops[0].opname.startswith('LOAD_FAST') and type(ops[0].argval) is str
                                    and ops[0].argval in code.co_varnames[int(bound):code.co_argcount - len(part.__defaults__ or ())]):
                                continue  # This operation directly returns a required data argument.
                            if ops[0].opname == 'LOAD_DEREF' and ops[0].argval in code.co_freevars:
                                try:
                                    result = part.__closure__[code.co_freevars.index(ops[0].argval)].cell_contents
                                except ValueError:
                                    continue
                                pending.append((result, index + 1))
                                continue
            selected[id(item)] = item


def _supplied_members(item, factory, inspected_shapes, inspected_classes, raw_inputs, inspected_calls):
    # The recipient can select a method by name, through a descriptor or a
    # special-method slot. Read effective class storage without calling it.
    # Functions below contribute their defaults and closure, never their globals.
    kind = type(item)
    mro = type.__dict__['__mro__'].__get__(item if factory else kind)
    meta = type.__dict__['__mro__'].__get__(kind) if factory else ()
    state = None if factory else _instance_parameter_dict(item, mro)
    shape = None
    if not factory and (type(kind) is type or type(kind) is ABCMeta) and type(state) is dict:
        state = state.copy()
        if all(type(name) is str for name in state):
            # Instances with the same attribute names expose the same class
            # members. Their stored *values* are visited separately below.
            shape = (kind, frozenset(state))
            if shape in inspected_shapes:
                if raw_inputs is not None:
                    _record_class_inputs(item, inspected_shapes[shape], raw_inputs)
                return
    paths = set()
    if meta:
        yield from _supplied_class_members(meta, inspected_classes, paths, raw_inputs, inspected_calls, other=mro, is_meta=True)
    yield from _supplied_class_members(mro, inspected_classes, paths, raw_inputs, inspected_calls,
                                       state=state, other=meta, factory=factory)
    if shape is not None:
        inspected_shapes[shape] = paths
    if raw_inputs is not None:
        _record_class_inputs(item, paths, raw_inputs)


@lru_cache(maxsize=128)
def _direct_super_names(code):
    # Qualify only immediate named reads from zero-argument super(). A super
    # object passed to getattr, a callback or any other consumer exposes its
    # ancestor receiver without identifying the operation it will select.
    ops = _receiver_instructions(code)
    names = []
    for index, op in enumerate(ops):
        if op.opname != 'LOAD_GLOBAL' or op.argval != 'super':
            continue
        following = ops[index + 1:index + 4]
        if (len(following) == 3 and following[0].opname == 'LOAD_DEREF' and following[0].argval == '__class__'
                and following[1].opname == 'LOAD_FAST' and following[2].opname == 'LOAD_SUPER_ATTR'):
            names.append(following[2].argval)
            continue
        if following and following[0].opname == 'PRECALL':
            following = following[1:]
        if (len(following) >= 2 and following[0].opname == 'CALL' and following[0].arg == 0
                and following[1].opname in ('LOAD_METHOD', 'LOAD_ATTR')):
            names.append(following[1].argval)
            continue
        return None
    return names or None


@lru_cache(maxsize=2048)
def _binding_globals(code):
    return tuple(op.argval for op in _receiver_instructions(code) if op.opname == 'LOAD_GLOBAL')


@lru_cache(maxsize=2048)
def _lexical_method_bodies(code):
    # Nested functions and comprehensions can receive the same instance and
    # class cell as their enclosing method. Their operations live in separate
    # code objects, even when the method immediately invokes them.
    return (code, *(body for part in code.co_consts if type(part) is CodeType
                    for body in _lexical_method_bodies(part)))


@lru_cache(maxsize=4096)
def _receiver_class_paths(code, receiver, *, native_lookup=False, callable_input=False):
    # Follow a supplied value and the values selected from it. Each path
    # identifies the stored object whose class can escape ordinary dispatch.
    # A named method only constrains the call itself: its result can still
    # be assigned to a local and passed on for a different operation.
    exposed = set()
    pending = [(code, receiver, (), 0, frozenset())]
    seen = set()
    while pending:
        origin, local, prefix, first, parents = pending.pop()
        role = (origin, local, first)
        if role in parents:
            exposed.add(prefix)
            continue
        if (role, prefix) in seen:
            continue
        seen.add((role, prefix))
        for body in _lexical_method_bodies(origin):
            if body is not origin and local not in body.co_freevars:
                continue
            if any(name in body.co_names for name in _LOCAL_NAMESPACE_READS):
                exposed.add(prefix)
                continue
            ops = _receiver_instructions(body)
            earliest = _reachable_local_start(body, first) if body is origin and first else 0
            for i, op in enumerate(ops[:-1]):
                if i < earliest:
                    continue
                if not (op.opname.startswith('LOAD_FAST') or op.opname in (
                        'LOAD_DEREF', 'LOAD_CLASSDEREF', 'LOAD_FROM_DICT_OR_DEREF', 'LOAD_NAME')
                        or op.opname.endswith(('_LOAD_FAST', '_LOAD_FAST_BORROW'))):
                    continue
                name = op.argval
                if type(name) is tuple:
                    if op.opname.startswith('LOAD_FAST') and local in name[:-1]:
                        exposed.add(prefix)
                    name = name[-1]
                if name != local:
                    continue
                path = prefix
                j = i + 1
                # A literal native lookup selects one stored field. Inspect
                # how its *result* is used, even if the name itself is ordinary.
                if native_lookup and i and ops[i - 1].opname == 'LOAD_GLOBAL' and ops[i - 1].arg & 1:
                    builtin = ops[i - 1].argval
                    end = j + (builtin in ('getattr', 'hasattr'))
                    if end < len(ops) and ops[end].opname == 'PRECALL':
                        end += 1
                    if end < len(ops) and ops[end].opname == 'CALL':
                        if (builtin in ('getattr', 'hasattr') and ops[end].arg == 2 and ops[j].opname == 'LOAD_CONST'
                                and type(ops[j].argval) is str and not ops[j].argval.startswith('__')
                                and (builtin == 'hasattr' or ops[j].argval != 'mro')):
                            if builtin == 'hasattr':
                                continue
                            path += (('field', ops[j].argval),)
                            j = end + 1
                        if (builtin == 'type' and ops[end].arg == 1 and end + 2 < len(ops)
                                and ops[end + 1].opname in ('LOAD_DEREF', 'LOAD_FAST', 'LOAD_GLOBAL', 'LOAD_CONST')
                                and ops[end + 2].opname == 'IS_OP'):
                            continue
                if ops[j].opname == 'LOAD_SUPER_ATTR' or (local == '__class__' and j + 1 < len(ops)
                        and ops[j].opname in ('LOAD_FAST', 'LOAD_DEREF') and ops[j + 1].opname == 'LOAD_SUPER_ATTR'):
                    continue  # The actual ancestor selected by super is checked separately.
                called = False
                while j < len(ops):
                    current = ops[j]
                    if current.opname in ('LOAD_ATTR', 'LOAD_METHOD'):
                        if current.argval.startswith('__') or current.argval == 'mro':
                            break
                        method = current.opname == 'LOAD_METHOD' or version_info >= (3, 12) and current.arg & 1
                        if not method:
                            path += (('field', current.argval),)
                            j += 1
                            continue
                        end = _receiver_call_end(ops, j + 1)
                        if end is None:
                            break
                        if (current.argval == 'get' and ops[end].opname == 'CALL' and ops[end].arg == 1
                                and ops[j + 1].opname == 'LOAD_CONST'
                                and type(ops[j + 1].argval) in (str, int)):
                            path += (('key', ops[j + 1].argval),)
                            called = False
                        else:
                            # The value returned by application code is unknown.
                            # If it escapes, its source is this receiver's storage.
                            path += (('result', current.argval),)
                            called = True
                        j = end + 1
                        continue
                    if (current.opname == 'LOAD_CONST' and type(current.argval) in (str, int)
                            and j + 1 < len(ops) and ops[j + 1].opname == 'BINARY_SUBSCR'):
                        path += (('key', current.argval),)
                        j += 2
                        continue
                    if current.opname.startswith('STORE_FAST') or current.opname == 'STORE_DEREF':
                        target = current.argval[0] if type(current.argval) is tuple else current.argval
                        pending.append((body, target, path, j, parents | {role}))
                        break
                    if current.opname == 'GET_ITER' and j + 2 < len(ops) and ops[j + 1].opname == 'FOR_ITER':
                        target = ops[j + 2]
                        if target.opname.startswith('STORE_FAST'):
                            name = target.argval[0] if type(target.argval) is tuple else target.argval
                            pending.append((body, name, path + (('items', None),), j + 2, parents | {role}))
                            break
                    if (current.opname == 'IS_OP' or current.opname.endswith(('_IF_NONE', '_IF_NOT_NONE'))
                            or called and current.opname in ('RETURN_VALUE', 'POP_TOP')):
                        break
                    # getattr(obj, 'method') can be called without binding
                    # its result anywhere else. A consuming operation after
                    # this call can still expose the stored implementation.
                    if path or callable_input:
                        end = _receiver_call_end(ops, j + (current.opname == 'PUSH_NULL'))
                        if end is not None:
                            called = True
                            j = end + 1
                            continue
                    exposed.add(path)
                    break
                else:
                    exposed.add(path)
                if j < len(ops) and ops[j].opname in ('LOAD_ATTR', 'LOAD_METHOD'):
                    exposed.add(path)
    return frozenset(exposed)


@lru_cache(maxsize=2048)
def _receiver_instructions(code):
    # A fitted provider can expose methods from several classes in a single
    # walk. Share their immutable instruction sequences across analyses.
    return tuple(get_instructions(code))


@lru_cache(maxsize=128)
def _reachable_local_start(code, first):
    # A value assigned near the bottom of a loop can be read at its head.
    # Scanning from the end also includes earlier loops reached through
    # multiple backward edges. Forward branches may safely overapproximate.
    ops = _receiver_instructions(code)
    offsets = {op.offset: i for i, op in enumerate(ops)}
    jumps = hasjabs + hasjrel
    for i in range(len(ops) - 1, -1, -1):
        if i < first:
            break
        op = ops[i]
        if op.opcode in jumps and op.argval < ops[first].offset:
            first = offsets[op.argval]
    return first


def _receiver_call_end(ops, start, *, keyword_call=False):
    # At a named method call the callable and its receiver occupy two stack
    # slots. The corresponding call leaves one result; nested argument calls
    # do not consume those slots. Give up at control-flow joins.
    depth = 0
    for index in range(start, len(ops)):
        op = ops[index]
        if op.is_jump_target or 'JUMP' in op.opname or op.opname in ('RETURN_VALUE', 'FOR_ITER', 'STORE_FAST'):
            return None
        depth += stack_effect(op.opcode, op.arg, jump=False)
        if depth < 0:
            return index if depth == -1 and (op.opname in ('CALL', 'CALL_FUNCTION_EX')
                                              or keyword_call and op.opname == 'CALL_KW') else None
    return None


def _native_class_lookup(function):
    return type(function.__builtins__) is dict and all(dict.get(function.__globals__, name,
        dict.get(function.__builtins__, name)) is expected for name, expected in (
            ('getattr', getattr), ('hasattr', hasattr), ('type', type)))


def _class_dispatch(method, owner):
    # Nested scopes share the lexical class cell of the declaring method.
    # Narrow a parent lookup only for a verified direct call on that cell.
    code = method.__code__
    start = None
    if '__class__' in code.co_freevars:
        try:
            start = method.__closure__[code.co_freevars.index('__class__')].cell_contents
        except ValueError:
            pass
    builtin_super = (type(method.__builtins__) is dict and
                     dict.get(method.__globals__, 'super', dict.get(method.__builtins__, 'super')) is super)
    for body in _lexical_method_bodies(code):
        if 'super' in body.co_names:
            yield _direct_super_names(body) if builtin_super and start is owner and '__class__' in body.co_freevars else None


def _stored_function_bindings(function):
    # A function's defaults and closure preserve their actual objects across
    # a clone. Use native storage and ignore empty cells and unrelated keys.
    code = function.__code__
    defaults = function.__defaults__
    if defaults is not None:
        count = tuple.__len__(defaults)
        first = max(0, code.co_argcount - count)
        values = tuple.__getitem__(defaults, slice(count - code.co_argcount, None)) if count > code.co_argcount else defaults
        yield from zip(code.co_varnames[first:code.co_argcount], tuple.__iter__(values))
    if function.__kwdefaults__ is not None:
        names = code.co_varnames[code.co_argcount:code.co_argcount + code.co_kwonlyargcount]
        yield from ((name, part) for name, part in dict.items(function.__kwdefaults__) if type(name) is str and name in names)
    for name, cell in zip(code.co_freevars, function.__closure__ or ()):
        try:
            part = cell.cell_contents
        except ValueError:
            continue
        yield name, part


def _record_callable_inputs(value, raw_inputs, inspected, *, receiver=None):
    # Bind the real stored arguments, including a bound receiver or a partial's
    # prefix. A parameter can expose just one member of that argument's storage.
    visit = id(value) if receiver is None else (id(value), id(receiver))
    if raw_inputs is None or visit in inspected:
        return
    if (receiver is None and type(value) is FunctionType and value.__defaults__ is None
            and value.__closure__ is None and value.__kwdefaults__ is None):
        return
    inspected.add(visit)
    function = value
    leading = () if receiver is None else (receiver,)
    keywords = {}
    wrappers = set()
    while type(function) in (partial, MethodType) and id(function) not in wrappers:
        wrappers.add(id(function))
        if type(function) is MethodType:
            leading = (function.__self__, *leading)
            function = function.__func__
        else:
            leading = (*function.args, *leading)
            for name, part in dict.items(function.keywords):
                if type(name) is str:
                    keywords.setdefault(name, part)  # An outer partial overrides an inner keyword.
                else:
                    raw_inputs[id(part)] = part
            function = function.func
    if type(function) is not FunctionType:
        call = getattr_static(type(function), '__call__', None)
        if type(call) is not FunctionType:
            # A native recipient can use any actual argument in the prefix.
            for part in chain(leading, keywords.values()):
                if id(type(part)) not in _PASSIVE_MEMBER_TYPES:
                    raw_inputs[id(part)] = part
            return
        leading = (function, *leading)
        function = call
    code = function.__code__
    bindings = dict(_stored_function_bindings(function))
    combined = {}
    if leading or keywords:
        names = code.co_varnames
        declared = names[:code.co_argcount + code.co_kwonlyargcount]
        bindings.update(zip(names[:code.co_argcount], leading))
        if code.co_flags & inspect.CO_VARARGS and len(leading) > code.co_argcount:
            rest = leading[code.co_argcount:]
            bindings[names[len(declared)]] = rest
            combined[id(rest)] = rest
        extra = {}
        for name, part in keywords.items():
            if type(name) is str and name in declared[code.co_posonlyargcount:]:
                bindings[name] = part
            else:
                extra[name] = part
        if extra and code.co_flags & inspect.CO_VARKEYWORDS:
            bindings[names[len(declared) + bool(code.co_flags & inspect.CO_VARARGS)]] = extra
            combined[id(extra)] = extra.values()
    if not bindings:
        return
    used = _getter_reads(code)[1]
    native_lookup = _native_class_lookup(function)
    for name, part in bindings.items():
        if name not in used or id(type(part)) in _PASSIVE_MEMBER_TYPES:
            continue
        paths = _receiver_class_paths(code, name, native_lookup=native_lookup,
                                      callable_input=type(part) in (FunctionType, MethodType, partial))
        _record_class_inputs(part, paths, raw_inputs)
    for identity, members in combined.items():
        if identity in raw_inputs:
            # The interpreter creates *args and **kwargs at call time. Their
            # stored members are the objects present in the copy/clone walk.
            del raw_inputs[identity]
            raw_inputs.update((id(member), member) for member in members if id(type(member)) not in _PASSIVE_MEMBER_TYPES)


def _method_implementations(value, *, raw_inputs=None, inspected_calls=None):
    # A Python decorator can retain and invoke an implementation bound to
    # this same receiver. Follow actual closure/default bindings used by the
    # wrapper; __wrapped__ alone is introspection metadata. Yield _MISSING
    # when a binding can forward the receiver to an unknown implementation.
    pending = [(value, None)]
    seen = set()
    while pending:
        method, receiver = pending.pop()
        visit = id(method), id(receiver)
        if visit in seen:
            continue
        seen.add(visit)
        slot = type(method)
        if id(slot) in _PASSIVE_MEMBER_TYPES or id(slot) in _BINDING_LOCKS:
            continue
        if raw_inputs is not None and (slot is FunctionType or slot is MethodType or slot is partial):
            _record_callable_inputs(method, raw_inputs, inspected_calls, receiver=receiver if slot is FunctionType else None)
        if method is not value and id(slot) in _BINDING_CONTAINERS:
            # A wrapper can obtain its implementation from the contents of
            # a used binding, including a nested or self-referential table.
            # Exact native storage has no application indexing/iteration hooks.
            pending.extend((part, None) for part in get_referents(method)
                           if id(type(part)) not in _PASSIVE_MEMBER_TYPES)
        elif method is not value and (slot is BuiltinMethodType or slot is MethodWrapperType):
            owner = method.__self__
            if id(type(owner)) in _BINDING_CONTAINERS:
                pending.append((owner, None))
            else:
                yield _MISSING
        elif slot is MethodType:
            pending.append((method.__func__, method.__self__))
        elif slot is classmethod or slot is staticmethod:
            pending.append((method.__func__, receiver))
        elif slot is property:
            pending.extend((part, receiver) for part in (method.fget, method.fset, method.fdel) if part is not None)
        elif slot is partial:
            pending.extend((part, receiver) for part in (method.func, *method.args, *dict.values(method.keywords)))
        elif slot is FunctionType:
            yield method
            code = method.__code__
            if receiver is not None:
                # A descriptor's binding code can call a function in its own
                # dictionary or slot, handing the outer instance to that function.
                # Looking it up statically preserves descriptor/callback identity.
                fields, opaque = _provider_member_reads(code) if code.co_argcount else ({}, True)
                if opaque or '__dict__' in fields:
                    # Passing on the binding object can select an operation
                    # indirectly. No named field describes that dispatch.
                    yield _MISSING
                external = (dict.get(method.__globals__, name) for name in _binding_globals(code))
                if any(callable(part) or issubclass(type(part), ModuleType) for part in external):
                    # An external operation can choose an ancestor using the
                    # outer instance. Do not traverse the module's state.
                    yield _MISSING
                mro = type.__dict__['__mro__'].__get__(type(receiver))
                for name in fields:
                    part = _stored_field(receiver, name, _MISSING)
                    if part is not _MISSING and id(type(part)) not in _PASSIVE_MEMBER_TYPES:
                        bound = receiver if _mro_field(mro, name) is part else None
                        pending.append((part, bound))
            for name, target in _stored_function_bindings(method):
                if name != '__class__' and name in _getter_reads(code)[1] and id(type(target)) not in _PASSIVE_MEMBER_TYPES:
                    pending.append((target, None))
        else:
            mro = type.__dict__['__mro__'].__get__(slot)
            binding = _mro_field(mro, '__get__')
            call = _mro_field(mro, '__call__')
            if binding is _MISSING and (method is value or call is _MISSING):
                if method is not value:
                    # A custom carrier can supply a parent operation through
                    # indexing, iteration or an application-defined accessor.
                    yield _MISSING
                continue
            dispatch = (binding, call)
            python = [part for part in dispatch if type(part) is FunctionType]
            if python:
                pending.extend((part, method) for part in python)
            else:
                # Native decorators may retain their operating function directly
                # alongside a cache and a separate metadata dictionary. Inspect
                # the native references without consulting __wrapped__ or the cache.
                direct = [part for part in get_referents(method)
                          if any(type(part) is kind for kind in (FunctionType, MethodType, partial))]
                if direct:
                    pending.extend((part, None) for part in direct)
                else:
                    yield _MISSING


@lru_cache(maxsize=128)
def _forwarded_varargs(code):
    # Recognize a complete forwarding expression rooted at a stored binding.
    # Every literal subscript and native mapping lookup is resolved on that
    # exact storage before treating the recipient as known.
    if code.co_argcount or not code.co_flags & inspect.CO_VARARGS:
        return None
    ops = tuple(op for op in _receiver_instructions(code)
                if op.opname not in ('RESUME', 'COPY_FREE_VARS', 'PUSH_NULL', 'PRECALL'))
    args = code.co_varnames[code.co_kwonlyargcount]
    if (len(ops) < 4 or ops[-3].opname != 'LOAD_FAST' or ops[-3].argval != args
            or ops[-2].opname != 'CALL_FUNCTION_EX' or ops[-2].arg or ops[-1].opname != 'RETURN_VALUE'
            or ops[0].opname not in ('LOAD_DEREF', 'LOAD_FAST') or ops[0].argval == args):
        return None
    path = []
    for arg, lookup in zip(ops[1:-3:2], ops[2:-3:2]):
        if (arg.opname != 'LOAD_CONST' or type(arg.argval) not in (int, str)
                or not (lookup.opname == 'BINARY_SUBSCR' or lookup.opname == 'CALL' and lookup.arg == 1)):
            return None
        path.append((arg.argval, lookup.opname == 'CALL'))
    return (ops[0].argval, tuple(path)) if 2 * len(path) + 4 == len(ops) else None


def _varargs_target(function):
    route = _forwarded_varargs(function.__code__)
    if route is None:
        return _MISSING
    name, path = route
    code = function.__code__
    if name in code.co_freevars:
        try:
            target = function.__closure__[code.co_freevars.index(name)].cell_contents
        except ValueError:
            return _MISSING
    elif function.__kwdefaults__ is not None:
        target = dict.get(function.__kwdefaults__, name, _MISSING)
    else:
        return _MISSING
    for key, called in path:
        if called:
            if (type(target) is not BuiltinMethodType or target.__name__ != 'get'
                    or type(target.__self__) is not dict):
                return _MISSING
            target = target.__self__
        if type(target) is dict and all(type(stored) in (str, int) for stored in target):
            target = dict.get(target, key, _MISSING)
        elif type(target) in (list, tuple) and type(key) is int and -len(target) <= key < len(target):
            target = target[key]
        else:
            return _MISSING
    return target if type(target) is FunctionType else _MISSING


@lru_cache(maxsize=128)
def _descriptor_forward_field(code):
    if code.co_argcount < 2:
        return None
    ops = tuple(op for op in _receiver_instructions(code) if op.opname not in ('RESUME', 'COPY_FREE_VARS', 'PRECALL'))
    if (len(ops) == 5 and ops[0].opname == 'LOAD_FAST' and ops[0].argval == code.co_varnames[0]
            and ops[1].opname in ('LOAD_ATTR', 'LOAD_METHOD') and ops[2].opname == 'LOAD_FAST'
            and ops[2].argval == code.co_varnames[1] and ops[3].opname == 'CALL' and ops[3].arg == 1
            and ops[4].opname == 'RETURN_VALUE'):
        return ops[1].argval
    return None


@lru_cache(maxsize=1)
def _cache_function_markers():
    # Cache entries can themselves be functions. A native cache created on
    # this runtime identifies its internal sentinel and bookkeeping types;
    # inspect those physical neighbors independently of __wrapped__ metadata.
    cache = lru_cache(2)(_returns_self)
    cache(None)
    refs = get_referents(cache)
    for index, part in enumerate(refs):
        if part is _returns_self and index + 3 < len(refs):
            marker, entry, info = refs[index + 1:index + 4]
            if type(marker) is object and type(entry) is type and type(info) is type:
                return marker, entry, info
    return ()


def _cached_function(refs):
    markers = _cache_function_markers()
    if not markers:
        return _MISSING
    matches = [refs[i - 1] for i in range(2, len(refs) - 2) if type(refs[i - 2]) is dict
               and refs[i] is markers[0] and refs[i + 1] is markers[1] and refs[i + 2] is markers[2]]
    return matches[0] if len(matches) == 1 else _MISSING


def _bound_receiver_parameters(value, method):
    # Only the entry point receives this provider. A returned function can
    # take a rows argument, even if it was retained by a property or wrapper.
    kind, code = type(value), method.__code__
    if kind is staticmethod:
        return ()
    if kind is FunctionType:
        target = _varargs_target(value)
        bound = method is (value if target is _MISSING else target)
    elif kind is classmethod:
        bound = method is value.__func__
    elif kind is property:
        bound = any(method is part for part in (value.fget, value.fset, value.fdel))
    else:
        mro = type.__dict__['__mro__'].__get__(kind)
        binding = _mro_field(mro, '__get__')
        field = None
        if (kind is cached_property and type(binding) is FunctionType and binding.__globals__ is vars(modules['functools'])
                and binding.__code__.co_qualname == 'cached_property.__get__'):
            field = 'func'
        elif type(binding) is FunctionType and getattr_static(kind, '__getattribute__') is object.__getattribute__:
            field = _descriptor_forward_field(binding.__code__)
        target = _stored_field(value, field, _MISSING) if field is not None else _MISSING
        if type(target) is FunctionType and _mro_field(mro, field) is not target:
            bound = method is target
        elif binding is method:
            return code.co_varnames[1:min(3, code.co_argcount)]
        else:
            refs = get_referents(value) if binding is not _MISSING and type(binding) is not FunctionType else ()
            target = _cached_function(refs) if kind is type(_binding_globals) else _MISSING
            bound = method is target if target is not _MISSING else any(method is part for part in refs)
    if bound and code.co_argcount:
        return code.co_varnames[:1]
    if bound and code.co_flags & inspect.CO_VARARGS:
        return code.co_varnames[code.co_kwonlyargcount:code.co_kwonlyargcount + 1]
    return ()


def _supplied_class_members(mro, inspected_classes, paths, raw_inputs, inspected_calls, *, state=None, other=(),
                            is_meta=False, factory=False):
    seen = set()
    via_super = set()
    open_parent = False
    exposes_class = False
    for owner in mro:
        if owner is object or owner is type:
            break
        namespace = type.__dict__['__dict__'].__get__(owner)
        delegated = set()
        exposed_parent = False
        for name, value in namespace.items():
            if type(name) is not str or name in seen and name not in via_super and not open_parent:
                continue
            reached_parent = open_parent or name in via_super
            via_super.discard(name)
            seen.add(name)
            slot = type(value)
            if id(slot) in _PASSIVE_MEMBER_TYPES:
                continue
            special = name.startswith('__') and name.endswith('__')
            if special:
                if not factory and name in ('__new__', '__init__', '__init_subclass__', '__class_getitem__'):
                    continue
                if not callable(value) and _mro_field(type.__dict__['__mro__'].__get__(slot), '__get__') is _MISSING:
                    continue  # Type metadata has no dispatched operation.
            if not reached_parent:
                if state is not None and not special and name in state and not _data_descriptor(value):
                    continue  # Explicit lookup uses the instance field; implicit slots still use the type.
                if other:
                    opposite = _mro_field(other, name)
                    if opposite is not _MISSING and (
                            is_meta and not special and not _data_descriptor(value)
                            or not is_meta and _data_descriptor(opposite)):
                        continue
            for method in _method_implementations(value, raw_inputs=raw_inputs, inspected_calls=inspected_calls):
                if method is _MISSING:
                    exposed_parent = True
                    continue
                code = method.__code__
                if ('__class__' in code.co_freevars and (captured_paths := _receiver_class_paths(
                        code, '__class__', native_lookup=_native_class_lookup(method)))):
                    try:
                        captured = method.__closure__[code.co_freevars.index('__class__')].cell_contents
                    except ValueError:
                        captured = None
                    if issubclass(type(captured), type):
                        yield from _exposed_class_members(captured, inspected_classes)
                        if raw_inputs is not None:
                            _record_class_inputs(captured, captured_paths, raw_inputs)
                method_paths = set()
                for receiver in _bound_receiver_parameters(value, method):
                    method_paths.update(_receiver_class_paths(code, receiver, native_lookup=_native_class_lookup(method)))
                paths.update(method_paths)
                if () in method_paths:
                    exposes_class = True
                    # A retained function can be returned for use with the
                    # data rather than called with the provider. Its ordinary
                    # arguments do not bypass the provider's own override.
                    if method is value and any(callable(part) or issubclass(type(part), ModuleType) for part in
                                               (dict.get(method.__globals__, name) for name in _binding_globals(code))):
                        exposed_parent = True
                for names in _class_dispatch(method, owner):
                    if names is None:
                        exposed_parent = True
                        exposes_class = True
                    else:
                        delegated.update(names)
            yield value
        if exposed_parent:
            # An opaque consumer or an explicit start class may select
            # a method below an intermediate override.
            open_parent = True
        via_super.update(delegated)
    if exposes_class:
        yield from _exposed_class_members(mro[0], inspected_classes)


def _consumer_class_paths(function, keyword):
    if type(function) is MethodType:
        function = function.__func__
    elif type(function) is not FunctionType:
        function = getattr_static(type(function), '__call__', _MISSING)
    if type(function) is not FunctionType:
        return ((),)
    code = function.__code__
    if keyword not in code.co_varnames[code.co_posonlyargcount:code.co_argcount + code.co_kwonlyargcount]:
        return ((),)
    return _receiver_class_paths(code, keyword, native_lookup=_native_class_lookup(function))


def _supplied_argument_searches(argument, *, future=False, class_paths=((),)):
    if future:
        _check_declared_copies((argument,))
    raw = {}
    _record_class_inputs(argument, class_paths, raw)
    yield from _fit_objects_in_storage([argument], True, future=future, capabilities=True,
                                       class_exposed=id(argument) in raw, selected_scopes=raw)


def _check_application_search(search, inputs, ancestors, *, exposed=False):
    # This selected application operation can fit a retained search, but
    # its arguments or changes before fit have no independent certificate.
    # Preserve the existing diagnosis for a writer in the current rows.
    for _ in _configured_roots(search, (), True, ancestors, exposed=exposed):
        pass
    if id(search) not in ancestors and (checks := _BENCHMARK_CHECKS.get()) is not None:
        checks.uncertain(search, inputs)


def _transformer_search_roots(item, layers, ancestors, *, future, trusted_path=True, exposed=False,
                              forward_path=(), fitted_only=False):
    stock = _native_transformer_type(type(item))
    raw_keywords = exposed or _MODEL_OBSERVER.get() or not stock or any(
        callable(value) for value in _field_choices(item, 'feature_names_out', layers)[0])
    native = not raw_keywords and _native_transform_dispatch(item)
    # The fit-time check needs both configured functions. Qualify pipeline
    # methods only when a dormant inverse argument could contain a writer.
    responses = _MODEL_RESPONSES.get()
    forward_only = forward_path or (fitted_only and responses and all(group in _PREPROCESSING for group in responses))
    inverse_only = (fitted_only and native and _MODEL_RESPONSES.get() == (('inverse_transform',),)
                    and not _has_model_callbacks(item))
    skip_inverse = (forward_only and native and not _has_model_callbacks(item)
                    and (any(value is not None for value in _field_choices(item, 'inv_kw_args', layers)[0])
                         or any(_callable_factory(value) is not None
                                for value in _field_choices(item, 'inverse_func', layers)[0]))
                    and (fitted_only or all(value is False for value in _field_choices(item, 'check_inverse', layers)[0])
                         or any(all(value is None for value in _field_choices(item, field, layers)[0])
                                for field in ('func', 'inverse_func')))
                    and all(_native_forward_parent(parent) for parent in forward_path))
    # Application subclasses also get the ordinary estimator traversal for
    # their own constructor fields and methods. Their code can read either
    # keyword mapping regardless of the function configured on the base.
    for name in (_parameters(type(item), item) if stock else ('kw_args', 'inv_kw_args', 'func', 'inverse_func')):
        if inverse_only and name in ('func', 'kw_args'):
            continue
        if skip_inverse and name in ('inverse_func', 'inv_kw_args'):
            continue
        values, start = _field_choices(item, name, layers)
        routed = _descendant_layers(name, layers[start:])
        consumer = {'kw_args': 'func', 'inv_kw_args': 'inverse_func'}.get(name)
        for value in values:
            if name in ('func', 'inverse_func') and (factory := _callable_factory(value)) is not None:
                if any(routed):
                    raise ValueError(_UNKNOWN_NESTED)
                for child in _fit_objects_in_storage(_factory_operations(factory), True,
                                                     future=False, accessor_owner=factory):
                    yield from _configured_roots(child, (), True, ancestors, trusted_path=trusted_path)
                if value is factory:
                    continue
            if _estimator_protocol(value):
                yield from _configured_roots(value, routed, True, ancestors, trusted_path=trusted_path, exposed=True)
                continue
            if any(routed):
                raise ValueError(_UNKNOWN_NESTED)
            kind = type(value)
            stored = _stored_parameter_items(value) if consumer else None
            items = dict.items(value) if consumer and issubclass(kind, dict) else stored
            if items is not None:
                functions = _field_choices(item, consumer, layers)[0]
                # sklearn truth-tests the mapping before expanding it. Admit the
                # unused shortcut only when those lookups cannot run user code.
                entries = [(_step_name(key), argument) for key, argument in items]
                passive = (stored is not None and issubclass(kind, dict) and getattr_static(kind, '__len__') is dict.__len__
                           and getattr_static(kind, '__bool__', _MISSING) is _MISSING
                           and all(key is not _MISSING for key, _ in entries))
                if native and passive and all(_transform_ignores_keywords(fn) for fn in functions):
                    continue
                if not passive:
                    entries.append((None, value))
                    methods = [_mro_field(type.__dict__['__mro__'].__get__(kind), hook)
                               for hook in ('__bool__', '__len__', 'keys', '__iter__', '__getitem__')]
                    for child in _fit_objects_in_storage(methods, True, future=False, accessor_owner=value):
                        yield from _configured_roots(child, (), True, ancestors, trusted_path=trusted_path)
            else:
                entries = ((None, value),)
            for keyword, argument in entries:
                try:
                    # A consumer that receives the transformer can use the
                    # provider independently of the configured transform function.
                    roots = (_supplied_argument_searches(argument, future=future, class_paths=(
                                ((),) if raw_keywords else
                                (path for fn in functions for path in _consumer_class_paths(fn, keyword))))
                             if keyword is not None else
                             _stored_fit_objects((argument,), True, check_future_copy=future))
                    for child in roots:
                        yield from _configured_roots(child, (), True, ancestors, trusted_path=trusted_path)
                except ValueError as exc:
                    if keyword is None or str(exc) not in (_MUTATION_ERROR, _UNKNOWN_NESTED):
                        raise
                    key = '<custom key>' if keyword is _MISSING else repr(keyword)
                    raise ValueError(f'FunctionTransformer.{name}[{key}] could be used by its consumer. '
                                     + str(exc)) from exc


def _named_auxiliary_objects(sequences, field, searches_only, future):
    # _steps handles the named member. An overridden row or table can also
    # retain an alternate member in its instance storage, and ColumnTransformer
    # calls the selector in the third position.
    other = []
    for sequence in sequences:
        for row in _named_row_storage(sequence, other):
            fields = _named_row_storage(row, other)
            if field == 'transformers' and len(fields) == 3 and callable(fields[2]):
                yield from _stored_fit_objects((fields[2],), searches_only,
                                               check_future_copy=future and searches_only)
    if other:
        yield from _stored_fit_objects(other, searches_only, check_future_copy=future and searches_only)


def _named_row_storage(value, other=None):
    # A list or tuple subclass can customize iteration while retaining the
    # actual table or row in native slots. Read those slots without dispatch.
    kind = type(value)
    if kind is list or kind is tuple:
        return value
    for base in (list, tuple):
        if issubclass(kind, base):
            if other is not None and any(getattr_static(kind, name) is not getattr_static(base, name)
                                         for name in ('__iter__', '__len__', '__getitem__')):
                # An override may read rows from a subclass's own storage.
                other.extend(child for _, child in _public_stored_fields(value, fitted_only=False))
            return base.__getitem__(value, slice(None))
    stored = _stored_sequence(value)
    if other is not None and type(stored) is tuple and not stored and stored is not value:
        other.append(value)
    return stored


def _declared_copy_leaves(values):
    # sklearn.clone recurses through these exact containers and retains dict keys.
    pending = list(values)
    seen = set()
    while pending:
        item = pending.pop()
        if id(item) in seen:
            continue
        seen.add(id(item))
        kind = type(item)
        if kind is list or kind is tuple or kind is set or kind is frozenset:
            pending.extend(item)
        elif kind is dict:
            yield from ((key, False) for key in item)
            pending.extend(item.values())
        else:
            yield item, True


def _declared_replacement_members(value):
    _check_declared_copies((value,))
    for item, cloned in _declared_copy_leaves((value,)):
        if _estimator_protocol(item):
            yield item, ()
        else:
            for child in _fit_objects_in_storage([item], True, future=cloned, exposed_transformers=True):
                yield child, ()


def _configured_declared_children(item, layers, check_writes, ancestors, response_calls):
    # A constructor override can preserve sklearn's parameter routing. Apply
    # whole-field replacements before inspecting a container, and pass named
    # settings to the member that receives them in the future native fit.
    kind = type(item)
    fields = _constructor_fields(kind, item)
    base = _fitted_base(kind)
    composition = getattr(modules.get('sklearn.utils.metaestimators'), '_BaseComposition', None)
    named = None
    if base is not None and composition is not None and issubclass(base, composition):
        named = next((name for name in ('steps', 'transformers', 'transformer_list', 'estimators')
                      if name in _parameters(base)), None)
    router = base if named is not None else BaseEstimator
    operations = ('get_params', 'set_params', '_get_param_names', '__getattribute__', '__setattr__', '__getattr__')
    if named is not None:
        operations += _NAMED_ROUTING
    if ((named is not None and named not in fields)
            or any(not _same_param_method(getattr_static(item, name, _MISSING), getattr_static(router, name, _MISSING))
                   for name in operations)
            or any(slot is not _MISSING and type(slot) is not MemberDescriptorType
                   for slot in (getattr_static(kind, name, _MISSING) for name in fields))):
        if check_writes:
            raise ValueError(_UNKNOWN_NESTED)
        for child in _declared_fit_objects(item, layers):
            yield child, ()
        return
    if issubclass(kind, _ESTIMATOR_PAYLOADS):
        # Updating a native constructor attribute need not remove aliases in
        # the collection payload that the configured fit can still consult.
        for child in _declared_fit_objects(item, searches_only=check_writes, future=True, ancestors=ancestors,
                                           response_calls=response_calls):
            yield child, ()
    if check_writes:
        for child in _provider_transformer_searches(item, layers, ancestors, response_calls):
            yield child, ()
    for name in fields:
        if name == named:
            sequences, _ = _field_choices(item, name, layers)
            if check_writes and any(type(seq) not in (list, tuple) or any(
                    type(row) not in (list, tuple) or len(row) != (3 if name == 'transformers' else 2)
                    or type(row[0]) not in (str, np.str_)
                    or not (issubclass(type(row[1]), BaseEstimator) or type(row[1]) in (str, type(None)))
                    for row in seq) for seq in sequences):
                raise ValueError(_UNKNOWN_NESTED)
            for child, routed, final in _bound_named_children(item, name, layers):
                yield child, routed
            for child in _named_auxiliary_objects(sequences, name, check_writes, True):
                yield child, ()
            continue
        values, start = _field_choices(item, name, layers)
        routed = _descendant_layers(name, layers[start:])
        for value in values:
            if _estimator_protocol(value):
                yield value, routed
            elif check_writes and any(routed):
                raise ValueError(_UNKNOWN_NESTED)
            elif check_writes and name in layers[start]:
                yield from _declared_replacement_members(value)
            else:
                for child in _stored_fit_objects((value,), check_writes, check_future_copy=check_writes,
                                                  exposed_transformers=check_writes):
                    yield child, ()


def _routes_response(item, router, method='transform'):
    # Check response routing separately from fit and column selection.
    # A subclass can add unrelated attributes and retain both methods.
    kind = type(item)
    if kind is router:
        return True
    if type(kind) not in (type, ABCMeta) or not issubclass(kind, router):
        return False
    module = modules[router.__module__]
    return all(_native_step_method(item, name, router.__name__, module)
               for name in (method, 'get_metadata_routing'))


def _child_responses(parent, field, final, layers=()):
    if field == 'steps' and final is not None and (
            _routes_response(parent, Pipeline) or _routes_response(parent, Pipeline, 'score')):
        return _MODEL_RESPONSES.get() if final else _PREPROCESSING
    if ((field in ('transformers', 'remainder') and _routes_response(parent, ColumnTransformer))
            or (field == 'transformer_list' and _routes_response(parent, FeatureUnion))):
        return _PREPROCESSING
    voting = modules.get('sklearn.ensemble._voting')
    if (voting is not None and field in ('estimators', 'estimators_')
            and type(parent) is vars(voting).get('VotingClassifier')):
        modes, _ = _field_choices(parent, 'voting', layers)
        names = {'soft': ('predict_proba',), 'hard': ('predict',)}
        if all(type(mode) is str and mode in names for mode in modes):
            return tuple(dict.fromkeys(names[mode] for mode in modes))
    if (field in ('estimator', 'estimator_') and
            type(parent) is getattr(modules.get('sklearn.model_selection'), 'FixedThresholdClassifier', _MISSING)):
        methods, _ = _field_choices(parent, 'response_method', layers)
        if all(type(method) is str and method in ('auto', 'predict_proba', 'decision_function') for method in methods):
            responses = []
            for choices in _MODEL_RESPONSES.get():
                if choices in (('predict',), ('score',)):
                    responses.extend(('predict_proba', 'decision_function') if method == 'auto'
                                     else (method,) for method in methods)
                else:
                    responses.append(choices)
            return tuple(dict.fromkeys(responses))
    # A meta-estimator can choose its own member response. Soft voting, for
    # example, uses predict_proba even when its caller requests predict.
    return _DELEGATED_RESPONSES


def _calibration_responses(calibrated, module):
    # Newer calibrators request probabilities first. Older fitted predictors
    # pass an ordered pair of method names directly to _get_response_values.
    response = getattr_static(calibrated, 'predict_proba', None)
    if (type(response) is FunctionType and response.__globals__ is vars(module)
            and response.__code__.co_qualname == '_CalibratedClassifier.predict_proba'):
        if '_get_calibration_logits' in response.__code__.co_names:
            helper = vars(module).get('_get_calibration_logits')
            methods = vars(module).get('_CLASSIFIER_RESPONSE_METHODS')
            if (type(helper) is FunctionType and helper.__globals__ is vars(module)
                    and '_CLASSIFIER_RESPONSE_METHODS' in helper.__code__.co_names
                    and type(methods) is tuple and len(methods) == 2 and all(type(m) is str for m in methods)
                    and set(methods) == {'decision_function', 'predict_proba'}):
                return (methods,)
        elif '_get_response_values' in response.__code__.co_names:
            methods = tuple(c for c in response.__code__.co_consts
                            if type(c) is str and c in ('decision_function', 'predict_proba'))
            if methods == ('decision_function', 'predict_proba'):
                return (methods,)
    return (('decision_function',), ('predict_proba',))


def _fitted_forest_response(model):
    module = modules.get('sklearn.ensemble._forest')
    kind = type(model)
    if (module is None or not issubclass(kind, vars(module)['BaseForest']) or _MODEL_OBSERVER.get()
            or not _inherits_stock_methods(kind, _fitted_base(kind))):
        return None
    if issubclass(kind, vars(module)['ForestClassifier']):
        owner, mixin, response = 'ForestClassifier', 'ClassifierMixin', 'predict_proba'
        supported = ('score', 'predict', 'predict_proba', 'predict_log_proba')
    elif issubclass(kind, vars(module)['ForestRegressor']):
        owner, mixin, response = 'ForestRegressor', 'RegressorMixin', 'predict'
        supported = ('score', 'predict')
    else:
        return None
    # Follow the first available response in each scorer's preference order.
    # A classifier averages tree probabilities even for its label prediction.
    selected = {next((name for name in alternatives if getattr_static(model, name, _MISSING) is not _MISSING), None)
                for alternatives in _MODEL_RESPONSES.get()}
    selected.discard(None)
    if (not selected or not selected.issubset(supported)
            or type(_stored_field(model, 'estimators_')) not in (list, tuple)
            or any(type(name) is not str or getattr_static(kind, name, _MISSING) is not _MISSING
                   for name in vars(model))):
        return None
    if 'score' in selected:
        if not _native_step_method(model, 'score', mixin, modules['sklearn.base']):
            return None
        selected.remove('score')
        selected.add('predict')
    if (all(_native_step_method(model, name, owner, module) for name in selected | {response})
            and _native_step_method(model, '_validate_X_predict', 'BaseForest', module)):
        return response
    return None


def _boosting_children(model, stock, ancestors):
    # _raw_predict_init validates with the first fitted tree, then calls
    # the fitted initializer. predict_stages evaluates the remaining stage
    # contributions in C without calling the individual trees' predict.
    module = modules['sklearn.ensemble._gb']
    trees = _stored_field(model, 'estimators_')
    if type(trees) is np.ndarray and trees.ndim == 2 and trees.size:
        yield trees[0, 0], (('_validate_X_predict',),)
    initializer = _stored_field(model, 'init_')
    # The fitted initializer is consumed directly. Only the native "zero"
    # sentinel has neither application equality nor a predictor.
    if initializer is not None and type(initializer) is not str:
        classifier = stock is vars(module)['GradientBoostingClassifier']
        tags = getattr_static(model, '__sklearn_tags__', None)
        if (getattr_static(type(model), '__getattribute__') is object.__getattribute__
                and type(tags) is FunctionType and tags is getattr_static(stock, '__sklearn_tags__')
                and (tags.__globals__ is vars(modules['sklearn.base']) or tags.__globals__ is vars(module))):
            response = (('predict_proba',),) if classifier else (('predict',),)
        else:
            # An application tag can change is_classifier(self).
            response = (('predict_proba',), ('predict',))
        equality = getattr_static(type(initializer), '__eq__')
        if equality is not object.__eq__:
            # The comparison with "zero" uses the class slot, even if
            # instance.__eq__ is shadowed. Its result is truth-tested.
            for search in _fit_objects_in_storage([equality], True, future=False, accessor_owner=initializer,
                                                  capabilities=True, exposed_transformers=True):
                _check_application_search(search, (initializer, equality), ancestors)
        yield initializer, response


def _imputation_children(model, module):
    # Native transform applies the initial imputation before testing n_iter_.
    # Both posterior sampling and deterministic imputation use predict; only
    # posterior sampling requests the standard deviation.
    responses = (('transform',),)
    keep = _stored_field(model, 'keep_empty_features')
    implementation = getattr_static(vars(module)['IterativeImputer'], '_initial_imputation')
    if not (type(keep) in (bool, np.bool_) and keep) and type(implementation) is FunctionType:
        # Earlier sklearn versions also read the initial imputer's strategy
        # when dropping empty features.
        paths = _provider_member_reads(implementation.__code__, indexed=True)[2]
        if ((), 'get_params') in paths.get('initial_imputer_', ()):
            responses += (('get_params',),)
    yield _stored_field(model, 'initial_imputer_'), responses
    if _stored_field(model, 'add_indicator') is not False:
        yield _stored_field(model, 'indicator_'), (('transform',),)
    observer = _MODEL_OBSERVER.get()
    if observer:
        yield _stored_field(model, 'estimator'), _DELEGATED_RESPONSES
    iterations = _stored_field(model, 'n_iter_')
    if not observer and type(iterations) in (int, np.intp) and iterations == 0:
        return
    sequence = _stored_field(model, 'imputation_sequence_', ())
    rows = _stored_sequence(sequence)
    if type(rows) is tuple and not rows and rows is not sequence:
        raise ValueError(_UNKNOWN_NESTED)
    record = vars(module).get('_ImputerTriplet')
    for row in rows:
        if type(row) is record:
            child = tuple.__getitem__(row, 2)
        else:
            # A retained ordinary record can use a dictionary or native slots.
            # A computed field or iterator may instead select a different model.
            kind = type(row)
            if getattr_static(kind, '__getattribute__') is not object.__getattribute__:
                raise ValueError(_UNKNOWN_NESTED)
            for name in ('feat_idx', 'neighbor_feat_idx', 'estimator'):
                value = _stored_field(row, name, _MISSING)
                if (value is _MISSING or value is getattr_static(kind, name, _MISSING)
                        and getattr_static(type(value), '__get__', None) is not None):
                    raise ValueError(_UNKNOWN_NESTED)
            child = _stored_field(row, 'estimator')
        yield child, (('predict',),)


def _fitted_response_receiver(item, responses):
    # A parent may call predict or transform on an existing object with no
    # constructor, fitting or cloning protocol. Inspect the selected operation
    # without executing application lookup or exploring ordinary stored data.
    kind = type(item)
    if issubclass(kind, BaseEstimator):
        return True
    if id(kind) in _GRID_ATOMS:
        return False
    return (any(getattr_static(item, name, _MISSING) is not _MISSING
                for alternatives in responses for name in alternatives if name not in ('fit', 'fit_transform'))
            or type(getattr_static(kind, '__getattribute__', None)) is FunctionType
            or getattr_static(kind, '__getattr__', _MISSING) is not _MISSING)


def _response_routing():
    # Read sklearn's active native configuration without invoking a public
    # getter, which can be replaced independently of the pipeline's dispatch.
    module = modules.get('sklearn._config')
    if type(module) is not ModuleType:
        return None
    state = vars(module)
    local = state.get('_threadlocal')
    if type(local) is not vars(modules['threading']).get('local'):
        return None
    current = vars(local)
    if not all(type(key) is str for key in current):
        return None
    config = current.get('global_config', state.get('_global_config'))
    if type(config) is dict and all(type(key) is str for key in config):
        return config.get('enable_metadata_routing')


def _response_router(child, method):
    # Only a pipeline has a final estimator. Each branch of a feature
    # union receives transform metadata regardless of its position.
    if _routes_response(child, Pipeline, method):
        return Pipeline
    if method == 'transform':
        for kind in (FeatureUnion, ColumnTransformer):
            if _routes_response(child, kind):
                return kind


def _requested_score_names(choices):
    # Both single and multimetric scorers accept passive string names,
    # including numpy.str_. Keep request flags distinct from aliases.
    for key, alias in dict.items(choices):
        if alias is not True and not issubclass(type(alias), str):
            continue
        name = _step_name(key)
        if name is _MISSING:
            continue
        source = name if alias is True else _step_name(alias)
        if source is not _MISSING and (alias is True or source.isidentifier()):
            yield name, source


def _score_aliases(child, nonnull, method='score', ancestors=()):
    # Native requests omit None and rename each requested input for its
    # destination. Read the stored request without calling an application router.
    if nonnull and (router := _response_router(child, method)) is not None:
        if id(child) in ancestors or not _native_step_method(
                child, 'get_metadata_routing', router.__name__, modules[router.__module__]):
            return ()
        # A search routes through its live composition template. Keep the
        # original names requested anywhere on that path until the fitted
        # winner routes them to its own steps.
        if router is ColumnTransformer:
            rows = list(_steps(_stored_field(child, 'transformers'), 3))
            rows.append(('remainder', _stored_field(child, 'remainder'), True))
        else:
            field = 'steps' if router is Pipeline else 'transformer_list'
            rows = list(_steps(_stored_field(child, field)))
        requested = set()
        for index, (_, step, _) in enumerate(rows):
            callee = method if index == len(rows) - 1 else 'transform'
            routes = _score_aliases(step, nonnull, callee, (*ancestors, id(child)))
            requested.update(source for _, source in routes)
        return tuple((key, key) for key in nonnull if key in requested)
    module = modules.get('sklearn.utils._metadata_requests')
    if not nonnull or module is None or not _native_step_method(child, 'get_metadata_routing', '_MetadataRequester', module):
        return ()
    stored = _stored_field(child, '_metadata_request', _MISSING)
    if stored is _MISSING:
        # Without an instance request sklearn overlays class declarations
        # in reverse MRO order. The marker survives Python name mangling.
        # Signature-derived entries are unset and cannot forward a value.
        aliases = {}
        marker = '__metadata_request__' + method
        for base in reversed(type.__dict__['__mro__'].__get__(type(child))):
            for name, mapping in type.__dict__['__dict__'].__get__(base).items():
                if type(name) is str and marker in name and issubclass(type(mapping), dict):
                    for key, alias in dict.items(mapping):
                        name = _step_name(key)
                        if name is not _MISSING:
                            aliases[name] = alias
    else:
        aliases = _stored_field(_stored_field(stored, method), '_requests')
        if type(aliases) is not dict:
            return ()
    return tuple((key, source) for key, source in _requested_score_names(aliases) if source in nonnull)


def _pipeline_score_call(child, evidence, method='score'):
    # Pipeline.score always supplies y. Only the final consumer translates
    # a metadata alias, so keep source names through nested pipelines.
    positional = 2 if method == 'score' else 1
    if len(evidence) < 4:
        return (positional, ())
    nonnull, routing = evidence[2:4]
    if routing is True and (_response_router(child, method) is not None or _native_search_type(child)):
        return (positional, *evidence[1:])
    if routing is True:
        routes = _score_aliases(child, nonnull, method)
    elif method == 'score' and routing is False and 'sample_weight' in nonnull:
        routes = (('sample_weight', 'sample_weight'),)
    else:
        routes = ()
    keys = tuple(key for key, _ in routes)
    call = (positional, keys, keys, routing)
    if routes and len(evidence) == 5:
        supplied = evidence[4].arguments
        values = {key: supplied[source] for key, source in routes if source in supplied}
        if values:
            return (*call, _RoutedScore(values))
    return call


def _native_fitted_caller(model, stock):
    if _MODEL_OBSERVER.get():
        return False
    if not _inherits_stock_methods(type(model), stock):
        # Fitted and unfitted compositions use the same metadata routing.
        # The loop below also verifies each requested response method.
        if (stock not in (Pipeline, ColumnTransformer, FeatureUnion)
                or not _native_step_method(model, 'get_metadata_routing', stock.__name__, modules[stock.__module__])):
            return False
    mro = type.__dict__['__mro__'].__get__(type(model))
    for group in _MODEL_RESPONSES.get():
        for name in group:
            owner = next((base for base in mro if name in vars(base)), None)
            if owner is None:
                continue
            module = modules.get(owner.__module__)
            if (module is None or not owner.__module__.startswith('sklearn.')
                    or not _native_step_method(model, name, owner.__name__, module)):
                return False
            break
    return True


def _check_fitted_responses(model, ancestors, layers=(), *, response_calls=None):
    # A FrozenEstimator delegates scoring to the existing fitted object.
    # A native search response uses its winner and a native composition uses
    # its fitted steps. A recipient of the object can also read its template.
    if id(model) in ancestors or not _fitted_response_receiver(model, _MODEL_RESPONSES.get()):
        return
    kind = type(model)
    iterative = modules.get('sklearn.impute._iterative')
    imputation = iterative is not None and issubclass(kind, vars(iterative)['IterativeImputer'])
    custom_imputation = imputation and (
        getattr_static(kind, '__getattribute__') is not object.__getattribute__
        or not all(_native_step_method(model, name, 'IterativeImputer', iterative)
                   for name in ('transform', '_initial_imputation', '_impute_one_feature')))
    if not _MODEL_OBSERVER.get() and (custom_imputation or _estimator_exposes_model(model, fitted_only=True)):
        token = _MODEL_OBSERVER.set(True)
        try:
            _check_fitted_responses(model, ancestors, layers, response_calls=response_calls)
        finally:
            _MODEL_OBSERVER.reset(token)
        return
    ancestors = (*ancestors, id(model))
    stock = _fitted_base(kind)
    if _BENCHMARK_CHECKS.get() is not None and _estimator_protocol(model):
        # Native predict can call check_is_fitted before delegating to a
        # winner. Inspect its live tag source independently of that winner.
        _check_delegated_metadata([(model, '__sklearn_tags__'), (model, '__sklearn_is_fitted__')])
    target_regressor = stock is getattr(modules.get('sklearn.compose'), 'TransformedTargetRegressor', _MISSING)
    forest = getattr(modules.get('sklearn.ensemble._forest'), 'BaseForest', ())
    boosting = modules.get('sklearn.ensemble._gb')
    booster = boosting is not None and stock in (vars(boosting)['GradientBoostingClassifier'],
                                                 vars(boosting)['GradientBoostingRegressor'])
    calibration = stock is getattr(modules.get('sklearn.calibration'), 'CalibratedClassifierCV', _MISSING)
    threshold = stock is getattr(modules.get('sklearn.model_selection'), 'FixedThresholdClassifier', _MISSING)
    delegates = []
    fitted_calls = {}
    generic = ((not imputation or custom_imputation) and not (target_regressor or booster or calibration or threshold)
               and not issubclass(kind, (FrozenEstimator, BaseSearchCV, Pipeline, ColumnTransformer, FeatureUnion))
               and not issubclass(kind, forest))
    inspected_transformers = {}
    for transformer in _provider_transformers(model, layers, fitted_only=True,
                                              fitted_delegates=delegates if generic else None,
                                              fitted_calls=fitted_calls if generic else None, response_calls=response_calls,
                                              ancestors=ancestors):
        if id(transformer) in inspected_transformers:
            continue
        inspected_transformers[id(transformer)] = transformer
        # A provider can receive the entire fitted transformer, including its
        # raw mapping, method defaults and other retained objects.
        try:
            for search in _supplied_argument_searches(transformer):
                _check_application_search(search, (transformer,), ancestors)
        except ValueError as exc:
            if str(exc) not in (_MUTATION_ERROR, _UNKNOWN_NESTED):
                raise
            # Identify the particular argument when it explains the refusal.
            for _ in _transformer_search_roots(transformer, (), ancestors, future=False, exposed=True):
                pass
            raise
    if _has_transformer_keywords(model):
        if _native_transformer_type(kind):
            # A fitted native pipeline can forward rows to an application
            # function through its transform or inverse_transform step.
            methods = {next((name for name in alternatives if getattr_static(model, name, _MISSING) is not _MISSING),
                            None) for alternatives in _MODEL_RESPONSES.get()}
            for name in methods.intersection(('transform', 'inverse_transform')):
                _check_scoring_transformer(model, name, ancestors)
        for _ in _transformer_search_roots(model, (), ancestors, future=False, fitted_only=True):
            pass
    if issubclass(kind, FrozenEstimator):
        for predictor in _field_choices(model, 'estimator', layers)[0]:
            _check_fitted_responses(predictor, ancestors, response_calls=response_calls)
        return
    if issubclass(kind, BaseSearchCV):
        responses = set(_MODEL_RESPONSES.get())
        observer = _MODEL_OBSERVER.get()
        native_caller = _native_fitted_caller(model, stock)
        field = _search_grid_field(model)
        if ('fit',) in responses:
            # A fitted application provider can explicitly fit its stored
            # search again. That invocation uses the current grid and template.
            if field is None:
                raise ValueError(_UNKNOWN_NESTED)
            if _has_model_callbacks(model):
                _check_callback_inputs(_stored_field(model, '_skl_callbacks'), ancestors, caller=model)
            for _ in _search_grid_roots(model, field, True, layers, ancestors[:-1]):
                pass
            if (checks := _BENCHMARK_CHECKS.get()) is not None:
                checks.uncertain(model)
            responses.remove(('fit',))
            if not responses and not observer:
                return
        if observer:
            # score() hands best_estimator_ to the selected scorer. Only an
            # observer of the search itself can also use its public inputs.
            for _ in _observed_search_transformers(model, field, layers, ancestors, future=False, fitted=True):
                pass
        passthrough = None
        if ('score',) in responses:
            responses.remove(('score',))
            scorer = _fitted_search_scorer(model)
            evidence = (response_calls or {}).get('score', ())
            routing = evidence[3] if len(evidence) >= 4 else None
            supplied = evidence[4].arguments if len(evidence) == 5 else None
            # Native search.score rejects extra score metadata when routing
            # is disabled, before invoking its fitted scorer.
            if not (native_caller and routing is False and any(key not in ('X', 'y') for key in evidence[1])):
                observer |= _scorer_observes_model(scorer, responses=responses, ancestors=ancestors,
                                                   candidate_owner=model, supplied=supplied, routing=routing,
                                                   metric_target=evidence[4].target if len(evidence) == 5 else _MISSING)
                winner = _stored_field(model, 'best_estimator_')
                if winner is not None and (checks := _BENCHMARK_CHECKS.get()) is not None:
                    checks.check_candidate(winner, owner=model, ancestors=ancestors)
                module = modules.get('sklearn.metrics._scorer')
                if (module is not None and type(scorer) is vars(module).get('_PassthroughScorer')
                        and _native_step_method(scorer, '__call__', '_PassthroughScorer', module)):
                    if supplied is not None:
                        # Saved-score evidence already contains the arguments
                        # delivered to the scorer after search-level routing.
                        keys = tuple(supplied)
                        nonnull = tuple(key for key, value in supplied.items() if value is not None)
                        passthrough = (2, keys, nonnull, routing, evidence[4])
                    elif routing is True and _stored_field(model, 'scoring') is None:
                        template = _stored_field(model, 'estimator')
                        keys = tuple(key for key, _ in _score_aliases(template, evidence[2]))
                        passthrough = (2, keys, keys, routing)
                    else:
                        passthrough = (2, (), (), routing)
        token = _MODEL_OBSERVER.set(observer)
        response_token = _MODEL_RESPONSES.set(tuple(responses))
        try:
            # Both a native search prediction and the response selected by
            # its native scorer pass X to the refitted winner.
            calls = ({name: (1, ()) for group in responses for name in group if name in _SCORING_RESPONSES}
                     if native_caller and not observer else None)
            if calls is not None and passthrough is not None:
                calls['score'] = passthrough
            _check_fitted_responses(_stored_field(model, 'best_estimator_'), ancestors, response_calls=calls)
        finally:
            _MODEL_RESPONSES.reset(response_token)
            _MODEL_OBSERVER.reset(token)
        return

    children = delegates
    if target_regressor:
        # Prediction maps the regressor's fitted output back to the target scale.
        children.extend(((_stored_field(model, 'regressor_'), (('predict',),)),
                         (_stored_field(model, 'transformer_'), (('inverse_transform',),))))
    elif issubclass(kind, (Pipeline, ColumnTransformer, FeatureUnion)):
        field = 'steps'
        if issubclass(kind, ColumnTransformer):
            field = 'transformers_'
        elif issubclass(kind, FeatureUnion):
            field = 'transformer_list'
        table = _stored_field(model, field, ())
        columns = (table,) if field == 'transformers_' and _native_column_selection(model) else ()
        rows = list(_steps(table, 3 if field == 'transformers_' else 2, column_tables=columns))
        for i, (_, child, _) in enumerate(rows):
            responses = _child_responses(model, field.rstrip('_'), i == len(rows) - 1)
            if (issubclass(kind, Pipeline) and ('inverse_transform',) in _MODEL_RESPONSES.get()
                    and all(_native_step_method(model, name, 'Pipeline', modules[Pipeline.__module__])
                            for name in ('inverse_transform', '_iter'))):
                # Pipeline.inverse_transform walks every fitted step in reverse.
                if _MODEL_RESPONSES.get() == (('inverse_transform',),):
                    responses = (('inverse_transform',),)
                elif ('inverse_transform',) not in responses:
                    responses = (*responses, ('inverse_transform',))
            children.append((child, responses))
    elif booster:
        children.extend(_boosting_children(model, stock, ancestors))
    elif imputation:
        children.extend(_imputation_children(model, iterative))
    elif (response := _fitted_forest_response(model)) is not None:
        # The template in estimator_ is only used when fitting a new tree.
        # Input validation also consults the first fitted tree.
        for i, tree in enumerate(_stored_field(model, 'estimators_')):
            methods = ((response,),) if i else ((response,), ('_support_missing_values',))
            children.append((tree, methods))
    elif issubclass(kind, MetaEstimatorMixin):
        if calibration:
            # Calibration stores the fitted predictor and calibrators together
            # for each fold. Its constructor estimator can be a discarded template.
            for calibrated in _stored_sequence(_stored_field(model, 'calibrated_classifiers_', ())):
                responses = _calibration_responses(calibrated, modules['sklearn.calibration'])
                children.append((_stored_field(calibrated, 'estimator'), responses))
                children.extend((part, (('predict',),)) for part in _stored_sequence(
                    _stored_field(calibrated, 'calibrators', ())))
        if threshold and _stored_field(model, 'estimator_', _MISSING) is _MISSING:
            children.append((_stored_field(model, 'estimator'), _child_responses(model, 'estimator', None)))
        for field in ('estimator_', 'regressor_', 'classifier_', 'final_estimator_', 'estimators_'):
            child = _stored_field(model, field, _MISSING)
            if child is not _MISSING:
                responses = _child_responses(model, field, None)
                members = _stored_sequence(child) if field == 'estimators_' else (child,)
                children.extend((member, responses) for member in members)
    native_caller = bool(children) and _native_fitted_caller(model, stock)
    for child, responses in children:
        calls = fitted_calls.get(id(child))
        if native_caller:
            # Native fitted composites supply data to their selected predictor
            # or transformer. The fitted traversal above identifies the method.
            calls = {name: (1, ()) for group in responses for name in group if name in _SCORING_RESPONSES}
            if stock in (Pipeline, FeatureUnion, ColumnTransformer) and rows:
                final = stock is Pipeline and child is rows[-1][1]
                forwarded = _child_response_calls(model, field, final, child, response_calls)
                if forwarded:
                    calls.update(forwarded)
                for name in calls:
                    if (final and name != 'score' and response_calls and len(response_calls.get(name, ())) == 2
                            and _native_step_method(model, name, 'Pipeline', modules[Pipeline.__module__])):
                        # Pipeline transforms X and forwards response keywords
                        # to the last step in the ordinary un-routed path.
                        _, keys = response_calls[name]
                        if keys and _response_routing() is False:
                            calls[name] = (1, tuple(key for key in keys if key != 'X'))
        token = _MODEL_RESPONSES.set(responses)
        try:
            _check_fitted_responses(child, ancestors, response_calls=calls)
        finally:
            _MODEL_RESPONSES.reset(token)


# A native fit may forward y, encode labels, choose an output column, or
# sample training rows. Each leaves the child's CV scorer a target argument.
# Only the listed fields receive it: TransformedTargetRegressor's transformer,
# for example, is fitted with the target as X and no separate y.
_TARGET_FIELDS = {
    (module, name): fields
    for module, classes, fields in (
        ('sklearn.pipeline', ('Pipeline',), ('steps',)),
        ('sklearn.pipeline', ('FeatureUnion',), ('transformer_list',)),
        ('sklearn.compose._column_transformer', ('ColumnTransformer',), ('transformers', 'remainder')),
        ('sklearn.compose._target', ('TransformedTargetRegressor',), ('regressor',)),
        ('sklearn.ensemble._voting', ('VotingClassifier', 'VotingRegressor'), ('estimators',)),
        ('sklearn.ensemble._stacking', ('StackingClassifier', 'StackingRegressor'), ('estimators', 'final_estimator')),
        ('sklearn.ensemble._bagging', ('BaggingClassifier', 'BaggingRegressor'), ('estimator',)),
        ('sklearn.ensemble._weight_boosting', ('AdaBoostClassifier', 'AdaBoostRegressor'), ('estimator',)),
        ('sklearn.ensemble._gb', ('GradientBoostingClassifier', 'GradientBoostingRegressor'), ('init',)),
        ('sklearn.multiclass', ('OneVsRestClassifier', 'OneVsOneClassifier', 'OutputCodeClassifier'), ('estimator',)),
        ('sklearn.multioutput', ('MultiOutputClassifier', 'MultiOutputRegressor'), ('estimator',)),
        ('sklearn.multioutput', ('ClassifierChain', 'RegressorChain'), ('base_estimator', 'estimator')),
        ('sklearn.calibration', ('CalibratedClassifierCV',), ('estimator',)),
        ('sklearn.model_selection._classification_threshold', ('FixedThresholdClassifier', 'TunedThresholdClassifierCV'),
         ('estimator',)),
        ('sklearn.feature_selection._rfe', ('RFE', 'RFECV'), ('estimator',)),
        ('sklearn.feature_selection._from_model', ('SelectFromModel',), ('estimator',)),
        ('sklearn.feature_selection._sequential', ('SequentialFeatureSelector',), ('estimator',)),
        ('sklearn.linear_model._ransac', ('RANSACRegressor',), ('estimator',)),
        ('sklearn.semi_supervised._self_training', ('SelfTrainingClassifier',), ('estimator',)),
    )
    for name in classes
}


def _forwards_fit_target(parent, field):
    # These native composition methods pass y to the fit of their declared
    # steps. A search retained by application code gets separate arguments.
    kind = type(parent)
    if type(kind) not in (type, ABCMeta) or field not in _TARGET_FIELDS.get((kind.__module__, kind.__name__), ()):
        return False
    module = modules.get(kind.__module__)
    if module is None or vars(module).get(kind.__name__) is not kind:
        return False
    owner = next((base for base in kind.__mro__ if 'fit' in vars(base)), None)
    return (owner is not None and vars(module).get(owner.__name__) is owner
            and not any(type(name) is not str or callable(getattr_static(kind, name, None)) for name in vars(parent))
            and _native_step_method(parent, 'fit', owner.__name__, module, fit_target=True))


def _cv_response_calls(labeled, supplied=None, routing=None):
    # The passthrough scorer forwards exactly the arguments supplied by
    # _score, which omits y altogether for an unlabeled fold.
    if ('score',) in _MODEL_RESPONSES.get():
        if supplied is not None:
            keys = tuple(supplied)
            nonnull = tuple(key for key, value in supplied.items() if value is not None)
            return {'score': (2 if labeled else 1, keys, nonnull, routing, _RoutedScore(supplied))}
        return {'score': (2 if labeled else 1, ())}


def _child_response_calls(parent, field, final, child, response_calls):
    module = modules[Pipeline.__module__]
    if field in ('transformer_list', 'transformers', 'transformers_', 'remainder'):
        router = FeatureUnion if field == 'transformer_list' else ColumnTransformer
        evidence = (response_calls or {}).get('transform', ())
        if (len(evidence) >= 4 and _routes_response(parent, router)
                and _native_step_method(parent, 'transform', router.__name__, modules[router.__module__])):
            return {'transform': _pipeline_score_call(child, evidence, 'transform')}
        return None
    if field != 'steps' or final is None or not issubclass(type(parent), Pipeline):
        return None
    # Pipeline.score transforms the intermediate steps and scores the last.
    # Pipeline.transform, including a nested preprocessing pipeline, routes
    # the transform arguments to every step, including the last.
    if response_calls:
        for caller in ('score', 'transform'):
            evidence = response_calls.get(caller, ())
            if (len(evidence) >= 4 and _routes_response(parent, Pipeline, caller)
                    and _native_step_method(parent, caller, 'Pipeline', module)):
                method = caller if final else 'transform'
                return {method: _pipeline_score_call(child, evidence, method)}
    if (final and ('score',) in _MODEL_RESPONSES.get() and _routes_response(parent, Pipeline, 'score')
            and _native_step_method(parent, 'score', 'Pipeline', module)):
        return {'score': (2, ())}


def _shared_objects(estimator, *, check_writes=False, initial=None, seen=None, labeled=False, response_calls=None,
                    fit_inputs=None):
    # A tuple records the unbroken chain of stock pipeline steps from the
    # submitted fold. Other routes can consume an inverse independently.
    role = () if check_writes and (type(estimator) is Pipeline or _native_search_type(estimator)) else False
    pending = [(*(initial or (estimator, role)), labeled, response_calls, fit_inputs)]
    if seen is None:
        seen = set()
    shared = {}
    def queue_child(child, role, field=None, final=None, *, fit_field=None):
        responses = _child_responses(item, field, final) if check_writes else ()
        child_labeled = labeled and _forwards_fit_target(item, field if fit_field is None else fit_field)
        child_calls = _child_response_calls(item, field, final, child, response_calls) if check_writes else None
        if not check_writes or responses == _MODEL_RESPONSES.get():
            pending.append((child, role, child_labeled, child_calls, fit_inputs))
            return
        token = _MODEL_RESPONSES.set(responses)
        try:
            shared.update(_shared_objects(child, check_writes=True, initial=(child, role), seen=seen,
                                          labeled=child_labeled, response_calls=child_calls, fit_inputs=fit_inputs))
        finally:
            _MODEL_RESPONSES.reset(token)

    while pending:
        item, future, labeled, response_calls, fit_inputs = pending.pop()
        pipeline_path = type(future) is tuple
        if pipeline_path and any(parent is item for parent in future):
            continue
        calls = tuple(response_calls.items()) if response_calls else ()
        visit = (id(item), tuple(map(id, future)) if pipeline_path else future, _MODEL_RESPONSES.get(), labeled, calls,
                 id(fit_inputs))
        if visit in seen:
            continue
        seen.add(visit)
        if check_writes and issubclass(type(item), Pipeline) and type(item) is not Pipeline:
            # A native scorer can select a Pipeline subclass's application
            # response. Its receiver is the configured pipeline in this fold.
            for alternatives in _MODEL_RESPONSES.get():
                for name in alternatives:
                    method = getattr_static(item, name, _MISSING)
                    if method is _MISSING:
                        continue
                    if (name in _SCORING_RESPONSES and type(method) is FunctionType
                            and method is getattr_static(type(item), name)
                            and method is not getattr_static(Pipeline, name, None)):
                        call = (response_calls or {}).get(name, (1, ()))
                        supplied = call[4].arguments if len(call) == 5 else None
                        _check_scoring_inputs(MethodType(method, item), dict.fromkeys(call[1]), call[0], (id(item),),
                                              supplied, routing=call[3] if len(call) >= 4 else None)
                    break
        if check_writes and future is not True and _estimator_exposes_model(item) and not _MODEL_OBSERVER.get():
            token = _MODEL_OBSERVER.set(True)
            try:
                shared.update(_shared_objects(item, check_writes=True, labeled=labeled, response_calls=response_calls,
                                              fit_inputs=fit_inputs))
            finally:
                _MODEL_OBSERVER.reset(token)
            continue
        if future is True:
            pending.extend((root, None, False, None, None) for root in _configured_roots(
                item, (), check_writes, (), labeled=labeled, response_calls=response_calls, fit_inputs=fit_inputs))
            continue
        if check_writes and _has_transformer_keywords(item):
            pending.extend((root, None, False, None, None) for root in _transformer_search_roots(
                item, (), (id(item),), future=False, forward_path=future if pipeline_path else ()))
            if _native_transformer_type(type(item)):
                continue
        if issubclass(type(item), FrozenEstimator):
            shared[id(item)] = item
            if check_writes:
                _check_fitted_responses(item, (), response_calls=response_calls)
                continue
            # FrozenEstimator can delegate set_callbacks to the fitted predictor.
            # Distinct wrappers for that same predictor can also share callback state.
            predictor = _stored_field(item, 'estimator', _MISSING)
            if predictor is _MISSING or getattr_static(type(predictor), '__get__', None) is not None:
                raise ValueError('This frozen wrapper stores its estimator behind a custom descriptor. Use n_jobs=1.')
            shared[id(predictor)] = predictor
            if issubclass(type(predictor), FrozenEstimator):
                pending.append((predictor, False, False, None, None))
        else:
            pending.extend((child, check_writes, False, None, None) for child in _declared_fit_objects(
                item, searches_only=check_writes, response_calls=response_calls))
            # A stock uncached Pipeline fits its configured steps in place.
            # A meta-estimator can clone its declared child before fitting.
            copies_children = check_writes and not (
                issubclass(type(item), Pipeline) and _stored_field(item, 'memory', _MISSING) is None
                and getattr_static(item, '_fit') is Pipeline._fit and getattr_static(item, 'fit') is Pipeline.fit)
            field = _named_field(item)
            if field is not None:
                steps = _stored_field(item, field)
                forward = pipeline_path and type(item) is Pipeline and not copies_children
                columns = (steps,) if check_writes and field == 'transformers' and _native_column_selection(item) else ()
                for index, (_, step, plain) in enumerate(_steps(
                        steps, 3 if field == 'transformers' else 2, column_tables=columns)):
                    role = copies_children
                    if forward and plain and (
                            type(step) is Pipeline or _native_transformer_type(type(step)) or _native_search_type(step)):
                        role = (*future, item)
                    queue_child(step, role, field, index == len(steps) - 1 if plain else None)
            if issubclass(type(item), BaseSearchCV):
                grid = _search_grid_field(item)
                if grid is not None:
                    pending.extend((root, None, False, None, None) for root in _search_grid_roots(
                        item, grid, check_writes, forward_path=future if pipeline_path else None, labeled=labeled,
                        fit_inputs=fit_inputs, response_calls=response_calls))
                    continue
                if check_writes:
                    raise ValueError(_UNKNOWN_NESTED)
            for fit_field, child in _delegates(item, named=True):
                field = ('remainder' if _routes_response(item, ColumnTransformer)
                         and _stored_field(item, 'remainder') is child else None)
                queue_child(child, copies_children, field, fit_field=fit_field)
    return shared


def _has_model_callbacks(item):
    callbacks = _stored_field(item, '_skl_callbacks', None)
    return callbacks is not None and (type(callbacks) not in (tuple, list) or len(callbacks) != 0)


def _opaque_callback_inputs(callback, ancestors, inputs):
    checks = _BENCHMARK_CHECKS.get()
    if checks is not None:
        checks.expose(inputs)
        for name in ('__getattribute__', '__getattr__'):
            method = getattr_static(type(callback), name, None)
            if type(method) is FunctionType:
                _check_callback_operation(method, callback, inputs)
        for search in _supplied_argument_searches(inputs):
            checks.uncertain(search, inputs)
    for child in _supplied_argument_searches(callback):
        _check_application_search(child, (callback,), ancestors, exposed=True)


def _check_task_hook(hook, ancestors, caller, context, supplied):
    body = hook.__func__ if type(hook) is MethodType else hook
    checks = _BENCHMARK_CHECKS.get()
    saved = (_fixed_saved_task_fit(hook, context, supplied)
             if checks is not None and context is not None and type(hook) is MethodType
             and type(body) is FunctionType else None)
    if saved is not None:
        # The callback only inspects the task name and invokes this fit.
        # Retain the route and check its live grid just as for search.fit.
        checks.use(saved, object())
        checks.remember_route(saved, (hook.__self__,))
        checks.remember_configuration(saved)
        _check_scoring_operations(((saved, 'fit'),), ancestors, False, ())
    elif (context is not None and type(body) is FunctionType and 'task_name' in body.__code__.co_names
            and _guarded_fit_layout(body.__code__) is not None):
        # Bind the native positional context for the task-name comparison.
        _check_scoring_inputs(partial(hook, caller, context), {}, 0, ancestors, supplied)
    else:
        _check_scoring_inputs(hook, {}, 2, ancestors, supplied)
    checks = _BENCHMARK_CHECKS.get()
    if checks is not None:
        for position, argument in enumerate((caller, context)):
            if argument is None:
                continue
            selection = _hook_argument_uses(hook, position, field_only=position == 1, unknown=_MISSING,
                                            class_reads=True)
            if selection is _MISSING:
                checks.expose(argument)
                for search in _supplied_argument_searches(argument):
                    checks.uncertain(search, (argument,))
            elif selection:
                checks.check_argument(argument, selection, ancestors)


def _stored_callback_hook(callback, name):
    kind = type(callback)
    mro = type.__dict__['__mro__'].__get__(kind)
    state = _instance_parameter_dict(callback, mro)
    if _mro_field(mro, '__getattribute__') is not object.__getattribute__ or type(state) is not dict:
        return _MISSING
    hook = _stored_field(callback, name, _MISSING)
    if (hook is getattr_static(kind, name, None)
            and (not dict.__contains__(state, name) or _data_descriptor(hook))):
        if type(hook) is FunctionType:
            return MethodType(hook, callback)
        if type(hook) is classmethod and type(hook.__func__) is FunctionType:
            return MethodType(hook.__func__, kind)
        if type(hook) is staticmethod:
            return hook.__func__
        if getattr_static(type(hook), '__get__', _MISSING) is not _MISSING:
            return _MISSING
    return hook if callable(hook) else _MISSING


def _callback_registrations(callbacks):
    support = modules.get('sklearn.callback._callback_support')
    if support is not None and type(callbacks) is vars(support).get('MultiCallback'):
        callbacks = _stored_field(callbacks, 'data')
    return _stored_sequence(callbacks)


def _check_callback_operation(method, receiver, inputs, *, metadata=False):
    # A custom descriptor or comparison can fit a supplied template
    # before the callback body executes. Inspect its stored method only.
    checks = _BENCHMARK_CHECKS.get()
    if checks is None:
        return
    if type(method) is FunctionType:
        if _library_function(method):
            return
        bindings = dict(_stored_function_bindings(method))
    elif (type(method) in (_CACHED_FUNCTION, MethodType, partialmethod) or _native_partial(method)
          or callable(method) and _application_call(method) is not None):
        # Inspect the stored callable even on a cold cache. Let the same
        # binding walk as for scorers resolve partials and bound receivers.
        bindings = {}
    else:
        return
    if _may_fit_search(method, bindings, receiver, metadata=metadata):
        # A callable instance need not be hashable. Only functions can
        # also be looked up by a separate candidate-argument check.
        checks.factories.add(method if type(method) is FunctionType else None)
        checks.retain_wrappers([method, receiver, *inputs], members=True)


def _check_callback_getter(callback, member, *, metadata=False, ancestors=()):
    getter = (member.fget if type(member) is property else
              member.func if type(member) is cached_property else None)
    if type(getter) is FunctionType and not metadata:
        _check_scoring_inputs(MethodType(getter, callback), {}, 0, ancestors, None)
        return True
    if getter is not None:
        _check_callback_operation(getter, callback, (), metadata=metadata)
    _check_callback_operation(getattr_static(type(member), '__get__', None), member, (callback,), metadata=metadata)
    return False


def _class_identity_reads(function):
    # Passing a class to the builtin implementation of __hash__ only
    # reads its identity. It cannot call the constructor of that class.
    ops = _scoring_grid_instructions(function.__code__)
    ignored = {arg for arg, _ in _observed_argument_offsets(function, {}).values()}
    for i, op in enumerate(ops):
        if op.opname != 'LOAD_GLOBAL' or i + 2 >= len(ops):
            continue
        owner = function.__globals__.get(op.argval, function.__builtins__.get(op.argval))
        if owner is not type and owner is not object:
            continue
        field = ops[i + 1]
        if field.opname not in ('LOAD_METHOD', 'LOAD_ATTR') or field.argval != '__hash__':
            continue
        j = i + 2
        j += ops[j].opname == 'PUSH_NULL'
        if j >= len(ops) or ops[j].opname not in ('LOAD_FAST', 'LOAD_FAST_BORROW'):
            continue
        end = j + 1
        end += end < len(ops) and ops[end].opname == 'PRECALL'
        if (end < len(ops) and ops[end].opname == 'CALL' and ops[end].arg == 1
                and not any(step.is_jump_target for step in ops[i + 1:end + 1])):
            ignored.add(ops[j].offset)
    return ignored


def _check_hook_class(kind):
    # Static attribute and ABC lookups can themselves hash weak references
    # to the classes in the MRO. Check those operations before inspecting
    # the instance, including when the hook hashes its own class.
    if type(kind) is type:
        return
    mro = type.__dict__['__mro__'].__get__
    for owner in mro(kind):
        meta = type(owner)
        if meta is type:
            continue
        for name in ('__hash__', '__eq__'):
            operation = _mro_field(mro(meta), name)
            if operation is None or operation is vars(object)[name]:
                continue
            # A special method can be supplied by a descriptor. Inspect
            # its stored getter before any lookup that might bind it.
            if type(operation) is property:
                getter, receiver = operation.fget, owner
            elif type(operation) is cached_property:
                getter, receiver = operation.func, owner
            else:
                getter, receiver = _mro_field(mro(type(operation)), '__get__'), operation
            for method, target in ((getter, receiver), (operation, owner)):
                if method is _MISSING or method is None or type(method) is WrapperDescriptorType:
                    continue
                bindings = dict(_stored_function_bindings(method)) if type(method) is FunctionType else {}
                if method is getter and receiver is operation and type(method) is FunctionType:
                    code = method.__code__
                    bindings.update(zip(code.co_varnames[1:code.co_argcount], (owner, meta)))
                if _may_fit_search(method, bindings, target, metadata=True):
                    raise ValueError(_UNKNOWN_NESTED)


def _metadata_field(owner, name):
    _check_hook_class(type(owner))
    if issubclass(type(owner), type):
        # A class stores its fields in a mapping proxy. Bypass application
        # metaclass lookup, including any redirection of __dict__ itself.
        mro = type.__dict__['__mro__'].__get__
        if name == '__dict__':
            return type.__dict__['__dict__'].__get__(owner).copy()
        value = _mro_field(mro(owner), name)
        meta = _mro_field(mro(type(owner)), name)
        if value is _MISSING or meta is not _MISSING and _data_descriptor(meta):
            value = meta
        _check_callback_getter(owner, value, metadata=True)
        return value
    if name == '__dict__':
        mro = type.__dict__['__mro__'].__get__(type(owner))
        if type(_mro_field(mro, name)) is GetSetDescriptorType:
            state = _instance_parameter_dict(owner, mro)
            if type(state) is dict:
                return state
    value = _scoring_field(owner, name)
    if value is _MISSING:
        value = _stored_field(owner, name, _MISSING)
        _check_callback_getter(owner, value, metadata=True)
    return value


def _passive_metadata_field(owner, key):
    # A stored attribute can be shadowed by application lookup. Its static
    # value then cannot determine which callable sklearn will inspect.
    kind = type(owner)
    mro = type.__dict__['__mro__'].__get__(kind)
    if kind is not SimpleNamespace and _mro_field(mro, '__getattribute__') is not object.__getattribute__:
        return _MISSING
    if key == '__dict__':
        return _metadata_field(owner, key)
    if kind is SimpleNamespace:
        return _stored_field(owner, key, _MISSING)
    return _scoring_field(owner, key)


def _metadata_result(getter, inputs, ops):
    # Resolve a straight-line getter over stored fields and literal keys.
    # Never call the getter or a lookup method. On a branch, an unknown
    # operation or a missing result, use the general storage walk below.
    stack = []
    if getter.__code__.co_exceptiontable:
        return _MISSING
    locals_seen = dict(inputs)
    for op in ops:
        name = op.opname
        if name in ('RESUME', 'COPY_FREE_VARS', 'NOP', 'PRECALL', 'PUSH_NULL'):
            continue
        if name in ('LOAD_FAST', 'LOAD_FAST_BORROW', 'LOAD_DEREF'):
            stack.append(locals_seen.get(op.argval, _MISSING))
        elif name == 'STORE_FAST' and stack:
            locals_seen[op.argval] = stack.pop()
            continue
        elif name in ('LOAD_CONST', 'LOAD_SMALL_INT'):
            stack.append(op.argval)
        elif name == 'LOAD_GLOBAL':
            value = getter.__globals__.get(op.argval, _MISSING)
            if value is _MISSING and type(getter.__builtins__) is dict:
                value = getter.__builtins__.get(op.argval, _MISSING)
            if value is not getattr and value is not vars:
                return _MISSING
            stack.append(value)
        elif name in ('LOAD_ATTR', 'LOAD_METHOD') and stack:
            owner = stack.pop()
            if op.argval == 'get' and type(owner) is dict:
                stack.extend((owner, dict.get))
            elif name == 'LOAD_ATTR':
                stack.append(_passive_metadata_field(owner, op.argval))
            else:
                return _MISSING
        elif name == 'CALL' and op.arg in (2, 3) and len(stack) > op.arg and stack[-1 - op.arg] is getattr:
            if op.arg == 3:
                # Only resolve a proven present field. A missing field
                # with a default still takes the general path.
                stack.pop()
            key = stack.pop()
            owner = stack.pop()
            stack.pop()
            if type(key) is not str:
                return _MISSING
            stack.append(_passive_metadata_field(owner, key))
        elif name == 'CALL' and op.arg == 1 and len(stack) >= 2 and stack[-2] is vars:
            owner = stack.pop()
            stack.pop()
            stack.append(_passive_metadata_field(owner, '__dict__'))
        elif (len(stack) >= 2 and (name == 'BINARY_SUBSCR' or name == 'BINARY_OP' and op.argrepr == '[]'
                                 or name == 'CALL' and op.arg in (1, 2) and len(stack) >= op.arg + 2
                                 and stack[-1 - op.arg] is dict.get)):
            # Unlike the conservative member walk, this path must prove
            # the exact result before applying any subsequent selection.
            # A missing key selects the explicit default of dict.get.
            default = _MISSING
            if name == 'CALL':
                default = stack.pop() if op.arg == 2 else None
            key = stack.pop()
            if name == 'CALL':
                stack.pop()
            owner = stack.pop()
            if type(owner) is dict and type(key) in (str, int):
                entries = owner.copy()
                if any(type(k) not in (str, int) for k in entries):
                    return _MISSING
                stack.append(entries.get(key, default))
            elif name != 'CALL' and type(owner) in (tuple, list) and type(key) is int:
                entries = tuple(owner)
                if not -len(entries) <= key < len(entries):
                    return _MISSING
                stack.append(entries[key])
            else:
                return _MISSING
        elif name == 'RETURN_VALUE' and len(stack) == 1:
            return stack[0]
        else:
            return _MISSING
        if stack[-1] is _MISSING:
            return _MISSING
    return _MISSING


def _metadata_redirects(value):
    mro = type.__dict__['__mro__'].__get__(type(value))
    for method in ('__getattribute__', '__getattr__'):
        lookup = _mro_field(mro, method)
        if type(lookup) is not FunctionType:
            continue
        _check_callback_operation(lookup, value, (), metadata=True)
        # Python supplies the receiver and attribute name. Only the other
        # defaults and closure cells actually read can supply a redirect.
        bindings = _scoring_bindings(lookup, (), 2, {})
        code = lookup.__code__
        ops = _scoring_grid_instructions(code)
        local = set()
        targets = []
        for i, op in enumerate(ops):
            if op.opname in ('LOAD_ATTR', 'LOAD_CONST', 'LOAD_SMALL_INT'):
                item = op.argval
            elif op.opname in ('LOAD_FAST', 'LOAD_FAST_BORROW', 'LOAD_DEREF'):
                item = bindings.get(op.argval, _MISSING)
            elif op.opname == 'LOAD_GLOBAL':
                item = dict.get(lookup.__globals__, op.argval, _MISSING)
            else:
                continue
            if type(item) is int or type(item) is str and (item == '__dict__' or not item.startswith('__')):
                local.add(item)
            elif type(item) is dict or type(item) is tuple or type(item) is list:
                targets.append(item)
            elif item is not _MISSING and id(type(item)) not in _GRID_ATOMS:
                # Use the field of the bound object, even if the owner
                # itself isn't callable. Never evaluate an application getter.
                uses = set()
                _collect_selected_uses(uses, code, ops, i + 1, op.argval, i - 1)
                for path, operation, _, _ in uses:
                    if operation is None:
                        selected = item
                        for kind, key in path:
                            if kind != 'field' or selected is _MISSING:
                                break
                            selected = _metadata_field(selected, key)
                        else:
                            if selected is not _MISSING and callable(selected):
                                targets.append(selected)
        targets.extend(_metadata_field(value, name) for name in local if type(name) is str)
        yield frozenset(local), targets


def _metadata_selections(root, keys, path=()):
    # A physical field can shadow the result of application lookup at
    # any position in a path. Merge reachable keys at the same object and
    # path position. Revisit only when the set grows, so multiple routes
    # to one object cannot create a state for every subset of keys.
    pending = [(root, 0, frozenset())]
    seen = {}
    redirects = {}
    while pending:
        value, index, redirected = pending.pop()
        marker = id(value), index
        if value is _MISSING:
            continue
        previous = seen.get(marker)
        if previous is not None:
            if redirected <= previous[1]:
                continue
            redirected |= previous[1]
        seen[marker] = value, redirected
        if previous is None and index == len(path) and callable(value):
            yield value
        if id(type(value)) in _GRID_ATOMS:
            continue
        if index < len(path):
            mode, key = path[index]
            if mode == 'key' and type(key) in (int, str):
                child, _ = next(_selected_fitted_members(value, [((key,), None)]))
                pending.append((child, index + 1, redirected))
            elif mode == 'field':
                pending.append((_metadata_field(value, key), index + 1, redirected))
            else:
                continue
        # A cycle can revisit this receiver at a different path position.
        # Inspect its lookup once. Keep unrelated receivers independent.
        if id(value) not in redirects:
            redirects[id(value)] = tuple(_metadata_redirects(value))
        for local, targets in redirects[id(value)]:
            offset = min(index + 1, len(path))
            pending.extend((child, offset, redirected | local) for child in targets)
        selections = keys | redirected if index == len(path) else redirected
        if not selections:
            continue
        if type(value) is dict:
            state = value.copy()
            if all(type(key) in (int, str) for key in state):
                pending.extend((state[key], index, redirected) for key in selections if key in state)
        elif type(value) is tuple or type(value) is list:
            state = tuple(value)
            pending.extend((state[key], index, redirected) for key in selections
                           if type(key) is int and -len(state) <= key < len(state))
        else:
            for key in selections:
                if type(key) is str:
                    pending.append((_metadata_field(value, key), index, redirected))


def _metadata_targets(owner, getter, *arguments):
    # Signature discovery may continue on the callable a getter returns.
    # Follow its stored inputs, without evaluating the getter. The existing
    # use analysis preserves aliases, field paths and literal subscripts.
    leading = (owner, *arguments)
    supplied = {}
    seen = {}
    while type(getter) is not FunctionType:
        if id(getter) in seen:
            return
        seen[id(getter)] = getter
        if _native_partial(getter):
            leading, _ = _partial_inputs(partial.args.__get__(getter), leading, 0)
            supplied = {**partial.keywords.__get__(getter), **supplied}
            getter = partial.func.__get__(getter)
        elif type(getter) is MethodType:
            leading = (getter.__self__, *leading)
            getter = getter.__func__
        elif type(getter) is _CACHED_FUNCTION:
            getter = _cached_function(get_referents(getter))
        else:
            getter = _application_call(getter)
            if getter is None:
                return
    code = getter.__code__
    inputs = _scoring_bindings(getter, leading, 0, supplied)
    used = _lexical_reads(code, True)[1]
    # A literal getattr or vars lookup consumes its receiver directly.
    # Inspect the named fields without performing a dynamic lookup.
    lookups = ('getattr', 'vars', '__getattribute__', 'attrgetter', '__dict__', 'get')
    ops = _scoring_grid_instructions(code)
    result = _metadata_result(getter, inputs, ops)
    if callable(result) and result is not _MISSING:
        if result is not owner:
            yield result
        return
    # Loops and saved lookup functions can reuse a single instruction.
    # Follow actual storage to a fixed point on these unresolved paths.
    reflective = any(name in lookups or getter.__globals__.get(name) is getattr
                     or getter.__globals__.get(name) is vars for name in code.co_names)
    keys = set()
    if reflective:
        keys.update(key for key in (*code.co_consts, *inputs.values())
                    if type(key) is int or type(key) is str)
        keys.update(op.argval for op in ops if op.opname == 'LOAD_ATTR')
    for name, value in inputs.items():
        if name not in used:
            continue
        for path, operation, _, _ in _scoring_uses(code, name):
            if operation is not None and not (keys and operation == 'get'):
                continue
            for target in _metadata_selections(value, keys, path):
                if target is not owner:
                    yield target
    # A getter may also return an existing module-level callable directly.
    for i, op in enumerate(ops[:-1]):
        if op.opname == 'LOAD_GLOBAL' and ops[i + 1].opname == 'RETURN_VALUE':
            value = getter.__globals__.get(op.argval)
            if callable(value):
                yield value


def _metadata_getter_targets(hook, member):
    if type(member) is property:
        yield from _metadata_targets(hook, member.fget)
    elif type(member) is cached_property:
        yield from _metadata_targets(hook, member.func)
    elif member is not _MISSING:
        getter = getattr_static(type(member), '__get__', None)
        if type(getter) in (FunctionType, MethodType, _CACHED_FUNCTION) or _native_partial(getter):
            yield from _metadata_targets(member, getter, hook, type(hook))


def _check_hook_metadata(hook, *, selecting=False):
    # sklearn can run application code while selecting the signature key
    # and hashing it, even on cache hits. On a miss inspect.signature also
    # follows wrapped callables. Never perform the lookup or call the cache.
    seen = {}
    pending = [hook]
    while pending:
        hook = pending.pop()
        if id(hook) in seen:
            continue
        seen[id(hook)] = hook
        kind = type(hook)
        if kind is MethodType:
            pending.append(hook.__func__)
            continue
        dynamic = False
        if kind is not FunctionType:
            _check_hook_class(kind)
            for name in ('__getattribute__', '__getattr__'):
                lookup = getattr_static(kind, name, None)
                if lookup is not None and lookup is not object.__getattribute__:
                    dynamic = True
                    _check_callback_operation(lookup, hook, (), metadata=True)
                    pending.extend(_metadata_targets(hook, lookup))
            if selecting:
                _check_callback_getter(hook, getattr_static(hook, '__func__', _MISSING), metadata=True)
                return
            if len(seen) == 1:
                for name in ('__hash__', '__eq__'):
                    member = getattr_static(kind, name, None)
                    _check_callback_getter(hook, member, metadata=True)
                    _check_callback_operation(member, hook, (), metadata=True)
            for name in ('__class__', '__signature__', '__wrapped__'):
                _check_callback_getter(hook, getattr_static(hook, name, _MISSING), metadata=True)
        if selecting:
            return
        provider = _stored_field(hook, '__signature__', _MISSING)
        if provider is not _MISSING and provider is not None:
            # Some interpreters call the explicit provider after looking
            # it up. A plain Python method is not a property getter.
            if type(provider) in (staticmethod, classmethod):
                provider = provider.__func__
            if callable(provider):
                _check_callback_operation(provider, hook, (), metadata=True)
            # An application descriptor can return None. In that case
            # inspect.signature continues through its ordinary fallbacks.
            if not dynamic and type(provider) in (Signature, str, FunctionType, MethodType):
                continue
        # A descriptor can also signal absence with AttributeError.
        # Keep both the wrapped target and the ordinary fallback live
        # until a concrete, stored value settles the choice.
        wrapped = _stored_field(hook, '__wrapped__', _MISSING)
        if provider is not None or dynamic:
            pending.extend(_metadata_getter_targets(hook, wrapped))
        if (provider is not None or dynamic) and callable(wrapped):
            pending.append(wrapped)
            if (not dynamic and provider is _MISSING and (kind is FunctionType or
                    getattr_static(type(wrapped), '__get__', None) is None)):
                continue
        if kind is FunctionType:
            continue
        # inspect.signature tests for function-like objects before it
        # falls back to inspecting the callable's bound __call__ method.
        for name in ('_partialmethod', '__name__', '__code__', '__defaults__', '__kwdefaults__',
                     '__annotations__', '__text_signature__'):
            _check_callback_getter(hook, getattr_static(hook, name, _MISSING), metadata=True)
        if issubclass(kind, partial):
            # inspect.signature reads the public attributes, including
            # those inherited or overridden by a partial subclass.
            if kind is not partial:
                for name in ('func', 'args', 'keywords'):
                    _check_callback_getter(hook, getattr_static(hook, name, _MISSING), metadata=True)
                target = _stored_field(hook, 'func', _MISSING)
                pending.extend(_metadata_getter_targets(hook, target))
                if callable(target):
                    pending.append(target)
            pending.append(partial.func.__get__(hook))
        else:
            _check_callback_getter(hook, getattr_static(kind, '__call__', _MISSING), metadata=True)
            target = _application_call(hook)
            if target is not None:
                pending.append(target)


def _check_callback_extension(callback, name, hook_name=None):
    # sklearn owns the lookup and return-value use. Inspect the stored Python
    # getter or decision method without requesting its value a second time.
    kind = type(callback)
    member = getattr_static(callback, name, _MISSING)
    ordinary = getattr_static(kind, '__getattribute__') is object.__getattribute__
    if ordinary and member is _MISSING and getattr_static(kind, '__getattr__', _MISSING) is _MISSING:
        return
    if _check_callback_getter(callback, member) and ordinary and name == 'max_propagation_depth':
        return
    if ordinary and name == '_accept_sample_weight':
        hook = _stored_callback_hook(callback, name)
        if hook is not _MISSING:
            _check_scoring_inputs(partial(hook, hook_name), {}, 0, (), None)
            return
    if ordinary and name == 'max_propagation_depth':
        # Plain instance fields and literal class attributes do no work on
        # lookup. Native comparison of the value is inspected separately.
        if getattr_static(type(member), '__get__', _MISSING) is _MISSING:
            return
    _opaque_callback_inputs(callback, (), (callback, member))


def _callback_can_replace_extension(callback, names):
    # A native descendant can ask again after running other hooks. Include
    # the state those extension methods read when looking for replacements.
    watched = set(names).union(('_skl_callbacks', 'set_callbacks'))
    bodies = []
    for name in (*names, 'setup', 'teardown', 'on_fit_task_begin', 'on_fit_task_end'):
        member = getattr_static(callback, name, _MISSING)
        if member is _MISSING:
            continue
        hook = member.fget if type(member) is property else _stored_callback_hook(callback, name)
        if type(hook) is MethodType:
            hook = hook.__func__
        if type(hook) is not FunctionType:
            if name == 'max_propagation_depth' and id(type(member)) in _BENCHMARK_SCALARS:
                continue
            return True
        codes = _lexical_reads(hook.__code__, True)[2]
        bodies.extend(codes)
        if name in names:
            for code in codes:
                watched.update(code.co_names)
    for code in bodies:
        if {'setattr', 'delattr', 'vars', '__dict__', '__setattr__', '__delattr__', 'set_callbacks'} & set(code.co_names):
            return True
        if any(op.opname in ('STORE_ATTR', 'DELETE_ATTR') and op.argval in watched
               or op.opname in ('STORE_SUBSCR', 'DELETE_SUBSCR') for op in _receiver_instructions(code)):
            return True
        if code.co_argcount and code.co_varnames[0] in _lexical_reads(code, True)[1]:
            if any(not path for path, _, _, _ in _scoring_uses(code, code.co_varnames[0])):
                return True
    return False


def _check_depth_comparison(value):
    # The native expression is an integer on the left and this actual depth
    # on the right. A custom comparison or truth test can use retained state.
    _BENCHMARK_CHECKS.get().expose(value)
    if id(type(value)) not in _BENCHMARK_SCALARS:
        for name in ('__lt__', '__le__', '__gt__', '__ge__', '__bool__'):
            _check_callback_operation(getattr_static(type(value), name, None), value, ())
    for search in _supplied_argument_searches(value):
        _check_application_search(search, (value,), (), exposed=True)


def _check_callback_inputs(callbacks, ancestors, *, caller, context=None, supplied=None, propagated=False):
    # These registrations run on an estimator's own native contexts. An
    # omitted argument retains its Python default even when a newer advertised
    # signature requests it. Inspect the defaults and possible supplied data.
    names = ('on_fit_task_begin', 'on_fit_task_end')
    if not propagated:
        names += ('setup', 'teardown')
    for callback in _callback_registrations(callbacks):
        for name in names:
            hook = _stored_callback_hook(callback, name)
            if hook is _MISSING:
                _check_callback_getter(callback, getattr_static(callback, name, _MISSING), ancestors=ancestors)
                _opaque_callback_inputs(callback, ancestors, (callback, caller, context, supplied))
            elif name in ('setup', 'teardown'):
                _check_scoring_inputs(hook, {}, 0, ancestors, {'estimator': None, 'context': None})
            else:
                _check_hook_metadata(hook)
                _check_task_hook(hook, ancestors, caller, context, {})
                if supplied:
                    _check_scoring_inputs(hook, {}, 2, ancestors, supplied)


def _check_propagated_fit_metadata(callbacks, fit_params):
    # A child routes its own fit parameters. Its aliases and end-hook
    # metadata need not appear in the parent's begin-hook delivery.
    if not fit_params:
        return
    for callback in callbacks:
        for name in ('on_fit_task_begin', 'on_fit_task_end'):
            hook = _stored_callback_hook(callback, name)
            positional = 2
            while type(hook) in (partial, MethodType):
                if type(hook) is partial:
                    positional += len(hook.args)
                    hook = hook.func
                else:
                    positional += 1
                    hook = hook.__func__
            if type(hook) is FunctionType:
                code = hook.__code__
                end = code.co_argcount + code.co_kwonlyargcount
                names = set(code.co_varnames[min(positional, code.co_argcount):end]) - {'X', 'y', 'fitted_estimator'}
                if code.co_flags & inspect.CO_VARKEYWORDS:
                    names.add(code.co_varnames[end + bool(code.co_flags & inspect.CO_VARARGS)])
                # A hook can observe whether a value was supplied without
                # accessing the object it carries. Truth tests and value
                # handoffs still expose the input to application code.
                reads = names.intersection(_lexical_reads(code, True)[1])
                if not any(_scoring_uses(code, key) for key in reads):
                    continue
            checks = _BENCHMARK_CHECKS.get()
            checks.expose(fit_params)
            for search in _supplied_argument_searches(fit_params):
                checks.uncertain(search, (fit_params,))
            return


def _estimator_exposes_model(item, *, fitted_only=False, ancestors=()):
    callbacks = _stored_field(item, '_skl_callbacks', None)
    if not fitted_only and callbacks is not None and (type(callbacks) not in (tuple, list) or len(callbacks) != 0):
        _check_callback_inputs(callbacks, (*ancestors, id(item)), caller=item)
        return True
    if _MODEL_OBSERVER.get():
        return True
    # An application response or score on a Pipeline can read any of its
    # steps, even through sklearn's native accuracy or passthrough scorer.
    methods = ('score', 'predict', 'decision_function', 'predict_proba', 'transform', 'fit', 'fit_transform')
    if fitted_only:
        methods = {name for group in _MODEL_RESPONSES.get() for name in group} - {'fit', 'fit_transform'}
    if type(item) is Pipeline:
        return any(name in vars(item) for name in methods)
    return issubclass(type(item), Pipeline) and any(
        getattr_static(item, name, _MISSING) is not getattr_static(Pipeline, name, _MISSING) for name in methods)


@lru_cache(maxsize=256)
def _scoring_super_calls(code):
    # A compiled zero-argument super().method(X) may load the lexical class
    # and self explicitly. Neither operand is passed to the benchmark as data.
    ops = _receiver_instructions(code)
    calls = []
    for index, op in enumerate(ops):
        if op.opname != 'LOAD_GLOBAL' or op.argval != 'super':
            continue
        j = index + 1
        implicit = ()
        if (j + 2 < len(ops) and ops[j].opname == 'LOAD_DEREF' and ops[j].argval == '__class__'
                and ops[j + 1].opname in ('LOAD_FAST', 'LOAD_FAST_BORROW') and ops[j + 2].opname == 'LOAD_SUPER_ATTR'
                and not ops[j + 2].arg & 2 and ops[j + 2].arg & 1):
            implicit = (ops[j].offset, ops[j + 1].offset)
            j += 2
        else:
            j += j < len(ops) and ops[j].opname == 'PRECALL'
            if (j + 1 >= len(ops) or ops[j].opname != 'CALL' or ops[j].arg != 0
                    or ops[j + 1].opname != 'LOAD_METHOD'):
                continue
            j += 1
        call = _receiver_call_end(ops, j + 1, keyword_call=True)
        if call is not None and ops[call].opname in ('CALL', 'CALL_KW'):
            previous = ops[call - 1 - (ops[call - 1].opname == 'PRECALL')]
            names = code.co_consts[previous.arg] if previous.opname == 'KW_NAMES' else ()
            if ops[call].opname == 'CALL_KW':
                if previous.opname != 'LOAD_CONST' or type(previous.argval) is not tuple:
                    continue
                names = previous.argval
            calls.append((ops[j].argval, implicit, ops[call].arg - len(names), names))
    return tuple(calls)


@lru_cache(maxsize=256)
def _local_key_sources(code):
    # A literal name membership test on the native local namespace reads
    # its keys only. Pytest uses this shape when formatting assertions.
    if ('locals' not in code.co_names or not code.co_flags & inspect.CO_OPTIMIZED
            or any(name in code.co_names for name in _LOCAL_NAMESPACE_READS if name != 'locals')):
        return ()
    ops = _receiver_instructions(code)
    sources = set()
    for i, op in enumerate(ops):
        if type(op.argval) is not str or op.argval != 'locals':
            continue
        start = i
        if op.opname == 'LOAD_GLOBAL':
            source = None
        elif op.opname in ('LOAD_ATTR', 'LOAD_METHOD') and i and ops[i - 1].opname == 'LOAD_GLOBAL':
            start -= 1
            source = ops[start].argval
        else:
            return ()
        key = start - 1
        if key >= 0 and ops[key].opname == 'PUSH_NULL':
            key -= 1
        call = i + 1
        if call < len(ops) and ops[call].opname in ('PUSH_NULL', 'PRECALL'):
            call += 1
        if (key < 0 or ops[key].opname != 'LOAD_CONST' or type(ops[key].argval) is not str
                or call + 1 >= len(ops) or ops[call].opname != 'CALL' or ops[call].arg != 0
                or ops[call + 1].opname != 'CONTAINS_OP'
                or any(step.is_jump_target for step in ops[key + 1:call + 2])):
            return ()
        sources.add(source)
    if any(op.opname in ('STORE_GLOBAL', 'DELETE_GLOBAL') and op.argval in sources for op in ops):
        return ()
    return tuple(sources)


def _reads_only_local_keys(function):
    sources = _local_key_sources(function.__code__)
    if not sources or type(function.__globals__) is not dict or type(function.__builtins__) is not dict:
        return False
    for source in sources:
        name = 'locals' if source is None else source
        value = function.__globals__.get(name, function.__builtins__.get(name))
        if source is not None:
            if type(value) is not ModuleType or value is not modules.get('builtins'):
                return False
            value = vars(value).get('locals')
        if value is not _BUILTIN_LOCALS:
            return False
    return True


def _identity_operand(ops, start, above=0):
    # Follow this particular load until identity consumes it on every path.
    # Only entries above it can be tested, discarded or passed to a call
    # while computing the other operand. Loops and unknown operations decline.
    limit = min(len(ops), start + 64)
    targets = None
    joined = {}
    pending = [(start, above)]
    while pending:
        i, above = pending.pop()
        if i >= limit:
            return False
        op = ops[i]
        name = op.opname
        if op.is_jump_target:
            if i in joined:
                if joined[i] != above:
                    return False
                continue
            joined[i] = above
        if name == 'IS_OP' and above <= 1:
            continue
        if name.startswith('POP_JUMP') and name.endswith(('_IF_NONE', '_IF_NOT_NONE')) and above == 0:
            continue
        if (name == 'JUMP_FORWARD' or name in ('JUMP_IF_FALSE_OR_POP', 'JUMP_IF_TRUE_OR_POP')
                or name.startswith('POP_JUMP') and name.endswith(('_IF_TRUE', '_IF_FALSE', '_IF_NONE', '_IF_NOT_NONE'))):
            if targets is None:
                targets = {ops[j].offset: j for j in range(start, limit)}
            target = targets.get(op.argval)
            if target is None or target <= i:
                return False
            if name == 'JUMP_FORWARD':
                pending.append((target, above))
                continue
            if above < 1:
                return False
            pending.append((target, above + stack_effect(op.opcode, op.arg, jump=True)))
            above += stack_effect(op.opcode, op.arg, jump=False)
        else:
            above = _stack_above(op, above)
            if above is None:
                return False
        pending.append((i + 1, above))
    return True


def _stack_above(op, above):
    # Track the entries above a selected value. An unknown operation or
    # one that could consume the value ends the proof of exclusive use.
    name = op.opname
    if name in ('PUSH_NULL', 'LOAD_CONST', 'LOAD_SMALL_INT', 'LOAD_FAST', 'LOAD_FAST_CHECK',
                'LOAD_FAST_BORROW', 'LOAD_DEREF', 'LOAD_GLOBAL', 'LOAD_FAST_LOAD_FAST',
                'LOAD_FAST_BORROW_LOAD_FAST_BORROW'):
        return above + stack_effect(op.opcode, op.arg)
    if name in ('COPY', 'SWAP', 'POP_TOP', 'TO_BOOL', 'LOAD_ATTR', 'LOAD_METHOD'):
        if above < (op.arg if name in ('COPY', 'SWAP') else 1):
            return None
        return above + stack_effect(op.opcode, op.arg)
    if name in ('KW_NAMES', 'PRECALL'):
        # Count the arguments at CALL even where Python 3.11 splits its effect.
        return above
    if name in ('CALL', 'CALL_KW'):
        required = 2 + op.arg + (name == 'CALL_KW')
        return above + 1 - required if above >= required else None
    if name in ('BINARY_OP', 'BINARY_SUBSCR', 'BINARY_SLICE', 'COMPARE_OP', 'CONTAINS_OP',
                'IS_OP', 'UNARY_NEGATIVE', 'UNARY_INVERT', 'UNARY_NOT', 'UNARY_POSITIVE',
                'BUILD_LIST', 'BUILD_TUPLE', 'BUILD_SET', 'BUILD_SLICE', 'BUILD_MAP',
                'BUILD_CONST_KEY_MAP', 'BUILD_STRING', 'FORMAT_VALUE', 'CONVERT_VALUE',
                'FORMAT_SIMPLE', 'FORMAT_WITH_SPEC'):
        # These operations consume their topmost operands and produce one result.
        delta = stack_effect(op.opcode, op.arg)
        return above + delta if above >= 1 - delta else None
    return None


@lru_cache(maxsize=256)
def _scoring_uses(code, argument, aliases=(), implicit=(), *, score_sites=False, key_only_locals=False,
                  partial_calls=()):
    # Qualify only uninterrupted, literal selections from this binding. A
    # saved method, alias or handoff leaves its receiver available as data.
    uses = set()
    observed = False
    for body in _lexical_reads(code, True)[2]:
        if body is not code and argument not in body.co_freevars:
            continue
        if not (body is code and key_only_locals) and any(name in body.co_names for name in _LOCAL_NAMESPACE_READS):
            uses.add(((), None, 0, ()))
        ops = _receiver_instructions(body)
        cells = _closure_load_offsets(body)
        rebound_after, rebound_path = len(ops), ()
        for index, op in enumerate(ops):
            if op.offset in cells:
                continue
            if not (op.opname.startswith('LOAD_FAST') or op.opname in (
                    'LOAD_DEREF', 'LOAD_CLASSDEREF', 'LOAD_FROM_DICT_OR_DEREF', 'LOAD_NAME')
                    or op.opname.endswith(('_LOAD_FAST', '_LOAD_FAST_BORROW'))):
                continue
            name = op.argval
            if type(name) is tuple:
                if op.opname.startswith('LOAD_FAST') and argument in name[:-1]:
                    observed = True
                    # A paired load can put the model and its locally
                    # imported type on the stack in one instruction.
                    if body is code and op.offset in implicit and name[-1] != argument:
                        continue
                    if len(name) != 2 or not _identity_operand(ops, index + 1, above=1):
                        uses.add(((), None, 0, ()))
                name = name[-1]
            if name != argument:
                continue
            observed = True
            if body is code and op.offset in implicit:
                continue
            start, marker = index + 1, index - 1
            path = rebound_path if index > rebound_after else ()
            if body is code and aliases and partial_calls:
                # A verified partial retains its first argument. Follow
                # calls and transfers of the resulting callable.
                for offset, end, outer, selection in partial_calls:
                    if op.offset == offset:
                        start, marker = end, outer
                        path += selection
                        break
                if (start != index + 1 and start < len(ops) and ops[start].opname == 'STORE_FAST'
                        and ops[start].argval == argument and not ops[start].is_jump_target):
                    if not path:
                        continue
                    # winner = partial(winner.predict) changes later reads
                    # to method reads only along a single, unbroken path.
                    if not code.co_exceptiontable and not any(
                            step.is_jump_target or step.opcode in hasjabs + hasjrel
                            or step.opname.startswith(('STORE_FAST', 'DELETE_FAST', 'LOAD_FAST_AND_CLEAR'))
                            and (step.argval == argument or type(step.argval) is tuple)
                            for step in ops[start + 1:]):
                        rebound_after, rebound_path = start, path
                        continue
            _collect_selected_uses(uses, body, ops, start, argument, marker, path=path, aliases=aliases,
                                   implicit=implicit, score_sites=score_sites,
                                   partial_calls=partial_calls if body is code else (),
                                   key_only_locals=body is code and key_only_locals)
    return uses if observed else {((), None, 0, ())}


def _collect_selected_uses(uses, body, ops, j, argument, marker, *, path=(), aliases=(), implicit=(),
                           score_sites=False, key_only_locals=False, partial_calls=()):
    # Follow the selected value and each binding it acquires. Calling one
    # copy does not consume the other copy retained by a sibling metric.
    operation = call = None
    while j < len(ops):
        step = ops[j]
        if step.opname in ('LOAD_ATTR', 'LOAD_METHOD'):
            if step.opname == 'LOAD_METHOD' or version_info >= (3, 12) and step.arg & 1:
                call = _receiver_call_end(ops, j + 1, keyword_call=True)
                if call is not None:
                    operation = step.argval
                break
            path += (('field', step.argval),)
            j += 1
        elif (step.opname in ('LOAD_CONST', 'LOAD_SMALL_INT') and type(step.argval) in (int, str)
              and j + 1 < len(ops) and (ops[j + 1].opname == 'BINARY_SUBSCR'
              or ops[j + 1].opname == 'BINARY_OP' and ops[j + 1].argrepr == '[]')):
            path += (('key', step.argval),)
            j += 2
        elif step.opname in ('COPY', 'STORE_FAST', 'STORE_DEREF', 'STORE_GLOBAL', 'STORE_NAME'):
            copied = step.opname == 'COPY'
            if copied:
                if step.arg != 1 or j + 1 == len(ops) or ops[j + 1].is_jump_target:
                    uses.add((path, None, 0, ()))
                    return
                j += 1
                step = ops[j]
            target = step.argval
            cycle = target == argument or target in aliases
            if not _local_store(body, step) or cycle:
                uses.add((path, None, 0, ()))
                # A published method also gives its consumer the receiver.
                if path and path[-1][0] == 'field' and path[-1][1] in _SCORING_RESPONSES:
                    uses.add((path[:-1], None, 0, ()))
            reads = ()
            if (not cycle and step.opname in ('STORE_FAST', 'STORE_DEREF')
                    and target in _lexical_reads(body, True)[1]):
                follow = not path or path[-1][0] == 'field' and (
                    path[-1][1] == 'best_estimator_' or path[-1][1] in _SCORING_RESPONSES)
                reads = _scoring_uses(body, target, (*aliases, argument), implicit,
                                      score_sites=score_sites, key_only_locals=key_only_locals,
                                      partial_calls=partial_calls if follow else ())
                for suffix, method, count, names in reads:
                    uses.add(_selected_call(path + suffix, method, count, names))
            if path and not copied and not reads:
                # An identity test consumes no model operations, but the
                # descriptor or subscript that produced it still ran.
                uses.add((path, None, 0, ()))
            if not copied or step.opname not in ('STORE_FAST', 'STORE_DEREF', 'STORE_GLOBAL', 'STORE_NAME'):
                return
            j += 1
        else:
            break
    if not path and _identity_operand(ops, j):
        return
    if operation is None and call is None:
        # CALL consumes an argument as well as a callable. The NULL
        # stack marker identifies a directly invoked local callable.
        if version_info >= (3, 13):
            marker = j
        if 0 <= marker < len(ops) and ops[marker].opname == 'PUSH_NULL':
            call = _receiver_call_end(ops, j + (marker == j), keyword_call=True)
            if call is not None:
                operation = '__call__'
    # A direct provider call replaces the same defaults as the real
    # invocation. Its explicit arguments have their own binding reads.
    positional, keywords = 0, ()
    if call is not None and ops[call].opname in ('CALL', 'CALL_KW'):
        previous = call - 1 - (ops[call - 1].opname == 'PRECALL')
        if ops[previous].opname == 'KW_NAMES':
            keywords = body.co_consts[ops[previous].arg]
        elif ops[call].opname == 'CALL_KW':
            if ops[previous].opname != 'LOAD_CONST' or type(ops[previous].argval) is not tuple:
                uses.add((path, None, 0, ()))
                return
            keywords = ops[previous].argval
        positional = ops[call].arg - len(keywords)
        if score_sites and operation == 'score':
            operation = operation, body, ops[call].offset
    uses.add(_selected_call(path, operation, positional, keywords))


def _selected_call(path, operation, positional, keywords):
    if (operation == '__call__' and path and path[-1][0] == 'field'
            and path[-1][1] in _SCORING_RESPONSES):
        return path[:-1], path[-1][1], positional, keywords
    return path, operation, positional, keywords


_SCORING_RESPONSES = ('predict', 'predict_proba', 'predict_log_proba', 'decision_function',
                      'transform', 'inverse_transform', 'score', 'score_samples')


def _nonnull_score_inputs(function, site, count, names, bindings, array_target):
    # Pipeline and metadata routing omit None. A keyword name on its own
    # cannot show that a score call displaces the final estimator's default.
    body, offset = site
    if body is not function.__code__:
        return ()
    ops = _scoring_grid_instructions(body)
    end = next(i for i, op in enumerate(ops) if op.offset == offset)
    end -= ops[end - 1].opname == 'PRECALL'
    end -= bool(names)
    overwritten = {op.argval for op in ops if op.opname in ('STORE_FAST', 'DELETE_FAST', 'STORE_DEREF', 'DELETE_DEREF')}
    proven = []
    for i in reversed(range(count + len(names))):
        first, depth = end, 0
        while first and depth < 1:
            first -= 1
            op = ops[first]
            if op.is_jump_target or op.opcode in hasjabs + hasjrel:
                return tuple(proven)
            depth += stack_effect(op.opcode, op.arg, jump=False)
        if depth != 1:
            break
        part, end = ops[first:end], first
        name = names[i - count] if i >= count else ('sample_weight' if i == 2 else None)
        if name is None:
            continue
        last = part[-1]
        if last.opname in ('BUILD_LIST', 'BUILD_TUPLE', 'BUILD_MAP', 'BUILD_SET'):
            proven.append(name)
        elif len(part) == 1:
            value, _ = _scoring_operand(part, 1, bindings)
            if last.opname in ('LOAD_CONST', 'LOAD_SMALL_INT') or last.argval not in overwritten:
                if (value is not _MISSING and value is not None or array_target is not None
                        and last.opname in ('LOAD_FAST', 'LOAD_FAST_BORROW') and last.argval == array_target):
                    proven.append(name)
        elif (array_target is not None and array_target not in overwritten and last.opname == 'CALL' and last.arg == 1
              and type(function.__globals__) is dict):
            # NumPy's ones_like on the native numeric fold labels returns an
            # array. A subclass can override __array_function__ and return None.
            expr = [op for op in part if op.opname not in ('PRECALL', 'PUSH_NULL')]
            if (len(expr) == 4 and expr[0].opname == 'LOAD_GLOBAL' and function.__globals__.get(expr[0].argval) is np
                    and expr[1].opname in ('LOAD_ATTR', 'LOAD_METHOD') and expr[1].argval == 'ones_like'
                    and expr[2].opname in ('LOAD_FAST', 'LOAD_FAST_BORROW') and expr[2].argval == array_target
                    and type(fn := vars(np).get('ones_like')) is _ARRAY_FUNCTION and _numpy_array_function(fn)
                    and fn._implementation.__name__ == 'ones_like'):
                proven.append(name)
    return tuple(proven)


def _scoring_field(value, name):
    # Use actual Python lookup precedence for instance dictionaries, slots
    # and simple backed properties. Unknown lookup can run application code.
    mro = type.__dict__['__mro__'].__get__(type(value))
    lookup = _mro_field(mro, '__getattribute__')
    if name.startswith('__'):
        return _MISSING
    if lookup is not object.__getattribute__:
        # A numeric sample weight may carry a benchmark in an ordinary
        # instance field. A custom getter or a class descriptor is opaque.
        if (lookup is not float.__getattribute__ or not any(base is float for base in mro)
                or _mro_field(mro, name) is not _MISSING):
            return _MISSING
    state = _instance_parameter_dict(value, mro)
    if type(state) is dict:
        # A sibling fold can install or remove native callback metadata
        # while we inspect a shared predictor. Check and read one snapshot.
        state = state.copy()
        if all(type(key) is str for key in state):
            return _passive_parameter_field(value, name, mro, state)
    return _MISSING


@lru_cache(maxsize=128)
def _scoring_projection(code):
    # A property such as Pipeline.classes_ can return a stored member
    # through a series of plain fields and literal indices.
    ops = [op for op in _receiver_instructions(code) if op.opname not in ('RESUME', 'NOP', 'EXTENDED_ARG')]
    if (not code.co_argcount or code.co_exceptiontable or not ops or ops[-1].opname != 'RETURN_VALUE'
            or ops[0].opname not in ('LOAD_FAST', 'LOAD_FAST_BORROW') or ops[0].argval != code.co_varnames[0]):
        return None
    uses = _scoring_uses(code, code.co_varnames[0])
    if len(uses) == 1:
        path, operation, _, _ = next(iter(uses))
        if operation is None and path and len(ops) == 2 + sum(1 + (kind == 'key') for kind, _ in path):
            return path
    return None


def _forward_transform(rows, *, provider):
    return provider(rows)


def _declared_transform_provider(function, mapping):
    # An exact handoff of the rows to a declared provider is already
    # checked by the configured provider traversal, including get_params
    # and its retained searches. A second pass as an opaque metric would
    # discard its whole-step replacement proof on Python 3.11.
    if type(function) is not FunctionType or not mapping or len(mapping) != 1:
        return False
    code = function.__code__
    if (code.co_argcount != 1 or code.co_kwonlyargcount != 1 or code.co_exceptiontable
            or code.co_code != _forward_transform.__code__.co_code):
        return False
    provider = mapping.get(code.co_varnames[1])
    call = _application_call(provider)
    if type(call) is not MethodType or call.__self__ is not provider or type(call.__func__) is not FunctionType:
        return False
    # A stored search describes only the declared parameters. An independent
    # comparison in the call itself must go through ordinary scoring checks.
    method = call.__func__
    body = method.__code__
    if (body.co_argcount != 2 or body.co_kwonlyargcount or body.co_freevars or method.__defaults__
            or body.co_names != ('get_params',) or body.co_exceptiontable):
        return False
    reads, opaque = _provider_member_reads(body)
    return (not opaque and tuple(reads) == ('get_params',)
            and getattr_static(provider, 'get_params', _MISSING) is not _MISSING
            and next(_supplied_argument_searches(provider), None) is not None)


def _configured_transform_functions(receiver, layers, operation):
    if operation not in ('transform', 'inverse_transform'):
        return None
    field = 'func' if operation == 'transform' else 'inverse_func'
    if not _native_transformer_type(type(receiver)) or not _native_transform_dispatch(receiver):
        return None
    # Keep the same native dispatch qualifications as _check_scoring_transformer.
    for validate in _field_choices(receiver, 'validate', layers)[0]:
        if type(validate) is not bool or validate and any(
                type(value) is not bool for value in _field_choices(receiver, 'accept_sparse', layers)[0]):
            return None
    if any(type(value) not in (str, type(None)) for value in _field_choices(receiver, 'feature_names_out', layers)[0]):
        return None
    # Preserve sampling weights on the search. Inspection only needs each
    # identity once and need not retain the Cartesian product.
    choices = {id(fn): fn for fn in _field_choices(receiver, field, layers)[0]}.values()
    keyword_field = 'kw_args' if operation == 'transform' else 'inv_kw_args'
    mappings = {id(kw): kw for kw in _field_choices(receiver, keyword_field, layers)[0]}.values()
    if (any(mapping is not None and (type(mapping) is not dict or any(type(key) is not str for key in mapping))
            for mapping in mappings) or any(_callable_factory(fn) is not None for fn in choices)):
        return None
    return ((fn, mapping) for fn in choices for mapping in mappings)


def _scoring_path(value, path, operation, positional, keywords, active, binding, score_inputs, configured):
    if not configured or value is not configured[0]:
        yield from _scoring_objects(value, path, operation, positional, keywords, active, binding, score_inputs)
        return
    for receiver, suffix, layers in _candidate_path_layers(value, configured[1], path):
        if not suffix and (functions := _configured_transform_functions(receiver, layers, operation)) is not None:
            # A nested setter changes the function on the future clone.
            # Bind the selected callback to its rows without calling the
            # transformer's setter or inspecting a displaced default.
            for function, mapping in functions:
                if function is None:
                    function = vars(modules[FunctionTransformer.__module__]).get('_identity', _MISSING)
                if not _declared_transform_provider(function, mapping):
                    yield from _scoring_transformers(function, mapping or {}, 1, None, active)
            continue
        yield from _scoring_objects(receiver, suffix, operation, positional, keywords, active, binding, score_inputs,
                                    configured=(receiver, layers))
        if path:
            for installed in _candidate_path_values(layers):
                yield from _scoring_objects(installed, (), operation, positional, keywords, active, binding, score_inputs)


def _scoring_objects(value, path, operation, positional, keywords, active, binding=None, score_inputs=(),
                     *, configured=None):
    # A directly called Python provider has the same binding rules as the
    # metric. Physical container lookups and ordinary fields select its
    # actual receiver. Unknown dispatch exposes the stored input as a whole.
    for index, (kind, name) in enumerate((*path, ('call', operation))):
        if (kind == 'field' and name == 'named_steps' and issubclass(type(value), Pipeline)
                and getattr_static(value, name, None) is _PIPELINE_NAMED_STEPS
                and getattr_static(type(value), '__getattribute__') is object.__getattribute__):
            steps = _scoring_field(value, 'steps')
            if type(steps) in (tuple, list) and all(type(row) in (tuple, list) and len(row) == 2
                                                     and type(row[0]) is str for row in steps):
                value = dict(steps)
                continue
        if (kind == 'field' and index + 1 == len(path) and operation is None and name in _SCORING_RESPONSES
                and _native_search_type(value)
                and _native_step_method(value, name, 'BaseSearchCV', modules[BaseSearchCV.__module__])):
            # Saving a bound prediction for partial() uses the fitted
            # winner even if a future fit has a different pending grid.
            yield value, name
            return
        if issubclass(type(value), (BaseSearchCV, FunctionTransformer)) and kind == 'field':
            # A literal read selects the live field itself. This covers
            # fitted results and a transformer's public keyword mapping.
            member = _scoring_field(value, name)
            if member is not _MISSING:
                value = member
                continue
            # These two public search properties delegate to the fitted
            # winner. Qualify the installed getters without calling them.
            prop = getattr_static(value, name, _MISSING)
            if (_native_search_type(value) and name in ('classes_', 'n_features_in_')
                    and type(prop) is property and type(prop.fget) is FunctionType
                    and prop.fget.__globals__ is vars(modules[BaseSearchCV.__module__])
                    and prop.fget.__code__.co_qualname == 'BaseSearchCV.' + name
                    and (winner := _scoring_field(value, 'best_estimator_')) is not _MISSING
                    and id(value) not in active):
                yield from _scoring_objects(winner, path[index:], operation, positional, keywords,
                                            (*active, id(value)), score_inputs=score_inputs)
                return
            if type(prop) is property and type(prop.fget) is FunctionType:
                # A computed application property can itself access another
                # stored search. Also retain the enclosing opaque fallback.
                yield from _scoring_transformers(MethodType(prop.fget, value), {}, 0, None, active,
                                                 configured=configured)
            elif _data_descriptor(prop):
                yield from _scoring_objects(prop, (), None, 0, (), active)
        if issubclass(type(value), (BaseSearchCV, FunctionTransformer)):
            if kind == 'call' and name == 'score' and issubclass(type(value), BaseSearchCV):
                yield value, (name, positional, keywords, *score_inputs)
            else:
                yield value, name if kind == 'call' else None
            return
        if id(type(value)) in _GRID_ATOMS:
            return
        if (kind == 'field' and operation is None and name in _SCORING_RESPONSES
                and issubclass(type(value), BaseEstimator)):
            # A method passed to a helper (for example partial) remains a
            # fitted response even if the eventual arguments are unknown.
            yield value, name
        if kind == 'key':
            selected, _ = next(_selected_fitted_members(value, (((name,), None),)))
            if selected is value:
                break
            value = selected
            continue
        if kind == 'call' and name == '__call__':
            yield from _scoring_transformers(value, dict.fromkeys(keywords), positional, None, active,
                                             configured=configured)
            return
        if kind == 'call' and name == 'append' and type(value) in (list, deque):
            # Appending an observation does not invoke the stored rows.
            return
        if kind == 'call' and name in _SCORING_RESPONSES and issubclass(type(value), BaseEstimator):
            # A fitted composition dispatches to its live members. Application
            # response methods can additionally retain independent scorer inputs.
            yield value, (name, positional, keywords, *score_inputs)
            stock = _fitted_base(type(value))
            if (_scoring_field(value, name) is _MISSING and
                    (_inherits_stock_methods(type(value), _stock_class(type(value))) or stock is not None and
                     _native_step_method(value, name, stock.__name__, modules[stock.__module__]))):
                return
        if name is None or name.startswith('__'):
            break
        if getattr_static(type(value), '__getattribute__', None) is not object.__getattribute__:
            if kind == 'field' and (member := _scoring_field(value, name)) is not _MISSING:
                value = member
                continue
            break
        member = _stored_field(value, name, _MISSING)
        if member is _MISSING:
            if (kind == 'field' and issubclass(type(value), FrozenEstimator) and id(value) not in active
                    and name not in ('fit_predict', 'fit_transform')
                    and getattr_static(type(value), '__getattr__', None) is _native_frozen_method('__getattr__')
                    and (predictor := _scoring_field(value, 'estimator')) is not _MISSING):
                yield from _scoring_objects(predictor, path[index:], operation, positional, keywords,
                                            (*active, id(value)), score_inputs=score_inputs)
                return
            break
        if getattr_static(type(member), '__get__', _MISSING) is not _MISSING:
            declared = _mro_field(type.__dict__['__mro__'].__get__(type(value)), name)
            if declared is member:
                if type(member) is FunctionType:
                    member = MethodType(member, value)
                elif type(member) is staticmethod:
                    member = member.__func__
                elif type(member) is classmethod:
                    member = MethodType(member.__func__, type(value))
                elif kind == 'field' and type(member) in (property, cached_property):
                    getter = member.fget if type(member) is property else member.func
                    if type(getter) is not FunctionType:
                        _check_callback_operation(getter, value, ())
                        break
                    visit = id(value), name
                    if visit not in active:
                        projection = _scoring_projection(getter.__code__)
                        if projection is not None:
                            yield from _scoring_path(value, (*projection, *path[index + 1:]), operation,
                                                     positional, keywords, (*active, visit), None, score_inputs,
                                                     configured)
                            return
                        yield from _scoring_transformers(MethodType(getter, value), {}, 0, None,
                                                         (*active, visit), configured=configured)
                    break
                else:
                    break
        value = member
        if kind == 'call':
            yield from _scoring_transformers(value, dict.fromkeys(keywords), positional, None, active,
                                             configured=configured)
            return
    scopes = {}
    if binding is not None:
        source, function, local = binding
        paths = _receiver_class_paths(function.__code__, local, native_lookup=_native_class_lookup(function),
                                      callable_input=type(source) in (FunctionType, MethodType, partial))
        _record_class_inputs(source, paths, scopes)
    # Only a direct estimator response was handled above. An unresolved
    # lookup can expose a different fitted model, even when the container
    # is itself an estimator (for example, a mapping with get or values).
    response_inputs = not (kind == 'call' and name in _SCORING_RESPONSES
                           and issubclass(type(value), BaseEstimator))
    # Python creates fresh bound methods for the same function and receiver.
    exposed = binding is None or id(value) in scopes
    empty = _EMPTY_SCORING_INPUTS.get()
    cache_key = None
    if empty is not None:
        retained = () if exposed else tuple(scopes.values())
        identity = (id(value.__self__), id(value.__func__)) if type(value) is MethodType else id(value)
        cache_key = (identity, exposed, frozenset(map(id, retained)), response_inputs)
        if cache_key in empty:
            return
        if response_inputs and ('receiver', cache_key) in empty:
            # A completed walk found only this estimator. Its response
            # still has to be checked in the current caller's context.
            yield empty['receiver', cache_key][2], None
            return
        if (not exposed and type(value) is MethodType and id(owner := value.__self__) in scopes
                and (id(owner), True, frozenset(), response_inputs) in empty and issubclass(type(owner), BaseEstimator)
                and not issubclass(type(owner), (_RUNTIME_STORAGE + (FrozenEstimator, BaseSearchCV, FunctionTransformer)))
                and type(function := value.__func__) is FunctionType and type(function.__name__) is str
                and _mro_field(type.__dict__['__mro__'].__get__(type(owner)), function.__name__) is function):
            # The receiver's completed, class-exposed walk included this
            # physical class function and all its stored bindings. An exact
            # bound method holds only these two objects. Its own fold transfer
            # (if any) must still be inspected on this method's identity.
            for root in _transferred_roots(value, False):
                if issubclass(type(root), (BaseSearchCV, FunctionTransformer)):
                    yield root, None
            return
    receiver = None
    for root in _fit_objects_in_storage([value], False, future=False, capabilities=True,
                                        find_transformers=True, scoring_inputs=True, selected_scopes=scopes,
                                        class_exposed=exposed, response_inputs=response_inputs):
        if issubclass(type(root), BaseEstimator):
            if (cache_key is not None and response_inputs and receiver is None
                    and (root is value or type(value) is MethodType and root is value.__self__)
                    and not issubclass(type(root), (BaseSearchCV, FrozenEstimator, FunctionTransformer))):
                receiver = root
            else:
                cache_key = None
            yield root, None
    if cache_key is not None:
        if receiver is None:
            empty[cache_key] = value, retained
        else:
            empty['receiver', cache_key] = value, retained, receiver


def _native_bound_operation(method, stock=None):
    receiver, function = method.__self__, method.__func__
    if type(function) is not FunctionType:
        return None
    if stock is None:
        if not issubclass(type(receiver), (BaseSearchCV, FunctionTransformer)):
            return None
        stock = BaseSearchCV if issubclass(type(receiver), BaseSearchCV) else FunctionTransformer
    name = function.__name__
    stored = getattr_static(receiver, name, _MISSING) if type(name) is str else _MISSING
    descriptor = getattr(modules.get('sklearn.utils._available_if'), '_AvailableIfDescriptor', None)
    if type(stored) is descriptor:
        stored = _stored_field(stored, 'fn')
    if function is stored and _native_step_method(receiver, name, stock.__name__, modules[stock.__module__]):
        return name
    return None


def _saved_native_response(value):
    while type(value) is partial:
        value = value.func
    if type(value) is not MethodType:
        return False
    kind = type(value.__self__)
    if _native_search_type(value.__self__):
        return _native_bound_operation(value) in _SCORING_RESPONSES
    return _stock_class(kind) is kind and _native_bound_operation(value, kind) in _SCORING_RESPONSES


def _native_partial(value):
    return (issubclass(type(value), partial)
            and getattr_static(type(value), '__call__', None) is partial.__call__)


def _application_call(receiver):
    # Resolve normal Python special-method binding without invoking an
    # application's descriptor. Preserve any pre-bound metric arguments.
    if type(receiver) is _CACHED_FUNCTION:
        target = _cached_function(get_referents(receiver))
        return None if target is _MISSING else target
    call = getattr_static(type(receiver), '__call__', None)
    if type(call) is staticmethod:
        return call.__func__
    if callable(call) and getattr_static(type(call), '__get__', _MISSING) is _MISSING:
        return call
    if type(call) is classmethod:
        receiver, call = type(receiver), call.__func__
    bound = call if type(call) is partialmethod else None
    if bound is not None:
        call = bound.func
    if type(call) is staticmethod:
        receiver, call = None, call.__func__
    elif type(call) is classmethod:
        receiver, call = type(receiver), call.__func__
    if type(call) not in (FunctionType, partial, _CACHED_FUNCTION):
        return None
    target = call if receiver is None else MethodType(call, receiver)
    return target if bound is None else partial(target, *bound.args, **bound.keywords)


_PARTIAL_PLACEHOLDER = getattr(modules['functools'], 'Placeholder', None)


def _partial_slots(bound):
    if _PARTIAL_PLACEHOLDER is None:
        return ()
    return tuple(i for i, value in enumerate(bound) if value is _PARTIAL_PLACEHOLDER)


def _partial_inputs(bound, leading, positional):
    # Supply existing arguments first. Any remaining holes stand for
    # native inputs, which must not be counted again at the end of *args.
    slots = _partial_slots(bound)
    if not slots:
        return (*bound, *leading), positional
    merged = list(bound)
    for index, value in zip(slots, leading):
        merged[index] = value
    consumed = max(0, len(slots) - len(leading))
    return (*merged, *leading[len(slots):]), max(0, positional - consumed)


def _scoring_bindings(function, leading, positional, arguments):
    # Both inspection paths must see keyword-only defaults and the
    # dictionary of extra keywords under the names used by the metric.
    code = function.__code__
    names = code.co_varnames
    bindings = dict(_stored_function_bindings(function))
    # The native labels and predictions replace positional defaults.
    for name in names[:min(code.co_argcount, len(leading) + positional)]:
        bindings.pop(name, None)
    bindings.update(zip(names[:code.co_argcount], leading))
    declared = names[:code.co_argcount + code.co_kwonlyargcount]
    if code.co_flags & inspect.CO_VARARGS and len(leading) > code.co_argcount:
        # Native inputs follow the pre-bound entries in *args. Keep their
        # slots so that negative indices select the same object at fit time.
        bindings[names[len(declared)]] = tuple(leading[code.co_argcount:]) + (None,) * positional
    extra = (names[len(declared) + bool(code.co_flags & inspect.CO_VARARGS)]
             if code.co_flags & inspect.CO_VARKEYWORDS else None)
    trailing = {}
    keyword_names = declared[code.co_posonlyargcount:]
    for name, value in arguments.items():
        if name in keyword_names:
            bindings[name] = value
        elif extra:
            trailing[name] = value
    if trailing:
        bindings[extra] = trailing
    return bindings


class _RoutedScore:
    # Keep distinct calls separate without hashing or comparing their
    # application-supplied metadata during inspection.
    __slots__ = ('arguments', 'target')

    def __init__(self, arguments, target=_MISSING):
        self.arguments = arguments
        self.target = target


def _fitted_search_scorer(search):
    scorer = _stored_field(search, 'scorer_')
    if issubclass(type(scorer), dict) and _stored_field(search, 'multimetric_') is True:
        selected = _step_name(_stored_field(search, 'refit'))
        if selected is not _MISSING:
            for key, metric in dict.items(scorer):
                if _step_name(key) == selected:
                    return metric
    return scorer


def _routed_score_inputs(search, bound):
    # A verified native scorer receives the requested destination names,
    # including aliases. Otherwise inspect the whole supplied payload.
    # Inspection can precede installation of the submitter's sklearn
    # configuration in a worker. Only enabled routing can deliver extra
    # score keywords, so inspect that possible delivery in either context.
    if (not _native_search_type(search)
            or not _native_step_method(search, 'get_metadata_routing', 'BaseSearchCV', modules[BaseSearchCV.__module__])):
        return None
    scorer = _fitted_search_scorer(search)
    module = modules.get('sklearn.metrics._scorer')
    if module is None:
        return None
    passthrough = (type(scorer) is vars(module).get('_PassthroughScorer')
                   and _native_step_method(scorer, '__call__', '_PassthroughScorer', module))
    if not passthrough and (type(scorer) is not vars(module).get('_Scorer')
                            or not _native_step_method(scorer, '_score', '_Scorer', module)):
        return None
    # BaseSearchCV.score binds X and y first. Its live scoring parameter
    # determines routing, while the fitted scorer consumes the result.
    # A multimetric router passes source names on to the selected scorer.
    live = _stored_field(search, 'scoring')
    extras = tuple(k for k, v in bound.items() if k not in ('X', 'y') and v is not None)
    if passthrough and 'y' in bound and not _numeric_operand(bound['y'], set()):
        return None
    if live is None and passthrough:
        routes = _score_aliases(_stored_field(search, 'estimator'), extras)
    elif type(live) is vars(module).get('_Scorer') and not passthrough:
        routes = _score_aliases(live, extras)
    elif type(live) is dict and all(type(s) in (str, type(scorer)) for s in tuple(live.values())):
        routes = tuple((key, key) for key in extras)
    else:
        return None
    routed = {key: bound[source] for key, source in routes}
    sources = {source for _, source in routes}
    if not _numeric_operand({k: v for k, v in bound.items() if k not in sources and k != 'y'}, set()):
        return None
    return _RoutedScore(routed, bound.get('y', _MISSING))


def _scoring_transformers(function, keywords, positional, supplied, active=(), leading=(), *, array_target=False,
                          routing=None, discarded_response=False, configured=None):
    # A native make_scorer metric receives its own stored arguments. These
    # survive replacements on the evaluated estimator. Bind the callable's
    # real inputs without consulting a signature or executing a getter.
    sources = [keywords] if supplied is None else [supplied, keywords]
    expanded = {}
    while type(function) is not FunctionType and id(function) not in expanded:
        expanded[id(function)] = function
        if _native_partial(function):
            leading, positional = _partial_inputs(partial.args.__get__(function), leading, positional)
            sources.append(partial.keywords.__get__(function))
            function = partial.func.__get__(function)
        elif type(function) is MethodType:
            receiver = function.__self__
            name = _native_bound_operation(function)
            if (type(receiver) is Pipeline and supplied is None and len(leading) <= 1
                    and _numeric_operand(leading, set()) and type(keywords) is dict
                    and all(type(key) is str and value is None for key, value in keywords.items())
                    and all(type(source) is dict and _numeric_operand(source, set())
                            and source.keys() <= {'X'} for source in sources[1:])
                    and (response := _native_bound_operation(function, Pipeline)) in _SCORING_RESPONSES):
                # A saved native response delegates exactly like an inline
                # call. Inspect the fitted steps, not training-only branches
                # of library helpers shared between fit and prediction.
                keys = tuple(dict.fromkeys(key for source in sources for key in source))
                yield receiver, (response, positional + len(leading), keys)
                return
            function = function.__func__
            if name is not None:
                # A saved fit (possibly inside partial) can appear to the
                # calling hook as self.run(...). Its native dispatch does
                # not certify the receiver's live grid or callable refit.
                if (name == 'fit' and issubclass(type(receiver), BaseSearchCV)
                        and (checks := _BENCHMARK_CHECKS.get()) is not None):
                    checks.uncertain(receiver, (sources, leading))
                elif (name in _SCORING_RESPONSES
                      and (leading or len(sources) > 1 or type(keywords) is not dict or keywords)
                      and (checks := _BENCHMARK_CHECKS.get()) is not None):
                    # A saved search response can forward bound rows to
                    # its fitted winner or metadata to its fitted scorer.
                    # Arguments supplied at the call override partials.
                    if all(issubclass(type(source), dict) and all(type(k) is str for k in dict.keys(source))
                           for source in sources):
                        bound = {k: v for source in reversed(sources) for k, v in dict.items(source)}
                    else:
                        bound = sources
                    inputs = (leading, bound)
                    # Even a scalar keyword can displace a metric's default
                    # benchmark. Preserve that binding before skipping numbers.
                    if name == 'score' and type(bound) is dict and bound and _numeric_operand(leading, set()):
                        routed = _routed_score_inputs(receiver, bound)
                        if routed is not None:
                            keys = tuple(bound)
                            yield receiver, (name, positional + len(leading), keys, keys, True, routed)
                            return
                    if not _numeric_operand(inputs, set()):
                        checks.expose(inputs)
                        checks.retain_wrappers(list(inputs), members=True)
                        for search in _supplied_argument_searches(inputs):
                            checks.uncertain(search, inputs)
                            yield search, None
                yield receiver, name
                return
            leading = (receiver, *leading)
        else:
            call = _application_call(function)
            if call is None:
                break
            function = call
    if type(function) is not FunctionType or any(
            not issubclass(type(source), dict) or any(type(key) is not str for key in dict.keys(source))
            for source in sources):
        checks = _BENCHMARK_CHECKS.get()
        if checks is not None:
            checks.expose((function, sources, leading))
            descriptor = getattr_static(type(function), '__call__', None)
            if type(descriptor) in (property, cached_property) or type(
                    getattr_static(type(descriptor), '__get__', None)) is FunctionType:
                # A descriptor can return a metric that fits a supplied
                # model. Do not call it during inspection.
                checks.retain_wrappers([function, sources, leading], members=True)
        for item, operation in _scoring_objects([function, sources, leading], (), None, 0, (), active):
            if checks is not None and operation is None and issubclass(type(item), BaseSearchCV):
                checks.uncertain(item, (function, sources, leading))
            yield item, operation
        return
    visit = (id(function), tuple(map(id, leading)))
    if visit in active:
        return
    active = (*active, visit)
    arguments = {key: value for source in reversed(sources) for key, value in dict.items(source)}
    code = function.__code__
    names = code.co_varnames
    slots = _partial_slots(leading)
    if slots:
        leading = tuple(None if value is _PARTIAL_PLACEHOLDER else value for value in leading)
    bindings = _scoring_bindings(function, leading, positional, arguments)
    for index in slots:
        if index < code.co_argcount:
            bindings.pop(names[index], None)
    ignored = []
    changes = list(_scoring_grid_changes(code, bindings, ignored, active))
    discarded = _discarded_lookup_reads(code, bindings) if discarded_response else ()
    ignored.extend(discarded)
    checks = _BENCHMARK_CHECKS.get()
    certified = {}
    if checks is not None:
        # Native make_scorer supplies the label and response after any
        # receiver or positional arguments already bound by partial().
        numeric = (tuple(names[i] for i in slots if i < code.co_argcount)
                   + names[len(leading):min(len(leading) + positional, code.co_argcount)]
                   if array_target else ())
        responses = {} if '__class__' in code.co_freevars and 'super' in code.co_names else None
        certified = checks.inspect_hook(function, bindings, changes, numeric, discarded, responses=responses)
    yield from changes
    implicit = tuple(ignored)
    resolved = []
    if (leading and '__class__' in code.co_freevars and type(function.__builtins__) is dict
            and function.__globals__.get('super', function.__builtins__.get('super')) is super):
        receiver = leading[0]
        cls = receiver if issubclass(type(receiver), type) else type(receiver)
        mro = type.__dict__['__mro__'].__get__(cls)
        for i, owner in enumerate(mro):
            if owner is not bindings.get('__class__'):
                continue
            for name, offsets, count, keys in _scoring_super_calls(code):
                parent = _mro_field(mro[i + 1:], name)
                if type(parent) is FunctionType:
                    resolved.append(name)
                    implicit += offsets
                    module = parent.__globals__.get('__name__')
                    if name == 'score' and any(parent is vars(owner)['score'] for owner in
                                               (modules['sklearn.base'].ClassifierMixin,
                                                modules['sklearn.base'].RegressorMixin)):
                        # The mixin dispatches predict on this same receiver.
                        # Use the configured model even under super().score.
                        yield from _scoring_path(receiver, (), 'predict', 1, (), active, None, (), configured)
                    elif not (type(module) is str and module.startswith('sklearn.')):
                        yield from _scoring_transformers(MethodType(parent, receiver), dict.fromkeys(keys), count,
                                                         None, active, configured=configured)
            break
    if (checks is not None and '__class__' in code.co_freevars and code.co_argcount
            and 'super' in code.co_names and resolved != _direct_super_names(code)):
        # A helper can receive super() and call a saved method or
        # property without any explicit fit in the calling hook. Only
        # resolved parent methods were inspected with the caller's
        # actual arguments in place of any overridden defaults.
        receiver = bindings.get(names[0])
        if function in checks.factories:
            checks.retain_wrappers([receiver], members=True)
        else:
            # A parent can forward a saved response. Its fitted pipeline
            # can delegate to an application step that runs a comparison.
            # A parent may get the fitted model from its own defaults
            # or class rather than the callback's instance dictionary.
            for model, operations in responses.values():
                for operation in operations or (None,):
                    yield model, operation
            for saved in _fit_objects_in_storage([receiver], False, future=False, factory_inputs=True):
                if issubclass(type(saved), BaseEstimator):
                    if id(saved) not in responses:
                        yield saved, None
                elif (type(saved) is MethodType and type(saved.__func__) is FunctionType
                      and issubclass(type(saved.__self__), BaseEstimator)):
                    operation = saved.__func__.__name__
                    if type(operation) is str and operation in _SCORING_RESPONSES:
                        yield saved.__self__, operation
                    elif operation == 'fit' and issubclass(type(saved.__self__), BaseSearchCV):
                        checks.uncertain(saved.__self__, (receiver,))
    _, used, _ = _lexical_reads(code, True)
    for local, value in bindings.items():
        if id(type(value)) in _GRID_ATOMS:
            continue
        if local not in used:
            continue
        for path, operation, count, keys in _bound_model_uses(function, local, value, implicit, score_sites=True):
            evidence = ()
            if type(operation) is tuple:
                operation, body, offset = operation
                first = slots[0] if slots else len(leading)
                target = names[first] if array_target and first < code.co_argcount else None
                nonnull = _nonnull_score_inputs(function, (body, offset), count, keys, bindings, target)
                evidence = nonnull, _response_routing() if routing is None else routing
            # The response sees the configured candidate. A field supplied
            # by its parameter row replaces the corresponding template
            # field, independently of the method's own defaults.
            binding = (value, function, local)
            candidate = configured if configured and local in names[:min(len(leading), code.co_argcount)] else None
            for item, use in _scoring_path(value, path, operation, count, keys, active, binding, evidence, candidate):
                if (checks is not None and use is None and issubclass(type(item), BaseSearchCV)
                        and not certified.get(id(item))):
                    checks.uncertain(item, bindings.values(), observation=True)
                if type(use) is str and (id(item), use) in certified:
                    yield item, (use, _NUMERIC_TRANSFORM_ROWS, certified[id(item), use])
                else:
                    yield item, use


_SCORING_GRID = object()
_NUMERIC_TRANSFORM_ROWS = object()


def _discarded_lookup_reads(code, bindings):
    # A later descriptor can return its method after checking availability.
    # Once another response wins, simply binding that ordinary method does
    # not execute its body or expose its defaults to application code.
    ops = _scoring_grid_instructions(code)
    offsets = []
    for index, (load, member) in enumerate(zip(ops, ops[1:])):
        if load.opname not in ('LOAD_FAST', 'LOAD_FAST_BORROW', 'LOAD_DEREF'):
            continue
        if member.opname == 'RETURN_VALUE' or member.opname.endswith(('IF_NONE', 'IF_NOT_NONE')):
            # A descriptor may return itself on class access or check
            # whether its receiver is None. Neither use calls the object.
            offsets.append(load.offset)
            continue
        if member.opname != 'LOAD_ATTR' or index + 2 >= len(ops) or ops[index + 2].opname != 'RETURN_VALUE':
            continue
        receiver = bindings.get(load.argval, _MISSING)
        if (receiver is _MISSING or getattr_static(type(receiver), '__getattribute__') is not object.__getattribute__
                or any(op.opname in ('STORE_FAST', 'DELETE_FAST', 'STORE_DEREF', 'DELETE_DEREF')
                       and op.argval == load.argval for op in ops)):
            continue
        if type(getattr_static(receiver, member.argval, _MISSING)) in (FunctionType, MethodType):
            offsets.append(load.offset)
    return tuple(offsets)


@lru_cache(maxsize=128)
def _scoring_grid_instructions(code):
    ops = _receiver_instructions(code)
    if version_info < (3, 13):
        return ops
    from dis import opmap
    expanded = []
    for op in ops:
        if op.opname in ('LOAD_FAST_LOAD_FAST', 'LOAD_FAST_BORROW_LOAD_FAST_BORROW',
                         'STORE_FAST_LOAD_FAST', 'STORE_FAST_STORE_FAST') and type(op.argval) is tuple:
            right = op.opname.rfind('_LOAD_FAST')
            if right < 0:
                right = op.opname.rfind('_STORE_FAST')
            for name, value in zip((op.opname[:right], op.opname[right + 1:]), op.argval):
                expanded.append(op._replace(opname=name, opcode=opmap[name], arg=0, argval=value))
        else:
            expanded.append(op)
    return tuple(expanded)


def _scoring_operand(ops, end, bindings):
    # Read a direct stored operand backwards. Do not run a scorer, a mapping
    # hook or a property to discover a prospective grid.
    if end <= 0:
        return _MISSING, end
    op = ops[end - 1]
    if op.opname in ('LOAD_FAST', 'LOAD_FAST_BORROW', 'LOAD_DEREF', 'LOAD_CLASSDEREF'):
        return bindings.get(op.argval, _MISSING), end - 1
    if op.opname in ('LOAD_CONST', 'LOAD_SMALL_INT'):
        return op.argval, end - 1
    if op.opname == 'LOAD_ATTR' and not (version_info >= (3, 12) and op.arg & 1):
        source, start = _scoring_operand(ops, end - 1, bindings)
        return _scoring_field(source, op.argval) if source is not _MISSING else _MISSING, start
    if op.opname == 'BINARY_SUBSCR' or op.opname == 'BINARY_OP' and op.argrepr == '[]':
        key, middle = _scoring_operand(ops, end - 1, bindings)
        source, start = _scoring_operand(ops, middle, bindings)
        if type(key) in (str, int):
            if type(source) is dict and all(type(k) in (str, int) for k in source):
                return source.get(key, _MISSING), start
            if type(source) in (tuple, list) and type(key) is int and -len(source) <= key < len(source):
                return source[key], start
        return _MISSING, start
    if op.opname in ('BUILD_LIST', 'BUILD_TUPLE', 'BUILD_MAP') and op.arg <= 64:
        size = op.arg * (2 if op.opname == 'BUILD_MAP' else 1)
        values = []
        start = end - 1
        for _ in range(size):
            value, start = _scoring_operand(ops, start, bindings)
            if value is _MISSING:
                return _MISSING, start
            values.append(value)
        values.reverse()
        if op.opname == 'BUILD_MAP':
            if any(type(key) is not str for key in values[::2]):
                return _MISSING, start
            return dict(zip(values[::2], values[1::2])), start
        return values if op.opname == 'BUILD_LIST' else tuple(values), start
    return _MISSING, end - 1


def _scoring_call_arguments(code, ops, method, bindings):
    first = method + 1
    if first < len(ops) and ops[first].opname == 'PUSH_NULL':
        first += 1
    call = _receiver_call_end(ops, first, keyword_call=True)
    if call is None:
        return (), _MISSING, method
    end = call - (ops[call - 1].opname == 'PRECALL')
    if ops[call].opname == 'CALL_FUNCTION_EX':
        if ops[end - 1].opname == 'DICT_MERGE':
            options, start = _scoring_operand(ops, end - 1, bindings)
            prefix = ops[first:start]
            if ([op.opname for op in prefix] == ['LOAD_CONST', 'BUILD_MAP']
                    and prefix[0].argval == () and prefix[1].arg == 0 and type(options) is dict
                    and all(type(key) is str for key in options)):
                return (), options, call
        return (), _MISSING, call
    if not ops[call].arg:
        return (), {}, call
    names_op = ops[end - 1]
    if names_op.opname == 'KW_NAMES':
        names = code.co_consts[names_op.arg]
    elif ops[call].opname == 'CALL_KW' and names_op.opname == 'LOAD_CONST':
        names = names_op.argval
    else:
        names = ()
    if type(names) is not tuple or len(names) > ops[call].arg:
        return (), _MISSING, call
    end -= bool(names)
    values = []
    for _ in range(ops[call].arg):
        value, end = _scoring_operand(ops, end, bindings)
        values.append(value)
    if end != first or any(op.is_jump_target for op in ops[first:call + 1]):
        values = [_MISSING] * len(values)
    values.reverse()
    count = len(values) - len(names)
    return tuple(values[:count]), dict(zip(names, values[count:])), call


_DICT_GRID_MUTATORS = ('update', 'setdefault', 'pop', 'popitem', 'clear', '__setitem__', '__delitem__',
                       '__ior__', '__init__')


def _apply_scoring_grid_method(future, name, args, kwargs):
    if future is _MISSING or kwargs is _MISSING:
        return _MISSING
    if name in ('update', '__ior__', '__init__'):
        if (len(args) > 1 or args and (type(args[0]) is not dict or any(type(k) is not str for k in args[0]))):
            return _MISSING
        if args:
            future.update(args[0])
        future.update(kwargs)
    elif name in ('pop', 'setdefault', '__setitem__', '__delitem__'):
        if not args or type(args[0]) is not str or kwargs:
            return _MISSING
        if name in ('pop', '__delitem__'):
            if len(args) > (2 if name == 'pop' else 1):
                return _MISSING
            future.pop(args[0], None)
        elif name == 'setdefault' and len(args) <= 2:
            future.setdefault(*args)
        elif name == '__setitem__' and len(args) == 2:
            future[args[0]] = args[1]
        else:
            return _MISSING
    elif name == 'clear' and not args and not kwargs:
        future.clear()
    elif name == 'popitem' and not args and not kwargs:
        if future:
            future.popitem()
    else:
        return _MISSING
    return future


def _register_scoring_grid(current, search, field):
    grid = _stored_field(search, field, _MISSING)
    if grid is _MISSING:
        return
    current.setdefault(id(grid), {})[id(search)] = search, field, grid
    if type(grid) in (list, tuple):
        for row in grid:
            if issubclass(type(row), dict):
                current.setdefault(id(row), {})[id(search)] = search, field, grid


def _scoring_grid_specification(root, row, future):
    if row is root or future is _MISSING:
        return future
    return [future if entry is row else entry for entry in root]


def _scoring_grid_handoff(ops, call, bindings, current):
    # A call receiving the retained table and a concrete setter key/choices
    # can install that candidate even if its implementation is unavailable.
    # Inspect only physically bound arguments, without invoking the recipient.
    op = ops[call]
    end = call - (ops[call - 1].opname == 'PRECALL')
    if ops[end - 1].opname == 'KW_NAMES' or op.opname == 'CALL_KW':
        end -= 1
    values = []
    for _ in range(op.arg):
        value, end = _scoring_operand(ops, end, bindings)
        values.append(value)
    tables = [v for v in values if id(v) in current and type(v) is dict and all(type(k) is str for k in v)]
    if not tables:
        return
    previous_writer = any(any(_may_set_predictor(k) for k in table) for table in tables)
    patches = [v for v in values if type(v) is dict and id(v) not in current and
               all(type(k) is str for k in v) and (previous_writer or any(_may_set_predictor(k) for k in v))]
    for key in values:
        if type(key) is str and (previous_writer or _may_set_predictor(key)):
            patches.extend({key: choices} for choices in values if type(choices) in (list, tuple, np.ndarray))
    for table in tables:
        for patch in patches:
            proposed = {**table, **patch}
            for search, field, root in current[id(table)].values():
                yield search, (_SCORING_GRID, {field: _scoring_grid_specification(root, table, proposed)}, False)


def _scoring_grid_changes(code, bindings, ignored, active):
    fields = ('param_grid', 'param_distributions')
    configuration = (*fields, 'set_params', *_DICT_GRID_MUTATORS)
    helpers = {name: value for name, value in bindings.items() if type(value) is FunctionType
               and any(field in value.__code__.co_names for field in configuration)}
    if not (helpers or any(name in code.co_names for name in (*configuration, 'fit'))):
        return
    ops = _scoring_grid_instructions(code)
    bindings = dict(bindings)
    conditional = bool(code.co_exceptiontable) or any(op.opcode in hasjabs + hasjrel for op in ops)
    current = {}
    revisions = {}
    for value in bindings.values():
        if _native_search_type(value):
            field = _search_grid_field(value)
            if field is not None:
                _register_scoring_grid(current, value, field)
    for i, op in enumerate(ops):
        if op.opname == 'LOAD_ATTR' and op.argval in fields:
            owner, _ = _scoring_operand(ops, i, bindings)
            if _native_search_type(owner):
                _register_scoring_grid(current, owner, op.argval)
        if op.opname in ('CALL', 'CALL_KW') and op.arg > 1 and current:
            yield from _scoring_grid_handoff(ops, i, bindings, current)
        if op.opname in ('STORE_FAST', 'STORE_DEREF'):
            value, _ = _scoring_operand(ops, i, bindings)
            bindings[op.argval] = _MISSING if conditional else value
            continue
        if op.opname in ('LOAD_FAST', 'LOAD_FAST_BORROW', 'LOAD_DEREF') and op.argval in helpers:
            provider = helpers[op.argval]
            marker = i - 1 if version_info < (3, 13) else i + 1
            if (bindings.get(op.argval) is provider and 0 <= marker < len(ops)
                    and ops[marker].opname == 'PUSH_NULL'):
                args, kwargs, end = _scoring_call_arguments(code, ops, i, bindings)
                if end != i and kwargs is not _MISSING:
                    yield from _scoring_transformers(provider, kwargs, 0, None, active, leading=args)
            continue
        setter = op.opname in ('LOAD_ATTR', 'LOAD_METHOD') and op.argval == 'set_params'
        store = op.opname == 'STORE_ATTR' and op.argval in fields
        edit = op.opname in ('STORE_SUBSCR', 'DELETE_SUBSCR')
        method = op.opname in ('LOAD_ATTR', 'LOAD_METHOD')
        update = method and op.argval in _DICT_GRID_MUTATORS
        if method and not update and not setter:
            # An application method on the retained grid can edit it. Exact
            # dict methods outside the mutating family cannot change its keys.
            receiver, _ = _scoring_operand(ops, i, bindings)
            update = (id(receiver) in current and type(receiver) is not dict and
                      (op.argval not in vars(dict) or getattr_static(receiver, op.argval, None) is not vars(dict)[op.argval]))
        if not (setter or store or edit or update):
            continue
        if edit or update:
            key, middle = _scoring_operand(ops, i, bindings) if edit else (None, i)
            grid, start = _scoring_operand(ops, middle, bindings)
            if type(grid) is not dict and id(grid) not in current:
                continue
            # Only plain native dictionary operations describe exact edits.
            # Keep the caller's table, keys and candidate lists untouched.
            prior = revisions.get(id(grid), grid)
            future = dict.copy(prior) if type(prior) is dict and all(type(k) is str for k in prior) else _MISSING
            uncertain_prior = conditional and id(grid) in revisions
            end = i
            if edit and type(key) is str and future is not _MISSING:
                if op.opname == 'STORE_SUBSCR':
                    value, _ = _scoring_operand(ops, start, bindings)
                    future[key] = value
                else:
                    future.pop(key, None)
            elif update:
                args, kwargs, end = _scoring_call_arguments(code, ops, i, bindings)
                if end == i:
                    continue
                future = _apply_scoring_grid_method(future, op.argval, args, kwargs)
                if uncertain_prior and type(grid) is dict and all(type(k) is str for k in grid):
                    # A cleanup can restore exactly the same table even if a
                    # preceding edit was conditional. Compare physical values
                    # without invoking estimator equality.
                    alternate = _apply_scoring_grid_method(dict.copy(grid), op.argval, args, kwargs)
                    uncertain_prior = (type(future) is not dict or type(alternate) is not dict
                                       or future.keys() != alternate.keys()
                                       or any(value is not alternate[key] for key, value in future.items()))
            else:
                future = _MISSING
            if uncertain_prior:
                future = _MISSING
            revisions[id(grid)] = future
            if id(grid) not in current:
                continue
            owners = iter(current[id(grid)].values())
            search, field, root = next(owners)
            options = {field: _scoring_grid_specification(root, grid, future)}
            for other, name, root in owners:
                yield other, (_SCORING_GRID, {name: _scoring_grid_specification(root, grid, future)}, False)
        else:
            search, start = _scoring_operand(ops, i, bindings)
            if not _native_search_type(search):
                continue
        if setter:
            if getattr_static(search, 'set_params', None) is not BaseEstimator.set_params:
                raise ValueError(_UNKNOWN_NESTED)
            args, options, end = _scoring_call_arguments(code, ops, i, bindings)
            if end == i:
                continue  # Merely retrieving the method makes no assignment.
            if args:
                continue  # The native keyword-only setter rejects the call.
        elif store:
            value, _ = _scoring_operand(ops, start, bindings)
            if ops[start].is_jump_target:
                value = _MISSING
            options, end = {op.argval: value}, i
        ignored.append(ops[start].offset)
        # A setter can target a caller-owned wrapper directly, even without
        # fitting the search. Ordinary search fields only change configuration.
        if options is _MISSING:
            raise ValueError(_UNKNOWN_NESTED)
        expanded = options if setter and ops[end].opname == 'CALL_FUNCTION_EX' else None
        if revisions and (store or setter):
            options = {key: revisions.get(id(value), value) for key, value in options.items()}
        if next(_setter_targets(search, options), None) is not None:
            raise ValueError(_MUTATION_ERROR)
        options = {key: value for key, value in options.items()
                   if key not in ('n_jobs', 'pre_dispatch', 'verbose', 'return_train_score', 'error_score')}
        if not options:
            continue
        # A direct adjacent fit has exactly these configured fields. Other
        # uses can retain or fit this search later and require both possible
        # configurations. A verified prediction needs only its fitted winner.
        direct = False
        j = end + 1
        if j < len(ops) and ops[j].opname == 'POP_TOP':
            j += 1
        for k in range(j, len(ops)):
            following = ops[k]
            if following.is_jump_target:
                break
            if following.opname in ('LOAD_ATTR', 'LOAD_METHOD') and following.argval == 'fit':
                if _receiver_call_end(ops, k + 1, keyword_call=True) is None:
                    break
                if k == j and setter and j == end + 1:
                    direct = True
                else:
                    receiver, begin = _scoring_operand(ops, k, bindings)
                    if receiver is search and begin == j:
                        ignored.append(ops[begin].offset)
                        direct = True
                break
            if following.opname not in ('LOAD_FAST', 'LOAD_FAST_BORROW', 'LOAD_DEREF', 'LOAD_CLASSDEREF',
                                        'LOAD_ATTR', 'LOAD_CONST', 'LOAD_SMALL_INT', 'BINARY_SUBSCR', 'BINARY_OP'):
                break
        yield search, (_SCORING_GRID, options, direct, store, expanded)


def _plain_scoring_inputs(function, keywords, supplied):
    # The built-in accuracy metric wraps a Python function and a table of
    # literal validation rules. Neither can supply a stored transformer when
    # the entire graph consists of exact native containers and scalar leaves.
    # Inspect live references each time, including a wrapper's actual cells.
    if type(function) is not FunctionType or type(keywords) is not dict:
        return False
    pending = [function, keywords]
    if supplied is not None:
        if type(supplied) is dict:
            pending.append(supplied)
        elif type(supplied) is not Bunch or dict.__len__(supplied):
            return False
    seen = set()
    while pending:
        value = pending.pop()
        kind = type(value)
        if id(kind) in _GRID_ATOMS or id(value) in seen:
            continue
        seen.add(id(value))
        if len(seen) > 64:
            return False
        if kind is FunctionType:
            # Omit one native link per execution namespace/code slot. An
            # explicit second reference stored as data remains an input.
            parts = get_referents(value)
            for native in (value.__code__, value.__globals__, value.__builtins__):
                for index, part in enumerate(parts):
                    if part is native:
                        del parts[index]
                        break
            pending.extend(parts)
        elif kind is CellType:
            pending.extend(get_referents(value))
        elif ((kind is dict or kind is list or kind is tuple or kind is set or kind is frozenset)
              and len(value) <= 64):
            pending.extend(get_referents(value))
        else:
            return False
    return True


_BENCHMARK_SCALARS = frozenset(map(id, (type(None), bool, int, float, complex, str, np.bool_))) | frozenset(
    id(np.dtype(code).type) for code in np.typecodes['AllInteger'] + np.typecodes['AllFloat'])


def _fixed_benchmark_data(value, seen):
    """Prove that fitting the supplied configuration cannot call application hooks."""
    if id(value) in seen:
        return True
    seen.add(id(value))
    kind = type(value)
    if id(kind) in _BENCHMARK_SCALARS:
        return True
    if kind is np.str_ or kind is np.bytes_:
        return value.dtype.metadata is None and _default_copy_dispatch(kind)
    if kind is np.ndarray:
        return not value.dtype.hasobject and not value.dtype.metadata
    if kind in (list, tuple):
        return all(_fixed_benchmark_data(item, seen) for item in value)
    if kind is dict:
        return all(type(key) is str and _fixed_benchmark_data(item, seen) for key, item in value.items())
    if kind is KFold or kind is StratifiedKFold:
        state = vars(value)
        return (state.keys() == {'n_splits', 'shuffle', 'random_state'} and type(state['n_splits']) is int
                and type(state['shuffle']) is bool and type(state['random_state']) in (type(None), int))
    if issubclass(kind, FrozenEstimator):
        if kind is not FrozenEstimator and not _fresh_frozen_clone(value):
            return False
        if kind is not FrozenEstimator and any(
                getattr_static(kind, name, _MISSING) is not getattr_static(FrozenEstimator, name, _MISSING)
                for name in ('fit', 'predict', 'transform', '__sklearn_tags__', '__sklearn_is_fitted__')):
            return False
        if set(vars(value)) != {'estimator'}:
            return False
        return _fixed_benchmark_data(vars(value)['estimator'], seen)
    module = modules.get(kind.__module__)
    package_classifier = (issubclass(kind, ClassifierMixin) and kind.__module__.startswith('dwd.')
                          and module is not None and vars(module).get(kind.__name__) is kind)
    if not package_classifier and _stock_class(kind) is not kind or _has_model_callbacks(value):
        return False
    # Another native fold can add fitted attributes while descriptor checks
    # run. Inspect the attribute names present together at this observation.
    state = tuple(vars(value))
    if any(type(name) is not str or getattr_static(kind, name, _MISSING) is not _MISSING for name in state):
        return False
    return all(_fixed_benchmark_data(_stored_field(value, name), seen) for name in _parameters(kind))


def _numeric_benchmark_predictions(model):
    # The native metric's second operand comes from the *configured* outer
    # estimator. Object-valued predictions can invoke application operations
    # even when the outer target is an ordinary numerical array.
    if not _fixed_benchmark_data(model, set()):
        return False
    while type(model) is Pipeline:
        steps = vars(model)['steps']
        if type(steps) not in (tuple, list) or not steps or type(steps[-1]) not in (tuple, list) or len(steps[-1]) != 2:
            return False
        model = steps[-1][1]
    frozen = issubclass(type(model), FrozenEstimator)
    if frozen:
        model = _stored_field(model, 'estimator')
    if not issubclass(type(model), ClassifierMixin):
        return False
    classes = _stored_field(model, 'classes_')
    return not frozen or type(classes) is np.ndarray and classes.dtype.kind in 'biuf'


def _observed_argument_offsets(function, bindings, *, type_operand=None):
    # id(x) and native container length expose no objects. A one-argument
    # builtin type(x) exposes the class, which the callback checker inspects
    # separately from the instance. Resolve the actual global in either case.
    ops = _scoring_grid_instructions(function.__code__)
    offsets = {}
    for i, op in enumerate(ops):
        if op.opname != 'LOAD_GLOBAL':
            continue
        target = function.__globals__.get(op.argval, function.__builtins__.get(op.argval))
        if type_operand is None and target is not id and target is not len:
            continue
        if type_operand is not None and target is not type:
            continue
        j = i + 1
        j += j < len(ops) and ops[j].opname == 'PUSH_NULL'
        if j >= len(ops) or ops[j].opname not in ('LOAD_FAST', 'LOAD_FAST_BORROW', 'LOAD_DEREF'):
            continue
        if type_operand is not None and ops[j].argval != type_operand:
            continue
        if target is len and id(type(bindings.get(ops[j].argval))) not in _PLAIN_STORAGE_CONTAINERS:
            continue
        if (target is len or type_operand is not None) and any(
                step.opname in ('STORE_FAST', 'STORE_DEREF', 'DELETE_FAST', 'DELETE_DEREF')
                and step.argval == ops[j].argval for step in ops):
            continue
        end = j + 1
        end += end < len(ops) and ops[end].opname == 'PRECALL'
        # A conditional expression can select a different callable
        # before control reaches the shared argument load.
        if (end < len(ops) and ops[end].opname == 'CALL' and ops[end].arg == 1
                and not any(step.is_jump_target for step in ops[i + 1:end + 1])):
            offsets[op.offset] = (ops[j].offset, end)
    return offsets


def _numeric_operand(value, seen):
    kind = type(value)
    if id(kind) in _BENCHMARK_SCALARS:
        return True
    if kind is np.ndarray:
        return not value.dtype.hasobject and not value.dtype.metadata
    if kind not in (dict, tuple, list) or id(value) in seen:
        return False
    seen.add(id(value))
    if kind is dict:
        return all(type(key) is str and _numeric_operand(item, seen) for key, item in value.items())
    return all(_numeric_operand(item, seen) for item in value)


def _basic_index_constant(value):
    if type(value) is tuple:
        return all(_basic_index_constant(part) for part in value)
    if type(value) is slice:
        return all(part is None or type(part) is int for part in (value.start, value.stop, value.step))
    return value is None or value is Ellipsis or type(value) is int


def _numeric_array_view(ops, end, data, bindings):
    # Basic indexing an exact numeric array yields another numeric value.
    # Only consume literal integer indices, None, ellipses and slices.
    # Application index objects could implement __index__ or __array__.
    while end:
        op = ops[end - 1]
        end -= 1
        if op.opname in ('LOAD_FAST', 'LOAD_FAST_BORROW', 'LOAD_DEREF'):
            source = bindings.get(op.argval)
            return op.argval in data or type(source) is np.ndarray and _numeric_operand(source, set())
        if op.opname == 'BINARY_SLICE':
            remaining = 2
        elif op.opname == 'BINARY_SUBSCR' or op.opname == 'BINARY_OP' and op.argrepr == '[]':
            remaining = 1
        else:
            return False
        while remaining and end:
            part = ops[end - 1]
            end -= 1
            remaining -= 1
            if part.opname in ('BUILD_TUPLE', 'BUILD_SLICE'):
                remaining += part.arg
            elif part.opname not in ('LOAD_CONST', 'LOAD_SMALL_INT') or not _basic_index_constant(part.argval):
                return False
        if remaining:
            return False
    return False


@lru_cache(maxsize=128)
def _guarded_fit_layout(code, saved=False):
    # A callback may select its native task and fit a single stored benchmark.
    # Check the complete body, including the target of the conditional jump.
    if code.co_exceptiontable or 'task_name' not in code.co_names or not saved and 'fit' not in code.co_names:
        return None
    ops = tuple(op for op in _scoring_grid_instructions(code)
                if op.opname not in ('RESUME', 'COPY_FREE_VARS', 'NOP', 'PRECALL'))
    loads = ('LOAD_FAST', 'LOAD_FAST_BORROW', 'LOAD_DEREF')
    if (len(ops) < 12 or ops[0].opname not in loads
            or (ops[1].opname, ops[1].argval) != ('LOAD_ATTR', 'task_name')
            or ops[2].opname != 'LOAD_CONST' or type(ops[2].argval) is not str
            or (ops[3].opname, ops[3].argval) != ('COMPARE_OP', '==')):
        return None
    jump = 4 + (ops[4].opname == 'TO_BOOL')
    if ops[jump].opname not in ('POP_JUMP_FORWARD_IF_FALSE', 'POP_JUMP_IF_FALSE'):
        return None
    method = next((i for i, op in enumerate(ops) if i > jump and op.opname in ('LOAD_METHOD', 'LOAD_ATTR')
                   and (saved or op.argval == 'fit')), None)
    if method is None or method <= jump + 1:
        return None
    first = method + 1
    if (len(ops) <= first + 4 or any(op.opname not in loads for op in ops[first:first + 2])
            or (ops[first + 2].opname, ops[first + 2].arg) != ('CALL', 2)
            or ops[first + 3].opname != 'POP_TOP'):
        return None
    tail = ops[first + 4:]
    returns = []
    i = 0
    while i < len(tail):
        returns.append(tail[i].offset)
        if tail[i].opname == 'RETURN_CONST' and tail[i].argval is None:
            i += 1
        elif (tail[i].opname == 'LOAD_CONST' and tail[i].argval is None and i + 1 < len(tail)
              and tail[i + 1].opname == 'RETURN_VALUE'):
            i += 2
        else:
            return None
    if ops[jump].argval in returns:
        return ops, jump + 1, method
    return None


def _fixed_task_inputs(ops, method, bindings):
    native = modules.get('sklearn.callback._callback_context')
    context = bindings.get(ops[0].argval)
    inputs = [bindings.get(op.argval) for op in ops[method + 1:method + 3]]
    return (native is not None and type(context) is vars(native).get('CallbackContext')
            and type(_scoring_field(context, 'task_name')) is str
            and all(type(value) is np.ndarray and value.dtype.kind in 'biufc'
                    and value.dtype.metadata is None for value in inputs))


def _fixed_saved_task_fit(hook, context, supplied):
    # Qualify only self.method(X, y) on a native task. Arguments bound
    # inside a partial or a callable refit require the general live check.
    code = hook.__func__.__code__
    layout = _guarded_fit_layout(code, True)
    if layout is None or code.co_argcount != 3 or type(supplied) is not dict:
        return None
    ops, start, method = layout
    receiver, _, ctx = code.co_varnames[:3]
    if (method != start + 1 or ops[start].opname not in ('LOAD_FAST', 'LOAD_FAST_BORROW')
            or ops[start].argval != receiver or ops[0].argval != ctx
            or tuple(op.argval for op in ops[method + 1:method + 3]) != ('X', 'y')
            or not {'X', 'y'} <= set(code.co_varnames[3:3 + code.co_kwonlyargcount])
            or not _fixed_task_inputs(ops, method, {**supplied, ctx: context})):
        return None
    target = _scoring_field(hook.__self__, ops[method].argval)
    if type(target) is partial and not target.args and not target.keywords:
        target = target.func
    if type(target) is not MethodType or _native_bound_operation(target) != 'fit':
        return None
    search = target.__self__
    if _native_search_type(search) and _native_forward_parent(search) and _fixed_benchmark_data(search, set()):
        return search
    return None


def _fixed_benchmark_call(function, bindings, search, numeric, identity, *, forward=None):
    # A fixed fit/prediction followed by scalar scoring can use the ordinary
    # native path. Qualify the live bindings and each call. A helper, cloned
    # receiver, application callback or callable refit needs a runtime check.
    if forward is None and (not _native_search_type(search) or not _native_forward_parent(search)
                            or not _fixed_benchmark_data(search, set())):
        return False
    code = function.__code__
    if code.co_exceptiontable or not code.co_argcount:
        return False
    layout = _guarded_fit_layout(code) if forward is None else None
    if layout is not None:
        ops, start, method = layout
        receiver, begin = _scoring_operand(ops, method, bindings)
        return begin == start and receiver is search and _fixed_task_inputs(ops, method, bindings)
    calls = set()
    opaque_loads = set()
    native_arguments = set()
    setter_result = None
    bindings = dict(bindings)
    data = set(numeric).difference(bindings)
    seen_fit = False
    configured = False
    ops = _scoring_grid_instructions(code)
    inert = {'RESUME', 'COPY_FREE_VARS', 'NOP', 'PUSH_NULL', 'POP_TOP', 'PRECALL',
             'LOAD_FAST', 'LOAD_FAST_BORROW', 'LOAD_DEREF', 'LOAD_SMALL_INT', 'LOAD_CONST',
             'BUILD_SLICE', 'BUILD_TUPLE', 'BUILD_LIST', 'BUILD_MAP', 'BINARY_SUBSCR', 'BINARY_SLICE',
             'BINARY_OP', 'COMPARE_OP',
             'RETURN_VALUE', 'RETURN_CONST', 'KW_NAMES'}
    for i, op in enumerate(ops):
        if op.opname in inert:
            if op.opname in ('LOAD_DEREF', 'LOAD_FAST', 'LOAD_FAST_BORROW') and op.argval not in data:
                if not _numeric_operand(bindings.get(op.argval, _MISSING), set()):
                    opaque_loads.add(i)
            if op.opname == 'BINARY_OP' and op.argrepr not in ('-', '[]'):
                return False
            continue
        if op.opname == 'STORE_FAST':
            value, start = _scoring_operand(ops, i, bindings)
            if value is _MISSING and _numeric_array_view(ops, i, data, bindings):
                bindings.pop(op.argval, None)
                data.add(op.argval)
                continue
            data.discard(op.argval)
            if value is _MISSING:
                if seen_fit and i + 2 < len(ops) and ops[i + 1].opname in ('LOAD_FAST', 'LOAD_FAST_BORROW') and (
                        ops[i + 1].argval == op.argval and ops[i + 2].opname == 'RETURN_VALUE'):
                    bindings[op.argval] = None
                    continue
                return False
            bindings[op.argval] = value
            native_arguments.update(range(start, i))
            continue
        if op.opname == 'STORE_ATTR':
            receiver, start = _scoring_operand(ops, i, bindings)
            value, first = _scoring_operand(ops, start, bindings)
            if (seen_fit or configured or receiver is not search or op.argval != _search_grid_field(search)
                    or not _fixed_benchmark_data(value, set())):
                return False
            configured = True
            native_arguments.update(range(first, i))
            continue
        if op.opname == 'LOAD_GLOBAL':
            if op.offset in identity:
                calls.add(identity[op.offset][1])
                native_arguments.add(next(j for j in range(i + 1, identity[op.offset][1])
                                          if ops[j].offset == identity[op.offset][0]))
                continue
            if function.__globals__.get(op.argval) is not np:
                return False
            continue
        if op.opname in ('LOAD_METHOD', 'LOAD_ATTR'):
            receiver, start = _scoring_operand(ops, i, bindings)
            if (forward is None and op.opname == 'LOAD_ATTR' and op.argval in ('kw_args', 'inv_kw_args')
                    and type(receiver) is FunctionTransformer and type(_scoring_field(receiver, op.argval)) is dict):
                # Its load is classified only if the complete field/key
                # path subsequently supplies a verified native receiver.
                continue
            if forward is not None and op.argval not in (forward, 'mean'):
                return False
            if op.argval == 'best_score_' and receiver is search:
                native_arguments.update(range(start, i))
                continue
            if op.argval == 'fit' and i == setter_result:
                seen_fit = True
            elif op.argval == 'append' and type(receiver) is list:
                pass
            elif op.argval == 'set_params' and receiver is search:
                args, options, end = _scoring_call_arguments(code, ops, i, bindings)
                if (seen_fit or configured or args or type(options) is not dict
                        or not options.keys() <= {_search_grid_field(search), 'n_jobs'}
                        or not _fixed_benchmark_data(options, set())):
                    return False
                configured = True
                # The binding parser resolved the native keyword expansion
                # using only direct storage, literal keys and containers.
                native_arguments.update(range(i + 1, end))
                setter_result = end + 1
            elif op.argval == 'mean':
                if (i == 0 or ops[i-1].opname != 'LOAD_GLOBAL'
                        or function.__globals__.get(ops[i-1].argval) is not np or np.mean is not _NUMPY_MEAN):
                    return False
            elif forward is not None and op.argval == forward and receiver is search:
                seen_fit = True
            elif op.argval not in ('fit', 'predict') or receiver is not search:
                return False
            elif op.argval == 'fit':
                seen_fit = True
            native_arguments.update(range(start, i))
            first = i + 1
            if first < len(ops) and ops[first].opname == 'PUSH_NULL':
                first += 1
            end = _receiver_call_end(ops, first, keyword_call=True)
            if end is None:
                return False
            if forward is not None and op.argval == forward:
                arg_end = end - (ops[end - 1].opname == 'PRECALL')
                if (ops[end].opname != 'CALL' or ops[end].arg != 1
                        or not _numeric_array_view(ops, arg_end, data, bindings)):
                    return False
            calls.add(end)
        elif op.opname == 'DICT_MERGE' and setter_result is not None and i < setter_result:
            continue
        elif op.opname not in ('CALL', 'CALL_KW', 'CALL_FUNCTION_EX') or i not in calls:
            return False
    # Ownership/configuration evidence permits an estimator as a receiver
    # or native parameter. Its indexing, arithmetic and NumPy protocols
    # still belong to application code whenever it appears as an operand.
    return (seen_fit or configured) and opaque_loads <= native_arguments


def _capability_receiver(ops, end, bindings, aliases):
    # Read a local, a chain of stored fields or a literal subscript. Do
    # not invoke any user lookup to decide whether fit is a native method.
    path = []
    while end:
        op = ops[end - 1]
        end -= 1
        if op.opname == 'LOAD_ATTR':
            path.append(('field', op.argval))
        elif (op.opname == 'BINARY_SUBSCR' and end and ops[end - 1].opname == 'LOAD_CONST'
              and type(ops[end - 1].argval) in (str, int)):
            end -= 1
            path.append(('key', ops[end].argval))
        elif op.opname in ('LOAD_FAST', 'LOAD_FAST_BORROW', 'LOAD_DEREF'):
            value = aliases.get(op.argval, bindings.get(op.argval, _MISSING))
            for kind, key in reversed(path):
                if kind == 'field':
                    value = _scoring_field(value, key)
                else:
                    child, _ = next(_selected_fitted_members(value, (((key,), None),)))
                    value = child if child is not value else _MISSING
            return end, value
        else:
            break
    return end, _MISSING


def _fit_capability_tests(function, bindings):
    # A native fit method consumed by a built-in existence or callable
    # check cannot escape that expression. Keep the exact operand offsets
    # so a separate retrieval of the same name still counts as a writer.
    code = function.__code__
    if ('fit' not in code.co_consts and 'fit' not in code.co_names) or type(function.__builtins__) is not dict:
        return {}
    ops = _scoring_grid_instructions(code)

    def builtin(index):
        if index < 0 or ops[index].opname != 'LOAD_GLOBAL' or not ops[index].arg & 1:
            return None
        key = ops[index].argval
        return function.__globals__.get(key, function.__builtins__.get(key))

    tests = {}
    aliases = {}
    for i, literal in enumerate(ops):
        if literal.opname == 'STORE_FAST':
            # Do not assume which assignment reaches a join or a loop.
            name = literal.argval
            if name not in bindings and sum(op.opname.startswith(('STORE_FAST', 'DELETE_FAST'))
                                             and op.argval == name for op in ops) == 1:
                _, aliases[name] = _capability_receiver(ops, i, bindings, aliases)
            continue
        if literal.opname not in ('LOAD_CONST', 'LOAD_ATTR') or literal.argval != 'fit':
            continue
        operand, receiver = _capability_receiver(ops, i, bindings, aliases)
        if (not _native_search_type(receiver)
                or not _native_step_method(receiver, 'fit', 'BaseSearchCV', modules[BaseSearchCV.__module__])):
            continue
        start = operand
        end = i
        existence = False
        if literal.opname == 'LOAD_CONST':
            start -= 1
            lookup = builtin(start)
            if lookup is not getattr and lookup is not hasattr:
                continue
            existence = lookup is hasattr
            end += 1
            count = 2
            if not existence and end < len(ops) and ops[end].opname == 'LOAD_CONST' and ops[end].argval is None:
                count += 1
                end += 1
            end += end < len(ops) and ops[end].opname == 'PRECALL'
            if end >= len(ops) or ops[end].opname != 'CALL' or ops[end].arg != count:
                continue
        if not existence and not _identity_operand(ops, end + 1):
            start -= 1
            end += 1
            end += end < len(ops) and ops[end].opname == 'PRECALL'
            if builtin(start) is not callable or end >= len(ops) or ops[end].opname != 'CALL' or ops[end].arg != 1:
                continue
        if not any(op.is_jump_target for op in ops[start + 1:end + 1]):
            tests[ops[operand].offset] = literal.offset
    return tests


def _check_model_metadata(function, bindings, used):
    # A seemingly read-only check can execute a Python property or tag
    # provider. Inspect the actual delegate without invoking the getter.
    # In particular, a reconfigured search gets tags from its current
    # template, even when it still predicts with the previous winner.
    code = function.__code__
    if not bindings:
        return
    attributes = ('classes_', 'n_features_in_', 'feature_names_in_', '__sklearn_tags__', '__sklearn_is_fitted__')
    names = set(code.co_names)
    fields = names.intersection(attributes)
    fields.update(key for key in code.co_consts if type(key) is str and key in attributes)
    for key in (*code.co_names, *used):
        target = bindings.get(key, function.__globals__.get(key))
        if target is is_classifier or target is is_regressor or target is get_tags or target is check_is_fitted:
            names.add(target.__name__)
        elif type(target) is str and target in attributes:
            fields.add(target)
    if names.intersection(('is_classifier', 'is_regressor', 'get_tags', 'check_is_fitted')):
        fields.add('__sklearn_tags__')
    if 'check_is_fitted' in names:
        fields.add('__sklearn_is_fitted__')
    if not fields:
        return
    pending = []
    for key, value in bindings.items():
        if key in used and id(type(value)) not in _GRID_ATOMS:
            for path, _, _, _ in _scoring_uses(code, key):
                for receiver, _ in _candidate_path_inputs(value, (), path):
                    pending.extend((receiver, field) for field in fields)
    _check_delegated_metadata(pending)


def _tags_read_parameters(model):
    # Some native meta-estimators only set constants on the parent's
    # tags. In that case a configured child is never asked for its tags.
    for base in type.__dict__['__mro__'].__get__(type(model)):
        method = type.__dict__['__dict__'].__get__(base).get('__sklearn_tags__', _MISSING)
        if method is _MISSING:
            continue
        if type(method) is not FunctionType or not _library_function(method) or not method.__code__.co_argcount:
            return True
        code = method.__code__
        arg = code.co_varnames[0]
        ops = _scoring_grid_instructions(code)
        for index, op in enumerate(ops):
            if (op.opname.startswith('LOAD_FAST') or op.opname in ('LOAD_DEREF', 'LOAD_CLOSURE')) and (
                    op.argval == arg or type(op.argval) is tuple and arg in op.argval):
                if index + 1 == len(ops) or ops[index + 1].opname != 'LOAD_SUPER_ATTR':
                    return True
    return False


def _metadata_extensions(model, field, method):
    # A native tag implementation can call self._get_estimator() or
    # read self.estimator. A subclass can override either lookup. Follow
    # the native helper chain and inspect the effective Python overrides.
    methods = [method]
    if field == '__sklearn_tags__' and 'super' in method.__code__.co_names:
        for base in type.__dict__['__mro__'].__get__(type(model)):
            parent = type.__dict__['__dict__'].__get__(base).get(field)
            if type(parent) is FunctionType and parent is not method:
                methods.append(parent)
                if 'super' not in parent.__code__.co_names:
                    break
    visited = set()
    while methods:
        current = methods.pop()
        if current in visited:
            continue
        visited.add(current)
        if not _library_function(current):
            _check_callback_operation(current, model, ())
            continue
        # The presence of super() in a tag method does not imply that
        # its other lookups use super. Most of them read the instance.
        for name, _ in _lexical_reads(current.__code__, True)[0]:
            if name.startswith('__'):
                continue
            value = getattr_static(model, name, _MISSING)
            if type(value) is property:
                value = value.fget
            elif type(value) is cached_property:
                value = value.func
            elif type(value) in (classmethod, staticmethod):
                value = value.__func__
            elif value is _MISSING:
                continue
            elif not callable(value):
                _check_callback_operation(getattr_static(type(value), '__get__', None), value, (model,))
                continue
            if type(value) is FunctionType and _library_function(value):
                methods.append(value)
            else:
                _check_callback_operation(value, model, ())


def _check_delegated_metadata(pending):
    seen = set()
    while pending:
        model, field = pending.pop()
        if (id(model), field) in seen or not _estimator_protocol(model):
            continue
        seen.add((id(model), field))
        if issubclass(type(model), BaseSearchCV):
            if field == 'n_features_in_':
                pending.append((model, '__sklearn_tags__'))
                pending.append((model, '__sklearn_is_fitted__'))
            target = 'estimator' if field == '__sklearn_tags__' else 'best_estimator_'
            pending.append((_scoring_field(model, target), field))
        elif issubclass(type(model), Pipeline):
            # The sparse input tag can consult every step. Fittedness
            # uses the last active step, feature counts use the first.
            rows = list(_steps(_scoring_field(model, 'steps')))
            if field == '__sklearn_tags__':
                pending.extend((step, field) for _, step, _ in rows)
            elif field == '__sklearn_is_fitted__':
                for _, step, _ in reversed(rows):
                    if issubclass(type(step), BaseEstimator):
                        pending.append((step, field))
                        pending.append((step, '__sklearn_tags__'))
                        break
            elif rows:
                pending.append((rows[-1 if field == 'classes_' else 0][1], field))
        elif issubclass(type(model), FeatureUnion) and field in ('n_features_in_', 'feature_names_in_'):
            # FeatureUnion exposes the input metadata of transformer 0,
            # even when it is nested under one or more fitted pipelines.
            first = next(iter(_steps(_stored_field(model, 'transformer_list', ()))), None)
            if first is not None:
                pending.append((first[1], field))
        elif issubclass(type(model), FrozenEstimator):
            pending.append((_stored_field(model, 'estimator'), field))
        elif field == '__sklearn_tags__' and _tags_read_parameters(model):
            # A meta-estimator can ask a configured estimator for its
            # tags, even when it predicts with a different, fitted copy.
            # Follow stored constructor choices, including named groups.
            # Never request parameters or tags from application code.
            for name in _constructor_fields(type(model), model):
                value = _stored_field(model, name, _MISSING)
                if id(type(value)) in _GRID_ATOMS or value is _MISSING:
                    continue
                for child in _stored_fitted_members(value):
                    if id(type(child)) not in _GRID_ATOMS and _estimator_protocol(child):
                        pending.append((child, field))
        entry = getattr_static(model, field, _MISSING)
        if type(entry) is property:
            entry = entry.fget
        elif type(entry) is cached_property:
            entry = entry.func
        elif type(entry) in (MethodType, classmethod, staticmethod):
            receiver = entry.__self__ if type(entry) is MethodType else type(model)
            _check_callback_operation(entry.__func__, receiver, (model,))
            entry = None
        else:
            _check_callback_operation(getattr_static(type(entry), '__get__', None), entry, (model,))
        if field == 'n_features_in_' and type(entry) is FunctionType and _library_function(entry):
            # Some fitted meta-estimators forward this property to their
            # trained model. Voting and stacking use only the first one.
            names = entry.__code__.co_names
            if 'check_is_fitted' in names:
                pending.extend(((model, '__sklearn_tags__'), (model, '__sklearn_is_fitted__')))
            for name in ('estimator_', 'regressor_', 'estimators_'):
                if name in names:
                    child = _stored_field(model, name)
                    if name == 'estimators_':
                        if type(child) not in (tuple, list) or not child:
                            continue
                        child = child[0]
                    pending.append((child, field))
        if type(entry) is FunctionType and (
                field == '__sklearn_tags__' or _library_function(entry) and _stock_class(type(model)) is not type(model)):
            _metadata_extensions(model, field, entry)
        else:
            _check_callback_operation(entry, model, ())
        _check_callback_operation(getattr_static(type(model), '__getattribute__'), model, ())
        if entry is _MISSING:
            _check_callback_operation(getattr_static(type(model), '__getattr__', None), model, ())


def _observation_target(function, ops, load):
    # Only ignore an operand after resolving the actual helper or class.
    # A local import must be its sole assignment. Never run an import.
    name = load.argval
    if load.opname == 'LOAD_GLOBAL':
        return function.__globals__.get(name, function.__builtins__.get(name))
    if load.opname == 'LOAD_DEREF' and name in function.__code__.co_freevars:
        if not any(op.opname in ('STORE_DEREF', 'DELETE_DEREF') and op.argval == name for op in ops):
            return dict(_stored_function_bindings(function)).get(name)
    elif load.opname in ('LOAD_FAST', 'LOAD_FAST_BORROW', 'LOAD_DEREF'):
        code = function.__code__
        count = code.co_argcount + code.co_kwonlyargcount
        count += bool(code.co_flags & inspect.CO_VARARGS) + bool(code.co_flags & inspect.CO_VARKEYWORDS)
        if name not in code.co_varnames[:count] and _import_sites(code):
            stores = [op for op in ops if op.opname in ('STORE_FAST', 'STORE_DEREF', 'DELETE_FAST', 'DELETE_DEREF')
                      and op.argval == name]
            if len(stores) == 1 and stores[0].offset < load.offset:
                targets = _local_import_bindings(function, (code,)).get(name, {})
                if len(targets) == 1:
                    return next(iter(targets.values()))
    return None


def _local_store(code, op):
    # Only a binding owned by this frame can be qualified by its local
    # reads. A sibling metric may consume a value saved in an outer cell.
    return op.opname == 'STORE_FAST' or (op.opname == 'STORE_DEREF' and op.argval in code.co_cellvars)


def _response_store(ops, start, local=None):
    while start < len(ops) and ops[start].opname == 'COPY' and ops[start].arg == 1:
        if ops[start].is_jump_target:
            return None
        start += 1
    if (start < len(ops) and not ops[start].is_jump_target
            and ops[start].opname == 'STORE_FAST' and (local is None or ops[start].argval == local)):
        return start
    return None


def _literal_response_field(op):
    return (op.opname == 'LOAD_ATTR' and not op.is_jump_target
            and (version_info < (3, 12) or op.arg & 1 == 0))


def _local_response_partials(function):
    # Resolve the constructor in this function's current environment.
    # Cache only the resulting sites with the immutable use analysis.
    raw = _receiver_instructions(function.__code__)
    sites = []
    for i, op in enumerate(raw):
        if op.opname not in ('LOAD_FAST', 'LOAD_FAST_BORROW') or op.is_jump_target:
            continue
        # Both partial(method) and partial(winner.predict) keep the
        # original receiver. Preserve the literal field so its dispatch
        # and any transfer are checked just as for a separate assignment.
        j = i + 1
        if j < len(raw) and _literal_response_field(raw[j]) and raw[j].argval == 'best_estimator_':
            j += 1
        path = ()
        if j < len(raw) and _literal_response_field(raw[j]) and raw[j].argval in _SCORING_RESPONSES:
            path = tuple(('field', field.argval) for field in raw[i + 1:j + 1])
        if wrapped := _partial_response(function, raw, i, width=1 + len(path)):
            sites.append((op.offset, *wrapped, path))
    return tuple(sites)


def _record_response(observations, function, ops, start, field, marker, source, default_operand=None, *, parent=()):
    # A literal lookup and an ordinary field access select the same value.
    # Report a transferred receiver independently of verified predictions.
    selected = parent + (('field', field),)
    receiver = selected if field == 'best_estimator_' else parent
    uses = set()
    # An earlier read still belongs to the original binding. Only omit
    # it from the new value's uses if control cannot return to that read.
    implicit = (source.offset, default_operand)
    store = _response_store(ops, start)
    partial_calls = ()
    if store is not None:
        local = ops[store].argval
        if (local == source.argval and not function.__code__.co_exceptiontable
                and not any(op.opcode in hasjabs + hasjrel and op.argval <= ops[store].offset
                            for op in ops[store + 1:])):
            implicit += tuple(op.offset for op in ops[:store] if op.opname in ('LOAD_FAST', 'LOAD_FAST_BORROW')
                              and op.argval == local)
        partial_calls = _local_response_partials(function)
    _collect_selected_uses(uses, function.__code__, ops, start, None, marker, path=selected,
                           implicit=implicit, key_only_locals=_reads_only_local_keys(function),
                           partial_calls=partial_calls)
    effects = set()
    for path, action, count, names in uses:
        if path == receiver and action in _SCORING_RESPONSES:
            effects.add((path, action, count, names))
        else:
            effects.add((receiver, None, 0, ()))
    observations[source.offset] = tuple(effects)
    # After a local changes from the search to its bound method, the
    # verified calls above are calls on the method. Do not also classify
    # them as calls on the original search. Keep both interpretations at
    # joins, in exception handlers and for values that could be shared.
    if (field == 'best_estimator_' or not effects or (receiver, None, 0, ()) in effects
            or function.__code__.co_exceptiontable or source.opname not in ('LOAD_FAST', 'LOAD_FAST_BORROW')):
        return
    store = _response_store(ops, start, source.argval)
    if store is None:
        return
    for op in ops[store + 1:]:
        if op.is_jump_target or op.opcode in hasjabs + hasjrel:
            break
        if op.opname in ('STORE_FAST', 'DELETE_FAST', 'LOAD_FAST_AND_CLEAR') and op.argval == source.argval:
            break
        if op.opname in ('LOAD_FAST', 'LOAD_FAST_BORROW') and op.argval == source.argval:
            observations[op.offset] = None


def _partial_response(function, ops, i, *, width=2):
    # Resolve the actual functools.partial constructor before treating
    # its first argument as a saved prediction for a later local call.
    j = i - 1
    if j >= 0 and ops[j].opname == 'PUSH_NULL':
        j -= 1
    if j < 0:
        return False
    if ops[j].opname in ('LOAD_ATTR', 'LOAD_METHOD') and j:
        module = _observation_target(function, ops, ops[j - 1])
        target = vars(module).get(ops[j].argval) if type(module) is ModuleType else None
    else:
        target = _observation_target(function, ops, ops[j])
    if target is not partial:
        return False
    end = _receiver_call_end(ops, i, keyword_call=True)
    if end is None or not _partial_first_argument(ops, i + width, end):
        return False
    marker = j - 1 - (ops[j].opname in ('LOAD_ATTR', 'LOAD_METHOD'))
    return end + 1, marker


def _partial_first_argument(ops, start, end):
    # A partial can retain a different callable if an intermediate field
    # was read or a reference was saved while building the first argument.
    if ops[end].opname not in ('CALL', 'CALL_KW'):
        return False
    above = 0
    for op in ops[start:end]:
        above = _stack_above(op, above)
        if above is None:
            return False
    return above + 1 == ops[end].arg + (ops[end].opname == 'CALL_KW')


def _model_observations(function, local, model=_MISSING):
    # Verify the actual builtin and the literal operands. A type test reads
    # the model but never passes it to the constructor it mentions. Treat
    # getattr(model, 'classes_', ...) as the same lookup as model.classes_.
    code = function.__code__
    if not code.co_freevars and not any(key in code.co_names for key in (
            'isinstance', 'issubclass', 'getattr', 'hasattr', 'is_classifier', 'check_is_fitted', 'type')):
        return {}
    ops = _scoring_grid_instructions(code)
    observations = {}
    for i, load in enumerate(ops):
        if load.opname not in ('LOAD_GLOBAL', 'LOAD_DEREF', 'LOAD_FAST', 'LOAD_FAST_BORROW'):
            continue
        j = i + 1
        j += j < len(ops) and ops[j].opname == 'PUSH_NULL'
        if (j + 1 >= len(ops) or ops[j].opname not in ('LOAD_FAST', 'LOAD_FAST_BORROW', 'LOAD_DEREF')
                or ops[j].argval != local):
            continue
        fn = _observation_target(function, ops, load)
        if not any(fn is op for op in (isinstance, issubclass, getattr, hasattr, is_classifier, check_is_fitted, type)):
            continue
        k = j + 1
        count = 2
        field = None
        default_operand = None
        if fn is type:
            count = 1
        elif fn is is_classifier or fn is check_is_fitted:
            if model is not _MISSING and not _prediction_metadata(model, (('field', 'classes_'),)):
                continue
            count = 1
            # A literal check for the stored winner only reads the fitted
            # attribute. An arbitrary attribute can execute a descriptor.
            if (fn is check_is_fitted and _native_search_type(model)
                    and ops[k].opname == 'LOAD_CONST' and ops[k].argval == 'best_estimator_'
                    and _scoring_field(model, 'best_estimator_') is not _MISSING):
                k += 1
                count = 2
        elif fn is hasattr:
            if model is not _MISSING and not _prediction_metadata(model, (('field', 'classes_'),)):
                continue
            if ops[k].opname != 'LOAD_CONST' or ops[k].argval not in (
                    'classes_', 'n_features_in_', 'best_estimator_', 'fit', *_SCORING_RESPONSES):
                continue
            k += 1
        elif fn is getattr:
            if ops[k].opname != 'LOAD_CONST':
                continue
            field = ops[k].argval
            fitted = (_native_search_type(model)
                      and _scoring_field(model, 'best_estimator_') is not _MISSING)
            if field not in ('classes_', 'n_features_in_') and not (
                    fitted and (field == 'best_estimator_' or field in _SCORING_RESPONSES
                                and _native_step_method(model, field, 'BaseSearchCV', modules[BaseSearchCV.__module__]))):
                continue
            k += 1
            if (fitted and k < len(ops) and ops[k].opname in ('LOAD_FAST', 'LOAD_FAST_BORROW', 'LOAD_DEREF')
                    and ops[k].argval == local):
                # The fallback expression is evaluated even for a present
                # method. Its field reads are checked in their own right.
                if field == 'best_estimator_':
                    default_operand = ops[k].offset
                k += 1
                while k < len(ops) and ops[k].opname == 'LOAD_ATTR':
                    default_operand = None
                    k += 1
                count += 1
            elif k < len(ops) and (ops[k].opname == 'LOAD_CONST'
                                 or ops[k].opname == 'BUILD_LIST' and not ops[k].arg):
                count += 1
                k += 1
        else:
            classes = 0
            while k < len(ops) and ops[k].opname in ('LOAD_GLOBAL', 'LOAD_DEREF', 'LOAD_FAST', 'LOAD_FAST_BORROW'):
                target = _observation_target(function, ops, ops[k])
                k += 1
                if type(target) is ModuleType and k < len(ops) and ops[k].opname == 'LOAD_ATTR':
                    target = vars(target).get(ops[k].argval)
                    k += 1
                if not any(target is cls for cls in (GridSearchCV, RandomizedSearchCV, BaseSearchCV,
                                                    Pipeline, BaseEstimator, FrozenEstimator)):
                    classes = 0
                    break
                classes += 1
            if not classes:
                continue
            if k < len(ops) and ops[k].opname == 'BUILD_TUPLE' and ops[k].arg == classes:
                k += 1
            elif classes != 1:
                continue
        k += k < len(ops) and ops[k].opname == 'PRECALL'
        if (k < len(ops) and ops[k].opname == 'CALL' and ops[k].arg == count
                and (fn is not type or _identity_operand(ops, k + 1))
                and not any(op.is_jump_target for op in ops[i + 1:k + 1])):
            if (field is None or model is _MISSING or field in ('best_estimator_', *_SCORING_RESPONSES)
                    or _prediction_metadata(model, (('field', field),))):
                if field in ('best_estimator_', *_SCORING_RESPONSES):
                    # A packed global load pushes its own NULL for getattr.
                    # Otherwise skip the explicit NULL belonging to getattr.
                    packed = load.opname == 'LOAD_GLOBAL' and load.arg & 1
                    marker = i - 1 if packed else i - 2
                    _record_response(observations, function, ops, k + 1, field, marker, ops[j], default_operand)
                else:
                    observations[ops[j].offset] = field
                if default_operand is not None:
                    observations[default_operand] = None
    return observations


def _scalar_search_parameter(model, code, ops, start):
    # A scalar selected from the shallow parameter dictionary cannot
    # expose a fitted model. Do not invoke a user getter to verify it.
    if getattr_static(model, 'get_params') is not BaseEstimator.get_params:
        return False
    end = _receiver_call_end(ops, start, keyword_call=True)
    if end is None or end + 2 >= len(ops) or ops[end].arg != 1:
        return False
    args = ops[start:end]
    if args and args[-1].opname == 'PRECALL':
        args = args[:-1]
    if not args or args[0].opname != 'LOAD_CONST' or args[0].argval is not False:
        return False
    if len(args) == 2:
        names = code.co_consts[args[1].arg] if args[1].opname == 'KW_NAMES' else args[1].argval
        if names != ('deep',):
            return False
    elif len(args) != 1:
        return False
    key, read = ops[end + 1:end + 3]
    if key.opname in ('LOAD_ATTR', 'LOAD_METHOD') and key.argval == 'get':
        call = end + 3
        call += call < len(ops) and ops[call].opname == 'PRECALL'
        if call >= len(ops) or ops[call].opname != 'CALL' or ops[call].arg != 1:
            return False
        key = read
    elif read.opname != 'BINARY_SUBSCR' and not (read.opname == 'BINARY_OP' and read.argrepr == '[]'):
        return False
    return (key.opname == 'LOAD_CONST' and type(key.argval) is str
            and id(type(_scoring_field(model, key.argval))) in _GRID_ATOMS)


def _bound_model_uses(function, local, model, implicit, *, score_sites=False):
    # Unwrapping a winner can rebind the original name. Keep checking
    # both the benchmark's response and the selected estimator's response.
    code = function.__code__
    observations = _model_observations(function, local, model)
    ignored = (*implicit, *_fit_capability_tests(function, {local: model}))
    search = _native_search_type(model)
    if search or type(model) is Pipeline:
        owner = BaseSearchCV if search else Pipeline
        ops = _scoring_grid_instructions(code)
        loads = ('LOAD_FAST', 'LOAD_FAST_BORROW', 'LOAD_DEREF')
        for i, load in enumerate(ops):
            if (load.opname not in loads or load.argval != local or load.offset in ignored
                    or load.offset in observations or i + 2 >= len(ops)):
                continue
            field = ops[i + 1]
            if (search and field.opname in ('LOAD_ATTR', 'LOAD_METHOD') and field.argval == 'get_params'
                    and _scalar_search_parameter(model, code, ops, i + 2)):
                ignored += (load.offset,)
                continue
            if field.opname != 'LOAD_ATTR' or field.is_jump_target:
                continue
            # partial(search.best_estimator_.predict, ...) binds the
            # winner. A later handoff exposes that same fitted receiver.
            method = ops[i + 2]
            if (search and field.argval == 'best_estimator_' and not load.is_jump_target
                    and _literal_response_field(field) and _literal_response_field(method)
                    and method.argval in _SCORING_RESPONSES
                    and (wrapped := _partial_response(function, ops, i, width=3))):
                winner = _scoring_field(model, field.argval)
                kind = type(winner)
                if (_stock_class(kind) is kind
                        and _native_step_method(winner, method.argval, kind.__name__, modules[kind.__module__])):
                    start, marker = wrapped
                    _record_response(observations, function, ops, start, method.argval, marker, load,
                                     parent=(('field', field.argval),))
                continue
            response = (field.argval in _SCORING_RESPONSES
                        and _native_step_method(model, field.argval, owner.__name__, modules[owner.__module__]))
            if response and (wrapped := _partial_response(function, ops, i)):
                start, marker = wrapped
                _record_response(observations, function, ops, start, field.argval, marker, load)
            elif ((response and _response_store(ops, i + 2) is not None)
                  or search and field.argval == 'best_estimator_' and _response_store(ops, i + 2, local) is not None):
                _record_response(observations, function, ops, i + 2, field.argval, i - 1, load)
        for field in observations.values():
            if type(field) is tuple:
                yield from field
    ignored += tuple(observations)
    partial_calls = (_local_response_partials(function)
                     if search or issubclass(type(model), Pipeline) else ())
    yield from _scoring_uses(code, local, implicit=ignored, score_sites=score_sites,
                             key_only_locals=_reads_only_local_keys(function), partial_calls=partial_calls)


def _namespace_alias(function, bindings):
    # A default, closure or imported name can expose the entire argument
    # table even if no instruction loads a particular parameter.
    members, used, bodies = _lexical_reads(function.__code__, True)
    roots = [value for name, value in bindings.items() if name in used]
    for body in bodies:
        for name in _binding_globals(body):
            value = function.__globals__.get(name)
            if value is _BUILTIN_LOCALS or value is vars:
                return True
            if id(type(value)) in _PLAIN_STORAGE_CONTAINERS or _native_partial(value):
                roots.append(value)
            elif members and value is not None:
                roots.extend(_stored_field(value, field) for field, _ in members
                             if not (field == 'locals' and value is modules.get('builtins')
                                     and _reads_only_local_keys(function)))
    # An application can store its reader on a class, a receiver or a
    # partial. Inspect only stored fields, without calling a descriptor.
    for value in _fit_objects_in_storage(roots, False, future=False, factory_inputs=True):
        if value is _BUILTIN_LOCALS or value is vars:
            return True
        if issubclass(type(value), type):
            for field, _ in members:
                reader = _stored_field(value, field)
                if type(reader) is staticmethod:
                    reader = reader.__func__
                if reader is _BUILTIN_LOCALS or reader is vars:
                    return True
    return False


def _hook_argument(function, position, *, selector=False):
    expanded = {}
    while type(function) is not FunctionType and id(function) not in expanded:
        expanded[id(function)] = function
        if _native_partial(function):
            bound = partial.args.__get__(function)
            slots = _partial_slots(bound)
            position = slots[position] if position < len(slots) else position + len(bound) - len(slots)
            function = partial.func.__get__(function)
        elif type(function) is MethodType:
            position += 1
            function = function.__func__
        else:
            function = _application_call(function)
    if type(function) is not FunctionType:
        return _MISSING
    code = function.__code__
    packed = position >= code.co_argcount
    if packed and not code.co_flags & inspect.CO_VARARGS:
        return None
    local = code.co_varnames[code.co_argcount + code.co_kwonlyargcount if packed else position]
    checks = _BENCHMARK_CHECKS.get()
    if checks is not None and function in checks.implicit_readers:
        return function, local, position, packed
    if local not in _lexical_reads(code, True)[1]:
        # A selector can retrieve its result table through a call to
        # locals() or vars(), even through a stored or pre-bound reader.
        # A helper may call that reader on its behalf. Require proof
        # that the selector does not consume such a call's result.
        if selector:
            ops = _receiver_instructions(code)
            for index, op in enumerate(ops):
                if op.opname in ('CALL', 'CALL_KW', 'CALL_FUNCTION_EX'):
                    if index + 1 == len(ops) or ops[index + 1].opname not in ('POP_TOP', 'RETURN_VALUE'):
                        return _MISSING
        return None
    return function, local, position, packed


def _hook_argument_uses(function, position, *, field_only=False, unknown=None, class_reads=False):
    argument = _hook_argument(function, position)
    if argument is _MISSING:
        return unknown
    if argument is None:
        return None
    function, local, position, packed = argument
    checks = _BENCHMARK_CHECKS.get()
    if checks is not None and function in checks.implicit_readers:
        return function, local, [((), None, 0, ())]
    code = function.__code__
    ignored = tuple(argument for argument, _ in _observed_argument_offsets(function, {}).values())
    observations = {} if packed else _model_observations(function, local)
    ignored += tuple(observations)
    uses = [((('field', name),), None, 0, ()) for name in observations.values() if name is not None]
    if class_reads and not packed and 'type' in code.co_names:
        observed = _observed_argument_offsets(function, {}, type_operand=local)
        if observed:
            ignored += tuple(argument for argument, _ in observed.values())
            uses.append(((('type', None),), None, 0, ()))
    for path, operation, count, keys in _scoring_uses(code, local, implicit=ignored,
                                                      key_only_locals=_reads_only_local_keys(function)):
        if packed and path and path[0][0] == 'key' and type(path[0][1]) is int:
            if path[0][1] >= 0 and path[0][1] != position - code.co_argcount:
                continue
            path = path[1:]
        if path or not field_only and operation not in _SCORING_RESPONSES:
            uses.append((path, operation, count, keys))
    return (function, local, uses) if uses else None


def _search_class(value):
    return (value is not BaseSearchCV and issubclass(type(value), type)
            and any(base is BaseSearchCV for base in type.__dict__['__mro__'].__get__(value)))


_CACHED_FUNCTION = type(_scoring_uses)  # functools.cache and lru_cache


_CV_DRIVERS = ('cross_validate', 'cross_val_score', 'cross_val_predict', 'learning_curve',
               'validation_curve', 'permutation_test_score')


_FIT_METHODS = ('fit', 'fit_transform', 'fit_predict', 'partial_fit', 'fit_resample')


def _fit_attribute(name):
    return type(name) is str and any(part in _FIT_METHODS for part in name.split('.'))


def _application_protocols(cls):
    # A Python collection can compute a comparison through implicit
    # dispatch (including Mapping.get, iteration and dynamic subscripts).
    # Inspect implementations, never the contents returned by executing one.
    for base in type.__dict__['__mro__'].__get__(cls):
        if base is object:
            break
        module = type.__dict__['__module__'].__get__(base)
        if (type(module) is str and (module.partition('.')[0] in stdlib_module_names or
                                     module.startswith(('numpy.', 'sklearn.', 'scipy.', 'pandas.', 'joblib.', 'dwd.')))):
            continue
        namespace = type.__dict__['__dict__'].__get__(base)
        for name, value in namespace.items():
            if (type(name) is str and name.startswith('__') and name.endswith('__')
                    and name not in ('__init__', '__new__')
                    and type(value) in (FunctionType, staticmethod, classmethod, partialmethod, _CACHED_FUNCTION)):
                yield value


def _library_function(function):
    module = function.__globals__.get('__name__')
    return (type(module) is str and (module.partition('.')[0] in stdlib_module_names
            or module.startswith(('numpy.', 'sklearn.', 'pandas.', 'joblib.', 'dwd.')))
            and module in modules and function.__globals__ is vars(modules[module]))


@lru_cache(maxsize=512)
def _import_sites(code):
    # Store names, never imported objects. A later fold can have a
    # different binding even though the hook's code has not changed.
    sites = []
    ops = _scoring_grid_instructions(code)
    for i, op in enumerate(ops[:-1]):
        if op.opname == 'IMPORT_NAME':
            name = op.argval
            level = ops[i - 2].argval if i >= 2 and ops[i - 2].opname == 'LOAD_CONST' else 0
            from_list = i and ops[i - 1].opname == 'LOAD_CONST' and ops[i - 1].argval is not None
            member = None
        elif op.opname == 'IMPORT_FROM':
            # import package.module as alias binds the module itself.
            # from package.module import fn binds one of its fields.
            member = op.argval if from_list else None
        else:
            continue
        store = ops[i + 1]
        if store.opname in ('STORE_FAST', 'STORE_DEREF'):
            source = name.partition('.')[0] if op.opname == 'IMPORT_NAME' and not from_list else name
            sites.append((store.argval, source, level, member))
    return tuple(sites)


def _local_import_bindings(function, bodies):
    # An import in either branch can reach a later call, including a
    # call in a closure. Keep every possible origin. Never import code or
    # invoke a module's dynamic attribute lookup during inspection.
    bound = {}
    for body in bodies:
        for local, name, level, member in _import_sites(body):
            package = function.__globals__.get('__package__')
            if type(level) is int and level > 0 and type(package) is str:
                parts = package.split('.')
                prefix = parts[:len(parts) - level + 1]
                name = '.'.join((*prefix, name) if name else prefix)
            module = modules.get(name)
            if type(module) is ModuleType:
                target = module if member is None else vars(module).get(member)
                if target is not None:
                    bound.setdefault(local, {})[id(target)] = target

    # A local alias can be used in the same body or captured by a
    # closure. Propagate the possible module objects along simple copies.
    aliases = {}
    for body in bodies:
        ops = _scoring_grid_instructions(body)
        for load, store in zip(ops, ops[1:]):
            if store.opname not in ('STORE_FAST', 'STORE_DEREF'):
                continue
            if load.opname == 'LOAD_GLOBAL':
                module = function.__globals__.get(load.argval)
                if type(module) is ModuleType:
                    bound.setdefault(store.argval, {})[id(module)] = module
            elif load.opname in ('LOAD_FAST', 'LOAD_FAST_BORROW', 'LOAD_DEREF'):
                aliases.setdefault(load.argval, set()).add(store.argval)
    pending = list(bound)
    while pending:
        name = pending.pop()
        for alias in aliases.get(name, ()):
            targets = bound.setdefault(alias, {})
            before = len(targets)
            targets.update(bound[name])
            if len(targets) > before:
                pending.append(alias)
    return bound


def _named_helpers(function, imports, ops):
    for i, load in enumerate(ops):
        if load.opname in ('LOAD_GLOBAL', 'LOAD_NAME') and load.argval.isidentifier():
            # Class bodies look up global helpers with LOAD_NAME.
            targets = (function.__globals__.get(load.argval),)
        elif imports and load.opname in ('LOAD_FAST', 'LOAD_FAST_BORROW', 'LOAD_DEREF'):
            targets = imports.get(load.argval, {}).values()
        else:
            continue
        for target in targets:
            j = i + 1
            while (type(target) is ModuleType and j < len(ops)
                   and ops[j].opname in ('LOAD_ATTR', 'LOAD_METHOD')):
                target = vars(target).get(ops[j].argval)
                j += 1
            if target is not None:
                yield target, j


def _metadata_class_use(function, body):
    # A live hook's class can be used to construct another hook. Hashing
    # that class or looking up a literal ordinary field does not do so.
    # Only exempt complete builtin calls, never a forwarded class value.
    if '__class__' in body.co_names or any(type(c) is str and c == '__class__' for c in body.co_consts):
        return True
    ops = _scoring_grid_instructions(body)
    observed = set()
    for i, op in enumerate(ops):
        if op.opname != 'LOAD_GLOBAL':
            continue
        target = function.__globals__.get(op.argval, function.__builtins__.get(op.argval))
        if target is type and op.offset not in observed:
            return True
        if target is getattr:
            j = i + 1
            j += j < len(ops) and ops[j].opname == 'PUSH_NULL'
            end = _receiver_call_end(ops, i + 1)
            # getattr(self.state, 'field') makes the same literal
            # selection as getattr(state, 'field'). Skip only a plain
            # attribute chain with no jump or call in the receiver.
            key = j + 1
            while (key < len(ops) and ops[key].opname == 'LOAD_ATTR' and not ops[key].is_jump_target
                   and (version_info < (3, 12) or not ops[key].arg & 1)):
                key += 1
            if (not op.arg & 1 or end is None or ops[end].arg not in (2, 3)
                    or key >= end or ops[j].opname not in (
                    'LOAD_FAST', 'LOAD_FAST_BORROW', 'LOAD_DEREF') or ops[key].opname != 'LOAD_CONST'
                    or type(ops[key].argval) is not str or any(step.opname not in (
                        'PRECALL', 'LOAD_CONST', 'LOAD_FAST', 'LOAD_FAST_BORROW', 'LOAD_DEREF')
                        for step in ops[key + 1:end])):
                return True
        if target is not hash or not op.arg & 1 or body is not function.__code__ or not body.co_argcount:
            continue
        end = _receiver_call_end(ops, i + 1)
        if end is None or ops[end].arg != 1:
            continue
        types = _observed_argument_offsets(function, {}, type_operand=body.co_varnames[0])
        unary = {**types, **_observed_argument_offsets(function, {})}
        j = i + 1
        while j < end and not ops[j].is_jump_target:
            if ops[j].offset in unary:
                j = unary[ops[j].offset][1] + 1
            elif ops[j].opname in ('LOAD_CONST', 'BUILD_TUPLE', 'PRECALL', 'PUSH_NULL'):
                j += 1
            else:
                break
        if j == end:
            observed.update(offset for offset in types if op.offset < offset < ops[end].offset)
    return False


def _may_fit_search(function, bindings, initial_receiver=None, *, responses=None, metadata=False):
    # Follow the fitting operation, not the spelling of a constructor. An
    # application can delegate construction to another module, or mention a
    # search class only in a type check. An unresolved fit on a new object
    # needs the same protection as a fit delegated to a native CV routine.
    pending = [(function, initial_receiver)]
    # A callable selected by a getter can itself own another live hook.
    # Defer inspection of their constructors until code selects a class.
    hook_types = {id(type(initial_receiver)): type(initial_receiver)} if metadata else None
    constructs = False
    seen = {}
    inspected = set()
    classes = {}
    attributes = set()
    receivers = {}
    selectors = set()
    operator_fields = set()
    parents = {}
    dynamic = False
    resolved = {}

    def parent_member(instance, mro, field):
        value = _mro_field(mro, field)
        if type(value) is property:
            value = value.fget
        elif type(value) is cached_property:
            value = value.func
        pending.append((value, instance))

    def member(owner, key):
        # The same receiver is often reached through several paths in
        # one inspection. Keep the object alive only for this pass and
        # revisit its current fields at the next hook.
        entry = resolved.get(id(owner))
        if entry is None:
            entry = resolved[id(owner)] = (owner, set())
            for hook in ('__getattribute__', '__getattr__'):
                lookup = getattr_static(type(owner), hook, None)
                if type(lookup) is FunctionType:
                    pending.append((lookup, owner))
        if key in entry[1]:
            return
        entry[1].add(key)
        value = _stored_field(owner, key)
        if type(value) is getattr(modules.get('sklearn.utils._available_if'), '_AvailableIfDescriptor', None):
            pending.append((_stored_field(value, 'check'), owner))
            pending.append((_stored_field(value, 'fn'), owner))
        elif type(value) is property and value.fget is not None:
            pending.append((value.fget, owner))
        elif type(value) is cached_property:
            pending.append((value.func, owner))
        elif type(value) in (partialmethod, _CACHED_FUNCTION):
            pending.append((value, owner))
        elif type(value) is classmethod:
            cls = owner if issubclass(type(owner), type) else type(owner)
            pending.append((value.__func__, cls))
        elif type(value) is FunctionType and (getattr_static(type(owner), key, None) is value
                                               or issubclass(type(owner), type)):
            pending.append((value, owner))
        else:
            pending.append((value, None))
            getter = getattr_static(type(value), '__get__', None)
            if type(getter) is FunctionType:
                pending.append((getter, value))

    while True:
        if not pending:
            # A stored getter and the application object it reads can
            # reach different functions. Resolve only names supplied to
            # this hook, without calling a getter or walking a namespace.
            fields = operator_fields | selectors if dynamic else operator_fields
            if metadata and (constructs or '__class__' in fields):
                pending.extend((kind, None) for key, kind in hook_types.items()
                               if (key, id(None)) not in seen)
            for instance, mro, checked in parents.values():
                for field in (attributes | fields) - checked:
                    checked.add(field)
                    parent_member(instance, mro, field)
            for field in fields:
                if _fit_attribute(field):
                    return True
                for owner in receivers.values():
                    member(owner, field)
            if not pending:
                return False
        helper, receiver = pending.pop()
        key = id(helper), id(receiver)
        if key in seen:
            continue
        seen[key] = helper, receiver
        if metadata and (helper is type or helper is getattr):
            constructs = True
        if (helper is BaseSearchCV.fit
                or any(helper is getattr(model_selection, name) for name in _CV_DRIVERS)):
            return True
        if type(helper) in (attrgetter, methodcaller):
            operator_fields.update(part for item in get_referents(helper)
                                   for name in (item if type(item) is tuple else (item,))
                                   if type(name) is str for part in name.split('.') if part.isidentifier())
        if _native_partial(helper) or type(helper) is partialmethod:
            if type(helper) is partialmethod:
                target, inputs = helper.func, [helper.args, helper.keywords]
            else:
                target = partial.func.__get__(helper)
                inputs = [partial.args.__get__(helper), partial.keywords.__get__(helper)]
            pending.append((target, receiver))
            for item in _fit_objects_in_storage(inputs, False, future=False, factory_inputs=True):
                if callable(item):
                    pending.append((item, None))
        elif type(helper) is _CACHED_FUNCTION:
            pending.append((_cached_function(get_referents(helper)), receiver))
        elif type(helper) is MethodType:
            if (responses is not None and type(helper.__func__) is FunctionType
                    and issubclass(type(helper.__self__), BaseEstimator)):
                operation = helper.__func__.__name__
                if type(operation) is str and operation in _SCORING_RESPONSES:
                    owner = helper.__self__
                    responses.setdefault(id(owner), (owner, set()))[1].add(operation)
            pending.append((helper.__func__, helper.__self__))
        elif type(helper) in (staticmethod, classmethod):
            pending.append((helper.__func__, None))
        elif type(helper) is FunctionType:
            code = helper.__code__
            module = helper.__globals__.get('__name__')
            if type(module) is str and module.startswith('sklearn.') and helper.__name__ in _FIT_METHODS:
                return True
            # Do not follow library bookkeeping (for example, weakref
            # cleanup callbacks) back into unrelated live worker state.
            if helper is not function and _library_function(helper):
                continue
            arguments = dict(bindings) if helper is function else dict(_stored_function_bindings(helper))
            if receiver is not None and code.co_argcount:
                arguments[code.co_varnames[0]] = receiver
            members, used, bodies = _lexical_reads(code, True)
            checks = _fit_capability_tests(helper, arguments)
            tests = set(checks.values())
            if tests and not any(body is not code and 'fit' in body.co_names for body in bodies):
                members = tuple(entry for entry in members if entry[0] != 'fit')
            # Attribute tests can run a Python property or a custom lookup
            # before they return a boolean. Include literal names in the
            # passive descriptor walk just like ordinary field reads.
            access = {name for name, value in arguments.items() if value is getattr or value is hasattr}
            if access.intersection(used) or any(
                    name in ('getattr', 'hasattr', 'attrgetter', 'methodcaller', '__getattribute__')
                    or helper.__globals__.get(name) is getattr or helper.__globals__.get(name) is hasattr
                    for body in bodies for name in body.co_names):
                dynamic = True
                inherited = '__class__' in code.co_freevars
                fields = {(op.argval, inherited) for body in bodies for op in _scoring_grid_instructions(body)
                          if op.opname == 'LOAD_CONST' and type(op.argval) is str and op.argval.isidentifier()
                          and (body is not code or op.offset not in tests)}
                fields.update((value, inherited) for name, value in arguments.items()
                              if name in used and type(value) is str and value.isidentifier())
                # A dynamic attribute read alone is not a fit. Look for
                # an actual fitting operation, a supplied search or a
                # constructor, independently of receiver and default syntax.
                if any(_fit_attribute(name) for name, _ in fields):
                    return True
                members = (*members, *fields)
            # A callback can supply a class and pass the new instance to
            # a separate helper. Pair the selected methods with the classes
            # seen at either end, independently of traversal order.
            if metadata and not constructs:
                constructs = any(_metadata_class_use(helper, body) for body in bodies)
            additional = {name for name, _ in members} - attributes
            if additional:
                attributes.update(additional)
                for cls in classes.values():
                    for name in additional:
                        member(cls, name)
            # A parent method can construct a search using an argument
            # supplied only at the call site. A lookup on the subclass can
            # select a different implementation from super().method(...).
            origin = arguments.get('__class__')
            if code.co_argcount and issubclass(type(origin), type):
                instance = arguments.get(code.co_varnames[0])
                cls = instance if issubclass(type(instance), type) else type(instance)
                mro = type.__dict__['__mro__'].__get__(cls)
                for i, base in enumerate(mro):
                    if base is origin:
                        if 'super' in code.co_names and not _direct_super_names(code):
                            # A helper can select the parent method on a
                            # super() object supplied as an argument.
                            parents.setdefault((id(instance), id(base)), (instance, mro[i + 1:], set()))
                            selectors.update(op.argval for body in bodies for op in _scoring_grid_instructions(body)
                                             if op.opname == 'LOAD_CONST' and type(op.argval) is str
                                             and op.argval.isidentifier())
                        for attribute, via_super in members:
                            if via_super:
                                parent_member(instance, mro[i + 1:], attribute)
                        break
            imports = _local_import_bindings(helper, bodies)
            for body in bodies:
                if any(name in body.co_names and (name != 'fit' or not tests or body is not code)
                       for name in (*_FIT_METHODS, *_CV_DRIVERS)):
                    return True
                # Resolve each named helper once per load. Module-qualified
                # and directly imported functions can lead to the same fit.
                # Keep the lookup live without traversing module namespaces.
                ops = _scoring_grid_instructions(body)
                if body is code and tests and any(op.argval == 'fit' and op.offset not in tests
                                                  for op in ops if op.opname in ('LOAD_ATTR', 'LOAD_METHOD',
                                                                                'LOAD_SUPER_ATTR', 'LOAD_GLOBAL')):
                    return True
                for target, j in _named_helpers(helper, imports, ops):
                    if type(target) is str and target.isidentifier():
                        selectors.add(target)
                        continue
                    if type(target) is ModuleType:
                        # A stored module may be passed to getattr or
                        # attrgetter. Resolve only the named fields of the
                        # loaded module. Never invoke its __getattr__.
                        receivers[id(target)] = target
                        for name, _ in members:
                            value = vars(target).get(name)
                            if callable(value):
                                pending.append((value, None))
                        continue
                    # Native constructors can also be handed to a driver
                    # whose implementation is outside the hook. Distinguish
                    # calls from a search class used in an isinstance test.
                    op = ops[j - 1]
                    if _search_class(target) and (op.opname == 'LOAD_METHOD' or op.arg & 1 and (
                            op.opname == 'LOAD_GLOBAL' or op.opname == 'LOAD_ATTR' and version_info >= (3, 12))):
                        return True
                    if callable(target) and not _search_class(target):
                        pending.append((target, None))
                    if issubclass(type(target), type):
                        for attribute, _ in members:
                            member(target, attribute)
                    elif j < len(ops) and ops[j].opname in ('LOAD_ATTR', 'LOAD_METHOD'):
                        member(target, ops[j].argval)
            implicit = tuple(checks)
            if metadata and receiver is not None and issubclass(type(receiver), type):
                implicit += tuple(_class_identity_reads(helper))
            for name, value in arguments.items():
                if name in used and type(value) is str and value.isidentifier():
                    selectors.add(value)
                if name not in used or id(type(value)) in _GRID_ATOMS:
                    continue
                for path, operation, _, _ in _scoring_uses(code, name, implicit=implicit,
                                                            key_only_locals=_reads_only_local_keys(helper)):
                    for owner, suffix in _candidate_path_inputs(value, (), path):
                        # A class captured by an enclosing function is
                        # also an ordinary operand of isinstance. Its
                        # presence alone does not construct a search.
                        if _search_class(owner):
                            if operation == '__call__':
                                return True
                            if operation is None and not suffix:
                                continue
                        if responses is not None and issubclass(type(owner), BaseEstimator):
                            # A delegated parent may pass an existing model
                            # on to a helper that selects its response.
                            responses.setdefault(id(owner), (owner, set()))
                        if not suffix and operation not in (None, '__call__'):
                            member(owner, operation)
                            if operation in _SCORING_RESPONSES and issubclass(type(owner), BaseEstimator):
                                if responses is not None:
                                    responses.setdefault(id(owner), (owner, set()))[1].add(operation)
                                continue
                        # A factory can be selected through an application
                        # record or a runtime table index. Use the same
                        # passive storage walk as for the model it receives.
                        visit = id(owner), id(code)
                        if visit in inspected:
                            continue
                        inspected.add(visit)
                        for item in _fit_objects_in_storage([owner], False, future=False, factory_inputs=True,
                                                            hook_types=hook_types):
                            if (responses is not None and not issubclass(type(owner), BaseEstimator)
                                    and issubclass(type(item), BaseEstimator)):
                                responses.setdefault(id(item), (item, set()))
                            if type(item) is str:
                                if item.isidentifier():
                                    selectors.add(item)
                                continue
                            if item is owner or not issubclass(type(item), _RUNTIME_STORAGE):
                                pending.extend((method, item) for method in _application_protocols(type(item)))
                            if callable(item):
                                pending.append((item, None))
                            if item is owner or not issubclass(
                                    type(item), (_RUNTIME_STORAGE, BaseEstimator, np.ndarray, np.generic)):
                                receivers[id(item)] = item
                                for attribute, _ in members:
                                    member(item, attribute)
        elif issubclass(type(helper), type):
            # An application can construct a comparison object whose
            # initializer builds the search from the supplied template.
            module = type.__dict__['__module__'].__get__(helper)
            if type(module) is str and module.partition('.')[0] not in stdlib_module_names and not (
                    module.startswith(('sklearn.', 'numpy.', 'scipy.', 'pandas.', 'joblib.', 'dwd.'))):
                classes[id(helper)] = helper
                receivers[id(helper)] = helper
                for name in attributes:
                    member(helper, name)
            member(helper, '__init__')
            member(helper, '__new__')
            # No instance exists until the hook runs. Its class still
            # resolves ordinary methods selected by self.method(...).
            pending.extend((method, helper) for method in _application_protocols(helper))
            call = getattr_static(type(helper), '__call__', None)
            if type(call) is FunctionType:
                pending.append((call, helper))
        elif callable(helper):
            call = _application_call(helper)
            if call is not None:
                pending.append((call, None))


def _prediction_metadata(value, path):
    # Reading a native classifier's plain class labels (or its feature
    # count) does not supply the classifier to a private comparison.
    if path and path[0] == ('field', 'best_estimator_') and type(value) is Pipeline:
        # A scorer shared by pipelines and searches can unwrap a winner
        # only on the search branch. A plain pipeline has no such field.
        return (getattr_static(value, 'best_estimator_', _MISSING) is _MISSING
                and getattr_static(Pipeline, '__getattr__', _MISSING) is _MISSING)
    if not path or path[0] not in (('field', 'classes_'), ('field', 'n_features_in_')):
        return False
    if _native_search_type(value):
        value = _scoring_field(value, 'best_estimator_')
    # Follow the native property to the stored result. A seed, a splitter
    # or an earlier refit selector is not consulted by this read. Keep the
    # stronger numeric fit proof separate for arithmetic on predictions.
    name = path[0][1]
    visited = set()
    while type(value) in (Pipeline, FrozenEstimator):
        if id(value) in visited:
            return False
        visited.add(id(value))
        if type(value) is Pipeline:
            value = _pipeline_entry(value, -1 if name == 'classes_' else 0)[1]
        else:
            value = _scoring_field(value, 'estimator')
    if not issubclass(type(value), BaseEstimator) or _stock_class(type(value)) is not type(value):
        return False
    field = _scoring_field(value, name)
    if name == 'classes_':
        return (type(field) is np.ndarray and not field.dtype.metadata
                and (not field.dtype.hasobject or field.dtype.kind == 'O'
                     and all(id(type(label)) in _GRID_ATOMS for label in field.flat)))
    return type(field) is int


def _factory_response(value, operation):
    # Estimator responses have their own binding-aware inspection. It
    # accounts for defaults replaced by positional and keyword arguments.
    # A callback's own score or predict helper is a separate operation.
    return (operation in _SCORING_RESPONSES and issubclass(type(value), BaseEstimator)
            and (type(value) is FrozenEstimator or _stock_class(type(value)) is type(value)
                 or type(_stored_field(value, operation)) in (FunctionType, staticmethod, classmethod)))


class _BenchmarkChecks:
    def __init__(self):
        self.searches = {}
        self.wrappers = {}
        self.fits = {}
        self.changes = {}
        self.aliases = {}
        self.exposed = {}
        self.pending_exposures = {}
        self.exposure_roots = {}
        self.numeric = {}
        self.configurations = {}
        self.alias_conflicts = set()
        self.has_selection = False
        self.candidate_scorers = {}
        self.factories = set()
        self.implicit_readers = set()
        self.forwarded = {}
        self.observations = {}
        self.protected_counts = (0, 0)
        self.check_scope = None

    def check_candidate(self, model, *, owner=None, layers=(), ancestors=()):
        # sklearn supplies the configured estimator as the first argument
        # to an application scorer. Its fields can select a benchmark that
        # is absent from the scorer's own closure and keyword arguments.
        for selection in self.candidate_scorers.get(id(owner), {}).values():
            self.check_argument(model, selection, ancestors, layers)

    def check_argument(self, model, selection, ancestors, layers=()):
        function, local, uses = selection
        factory = function in self.factories or _may_fit_search(function, dict(_stored_function_bindings(function)))

        def operations():
            for path, name, count, keys in uses:
                binding = (model, function, local)
                if path == (('type', None),):
                    # Native type() cannot reach a fitted instance field.
                    # Class attributes and callable defaults remain exposed.
                    self.expose(type(model))
                    inputs = ((type(model), ()),)
                    binding = None
                else:
                    inputs = _candidate_path_inputs(model, layers, path)
                for value, suffix in inputs:
                    if not factory and name is None and not _prediction_metadata(value, suffix):
                        self.forwarded[id(value)] = value
                    if factory and not _factory_response(value, name) and not _prediction_metadata(value, suffix):
                        self.retain_factory_input(value, None if suffix else name)
                    if id(type(value)) in _PLAIN_STORAGE_CONTAINERS or type(value) is deque:
                        self.expose(value, receiver_only=type(value) is list and not suffix and name == 'append')
                    for item, operation in _scoring_objects(value, suffix, name, count, keys, (), binding):
                        if (issubclass(type(item), BaseSearchCV) and operation in (None, 'fit')
                                and (operation is None or name == 'fit')):
                            self.uncertain(item)
                        yield item, operation
        _check_scoring_operations(operations(), ancestors, False, ())

    def qualify_predictions(self, model):
        self.check_exposures()
        if self.numeric and not _numeric_benchmark_predictions(model):
            for search, bindings in self.numeric.values():
                self.uncertain(search, bindings.values())

    def expose(self, value, *, receiver_only=False):
        key = id(value)
        if receiver_only:
            # An exact list.append changes that list but gives its existing
            # elements to no application operation.
            self.exposed[key] = value
            for search in self.aliases.get(key, {}).values():
                self.configuration_exposed(search)
        elif (id(type(value)) not in _GRID_ATOMS and value is not _MISSING
              and self.exposure_roots.get(key) is not value):
            self.exposure_roots[key] = value
            self.pending_exposures[key] = value

    def check_exposures(self):
        # A separate metric can consume an earlier result. Revisit a
        # prediction-only input if another hook can fit a model or change
        # a configuration, before control passes to either hook.
        if self.observations and (self.factories or self.fits or self.changes or self.has_selection):
            for search, values in self.observations.values():
                self.uncertain(search, values.values())
            self.observations.clear()
        # One metric can supply a fitted pipeline or refit callable through
        # a shared record. A sibling can consume and remove it during this
        # same fold. Inspect the source before the first metric executes.
        if self.factories and self.forwarded:
            self.retain_wrappers(list(self.forwarded.values()), members=True)
            self.forwarded.clear()
        if (not self.pending_exposures or not self.aliases
                or not self.has_selection and self.fits.keys() <= self.searches.keys()):
            return
        # A consumer of a tuple, dict view, bound method, partial or owner
        # can reach an aliased row without being given the row itself. Use
        # the same physical-storage boundaries as the scorer inspector.
        reached = {}
        for _ in _fit_objects_in_storage(list(self.pending_exposures.values()), False, future=False,
                                         capabilities=True, footprint=reached):
            pass
        self.pending_exposures.clear()
        self.exposed.update(reached)
        for key in self.aliases.keys() & reached.keys():
            for search in self.aliases[key].values():
                self.configuration_exposed(search)

    def configuration_exposed(self, search):
        key = id(search)
        self.alias_conflicts.add(key)
        if key in self.fits:
            self.uncertain(search)
            if self.searches.get(key) is search:
                # A sibling can substitute a different supplied benchmark
                # or wrapper via the aliased selection before the call.
                for origin in self.exposed.values():
                    if issubclass(type(origin), FrozenEstimator):
                        self.wrappers[id(origin)] = origin
                    elif issubclass(type(origin), BaseSearchCV):
                        self.searches[id(origin)] = origin

    def remember_route(self, search, selection):
        if selection:
            self.has_selection = True
        for value in selection:
            key = id(value)
            self.aliases.setdefault(key, {})[id(search)] = search
            if self.exposed.get(key) is value:
                self.configuration_exposed(search)

    def remember_configuration(self, search, replacements=()):
        # A sibling callback can be supplied just the grid dictionary, its
        # rows, a list of choices, or the template, without the search itself.
        # Index physical configuration identities for those other consumers.
        if replacements:
            retained = self.configurations.setdefault(id(search), {})
            for value in replacements:
                retained[id(value)] = value
            pending = list(replacements)
            if self.searches.get(id(search)) is search:
                self.uncertain(search, replacements)
        else:
            pending = [_stored_field(search, _search_grid_field(search) or 'param_grid'),
                       _stored_field(search, 'estimator')]
        seen = set()
        opaque = []
        while pending:
            value = pending.pop()
            key = id(value)
            if key in seen:
                continue
            seen.add(key)
            kind = type(value)
            if kind is tuple:
                pending.extend(value)
                continue
            if kind is list:
                pending.extend(value)
            elif kind is dict:
                pending.extend(value.values())
            elif issubclass(kind, BaseEstimator):
                pending.extend(_stored_field(value, name) for name in _parameters(kind))
            else:
                if id(kind) not in _GRID_ATOMS and id(kind) not in _BENCHMARK_SCALARS:
                    opaque.append(value)
                continue
            self.aliases.setdefault(key, {})[id(search)] = search
            if self.exposed.get(key) is value:
                self.configuration_exposed(search)
        if opaque:
            # A custom choice sequence or stored provider can retain its
            # mutable backing rows independently of its container identity.
            reached = {}
            for _ in _fit_objects_in_storage(opaque, False, future=False, capabilities=True, footprint=reached):
                pass
            for key, value in reached.items():
                self.aliases.setdefault(key, {})[id(search)] = search
                if self.exposed.get(key) is value:
                    self.configuration_exposed(search)

    def use(self, search, hook, *, change=False):
        current, others = (self.changes, self.fits) if change else (self.fits, self.changes)
        key = id(search)
        if key in others and any(other is not hook for other in others[key]):
            self.uncertain(search)
        current.setdefault(key, set()).add(hook)
        if not change and key in self.alias_conflicts:
            self.configuration_exposed(search)

    def uncertain(self, search, inputs=(), *, observation=False):
        if search is None or not inputs and id(search) in self.searches:
            return
        # Collect identities from the supplied inputs, without following
        # module namespaces. This also covers a new search reconstructed
        # from a supplied template and aliases of a pre-bound clone method.
        configurations = self.configurations.get(id(search), {}).values()
        roots = [search, *configurations, *inputs]
        # A fitted response is checked separately, including application
        # steps. Retaining its template does not itself invoke a new fit.
        # Defer the extra live ownership check until a hook can fit,
        # reconfigure or select a search. Explicit fits and opaque callable
        # inputs always take the full check.
        if (observation and _native_search_type(search)
                and _scoring_field(search, 'best_estimator_') is not _MISSING
                and not (self.factories or self.fits or self.changes or self.has_selection)):
            _, values = self.observations.setdefault(id(search), (search, {}))
            values.update((id(root), root) for root in roots)
            return
        if self.retain_wrappers(roots):
            self.searches[id(search)] = search

    def retain_wrappers(self, inputs, *, members=False):
        # These are live inputs. Reconfiguring a benchmark can leave its
        # previous winner in result rows, an application field or a nested
        # fitted model. Use the same physical storage as for other supplied
        # objects, including the estimator behind each frozen wrapper.
        found = False
        # A descriptor can use class storage directly. Visit those classes
        # on this pass instead of collecting paths and walking them again.
        for item in _fit_objects_in_storage(inputs, False, future=False, live_estimators=True,
                                             capabilities=members, class_exposed=members):
            if issubclass(type(item), FrozenEstimator):
                self.wrappers[id(item)] = item
                found = True
        return found

    def retain_factory_input(self, supplied, operation, seen=None):
        # A static method or a callable stored on an instance receives its
        # own inputs, not the other fields of the object used to read it.
        if seen is None:
            seen = set()
        key = id(supplied), operation
        if key in seen:
            return
        seen.add(key)
        if operation == '__call__' and _saved_native_response(supplied):
            return
        target = supplied
        if operation:
            method = _stored_field(supplied, operation)
            if _saved_native_response(method) and _scoring_field(supplied, operation) is method:
                return
            if type(method) is classmethod:
                target = supplied if issubclass(type(supplied), type) else type(supplied)
            elif type(method) is staticmethod:
                target = method.__func__
            elif type(method) in (cached_property, partialmethod, _CACHED_FUNCTION, property):
                getter = (method.fget if type(method) is property else
                          method.func if type(method) is cached_property else None)
                # A getter returning a private comparison factory may
                # never read its receiver. Retain its own stored inputs
                # without also publishing unrelated prediction fields.
                if type(getter) is FunctionType and getter.__code__.co_argcount:
                    code = getter.__code__
                    # Zero-argument super() reads the receiver through
                    # the frame on Python 3.11 without loading it by name.
                    if '__class__' not in code.co_freevars and code.co_varnames[0] not in _lexical_reads(code, True)[1]:
                        self.retain_wrappers([getter], members=True)
                        return
                self.retain_wrappers([supplied, method], members=True)
                return
            elif _search_class(method) or (callable(method) and _scoring_field(supplied, operation) is method):
                target = method
            elif (type(method) is FunctionType and method.__code__.co_argcount
                  and getattr_static(type(supplied), operation, None) is method):
                # A factory can read self.cv without receiving the predictor
                # that another expression on this callback uses for prediction.
                code = method.__code__
                receiver = code.co_varnames[0]
                if '__class__' in code.co_freevars:
                    self.retain_wrappers([supplied, method], members=True)
                    return
                self.retain_wrappers([method])
                if receiver in _lexical_reads(code, True)[1]:
                    for path, action, _, _ in _scoring_uses(code, receiver):
                        for value, suffix in _candidate_path_inputs(supplied, (), path):
                            if suffix:
                                self.retain_wrappers([value], members=True)
                            elif not _factory_response(value, action):
                                self.retain_factory_input(value, action, seen)
                return
        # At a control-flow join a method call may expose its receiver
        # without a resolved operation. Include stored descriptor inputs.
        members = (issubclass(type(target), type) and not _search_class(target)
                   or operation is None and not issubclass(type(target), (
                       BaseEstimator, np.ndarray, np.generic, FunctionType, MethodType, partial))
                   and id(type(target)) not in _PLAIN_STORAGE_CONTAINERS)
        self.retain_wrappers([target], members=members)

    def inspect_hook(self, function, bindings, changes, numeric, discarded=(), *, responses=None):
        code = function.__code__
        hook = object()
        used = _lexical_reads(code, True)[1]
        identity = _observed_argument_offsets(function, bindings)
        ignored = (*discarded, *(argument for argument, end in identity.values()))
        fixed = {}
        factory = _may_fit_search(function, bindings, responses=responses)
        if not _library_function(function):
            _check_model_metadata(function, bindings, used)
        # Passing self through a native prediction implementation does
        # not publish the model to another metric.
        forwards = not factory and not _library_function(function)
        if factory:
            self.factories.add(function)
        if (factory or forwards) and _namespace_alias(function, bindings):
            self.implicit_readers.add(function)
            if factory:
                self.retain_wrappers(list(bindings.values()), members=True)
            else:
                # A publisher can read a model or edit a live parameter
                # row through its namespace without fitting anything.
                for value in bindings.values():
                    if id(type(value)) not in _GRID_ATOMS:
                        self.forwarded[id(value)] = value
                        self.expose(value)

        def certified(search):
            if id(search) not in fixed:
                fixed[id(search)] = _fixed_benchmark_call(function, bindings, search, numeric, identity)
                if fixed[id(search)] and len(numeric) >= 2 and numeric[1] in used:
                    self.numeric[id(search)] = search, bindings
            return fixed[id(search)]

        # Passing a plain row as the value of a verified native setter
        # preserves the row's contents. An operation *on* that row still
        # exposes it and can affect another hook's candidate assignment.
        passed = {id(option) for search, change in changes if type(change) is tuple
                  and change[0] is _SCORING_GRID and certified(search)
                  for option in change[1].values()}
        for search, change in changes:
            if type(change) is not tuple or change[0] is not _SCORING_GRID:
                continue
            if len(change) > 4 and change[4] is not None:
                # Native **kwargs expansion reads the exact plain dict. A
                # different consumer can still replace one of its entries.
                self.remember_route(search, (change[4],))
                if certified(search):
                    passed.add(id(change[4]))
            # A setter can install a still-aliased table. Its currently
            # safe rows are no evidence about that table after another
            # reached hook operates on it.
            replacements = [value for key, value in change[1].items() if value is not _MISSING
                            and key in ('estimator', 'param_grid', 'param_distributions')]
            if replacements:
                self.remember_configuration(search, replacements)
            if change[2]:
                self.use(search, hook)
                if not certified(search):
                    self.uncertain(search, bindings.values())
        for local, value in bindings.items():
            if local not in used or id(type(value)) in _GRID_ATOMS:
                continue
            for path, operation, _, _ in _bound_model_uses(function, local, value, ignored):
                selected = value
                selection = []
                for kind, name in path:
                    if (issubclass(type(selected), BaseSearchCV)
                            and name in ('estimator', 'param_grid', 'param_distributions')):
                        # A stored configuration can be read without
                        # fitting the search. Revisit it before execution
                        # if a sibling hook can fit or change a benchmark.
                        if not factory and operation is None and _native_search_type(selected):
                            self.uncertain(selected, bindings.values(), observation=True)
                            break
                        self.use(selected, hook, change=True)
                        if operation not in _SCORING_RESPONSES and not certified(selected):
                            self.uncertain(selected, bindings.values())
                        break
                    parent = selected
                    selection.append(parent)
                    if kind == 'field':
                        selected = _scoring_field(selected, name)
                    elif type(selected) is Pipeline:
                        selected = _pipeline_entry(selected, name)[1]
                    elif type(selected) is dict and all(type(key) in (str, int) for key in tuple(selected)):
                        selected = dict.get(selected, name, _MISSING)
                    elif (type(selected) in (list, tuple) and type(name) is int
                          and -len(selected) <= name < len(selected)):
                        selected = selected[name]
                    else:
                        selected = _MISSING
                    if selected is _MISSING:
                        if not (issubclass(type(parent), BaseSearchCV) and certified(parent)):
                            if (forwards and not _factory_response(parent, operation)
                                    and not _prediction_metadata(parent, ((kind, name),))):
                                self.forwarded[id(parent)] = parent
                            if (factory and not _factory_response(parent, operation)
                                    and not _prediction_metadata(parent, ((kind, name),))):
                                # A stored property can retain the template
                                # solely in its getter's closure.
                                self.retain_wrappers([parent], members=kind == 'field')
                            self.expose(parent)
                        break
                else:
                    supplied = selected
                    # Calling a saved, verified prediction method has the
                    # same receiver as spelling out benchmark.predict(X).
                    # Passing the method as data still exposes the receiver.
                    if operation == '__call__' and _saved_native_response(supplied):
                        continue
                    if type(selected) is MethodType:
                        selected = selected.__self__
                    if (type(selected) is FunctionTransformer and operation in ('transform', 'inverse_transform')
                            and _native_transform_dispatch(selected)
                            and _fixed_benchmark_call(function, bindings, selected, numeric, identity, forward=operation)):
                        fixed[id(selected), operation] = len(numeric) >= 2 and numeric[1] in used
                    elif issubclass(type(selected), BaseSearchCV):
                        if (operation in _SCORING_RESPONSES and _native_search_type(selected)
                                and _native_step_method(selected, operation, 'BaseSearchCV',
                                                        modules[BaseSearchCV.__module__])):
                            continue
                        if operation == 'fit':
                            self.use(selected, hook)
                            self.remember_route(selected, selection)
                            self.remember_configuration(selected)
                            if certified(selected):
                                continue
                        # Native set_params may only update the search's
                        # configuration. The existing setter/row check and
                        # the consumer of that configuration own this case.
                        if operation == 'set_params':
                            updates = [op[1] for obj, op in changes if obj is selected
                                       and type(op) is tuple and op[0] is _SCORING_GRID]
                            # A fixed setter selecting only whole steps cannot
                            # enable a frozen assignment in a sibling scorer.
                            if not (len(updates) == 1 and certified(selected)
                                    and self.passive_grid(selected, updates[0])):
                                self.use(selected, hook, change=True)
                        elif not certified(selected):
                            read = operation is None or (operation == 'get_params' and not factory
                                                         and getattr_static(selected, operation) is BaseEstimator.get_params)
                            self.uncertain(selected, bindings.values(), observation=read)
                    elif not (operation is None and id(selected) in passed):
                        if (forwards and not _factory_response(supplied, operation)
                                and id(type(supplied)) not in _GRID_ATOMS):
                            self.forwarded[id(supplied)] = supplied
                        if factory and not _factory_response(supplied, operation):
                            self.retain_factory_input(supplied, operation)
                        if (operation in _SCORING_RESPONSES and _stock_class(type(selected)) is type(selected)
                                and _native_step_method(selected, operation, type(selected).__name__,
                                                        modules[type(selected).__module__])):
                            continue
                        self.expose(supplied, receiver_only=type(supplied) is list and operation == 'append')
        return fixed

    @staticmethod
    def passive_grid(search, options):
        field = _search_grid_field(search)
        if set(options) != {field} or not _fixed_benchmark_data(options[field], set()):
            return False
        return all(all(not _may_set_predictor(name) for name in row) for row in _grid_rows(options[field], field))

    def enter(self, stack):
        if self.check_scope is not None:
            self.check_scope()
        self.check_exposures()
        counts = len(self.searches), len(self.wrappers)
        if self.wrappers and counts != self.protected_counts:
            if version_info < (3, 12):
                raise ValueError(_UNKNOWN_NESTED)
            from ._nested_search_guard import guarded_scope
            self.check_scope = stack.enter_context(guarded_scope((self.searches, self.wrappers)))
            self.protected_counts = counts


def _check_scoring_inputs(function, keywords, positional, ancestors, supplied, *, array_target=False, routing=None,
                          verify_predictions=False, selection=(), leading=()):
    if not leading and _plain_scoring_inputs(function, keywords, supplied):
        checks = _BENCHMARK_CHECKS.get()
        if checks is None or type(function) is not FunctionType:
            return
        # A table with only scalar choices can also be the live grid of a
        # benchmark fitted by a different metric. Native built-in metrics
        # have no application hook that can edit such a table.
        module = function.__globals__.get('__name__')
        if not (type(module) is str and module.startswith('sklearn.') and module in modules
                and function.__globals__ is vars(modules[module])):
            arguments = dict.copy(keywords)
            if supplied is not None:
                arguments.update(dict.items(supplied))
            bindings = _scoring_bindings(function, (), positional, arguments)
            used = _lexical_reads(function.__code__, True)[1] if bindings else ()
            # A plain scorer can still access its candidate by calling a
            # module alias of locals(), even with no stored argument.
            implicit = _namespace_alias(function, bindings)
            if implicit:
                checks.implicit_readers.add(function)
            # Another metric can populate an initially empty cell. A
            # synchronous fit can therefore consume a forwarded model
            # even if no argument or closure value was present on entry.
            if (bindings or function.__closure__) and _may_fit_search(function, bindings):
                checks.factories.add(function)
            ignored = tuple(argument for argument, _ in _observed_argument_offsets(function, bindings).values()) if bindings else ()
            for name, value in bindings.items():
                if implicit or name in used and _scoring_uses(function.__code__, name, implicit=ignored,
                                                              key_only_locals=_reads_only_local_keys(function)):
                    checks.expose(value)
        return
    operations = _scoring_transformers(function, keywords, positional, supplied, leading=leading,
                                       array_target=array_target, routing=routing)
    _check_scoring_operations(operations, ancestors, verify_predictions, selection)


def _check_scoring_operations(operations, ancestors, verify_predictions, selection):
    # A dispatch exception can retain a suspended generator in its traceback
    # until a different worker collects it. The synchronous consumer owns
    # the cache and restores its context on every return or exception.
    token = _EMPTY_SCORING_INPUTS.set({}) if _EMPTY_SCORING_INPUTS.get() is None else None
    try:
        return _inspect_scoring_operations(operations, ancestors, verify_predictions, selection)
    finally:
        if token is not None:
            _EMPTY_SCORING_INPUTS.reset(token)


def _inspect_scoring_operations(operations, ancestors, verify_predictions, selection):
    inspected = {}
    changes = []
    possible_fits = set()
    for item, operation in operations:
        if type(operation) is tuple and operation[0] is _SCORING_GRID:
            changes.append((item, operation[1], operation[2], len(operation) > 3 and operation[3]))
            continue
        visit = id(item), operation
        if visit in inspected or id(item) in ancestors:
            continue
        inspected[visit] = item
        calls = None
        if type(operation) is tuple:
            calls = {operation[0]: operation[1:]}
            operation = operation[0]
        if issubclass(type(item), BaseSearchCV):
            # A direct native prediction reads the fitted winner. A fit or
            # opaque consumer may evaluate the search's configured grid.
            response = (operation in _SCORING_RESPONSES and _native_search_type(item)
                        and _native_step_method(item, operation, 'BaseSearchCV', modules[BaseSearchCV.__module__]))
            if not response:
                possible_fits.add(id(item))
                if selection and (checks := _BENCHMARK_CHECKS.get()) is not None:
                    checks.remember_route(item, selection)
                if verify_predictions and (checks := _BENCHMARK_CHECKS.get()) is not None:
                    checks.numeric[id(item)] = item, {}
                for _ in _configured_roots(item, (), True, ancestors, exposed=operation != 'fit'):
                    pass
            if _stored_field(item, 'best_estimator_', _MISSING) is not _MISSING and operation != 'fit':
                methods = ((operation,),) if response else (*_DELEGATED_RESPONSES, ('inverse_transform',))
                observer = _MODEL_OBSERVER.set(not response)
                token = _MODEL_RESPONSES.set(methods)
                try:
                    _check_fitted_responses(item, ancestors, response_calls=calls)
                finally:
                    _MODEL_RESPONSES.reset(token)
                    _MODEL_OBSERVER.reset(observer)
            continue
        if not issubclass(type(item), FunctionTransformer):
            observer = _MODEL_OBSERVER.set(False)
            methods = ((operation,),) if operation else (*_DELEGATED_RESPONSES, ('inverse_transform',))
            token = _MODEL_RESPONSES.set(methods)
            try:
                _check_fitted_responses(item, ancestors, response_calls=calls)
            finally:
                _MODEL_RESPONSES.reset(token)
                _MODEL_OBSERVER.reset(observer)
            continue
        forwarded = calls.get(operation) if calls is not None else None
        numeric_rows = bool(forwarded and forwarded[0] is _NUMERIC_TRANSFORM_ROWS)
        if numeric_rows or verify_predictions:
            _check_scoring_transformer(item, operation, ancestors, numeric_rows=numeric_rows,
                                       verify_predictions=verify_predictions or forwarded[1])
        else:
            _check_scoring_transformer(item, operation, ancestors)
    changed_fields = {}
    active_changes = possible_fits.union(id(search) for search, _, direct, _ in changes if direct)
    for search, options, direct, field_store in changes:
        if id(search) in active_changes:
            fields = changed_fields.setdefault(id(search), set())
            if fields and (len(fields) != 1 or set(options) != fields):
                # Separate configuration calls can combine a new template
                # with a different grid, including across conditional paths.
                raise ValueError(_UNKNOWN_NESTED)
            fields.update(options)
        if id(search) in ancestors or not (direct or id(search) in possible_fits):
            continue
        if any(value is _MISSING for value in options.values()):
            checks = _BENCHMARK_CHECKS.get()
            if (field_store and checks is not None and checks.searches.get(id(search)) is search
                    and set(options) == {_search_grid_field(search)}):
                continue
            raise ValueError(_UNKNOWN_NESTED)
        layers = ({key: (value,) for key, value in options.items()},)
        for _ in _configured_roots(search, layers, True, ancestors):
            pass


def _check_scoring_transformer(item, operation, ancestors, *, numeric_rows=False, verify_predictions=False):
    if (operation in ('transform', 'inverse_transform') and _native_transformer_type(type(item))
            and _native_transform_dispatch(item) and type(validate := _scoring_field(item, 'validate')) is bool
            and (not validate or type(_scoring_field(item, 'accept_sparse')) is bool)
            and type(_scoring_field(item, 'feature_names_out')) in (str, type(None))):
        # Both native paths call _transform(X, func, kw_args), which
        # truth-tests and expands the mapping before invoking func.
        forward = operation == 'transform'
        function = _scoring_field(item, 'func' if forward else 'inverse_func')
        mapping = 'kw_args' if forward else 'inv_kw_args'
        keywords = _scoring_field(item, mapping)
        if keywords is None:
            keywords = {}
        if function is None:
            function = vars(modules[FunctionTransformer.__module__]).get('_identity', _MISSING)
        kind = type(keywords)
        if (function is not _MISSING and _callable_factory(function) is None
                and issubclass(kind, dict) and _stored_parameter_items(keywords) is not None
                and getattr_static(kind, '__len__') is dict.__len__
                and getattr_static(kind, '__bool__', _MISSING) is _MISSING
                and all(type(key) is str for key in dict.keys(keywords))):
            try:
                _check_scoring_inputs(function, keywords, 1, (*ancestors, id(item)), None,
                                      array_target=numeric_rows, verify_predictions=verify_predictions,
                                      selection=(item, keywords, function) if numeric_rows else ())
            except ValueError as exc:
                if str(exc) not in (_MUTATION_ERROR, _UNKNOWN_NESTED) or not dict.__len__(keywords):
                    raise
                if dict.__len__(keywords) == 1:
                    mapping += f'[{next(iter(dict.keys(keywords)))!r}]'
                raise ValueError(f'FunctionTransformer.{operation} supplies {mapping} to its function. {exc}') from exc
            return
    # A caller that receives the transformer itself can inspect either
    # mapping, exposed class members and its other stored operations.
    for search in _supplied_argument_searches(item):
        _check_application_search(search, (item,), ancestors, exposed=True)


def _metric_mapping(value):
    # The fit dispatcher and the fitted search must agree on which scoring
    # specifications are multimetric. Read stored entries without a factory lookup.
    return issubclass(type(value), dict) and not callable(value)


def _scorer_observes_model(scorer, *, collection=True, responses=None, ancestors=(), supplied=None, routing=None,
                           positional=3, array_target=False, candidate_owner=None, passthrough=None,
                           metric_target=_MISSING):
    # Native response scorers pass predictions to the metric. A user scorer
    # receives the configured estimator, including the transformer's keywords.
    module = modules.get('sklearn.metrics._scorer')
    if module is None:
        return True
    names = vars(module)
    kind = type(scorer)
    if kind is str:
        registry = names.get('_SCORERS')
        scorer = registry.get(scorer) if type(registry) is dict else None
        if scorer is None:
            return True
        kind = type(scorer)
    def native(name, owner):
        method = getattr_static(scorer, name, None)
        if type(method) is FunctionType and name == '__call__' and owner == '_BaseScorer':
            validation = modules.get('sklearn.utils.validation')
            code = method.__code__
            if (validation is not None and method.__globals__ is vars(validation)
                    and code.co_qualname == '_deprecate_positional_args.<locals>._inner_deprecate_positional_args.<locals>.inner_f'
                    and 'f' in code.co_freevars):
                # This sklearn decorator forwards to the function in its f cell.
                # __wrapped__ alone can be assigned independently of that target.
                try:
                    target = method.__closure__[code.co_freevars.index('f')].cell_contents
                except ValueError:
                    return False
                if target is not vars(method).get('__wrapped__'):
                    return False
                method = target
        return (type(method) is FunctionType and method.__globals__ is names
                and method.__code__.co_qualname == owner + '.' + name)

    if kind is names.get('_MultimetricScorer'):
        if not native('__call__', '_MultimetricScorer') or not native('_use_cache', '_MultimetricScorer'):
            return True
        scorer = _stored_field(scorer, '_scorers')
        kind = type(scorer)
    if _metric_mapping(scorer) or kind in (list, tuple):
        if not collection:
            return True
        observer = False
        for value in (dict.values(scorer) if _metric_mapping(scorer) else scorer):
            metadata = supplied
            # Multimetric search templates can still contain scorer names.
            # The registered scorer participates in routing like a supplied
            # scorer. It must not receive another metric's benchmark.
            if type(value) is str and type(names.get('_SCORERS')) is dict:
                value = names['_SCORERS'].get(value, value)
            if (routing is True and issubclass(type(supplied), dict)
                    and type(value) in (names.get('_Scorer'), names.get('_CurveScorer'))):
                # set_score_request records the destination keyword and its
                # source alias. Each scorer receives only its own requests.
                request = _stored_field(_stored_field(value, '_metadata_request'), 'score')
                choices = _stored_field(request, '_requests')
                if request is None or request is _MISSING:
                    metadata = None
                elif type(choices) is dict and all(_step_name(key) is not _MISSING for key in dict.keys(supplied)):
                    metadata = {key: dict.__getitem__(supplied, source)
                                for key, source in _requested_score_names(choices)
                                if dict.__contains__(supplied, source)}
            observer |= _scorer_observes_model(value, collection=False, responses=responses,
                                               ancestors=ancestors, supplied=metadata, positional=positional,
                                               array_target=array_target, routing=routing, candidate_owner=candidate_owner,
                                               passthrough=passthrough)
        return observer
    if scorer is None or kind is names.get('_PassthroughScorer'):
        if responses is not None:
            responses.add(('score',))
        if passthrough is not None and supplied is not None:
            # The native fold has already selected and indexed the score
            # arguments. A multimetric dispatcher performs one more routing
            # step before the passthrough scorer calls estimator.score.
            if not issubclass(type(supplied), dict) or any(type(k) is not str for k in dict.keys(supplied)):
                raise ValueError(_UNKNOWN_NESTED)
            inputs = dict.copy(supplied)
            if not collection and routing is True:
                template = _stored_field(scorer, '_estimator')
                if type(template) is not Pipeline:
                    nonnull = tuple(key for key, value in inputs.items() if value is not None)
                    inputs = {key: inputs[source] for key, source in _score_aliases(template, nonnull)}
            passthrough.append(inputs)
        return scorer is not None and not native('__call__', '_PassthroughScorer')
    if kind is names.get('_Scorer') or kind is names.get('_CurveScorer'):
        dispatch = native('__call__', '_BaseScorer') and native('_score', kind.__name__)
        leading = () if metric_target is _MISSING else (metric_target,)
        _check_scoring_inputs(_stored_field(scorer, '_score_func'), _stored_field(scorer, '_kwargs'),
                              2 - len(leading), ancestors, supplied, leading=leading,
                              array_target=array_target and dispatch and kind is names.get('_Scorer'), routing=routing)
        if not dispatch:
            return True
        methods = _stored_field(scorer, '_response_method')
        if type(methods) is str:
            methods = (methods,)
        if type(methods) not in (list, tuple) or not methods or any(type(name) is not str for name in methods):
            return True
        if responses is not None:
            responses.add(tuple(methods))
        return False
    if callable(scorer):
        _check_scoring_inputs(scorer, {}, positional, ancestors, supplied)
        if (not ancestors or candidate_owner is not None) and (checks := _BENCHMARK_CHECKS.get()) is not None:
            selection = _hook_argument_uses(scorer, 0)
            if selection:
                hooks = checks.candidate_scorers.setdefault(id(candidate_owner), {})
                # Different partials of a variadic metric can receive the
                # candidate at different positions in the same local tuple.
                hooks[id(scorer), id(selection[0]), selection[1]] = selection
    return True


def _fold_objects(estimator, transfers, *, check_writes=False, observer=False, responses=(), labeled=False,
                  supplied=None, routing=None, fit_inputs=None):
    if not transfers and not observer and not responses:
        return _shared_objects(estimator, check_writes=check_writes, labeled=labeled, fit_inputs=fit_inputs)
    token = _FOLD_TRANSFERS.set(transfers)
    exposed = _MODEL_OBSERVER.set(True) if observer else None
    response_token = _MODEL_RESPONSES.set(responses)
    inputs = _EMPTY_SCORING_INPUTS.set({})
    try:
        return _shared_objects(estimator, check_writes=check_writes, labeled=labeled,
                               response_calls=_cv_response_calls(labeled, supplied, routing), fit_inputs=fit_inputs)
    finally:
        _EMPTY_SCORING_INPUTS.reset(inputs)
        _MODEL_RESPONSES.reset(response_token)
        if exposed is not None:
            _MODEL_OBSERVER.reset(exposed)
        _FOLD_TRANSFERS.reset(token)


def _stored_parameter_items(parameters):
    # sklearn may use deepcopy or an application clone hook for a non-dict
    # row. Inspect passive input storage without running its mapping protocol.
    kind = type(parameters)
    if kind is dict or kind is OrderedDict or kind is defaultdict:
        return dict.items(parameters)
    if type(kind) in (type, ABCMeta):
        for base in (OrderedDict, dict, UserDict):
            if issubclass(kind, base):
                if any(getattr_static(kind, name, _MISSING) is not getattr_static(base, name, _MISSING)
                       for name in ('__getattribute__', '__getitem__', '__iter__', 'keys', 'items', '__missing__')):
                    return None
                if base is UserDict:
                    parameters = getattr_static(parameters, 'data', None)
                    if type(parameters) is not dict:
                        return None
                return dict.items(parameters)
    return None


def _grid_items(grid, field):
    # ParameterGrid enumerates items and counts values. ParameterSampler also
    # iterates the mapping and indexes it when validating its distributions.
    kind = type(grid)
    if kind is dict or kind is defaultdict:
        return dict.items(grid)
    if kind is Bunch and _ordinary_grid_mapping(grid):
        return dict.items(grid)
    if type(kind) not in (type, ABCMeta) or not issubclass(kind, dict):
        return _stored_parameter_items(grid)
    base = OrderedDict if issubclass(kind, OrderedDict) else dict
    methods = ('__getattribute__', '__len__', '__bool__', 'items', 'values')
    if field == 'param_distributions':
        methods += ('__iter__', '__getitem__')
    # getattr_static sees instance-shadowed methods when the mapping has a
    # normal instance dictionary. A descriptor replacing it can hide them.
    if (type(getattr_static(kind, '__dict__', None)) is not GetSetDescriptorType
            or any(getattr_static(grid, name, _MISSING) is not getattr_static(base, name, _MISSING)
                   for name in methods)):
        return None
    return base.items(grid)


def _native_grid_choices(values):
    """Return finite choices readable through their native storage."""
    kind = type(values)
    if kind is list or kind is tuple:
        return values
    copy = vars(modules['copy'])
    if kind is range or kind is bytes:
        atomic = copy.get('_deepcopy_atomic')
        if kind in copy.get('_atomic_types', ()) or (type(atomic) is FunctionType and atomic.__globals__ is copy
                and atomic.__code__.co_code == _returns_self.__code__.co_code and copy['_deepcopy_dispatch'].get(kind) is atomic):
            return values
        return _MISSING
    if kind is np.ndarray:
        return values if values.ndim == 1 and _default_copy_dispatch(kind) else _MISSING
    if kind is deque or kind is array or kind is bytearray:
        return values if _default_copy_dispatch(kind) else _MISSING
    if kind is UserList and _default_copy_dispatch(kind):
        # A UserList can install a per-instance sampler or copy hook, or wrap
        # a different backing object. Only its ordinary list is a finite grid.
        state = vars(values)
        if (len(state) == 1 and type(next(iter(state))) is str and type(state.get('data')) is list
                and copy['_deepcopy_dispatch'].get(list) is copy.get('_deepcopy_list')
                and all(getattr_static(kind, method, _MISSING) is getattr_static(object, method, _MISSING)
                        for method in ('__getattribute__', '__getattr__', '__setattr__', '__reduce__', '__reduce_ex__',
                                       '__deepcopy__', '__getstate__', '__setstate__', 'rvs', 'get_params', '__sklearn_clone__'))
                and _native_step_method(values, '__getitem__', 'UserList', modules['collections'])
                and _native_step_method(values, '__len__', 'UserList', modules['collections'])
                and _native_step_method(values, '__iter__', 'Sequence', modules['_collections_abc'])):
            return state['data']
    return _MISSING


def _grid_rows(specification, field, *, future=False):
    grids = ((specification,) if issubclass(type(specification), (dict, UserDict))
             else _stored_sequence(specification))
    found = False
    for grid in grids:
        found = True
        items = _grid_items(grid, field)
        row = {}
        if items is None:
            yield {_MISSING: (_MISSING,)}
            continue
        for key, values in items:
            name = _step_name(key)
            kind = type(values)
            finite = _native_grid_choices(values)
            if (future and type(grid) is dict and kind is not list and kind is not tuple
                    and not _passive_grid_copy(values)):
                # The enclosing native clone can replace this value while
                # preserving the exact dict's key.
                row[name] = (_MISSING,)
            elif finite is not _MISSING:
                # General search inspection can depend on a specific integer.
                # Keep ranges symbolic for the existing scalar-slot check.
                row[name] = (_MISSING,) if kind is range else finite
            elif field == 'param_distributions' and (
                    getattr_static(values, 'rvs', _MISSING) is not _MISSING
                    or kind is not list and kind is not tuple and kind is not np.ndarray and (
                        getattr_static(kind, '__getattr__', None) is not None
                        or getattr_static(kind, '__getattribute__') is not object.__getattribute__)):
                row[name] = (_MISSING,)
            else:
                choices = _stored_sequence(values)
                # Opaque choices must not look like an empty target set.
                row[name] = ((_MISSING,) if type(choices) is tuple and not choices and choices is not values
                             else choices)
        yield row
    if not found:
        yield {} if grids is specification else {_MISSING: (_MISSING,)}


def _search_grid_field(search):
    stock = _fitted_base(type(search))
    if stock is None or stock is BaseSearchCV or any(
            getattr_static(search, name, _MISSING) is not getattr_static(stock, name, _MISSING)
            for name in ('fit', '_run_search', '__getattribute__')):
        return None
    for field in ('param_grid', 'param_distributions'):
        if field in _parameters(stock):
            return field
    return None


def _field_choices(item, name, layers):
    for index in reversed(range(len(layers))):
        if name in layers[index]:
            return layers[index][name], index
    return (_stored_field(item, name),), 0


def _bound_children(item, layers, *, setter_parts=None):
    for child, routed, _, _ in _bound_fields(item, layers, setter_parts=setter_parts):
        yield child, routed


def _bound_fields(item, layers, *, setter_parts=None, skip_empty_columns=False):
    # Each layer is one finite parameter row applied in time order. A new
    # parent discards the older settings beneath it. Sibling choices never
    # need to be paired, even when a row describes a large Cartesian product.
    field = _named_field(item)
    setting = setter_parts is not None
    fields = ('estimator',) if issubclass(type(item), BaseSearchCV) else _parameters(type(item), item)
    for name in fields:
        if name != field and (not setting or name in setter_parts):
            values, start = _field_choices(item, name, layers)
            for child, routed in _routed_choices(name, values, layers[start:], setting=setting):
                yield child, routed, name, None
    if field is not None:
        for child, routed, final in _bound_named_children(item, field, layers, setter_parts=setter_parts,
                                                        skip_empty_columns=skip_empty_columns):
            yield child, routed, field, final


def _bound_named_children(item, field, layers, *, setter_parts=None, skip_empty_columns=False, selected=None):
    setting = setter_parts is not None
    # ColumnTransformer applies _transformers before named replacements, and
    # transformers afterwards. Earlier calls may have assigned either table.
    scope = layers[:-1] if field == 'transformers' and setting else layers
    sequences, start = _field_choices(item, field, scope)
    # Setting _transformers changes names and members but zips its pairs
    # with the previous selectors by position. A whole table supplies both.
    selector_tables = sequences
    projected = False
    if field == 'transformers':
        for index in reversed(range(start, len(layers))):
            if index < len(scope) and field in layers[index]:
                break
            if '_transformers' in layers[index]:
                sequences, start, projected = layers[index]['_transformers'], index, True
                break
    groups = {}
    for sequence in sequences:
        if projected and (type(sequence) not in (list, tuple) or any(
                type(row) not in (list, tuple) or len(row) != 2 or type(row[0]) not in (str, np.str_)
                for row in sequence)):
            # Malformed pairs can make sklearn fall back to a different table.
            raise ValueError(_UNKNOWN_NESTED)
        if setting and type(sequence) not in (list, tuple):
            # A native inner clone can deepcopy a custom collection to a new
            # name or target. Even a missing name in its current table is inconclusive.
            raise ValueError(_UNKNOWN_NESTED)
        replace = issubclass(type(sequence), list) or field == 'transformers'
        if setting and any(type(entry) not in (list, tuple) for entry in sequence):
            raise ValueError(_UNKNOWN_NESTED)
        names = set()
        columns = (selector_tables if projected else (sequence,)) if skip_empty_columns and field == 'transformers' else ()
        size = 3 if field == 'transformers' and not projected else 2
        for index, (key, original, plain) in enumerate(_steps(sequence, size, column_tables=columns)):
            name = _step_name(key)
            if selected is not None and name is not _MISSING and name != selected:
                continue
            if name is _MISSING:
                if setting:
                    raise ValueError(_UNKNOWN_NESTED)
                yield original, (), None
                continue
            if setting and type(key) not in (str, np.str_):
                raise ValueError(_UNKNOWN_NESTED)
            if not setting or name in setter_parts:
                # sklearn replaces the first matching row, but deep get_params
                # routes a nested setter to the last. A repaired table can fit.
                if name in names and (setting or any(name in layer for layer in layers[start:])):
                    raise ValueError(_UNKNOWN_NESTED)
                names.add(name)
                final = index == len(sequence) - 1 if plain else None
                groups.setdefault((name, replace, final), {})[id(original)] = original
    for (name, replace, final), originals in groups.items():
        assigned, routed = originals.values(), []
        for index in range(start, len(layers)):
            layer = layers[index]
            applying = setting and index == len(layers) - 1
            if field == 'transformers' and field in layer and not applying:
                # The old table received this call's named parameters.
                routed.append({})
                continue
            # Tuple pipelines keep fitting their stored step. set_params
            # still routes same-call nested setters to the named argument.
            if name in layer and not (field == 'transformers' and name == '_transformers'):
                if not (replace or applying):
                    routed.append({})
                    continue
                assigned = layer[name]
                routed.clear()
            routed.append(layer)
        for child, options in _routed_choices(name, assigned, routed, setting=setting):
            yield child, options, final


def _routed_choices(name, values, layers, *, setting=False):
    if type(values) is np.ndarray and values.dtype.kind != 'O':
        return
    routed = _descendant_layers(name, layers)
    seen = set()
    for child in values:
        if not _estimator_protocol(child):
            if setting and type(child) not in (bool, int, float, str, type(None)):
                raise ValueError(_UNKNOWN_NESTED)
        elif id(child) not in seen:
            seen.add(id(child))
            yield child, routed


def _candidate_path_inputs(model, layers, path):
    for receiver, suffix, routed in _candidate_path_layers(model, layers, path):
        yield receiver, suffix
        for value in _candidate_path_values(routed):
            yield value, ()


def _candidate_path_values(layers):
    # A helper receiving the entire configured object can also select a
    # value installed by the row beneath that unresolved receiver.
    for layer in layers:
        for values in layer.values():
            yield from values


def _candidate_path_layers(model, layers, path):
    # A synchronous inner search scores each configured row. Resolve the
    # native named-step and constructor selections before checking that use.
    if path:
        if (len(path) >= 2 and path[0] == ('field', 'named_steps') and path[1][0] == 'key'
                and type(path[1][1]) is str and issubclass(type(model), Pipeline)
                and getattr_static(model, 'named_steps', None) is _PIPELINE_NAMED_STEPS
                and getattr_static(type(model), '__getattribute__') is object.__getattribute__):
            for child, routed, _ in _bound_named_children(model, 'steps', layers, selected=path[1][1]):
                yield from _candidate_path_layers(child, routed, path[2:])
            return
        kind, field = path[0]
        if kind == 'key' and type(model) is Pipeline and not any('steps' in layer for layer in layers):
            name, step = _pipeline_entry(model, field)
            if step is not _MISSING:
                for child, routed, _ in _bound_named_children(model, 'steps', layers, selected=name):
                    yield from _candidate_path_layers(child, routed, path[1:])
                return
        if (any(layers) and kind == 'field' and field in _parameters(type(model), model)
                and _scoring_field(model, field) is not _MISSING):
            values, start = _field_choices(model, field, layers)
            for child in values:
                yield from _candidate_path_layers(child, _descendant_layers(field, layers[start:]), path[1:])
            return
        if not any(layers):
            child = _MISSING
            if kind == 'field':
                child = _scoring_field(model, field)
            elif type(model) is dict and all(type(key) in (int, str) for key in tuple(model)):
                child = dict.get(model, field, _MISSING)
            elif type(model) in (list, tuple) and type(field) is int and -len(model) <= field < len(model):
                child = model[field]
            if child is not _MISSING:
                yield from _candidate_path_layers(child, (), path[1:])
                return
    yield model, path, layers


def _descendant_layers(name, layers):
    prefix = name + '__'
    return tuple({key[len(prefix):]: value for key, value in layer.items()
                  if key is not _MISSING and key.startswith(prefix)} for layer in layers)


def _native_nested_estimator(item):
    stock = _stock_class(type(item))
    operations = ('get_params', 'set_params', '_get_param_names', '__new__', '__class__') + _NAMED_ROUTING
    return (stock is not None and getattr_static(item, '__sklearn_clone__', None) is BaseEstimator.__sklearn_clone__
            and getattr_static(type(item), '__class__') is vars(object)['__class__']
            and getattr_static(type(item), '__new__') is getattr_static(object, '__new__')
            and type(getattr_static(stock, '__dict__', None)) is GetSetDescriptorType
            and getattr_static(type(item), '__dict__', None) is getattr_static(stock, '__dict__', None)
            and '__sklearn_clone__' not in vars(item)
            and all(getattr_static(item, name, _MISSING) is getattr_static(stock, name, _MISSING)
                    for name in operations)
            and all(getattr_static(type(item), name, _MISSING) is getattr_static(stock, name, _MISSING)
                    for name in _parameters(stock)))


def _numeric_distribution(value):
    module = modules.get('scipy.stats._distn_infrastructure')
    kind = type(value)
    if (module is None or kind is not vars(module).get('rv_continuous_frozen')
            and kind is not vars(module).get('rv_discrete_frozen')):
        return False
    distribution = getattr_static(value, 'dist', None)
    factory = type(distribution)
    owner = modules.get(factory.__module__)
    copy_methods = ('__deepcopy__', '__reduce__', '__reduce_ex__', '__getstate__', '__setstate__', 'rvs')
    return (owner is not None and owner.__name__ in ('scipy.stats._continuous_distns', 'scipy.stats._discrete_distns')
            and vars(owner).get(factory.__name__) is factory
            and all(name not in vars(distribution) and name not in vars(value) for name in copy_methods))


def _default_copy_dispatch(kind):
    copy = modules['copy']
    return (kind not in vars(copy)['_deepcopy_dispatch']
            and kind not in vars(copy)['dispatch_table'])


def _plain_estimator_state(item, *, declared=False):
    # BaseEstimator reconstructs its full instance dictionary, including
    # fitted attributes and search options outside the estimator template.
    kind = type(item)
    storage = getattr_static(kind, '__dict__', None)
    if (type(kind) not in (type, ABCMeta) or not declared and _stock_class(kind) is not kind
            or not _default_copy_dispatch(kind) or type(storage) is not GetSetDescriptorType
            or storage.__name__ != '__dict__'):
        return None
    operations = ('__new__', '__class__', '__getattribute__', '__setattr__', '__reduce__', '__reduce_ex__',
                  '__getstate__', '__setstate__', '__deepcopy__', '__getattr__', '__getnewargs__',
                  '__getnewargs_ex__', '__slots__')
    frozen = declared and issubclass(kind, FrozenEstimator)
    for name in operations:
        expected = (_native_frozen_method(name) if frozen and name == '__getattr__'
                    else getattr_static(BaseEstimator, name, _MISSING))
        if getattr_static(kind, name, _MISSING) is not expected:
            return None
    for name in ('__getstate__', '__setstate__'):
        method = getattr_static(kind, name)
        if (type(method) is not FunctionType or method.__globals__ is not vars(modules['sklearn.base'])
                or method.__code__.co_qualname != 'BaseEstimator.' + name):
            return None
    state = vars(item)
    return state if all(type(key) is str and key not in operations for key in state) else None


def _copyable_grid_key(key):
    kind = type(key)
    if kind is str or kind is np.str_:
        return True
    return (type(kind) is EnumType and issubclass(kind, StrEnum) and _step_name(key) is not _MISSING
            and _default_copy_dispatch(kind) and getattr_static(key, '__deepcopy__', None) is Enum.__deepcopy__
            and '__deepcopy__' not in vars(key))


def _ordinary_grid_mapping(grid):
    kind = type(grid)
    if kind is dict:
        return True
    if (kind is not OrderedDict and kind is not defaultdict and kind is not Bunch) or not _default_copy_dispatch(kind):
        return False
    if kind is OrderedDict:
        return not vars(grid)
    if kind is defaultdict:
        factory = grid.default_factory
        return factory is None or type(factory) is type and vars(modules['builtins']).get(factory.__name__) is factory
    # Bunch delegates missing attributes to mapping keys. A key can thereby
    # install a clone/copy hook even on an exact sklearn Bunch.
    # Its native __setstate__ discards the warning registry on deepcopy.
    state = vars(grid)
    if state and (len(state) != 1 or any(type(key) is not str or key != '_deprecated_key_to_warnings'
                                         for key in state)
                  or type(state['_deprecated_key_to_warnings']) is not dict or state['_deprecated_key_to_warnings']):
        return False
    return all(_copyable_grid_key(key) and (name := _step_name(key)) not in ('get_params', 'items', 'keys', 'values')
               and not name.startswith('__') for key in dict.keys(grid))


_GRID_ATOMS = frozenset(map(id, (str, bytes, bool, int, float, complex, type(None), range)))
_PLAIN_STORAGE_CONTAINERS = frozenset(map(id, (dict, list, tuple, set, frozenset)))
_BINDING_CONTAINERS = frozenset(map(id, (dict, defaultdict, OrderedDict, list, tuple, set, frozenset, deque)))
# Python 3.11 cached_property also reads its native mutex. Synchronizing
# evaluation does not supply a different implementation to the descriptor.
_BINDING_LOCKS = frozenset((id(type(Lock())), id(type(RLock()))))
_PASSIVE_MEMBER_TYPES = _GRID_ATOMS.union(map(id, (GetSetDescriptorType, MemberDescriptorType,
                                                   MethodDescriptorType, WrapperDescriptorType)))
_PARTIAL_COPY_HOOKS = frozenset(('get_params', '__sklearn_clone__', '__deepcopy__', '__reduce__',
                                '__reduce_ex__', '__getstate__', '__setstate__'))
_ARRAY_FUNCTION = getattr(modules.get('numpy._core._multiarray_umath') or modules.get('numpy.core._multiarray_umath'),
                          '_ArrayFunctionDispatcher', None)
_IDENTITY_CALLABLES = frozenset(map(id, (FunctionType, BuiltinMethodType, ref, np.ufunc, _ARRAY_FUNCTION)))


def _callable_name(value):
    return value.__name__


def _numpy_array_function(item):
    # The native dispatcher doesn't expose its dispatch callback to GC. An
    # application-created dispatcher can run code beyond its implementation.
    state = vars(item)
    if type(state) is not dict or any(type(key) is not str for key in state):
        return False
    module, name = state.get('__module__'), state.get('__name__')
    if (type(name) is not str or type(module) is not str or not (module == 'numpy' or module.startswith('numpy.'))
            or (owner := modules.get(module)) is None or vars(owner).get(name) is not item):
        return False
    impl = item._implementation
    if state.get('__wrapped__') is not impl:
        return False
    if type(impl) is FunctionType:
        source = impl.__globals__.get('__name__')
        return (type(source) is str and source.startswith('numpy.') and (owner := modules.get(source)) is not None
                and impl.__globals__ is vars(owner))
    return (type(impl) is BuiltinMethodType and type(impl.__self__) is ModuleType
            and impl.__self__.__name__.startswith('numpy.'))


def _native_callable_copy(item):
    # These callables retain their identity through sklearn.clone(safe=False).
    # Check the installed copy dispatch without actually invoking a copy hook.
    state = getattr(item, '__dict__', {})
    if (type(state) is not dict or any(type(key) is not str for key in state)
            or any(name in state for name in ('get_params', '__sklearn_clone__', '__deepcopy__'))):
        return False
    copy = modules['copy']
    deep = vars(copy).get('deepcopy')
    dispatch = vars(copy).get('_deepcopy_dispatch')
    if (vars(modules['sklearn.base']).get('copy') is not copy or type(deep) is not FunctionType
            or deep.__globals__ is not vars(copy) or deep.__code__.co_qualname != 'deepcopy' or type(dispatch) is not dict):
        return False
    kind = type(item)
    if kind is FunctionType or kind is BuiltinMethodType or kind is ref:
        if kind is BuiltinMethodType and issubclass(type(item.__self__), type):
            # A user-defined class can hold untracked state on a class-bound
            # native method. Plain builtin classes carry no application fields.
            owner = item.__self__
            if type(owner) is not type or vars(modules['builtins']).get(owner.__name__) is not owner:
                return False
        atomic = vars(copy).get('_atomic_types')
        if (type(atomic) is set or type(atomic) is frozenset) and '_atomic_types' in deep.__code__.co_names:
            return kind in atomic
        keep = dispatch.get(kind)
        return (type(keep) is FunctionType and keep is vars(copy).get('_deepcopy_atomic')
                and keep.__globals__ is vars(copy) and keep.__code__.co_code == _returns_self.__code__.co_code
                and not keep.__code__.co_names and not keep.__code__.co_exceptiontable)
    if kind is _ARRAY_FUNCTION:
        # Its native C reduction reads the qualname. deepcopy returns the
        # original object for a string reduction without importing that name.
        reduce = getattr_static(kind, '__reduce__')
        return (not any(name in state for name in _PARTIAL_COPY_HOOKS) and _default_copy_dispatch(kind)
                and _numpy_array_function(item) and type(state.get('__qualname__')) is str
                and getattr_static(kind, '__reduce_ex__') is object.__reduce_ex__
                and type(reduce) is MethodDescriptorType and reduce.__objclass__ is kind and type(reduce(item)) is str)
    # NumPy's reducer returns the ufunc's name. For a string reduction,
    # deepcopy returns the existing object without importing or looking it up.
    table = vars(copy).get('dispatch_table')
    if type(item.__name__) is not str or np.ufunc in dispatch or type(table) is not dict:
        return False
    reducer = table.get(np.ufunc)
    return (type(reducer) is FunctionType and reducer.__code__.co_qualname == '_ufunc_reduce'
            and reducer.__code__.co_code == _callable_name.__code__.co_code
            and reducer.__code__.co_names == _callable_name.__code__.co_names
            and not reducer.__code__.co_exceptiontable
            and any(core is not None and reducer.__globals__ is vars(core)
                    for core in (modules.get('numpy._core'), modules.get('numpy.core'))))


_NUMPY_DTYPE_SCALARS = {id(type(dtype)): dtype.type for dtype in
                        (np.dtype(code) for code in '?bBhHiIlLqQpPefdgFDGMmOSUV')}
_NUMPY_RNG_TYPES = frozenset(map(id, _SPLITTER_RNG_TYPES))


def _plain_seed_storage(seed):
    # SeedSequence retains the caller's entropy and exposes its pool array.
    # Check both without asking NumPy to materialize generator state.
    pending = [seed.entropy, seed.spawn_key, seed.pool]
    seen = set()
    while pending:
        item = pending.pop()
        kind = type(item)
        if kind is int or kind is range or id(item) in seen:
            continue
        seen.add(id(item))
        if kind is list or kind is tuple:
            copy = vars(modules['copy'])
            if copy['_deepcopy_dispatch'].get(kind) is not copy.get('_deepcopy_' + kind.__name__):
                return False
            pending.extend(item)
        elif kind is np.ndarray or issubclass(kind, np.integer):
            if (kind is not np.ndarray and (type(kind) is not type or vars(np).get(kind.__name__) is not kind)
                    or not _default_copy_dispatch(kind)
                    or item.dtype.kind not in 'iu' or item.dtype.metadata is not None):
                return False
        else:
            return False
    return True


def _numpy_data_copy_inputs(item):
    # Inspect native backing objects without drawing a number or making a
    # trial copy. A registered reducer for any component can replace it.
    kind = type(item)
    copy = modules['copy']
    deep = vars(copy).get('deepcopy')
    if (not _default_copy_dispatch(kind) or kind in vars(copy).get('_atomic_types', ())
            or vars(modules['sklearn.base']).get('copy') is not copy or type(deep) is not FunctionType
            or deep.__globals__ is not vars(copy) or deep.__code__.co_qualname != 'deepcopy'):
        return None
    scalar = _NUMPY_DTYPE_SCALARS.get(id(kind))
    if scalar is not None:
        if item.metadata is not None or not (item.type is scalar or scalar is np.void and item.type is np.record):
            return None
        if item.subdtype is not None:
            return (item.subdtype[0],)
        fields = item.fields
        if fields is None:
            return ()
        children = []
        for name, field in fields.items():
            # A structured field title can be an arbitrary Python object.
            if type(name) is not str or len(field) == 3 and type(field[2]) is not str:
                return None
            children.append(field[0])
        return children
    rng = np.random
    if kind is rng.SeedSequence:
        module = modules[kind.__module__]
        factory = vars(module).get('__pyx_unpickle_SeedSequence')
        if factory is not None and ((type(factory) is not type(getattr_static(kind, 'spawn'))
                                     and type(factory) is not BuiltinMethodType)
                                    or factory.__module__ != module.__name__
                                    or factory.__name__ != '__pyx_unpickle_SeedSequence'):
            return None
        return () if _plain_seed_storage(item) else None
    # NumPy's C reduction looks up its reconstruction function at copy time.
    module = modules.get('numpy.random._pickle')
    if module is None:
        return None
    factories = vars(module)
    factory_name = ('__randomstate_ctor' if kind is rng.RandomState else
                    '__generator_ctor' if kind is rng.Generator else '__bit_generator_ctor')
    factory = factories.get(factory_name)
    if (type(factory) is not FunctionType or factory.__globals__ is not factories
            or factory.__code__.co_qualname != factory_name or factories.get(kind.__name__) is not kind):
        return None
    if kind is rng.RandomState or kind is rng.Generator:
        bit = item._bit_generator
        if id(type(bit)) not in _NUMPY_RNG_TYPES or not issubclass(type(bit), rng.BitGenerator):
            return None
        return (bit,)
    # Older NumPy releases reconstruct a bit generator by its registered name.
    named = factories.get('BitGenerators')
    if type(named) is not dict or any(type(key) is not str for key in named) or named.get(kind.__name__) is not kind:
        return None
    # A legacy initialized MT19937 may have no SeedSequence.
    seed = item._seed_seq
    return (seed,) if seed is None or type(seed) is rng.SeedSequence else None


def _operator_storage(item):
    members = [value for value in get_referents(item) if value is not type(item)]
    if type(item) is methodcaller and any(type(value) is dict for value in members):
        # Its keyword reduction puts the name and keywords in a partial
        # constructor. deepcopy reconstructs only from the positional tuple.
        return ([value for value in members if type(value) is tuple],
                [value for value in members if type(value) is not tuple])
    return members, ()


def _selector_copy_inputs(item):
    # These exact native operators reconstruct from their stored arguments.
    # A compiled pattern instead returns itself from its native deepcopy.
    kind = type(item)
    copy = modules['copy']
    deep = vars(copy).get('deepcopy')
    dispatch = vars(copy).get('_deepcopy_dispatch')
    if (type(deep) is not FunctionType or deep.__globals__ is not vars(copy)
            or deep.__code__.co_qualname != 'deepcopy' or vars(modules['sklearn.base']).get('copy') is not copy
            or type(dispatch) is not dict or kind in dispatch or kind in vars(copy).get('_atomic_types', ())):
        return None
    if kind is Pattern:
        native = getattr_static(kind, '__deepcopy__', None)
        return () if type(native) is MethodDescriptorType and native.__objclass__ is kind else None
    reduce = getattr_static(kind, '__reduce__', None)
    if (type(reduce) is not MethodDescriptorType or reduce.__objclass__ is not kind
            or getattr_static(kind, '__reduce_ex__') is not object.__reduce_ex__ or not _default_copy_dispatch(kind)
            or kind is methodcaller and vars(modules['functools']).get('partial') is not partial):
        return None
    copied, kept = _operator_storage(item)
    if any(type(key) is not str for value in kept if type(value) is dict for key in value):
        return None
    return copied


def _passive_grid_copy(value):
    # deepcopy handles values in OrderedDict/defaultdict and object arrays.
    # A custom copy of an estimator could select an unrelated shared wrapper.
    pending = [value]
    seen = set()
    while pending:
        item = pending.pop()
        kind = type(item)
        if id(kind) in _GRID_ATOMS:
            continue
        if id(item) in seen:
            continue
        seen.add(id(item))
        if id(kind) in _IDENTITY_CALLABLES:
            if not _native_callable_copy(item):
                return False
        elif id(kind) in _NUMPY_DTYPE_SCALARS or id(kind) in _NUMPY_RNG_TYPES:
            inputs = _numpy_data_copy_inputs(item)
            if inputs is None:
                return False
            pending.extend(inputs)
        elif kind is attrgetter or kind is itemgetter or kind is methodcaller or kind is Pattern:
            inputs = _selector_copy_inputs(item)
            if inputs is None:
                return False
            pending.extend(inputs)
        elif kind is partial:
            # The native C reduction exposes the exact state deepcopy will
            # reconstruct, without materializing a missing attribute dict.
            copy = modules['copy']
            deep = vars(copy).get('deepcopy')
            if (not _default_copy_dispatch(partial) or vars(modules['sklearn.base']).get('copy') is not copy
                    or type(deep) is not FunctionType or deep.__globals__ is not vars(copy)
                    or deep.__code__.co_qualname != 'deepcopy' or partial in vars(copy).get('_atomic_types', ())):
                return False
            func, args, keywords, attrs = partial.__reduce__(item)[2]
            if (type(args) is not tuple or type(keywords) is not dict or attrs is not None and (
                    type(attrs) is not dict or any(type(key) is not str or key in _PARTIAL_COPY_HOOKS for key in attrs))):
                return False
            pending.extend((func, args, keywords, attrs))
        elif kind is deque or kind is UserList or kind is array or kind is bytearray:
            values = _native_grid_choices(item)
            if values is _MISSING:
                return False
            if kind is deque or kind is UserList:
                pending.extend(values)
        elif kind is list or kind is tuple:
            pending.extend(item)
        elif kind is dict:
            pending.extend(chain.from_iterable(dict.items(item)))
        elif kind is np.ndarray or kind is np.void or kind is np.record:
            if not _default_copy_dispatch(kind):
                return False
            pending.extend(value for field, _ in _array_object_fields(item) for value in field.flat)
        elif issubclass(kind, BaseEstimator):
            state = _plain_estimator_state(item)
            if state is None:
                return False
            pending.extend(state.values())
        elif not (issubclass(kind, np.generic) and vars(np).get(kind.__name__) is kind
                  and not item.dtype.hasobject) and not _numeric_distribution(item):
            return False
    return True


def _check_future_grid(spec):
    # An enclosing fit has yet to clone this search or its replacement grid.
    # A custom mapping or choice container can add setter keys or select a
    # different object in that copy, even when its current contents are empty.
    rows = spec if type(spec) is list or type(spec) is tuple else (spec,)
    for row in rows:
        if not _ordinary_grid_mapping(row):
            raise ValueError(_UNKNOWN_NESTED)
        if type(row) is not dict:
            if any(not _copyable_grid_key(key) for key in dict.keys(row)):
                raise ValueError(_UNKNOWN_NESTED)
            _check_declared_copies((row,))


def _scalar_slot(item, name):
    # Only the stock consumer can establish how a sampled value will be
    # used. A subclass can fit a model from an otherwise numeric parameter.
    stock = _stock_class(type(item))
    if (stock is not type(item) or not _native_nested_estimator(item) or name not in _parameters(stock)
            or any(name in vars(item) for name in ('fit', 'fit_transform', 'fit_predict'))):
        return False
    constraints = getattr_static(stock, '_parameter_constraints', None)
    validation = modules.get('sklearn.utils._param_validation')
    if (type(constraints) is not dict or getattr_static(item, '_parameter_constraints', None) is not constraints
            or validation is None):
        return False
    allowed = constraints.get(name)
    if type(allowed) not in (list, tuple) or not allowed:
        return False
    catalogue = vars(validation)
    for rule in allowed:
        # A hidden constraint can describe a deprecated scalar option.
        # Classify its underlying rule just as sklearn does during validation.
        if type(rule) is catalogue.get('Hidden'):
            rule = getattr_static(rule, 'constraint', _MISSING)
        # Some numeric fields also accept an array of numbers or a random
        # generator. The stock estimator consumes these as data or a seed.
        if (rule is None or any(rule is kind for kind in (Real, Integral, int, float, str, bool, np.ndarray))
                or type(rule) is str and rule in ('boolean', 'verbose', 'array-like', 'random_state')):
            continue
        domain = getattr_static(rule, 'type', None)
        if type(rule) is catalogue.get('Interval') and any(
                domain is kind for kind in (Integral, Real, catalogue.get('RealNotInt', _MISSING))):
            continue
        if type(rule) is not catalogue.get('StrOptions') or domain is not str:
            return False
    return True


def _check_unknown_choice(item, layers, path):
    name, sep, rest = path.partition('__')
    if not sep:
        if not _scalar_slot(item, name):
            raise ValueError(_UNKNOWN_NESTED)
        return
    if not _native_nested_estimator(item):
        raise ValueError(_UNKNOWN_NESTED)
    found = False
    for child, routed in _bound_children(item, layers, setter_parts={name}):
        found = True
        _check_unknown_choice(child, routed, rest)
    if not found:
        raise ValueError(_UNKNOWN_NESTED)


def _nested_score_inputs(search, layers, choice, inputs):
    # Search.fit routes to scorer.score even when its parent never calls
    # Search.score. The multimetric dispatcher routes each metric itself.
    if not inputs or _metric_mapping(choice) or type(choice) in (list, tuple):
        yield inputs
        return
    sources = tuple(key for key, value in inputs.items() if value is not None)
    consumers = _field_choices(search, 'estimator', layers)[0] if choice is None else (choice,)
    for consumer in consumers:
        yield {key: inputs[source] for key, source in _score_aliases(consumer, sources)}


def _nested_scorer_calls(search, layers, choice, fit_inputs, held_out, labeled):
    # check_scoring can return the native dispatcher directly. Keep it for
    # inner CV and check the selected metric for the fitted score call.
    module = modules.get('sklearn.metrics._scorer')
    metrics = choice
    if module is not None and type(choice) is vars(module).get('_MultimetricScorer'):
        metrics = _stored_field(choice, '_scorers')
    for supplied in _nested_score_inputs(search, layers, metrics, fit_inputs):
        yield choice, supplied, 3 if labeled else 2
    # A callable dictionary can itself return multiple metrics during CV.
    # In that case the fitted search invokes the selected entry, even
    # when the score call supplies no additional metadata.
    callable_table = issubclass(type(metrics), dict) and callable(metrics)
    if not held_out and not (callable_table and ('score',) in _MODEL_RESPONSES.get()):
        return
    if _metric_mapping(metrics) or callable_table:
        for refit in _field_choices(search, 'refit', layers)[0]:
            selected = _step_name(refit)
            if selected is _MISSING and not issubclass(type(refit), str):
                continue
            for key, metric in dict.items(metrics):
                name = _step_name(key)
                if selected is _MISSING or name is _MISSING or name == selected:
                    # A plain multimetric table keeps source names. A callable
                    # table is a single metadata consumer even when its return
                    # value makes the fitted search select a particular entry.
                    for supplied in _nested_score_inputs(search, layers, metrics, held_out):
                        yield metric, supplied, 3
        return
    for supplied in _nested_score_inputs(search, layers, choice, held_out):
        yield choice, supplied, 3


def _search_grid_roots(search, field, check_writes, layers=(), ancestors=(), *, future=False, exposed=False,
                       forward_path=None, labeled=False, fit_inputs=None, response_calls=None):
    if id(search) in ancestors:
        return
    if not check_writes:
        yield from _configured_grid_rows(search, field, check_writes, layers, ancestors, future, forward_path)
        return
    # BaseSearchCV.score dispatches to the search's own configured scorer.
    responses = set(_MODEL_RESPONSES.get()).difference({('score',)})
    # An enclosing scorer or a callback on this search can read its estimator
    # and grid. This search's own scorer receives only its configured candidate.
    search_observer = exposed or _MODEL_OBSERVER.get() or _has_model_callbacks(search)
    observer = search_observer
    if labeled:
        module = modules[BaseSearchCV.__module__]
        labeled = (_native_search_type(search) and _native_step_method(search, 'fit', 'BaseSearchCV', module)
                   and _native_step_method(search, '_run_search', type(search).__name__, module))
    # Use the actual outer training metadata for the nested fit. A separate
    # call to the fitted search's score can receive different test objects.
    score = (response_calls or {}).get('score', ())
    held_out = score[4].arguments if len(score) == 5 and score[3] is True else None
    passthrough = []
    for choice in _field_choices(search, 'scoring', layers)[0]:
        # Native CV omits the target argument when y is None. When an
        # application's separate fit supplies unknown data, the third
        # positional default can likewise be live. BaseSearchCV.score
        # always supplies y (including None) to its selected scorer.
        for metric, supplied, positional in _nested_scorer_calls(search, layers, choice, fit_inputs, held_out, labeled):
            observer |= _scorer_observes_model(
                metric, responses=responses, ancestors=(*ancestors, id(search)), positional=positional,
                candidate_owner=search, supplied=supplied, routing=True if supplied is not None else None,
                passthrough=passthrough)
    token = _MODEL_OBSERVER.set(observer)
    response_token = _MODEL_RESPONSES.set(tuple(responses))
    try:
        yield from _configured_grid_rows(search, field, check_writes, layers, ancestors, future, forward_path,
                                         search_observer=search_observer, labeled=labeled, fit_inputs=fit_inputs,
                                         passthrough=passthrough)
    finally:
        _MODEL_RESPONSES.reset(response_token)
        _MODEL_OBSERVER.reset(token)


def _observed_transformer_input(value, ancestors, future):
    # A raw template is data for the observer. An unusual copy protocol on
    # that data alone is not evidence of a nested search. Qualify a future
    # copy only when the supplied input actually retains a searchable object.
    searches = _supplied_argument_searches(value)
    if future:
        if next(searches, None) is None:
            return
        searches = _supplied_argument_searches(value, future=True)
    for child in searches:
        yield from _configured_roots(child, (), True, ancestors, exposed=True)


def _observed_template_transformers(model, layers, ancestors, future):
    # The observer can reach the configured template independently of fit.
    # Only settings on this search from an enclosing row apply to that object.
    # Checking it as an additional candidate would also qualify clone and fit
    # operations that sklearn never performs on the template.
    if id(model) in ancestors:
        return
    ancestors = (*ancestors, id(model))
    if issubclass(type(model), BaseSearchCV):
        yield from _observed_search_transformers(model, _search_grid_field(model), layers, ancestors,
                                                 future=future, fitted=not future)
        return
    if issubclass(type(model), FrozenEstimator):
        # Cloning either supported frozen wrapper keeps its fitted estimator.
        future = False
    if _has_transformer_keywords(model, layers):
        for name in ('func', 'inverse_func', 'kw_args', 'inv_kw_args'):
            for value in _field_choices(model, name, layers)[0]:
                if value is not None:
                    yield from _observed_transformer_input(value, ancestors, future)
        return
    for child, routed in _bound_children(model, layers):
        yield from _observed_template_transformers(child, routed, ancestors, future)


def _observed_search_entries(search, field, layers, future, fitted):
    if field is not None:
        for spec in _field_choices(search, field, layers)[0]:
            for row in _grid_rows(spec, field, future=future):
                for key, choices in row.items():
                    for value in choices:
                        yield key, value
    if not fitted:
        return
    # Changing a fitted search's grid does not rewrite cv_results_. Its
    # original parameter rows and object-valued columns remain public.
    columns = _stored_parameter_items(_stored_field(search, 'cv_results_'))
    if columns is None:
        return
    for key, column in columns:
        name = _step_name(key)
        if name == 'params':
            for row in _stored_sequence(column):
                entries = _stored_parameter_items(row)
                if entries is not None:
                    yield from entries
        elif name is not _MISSING and name.startswith('param_') and issubclass(type(column), np.ndarray):
            for cells, _ in _array_object_fields(column):
                for value in cells.flat:
                    yield name[6:], value


def _observed_search_template(search, layers, ancestors, future):
    models, start = _field_choices(search, 'estimator', layers)
    for model, prefix in _routed_choices('estimator', models, layers[start:]):
        yield from _observed_template_transformers(model, prefix, ancestors, future)


def _observed_row_transformers(entries, ancestors, future, seen):
    # The same choice can occur in many completed rows and in multiple result
    # columns. Check each transformer/input once per role in this search.
    for key, value in entries:
        name = _step_name(key)
        if name is _MISSING or id(type(value)) in _GRID_ATOMS:
            continue
        keyword = name.rsplit('__', 1)[-1] in ('kw_args', 'inv_kw_args')
        for member in (value,) if keyword else _stored_fitted_members(value):
            mark = keyword, id(member)
            if mark in seen or not keyword and not _estimator_protocol(member):
                continue
            seen[mark] = member
            if keyword:
                yield from _observed_transformer_input(member, ancestors, future)
            else:
                yield from _observed_template_transformers(member, (), ancestors, future)


def _observed_search_transformers(search, field, layers, ancestors, *, future, fitted=False):
    yield from _observed_search_template(search, layers, ancestors, future)
    entries = _observed_search_entries(search, field, layers, future, fitted)
    yield from _observed_row_transformers(entries, ancestors, future, {})


def _configured_grid_rows(search, field, check_writes, layers, ancestors, future, forward_path, *, search_observer=False,
                          labeled=False, fit_inputs=None, passthrough=()):
    ancestors = (*ancestors, id(search))
    if check_writes and (not _native_parameter_clone()
                         or vars(modules['sklearn.model_selection._search']).get('clone') is not
                         vars(modules['sklearn.base']).get('clone')):
        # An inner CV/refit uses its own native invocation. An opaque copy
        # can introduce targets or setters absent from its unmodified row.
        raise ValueError(_UNKNOWN_NESTED)
    if future and check_writes and not _native_nested_estimator(search):
        raise ValueError(_UNKNOWN_NESTED)
    specs, _ = _field_choices(search, field, layers)
    models, start = _field_choices(search, 'estimator', layers)
    model_path = (*forward_path, search) if forward_path is not None and _native_search_type(search) else None
    refit_observer = False
    if check_writes:
        # This search selects its winner inside an outer worker. The callable
        # receives cv_results_ and can also fit a separately retained model.
        for choice in _field_choices(search, 'refit', layers)[0]:
            if callable(choice):
                _check_scoring_inputs(choice, {}, 1, ancestors, None)
                if _refit_may_use_rows(choice, search):
                    refit_observer = True
                    # Selection can change the winning parameter row. The
                    # subsequent native refit is itself a possible writer,
                    # even if the selector never explicitly calls fit.
                    checks = _BENCHMARK_CHECKS.get()
                    # A result table is mutable even through a local alias.
                    # Skip protection only if the selector ignores it.
                    if checks is not None and _hook_argument(choice, 0, selector=True) is not None:
                        checks.uncertain(search, (choice, *layers))
    inspect_template = search_observer
    seen_choices = {} if search_observer else None
    for spec in specs:
        if future and check_writes:
            _check_future_grid(spec)
        for row in _grid_rows(spec, field, future=future and check_writes):
            if check_writes and _MISSING in row:
                # A custom name or mapping can select an undeclared setter.
                raise ValueError(_UNKNOWN_NESTED)
            if refit_observer:
                _check_refit_arguments(((key, value) for key, choices in row.items() for value in choices), ancestors)
            if inspect_template:
                yield from _observed_search_template(search, layers, ancestors, future)
                inspect_template = False
            if search_observer:
                entries = ((key, value) for key, choices in row.items() for value in choices)
                yield from _observed_row_transformers(entries, ancestors, future, seen_choices)
            writing = check_writes and any(
                k is not _MISSING and (k == 'estimator' or k.endswith('__estimator')) for k in row)
            for model, prefix in _routed_choices('estimator', models, layers[start:], setting=writing):
                configured = (*prefix, row)
                if check_writes:
                    for path, choices in row.items():
                        if type(choices) is tuple and len(choices) == 1 and choices[0] is _MISSING:
                            _check_unknown_choice(model, configured, path)
                if writing:
                    _check_nested_setters(model, configured)
                if check_writes and (checks := _BENCHMARK_CHECKS.get()) is not None:
                    checks.check_candidate(model, owner=search, layers=configured, ancestors=ancestors)
                for supplied in passthrough or (None,):
                    calls = _cv_response_calls(labeled, supplied, True if supplied is not None else None)
                    yield from _configured_roots(model, configured, check_writes, ancestors, forward_path=model_path,
                                                 labeled=labeled, response_calls=calls, fit_inputs=fit_inputs)


def _check_refit_arguments(entries, ancestors=()):
    # The callable receives cv_results_['params']. Its row values are the
    # actual grid choices, even when a second setting replaces a child on
    # the fold's clone. The base template and fitted fold are not arguments.
    for key, value in entries:
        try:
            for child in _supplied_argument_searches(value):
                if ancestors:
                    # This callable refit receives the live rows while an
                    # outer worker is still running its synchronous search.
                    _check_application_search(child, (value,), ancestors, exposed=True)
                else:
                    for _ in _configured_roots(child, (), True, ancestors, exposed=True):
                        pass
        except ValueError as exc:
            name = _step_name(key)
            field = '' if name is _MISSING else f'[{name!r}]'
            raise ValueError(f"A callable refit could use cv_results_['params'][i]{field}. {exc}") from exc


def _configured_roots(item, layers, check_writes, ancestors, *, trusted_path=True, exposed=False, forward_path=None,
                      labeled=False, response_calls=None, fit_inputs=None):
    if id(item) in ancestors:
        return
    if check_writes and _estimator_exposes_model(item, ancestors=ancestors) and not _MODEL_OBSERVER.get():
        token = _MODEL_OBSERVER.set(True)
        try:
            yield from _configured_roots(item, layers, check_writes, ancestors,
                                         trusted_path=trusted_path, exposed=exposed, labeled=labeled,
                                         response_calls=response_calls, fit_inputs=fit_inputs)
        finally:
            _MODEL_OBSERVER.reset(token)
        return
    if type(item) in (bool, int, float, str, type(None)):
        return
    if issubclass(type(item), FrozenEstimator):
        if check_writes and not (_shares_frozen_clone(item) or _fresh_frozen_clone(item)):
            raise ValueError(_UNKNOWN_NESTED)
        yield item
        if check_writes:
            _check_fitted_responses(item, ancestors, layers, response_calls=response_calls)
        for layer in layers:
            yield from (value for value in layer.get('estimator', ()) if issubclass(type(value), BaseEstimator))
        return
    if issubclass(type(item), BaseSearchCV):
        field = _search_grid_field(item)
        if field is not None:
            if check_writes and not trusted_path:
                raise ValueError(_UNKNOWN_NESTED)
            yield from _search_grid_roots(item, field, check_writes, layers, ancestors, future=True, exposed=exposed,
                                          forward_path=forward_path, labeled=labeled, fit_inputs=fit_inputs,
                                          response_calls=response_calls)
            return
        if check_writes:
            raise ValueError(_UNKNOWN_NESTED)
    ancestors = (*ancestors, id(item))
    if not issubclass(type(item), BaseEstimator) and _estimator_protocol(item):
        if check_writes and getattr_static(item, '__sklearn_clone__', _MISSING) is not _MISSING:
            # An additional application clone could hand the fit a new model.
            raise ValueError(_UNKNOWN_NESTED)
        configured = any(layers)
        if (configured and getattr_static(item, 'get_params', None) is BaseEstimator.get_params
                and getattr_static(item, 'set_params', None) is BaseEstimator.set_params):
            for child, routed in _configured_declared_children(item, layers, check_writes, ancestors, response_calls):
                yield from _configured_roots(child, routed, check_writes, ancestors, trusted_path=trusted_path,
                                             exposed=True)
            return
        for child in _declared_fit_objects(item, layers, searches_only=check_writes, future=True, ancestors=ancestors,
                                           response_calls=response_calls):
            if configured and check_writes:
                # An application router can reconfigure a stored search. Its
                # current parameter grid does not prove what it will fit.
                raise ValueError(_UNKNOWN_NESTED)
            yield from _configured_roots(child, (), check_writes, ancestors, trusted_path=trusted_path)
        return
    if check_writes:
        if getattr_static(item, '__sklearn_clone__', None) is not BaseEstimator.__sklearn_clone__:
            raise ValueError(_UNKNOWN_NESTED)
        if _has_transformer_keywords(item, layers):
            yield from _transformer_search_roots(item, layers, ancestors, future=True, trusted_path=trusted_path,
                                                 exposed=exposed, forward_path=forward_path or ())
            if _native_transformer_type(type(item)):
                return
    if any(layers) and (_uses_declared_fit_storage(item, layers) or _uses_declared_fit_storage(item)):
        for child, routed in _configured_declared_children(item, layers, check_writes, ancestors, response_calls):
            yield from _configured_roots(child, routed, check_writes, ancestors, trusted_path=trusted_path,
                                         exposed=True)
        return
    for child in _declared_fit_objects(item, layers, searches_only=check_writes, future=True, ancestors=ancestors,
                                       response_calls=response_calls):
        if check_writes:
            yield from _configured_roots(child, (), True, ancestors, trusted_path=trusted_path)
        else:
            yield child
    if check_writes:
        field = _named_field(item)
        if field is not None:
            sequences, _ = _field_choices(item, field, layers)
            for sequence in sequences:
                if type(sequence) not in (list, tuple) or any(
                        type(entry) not in (list, tuple) for entry in sequence):
                    raise ValueError(_UNKNOWN_NESTED)
    child_trust = None
    forward_steps = (forward_path is not None and type(item) is Pipeline
                     and all(value is None for value in _field_choices(item, 'memory', layers)[0]))
    skip_empty = check_writes and not exposed and _native_column_selection(item)
    for child, routed, field, final in _bound_fields(item, layers, skip_empty_columns=skip_empty):
        if child_trust is None:
            child_trust = trusted_path and (not check_writes or _native_nested_estimator(item))
        child_path = (*forward_path, item) if forward_steps and field == 'steps' else None
        token = _MODEL_RESPONSES.set(_child_responses(item, field, final, layers)) if check_writes else None
        try:
            yield from _configured_roots(child, routed, check_writes, ancestors, trusted_path=child_trust,
                                         exposed=exposed, forward_path=child_path,
                                         labeled=labeled and _forwards_fit_target(item, field), fit_inputs=fit_inputs,
                                         response_calls=_child_response_calls(item, field, final, child, response_calls))
        finally:
            if token is not None:
                _MODEL_RESPONSES.reset(token)


def _stored_field(item, name, default=None):
    value = getattr_static(item, name, default)
    if (type(value) is MemberDescriptorType and value.__name__ == name
            and getattr_static(type(item), name, None) is value):
        # A Python slot has native storage. Leave application descriptors alone.
        try:
            return value.__get__(item)
        except (AttributeError, TypeError):
            return default
    return value


_RUNTIME_STORAGE = (type, ModuleType, CodeType, FrameType, TracebackType,
                    GeneratorType, AsyncGeneratorType, CoroutineType)
# ABC registration and subclass-check caches refer to unrelated classes
# encountered anywhere in the process. They are interpreter bookkeeping.
if vars(Integral).get('_abc_impl') is not None:
    _RUNTIME_STORAGE += (type(vars(Integral)['_abc_impl']),)


def _series_copy_inputs(item, *, retained=None):
    # pandas copies a native NumPy-backed Series without copying its object
    # elements. The public attrs dictionary is deep-copied separately.
    pd = modules.get('pandas')
    if pd is None or type(item) is not pd.Series:
        return None
    generic = modules.get('pandas.core.generic')
    frame = getattr(generic, 'NDFrame', None)
    finalize = getattr_static(item, '__finalize__', None)
    metadata = getattr_static(item, '_metadata', None)
    manager = _stored_field(item, '_mgr')
    if (frame is None or type(manager) is not getattr(modules.get('pandas.core.internals.managers'),
                                                      'SingleBlockManager', None)
            or getattr_static(item, '__deepcopy__', None) is not getattr_static(frame, '__deepcopy__', _MISSING)
            or getattr_static(item, 'copy', None) is not getattr_static(frame, 'copy', _MISSING)
            or type(finalize) is not FunctionType or finalize is not getattr_static(frame, '__finalize__', None)
            or finalize.__globals__ is not vars(generic) or finalize.__code__.co_qualname != 'NDFrame.__finalize__'
            or 'deepcopy' not in finalize.__code__.co_names or finalize.__globals__.get('deepcopy') is not modules['copy'].deepcopy
            or type(metadata) is not list or len(metadata) != 1 or type(metadata[0]) is not str or metadata[0] != '_name'
            or not _default_copy_dispatch(type(item))):
        raise ValueError(_UNKNOWN_NESTED)
    axes, blocks = vars(manager).get('axes'), vars(manager).get('blocks')
    if (type(axes) is not list or len(axes) != 1 or type(blocks) is not tuple or len(blocks) != 1
            or type(blocks[0]) is not getattr(modules.get('pandas.core.internals.blocks'), 'NumpyBlock', None)
            or type(blocks[0].values) is not np.ndarray):
        raise ValueError(_UNKNOWN_NESTED)
    index = axes[0]
    if type(index) is not pd.RangeIndex and (
            type(index) is not pd.Index or type(_stored_field(index, '_data')) not in (np.ndarray, pd.arrays.StringArray)):
        raise ValueError(_UNKNOWN_NESTED)
    # The native manager takes a view of these immutable indexes.
    for owner in (item, manager, blocks[0], index):
        for name in vars(owner):
            if type(name) is not str or callable(getattr_static(type(owner), name, None)):
                raise ValueError(_UNKNOWN_NESTED)
    if retained is not None:
        # The block copy keeps its dtype and the Python objects in its
        # cells. Finalization carries the Series name by reference.
        values = blocks[0].values
        retained.extend((values.dtype, _stored_field(item, '_name')))
        for field, _ in _array_object_fields(values):
            retained.extend(field.flat)
        # The native index view keeps its labels, name and shared cache.
        retained.extend(vars(index).get(name) for name in ('_data', '_range', '_name', '_cache', '_id', '_references'))
    return (_stored_field(item, '_attrs'),)


def _ordinary_copy_inputs(item):
    # An ordinary Python reduction allocates through __new__ and restores
    # physical state. Reject application hooks at either end of the copy.
    kind = type(item)
    if type(kind) not in (type, ABCMeta) or not _default_copy_dispatch(kind):
        raise ValueError(_UNKNOWN_NESTED)
    base = next((base for base in (list, dict, tuple) if issubclass(kind, base)), object)
    operations = ('__new__', '__getattribute__', '__getattr__', '__setattr__', '__deepcopy__',
                  '__reduce__', '__reduce_ex__', '__getnewargs__', '__getnewargs_ex__', '__getstate__', '__setstate__')
    if base is list:
        operations += ('__iter__', 'append', 'extend')
    elif base is dict:
        operations += ('items', '__setitem__')
    if any(getattr_static(item, name, _MISSING) is not getattr_static(base, name, _MISSING) for name in operations):
        raise ValueError(_UNKNOWN_NESTED)
    storage = getattr_static(kind, '__dict__', None)
    if storage is not None and (type(storage) is not GetSetDescriptorType or storage.__name__ != '__dict__'):
        raise ValueError(_UNKNOWN_NESTED)
    return (value for value in get_referents(item) if value is not kind)


def _check_declared_copies(roots):
    # Track the operation the enclosing native clone applies. A function's
    # defaults remain shared, while an ordinary holder's contents are copied.
    pending = [(value, False) for value in roots]
    seen = set()
    while pending:
        item, deep = pending.pop()
        kind = type(item)
        mark = id(item), deep
        if mark in seen or id(kind) in _GRID_ATOMS or issubclass(kind, type):
            continue
        seen.add(mark)
        if kind is dict:
            values = chain.from_iterable(dict.items(item)) if deep else dict.values(item)
        elif kind is list or kind is tuple or kind is set or kind is frozenset:
            values = item
        elif kind is OrderedDict or kind is defaultdict or kind is Bunch:
            if not _ordinary_grid_mapping(item):
                raise ValueError(_UNKNOWN_NESTED)
            deep = True
            values = chain.from_iterable(dict.items(item))
        elif issubclass(kind, BaseEstimator) and deep:
            # An estimator in a carrier such as ChainMap is deep-copied,
            # including a nested search's template, grid keys and refit state.
            state = _plain_estimator_state(item, declared=True)
            if state is None:
                raise ValueError(_UNKNOWN_NESTED)
            if issubclass(kind, FrozenEstimator):
                # A predictor's __deepcopy__ also controls its wrapper copy
                # through FrozenEstimator's native delegation.
                predictor = state.get('estimator')
                if ('estimator' not in state or getattr_static(kind, 'estimator', _MISSING) is not _MISSING
                        or getattr_static(predictor, '__deepcopy__', _MISSING) is not _MISSING
                        or getattr_static(type(predictor), '__getattribute__') is not object.__getattribute__
                        or not issubclass(type(predictor), FrozenEstimator)
                        and getattr_static(type(predictor), '__getattr__', _MISSING) is not _MISSING):
                    raise ValueError(_UNKNOWN_NESTED)
            values = (state,)
        elif issubclass(kind, BaseEstimator):
            if (getattr_static(kind, '__class__') is not vars(object)['__class__']
                    or getattr_static(item, '__sklearn_clone__', None) is not BaseEstimator.__sklearn_clone__
                    and not (_shares_frozen_clone(item) or _fresh_frozen_clone(item))):
                raise ValueError(_UNKNOWN_NESTED)
            # sklearn clones a search through its constructor. Its active
            # template and replacement rows are inspected together at fit.
            if issubclass(kind, (BaseSearchCV, FrozenEstimator)):
                continue
            values = _stored_estimator_inputs(item)
        elif not deep and (_estimator_protocol(item) or _callable_parameter_receiver(item)):
            if getattr_static(item, '__sklearn_clone__', _MISSING) is not _MISSING:
                raise ValueError(_UNKNOWN_NESTED)
            values = _stored_estimator_inputs(item)
        elif kind is MethodType:
            # sklearn normally deep-copies a bound method used as data.
            # Python retains its function and deep-copies the receiver.
            copy = modules['copy']
            method = vars(copy).get('_deepcopy_method')
            if (type(method) is not FunctionType or method.__globals__ is not vars(copy)
                    or method.__code__.co_qualname != '_deepcopy_method'
                    or vars(copy)['_deepcopy_dispatch'].get(kind) is not method
                    or (not deep and any(getattr_static(item.__func__, name, _MISSING) is not _MISSING
                                         for name in ('get_params', '__sklearn_clone__')))):
                raise ValueError(_UNKNOWN_NESTED)
            deep = True
            values = (item.__self__,)
        elif id(kind) in _IDENTITY_CALLABLES or issubclass(kind, partial):
            if not _passive_grid_copy(item):
                raise ValueError(_UNKNOWN_NESTED)
            continue
        else:
            if not deep and (getattr_static(item, '__sklearn_clone__', _MISSING) is not _MISSING
                             or getattr_static(item, 'get_params', _MISSING) is not _MISSING):
                raise ValueError(_UNKNOWN_NESTED)
            deep = True
            if (kind is np.ndarray or kind is np.void or kind is np.record) and _default_copy_dispatch(kind):
                values = (value for field, _ in _array_object_fields(item) for value in field.flat)
            elif (kind is getattr(modules.get('sklearn.tree._tree'), 'Tree', None)
                  and getattr_static(item, '__dict__', None) is None and _default_copy_dispatch(kind)):
                # The exact native Tree reduces to integer dimensions and
                # numeric arrays backed by its C buffers.
                continue
            elif _passive_grid_copy(item) or type(kind) is EnumType and _copyable_grid_key(item):
                continue
            else:
                values = _series_copy_inputs(item)
                if values is None:
                    values = _ordinary_copy_inputs(item)
        pending.extend((value, deep) for value in values)


def _stored_dtype_objects(dtype):
    # NumPy can retain these dictionaries across an array deepcopy without
    # exposing them to Python's GC traversal. Follow the backing dictionaries
    # directly, including field titles, without looking up application keys.
    for descriptor in (np.dtype.metadata, np.dtype.fields):
        mapping = descriptor.__get__(dtype)
        if mapping is not None:
            yield from get_referents(mapping)
    subdtype = np.dtype.subdtype.__get__(dtype)
    if subdtype is not None:
        yield subdtype[0]
    if type(dtype) is vars(np.dtypes).get('StringDType'):
        # StringDType can store an arbitrary Python missing-value sentinel.
        slot = getattr_static(type(dtype), 'na_object', None)
        if type(slot) is MemberDescriptorType and slot.__objclass__ is type(dtype):
            try:
                yield slot.__get__(dtype)
            except AttributeError:
                pass  # The dtype has no sentinel.


def _array_backing(item):
    # Native descriptors bypass the array or scalar subclass's getters.
    kind = type(item)
    if issubclass(kind, np.ndarray):
        return np.ndarray.dtype.__get__(item), np.ndarray.base.__get__(item)
    base = np.void.base if issubclass(kind, np.void) else np.generic.base
    return np.generic.dtype.__get__(item), base.__get__(item)


def _array_object_fields(item):
    is_array = issubclass(type(item), np.ndarray)
    dtype = (np.ndarray.dtype if is_array else np.generic.dtype).__get__(item)
    if not np.dtype.hasobject.__get__(dtype):
        return
    base = np.ndarray.view(item, np.ndarray) if is_array else np.generic.__array__(item)
    fields = [(base, False)]
    while fields:
        field, subarray = fields.pop()
        if field.dtype.kind == 'O':
            yield field, subarray
        elif field.dtype.names is not None:
            # NumPy can look up a name against any key, including a title.
            # Verify every key before indexing with an ordinary string.
            if any(_step_name(key) is _MISSING for key in field.dtype.fields):
                raise ValueError(_UNKNOWN_NESTED)
            for key in field.dtype.names:
                name = _step_name(key)
                if name is _MISSING:
                    raise ValueError(_UNKNOWN_NESTED)
                member = field.dtype[name]
                if member.hasobject:
                    fields.append((field[name], subarray or member.subdtype is not None))
        elif type(field.dtype) is not vars(np.dtypes).get('StringDType'):
            raise ValueError(_UNKNOWN_NESTED)


def _stored_fit_objects(roots, searches_only, *, check_future_copy=False, exposed_transformers=False):
    pending = list(roots)
    if check_future_copy:
        _check_declared_copies(pending)
    yield from _fit_objects_in_storage(pending, searches_only, future=check_future_copy,
                                       exposed_transformers=exposed_transformers)


def _callable_parameter_receiver(item):
    return callable(item) and not issubclass(type(item), type) and getattr_static(item, 'get_params', _MISSING) is not _MISSING


@lru_cache(maxsize=1)
def _subarray_copy_keeps_objects():
    # NumPy releases differ on whether deepcopy follows the objects in a
    # structured subarray. Check a single native cell without copying user data.
    probe = np.empty(1, dtype=[('cell', object, (1,))])
    marker = []
    probe['cell'].flat[0] = marker
    copied = np.ndarray.__deepcopy__(probe, {id(marker): []})
    return copied['cell'].flat[0] is marker


@lru_cache(maxsize=128)
def _closure_load_offsets(code):
    # In Python 3.13 LOAD_FAST can load the cell itself to assemble a
    # nested function's closure. The value is read only in the nested body.
    if version_info < (3, 13):
        return frozenset()
    ops = _receiver_instructions(code)
    offsets = set()
    for i, op in enumerate(ops):
        if (i < 3 or op.opname != 'SET_FUNCTION_ATTRIBUTE' or op.arg != 8
                or ops[i - 1].opname != 'MAKE_FUNCTION' or ops[i - 2].opname != 'LOAD_CONST'
                or type(nested := ops[i - 2].argval) is not CodeType or ops[i - 3].opname != 'BUILD_TUPLE'):
            continue
        count = ops[i - 3].arg
        start = i - 3 - count
        loads = ops[start:i - 3] if start >= 0 else ()
        if (tuple(load.argval for load in loads) == nested.co_freevars
                and all(load.opname in ('LOAD_FAST', 'LOAD_FAST_BORROW') for load in loads)):
            offsets.update(load.offset for load in loads)
    return frozenset(offsets)


@lru_cache(maxsize=128)
def _getter_reads(code):
    return _lexical_reads(code, False)[:2]


def _unused_local_class(code, ops, i, body):
    # Only skip a plain, unreferenced local definition. A base class,
    # a decorator, or an expression in the class body can run a method
    # without loading the class by name.
    if (body.co_name in code.co_cellvars or any(name in code.co_names for name in _LOCAL_NAMESPACE_READS)
            or any('LOAD_FAST' in op.opname and (op.argval == body.co_name
                   or type(op.argval) is tuple and body.co_name in op.argval) for op in ops)):
        return False
    j = i + 1
    while j < len(ops) and ops[j].opname in ('MAKE_FUNCTION', 'SET_FUNCTION_ATTRIBUTE'):
        j += 1
    if j >= len(ops) or ops[j].opname != 'LOAD_CONST' or ops[j].argval != body.co_name:
        return False
    j += 1
    j += j < len(ops) and ops[j].opname == 'PRECALL'
    if (j + 1 >= len(ops) or ops[j].opname != 'CALL' or ops[j].arg != 2
            or ops[j + 1].opname != 'STORE_FAST' or ops[j + 1].argval != body.co_name):
        return False
    return all(op.opname in ('COPY_FREE_VARS', 'RESUME', 'LOAD_CONST', 'STORE_NAME', 'BUILD_TUPLE',
                             'LOAD_CLOSURE', 'LOAD_FAST', 'MAKE_FUNCTION', 'SET_FUNCTION_ATTRIBUTE',
                             'RETURN_CONST', 'RETURN_VALUE') or op.opname == 'LOAD_NAME' and op.argval == '__name__'
               for op in _receiver_instructions(body))


@lru_cache(maxsize=2048)
def _lexical_reads(code, local_protocols):
    # During scoring, a local class can run application code before its
    # name is bound. A decorator or external helper can select a method
    # without naming it in this hook. Include its captured inputs.
    pending = [code]
    seen = set()
    bodies = []
    members = {}
    variables = set()
    class_methods = {}
    class_names = set()
    while pending:
        body = pending.pop()
        if id(body) in seen:
            continue
        seen.add(id(body))
        bodies.append(body)
        class_body = not (body.co_flags & CO_NEWLOCALS)
        uses_super = 'super' in body.co_names
        if any(name in body.co_names for name in _LOCAL_NAMESPACE_READS):
            # The function can read its locals without naming a parameter.
            variables.update(body.co_varnames)
            variables.update(body.co_freevars)
        cells = _closure_load_offsets(body) if local_protocols else ()
        ops = _receiver_instructions(body)
        for index, op in enumerate(ops):
            if op.offset in cells:
                continue
            name = op.argval
            if op.opname.startswith('LOAD_CONST') and type(name) is CodeType:
                if (local_protocols and not name.co_flags & CO_NEWLOCALS
                        and _unused_local_class(body, ops, index, name)):
                    continue
                if (not local_protocols and class_body and name.co_flags & CO_NEWLOCALS
                        and not name.co_name.startswith('<')):
                    class_methods.setdefault(name.co_name, []).append(name)
                else:
                    pending.append(name)
            elif (op.opname in ('LOAD_ATTR', 'LOAD_METHOD', 'LOAD_SUPER_ATTR')
                  and name not in ('__dict__', '__globals__', '__bases__', '__mro__')):
                members[name] = uses_super or members.get(name, False)
            elif (op.opname.startswith('LOAD_FAST') or op.opname in (
                    'LOAD_DEREF', 'LOAD_CLASSDEREF', 'LOAD_FROM_DICT_OR_DEREF', 'LOAD_NAME')
                    or op.opname.endswith(('_LOAD_FAST', '_LOAD_FAST_BORROW'))):
                # LOAD_CLOSURE alone only supplies a cell to a nested
                # function, which may be a never-used local class method.
                variables.update(name if type(name) is tuple else (name,))
                if class_body and op.opname == 'LOAD_NAME':
                    class_names.add(name)
        for method in class_methods.keys() & (members.keys() | class_names):
            pending.extend(class_methods.pop(method))
    return tuple(members.items()), frozenset(variables), tuple(bodies)


def _stored_array_inputs(item):
    dtype, owner = _array_backing(item)
    yield from _stored_dtype_objects(dtype)
    if owner is not None:
        yield owner
    for field, _ in _array_object_fields(item):
        yield from field.flat


def _reader_member_inputs(function, receiver, readers):
    members, _ = _getter_reads(function.__code__)
    if not members:
        return
    pending = [receiver]
    seen = set()
    while pending:
        current = pending.pop()
        kind = type(current)
        if (id(current) in seen or id(kind) in _GRID_ATOMS
                or issubclass(kind, _RUNTIME_STORAGE) and not issubclass(kind, type)):
            continue
        seen.add(id(current))
        if issubclass(kind, _ESTIMATOR_COLLECTIONS + (UserDict, UserList)):
            # A getter can index a retained argument to obtain its receiver.
            # Follow container storage without calling application iterators.
            pending.extend(value for value in get_referents(current) if value is not kind)
        elif issubclass(kind, _ARRAY_ESTIMATORS):
            pending.extend(_stored_array_inputs(current))
        cls = current if issubclass(kind, type) else kind
        found = []
        for name, use_super in members:
            value = _stored_field(current, name, _MISSING)
            if value is not _MISSING:
                found.append(value)
            # super() can select an overridden implementation. Read only
            # this name from the physical MRO, without evaluating descriptors.
            if use_super and current is receiver:
                for base in type.__dict__['__mro__'].__get__(cls):
                    value = type.__dict__['__dict__'].__get__(base).get(name, _MISSING)
                    if value is not _MISSING:
                        found.append(value)
        if found:
            readers.setdefault(id(current), (current, []))[1].extend(found)
            pending.extend(found)
        # A named lookup on an intermediate receiver can itself use Python
        # attribute hooks, e.g. delegate.read when Delegate defines __getattr__.
        for hook in ('__getattribute__', '__getattr__'):
            method = getattr_static(kind, hook, _MISSING)
            if method is not _MISSING and type(method) not in (WrapperDescriptorType, MethodDescriptorType):
                readers.setdefault(id(current), (current, []))[1].append(method)


def _partial_member_reads(item, readers):
    # For partial(Reader.read, receiver), LOAD_ATTR in read applies to
    # the bound argument. Read named dependencies against that receiver.
    function = partial.func.__get__(item)
    if type(function) is not FunctionType:
        return
    args = tuple.__iter__(partial.args.__get__(item))
    kwargs = dict.values(partial.keywords.__get__(item))
    for argument in chain(args, kwargs):
        _reader_member_inputs(function, argument, readers)


def _exposed_scoring_storage(roots):
    # All roots here are retained and fully class-exposed. After a complete
    # empty walk, a subsequent scorer can reuse this same inspection of an
    # estimator receiver. Keep only explicit estimator roots alive.
    empty = _EMPTY_SCORING_INPUTS.get()
    owners = [root for root in roots if issubclass(type(root), BaseEstimator)] if empty is not None else ()
    for item in _fit_objects_in_storage(roots, False, future=False, capabilities=True,
                                        find_transformers=True, class_exposed=True, scoring_inputs=True):
        owners = ()
        yield item
    for owner in owners:
        empty[id(owner), True, frozenset(), False] = owner, ()


def _stored_function_closure(function):
    cells = function.__closure__
    code = function.__code__
    if (not cells or code.co_qualname != '_tp_cache.<locals>.decorator.<locals>.inner'
            or code.co_freevars != ('cached', 'func')):
        return cells
    typing = modules.get('typing')
    if typing is None or function.__globals__ is not vars(typing):
        return cells
    factory = vars(typing).get('_tp_cache')
    if (type(factory) is not FunctionType or factory.__globals__ is not vars(typing)
            or not any(inner is code for part in factory.__code__.co_consts if type(part) is CodeType
                       for inner in part.co_consts)):
        return cells
    try:
        cache, original = (cell.cell_contents for cell in cells)
    except ValueError:
        return cells
    cleanups = vars(typing).get('_cleanups')
    if (type(cache) is not type(_scoring_grid_instructions) or type(original) is not FunctionType
            or original.__globals__ is not vars(typing) or vars(cache).get('__wrapped__') is not original
            or type(cleanups) is not list or not any(type(clear) is BuiltinMethodType and clear.__self__ is cache
                                                     and clear.__name__ == 'cache_clear' for clear in cleanups)):
        return cells
    functions = [part for part in get_referents(cache) if type(part) is FunctionType]
    if len(functions) != 1 or functions[0] is not original:
        return cells
    # Python 3.11 retains its process-wide type subscription history in this
    # closure. Later versions look it up in module globals. Keep the original
    # function and the wrapper's attributes, just as for other scorer inputs.
    return cells[1], vars(cache)


def _fit_objects_in_storage(roots, searches_only, *, future, accessor_owner=None, exposed_transformers=False,
                            capabilities=False, find_transformers=False, class_exposed=False, selected_scopes=None,
                            deep_copy=False, scoring_inputs=False, footprint=None, factory_inputs=False,
                            live_estimators=False, response_inputs=False, hook_types=None):
    # A future ndarray copy detaches a view from its owner. A function copy
    # retains the same defaults, including the backing storage of their views.
    cloning, shared = (roots, []) if future else ([], [] if deep_copy else roots)
    readers = {}
    if accessor_owner is not None:
        readers[id(accessor_owner)] = accessor_owner, roots
        shared = []
    copying = roots if deep_copy else []
    seen = set()
    inspected_receivers = set()
    inspected_members = set()
    inspected_shapes = {}
    inspected_classes = set()
    inspected_calls = set()
    raw_inputs = ({} if selected_scopes is None else selected_scopes) if capabilities and not class_exposed else None
    pandas_series = getattr(modules.get('pandas'), 'Series', None)
    scorer_module = modules.get('sklearn.metrics._scorer')
    scorers = (getattr(scorer_module, '_Scorer', None), getattr(scorer_module, '_CurveScorer', None))
    multimetric = getattr(scorer_module, '_MultimetricScorer', None)
    while readers or shared or cloning or copying:
        reader_owner, retained = next(iter(readers.values())) if readers else (None, shared)
        if reader_owner is not None and not retained:
            del readers[id(reader_owner)]
            continue
        pending = retained or cloning or copying
        item = pending.pop()
        visit = (id(item), id(reader_owner) if reader_owner is not None else id(pending), reader_owner is not None)
        if visit in seen:
            continue
        seen.add(visit)
        kind = type(item)
        if id(kind) in _GRID_ATOMS:
            if factory_inputs and kind is str:
                yield item
            continue
        if factory_inputs:
            yield item
            if issubclass(kind, (FunctionType, MethodType, type, Thread)):
                # The caller follows the selected callable's bindings. A
                # thread's runtime registry is not a table of supplied inputs.
                continue
        if footprint is not None and issubclass(kind, (dict, list, set, deque, np.ndarray, BaseEstimator, FunctionType)):
            footprint[id(item)] = item
        if id(kind) in _PLAIN_STORAGE_CONTAINERS:
            # Exact built-in containers have no application methods or
            # instance fields. Visit their payload in its actual copy mode.
            if pending is cloning:
                if kind is dict:
                    retained.extend(item)
                    cloning.extend(item.values())
                else:
                    cloning.extend(item)
            else:
                yield from _transferred_roots(item, searches_only)
                pending.extend(get_referents(item))
            continue
        if response_inputs and issubclass(kind, BaseEstimator):
            # An opaque consumer can delegate prediction to a model
            # stored in a tuple or record. Its own response check
            # follows the configured pipeline and fitted steps.
            yield item
        if scoring_inputs and issubclass(kind, (BaseSearchCV, FunctionTransformer)):
            # Preserve the outer input so its selected operation determines
            # whether to examine configured rows or the fitted response.
            yield item
            continue
        if find_transformers and _has_transformer_keywords(item):
            yield item
            continue
        if find_transformers and issubclass(kind, (BaseSearchCV, FrozenEstimator)):
            # A search fits its configured rows; its raw template need not
            # survive their replacements. Its normal grid check owns that path.
            continue
        factory = issubclass(kind, type)
        if live_estimators:
            # A selector can delegate lookup to a helper or decorator.
            # Its application's stored class inputs are available even if
            # the bound function never spells out the field name itself.
            cls = item if factory else kind
            if id(cls) not in inspected_classes:
                module = type.__dict__['__module__'].__get__(cls)
                if (type(module) is str and module.partition('.')[0] not in stdlib_module_names
                        and not module.startswith(('numpy.', 'sklearn.', 'joblib.', 'scipy.', 'pandas.', 'dwd.'))):
                    shared.extend(_exposed_class_members(cls, inspected_classes))
        if issubclass(kind, _RUNTIME_STORAGE) and not (capabilities and factory):
            continue
        if capabilities and id(item) not in inspected_members:
            inspected_members.add(id(item))
            if kind is FunctionType or kind is MethodType or kind is partial:
                _record_callable_inputs(item, raw_inputs, inspected_calls)
            if class_exposed:
                # The actual object selected by type() can be an element or a
                # field of this keyword value. Use the same stored members and
                # clone boundaries as when that object is supplied directly.
                shared.extend(_exposed_class_members(item if factory else kind, inspected_classes))
            # When the entire live class is already exposed, every method
            # and descriptor (including shadowed implementations) enters
            # the same worklist above. The narrower walk only selects a
            # subset and has no remaining receiver paths to record.
            if not (class_exposed and not future and not deep_copy and (live_estimators or reader_owner is None)):
                shared.extend(_supplied_members(item, factory, inspected_shapes, inspected_classes,
                                                raw_inputs, inspected_calls))
        if factory:
            continue
        if exposed_transformers and _has_transformer_keywords(item):
            # A raw transformer supplied as data can be used directly, even
            # when another setting replaces it on an evaluated fold's clone.
            yield from _supplied_argument_searches(item, future=pending is cloning)
            continue
        if (reader_owner is not None or live_estimators) and issubclass(kind, partial):
            _partial_member_reads(item, readers)
        if (reader_owner is not None or callable(item)) and id(item) not in inspected_receivers:
            # A stored callable or descriptor can implement its operation in
            # Python. Its class retains that implementation even when the
            # enclosing estimator is cloned. Native slot wrappers have no
            # application arguments of their own.
            inspected_receivers.add(id(item))
            for name in (('__call__', '__get__') if reader_owner is not None else ('__call__',)):
                method = getattr_static(kind, name, _MISSING)
                if method is not _MISSING and type(method) not in (WrapperDescriptorType, MethodDescriptorType):
                    readers.setdefault(id(item), (item, []))[1].append(method)
        if pending is cloning:
            if not _estimator_protocol(item) and not _callable_parameter_receiver(item):
                pending = copying
        # A selected FunctionTransformer.func can itself use sklearn's
        # parameterized clone without implementing fit or fit_transform.
        yield from _transferred_roots(item, searches_only)
        # This visitor follows data available to an application. A stored
        # FunctionTransformer can have its keyword dictionary read directly,
        # independently of the function that sklearn would call on that step.
        if _estimator_protocol(item) or _callable_parameter_receiver(item):
            if issubclass(kind, FrozenEstimator):
                if capabilities or live_estimators:
                    # Both supported clone hooks keep the fitted estimator.
                    # The stock frozen clone also preserves existing instance fields.
                    target = retained if pending is cloning else pending
                    target.append(_stored_field(item, 'estimator', _MISSING))
                    if pending is not cloning or _shares_frozen_clone(item):
                        target.extend(value for _, value in _public_stored_fields(item, fitted_only=False))
                if not searches_only:
                    yield item
                continue
            if searches_only and issubclass(kind, BaseSearchCV):
                yield item
                if not capabilities:
                    continue
            if (capabilities or live_estimators) and pending is not cloning:
                # The recipient may access an already fitted search or model as
                # data. A future sklearn clone instead receives constructor fields.
                pending.extend(value for _, value in _public_stored_fields(item, fitted_only=False))
            accessors = []
            fields = _stored_estimator_inputs(item, accessors)
            pending.extend(fields)
            if accessors:
                readers.setdefault(id(item), (item, []))[1].extend(accessors)
            if pending is cloning and issubclass(kind, _ESTIMATOR_PAYLOADS):
                retained.extend(fields)
        elif kind in scorers:
            # make_scorer keeps its public callable and keyword arguments in
            # these native fields and passes both to each score evaluation.
            pending.extend((_stored_field(item, '_score_func'), _stored_field(item, '_kwargs')))
        elif kind is multimetric:
            pending.append(_stored_field(item, '_scorers'))
        elif kind is WeakMethod:
            # Resolve the native weak edges without constructing or calling
            # an application method. A dead method cannot provide a model.
            owner = ref.__call__(item)
            if owner is not None:
                function = _stored_field(item, '_func_ref')
                if type(function) is not ref or _stored_field(item, '_meth_type') is not MethodType:
                    raise ValueError(_UNKNOWN_NESTED)
                if (function := ref.__call__(function)) is not None:
                    retained.extend((owner, function))
        elif issubclass(kind, ref):
            if (target := ref.__call__(item)) is not None:
                retained.append(target)
            if kind is not ref:
                pending.extend(value for _, value in _public_stored_fields(item, fitted_only=False))
        elif kind in ProxyTypes:
            # A retained proxy forwards attribute lookup to its referent.
            # Unlike ref, it has no native operation to expose that object.
            if searches_only or live_estimators:
                raise ValueError('A threaded search cannot inspect a retained weakref proxy. '
                                 'Use weakref.ref for a stored model or use n_jobs=1.')
        elif kind in (BuiltinMethodType, MethodWrapperType):
            # Native method objects expose their bound receiver directly. A
            # function such as a given dictionary's get can reveal its model.
            owner = item.__self__
            if owner is not None and not issubclass(type(owner), (type, ModuleType)):
                (retained if kind is BuiltinMethodType else pending).append(owner)
        elif kind is memoryview:
            try:
                pending.append(memoryview.obj.__get__(item))
            except ValueError:
                pass  # A released view no longer exposes its buffer.
        elif kind is np.flatiter:
            # NumPy iterators keep their operands in native storage. Read
            # the owning arrays without advancing a caller's iterator.
            retained.append(np.flatiter.base.__get__(item))
        elif kind is np.broadcast:
            retained.extend(np.broadcast.iters.__get__(item))
        elif kind is np.nditer:
            try:
                retained.extend(np.nditer.operands.__get__(item))
            except ValueError:
                pass  # A closed nditer no longer exposes its operands.
        elif kind is MethodType:
            owner = item.__self__
            if reader_owner is not None:
                # A stored bound method can belong to a different object
                # from the estimator exposing the constructor parameter.
                readers.setdefault(id(owner), (owner, []))[1].append(item.__func__)
                pending.append(owner)
            else:
                pending.extend((item.__func__, owner))
            if not issubclass(type(owner), (BaseEstimator, type)):
                pending.extend(value for name, value in _public_stored_fields(owner, fitted_only=False)
                               if not name.startswith('_'))
        elif kind is FunctionType:
            if live_estimators or scoring_inputs:
                # A supplied function can retain a previous model in
                # its annotations. Inspect existing storage without
                # evaluating annotations or following module globals.
                for part in get_referents(item):
                    if (issubclass(type(part), (dict, tuple)) and part is not item.__globals__
                            and part is not item.__builtins__ and part is not item.__closure__
                            and part is not item.__defaults__ and part is not item.__kwdefaults__
                            and part is not item.__dict__):
                        retained.append(part)
            if reader_owner is not None:
                _reader_member_inputs(item, reader_owner, readers)
                code = item.__code__
                _, used = _getter_reads(code)
                defaults = item.__defaults__ or ()
                args = zip(code.co_varnames[code.co_argcount - len(defaults):code.co_argcount], defaults)
                kwargs = dict.items(item.__kwdefaults__) if item.__kwdefaults__ is not None else ()
                for name, value in chain(args, kwargs):
                    if type(name) is str and name in used:
                        _reader_member_inputs(item, value, readers)
                        if find_transformers:
                            retained.append(value)
                for name, cell in zip(code.co_freevars, item.__closure__ or ()):
                    if name in used:
                        try:
                            value = cell.cell_contents
                        except ValueError:
                            continue  # An empty closure cell has no receiver.
                        _reader_member_inputs(item, value, readers)
                        retained.append(value)
            else:
                retained.append(_stored_function_closure(item))
            if reader_owner is None or not find_transformers:
                retained.extend((item.__defaults__, item.__kwdefaults__, item.__dict__))
        elif kind is Pattern:
            retained.extend(get_referents(item))
        elif kind is attrgetter or kind is itemgetter or kind is methodcaller:
            copied, kept = _operator_storage(item)
            pending.extend(copied)
            retained.extend(kept)
        elif kind is _ARRAY_FUNCTION:
            if searches_only and not _numpy_array_function(item):
                raise ValueError(_UNKNOWN_NESTED)
            # NumPy stores both its metadata dictionary and implementation
            # outside Python's GC traversal on some versions.
            retained.extend((vars(item), item._implementation))
        elif pending is copying and kind is pandas_series:
            # The new Flags belongs to the new Series. Following the original
            # flags' weakref would mark even the deep-copied attrs as retained.
            copying.extend(_series_copy_inputs(item, retained=retained))
        else:
            # Follow physical storage from the declared value, including a
            # container subclass's own state and an extension's backing blocks.
            # GC traversal calls no Python iterators, getters, or copy hooks.
            # The boundaries above exclude namespaces, frames and function globals.
            values = get_referents(item)
            if capabilities or hook_types is not None and callable(item):
                # The implicit type pointer is not a class delivered as data.
                # A slot can separately contain that same class as its value.
                # Looking up a live hook's signature does not run its constructor.
                # Explicit class selection is inspected by _may_fit_search.
                for index, value in enumerate(values):
                    if value is kind:
                        if hook_types is not None:
                            hook_types[id(kind)] = kind
                        del values[index]
                        break
            (retained if kind is np.ufunc else pending).extend(values)
        if issubclass(kind, np.dtype):
            pending.extend(_stored_dtype_objects(item))
        elif issubclass(kind, (np.ndarray, np.generic)):
            # Read the native backing storage, including the .data of a masked
            # array. Native descriptors bypass application dtype getters.
            dtype, owner = _array_backing(item)
            retained.append(dtype)
            if pending is retained and owner is not None:
                pending.append(owner)
            for field, subarray in _array_object_fields(item):
                # NumPy can retain object elements of structured subarray
                # fields even when it deep-copies the enclosing array.
                if pending is copying and subarray and _subarray_copy_keeps_objects():
                    retained.extend(field.flat)
                else:
                    pending.extend(field.flat)
        if (type(kind) in (type, ABCMeta)
                and type(declared := getattr_static(kind, '__dataclass_fields__', None)) is dict
                and all(type(field) is Field for field in declared.values())):
            # Dataclass fields can coexist with a namespace or container.
            # ClassVar and InitVar do not provide instance storage.
            pending.extend(_stored_field(item, field.name) for field in dataclass_fields(kind)
                           if type(field.name) is str)

    if raw_inputs:
        # A selected field can already have been visited through a sibling.
        # Recheck it only in the modes where it survived the original walk.
        # In particular, a future estimator clone can discard fitted state.
        kept = {identity for identity, mode, reader in seen if reader or mode == id(shared)}
        for original in (shared, cloning, copying):
            values = [value for identity, value in raw_inputs.items() if (identity in kept if original is shared
                      else (identity, id(original), False) in seen)]
            if values and scoring_inputs and original is shared and not searches_only:
                yield from _exposed_scoring_storage(values)
            elif values:
                yield from _fit_objects_in_storage(values, searches_only, future=original is cloning,
                                                   deep_copy=original is copying, capabilities=True,
                                                   find_transformers=find_transformers, class_exposed=True,
                                                   scoring_inputs=scoring_inputs)


def _selected_children(selected, part, prefix, parameters):
    if issubclass(type(selected), FrozenEstimator):
        # Its native setter refuses further nested parameters.
        if getattr_static(selected, 'set_params', None) is not FrozenEstimator.set_params:
            raise ValueError(_UNKNOWN_CLONE)
        return
    kind = type(selected)
    if not issubclass(kind, BaseEstimator):
        if type(selected) not in (bool, int, float, str, type(None)):
            raise ValueError(_UNKNOWN_CLONE)
        return
    direct = prefix + part
    plain = (getattr_static(selected, 'get_params', None) is BaseEstimator.get_params
             and getattr_static(selected, 'set_params', None) is BaseEstimator.set_params)
    field = _named_field(selected)
    stock = _fitted_base(kind)
    if (getattr_static(kind, '__getattribute__') is not object.__getattribute__
            or getattr_static(kind, '__setattr__') is not object.__setattr__
            or not plain and (field is None or stock is None or any(
                getattr_static(selected, name, _MISSING) is not getattr_static(stock, name, _MISSING)
                for name in ('get_params', 'set_params') + _NAMED_ROUTING))):
        # An application setter can redirect even a name that currently
        # resolves to an ordinary estimator in the constructor storage.
        raise ValueError(_UNKNOWN_CLONE)
    if plain or part in _parameters(kind, selected):
        stored = _stored_field(selected, part, _MISSING)
        if (stored is _MISSING or (getattr_static(kind, part, _MISSING) is stored
                                  and getattr_static(type(stored), '__get__', None) is not None)):
            raise ValueError(_UNKNOWN_CLONE)
        yield parameters.get(direct, stored), False
        if field is None or plain:
            return

    # ColumnTransformer resolves names from its original table, even if this
    # call also assigns transformers. Its _transformers setter can replace the
    # names before routing this same assignment. A constructor name can also
    # be present in the table until a later replacement repairs it.
    steps = _stored_field(selected, field)
    if field == 'transformers' and prefix + '_transformers' in parameters:
        raise ValueError(_UNKNOWN_CLONE)
    if field != 'transformers':
        steps = parameters.get(prefix + field, steps)
    entries = _stored_sequence(steps)
    if type(entries) is tuple and not entries and entries is not steps:
        raise ValueError(_UNKNOWN_CLONE)
    matched = False
    for entry in entries:
        row = _stored_sequence(entry)
        if len(row) != (3 if field == 'transformers' else 2):
            raise ValueError(_UNKNOWN_CLONE)
        name = _step_name(row[0])
        if name is _MISSING:
            yield row[1], True
            if direct in parameters:
                yield parameters[direct], True
        elif name == part:
            if matched:
                raise ValueError(_UNKNOWN_CLONE)
            matched = True
            yield parameters.get(direct, row[1]), False


def _check_nested_setters(item, layers):
    if not layers or not layers[-1]:
        return
    setters = [key for key in layers[-1]
               if key is not _MISSING and (key == 'estimator' or key.endswith('__estimator'))]
    if not setters:
        return
    if issubclass(type(item), FrozenEstimator):
        if (getattr_static(item, 'set_params', None) is not FrozenEstimator.set_params
                or getattr_static(type(item), '__setattr__') is not object.__setattr__
                or getattr_static(type(item), 'estimator', _MISSING) is not _MISSING):
            raise ValueError(_UNKNOWN_NESTED)
        if 'estimator' in setters and any(value is not None for value in layers[-1]['estimator']):
            if _shares_frozen_clone(item):
                raise ValueError(_MUTATION_ERROR)
            elif not _fresh_frozen_clone(item):
                raise ValueError(_UNKNOWN_NESTED)
        return
    # Outer folds observe their own clones. The nested native search clones
    # again for CV and refit. Prove the route before trusting its current
    # children: an application constructor or clone can introduce a new target.
    if not _native_nested_estimator(item):
        raise ValueError(_UNKNOWN_NESTED)
    parts = {key.partition('__')[0] for key in setters if '__' in key}
    if parts:
        for child, routed in _bound_children(item, layers, setter_parts=parts):
            _check_nested_setters(child, routed)


def _setter_targets(estimator, parameters):
    if not parameters:
        return
    if issubclass(type(estimator), FrozenEstimator):
        # Its stock setter ignores an explicit None.
        for key, value in parameters.items():
            name = _step_name(key)
            if name is _MISSING:
                raise ValueError(_AMBIGUOUS_NAME)
            if name == 'estimator':
                if getattr_static(estimator, 'set_params', None) is not FrozenEstimator.set_params:
                    raise ValueError(_UNKNOWN_CLONE)
                if value is not None:
                    yield estimator
        return
    if not any(_may_set_predictor(key) for key in parameters):
        return
    if any(type(key) is not str for key in parameters):
        normalized = {}
        for key, value in parameters.items():
            name = _step_name(key)
            if name is _MISSING:
                raise ValueError(_AMBIGUOUS_NAME)
            normalized[name] = value
        parameters = normalized
    for name, value in parameters.items():
        if (name == 'estimator' and getattr_static(estimator, 'set_params', None) is not BaseEstimator.set_params
                and _stock_class(type(estimator)) is None):
            raise ValueError(_UNKNOWN_CLONE)
        if not name.endswith('__estimator'):
            continue
        selected, prefix = [(estimator, False)], ''
        for part in name.split('__')[:-1]:
            selected = [(child, uncertain or opaque) for parent, uncertain in selected
                        for child, opaque in _selected_children(parent, part, prefix, parameters)]
            prefix += part + '__'
        for child, uncertain in selected:
            if issubclass(type(child), FrozenEstimator):
                if uncertain:
                    raise ValueError(_AMBIGUOUS_NAME)
                if getattr_static(child, 'set_params', None) is not FrozenEstimator.set_params:
                    raise ValueError(_UNKNOWN_CLONE)
                if value is not None:
                    yield child
            elif (issubclass(type(child), BaseEstimator)
                  and getattr_static(child, 'set_params', None) is not BaseEstimator.set_params
                  and _stock_class(type(child)) is None):
                # The terminal estimator can itself forward the plain
                # estimator= keyword to a different frozen wrapper.
                raise ValueError(_UNKNOWN_CLONE)
            elif not issubclass(type(child), BaseEstimator) and type(child) not in (bool, int, float, str, type(None)):
                raise ValueError(_UNKNOWN_CLONE)


def _native_parameter_clone():
    base = modules['sklearn.base']
    validation = modules['sklearn.model_selection._validation']
    clone = vars(validation).get('clone')
    inner = vars(base).get('_clone_parametrized')
    hook = getattr_static(BaseEstimator, '__sklearn_clone__', None)
    return (type(clone) is FunctionType and clone is vars(base).get('clone')
            and clone.__globals__ is vars(base) and clone.__code__.co_qualname == 'clone'
            and type(inner) is FunctionType and inner.__globals__ is vars(base)
            and inner.__code__.co_qualname == '_clone_parametrized'
            and type(hook) is FunctionType and hook.__globals__ is vars(base)
            and hook.__code__.co_qualname == 'BaseEstimator.__sklearn_clone__'
            and hook.__code__.co_names == ('_clone_parametrized',))


def _application_clone_inputs(item):
    # Opaque lookup is reason to observe the native dispatch. Only the
    # method actually selected there can enter the parameterized clone.
    kind = type(item)
    if (type(kind) not in (type, ABCMeta) or id(kind) in _GRID_ATOMS or kind in ProxyTypes
            or issubclass(kind, (type, FrozenEstimator))):
        return None
    if (not _estimator_protocol(item)
            and not (callable(item) and getattr_static(item, 'get_params', _MISSING) is not _MISSING)):
        return None
    if (not issubclass(kind, BaseEstimator) or getattr_static(kind, '__getattribute__') is not object.__getattribute__):
        return _MISSING  # Observe only if the native dispatcher actually selects the parameterized clone.
    if (getattr_static(kind, '__class__') is not vars(object)['__class__']
            or getattr_static(item, '__sklearn_clone__', None) is not BaseEstimator.__sklearn_clone__):
        return _MISSING
    storage = getattr_static(kind, '__dict__', None)
    if (type(storage) is not GetSetDescriptorType or storage.__name__ != '__dict__'
            or storage.__objclass__ not in kind.__mro__ or '__sklearn_clone__' in storage.__get__(item)):
        return _MISSING
    if (getattr_static(item, 'get_params', None) is not BaseEstimator.get_params
            or not _same_param_method(getattr_static(item, '_get_param_names', None), _STANDARD_PARAM_NAMES)):
        return _MISSING
    values = []
    for name in _constructor_fields(kind, item):
        value = _stored_field(item, name, _MISSING)
        if (value is _MISSING or value is getattr_static(kind, name, _MISSING)
                and getattr_static(type(value), '__get__', None) is not None):
            return _MISSING
        values.append(value)
    return values


def _metaclass_clone_receiver(item):
    # A different metaclass does not change sklearn's instance clone
    # dispatch. Read physical storage without asking the metaclass for its
    # MRO, namespace, subclass relationships, equality or hash.
    mro = type.__dict__['__mro__'].__get__(type(item))
    if any(base is type or base is FrozenEstimator for base in mro):
        return False
    parameters = False
    fit = callable(item)
    for base in mro:
        members = type.__dict__['__dict__'].__get__(base)
        parameters = parameters or 'get_params' in members
        fit = fit or 'fit' in members or 'fit_transform' in members
        storage = members.get('__dict__')
        if type(storage) is GetSetDescriptorType and storage.__objclass__ is base and storage.__name__ == '__dict__':
            state = storage.__get__(item)
            parameters = parameters or 'get_params' in state
            fit = fit or 'fit' in state or 'fit_transform' in state
        if parameters and fit:
            return True
    return False


def _needs_clone_evidence(estimator, *, transfers):
    # The ordinary path uses sklearn's original evaluator and clone. Looking
    # only at native constructor routes also bounds this check on fitted models.
    pending = [estimator]
    seen = set()
    while pending:
        item = pending.pop()
        if id(item) in seen:
            continue
        seen.add(id(item))
        kind = type(item)
        if type(kind) is not type and type(kind) is not ABCMeta:
            if transfers and _metaclass_clone_receiver(item):
                return True
            continue
        if transfers and kind in (list, tuple, set, frozenset, dict):
            pending.extend(item.values() if kind is dict else item)
            continue
        if issubclass(type(item), FrozenEstimator):
            if _fresh_frozen_clone(item):
                return True
        elif not issubclass(kind, BaseEstimator):
            if transfers and _application_clone_inputs(item) is _MISSING:
                return True
        elif _native_nested_estimator(item):
            if transfers:
                pending.extend(_stored_field(item, name) for name in _parameters(kind, item))
                continue
            pending.extend(_delegates(item))
            field = _named_field(item)
            if field is not None:
                pending.extend(child for _, child, plain in _steps(_stored_field(item, field),
                               3 if field == 'transformers' else 2) if plain)
        elif transfers:
            inputs = _application_clone_inputs(item)
            if inputs is _MISSING:
                return True
            if inputs is not None:
                pending.extend(inputs)
    return False


@lru_cache(maxsize=4)
def _native_transfer_call(code):
    # After the exact-container branches, the installed estimator clone
    # has one keyword clone stored in its parameter map. Its optional
    # metadata copy has no safe keyword and is assigned to the clone.
    ops = list(get_instructions(code))
    start = next((i for i, op in enumerate(ops) if op.opname == 'STORE_FAST' and op.argval == 'klass'), None)
    if start is None:
        return False
    calls = [i for i in range(start, len(ops)) if ops[i].opname == 'LOAD_GLOBAL' and ops[i].argval == 'clone']
    if len(calls) not in (1, 2):
        return False
    call = ops[calls[0] + 1:calls[0] + 12]
    if (len(call) < 5 or call[0].argval != 'param' or call[1].opname != 'LOAD_CONST' or call[1].argval is not False
            or not any(op.opname == 'STORE_SUBSCR' for op in call)
            or not any((op.opname == 'KW_NAMES' and code.co_consts[op.arg] == ('safe',))
                       or (op.opname == 'LOAD_CONST' and op.argval == ('safe',)) for op in call)):
        return False
    if len(calls) == 2:
        call = ops[calls[1] + 1:calls[1] + 6]
        return (len(call) >= 3 and call[0].argval == 'estimator' and call[1].opname == 'LOAD_ATTR'
                and call[1].argval == '_metadata_request' and any(op.opname == 'CALL' and op.arg == 1 for op in call)
                and not any(op.opname in ('KW_NAMES', 'CALL_KW') for op in call))
    return True


def _dispatch_shape(estimator, *, safe=True):
    # Reference bytecode for the installed dispatcher. Its globals are
    # supplied by sklearn whenever we execute a private function copy.
    if hasattr(estimator, '__sklearn_clone__') and not inspect.isclass(estimator):
        return estimator.__sklearn_clone__()
    return _clone_parametrized(estimator, safe=safe)


def _observed_dispatch(estimator, *, safe=True):
    if hasattr(estimator, '__sklearn_clone__') and not inspect.isclass(estimator):
        selected = estimator.__sklearn_clone__
        if _selected_base_clone(selected, estimator):
            return _clone_parametrized(estimator)
        return selected()
    return _clone_parametrized(estimator, safe=safe)


def _selected_base_clone(selected, estimator):
    return (type(selected) is MethodType and selected.__self__ is estimator
            and selected.__func__ is BaseEstimator.__sklearn_clone__)


def _field_read(self):
    return self.value


class _ForwardedGetterShapes:
    def keyword(self, deep=True):
        return super().get_params(deep=deep)

    def positional(self, deep=True):
        return super().get_params(deep)


@lru_cache(maxsize=128)
def _literal_parameter_fields(code):
    # A straight-line literal dict may project named receiver fields with
    # no calls, branches or computed keys. Comprehensions and other getter
    # bodies remain application-defined.
    ops = [op for op in get_instructions(code) if op.opname not in ('RESUME', 'NOP')]
    if (not code.co_argcount or len(ops) < 5 or ops[-1].opname != 'RETURN_VALUE' or code.co_exceptiontable):
        return ()
    build = ops[-2]
    if build.opname == 'BUILD_CONST_KEY_MAP' and ops[-3].opname == 'LOAD_CONST':
        keys, values = ops[-3].argval, ops[:-3]
        if type(keys) is not tuple or len(keys) != build.arg or len(values) != 2 * len(keys):
            return ()
    elif build.opname == 'BUILD_MAP' and len(ops) == 3 * build.arg + 2:
        fields = ops[:-2]
        if any(op.opname != 'LOAD_CONST' for op in fields[::3]):
            return ()
        keys = tuple(op.argval for op in fields[::3])
        values = [op for i, op in enumerate(fields) if i % 3]
    else:
        return ()
    if (not all(type(key) is str for key in keys) or len(set(keys)) != len(keys)
            or any(op.opname not in ('LOAD_FAST', 'LOAD_FAST_BORROW') or op.argval != code.co_varnames[0]
                   for op in values[::2]) or any(op.opname != 'LOAD_ATTR' for op in values[1::2])):
        return ()
    return tuple(zip(keys, (op.argval for op in values[1::2])))


def _mro_field(mro, name):
    for owner in mro:
        value = type.__dict__['__dict__'].__get__(owner).get(name, _MISSING)
        if value is not _MISSING:
            return value
    return _MISSING


def _instance_parameter_dict(item, mro):
    for owner in mro:
        storage = type.__dict__['__dict__'].__get__(owner).get('__dict__')
        if type(storage) is GetSetDescriptorType and storage.__objclass__ is owner and storage.__name__ == '__dict__':
            return storage.__get__(item)
    # A slot-only object has no dictionary. A class that hid its native
    # dictionary descriptor cannot prove the absence of instance overrides.
    if type.__dict__['__dictoffset__'].__get__(type(item)) == 0:
        return {}
    return None


def _backing_parameter_field(item, name, mro, state):
    if dict.__contains__(state, 'get_params'):
        return None
    # Follow only an unchanged super() call, all the way to the native
    # getter. A forwarding method can also inherit an application getter.
    shapes = (_ForwardedGetterShapes.keyword.__code__, _ForwardedGetterShapes.positional.__code__)
    for owner in mro:
        method = type.__dict__['__dict__'].__get__(owner).get('get_params', _MISSING)
        if method is _MISSING:
            continue
        if method is BaseEstimator.get_params:
            return name
        if type(method) is not FunctionType:
            return None
        code = method.__code__
        projection = _literal_parameter_fields(code)
        if projection:
            if all(_passive_parameter_field(item, field, mro, state) is not _MISSING for _, field in projection):
                return dict(projection).get(name)
            return None
        if (type(method.__globals__) is not dict or type(method.__builtins__) is not dict
                or method.__globals__.get('super', method.__builtins__.get('super')) is not super):
            return None
        if (code.co_freevars != ('__class__',) or code.co_exceptiontable
                or not any(code.co_code == shape.co_code and code.co_names == shape.co_names
                           and code.co_consts[1:] == shape.co_consts[1:] for shape in shapes)):
            return None
        try:
            if method.__closure__[0].cell_contents is not owner:
                return None
        except ValueError:
            return None
    return None


def _passive_parameter_field(item, name, mro, state):
    value = _mro_field(mro, name)
    if type(value) is property and type(value.fget) is FunctionType:
        code = value.fget.__code__
        if (code.co_code != _field_read.__code__.co_code or len(code.co_names) != 1 or code.co_exceptiontable):
            return _MISSING
        name = code.co_names[0]
        value = _mro_field(mro, name)
    if type(value) is MemberDescriptorType and value.__name__ == name and any(owner is value.__objclass__ for owner in mro):
        try:
            return value.__get__(item)
        except AttributeError:
            return _MISSING
    if value is not _MISSING:
        descriptor = type.__dict__['__mro__'].__get__(type(value))
        if _mro_field(descriptor, '__get__') is not _MISSING:
            if _mro_field(descriptor, '__set__') is not _MISSING or _mro_field(descriptor, '__delete__') is not _MISSING:
                return _MISSING
            value = _MISSING  # A stored field can shadow a nondata descriptor.
    return dict.get(state, name, value)


def _native_live_parameter(item, name, copied):
    # Relinquish the extra root only when this particular declared parameter
    # is visibly backed by the native getter. Another attribute can contain
    # the same object and later be overwritten independently.
    mro = type.__dict__['__mro__'].__get__(type(item))
    if type(name) is not str or _mro_field(mro, '__getattribute__') is not object.__getattribute__:
        return False
    state = _instance_parameter_dict(item, mro)
    if state is None:
        return False
    field = _backing_parameter_field(item, name, mro, state)
    return field is not None and _passive_parameter_field(item, field, mro, state) is copied


def _receipt_ref(item, discard=None):
    try:
        return ref(item, discard)
    except TypeError:
        # Protocol estimators can have slots without __weakref__. The
        # evaluation releases pending receipts, and each submitted fold
        # clears its own receipt as soon as it exits.
        return lambda: item


def _clone_with_evidence(native, value, owned, transfers=None, **options):
    # Run the installed recursive clone once. Capture the result of the known
    # allocating hook at its return, never infer allocation from a new identity
    # found after a custom clone/deepcopy has run. Opaque ancestors and Python
    # deepcopy use the original implementation with no access to this record.
    base = modules['sklearn.base']
    inner = vars(base)['_clone_parametrized']
    admit_fresh = True

    def capture_getter(item, safe):
        received = []

        def transfer(value, *, safe=True):
            copied = clone(value, safe=safe)
            if not safe and id(type(copied)) not in _GRID_ATOMS:
                name = _MISSING
                caller = _getframe(1)
                try:
                    if qualified and caller.f_code is inner.__code__ and caller.f_globals is local_globals:
                        state = caller.f_locals
                        mapping, key = state.get('new_object_params'), state.get('name')
                        if (type(mapping) is dict and type(key) is str and state.get('estimator') is item
                                and state.get('param') is value and dict.get(mapping, key, _MISSING) is value):
                            name = key
                finally:
                    del caller
                received.append((name, copied))
            return copied

        qualified = _native_transfer_call(inner.__code__)
        local_globals = dict(inner.__globals__, clone=transfer)
        collect = FunctionType(inner.__code__, local_globals, inner.__name__, inner.__defaults__, inner.__closure__)
        collect.__kwdefaults__ = inner.__kwdefaults__
        nonlocal admit_fresh
        previous, admit_fresh = admit_fresh, False
        try:
            shape = _dispatch_shape.__code__
            dispatch_code = native.__code__
            if (dispatch_code.co_code == shape.co_code and dispatch_code.co_names == shape.co_names
                    and dispatch_code.co_consts[1:] == shape.co_consts[1:]):
                bindings = dict(native.__globals__, _selected_base_clone=_selected_base_clone, _clone_parametrized=collect)
                dispatch = FunctionType(_observed_dispatch.__code__, bindings, native.__name__)
                dispatch.__kwdefaults__ = native.__kwdefaults__
                result = dispatch(item, safe=safe)
            else:
                result = native(item, safe=safe)
        finally:
            admit_fresh = previous
            del local_globals['clone']
        opaque = [copied for name, copied in received if not _native_live_parameter(result, name, copied)]
        if opaque and type(result) is type(item):
            extra = {}
            for searches in (True, False):
                if not qualified:
                    extra[searches] = None
                    continue
                try:
                    actual = {id(root): root for root in _stored_fit_objects(opaque, searches)}
                    extra[searches] = tuple(_receipt_ref(root) for root in actual.values())
                except (ValueError, TypeError):
                    # Defer until this exact receiver survives configuration.
                    extra[searches] = None
            if any(roots is None or roots for roots in extra.values()):
                transfers[id(result)] = _receipt_ref(result), extra
        return result

    def clone(item, *, safe=True):
        nonlocal admit_fresh
        kind = type(item)
        if type(kind) is not type and type(kind) is not ABCMeta:
            if transfers is not None and _metaclass_clone_receiver(item):
                return capture_getter(item, safe)
            return native(item, safe=safe)
        if issubclass(kind, FrozenEstimator) and _fresh_frozen_clone(item):
            result = native(item, safe=safe)
            if admit_fresh and type(result) is kind and result is not item:
                owned[id(result)] = result
            return result
        if kind in (list, tuple, dict) or _native_nested_estimator(item):
            return recurse(item, safe=safe)
        if transfers is not None:
            inputs = () if kind in (set, frozenset) else _application_clone_inputs(item)
            if inputs is _MISSING:
                return capture_getter(item, safe)
            if inputs is not None:
                # Traversal of ordinary application parameters supplies no
                # evidence that a descendant wrapper is owned by this fold.
                previous, admit_fresh = admit_fresh, False
                try:
                    return recurse(item, safe=safe)
                finally:
                    admit_fresh = previous
        return native(item, safe=safe)

    namespace = dict(inner.__globals__, clone=clone)
    recurse = FunctionType(inner.__code__, namespace, inner.__name__, inner.__defaults__, inner.__closure__)
    recurse.__kwdefaults__ = inner.__kwdefaults__
    try:
        return clone(value, **options)
    finally:
        namespace.pop('clone')


class FoldCloneEvidence:
    def __init__(self, native, transfers):
        self.native = native
        self.transfers = transfers
        self.folds = {}

    @classmethod
    def for_template(cls, estimator, native, *, transfers=True):
        if (not _native_parameter_clone() or native is not vars(modules['sklearn.base'])['clone']
                or not _needs_clone_evidence(estimator, transfers=transfers)):
            return None
        return cls(native, transfers)

    def clone(self, estimator, **options):
        owned = {}
        transfers = {} if self.transfers else None
        fold = _clone_with_evidence(self.native, estimator, owned, transfers, **options)
        if owned or transfers:
            # A splitter can change the executor after this call. Keep neither
            # a fitted fold nor its children alive in a serial/unsubmitted job.
            key = id(fold)
            def discard(dead):
                self.folds.pop(key, None)
            self.folds[key] = _receipt_ref(fold, discard), {k: ref(v) for k, v in owned.items()}, transfers
        return fold

    def take(self, fold):
        record = self.folds.pop(id(fold), None)
        if record is None or record[0]() is not fold:
            return {}, {}
        return {k: obj for k, weak in record[1].items() if (obj := weak()) is not None}, record[2] or {}


def _check_parameters(fold, parameters):
    if parameters is None:
        return False
    if type(parameters) is not dict or not _native_parameter_clone():
        return True
    return any(_may_set_predictor(key) for key in parameters)


def _plain_pipeline(estimator, context, parameters=None):
    # A flat stock pipeline with no meta-estimator or registration cannot acquire
    # a frozen step from an empty parameter dict. Any nonempty grid is checked
    # against the actual estimator after sklearn has applied its parameters.
    callbacks = vars(context).get('_callbacks')
    if (type(estimator) is not Pipeline or type(callbacks) is not list or callbacks
            or '_skl_callbacks' in vars(estimator) or (parameters is not None and type(parameters) is not dict)):
        return False
    steps = vars(estimator).get('steps')
    if type(steps) not in (list, tuple):
        return False
    targets = {}
    for entry in steps:
        if type(entry) not in (tuple, list) or len(entry) != 2:
            return False
        name = _step_name(entry[0])
        if name is _MISSING:
            return False
        child = entry[1]
        kind = type(child)
        if type(kind) not in (type, ABCMeta):
            return False
        module = modules.get(kind.__module__)
        if (kind is FrozenEstimator or _named_field(child) is not None or issubclass(kind, MetaEstimatorMixin)
                or next(_delegates(child), None) is not None or module is None
                or not kind.__module__.startswith('sklearn.') or vars(module).get(kind.__name__) is not kind
                or '_skl_callbacks' in vars(child) or any(
                    type(key) is not str or callable(value) or callable(getattr_static(kind, key, None))
                    or key == 'scoring' and issubclass(type(value), dict)
                    for key, value in vars(child).items())):
            return False
        if parameters:
            targets[name] = child
    for key, value in (parameters or {}).items():
        key = _step_name(key)
        if key is _MISSING or type(value) not in (bool, int, float, str, type(None)):
            return False
        name, sep, field = key.partition('__')
        child = targets.get(name)
        if (not sep or child is None or field not in vars(child)
                or getattr_static(type(child), field, _MISSING) is not _MISSING
                or getattr_static(child, 'set_params', None) is not BaseEstimator.set_params):
            return False
    return True


_PIPELINE_FIT = ContextVar('dwd_pipeline_fit', default=None)
_FIT_CALLS = {
    '_fit_and_score': ('fit',),
    'Pipeline.fit': ('_init_callback_context', '_fit', 'fit'),
    'Pipeline.fit_transform': ('_init_callback_context', '_fit', 'fit_transform', 'fit'),
    'Pipeline._fit': ('cache',),
    '_fit_transform_one': ('fit_transform', 'fit'),
}


@lru_cache(maxsize=12)
def _local_fit_code(code):
    # Compile, but never execute, the installed source. Only substitute the
    # selected method at its native call expression after all constants, names,
    # exception tables and original instructions match the running function.
    names = _FIT_CALLS.get(code.co_qualname)
    if names is None or code.co_freevars:
        return None
    try:
        lines, first = inspect.getsourcelines(code)
        source = ''.join(lines)
        member = code.co_qualname.startswith('Pipeline.')
        if member:
            source = 'class Pipeline:\n' + source
            first -= 1
        if code.co_name == '_fit_and_score':
            # CPython uses module import bindings to compile calls such as
            # time.time(). Preserve those bindings when qualifying this fold.
            source = inspect.getsource(modules['sklearn.model_selection._validation'])
            tree = ast.parse(source, code.co_filename)
            scope, = (node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == code.co_name)
        else:
            tree = ast.increment_lineno(ast.parse(source, code.co_filename), first - 1)
            scope = tree

        def compile_body():
            unit = compile(tree, code.co_filename, 'exec', dont_inherit=True)
            if member:
                unit, = (part for part in unit.co_consts if type(part) is CodeType)
            body, = (part for part in unit.co_consts if type(part) is CodeType and part.co_name == code.co_name)
            return body

        if _fold_code_data(compile_body()) != _fold_code_data(code):
            return None
        selected = set()
        for node in ast.walk(scope):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in names:
                original = node.func
                selected.add(original.attr)
                # Evaluate the original receiver and perform its actual
                # attribute lookup once, before evaluating the call arguments.
                node.func = ast.copy_location(ast.Call(ast.Name('_dwd_fit_method', ast.Load()),
                                                       [original, ast.Constant(original.attr)], []), original)
        if selected == set(names):
            ast.fix_missing_locations(tree)
            return compile_body()
    except (OSError, TypeError, ValueError, SyntaxError, IndentationError):
        pass
    return None


def _fit_frame(frame):
    namespace = frame.f_globals
    if type(namespace) is _ForwardGlobals and vars(namespace).get('executing') is frame.f_code:
        return namespace.origin
    return frame.f_code, namespace


def _local_fit_function(native, *, globals_override=None):
    code = _local_fit_code(native.__code__) if globals_override is None else native.__code__
    if code is None:
        return None
    original = native.__globals__
    namespace = _ForwardGlobals(original, _dwd_fit_method=_select_fit_method, __builtins__=native.__builtins__)
    if globals_override:
        namespace.update(globals_override)
    while type(original) is _ForwardGlobals:
        original = original.original
    namespace.origin, namespace.executing = (native.__code__, original), code
    copied = FunctionType(code, namespace, native.__name__, native.__defaults__, native.__closure__)
    copied.__module__, copied.__qualname__, copied.__kwdefaults__ = native.__module__, native.__qualname__, native.__kwdefaults__
    return copied


def _local_pipeline_method(method, name):
    if name == '_fit':
        body = _local_fit_function(method.__func__)
    else:
        outer = method.__func__
        wrapped = vars(outer).get('__wrapped__')
        if (type(wrapped) is not FunctionType or outer.__code__.co_qualname != '_fit_context.<locals>.decorator.<locals>.wrapper'
                or outer.__globals__ is not vars(modules['sklearn.base']) or 'fit_method' not in outer.__code__.co_freevars):
            return None
        local = _local_fit_function(wrapped)
        if local is None:
            return None
        cells = list(outer.__closure__)
        index = outer.__code__.co_freevars.index('fit_method')
        if cells[index].cell_contents is not wrapped:
            return None
        cells[index] = CellType(local)
        body = FunctionType(outer.__code__, outer.__globals__, outer.__name__, outer.__defaults__, tuple(cells))
        body.__kwdefaults__ = outer.__kwdefaults__
    return None if body is None else MethodType(body, method.__self__)


class _PipelineCacheCall:
    def __init__(self, native, helper, mode):
        self.native = native
        compute = object.__new__(type(native))
        vars(compute).update(vars(native), func=helper)
        if mode == 'disabled':
            self.nested = compute
        else:
            # Keep the original function for joblib's in-memory identity,
            # code validation, key and cache hit. Only a real miss invokes
            # the private nested-pipeline calculation.
            reader = object.__new__(type(native))
            vars(reader).update(vars(native), _call=compute._call)
            self.nested = reader

    def __call__(self, *args, **kwargs):
        child = args[0] if args else kwargs.get('transformer')
        selected = self.nested if type(child) is Pipeline else self.native
        return selected(*args, **kwargs)


def _pipeline_cache(method):
    if type(method) is not MethodType or not _stock_pipeline_memory(method.__self__):
        return method

    def cache(helper, *args, **kwargs):
        # The native cache always receives the original callable. Custom
        # backends and non-pipeline transformers keep their native execution.
        cached = method(helper, *args, **kwargs)
        mode = _pipeline_cache_mode(method.__self__, cached)
        pipeline = modules[Pipeline.__module__]
        original = vars(pipeline).get('_fit_transform_one')
        if (mode == 'opaque' or type(helper) is not FunctionType or helper is not vars(pipeline).get('_fit_transform_one_with_callbacks')
                or helper.__globals__ is not vars(pipeline) or helper.__code__.co_qualname != '_fit_transform_one_with_callbacks'
                or type(original) is not FunctionType or original.__globals__ is not vars(pipeline)
                or original.__code__.co_qualname != '_fit_transform_one'):
            return cached

        def transform(*args, **kwargs):
            selected = vars(pipeline)['_fit_transform_one']
            if selected is original:
                selected = _local_fit_function(original) or original
            return selected(*args, **kwargs)

        local = _local_fit_function(helper, globals_override={'_fit_transform_one': transform})
        return _PipelineCacheCall(cached, local, mode)

    return cache


def _select_fit_method(method, name):
    scope = _PIPELINE_FIT.get()
    if scope is None:
        return method
    if name == 'cache':
        return _pipeline_cache(method)
    estimator, initialize, fallback = scope
    if type(method) is MethodType and method.__self__ is estimator:
        if name == '_init_callback_context':
            raw = getattr_static(modules['sklearn.callback._callback_support'].CallbackSupportMixin, name)
            if method.__func__ is raw:
                return partial(initialize, method)
        elif _native_step_method(estimator, name, 'Pipeline', modules[Pipeline.__module__]):
            local = _local_pipeline_method(method, name)
            if local is not None:
                return local
    fallback()
    return method


def _native_pipeline_fit(fit, fit_transform, inner):
    module = modules['sklearn.pipeline']
    methods = (getattr(fit, '__wrapped__', None), getattr(fit_transform, '__wrapped__', None), inner)
    for function, name in zip(methods, ('fit', 'fit_transform', '_fit')):
        if (type(function) is not FunctionType or function.__globals__ is not vars(module)
                or function.__code__.co_qualname != 'Pipeline.' + name):
            return False
    expected = {'_init_callback_context', 'subcontext', 'propagate_callback_context'}
    return (all(expected <= set(method.__code__.co_names) for method in methods[:2])
            and '_fit_transform_one_with_callbacks' in inner.__code__.co_names)


def _stock_pipeline_memory(memory):
    module = modules.get('joblib.memory')
    return (module is not None and type(memory) is vars(module).get('Memory')
            and 'cache' not in vars(memory) and _native_step_method(memory, 'cache', 'Memory', module))


def _pipeline_cache_mode(memory, cached):
    # Inspect what the running Pipeline actually obtained from memory.cache.
    # Never call a cache lookup twice: the real call decides hit versus miss.
    module = modules.get('joblib.memory')
    pipeline = modules[Pipeline.__module__]
    helper = vars(pipeline).get('_fit_transform_one_with_callbacks')
    if type(cached) is _PipelineCacheCall:
        cached = cached.native
    if (not _stock_pipeline_memory(memory) or type(helper) is not FunctionType
            or helper.__globals__ is not vars(pipeline) or helper.__code__.co_qualname != '_fit_transform_one_with_callbacks'
            or _stored_field(cached, 'func') is not helper):
        return 'opaque'
    if (type(cached) is vars(module).get('NotMemorizedFunc') and _stored_field(memory, 'store_backend') is None
            and _native_step_method(cached, '__call__', 'NotMemorizedFunc', module)):
        return 'disabled'
    backend = modules.get('joblib._store_backends')
    ignores = _stored_field(cached, 'ignore')
    if (type(cached) is vars(module).get('MemorizedFunc') and backend is not None
            and type(_stored_field(cached, 'store_backend')) is vars(backend).get('FileSystemStoreBackend')
            and type(ignores) in (list, tuple) and all(type(name) is str for name in ignores)
            and {'caller', 'callback_ctx'} <= set(ignores)
            and ('callback_params' not in helper.__code__.co_varnames or 'callback_params' in ignores)
            and all(_native_step_method(cached, name, 'MemorizedFunc', module)
                    for name in ('__call__', '_cached_call', '_get_args_id', '_call', '_persist_input'))):
        return 'cached'
    return 'opaque'


def _known_initializer(estimator, context):
    state = vars(estimator)
    memory, steps = state.get('memory'), state.get('steps')
    single = type(steps) in (list, tuple) and len(steps) == 1
    if (not (memory is None or type(memory) is str or _stock_pipeline_memory(memory) or single)
            or any(name in state for name in ('_init_callback_context', 'fit', 'fit_transform', '_fit'))):
        return None
    support = getattr(modules.get('sklearn.callback._callback_support'), 'CallbackSupportMixin', None)
    initialize = getattr_static(support, '_init_callback_context', None)
    if (type(initialize) is not FunctionType or initialize.__globals__.get('CallbackContext') is not type(context)
            or getattr_static(estimator, '_init_callback_context', None) is not initialize):
        return None
    fit = getattr_static(Pipeline, 'fit', None)
    transform = getattr_static(Pipeline, 'fit_transform', None)
    descriptor = getattr(modules.get('sklearn.utils._available_if'), '_AvailableIfDescriptor', None)
    transform = vars(transform).get('fn') if type(transform) is descriptor else None
    inner = getattr_static(Pipeline, '_fit', None)
    if (all(type(fn) is FunctionType for fn in (fit, transform, inner)) and _native_pipeline_fit(fit, transform, inner)
            and all(_local_fit_code(fn.__code__) is not None for fn in (fit.__wrapped__, transform.__wrapped__, inner))):
        return initialize, inner.__code__, fit.__wrapped__.__code__, transform.__wrapped__.__code__
    return None


class _FoldCallbackChecks:
    def __init__(self, benchmarks, stack, model):
        self.benchmarks = benchmarks
        self.stack = stack
        self.model = model
        self.failure = None

    def check_failure(self):
        if self.failure is not None:
            raise self.failure
        if self.benchmarks.check_scope is not None:
            self.benchmarks.check_scope()

    def check(self, inspect_inputs, *args, **kwargs):
        self.check_failure()
        token = _BENCHMARK_CHECKS.set(self.benchmarks)
        try:
            inspect_inputs(*args, **kwargs)
            self.benchmarks.qualify_predictions(self.model)
            self.benchmarks.enter(self.stack)
        except Exception as error:
            # sklearn catches begin errors under numeric error_score and
            # invokes end in finally. Retain the first guard refusal through
            # the entire evaluator; user callback errors keep native handling.
            self.failure = error
            self.stack.callback(_reject_fold, error)
            raise
        finally:
            _BENCHMARK_CHECKS.reset(token)


def _propagation_warning(message):
    warnings.warn(message)


@lru_cache(maxsize=4)
def _native_warning_site(native):
    # Use sklearn's warning location, globals and warning registry. This also
    # preserves deduplication across native and checked folds in one process.
    line = next(op.positions.lineno for op in _receiver_instructions(native.__code__)
                if op.opname in ('LOAD_ATTR', 'LOAD_METHOD') and op.argval == 'warn')
    code = _propagation_warning.__code__.replace(co_filename=native.__code__.co_filename, co_firstlineno=line - 1)
    return FunctionType(code, native.__globals__)


def _native_weight_receiver(estimator):
    kind = type(estimator)
    support = modules.get('sklearn.callback._callback_support')
    if support is None or not _native_step_method(estimator, '_get_manual_callback_params', 'CallbackSupportMixin', support):
        return False
    if _native_search_type(estimator):
        module = modules[BaseSearchCV.__module__]
        return all(_native_step_method(estimator, name, 'BaseSearchCV', module)
                   for name in ('fit', '_get_routed_params_for_fit'))
    if kind is StandardScaler:
        return (all(_native_step_method(estimator, name, 'StandardScaler', modules[kind.__module__])
                    for name in ('fit', '_partial_fit'))
                and _native_step_method(estimator, 'fit_transform', 'TransformerMixin', modules['sklearn.base']))
    module = modules.get('sklearn.linear_model._logistic')
    return (module is not None and kind is vars(module).get('LogisticRegression')
            and _native_step_method(estimator, 'fit', 'LogisticRegression', module))


@lru_cache(maxsize=32)
def _separate_logistic_paths(fit, scorer, routing):
    # The CV fit launches separate numerical paths and refits without a
    # callback context. The fold scorer receives data and configuration only.
    fit_names = set(fit.co_names)
    if not {'_logistic_regression_path', '_log_reg_scoring_path', 'delayed'} <= fit_names:
        return False
    if not {'_logistic_regression_path', 'LogisticRegression'} <= set(scorer.co_names):
        return False
    parameters = scorer.co_varnames[:scorer.co_argcount + scorer.co_kwonlyargcount]
    if (scorer.co_flags & (inspect.CO_VARARGS | inspect.CO_VARKEYWORDS)
            or {'estimator', 'callback_ctx', 'callback_params'} & set(parameters)):
        return False
    for code in _lexical_method_bodies(fit) + _lexical_method_bodies(scorer) + _lexical_method_bodies(routing):
        if any('callback' in name for name in code.co_names):
            return False
    nullable = ('callback_ctx', 'callback_params')
    for body in _lexical_method_bodies(fit) + _lexical_method_bodies(scorer):
        ops = _scoring_grid_instructions(body)
        for index, op in enumerate(ops):
            if op.opname not in ('LOAD_CONST', 'KW_NAMES'):
                continue
            value = body.co_consts[op.arg]
            if type(value) is tuple and any(type(key) is str and key in nullable for key in value):
                return False
            if type(value) is str and value in nullable:
                # CPython builds this long keyword mapping one entry at a
                # time. The scoring path explicitly passes a null context.
                if (body is not scorer or index + 2 >= len(ops) or ops[index + 1].opname != 'LOAD_CONST'
                        or ops[index + 1].argval is not None or ops[index + 2].opname != 'MAP_ADD'):
                    return False
    return True


def _logistic_cv_without_fit_callbacks(item):
    module = modules.get('sklearn.linear_model._logistic')
    if module is None or type(item) is not vars(module).get('LogisticRegressionCV'):
        return False
    if not all(_native_step_method(item, name, 'LogisticRegressionCV', module)
               for name in ('fit', 'get_metadata_routing', '_get_scorer')):
        return False
    fit = getattr_static(item, 'fit')
    fit = vars(fit).get('__wrapped__', fit)
    scorer = vars(module).get('_log_reg_scoring_path')
    path = vars(module).get('_logistic_regression_path')
    for function, name in ((scorer, '_log_reg_scoring_path'), (path, '_logistic_regression_path')):
        if (type(function) is not FunctionType or function.__globals__ is not vars(module)
                or function.__code__.co_qualname != name):
            return False
    defaults = path.__kwdefaults__
    return (type(defaults) is dict
            and all(defaults.get(key, _MISSING) is None for key in ('estimator', 'callback_ctx', 'callback_params'))
            and getattr_static(item, '_callback_fit_ctx', _MISSING) is _MISSING
            and _separate_logistic_paths(fit.__code__, scorer.__code__, getattr_static(item, 'get_metadata_routing').__code__))


def _stock_logistic_cv_scorer(value, inputs):
    # get_scorer returns a copy. Inspect its actual metric, response and
    # keyword storage, including a scorer passed directly to the estimator.
    module = modules.get('sklearn.metrics._scorer')
    if module is None:
        return False
    if value is None or type(value) is str:
        registry = vars(module).get('_SCORERS')
        name = 'accuracy' if value in (None, 'warn') else value
        value = dict.get(registry, name) if type(registry) is dict else None
    if (type(value) is not vars(module).get('_Scorer')
            or set(vars(value)) != {'_score_func', '_kwargs', '_response_method', '_sign'}):
        return False
    state = vars(value)
    metric = state['_score_func']
    public = modules.get('sklearn.metrics')
    if (type(metric) is not FunctionType or public is None or vars(public).get(metric.__name__) is not metric
            or not _native_step_method(value, '__call__', '_BaseScorer', module, fit_target=True)
            or not _native_step_method(value, '_score', '_Scorer', module)):
        return False
    methods = state['_response_method']
    inputs.update((id(value), id(methods)))
    if type(methods) is str:
        methods = (methods,)
    return (type(methods) in (tuple, list) and bool(methods) and all(type(name) is str
            and name in ('predict', 'predict_proba', 'decision_function') for name in methods)
            and type(state['_sign']) is int and _fixed_benchmark_data(state['_kwargs'], inputs))


def _native_child_fit_params(estimator, caller):
    """Read the selected native step's kwargs without routing or indexing twice."""
    if caller is None:
        return _MISSING
    state = caller.f_locals
    code, namespace = _fit_frame(caller)
    validation = modules['sklearn.model_selection._validation']
    pipeline = modules[Pipeline.__module__]
    fold = vars(validation).get('_fit_and_score')
    if type(fold) is FunctionType and code is fold.__code__ and state.get('estimator') is estimator:
        return state.get('fit_params', _MISSING)
    if namespace is not vars(pipeline):
        return _MISSING
    name = code.co_qualname
    if name in ('Pipeline.fit', 'Pipeline.fit_transform'):
        parent = state.get('self')
        if type(parent) is not Pipeline or not _native_step_method(parent, '_get_metadata_for_step', 'Pipeline', pipeline):
            return _MISSING
        steps = vars(parent).get('steps')
        routed = state.get('routed_params')
        if type(steps) not in (list, tuple) or not steps or type(routed) not in (dict, Bunch):
            return _MISSING
        last = steps[-1]
        if (type(last) not in (tuple, list) or len(last) != 2 or last[1] is not estimator
                or type(last[0]) is not str or not all(type(key) is str for key in routed)):
            return _MISSING
        step = dict.get(routed, last[0])
        transform = getattr_static(parent, 'transform_input', _MISSING) if len(steps) > 1 else None
    elif name == '_fit_transform_one_with_callbacks' and state.get('transformer') is estimator:
        step = state.get('params')
        transform = None  # The parent already transformed this mapping.
    else:
        return _MISSING
    if type(step) not in (dict, Bunch) or not all(type(key) is str for key in step):
        return _MISSING
    method = 'fit'
    if name != 'Pipeline.fit':
        if _native_step_method(estimator, 'fit_transform', 'TransformerMixin', modules['sklearn.base']):
            method = 'fit_transform'
        elif (getattr_static(estimator, 'fit_transform', _MISSING) is not _MISSING
              or getattr_static(type(estimator), '__getattr__', _MISSING) is not _MISSING):
            return _MISSING
    params = dict.get(step, method)
    if type(params) is not dict or not all(type(key) is str for key in params):
        return _MISSING
    if transform is not None and (type(transform) not in (tuple, list)
                                  or not all(type(key) is str and key not in params for key in transform)):
        return _MISSING
    return params


def _weight_stops_at_search(estimator, callback, auto, depth):
    # Even a search with no weight of its own can propagate a registration to
    # a custom estimator that supplies weights independently.
    classes = type.__dict__['__mro__'].__get__(type(callback))
    if not _native_search_type(estimator) or not any(base is auto for base in classes):
        return True
    maximum = getattr_static(callback, 'max_propagation_depth', _MISSING)
    if (getattr_static(type(callback), '__getattribute__') is object.__getattribute__
            and type(maximum) is int and type(depth) is int and maximum <= depth + 1):
        return True
    child = _stored_field(estimator, 'estimator')
    kind = type(child)
    if type(kind) not in (type, ABCMeta):
        return False
    module = modules.get(kind.__module__)
    return (module is not None and kind.__module__.startswith('sklearn.') and vars(module).get(kind.__name__) is kind
            and getattr_static(child, 'set_callbacks', _MISSING) is _MISSING
            and getattr_static(kind, '__getattr__', _MISSING) is _MISSING
            and getattr_static(kind, '__getattribute__') is object.__getattribute__
            and getattr_static(child, '__sklearn_clone__', None) is BaseEstimator.__sklearn_clone__)


def _weight_observation_logs(callbacks):
    # A proof about future candidate fits also needs their configuration to
    # stay fixed. Admit no-op hooks and ordinary task-field recording into
    # a separate Python list. Other hooks keep the existing vote check.
    logs = set()
    for callback in callbacks:
        if (getattr_static(type(callback), '__getattribute__') is not object.__getattribute__
                or type(getattr_static(callback, 'max_propagation_depth', None)) not in (int, type(None))):
            return None
        for name in ('setup', 'teardown', 'on_fit_task_begin', 'on_fit_task_end'):
            hook = _stored_callback_hook(callback, name)
            if type(hook) is not MethodType or type(hook.__func__) is not FunctionType:
                return None
            fn = hook.__func__
            code = fn.__code__
            if code.co_exceptiontable or code.co_argcount < 3:
                return None
            ops = [op for op in _scoring_grid_instructions(code) if op.opname not in
                   ('RESUME', 'COPY_FREE_VARS', 'PUSH_NULL', 'PRECALL', 'NOP')]
            if ops and ops[-1].opname == 'RETURN_CONST' and type(ops[-1].argval) in (type(None), bool):
                ops.pop()
            elif (len(ops) >= 2 and ops[-1].opname == 'RETURN_VALUE' and ops[-2].opname == 'LOAD_CONST'
                  and type(ops[-2].argval) in (type(None), bool)):
                del ops[-2:]
            else:
                return None
            bindings = dict(_stored_function_bindings(fn))
            while ops:
                if len(ops) < 6:
                    return None
                if ops[0].opname == 'LOAD_GLOBAL':
                    receiver = fn.__globals__.get(ops[0].argval)
                elif ops[0].opname == 'LOAD_DEREF':
                    receiver = bindings.get(ops[0].argval)
                elif (len(ops) >= 7 and ops[0].opname in ('LOAD_FAST', 'LOAD_FAST_BORROW')
                      and ops[0].argval == code.co_varnames[0] and ops[1].opname == 'LOAD_ATTR'):
                    receiver = _stored_field(callback, ops[1].argval)
                    del ops[0]
                else:
                    return None
                if (type(receiver) is not list or ops[1].opname not in ('LOAD_ATTR', 'LOAD_METHOD')
                        or ops[1].argval != 'append' or ops[2].opname not in ('LOAD_FAST', 'LOAD_FAST_BORROW')
                        or ops[2].argval != code.co_varnames[2] or ops[3].opname != 'LOAD_ATTR'
                        or ops[3].argval not in ('task_name', 'task_id', 'estimator_name')
                        or ops[4].opname != 'CALL' or ops[4].arg != 1 or ops[5].opname != 'POP_TOP'):
                    return None
                logs.add(id(receiver))
                del ops[:6]
    return logs


def _weight_grid_rows(specification, field, inputs):
    """Read standard finite parameter grids without invoking application hooks."""
    inputs.add(id(specification))
    grids = specification if type(specification) in (tuple, list) else (specification,)
    rows = []
    for grid in grids:
        if not _ordinary_grid_mapping(grid):
            return None
        inputs.add(id(grid))
        row = {}
        for key, container in _grid_items(grid, field):
            if not _copyable_grid_key(key) or (type(key) not in (str, np.str_) and any(
                    getattr_static(type(key), comparison) is not getattr_static(str, comparison)
                    for comparison in ('__lt__', '__gt__'))):
                return None
            choices = _native_grid_choices(container)
            if choices is _MISSING:
                return None
            inputs.update((id(container), id(choices)))
            if type(choices) in (range, bytes, bytearray, array):
                # Each built-in packed sequence contains one scalar type.
                # Weight production depends only on None versus a value here.
                # In particular, never enumerate a large randomized range.
                choices = tuple(choices[:1])
            elif type(choices) is np.ndarray and choices.dtype.hasobject:
                dtype = choices.dtype
                if dtype.metadata is not None:
                    return None
                if dtype.kind != 'O':
                    # StringDType stores ordinary strings and at most one
                    # Python missing-value sentinel, even when no entry is missing.
                    kind = type(dtype)
                    slot = getattr_static(kind, 'na_object', None)
                    dtypes = modules.get('numpy.dtypes')
                    if (dtypes is None or kind is not vars(dtypes).get('StringDType') or type(slot) is not MemberDescriptorType
                            or slot.__objclass__ is not kind or not _default_copy_dispatch(kind)):
                        return None
                    for sentinel in _stored_dtype_objects(dtype):
                        if (id(type(sentinel)) not in _BENCHMARK_SCALARS and type(sentinel) is not np.str_
                                and type(sentinel) is not np.bytes_
                                or not _fixed_benchmark_data(sentinel, inputs)):
                            return None
                if not _passive_grid_copy(choices):
                    return None
                choices = tuple(choices)
            elif type(choices) is deque:
                choices = tuple(choices)
            # Inspect the original choices for hooks and configuration aliases.
            # Use a fresh visited set: the same value can occur in another row.
            reached = set()
            if not _fixed_benchmark_data(choices, reached):
                return None
            inputs.update(reached)
            row[_step_name(key)] = choices
        rows.append(row)
    return rows


def _weight_free_fit(item, layers, inputs, ancestors=(), fit_fields=()):
    """Check all effective native candidate configurations, including refit."""
    if (id(item) in ancestors or _stock_class(type(item)) is not type(item) or not _native_nested_estimator(item)
            or ancestors and _has_model_callbacks(item)
            or any(type(name) is not str or getattr_static(type(item), name, _MISSING) is not _MISSING
                   for name in tuple(vars(item)))):
        return False
    path = (*ancestors, id(item))
    search = _native_search_type(item)
    quiet_cv = _logistic_cv_without_fit_callbacks(item)
    field = _search_grid_field(item) if search else None
    if search and field is None:
        return False
    for layer in layers:
        if any(type(key) is not str for key in layer):
            return False
    for name in _parameters(type(item), item):
        choices, _ = _field_choices(item, name, layers)
        if search and name in ('estimator', field) or type(item) is Pipeline and name == 'steps':
            continue
        for value in choices:
            if search and name == 'refit' and callable(value):
                if _refit_may_use_rows(value, item):
                    return False
            elif quiet_cv and name == 'scoring':
                if not _stock_logistic_cv_scorer(value, inputs):
                    return False
            elif quiet_cv and name == 'class_weight' and type(value) is dict:
                inputs.add(id(value))
                if not all(id(type(key)) in _BENCHMARK_SCALARS and id(type(weight)) in _BENCHMARK_SCALARS
                           for key, weight in value.items()):
                    return False
            elif not _fixed_benchmark_data(value, inputs):
                return False
            if (name == 'class_weight' and value is not None and not quiet_cv or name == 'memory' and value is not None
                    or quiet_cv and name == 'cv' and type(value) not in (int, type(None), KFold, StratifiedKFold)):
                return False
    if search:
        if not _native_weight_receiver(item) or 'sample_weight' in fit_fields:
            return False
        models, start = _field_choices(item, 'estimator', layers)
        configured = _descendant_layers('estimator', layers[start:])
        for spec in _field_choices(item, field, layers)[0]:
            rows = _weight_grid_rows(spec, field, inputs)
            if rows is None:
                return False
            for row in rows:
                if not all(_weight_free_fit(model, (*configured, row), inputs, path, fit_fields) for model in models):
                    return False
        return True
    if type(item) is Pipeline:
        if not _native_step_method(item, 'fit', 'Pipeline', modules[Pipeline.__module__]):
            return False
        names = set()
        for steps in _field_choices(item, 'steps', layers)[0]:
            if type(steps) not in (tuple, list):
                return False
            inputs.add(id(steps))
            if any(type(step) not in (tuple, list) or len(step) != 2 or type(step[0]) is not str for step in steps):
                return False
            inputs.update(id(step) for step in steps)
            names.update(step[0] for step in steps)
        if fit_fields:
            if not _native_step_method(item, '_check_method_params', 'Pipeline', modules[Pipeline.__module__]):
                return False
            by_step = {}
            for key in fit_fields:
                name, split, subkey = key.partition('__')
                if not split or name not in names:
                    return False
                by_step.setdefault(name, []).append(subkey)
            return all(_weight_free_fit(child, options, inputs, path, by_step.get(name, ())) for name in names
                       for child, options, _ in _bound_named_children(item, 'steps', layers, selected=name))
        return all(_weight_free_fit(child, options, inputs, path)
                   for child, options, _ in _bound_named_children(item, 'steps', layers))
    if fit_fields:
        return quiet_cv and all(name == 'sample_weight' for name in fit_fields)
    return (quiet_cv or _native_weight_receiver(item) or getattr_static(item, 'set_callbacks', _MISSING) is _MISSING
            and getattr_static(type(item), '__getattr__', _MISSING) is _MISSING)


def _weight_free_search(search, params, callbacks):
    # The search forwards a step-prefixed weight to its estimator even when
    # the search itself receives no weight. Groups go only to its splitter.
    logs = _weight_observation_logs(callbacks)
    if logs is None:
        return False
    inputs = set()
    fields = tuple(key for key, value in params.items() if key != 'groups' and value is not None)
    return (_fixed_benchmark_data(params, inputs)
            and _weight_free_fit(search, (), inputs, fit_fields=fields) and logs.isdisjoint(inputs))


class _FoldContext:
    def __init__(self, context, registry, transfers, checks):
        self.context = context
        self.registry = registry
        self.transfers = transfers
        self.checks = checks
        self.check = checks.check
        self.check_failure = checks.check_failure
        self.prepared_pipeline = None
        self.opaque_child = None
        self.cache_step = None

    def __getattr__(self, name):
        return getattr(self.context, name)

    def __repr__(self):
        # Joblib's verbose call display includes even its ignored arguments.
        return repr(self.context)

    def _wrap_context(self, native):
        return _FoldContext(native, self.registry, self.transfers, self.checks)

    def subcontext(self, *args, **kwargs):
        native = self.context.subcontext(*args, **kwargs)
        if self.cache_step is not None and not self.cache_step(_getframe(1), native):
            return native
        return self._wrap_context(native)

    @contextmanager
    def _native_propagation(self, estimator):
        context = self.context
        callbacks = vars(context).get('_callbacks')
        module = modules['sklearn.callback._callback_context']
        routed = 'AutoPropagatedCallbackMixin' in vars(module)
        structural_lookup = not routed and version_info < (3, 12)
        if type(callbacks) is list and not callbacks:
            # Python 3.11 only probes entries in the child's actual registry.
            # A passive absent or empty list leaves no property to examine.
            if structural_lookup and getattr_static(type(estimator), '__getattribute__') is object.__getattribute__:
                stored = _stored_field(estimator, '_skl_callbacks', _MISSING)
                structural_lookup = not (type(stored) in (tuple, list) and not stored or
                                         stored is _MISSING and getattr_static(type(estimator), '__getattr__', _MISSING) is _MISSING)
            if not structural_lookup:
                with context.propagate_callback_context(estimator):
                    yield
                return
        method = getattr_static(type(context), 'propagate_callback_context', None)
        if (type(context) is not vars(module).get('CallbackContext')
                or getattr_static(context, 'propagate_callback_context', None) is not method
                or _callback_event_fields(type(context), threaded=True) != ('_skl_callbacks', '_parent_callback_ctx')):
            self.check(_reject_fold, ValueError(_UNKNOWN_CALLBACK_DISPATCH))
        native = method.__closure__[0].cell_contents
        if (native.__globals__ is not vars(module)
                or native.__code__.co_qualname != 'CallbackContext.propagate_callback_context'
                or native.__globals__.get('isinstance', native.__builtins__.get('isinstance')) is not isinstance):
            self.check(_reject_fold, ValueError(_UNKNOWN_CALLBACK_DISPATCH))

        def probe(callback, protocol):
            if structural_lookup:
                # Python 3.11's structural check can itself read the depth
                # on a model registration before sklearn validates that list.
                self.check(_check_callback_extension, callback, 'max_propagation_depth')
            return isinstance(callback, protocol)

        def depth(callback, compare=False):
            self.check(_check_callback_extension, callback, 'max_propagation_depth')
            value = callback.max_propagation_depth
            if compare and id(type(value)) not in _BENCHMARK_SCALARS:
                self.check(_check_depth_comparison, value)
            return value

        namespace = _ForwardGlobals(native.__globals__, _dwd_probe=probe, _dwd_depth=depth,
                                    _dwd_warn=_native_warning_site(native), __builtins__=native.__builtins__)
        code = _callback_references(routed, checked_depth=True)[-1]
        checked = contextmanager(FunctionType(code, namespace, native.__name__))
        previous = _stored_field(estimator, '_parent_callback_ctx', _MISSING)
        with ExitStack() as cleanup:
            try:
                cleanup.enter_context(checked(context, estimator))
            except Exception:
                try:
                    self.check_failure()
                except Exception:
                    # sklearn attaches the parent before selecting the depths
                    # and enters its cleanup scope after selection finishes.
                    if _stored_field(estimator, '_parent_callback_ctx', _MISSING) is context:
                        if previous is _MISSING:
                            del estimator._parent_callback_ctx
                        else:
                            estimator._parent_callback_ctx = previous
                    raise
                raise
            yield

    def _get_manual_routing_params(self, metadata, hook_name):
        # Only the native manual-routing branch reaches this method. Its
        # original test for a supplied weight precedes enumerate(), where
        # we check each registration immediately before its real vote.
        ctx = self.context
        native = getattr_static(type(ctx), '_get_manual_routing_params', None)
        module = modules['sklearn.callback._callback_context']
        if (getattr_static(ctx, '_get_manual_routing_params', None) is not native
                or type(native) is not FunctionType or native.__globals__ is not vars(module)
                or native.__code__.co_qualname != 'CallbackContext._get_manual_routing_params'
                or native.__code__.co_names != ('enumerate', '_callbacks', '_accept_sample_weight')
                or native.__globals__.get('enumerate', native.__builtins__.get('enumerate')) is not enumerate):
            self.check(_reject_fold, ValueError(_UNKNOWN_CALLBACK_DISPATCH))

        def checked_registrations(callbacks):
            for index, callback in enumerate(callbacks):
                self.check(_check_callback_extension, callback, '_accept_sample_weight', hook_name)
                yield index, callback

        namespace = _ForwardGlobals(native.__globals__, enumerate=checked_registrations, __builtins__=native.__builtins__)
        return FunctionType(native.__code__, namespace, native.__name__)(ctx, metadata, hook_name)

    def call_on_fit_task_begin(self, **kwargs):
        type(self.context).call_on_fit_task_begin(self, **kwargs)
        if self.opaque_child is not None:
            self._check_child_extensions(*self.opaque_child)
        return self.context

    def call_on_fit_task_end(self, **kwargs):
        return type(self.context).call_on_fit_task_end(self, **kwargs)

    def _check_child_extensions(self, estimator, caller=None):
        # A descendant that creates its own context can ask its registrations
        # about weights before the first task hook, and about propagation when
        # entering a deeper fit. Inspect the registrations it actually holds.
        stored = _stored_field(estimator, '_skl_callbacks', _MISSING)
        # A delegated registration can live on a wrapped estimator. In that
        # case native propagation supplies the selected callbacks by identity.
        if stored is _MISSING:
            stored = vars(self.context).get('_propagated_callbacks')
        callbacks = _callback_registrations(stored)
        if not len(callbacks):
            return
        module = modules['sklearn.callback._callback_context']
        auto = vars(module).get('AutoPropagatedCallbackMixin')
        if auto is not None and _logistic_cv_without_fit_callbacks(estimator):
            params = _native_child_fit_params(estimator, caller)
            if type(params) is dict and _fixed_benchmark_data(params, set()) and _weight_free_fit(
                    estimator, (), set(), fit_fields=tuple(params)):
                return
        receiver = auto is not None and _native_weight_receiver(estimator)
        routing = _response_routing() if auto is not None else None
        manual = auto is not None and (not receiver and type(estimator) is not Pipeline or routing is not True)
        params = _native_child_fit_params(estimator, caller) if manual and receiver else _MISSING
        # LogisticRegression constructs sample weights even when only class weights were supplied.
        unweighted = (type(params) is dict and all(type(key) is str for key in params)
                      and params.get('sample_weight') is None and getattr_static(estimator, 'class_weight', None) is None)
        custom = (type(estimator) is not Pipeline and not _native_search_type(estimator)
                  and not (receiver and (unweighted or routing is True)))
        depth = vars(self.context).get('_propagation_depth')
        names = ('max_propagation_depth', '_accept_sample_weight') if manual else ('max_propagation_depth',)
        replaceable = custom or any(_callback_can_replace_extension(callback, names) for callback in callbacks)
        deeper_weights_absent = None
        for callback in callbacks:
            if replaceable:
                self.check(_opaque_callback_inputs, callback, (), (callback,))
            if auto is None or any(base is auto for base in type.__dict__['__mro__'].__get__(type(callback))):
                self.check(_check_callback_extension, callback, 'max_propagation_depth')
            needs_vote = manual and not (unweighted and _weight_stops_at_search(estimator, callback, auto, depth))
            if needs_vote and unweighted and _native_search_type(estimator) and not replaceable:
                if deeper_weights_absent is None:
                    deeper_weights_absent = _weight_free_search(estimator, params, callbacks)
                needs_vote = not deeper_weights_absent
            if needs_vote:
                for hook in ('on_fit_task_begin', 'on_fit_task_end'):
                    self.check(_check_callback_extension, callback, '_accept_sample_weight', hook)

    def propagate_callback_context(self, estimator):
        return self._dispatch_propagation(estimator, _getframe(1))

    @contextmanager
    def _dispatch_propagation(self, estimator, caller):
        token = _PIPELINE_FIT.set(None)
        try:
            with self._propagate(estimator, caller):
                yield
        finally:
            _PIPELINE_FIT.reset(token)

    @contextmanager
    def _propagate(self, estimator, caller):
        if _plain_pipeline(estimator, self.context):
            with self._native_propagation(estimator):
                yield
            return
        # Select the context only at a verified native call. Until then the
        # estimator and its methods remain available to application callbacks.
        local_site = (type(caller.f_globals) is _ForwardGlobals
                      and vars(caller.f_globals).get('executing') is caller.f_code)
        methods = _known_initializer(estimator, self.context) if local_site and type(estimator) is Pipeline else None
        if methods is not None:
            initializer, inner, fit, fit_transform = methods
            locked = set()

            def cache_step(frame, native):
                # The stock loop binds its actual memory, cached callable and
                # current transformer before constructing the step subcontext.
                # Re-read those live values after earlier callbacks or steps.
                locals_ = frame.f_locals
                code, _ = _fit_frame(frame)
                current = code is inner and locals_.get('self') is estimator
                transformer = locals_.get('transformer') if current else None
                mode = 'disabled' if current or (locals_.get('self') is estimator
                                                  and (code is fit or code is fit_transform)) else 'opaque'
                if transformer is not None and not (type(transformer) is str and transformer == 'passthrough'):
                    mode = _pipeline_cache_mode(locals_.get('memory'), locals_.get('fit_transform_one_cached'))
                objects = {}
                if mode != 'disabled':
                    # Joblib hashes and clones before the transformer's own
                    # propagation scope. Its key excludes the caller; a
                    # custom cache can inspect the entire private Pipeline.
                    objects = _fold_objects(transformer, self.transfers)
                    if mode == 'opaque':
                        objects.update(_fold_objects(estimator, self.transfers))
                if locked != objects.keys():
                    cache_locks.close()
                    locked.clear()
                    for lock in self.registry.locks_for(objects):
                        cache_locks.enter_context(lock)
                    locked.update(objects)
                if mode != 'opaque':
                    return True
                if transformer is not None:
                    self._check_child_extensions(transformer)
                callbacks = _callback_registrations(vars(native).get('_callbacks'))
                if len(callbacks):
                    for callback in callbacks:
                        self.check(_opaque_callback_inputs, callback, (), (callback, estimator, native))
                    if isinstance(self, _RegisteredFoldContext) and self.fit_params is not _MISSING:
                        self.check(_check_propagated_fit_metadata, callbacks, self.fit_params)
                return False

            def initialize(method, *args, **kwargs):
                native = method(*args, **kwargs)
                wrapped = self._wrap_context(native)
                wrapped.cache_step = cache_step
                return wrapped

            def fallback():
                if self.opaque_child is None:
                    self.opaque_child = (estimator, caller)
                    for lock in self.registry.locks_for(_fold_objects(estimator, self.transfers)):
                        cache_locks.enter_context(lock)
                    self._check_child_extensions(estimator, caller)
                    callbacks = vars(self.context).get('_propagated_callbacks')
                    if callbacks:
                        for callback in callbacks:
                            self.check(_opaque_callback_inputs, callback, (), (callback, estimator, self.context))
                        if isinstance(self, _RegisteredFoldContext) and self.fit_params is not _MISSING:
                            self.check(_check_propagated_fit_metadata, callbacks, self.fit_params)

            with ExitStack() as cache_locks, self._native_propagation(estimator):
                self.prepared_pipeline = (estimator, initializer, getattr_static(estimator, 'fit'),
                                          getattr_static(estimator, 'fit_transform'), getattr_static(estimator, '_fit'))
                token = _PIPELINE_FIT.set((estimator, initialize, fallback))
                try:
                    yield
                finally:
                    _PIPELINE_FIT.reset(token)
                    self.prepared_pipeline = None
                    self.opaque_child = None
            return
        # The cache implementation can observe the complete callback_ctx supplied
        # to its cached callable. Keep its original objects and guard that native
        # fit scope, including for unrecognized initializers and stock delegates.
        with ExitStack() as stack:
            for lock in self.registry.locks_for(_fold_objects(estimator, self.transfers)):
                stack.enter_context(lock)
            with self._native_propagation(estimator):
                self.opaque_child = (estimator, caller)
                try:
                    self._check_child_extensions(estimator, caller)
                    yield
                finally:
                    self.opaque_child = None


class _CheckedTaskHook:
    def __init__(self, hook, fold):
        self.hook = hook
        self.fold = fold

    def __call__(self, estimator, context, **supplied):
        self.fold.check(_check_task_hook, self.hook, (), estimator, context, supplied)
        return self.hook(estimator, context, **supplied)


@lru_cache(maxsize=4)
def _native_hook_delivery(code):
    # Qualify the native key selection and final expanded-keyword call on
    # the running interpreter. The two supported dispatchers use different
    # hook lookups, with different observable keys and call counts.
    operands = []
    for op in _scoring_grid_instructions(code):
        if op.opname in ('LOAD_GLOBAL', 'LOAD_FAST', 'LOAD_FAST_BORROW', 'STORE_FAST'):
            operands.append(op.argval)
        elif op.opname == 'CALL_FUNCTION_EX' or op.opname == 'LOAD_CONST' and op.argval == '__func__':
            operands.append(op.opname if op.opname == 'CALL_FUNCTION_EX' else op.argval)
    if operands.count('CALL_FUNCTION_EX') != 1 or operands.count('_cached_signature') != 1:
        return False
    lookup = ['getattr', 'callback', 'hook_name']
    if 'CALLBACK_NOT_ROUTED_PARAMS' in code.co_names:
        key = lookup + ['hook', '_cached_signature', 'getattr', 'hook', '__func__', 'hook', 'signature']
        call = ['bool', 'hook']
    elif 'VALID_HOOK_PARAMS_OUT' in code.co_names:
        key = ['_cached_signature', *lookup, 'signature']
        call = ['bool', *lookup]
    else:
        return False
    call += ['estimator', 'self', 'args_to_pass', 'CALL_FUNCTION_EX']
    end = operands.index('CALL_FUNCTION_EX') + 1
    return operands[end - len(call):end] == call and any(
        operands[i:i + len(key)] == key for i in range(len(operands) - len(key) + 1))


class _RegisteredFoldContext(_FoldContext):
    """Inspect each native delivery after routing, cache lookup and lazy evaluation."""

    def __init__(self, context, registry, transfers, checks, *, fit_params=_MISSING):
        super().__init__(context, registry, transfers, checks)
        self.outer_fold = fit_params is _MISSING
        self.fit_params = fit_params
        native = getattr_static(type(context), '_call_hooks', None)
        module = modules.get('sklearn.callback._callback_context')
        if (not registry.callbacks or type(native) is not FunctionType or module is None
                or native.__globals__ is not vars(module) or native.__code__.co_qualname != 'CallbackContext._call_hooks'
                or not _native_hook_delivery(native.__code__)
                or native.__globals__.get('getattr', native.__builtins__.get('getattr')) is not getattr
                or any(name in vars(context) for name in ('call_on_fit_task_begin', 'call_on_fit_task_end', '_call_hooks'))):
            raise ValueError(_UNKNOWN_CALLBACK_DISPATCH)
        self.dispatch = native

    def _wrap_context(self, native):
        if 'CALLBACK_NOT_ROUTED_PARAMS' in self.dispatch.__code__.co_names:
            return _RegisteredFoldContext(native, self.registry, self.transfers, self.checks, fit_params=self.fit_params)
        return super()._wrap_context(native)

    def _checks_child_delivery(self):
        if self.prepared_pipeline is None:
            return False
        child, initialize, fit, fit_transform, inner = self.prepared_pipeline
        return (self.opaque_child is None and type(child) is Pipeline and getattr_static(child, '_init_callback_context') is initialize
                and getattr_static(child, 'fit') is fit and getattr_static(child, 'fit_transform') is fit_transform
                and getattr_static(child, '_fit') is inner)

    @contextmanager
    def _propagate(self, estimator, caller):
        if self.outer_fold:
            self.checks.model = estimator
        # Protocol checks and custom lookup can execute application code
        # during native propagation, before the dispatcher selects a hook.
        for callback in _callback_registrations(vars(self.context).get('_callbacks')):
            if any(_stored_callback_hook(callback, name) is _MISSING
                   for name in ('on_fit_task_begin', 'on_fit_task_end')):
                self.check(_opaque_callback_inputs, callback, (), (callback, estimator, self.context))
        with super()._propagate(estimator, caller):
            yield

    def call_on_fit_task_begin(self, **kwargs):
        self.check_failure()
        propagated = vars(self.context).get('_propagated_callbacks')
        routed = 'CALLBACK_NOT_ROUTED_PARAMS' in self.dispatch.__code__.co_names
        if self.outer_fold and routed:
            self.fit_params = _getframe(1).f_locals['fit_params']
        checked_child = propagated and routed and self._checks_child_delivery()
        if propagated and routed and not checked_child:
            fit_params = self.fit_params
            if self.opaque_child is not None:
                child, caller = self.opaque_child
                # The cached native transformer helper already holds its own
                # routed mapping. A terminal step's weights cannot arrive here.
                pipeline = modules[Pipeline.__module__]
                code, namespace = _fit_frame(caller)
                if (namespace is vars(pipeline) and code.co_qualname == '_fit_transform_one_with_callbacks'):
                    selected = _native_child_fit_params(child, caller)
                    if selected is not _MISSING:
                        fit_params = selected
            self.check(_check_propagated_fit_metadata, propagated, fit_params)
        type(self.context).call_on_fit_task_begin(self, **kwargs)
        if self.opaque_child is not None:
            self._check_child_extensions(*self.opaque_child)
        if checked_child and not self._checks_child_delivery():
            # Another callback changed the private Pipeline before its fit.
            child = self.prepared_pipeline[0]
            self._check_child_extensions(child)
            for callback in propagated:
                self.check(_opaque_callback_inputs, callback, (), (callback, child, self.context, kwargs))
            self.check(_check_propagated_fit_metadata, propagated, self.fit_params)
        return self.context

    def call_on_fit_task_end(self, **kwargs):
        self.check_failure()
        return type(self.context).call_on_fit_task_end(self, **kwargs)

    def _call_hooks(self, estimator, hook_name, **kwargs):
        native = self.dispatch
        original = native.__globals__
        propagated = vars(self.context).get('_propagated_callbacks')
        if (propagated and hook_name == 'on_fit_task_begin'
                and not ('CALLBACK_NOT_ROUTED_PARAMS' in native.__code__.co_names and self._checks_child_delivery())):
            # The child estimator runs these registrations in its own context.
            # Read the registrations sklearn actually propagated without
            # repeating an application equality or propagation-depth check.
            selected = {id(callback) for callback in propagated}
            for i, callback in enumerate(_callback_registrations(vars(self.context).get('_callbacks'))):
                if id(callback) in selected:
                    supplied = {key: kwargs.get(key) for key in ('X', 'y')}
                    if 'CALLBACK_NOT_ROUTED_PARAMS' in native.__code__.co_names:
                        routed = kwargs['metadata'].get(f'callback_{i}', {}).get(hook_name, {})
                        supplied.update(routed)
                    else:
                        supplied['metadata'] = kwargs.get('metadata')
                    self.check(_check_callback_inputs, (callback,), (), caller=self.checks.model, context=self.context,
                               supplied=supplied, propagated=True)

        def lookup(obj, name, *default):
            if type(obj) is _CheckedTaskHook and name == '__func__':
                # Newer sklearn caches the underlying function, falling
                # back to the original callable for an unbound hook.
                if type(obj.hook) is not MethodType and type(obj.hook) is not FunctionType:
                    self.check(_check_hook_metadata, obj.hook, selecting=True)
                return getattr(obj.hook, name, obj.hook)
            if name == hook_name and not default:
                if _stored_callback_hook(obj, name) is _MISSING:
                    self.check(_check_callback_getter, obj, getattr_static(obj, name, _MISSING))
                    self.check(_opaque_callback_inputs, obj, (), (obj, estimator, self.context, kwargs))
                return _CheckedTaskHook(getattr(obj, name), self)
            return getattr(obj, name, *default)

        def cached_signature(hook):
            # Earlier sklearn caches the first bound lookup and calls a
            # second lookup. Delegate both operations at their native sites.
            key = hook.hook if type(hook) is _CheckedTaskHook else hook
            self.check(_check_hook_metadata, key)
            return original['_cached_signature'](key)

        namespace = _ForwardGlobals(original, getattr=lookup, _cached_signature=cached_signature,
                                    __builtins__=native.__builtins__)
        dispatch = FunctionType(native.__code__, namespace, native.__name__, native.__defaults__, native.__closure__)
        return dispatch(self.context, estimator, hook_name, **kwargs)


class _ForwardGlobals(dict):
    def __init__(self, original, **overrides):
        super().__init__(overrides)
        self.original = original

    def __missing__(self, key):
        return self.original[key]


@lru_cache(maxsize=4)
def _parameter_clone_call(code):
    operations = list(get_instructions(code))
    calls = [i for i, op in enumerate(operations) if op.opname == 'LOAD_GLOBAL' and op.argval == 'clone']
    if len(calls) != 1:
        return False
    i = calls[0]
    before, after = operations[max(0, i - 6):i], operations[i + 1:i + 12]
    return (any(op.argval == 'set_params' for op in before)
            and len(after) >= 2 and after[0].argval == 'parameters' and after[1].argval is False
            and any(op.opname == 'DICT_MERGE' for op in after)
            and any(op.opname == 'CALL_FUNCTION_EX' for op in after))


def _setter_keywords(**parameters):
    return parameters


def _observe_fold_parameters(fn, fold, estimator, parameters, observe_clone, owned, transfers, observer, responses,
                             benchmarks, stack, metadata=None):
    if observe_clone and not _parameter_clone_call(fold.__code__):
        raise ValueError(_UNKNOWN_CLONE)
    if '_safe_split' not in fold.__code__.co_names:
        raise ValueError('Cannot verify the configured frozen estimator before threaded fitting. Use n_jobs=1.')
    native_globals = fold.__globals__

    def observe(value, *args, **kwargs):
        if value is not parameters or args or len(kwargs) != 1 or kwargs.get('safe') is not False:
            raise ValueError(_UNKNOWN_CLONE)
        native = native_globals['clone']
        if _native_parameter_clone() and type(value) is dict:
            cloned = _clone_with_evidence(native, value, owned, transfers, safe=False)
        else:
            cloned = native(value, safe=False)
        if type(cloned) is not dict:
            # Bind the copied mapping once, at the native keyword expansion.
            cloned = _setter_keywords(**cloned)
        for child in _setter_targets(estimator, cloned):
            if owned.get(id(child)) is not child:
                raise ValueError(_UNKNOWN_CLONE)
        return cloned

    def split(configured, *args, **kwargs):
        del namespace['_safe_split']
        token = _BENCHMARK_CHECKS.set(benchmarks)
        try:
            labeled = len(args) > 1 and args[1] is not None
            model_observer, calls = observer, responses
            passthrough = []
            routing = None
            fit_inputs = None
            if metadata is not None:
                # sklearn has already indexed and routed the metadata for this
                # fold. Inspect those actual objects, without invoking an
                # application's indexing method again.
                routing, array_target = metadata
                state = _getframe(1).f_locals
                if 'score_params_test' not in state or 'fit_params' not in state:
                    raise ValueError(_UNKNOWN_NESTED)
                if routing is True and state['fit_params']:
                    fit_inputs = state['fit_params']
                score_inputs = [state['score_params_test']]
                if state.get('return_train_score'):
                    score_inputs.append(state['score_params_train'])
                calls = set()
                model_observer = observer
                for inputs in score_inputs:
                    model_observer |= _scorer_observes_model(
                        state['scorer'], responses=calls, supplied=inputs, routing=routing,
                        positional=3 if labeled else 2, array_target=array_target, passthrough=passthrough)
            # Train and test metadata can bind different objects to the
            # same keyword. Inspect each call with its own set of bindings.
            for supplied in passthrough or (None,):
                _fold_objects(configured, transfers, check_writes=True, observer=model_observer, responses=tuple(calls),
                              labeled=labeled, supplied=supplied, routing=routing, fit_inputs=fit_inputs)
            benchmarks.check_candidate(configured)
        finally:
            _BENCHMARK_CHECKS.reset(token)
        benchmarks.qualify_predictions(configured)
        benchmarks.enter(stack)
        return native_globals['_safe_split'](configured, *args, **kwargs)

    namespace = _ForwardGlobals(native_globals, _safe_split=split, __builtins__=fold.__builtins__)
    if observe_clone:
        namespace['clone'] = observe
    checked = FunctionType(fold.__code__, namespace, fold.__name__, fold.__defaults__, fold.__closure__)
    checked.__kwdefaults__ = fold.__kwdefaults__
    # The delayed wrapper carries sklearn's caller configuration and warnings.
    configured = object.__new__(type(fn))
    vars(configured).update(vars(fn), function=checked)
    return configured


def _reject_fold(error):
    raise error


def _release_after_fold(function, transfers, *args, **kwargs):
    try:
        return function(*args, **kwargs)
    finally:
        transfers.clear()


def _run_benchmark_fold(function, stack, benchmarks, *args, **kwargs):
    with stack:
        if benchmarks is not None:
            benchmarks.enter(stack)
        return function(*args, **kwargs)


def _observed_setter_fold(native, checked, *args, **kwargs):
    # Ownership is evaluated during the native parameter clone, before
    # Pipeline.fit. An active worker debugger/profiler can observe this
    # evaluator returning even when the setter is refused before fitting.
    function = native if getprofile() is not None or gettrace() is not None else checked
    return function(*args, **kwargs)


class FrozenFoldLocks:
    def __init__(self, callbacks, evidence, search=None):
        self.callbacks = callbacks
        self.evidence = evidence
        self.search = search
        self.guard = Lock()
        self.shared = {}
        self.submitted = False

    def locks_for(self, objects):
        with self.guard:
            # Keep the objects alive for the evaluation. Acquiring all locks in
            # the same order also protects pipelines that use two shared steps.
            selected = []
            for key in sorted(objects):
                if key not in self.shared:
                    self.shared[key] = objects[key], RLock()
                selected.append(self.shared[key][1])
            return selected

    def protect(self, batch):
        validation = modules.get('sklearn.model_selection._validation')
        fold = getattr(validation, '_fit_and_score', None)
        if (type(fold) is not FunctionType or fold.__globals__ is not vars(validation)
                or fold.__code__.co_qualname != '_fit_and_score'):
            return
        wrapper = getattr(modules.get('sklearn.utils.parallel'), '_FuncWrapper', None)
        context = getattr(modules.get('sklearn.callback'), 'CallbackContext', None)
        first_batch = not self.submitted
        self.submitted = True
        for index, (fn, args, kw) in enumerate(batch.items):
            if (type(fn) is not wrapper or vars(fn).get('function') is not fold or type(args) is not tuple
                    or not args or type(kw) is not dict):
                continue
            transfers = {}
            benchmarks = _BenchmarkChecks()
            token = _BENCHMARK_CHECKS.set(benchmarks)
            stack = None
            initial_checks = benchmarks
            try:
                native_context = context is not None and type(kw.get('callback_ctx')) is context
                parameters = kw.get('parameters')
                owned, transfers = self.evidence.take(args[0]) if self.evidence is not None else ({}, {})
                observe = _check_parameters(args[0], parameters)
                responses = set()
                config = vars(fn).get('config')
                routing = dict.get(config, 'enable_metadata_routing') if type(config) is dict else None
                labeled = len(args) > 2 and args[2] is not None
                array_target = (labeled and type(args[2]) is np.ndarray and not args[2].dtype.hasobject
                                and all(type(kw.get(key)) is np.ndarray and kw[key].dtype.kind in 'ib'
                                        for key in ('train', 'test')))
                registered = _stored_field(kw['callback_ctx'], '_callbacks', None) if native_context else None
                has_callbacks = registered is not None and (type(registered) not in (tuple, list) or bool(registered))
                defer_metadata = bool(kw.get('score_params') or (routing is True and kw.get('fit_params')))
                observer = has_callbacks
                if not defer_metadata:
                    observer |= _scorer_observes_model(
                        kw.get('scorer'), responses=responses, supplied=kw.get('score_params'),
                        routing=routing, positional=3 if labeled else 2, array_target=array_target)
                benchmarks.check_exposures()
                if (not defer_metadata and not observer and not observe and not transfers and not benchmarks.wrappers and not benchmarks.numeric
                        and native_context
                        and _plain_pipeline(args[0], kw['callback_ctx'], parameters)):
                    continue
                if not observe and type(parameters) is dict and parameters:
                    observe = bool(transfers) or _needs_clone_evidence(parameters, transfers=True)
                if (not defer_metadata and not observe and not transfers and not observer
                        and not benchmarks.wrappers and not benchmarks.numeric
                        and not _uses_declared_fit_storage(args[0])
                        and not issubclass(type(args[0]), (FrozenEstimator, BaseSearchCV))
                        and _named_field(args[0]) is None and not _has_model_callbacks(args[0])
                        and next(_delegates(args[0]), None) is None
                        and next(_declared_fit_objects(args[0], searches_only=True), None) is None
                        and not (native_context and next(_declared_fit_objects(args[0]), None) is not None)
                        and (parameters is None or type(parameters) is dict and all(
                            type(value) in (bool, int, float, str, type(None)) for value in parameters.values()))):
                    continue
                if parameters is not None and _refit_may_use_rows(_stored_field(self.search, 'refit'), self.search):
                    _check_refit_arguments(parameters.items() if type(parameters) is dict else ((None, parameters),))
                if not defer_metadata and (parameters is None or (not observe and type(parameters) is dict and not parameters)):
                    _fold_objects(args[0], transfers, check_writes=True, observer=observer,
                                  responses=tuple(responses), labeled=labeled)
                    benchmarks.check_candidate(args[0])
                    benchmarks.qualify_predictions(args[0])
                else:
                    stack = ExitStack()
                    initial_checks = None
                    metadata = (routing, array_target) if defer_metadata else None
                    fn = _observe_fold_parameters(fn, fold, args[0], parameters, observe, owned, transfers,
                                                  observer, tuple(responses), benchmarks, stack, metadata)
                    batch.items[index] = fn, args, kw
                if has_callbacks or self.callbacks and native_context:
                    if stack is None:
                        stack = ExitStack()
                    checks = _FoldCallbackChecks(benchmarks, stack, args[0])
                    adapter = _RegisteredFoldContext if has_callbacks else _FoldContext
                    kw = dict(kw, callback_ctx=adapter(kw['callback_ctx'], self, transfers, checks))
                    native = vars(fn)['function']
                    local = _local_fit_function(native)
                    if local is not None:
                        if observe and not has_callbacks:
                            local = partial(_observed_setter_fold, native, local)
                        configured = object.__new__(type(fn))
                        vars(configured).update(vars(fn), function=local)
                        fn = configured
            except Exception as exc:
                transfers.clear()
                if first_batch:
                    raise
                # Later submissions may run on joblib's result callback thread.
                # Deliver a late diagnostic through the normal worker exception.
                batch.items[index] = _reject_fold, (exc,), {}
                continue
            finally:
                _BENCHMARK_CHECKS.reset(token)
            if transfers or observe:
                fn = partial(_release_after_fold, fn, transfers)
            if stack is not None or benchmarks.wrappers:
                fn = partial(_run_benchmark_fold, fn, stack if stack is not None else ExitStack(), initial_checks)
            batch.items[index] = fn, args, kw
