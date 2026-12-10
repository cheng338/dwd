"""Coordinate sklearn fits that write callback state onto the same frozen step."""
from abc import ABCMeta
from collections import UserList, deque
from contextlib import ExitStack, contextmanager
from dis import get_instructions
from functools import lru_cache
from inspect import getattr_static
from itertools import chain
from sys import modules
from threading import Lock, RLock
from types import FunctionType
from weakref import WeakValueDictionary

import numpy as np
from sklearn.base import BaseEstimator, MetaEstimatorMixin
from sklearn.frozen import FrozenEstimator
from sklearn.pipeline import Pipeline

from .model_selection import _MISSING, _map_mode_text

_MUTATION_ERROR = ('A threaded search cannot set estimator= on a shared FrozenEstimator across folds. '
                   'Use n_jobs=1, or replace the whole pipeline step with a FrozenEstimator for each candidate.')
_AMBIGUOUS_NAME = ('A threaded search cannot establish which frozen wrapper this application-defined name '
                   'selects. Use ordinary string names and parameter keys, replace the whole pipeline step '
                   'with a FrozenEstimator for each candidate, or use n_jobs=1.')
_UNKNOWN_CLONE = ('A threaded search cannot verify the selected parameter clone before setting a frozen wrapper. '
                  'Use n_jobs=1, or replace the whole pipeline step with a FrozenEstimator for each candidate.')


def _step_name(value):
    kind = type(value)
    if kind is str:
        return value
    if kind is np.str_:
        return str.__str__(value)
    if type(kind) not in (type, ABCMeta) or not issubclass(kind, str):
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
    if type(key) is str:
        return key.endswith('__estimator')
    kind = type(key)
    if (type(kind) in (type, ABCMeta) and issubclass(kind, str)
            and getattr_static(kind, '__getattribute__') is object.__getattribute__
            and getattr_static(kind, 'partition') is str.partition):
        return str.endswith(key, '__estimator')
    return True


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


def _steps(value, size=2):
    for entry in _stored_sequence(value):
        fields = _stored_sequence(entry)
        if len(fields) == size:
            yield fields[0], fields[1], type(value) in (list, tuple) and type(entry) in (list, tuple)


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
                          '_get_params', '_set_params', '_replace_estimator', '__sklearn_clone__')
            if all(getattr_static(kind, name, _MISSING) is getattr_static(base, name, _MISSING)
                   for name in operations):
                return base
            return None
    return None


def _parameters(kind):
    # Read the declared constructor slots of actual sklearn classes. Looking for
    # estimator-valued arguments also covers regressor, transformer and remainder.
    # Do not invoke get_params, properties, selectors, or application getters.
    stock = _stock_class(kind)
    if stock is None and (type(kind) not in (type, ABCMeta) or not issubclass(kind, BaseEstimator)
                          or getattr_static(kind, 'get_params', None) is not BaseEstimator.get_params
                          or getattr_static(kind, 'set_params', None) is not BaseEstimator.set_params
                          or getattr_static(kind, '__getattribute__', None) is not object.__getattribute__):
        return ()
    init = getattr_static(stock if stock is not None else kind, '__init__')
    if type(init) is not FunctionType:
        return ()
    return _constructor_fields(init.__code__)


@lru_cache(maxsize=128)
def _constructor_fields(code):
    return code.co_varnames[1:code.co_argcount + code.co_kwonlyargcount]


def _delegates(item):
    fields = _parameters(type(item))
    if fields:
        for name in fields:
            value = getattr_static(item, name, None)
            if issubclass(type(value), BaseEstimator):
                yield value


def _returns_self(self):
    return self


def _shares_frozen_clone(item):
    if not issubclass(type(item), FrozenEstimator):
        return False
    hook = getattr_static(item, '__sklearn_clone__', None)
    if (type(hook) is FunctionType and hook.__code__.co_argcount == 1 and not hook.__code__.co_names
            and hook.__code__.co_code == _returns_self.__code__.co_code
            and getattr_static(type(item), '__getattribute__') is object.__getattribute__):
        return True
    return False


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


def _shared_objects(estimator, *, inspect_predictors=False):
    pending = [estimator]
    seen = set()
    shared = {}
    while pending:
        item = pending.pop()
        if id(item) in seen:
            continue
        seen.add(id(item))
        if issubclass(type(item), FrozenEstimator):
            shared[id(item)] = item
            if inspect_predictors and type(item) is not FrozenEstimator:
                # A frozen subclass can return a different, explicitly stored
                # constructor delegate from its clone hook.
                init = getattr_static(type(item), '__init__', None)
                if type(init) is FunctionType:
                    for name in _constructor_fields(init.__code__):
                        value = getattr_static(item, name, None)
                        if issubclass(type(value), BaseEstimator):
                            pending.append(value)
            # FrozenEstimator can delegate set_callbacks to the fitted predictor.
            # Distinct wrappers for that same predictor can also share callback state.
            predictor = getattr_static(item, 'estimator', _MISSING)
            if predictor is _MISSING or getattr_static(type(predictor), '__get__', None) is not None:
                if inspect_predictors:
                    continue
                raise ValueError('This frozen wrapper stores its estimator behind a custom descriptor. Use n_jobs=1.')
            shared[id(predictor)] = predictor
            if inspect_predictors or issubclass(type(predictor), FrozenEstimator):
                pending.append(predictor)
        else:
            field = _named_field(item)
            if field is not None:
                pending.extend(step for _, step, _ in _steps(getattr_static(item, field, None), 3 if field == 'transformers' else 2))
            pending.extend(_delegates(item))
    return shared


def _parameter_roots(parameters):
    for key, value in parameters.items():
        if issubclass(type(value), BaseEstimator):
            yield value
            continue
        name = _step_name(key)
        field = name.rsplit('__', 1)[-1] if name is not _MISSING else None
        if field in ('steps', 'estimators', 'transformer_list', 'transformers') or field is None:
            if type(value) is np.ndarray and value.dtype.kind != 'O':
                continue
            for entry in _stored_sequence(value):
                row = _stored_sequence(entry)
                if len(row) in (2, 3):
                    yield row[1]


def _original_wrappers(templates, parameters):
    seen = set()
    for root in chain(templates, _parameter_roots(parameters)):
        if id(root) not in seen:
            seen.add(id(root))
            for child in _shared_objects(root, inspect_predictors=True).values():
                if issubclass(type(child), FrozenEstimator):
                    yield child


_TEMPLATE, _GRID, _VERIFY = range(3)


def _selected_children(selected, part, prefix, parameters, origin):
    if issubclass(type(selected), FrozenEstimator):
        return
    direct = prefix + part
    inherited = origin
    if origin == _GRID and (getattr_static(selected, '__sklearn_clone__', None) is not BaseEstimator.__sklearn_clone__
                            or _stock_class(type(selected)) is None):
        inherited = _VERIFY
    if part in _parameters(type(selected)):
        stored = getattr_static(selected, part, _MISSING)
        if stored is not _MISSING or direct in parameters:
            yield parameters.get(direct, stored), False, _GRID if direct in parameters else inherited
            return
    field = _named_field(selected)
    if field is None:
        return
    steps = getattr_static(selected, field, None)
    # ColumnTransformer resolves named children via its _transformers property
    # before BaseEstimator applies a new transformers list.
    grid_steps = field != 'transformers' and prefix + field in parameters
    if grid_steps:
        steps = parameters.get(prefix + field, steps)
    # For a tuple, Pipeline can keep its original fitted step while the native
    # BaseEstimator.set_params table sends nested setters to the named replacement.
    replace = direct in parameters
    for key, child, plain in _steps(steps, 3 if field == 'transformers' else 2):
        name = _step_name(key)
        source = _GRID if grid_steps else inherited
        if source == _GRID and (not plain or type(key) not in (str, np.str_)):
            source = _VERIFY
        if name is _MISSING:
            # The application's equality or hash policy can select this branch.
            yield child, True, source
            if replace:
                yield parameters[direct], True, _GRID
        elif name == part:
            yield parameters[direct] if replace else child, _stock_class(type(selected)) is None, _GRID if replace else source


def _setter_targets(estimator, parameters, *, check_replacements=False):
    if type(parameters) is not dict or not any(
            value is not None and _may_set_predictor(key) for key, value in parameters.items()):
        return
    if any(type(key) is not str for key in parameters):
        normalized = {}
        for key, value in parameters.items():
            name = _step_name(key)
            if name is _MISSING:
                if next(_original_wrappers((estimator,), parameters), None) is not None:
                    raise ValueError(_AMBIGUOUS_NAME)
                return
            normalized[name] = value
        parameters = normalized
    for name, value in parameters.items():
        if value is None or not name.endswith('__estimator'):
            continue
        selected, prefix = [(estimator, False, _TEMPLATE)], ''
        for part in name.split('__')[:-1]:
            if check_replacements and (prefix + part in parameters or any(
                    prefix + field in parameters for field in ('steps', 'transformers', 'transformer_list', 'estimators'))):
                # A selected estimator or step collection can change names and
                # types in its native clone, including introducing a new route.
                yield name, None, _VERIFY
            targets = []
            for parent, uncertain, origin in selected:
                for child, opaque, source in _selected_children(parent, part, prefix, parameters, origin):
                    targets.append((child, uncertain or opaque, source))
            selected = targets
            prefix += part + '__'
        for child, uncertain, origin in selected:
            if issubclass(type(child), FrozenEstimator):
                if uncertain:
                    raise ValueError(_AMBIGUOUS_NAME)
                yield name, child, origin


def _native_parameter_clone():
    base = modules['sklearn.base']
    validation = modules['sklearn.model_selection._validation']
    clone = vars(validation).get('clone')
    inner = vars(base).get('_clone_parametrized')
    return (type(clone) is FunctionType and clone is vars(base).get('clone')
            and clone.__globals__ is vars(base) and clone.__code__.co_qualname == 'clone'
            and type(inner) is FunctionType and inner.__globals__ is vars(base)
            and inner.__code__.co_qualname == '_clone_parametrized')


def _check_parameters(templates, fold, parameters, registry):
    # Only an actual setter target can conflict with a wrapper in the original
    # model or candidate. An untargeted sibling may safely retain its identity.
    originals = None
    copied = {}
    observe = False
    for _, child, origin in _setter_targets(fold, parameters, check_replacements=True):
        if child is None:
            observe = True
        elif origin == _TEMPLATE:
            if originals is None:
                originals = {id(target) for target in _original_wrappers(templates, parameters)}
            if id(child) in originals:
                raise ValueError(_MUTATION_ERROR)
            copied[id(child)] = child
        elif origin == _GRID and _shares_frozen_clone(child) and _native_parameter_clone():
            raise ValueError(_MUTATION_ERROR)
        else:
            observe = True
    if not observe and copied:
        registry.claim(copied)
    return observe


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
                or '_skl_callbacks' in vars(child)):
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


def _known_initializer(estimator, context):
    state = vars(estimator)
    if (state.get('memory') is not None or any(name in state for name in
            ('_init_callback_context', 'fit', 'fit_transform', '_fit'))):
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
    if all(type(fn) is FunctionType for fn in (fit, transform, inner)) and _native_pipeline_fit(fit, transform, inner):
        return initialize
    return None


class _FoldContext:
    def __init__(self, context, registry):
        self.context = context
        self.registry = registry

    def __getattr__(self, name):
        return getattr(self.context, name)

    def subcontext(self, *args, **kwargs):
        return _FoldContext(self.context.subcontext(*args, **kwargs), self.registry)

    @contextmanager
    def propagate_callback_context(self, estimator):
        if _plain_pipeline(estimator, self.context):
            with self.context.propagate_callback_context(estimator):
                yield
            return
        # A standard pipeline creates its own callback context for fit. Its
        # private clone can use this adapter for just the nested propagation
        # calls. Its callbacks and frozen steps see the native context objects.
        initializer = _known_initializer(estimator, self.context) if type(estimator) is Pipeline else None
        if initializer is not None:
            state = vars(estimator)

            def initialize(*args, **kwargs):
                if state.get('_init_callback_context') is initialize:
                    del state['_init_callback_context']
                native = initializer(estimator, *args, **kwargs)
                return _FoldContext(native, self.registry)

            with self.context.propagate_callback_context(estimator):
                state['_init_callback_context'] = initialize
                try:
                    yield
                finally:
                    if state.get('_init_callback_context') is initialize:
                        del state['_init_callback_context']
            return
        # The cache implementation can observe the complete callback_ctx supplied
        # to its cached callable. Keep its original objects and guard that native
        # fit scope, including for unrecognized initializers and stock delegates.
        with ExitStack() as stack:
            for lock in self.registry.locks_for(_shared_objects(estimator)):
                stack.enter_context(lock)
            with self.context.propagate_callback_context(estimator):
                yield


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


def _observe_parameter_clone(fn, fold, estimator, parameters, templates, registry):
    if not _parameter_clone_call(fold.__code__):
        raise ValueError(_UNKNOWN_CLONE)
    native_globals = fold.__globals__

    def observe(value, *args, **kwargs):
        originals = {id(child): child for child in _original_wrappers(templates, parameters)}
        cloned = native_globals['clone'](value, *args, **kwargs)
        if value is not parameters or args or len(kwargs) != 1 or kwargs.get('safe') is not False or type(cloned) is not dict:
            raise ValueError(_UNKNOWN_CLONE)
        copied = {}
        for _, child, _ in _setter_targets(estimator, cloned):
            if id(child) in originals:
                raise ValueError(_MUTATION_ERROR)
            copied[id(child)] = child
        if copied:
            registry.claim(copied)
        return cloned

    class FoldGlobals(dict):
        def __missing__(self, key):
            return native_globals[key]

    namespace = FoldGlobals(clone=observe, __builtins__=fold.__builtins__)
    checked = FunctionType(fold.__code__, namespace, fold.__name__, fold.__defaults__, fold.__closure__)
    checked.__kwdefaults__ = fold.__kwdefaults__
    # The delayed wrapper carries sklearn's caller configuration and warnings.
    configured = object.__new__(type(fn))
    vars(configured).update(vars(fn), function=checked)
    return configured


def _reject_fold(message):
    raise ValueError(message)


class FrozenFoldLocks:
    def __init__(self, callbacks, templates):
        self.callbacks = callbacks
        self.templates = templates
        self.guard = Lock()
        self.shared = {}
        self.copied = None
        self.submitted = False

    def claim(self, copied):
        # A custom template or parameter clone can return the same third object.
        # Only an actual fold claims its targets, after any grid replacement.
        with self.guard:
            if self.copied is None:
                self.copied = WeakValueDictionary()
            if any(key in self.copied for key in copied):
                raise ValueError(_MUTATION_ERROR)
            self.copied.update(copied)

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
            if not _parameters(type(args[0])) and _named_field(args[0]) is None:
                continue
            parameters = kw.get('parameters')
            try:
                if _check_parameters(self.templates, args[0], parameters, self):
                    fn = _observe_parameter_clone(fn, fold, args[0], parameters, self.templates, self)
                    batch.items[index] = fn, args, kw
            except ValueError as exc:
                if first_batch:
                    raise
                # Later submissions may run on joblib's result callback thread.
                # Deliver a late diagnostic through the normal worker exception.
                batch.items[index] = _reject_fold, (str(exc),), {}
                continue
            if (not self.callbacks or context is None or type(kw.get('callback_ctx')) is not context
                    or _plain_pipeline(args[0], kw['callback_ctx'], kw.get('parameters'))):
                continue
            if (_named_field(args[0]) is None and next(_delegates(args[0]), None) is None
                    and type(parameters) is dict and all(type(value) in (bool, int, float, str, type(None))
                                                        for value in parameters.values())
                    and getattr_static(args[0], 'set_params', None) is BaseEstimator.set_params):
                continue
            kw = dict(kw, callback_ctx=_FoldContext(kw['callback_ctx'], self))
            batch.items[index] = fn, args, kw
