"""Observe synchronous native searches reached from a protected threaded fold."""

import sys
from collections import UserDict, UserList, deque
from contextlib import ExitStack, contextmanager
from dis import get_instructions
from functools import lru_cache, partial
from threading import RLock, local
from types import CodeType, FunctionType, GeneratorType, MethodType
from weakref import WeakValueDictionary

import numpy as np
from joblib._parallel_backends import (
    LokyBackend, MultiprocessingBackend, SequentialBackend, ThreadingBackend,
)
from sklearn import base
from sklearn.frozen import FrozenEstimator
from sklearn.model_selection import _search, _validation
from sklearn.utils.parallel import Parallel, _FuncWrapper, delayed

from ._threaded_pipeline import (
    _BENCHMARK_SCALARS, _GRID_ATOMS, _UNKNOWN_CLONE, _UNKNOWN_NESTED, _clone_with_evidence, _fresh_frozen_clone,
    _frozen_clone_hook, _native_parameter_clone, _parameter_clone_call, _public_stored_fields,
    _refit_may_use_rows, _reject_fold, _setter_targets, _stored_field, _stored_fit_objects, _stored_function_bindings,
)


_worker_state = local()
_lock = RLock()
_leases = 0
_cleanup = None
_submissions = {}


@lru_cache(maxsize=1)
def _native_codes():
    # The evaluator and refit use the same lexical base_estimator. Only use
    # this integration for the native fit with the recognized dispatch shape.
    fit = _search.BaseSearchCV.fit
    while type(fit) is FunctionType:
        for code in fit.__code__.co_consts:
            if (type(code) is CodeType and code.co_name == 'evaluate_candidates'
                    and {'base_estimator', 'parallel'} <= set(code.co_freevars)
                    and fit.__globals__ is vars(_search)
                    and fit.__code__.co_qualname == 'BaseSearchCV.fit'
                    and {'clone', 'set_params', '_run_search'} <= set(fit.__code__.co_names)
                    and _search.clone is base.clone and _search.Parallel is Parallel
                    and _search._fit_and_score is _validation._fit_and_score
                    and _parameter_clone_call(_validation._fit_and_score.__code__)
                    and _setter_offset(fit.__code__) is not None
                    and _setter_offset(_validation._fit_and_score.__code__) is not None
                    and _native_parameter_clone()):
                return fit.__code__, code
        fit = vars(fit).get('__wrapped__')
    raise ValueError(_UNKNOWN_NESTED)


@lru_cache(maxsize=4)
def _setter_offset(code):
    # In both native frames the assignment is the expanded-keyword call
    # immediately after cloning the parameter row. A scoring/selection hook
    # can also call a setter explicitly from a different location in that fit.
    instructions = tuple(get_instructions(code))
    sites = [i for i, op in enumerate(instructions)
             if op.opname in ('LOAD_ATTR', 'LOAD_METHOD') and op.argval == 'set_params']
    if len(sites) == 1:
        for op in instructions[sites[0] + 1:sites[0] + 24]:
            if op.opname == 'CALL_FUNCTION_EX':
                return op.offset
    return None


def _configuration_links(search):
    # get_params(deep=False) can carry these objects to a new search without
    # calling sklearn.clone. Follow stored grid structure without invoking a
    # user getter or iterating an application-defined choice provider.
    template = _stored_field(search, 'estimator')
    if issubclass(type(template), base.BaseEstimator):
        yield template
    selector = _stored_field(search, 'refit')
    if _refit_may_use_rows(selector, search):
        yield selector
        # With no bound arguments a stock partial delegates the same call.
        if type(selector) is partial and not selector.args and not selector.keywords:
            if _refit_may_use_rows(selector.func, search):
                yield selector.func
    pending = [_stored_field(search, 'param_grid'), _stored_field(search, 'param_distributions')]
    seen = set()
    while pending:
        value = pending.pop()
        key, kind = id(value), type(value)
        if key in seen:
            continue
        if issubclass(kind, dict):
            seen.add(key)
            yield value
            for choices in tuple(dict.values(value)):
                # A row's concrete choice provider can be retained by a
                # shallow copy even when its contents are only numbers.
                # Its identity requires no iteration or estimator protocol.
                choice_type = type(choices)
                if (id(choice_type) not in _GRID_ATOMS and id(choice_type) not in _BENCHMARK_SCALARS
                        and not issubclass(choice_type, (tuple, type))):
                    yield choices
                pending.append(choices)
        elif issubclass(kind, list):
            seen.add(key)
            yield value
            pending.extend(list.copy(value))
        elif issubclass(kind, tuple):
            # Immutable scalar tuples can be interned and shared by unrelated
            # parameter grids. Only their concrete members establish a link.
            seen.add(key)
            pending.extend(tuple.__iter__(value))
        elif issubclass(kind, deque):
            seen.add(key)
            yield value
            pending.extend(deque.__iter__(value))
        elif issubclass(kind, (UserList, UserDict)):
            seen.add(key)
            yield value
            data = _stored_field(value, 'data')
            if type(data) in (list, dict):
                pending.append(data)
        elif kind is np.ndarray:
            seen.add(key)
            yield value
            if value.dtype == object:
                pending.extend(value.flat)
        elif issubclass(kind, base.BaseEstimator):
            yield value


def _link_key(value):
    # Rebinding an ordinary method creates a new bound-method object but
    # retains precisely the original receiver and function.
    if type(value) is MethodType:
        return id(value.__self__), id(value.__func__)
    return id(value)


def _bound_selector_inputs(selector):
    # Only native bindings and stored instance fields supply links. Never ask
    # an application selector to unwrap itself, select a row, or list members.
    pending, seen = [selector], set()
    while pending:
        value = pending.pop()
        if id(value) in seen:
            continue
        seen.add(id(value))
        yield value
        if issubclass(type(value), partial):
            pending.append(partial.func.__get__(value))
            pending.extend(tuple.__iter__(partial.args.__get__(value)))
            pending.extend(dict.values(partial.keywords.__get__(value)))
        elif type(value) is FunctionType:
            pending.extend(part for _, part in _stored_function_bindings(value))
            pending.append(vars(value).get('__wrapped__'))
        elif callable(value) and not issubclass(type(value), type):
            receiver = value.__self__ if type(value) is MethodType else value
            if not issubclass(type(receiver), type):
                pending.extend(part for _, part in _public_stored_fields(receiver, fitted_only=False) if callable(part))


class _Scope:
    def __init__(self, protected, parent):
        searches, wrappers = protected
        self.searches = dict(searches)
        self.wrappers = dict(wrappers)
        self.parent = parent
        if parent is not None:
            self.searches.update(parent.searches)
            self.wrappers.update(parent.wrappers)
        self.failure = None
        self.pending_clones = {}
        self.submissions = set()
        self.parameter_owners = {}
        self.derived = WeakValueDictionary()
        self.unverified_returns = WeakValueDictionary()
        self.configuration = dict(parent.configuration) if parent is not None else {}
        self.sources = tuple(self.searches.values())
        for search in self.sources:
            self.configuration.update((_link_key(value), value) for value in _configuration_links(search))

    def check(self):
        if self.failure is not None:
            raise ValueError(self.failure)
        if self.parent is not None:
            self.parent.check()

    def refuse(self, message):
        scope = self
        while scope is not None:
            scope.failure = message
            scope = scope.parent
        raise ValueError(message)

    def covers(self, search, template):
        if self.searches.get(id(search)) is search:
            return True
        # A reconstructed native search retains its supplied configuration
        # even when its current estimator has no frozen step of its own.
        trial = set()
        for value in _configuration_links(search):
            if issubclass(type(value), base.BaseEstimator) and self.linked_estimator(value):
                return True
            trial.add(_link_key(value))
        if self.configuration.keys() & trial or self.wrappers.keys() & trial:
            return True
        # The application can reconfigure the supplied original before
        # calling get_params. Retain earlier identities for shallow copies
        # and consult current source configurations when no original matched.
        if any(_link_key(value) in trial for source in self.sources for value in _configuration_links(source)):
            return True
        # Reconstructed searches can retain a supplied wrapper without using
        # sklearn.clone on the original search. Do not enroll private searches
        # merely because their fit happens to run inside this worker.
        if self.wrappers:
            try:
                selector = _stored_field(search, 'refit')
                inputs = [template]
                if _refit_may_use_rows(selector, search):
                    inputs.append(selector)
                    if any(_link_key(value) in self.configuration for value in _bound_selector_inputs(selector)):
                        return True
                return any(self.wrappers.get(id(item)) is item for item in _stored_fit_objects(inputs, False))
            except (TypeError, ValueError):
                # The actual native frozen setter also checks target identity.
                pass
        return False

    def linked_estimator(self, estimator):
        scope = self
        while scope is not None:
            if (scope.wrappers.get(id(estimator)) is estimator or scope.configuration.get(id(estimator)) is estimator
                    or scope.derived.get(id(estimator)) is estimator):
                return True
            scope = scope.parent
        return False

    def requires_ownership(self, target):
        scope = self
        while scope is not None:
            if (scope.wrappers.get(id(target)) is target
                    or scope.unverified_returns.get(id(target)) is target):
                return True
            scope = scope.parent
        return False

    def instrument(self, frame):
        evaluate = frame.f_locals.get('evaluate_candidates')
        if type(evaluate) is not FunctionType or evaluate.__code__ is not _native_codes()[1]:
            return
        cells = dict(zip(evaluate.__code__.co_freevars, evaluate.__closure__))
        parallel, template = cells['parallel'], cells['base_estimator']
        if type(parallel.cell_contents) is _Dispatch:
            return
        search = frame.f_locals['self']
        covered = self.covers(search, _stored_field(search, 'estimator'))
        executor = parallel.cell_contents
        if type(executor) is not Parallel:
            if covered:
                self.refuse(_UNKNOWN_NESTED)
            return
        # The generator that supplies CV jobs can run on joblib's completion
        # thread. Let it carry the scope explicitly to the selected worker.
        parallel.cell_contents = _Dispatch(executor, self, covered)
        if covered:
            template.cell_contents = _Template(template.cell_contents, self)


class _Template:
    def __init__(self, estimator, scope):
        self.estimator = estimator
        self.scope = scope

    def __sklearn_clone__(self):
        owned = {}
        actual = _clone_with_evidence(base.clone, self.estimator, owned)
        return _Receiver(actual, owned, self.scope)


class _Receiver:
    def __init__(self, estimator, owned, scope):
        self.estimator = estimator
        self.owned = owned
        self.scope = scope

    def set_params(self, **params):
        self.scope.check()
        # sklearn has already cloned the row. Supplement the template's
        # allocation evidence with actual direct parameter clone returns.
        self.owned.update(self.scope.parameter_owners.pop(sys._getframe(1), {}))
        try:
            for target in _setter_targets(self.estimator, params):
                if (self.scope.requires_ownership(target)
                        or self.owned.get(id(target)) is not target):
                    raise ValueError(_UNKNOWN_CLONE)
        except ValueError as exc:
            self.scope.refuse(str(exc))
        # Keep the native return value, including native errors and any
        # subsequent observation of the estimator by a callback.
        return self.estimator.set_params(**params)


@contextmanager
def _activate(scope):
    # A scorer can enter a previously captured Context on this same thread.
    # The nested fit still belongs to the active synchronous fold.
    previous = getattr(_worker_state, 'scope', None)
    _worker_state.scope = scope
    try:
        scope.check()
        yield
    finally:
        _worker_state.scope = previous
        scope.check()


def _worker(scope, function, *args, **kwargs):
    with _lease(), _activate(scope):
        return function(*args, **kwargs)


class _Dispatch:
    def __init__(self, executor, scope, covered):
        self.executor = executor
        self.scope = scope
        self.covered = covered

    def __call__(self, tasks):
        backend = type(self.executor._backend)
        process = backend in (LokyBackend, MultiprocessingBackend)
        if backend not in (SequentialBackend, ThreadingBackend) and not process:
            if self.covered:
                self.scope.refuse(_UNKNOWN_NESTED)
            return self.executor(tasks)

        def dispatched():
            iterator = iter(tasks)
            while True:
                try:
                    # Later clones and row selection can run on joblib's
                    # completion thread when pre_dispatch limits submission.
                    # Release this thread's scope before handing off the task.
                    with _activate(self.scope):
                        function, args, kwargs = next(iterator)
                except StopIteration:
                    return
                except ValueError as error:
                    if self.scope.failure is None:
                        raise
                    # This task still passes through sklearn's Parallel.
                    # Preserve its configuration and warning filters.
                    yield delayed(_reject_fold)(error)
                    return
                if process:
                    # Stock process pools serialize independent CV receivers.
                    # Keep the owning process's subsequent refit guarded.
                    if type(args[0]) is _Receiver:
                        args = (args[0].estimator, *args[1:])
                else:
                    if type(function) is not _FuncWrapper:
                        self.scope.refuse(_UNKNOWN_NESTED)
                    wrapped = object.__new__(_FuncWrapper)
                    vars(wrapped).update(vars(function), function=partial(_worker, self.scope, function.function))
                    function = wrapped
                yield function, args, kwargs
        return self.executor(dispatched())


@lru_cache(maxsize=1)
def _parallel_codes():
    dispatch = Parallel.__call__
    if type(dispatch) is not FunctionType:
        raise ValueError(_UNKNOWN_NESTED)
    generators = [code for code in dispatch.__code__.co_consts
                  if type(code) is CodeType and code.co_name == '<genexpr>']
    if len(generators) != 1 or 'super' not in dispatch.__code__.co_names:
        raise ValueError(_UNKNOWN_NESTED)
    return dispatch.__code__, generators[0]


def _active_scope():
    scope = getattr(_worker_state, 'scope', None)
    if scope is not None or not _submissions:
        return scope
    # A joblib completion thread can run a splitter or clone while
    # requesting the next task. Borrow the active generator's scope only
    # for that call stack. A later yield can resume on a different thread.
    frame = sys._getframe(1)
    while frame is not None:
        entry = _submissions.get(frame)
        if entry is not None:
            return entry[0]
        frame = frame.f_back
    return None


def _cv_dispatch(frame, scope):
    # Native CV and ensemble fits can send a search to another joblib thread
    # before BaseSearchCV.fit is entered. Its configuration generator
    # produces a fresh delayed task on each iteration, sometimes on the
    # completion thread rather than the thread that issued the call.
    caller = frame.f_back
    module = caller.f_globals.get('__name__') if caller is not None else None
    if (type(module) is not str or not module.startswith('sklearn.')
            or module not in sys.modules or caller.f_globals is not vars(sys.modules[module])):
        return
    executor = frame.f_locals['self']
    backend = type(executor._backend)
    if backend is SequentialBackend:
        return
    if backend not in (ThreadingBackend, LokyBackend, MultiprocessingBackend):
        scope.refuse(_UNKNOWN_NESTED)
    for value in frame.f_locals.values():
        if type(value) is GeneratorType and value.gi_code is _parallel_codes()[1]:
            task = value.gi_frame
            if task is not None:
                scope.submissions.add(task)
                _submissions[task] = scope, backend is ThreadingBackend


def _cv_task(code, offset, task):
    entry = _submissions.get(sys._getframe(1))
    if entry is not None and entry[1]:
        scope = entry[0]
        if type(task) is not tuple or len(task) != 3 or type(task[0]) is not _FuncWrapper:
            scope.refuse(_UNKNOWN_NESTED)
        wrapper = task[0]
        wrapper.function = partial(_worker, scope, wrapper.function)


def _call(code, offset, function, first_arg):
    scope = _active_scope()
    if scope is None:
        return
    frame = sys._getframe(1)
    if code is _parallel_codes()[0]:
        _cv_dispatch(frame, scope)
        return
    if code is _native_codes()[0]:
        scope.instrument(frame)
        return
    # Authorize only the allocator selected by sklearn.clone for a direct
    # member of its actual **clone(row, safe=False) at the native setter.
    # Looking at row contents after clone could trust a subsequently replaced
    # mapping entry. No caller lookup or clone hook is repeated here.
    source = frame.f_locals.get('estimator')
    if not issubclass(type(source), FrozenEstimator):
        return
    hook = function.__func__ if type(function) is MethodType else function
    if type(hook) is not FunctionType or hook is not _frozen_clone_hook(source) or not _fresh_frozen_clone(source):
        return
    mapping = frame.f_back
    if mapping is None or mapping.f_code is not base._clone_parametrized.__code__:
        return
    root = mapping.f_back
    if (root is None or root.f_code is not base.clone.__code__
            or type(root.f_locals.get('estimator')) is not dict or root.f_locals.get('safe') is not False):
        return
    setter = root.f_back
    if setter is not None and setter.f_code in (_native_codes()[0], _validation._fit_and_score.__code__):
        scope.pending_clones[frame] = setter, source


def _clone_return(code, offset, result):
    if code is not base.clone.__code__:
        frame = sys._getframe(1)
        entry = _submissions.pop(frame, None)
        if entry is not None:
            entry[0].submissions.discard(frame)
        return
    scope = _active_scope()
    if scope is None:
        return
    frame = sys._getframe(1)
    source = frame.f_locals.get('estimator')
    if scope.searches.get(id(source)) is source and issubclass(type(result), _search.BaseSearchCV):
        scope.searches[id(result)] = result
    if (result is not source and issubclass(type(source), base.BaseEstimator)
            and issubclass(type(result), base.BaseEstimator) and scope.linked_estimator(source)):
        # Native clone lineage identifies a supplied configuration even if a
        # caller builds new grid containers and wraps its selector. It never
        # provides evidence that a frozen assignment is privately owned.
        scope.derived[id(result)] = result
        if (issubclass(type(result), FrozenEstimator)
                and not (type(result) is type(source) and _fresh_frozen_clone(source))):
            # A supplied clone can return a previously held wrapper. If its
            # actual identity reaches a later native setter, authorize no
            # mutation merely because the destination search was new.
            scope.unverified_returns[id(result)] = result
    allocation = scope.pending_clones.pop(frame, None)
    if allocation is not None:
        setter, source = allocation
        if type(result) is type(source) and result is not source:
            scope.parameter_owners.setdefault(setter, {})[id(result)] = result


def _frozen_setter(code, offset):
    # A fresh native search may acquire a protected target only after its
    # evaluator has started. Check the actual object before assignment,
    # including inside a shared-memory job. Ignore unrelated targets.
    scope = _active_scope()
    if scope is None:
        return
    frame = sys._getframe(1)
    state = frame.f_locals
    target = state['self']
    if state['kwargs'].get('estimator') is None or not scope.requires_ownership(target):
        return
    frame = frame.f_back
    while frame is not None:
        if frame.f_code in (_native_codes()[0], _validation._fit_and_score.__code__):
            if frame.f_lasti == _setter_offset(frame.f_code):
                scope.refuse(_UNKNOWN_CLONE)
            return
        if frame.f_code in (_worker.__code__, guarded_fold.__code__):
            return
        frame = frame.f_back


@contextmanager
def _lease():
    global _leases, _cleanup
    api = getattr(sys, 'monitoring', None)
    if (api is None or sys.implementation.name != 'cpython'
            or hasattr(sys, '_is_gil_enabled') and not sys._is_gil_enabled()):
        raise ValueError(_UNKNOWN_NESTED)
    with _lock:
        if not _leases:
            fit, _ = _native_codes()
            with ExitStack() as cleanup:
                for number in (3, 4):
                    try:
                        api.use_tool_id(number, 'DWD nested search')
                    except ValueError:
                        continue
                    break
                else:
                    raise ValueError(_UNKNOWN_NESTED)
                cleanup.callback(api.free_tool_id, number)
                events = api.events
                dispatch, generator = _parallel_codes()
                for event, callback in ((events.CALL, _call), (events.PY_RETURN, _clone_return),
                                        (events.PY_YIELD, _cv_task),
                                        (events.PY_START, _frozen_setter)):
                    api.register_callback(number, event, callback)
                    cleanup.callback(api.register_callback, number, event, None)
                for code, mask in ((fit, events.CALL), (base.clone.__code__, events.CALL | events.PY_RETURN),
                                   (dispatch, events.CALL),
                                   (generator, events.PY_YIELD | events.PY_RETURN),
                                   (FrozenEstimator.set_params.__code__, events.PY_START)):
                    api.set_local_events(number, code, mask)
                    cleanup.callback(api.set_local_events, number, code, 0)
                _cleanup = cleanup.pop_all()
        _leases += 1
    try:
        yield
    finally:
        with _lock:
            _leases -= 1
            if not _leases:
                _cleanup.close()
                _cleanup = None


@contextmanager
def guarded_scope(protected):
    with _lease():
        scope = _Scope(protected, _active_scope())
        try:
            with _activate(scope):
                yield scope.check
        finally:
            for frame in tuple(scope.submissions):
                _submissions.pop(frame, None)
            scope.submissions.clear()
            scope.pending_clones.clear()
            scope.parameter_owners.clear()


def guarded_fold(function, protected, *args, **kwargs):
    with guarded_scope(protected):
        return function(*args, **kwargs)
