"""Identify frozen class storage on the submitted and selected process-fold estimators."""
from abc import ABCMeta
from collections import OrderedDict
from inspect import getattr_static
from sys import modules
from types import FunctionType, ModuleType
from numbers import Integral, Real

import numpy as np
from sklearn.base import BaseEstimator, MetaEstimatorMixin
from sklearn.frozen import FrozenEstimator
from sklearn.pipeline import Pipeline

from ._label_array import _ClassLabelArray, _owns_object_storage
from ._threaded_pipeline import _named_field, _parameters, _step_name, _stock_class, _stored_sequence
from .labels import _declared_fold_delegate
from .model_selection import _FoldClassSources, _MISSING, _native_fold_atom, _native_label_reducer, _passive_target_class


def _grid_items(mapping):
    kind = type(mapping)
    base = OrderedDict if issubclass(kind, OrderedDict) else dict
    if kind is base:
        return base.items(mapping)
    if (type(kind) in (type, ABCMeta) and issubclass(kind, base)
            and all(getattr_static(kind, name) is getattr_static(base, name)
                    for name in ('items', 'values', 'keys', '__iter__', '__len__', '__getitem__'))):
        return base.items(mapping)
    return None


def _grid_estimators(grid, kinds):
    """Read finite stored choices without evaluating a parameter distribution or splitter."""
    kinds[id(type(grid))] = type(grid)
    grids = (grid,) if issubclass(type(grid), dict) else _stored_sequence(grid)
    for number, mapping in enumerate(grids):
        kinds[id(type(mapping))] = type(mapping)
        items = _grid_items(mapping)
        if items is None:
            yield ('grid', number), _MISSING
            continue
        for index, (key, values) in enumerate(items):
            name = _step_name(key)
            kinds[id(type(key))] = type(key)
            kinds[id(type(values))] = type(values)
            if type(values) is np.ndarray and values.dtype.kind != 'O':
                continue
            for choice, value in enumerate(_stored_sequence(values)):
                path = ('grid', number, index if name is _MISSING else name, choice)
                if issubclass(type(value), BaseEstimator):
                    yield path, value
                    if name is not _MISSING and name.rsplit('__', 1)[-1] == 'estimator':
                        yield (*path, 'frozen'), _FrozenChoice(value)
                elif name is _MISSING or name.rsplit('__', 1)[-1] == 'steps':
                    kinds[id(type(value))] = type(value)
                    for row_index, row in enumerate(_stored_sequence(value)):
                        kinds[id(type(row))] = type(row)
                        fields = _stored_sequence(row)
                        if len(fields) == 2 and issubclass(type(fields[1]), BaseEstimator):
                            yield (*path, row_index), fields[1]


def standard_layout(kinds):
    for kind in kinds:
        if not _native_label_reducer(kind, extra_metaclass=ABCMeta):
            return False
        if kind in (list, tuple, dict, str, np.str_, np.ndarray, OrderedDict):
            continue
        for name in ('__reduce__', '__reduce_ex__', '__getstate__', '__setstate__', '__getnewargs_ex__'):
            hook = getattr_static(kind, name, _MISSING)
            if hook is getattr_static(object, name, _MISSING) or hook is getattr_static(BaseEstimator, name, _MISSING):
                continue
            if hook is getattr_static(np.ndarray, name, _MISSING):
                continue
            if issubclass(kind, OrderedDict) and hook is getattr_static(OrderedDict, name, _MISSING):
                continue
            module = hook.__globals__.get('__name__') if type(hook) is FunctionType else None
            if (type(module) is not str or not module.startswith(('sklearn.', 'dwd.', 'ensemble_dwd.'))
                    or modules.get(module) is None or vars(modules[module]) is not hook.__globals__):
                return False
    return True


def _named_members(rows, kinds, sizes=(2,)):
    """Read a stored sklearn composition without calling application iterators or names."""
    steps = _stored_sequence(rows)
    if not len(steps):
        return None
    names = set()
    members = []
    kinds[id(type(rows))] = type(rows)
    for row in steps:
        fields = _stored_sequence(row)
        if len(fields) not in sizes:
            return None
        name = _step_name(fields[0])
        if name is _MISSING or name in names:
            return None
        names.add(name)
        members.append((name, fields[1]))
        kinds[id(type(row))] = type(row)
        kinds[id(type(fields[0]))] = type(fields[0])
    return members


def _final_step(rows, prefix, parameters, kinds):
    """Resolve the last step using sklearn's list-only named setter."""
    members = _named_members(rows, kinds)
    if members is None:
        return None
    name, child = members[-1]
    key = prefix + name
    return name, key, child, len(members) - 1, issubclass(type(rows), list) and key in parameters


def _control_word(value):
    """Read stock composition controls without comparing application objects."""
    kind = type(value)
    if kind is str:
        return value
    if type(kind) is not type or not issubclass(kind, str):
        return None
    word = _step_name(value)
    if word is _MISSING or word not in ('drop', 'passthrough'):
        return None
    if kind is not np.str_:
        base = np.str_ if issubclass(kind, np.str_) else str
        slots = vars(kind).get('__slots__', ())
        if (len(kind.__bases__) != 1 or kind.__base__ is not base or type(slots) is not tuple or len(slots)
                or not _passive_target_class(kind)
                or getattr_static(value, '__sklearn_clone__', _MISSING) is not _MISSING
                or getattr_static(value, '__deepcopy__', None) is not getattr_static(base, '__deepcopy__', None)):
            return None
        storage = vars(kind).get('__dict__')
        if storage is not None:
            if storage.__objclass__ is not kind or storage.__name__ != '__dict__':
                return None
            fields = storage.__get__(value, kind)
            if type(fields) is not dict or fields:
                return None
    # Only the spelling enters the graph that the worker verifies after clone.
    return word if _native_label_reducer(kind, require_reference=False) else None


def _inner_grid_predictors(template, grid, kinds, trace=None):
    """Project a finite inner grid onto its predictor without expanding unrelated options."""
    kinds[id(type(grid))] = type(grid)
    grids = (grid,) if issubclass(type(grid), dict) else _stored_sequence(grid)
    for number, mapping in enumerate(grids):
        kinds[id(type(mapping))] = type(mapping)
        items = _grid_items(mapping)
        if items is None:
            yield ('grid', number), template
            yield ('unknown', number), _MISSING
            continue
        choices = {}
        for key, values in items:
            name = _step_name(key)
            kinds[id(type(key))] = type(key)
            if name is _MISSING:
                break
            choices[name] = values
        else:
            pending = [(template, '', ('grid', number), frozenset())]
            while pending:
                model, prefix, address, parents = pending.pop()
                if id(model) in parents:
                    continue
                parents = parents | {id(model)}
                def selected(name, default):
                    key = prefix + name
                    if key in choices:
                        values = choices[key]
                        kinds[id(type(values))] = type(values)
                        sequence = _stored_sequence(values)
                        if sequence is not values and not len(sequence):
                            yield _MISSING, (*address, key)
                        for i, value in enumerate(sequence):
                            yield value, (*address, key, i)
                    else:
                        yield default, (*address, name)
                kind = type(model)
                kinds[id(kind)] = kind
                if trace is not None and issubclass(kind, BaseEstimator):
                    if type(kind) not in (type, ABCMeta):
                        yield (*address, 'unknown'), _MISSING
                        continue
                    trace.append((address, kind.__module__, kind.__qualname__))
                    clone = getattr_static(model, '__sklearn_clone__', None)
                    if clone is not BaseEstimator.__sklearn_clone__ and clone is not FrozenEstimator.__sklearn_clone__:
                        yield (*address, 'clone'), _MISSING
                if issubclass(kind, Pipeline) and _stock_class(kind) is Pipeline:
                    for rows, path in selected('steps', getattr_static(model, 'steps', None)):
                        terminal = _final_step(rows, prefix, choices, kinds)
                        if terminal is None:
                            yield path, model
                            yield (*path, 'unknown'), _MISSING
                            for extra, value in _grid_estimators(mapping, kinds):
                                yield (*path, *extra), value
                            continue
                        name, key, step, _, named = terminal
                        if named:
                            for replacement, source in selected(name, step):
                                pending.append((replacement, key + '__', (*path, *source[len(address):]), parents))
                        elif key in choices:
                            # For a tuple the named value becomes a separate
                            # attribute. Its nested setters do not select a
                            # new child in the stored tuple.
                            yield path, step
                        else:
                            pending.append((step, key + '__', path, parents))
                elif _stock_class(kind) is not None and _named_field(model) == 'estimators':
                    members = getattr_static(model, 'estimators', None)
                    for rows, path in selected('estimators', members):
                        entries = _named_members(rows, kinds)
                        if entries is None:
                            yield (*path, 'unknown'), _MISSING
                            continue
                        for index, (name, member) in enumerate(entries):
                            key = prefix + name
                            if key in choices and issubclass(type(rows), list):
                                for child, source in selected(name, member):
                                    if _control_word(child) != 'drop':
                                        pending.append((child, key + '__', (*path, index, *source[len(address):]), parents))
                            elif key in choices:
                                yield (*path, index), member
                            elif _control_word(member) != 'drop':
                                pending.append((member, key + '__', (*path, index), parents))
                    for child, path in selected('final_estimator', getattr_static(model, 'final_estimator', None)):
                        if issubclass(type(child), BaseEstimator) or child is _MISSING:
                            pending.append((child, prefix + 'final_estimator__', path, parents))
                elif (issubclass(kind, FrozenEstimator) and prefix + 'estimator' in choices
                      or issubclass(kind, MetaEstimatorMixin) and _stock_class(kind) is not None
                      and getattr_static(model, 'estimator', _MISSING) is not _MISSING
                      and any(name.startswith(prefix + 'estimator') for name in choices)):
                    for child, path in selected('estimator', getattr_static(model, 'estimator', None)):
                        if issubclass(kind, FrozenEstimator):
                            # Its public setter keeps the fitted estimator on
                            # None. A non-null replacement remains frozen.
                            yield path, (model if child is None else _FrozenChoice(child))
                        else:
                            pending.append((child, prefix + 'estimator__', path, parents))
                else:
                    yield address, model
            continue
        # An application-owned key may select a different child.
        yield ('grid', number), template
        yield ('unknown', number), _MISSING
        for path, value in _grid_estimators(mapping, kinds):
            yield ('unknown', number, *path), value


class _FrozenChoice:
    def __init__(self, estimator):
        self.estimator = estimator


_OUTPUT_DECODERS = {
    ('sklearn.ensemble._bagging', 'BaggingClassifier'): None,
    ('sklearn.calibration', 'CalibratedClassifierCV'): None,
    ('sklearn.multiclass', 'OneVsOneClassifier'): None,
    ('sklearn.multiclass', 'OutputCodeClassifier'): None,
    ('sklearn.multiclass', 'OneVsRestClassifier'): ('label_binarizer_', 'LabelBinarizer'),
    ('sklearn.ensemble._voting', 'VotingClassifier'): ('le_', 'LabelEncoder'),
    ('sklearn.ensemble._stacking', 'StackingClassifier'): ('_label_encoder', 'LabelEncoder'),
}


def _stored_outputs(item, kinds):
    """Read known public output stores without binding custom prediction methods."""
    kind = type(item)
    if type(kind) not in (type, ABCMeta):
        return None
    for base in kind.__mro__:
        module, name = base.__module__, base.__name__
        if type(module) is str and type(name) is str:
            decoder = _OUTPUT_DECODERS.get((module, name), _MISSING)
            if decoder is not _MISSING and modules.get(module) is not None and vars(modules[module]).get(name) is base:
                break
    else:
        return None
    public = getattr_static(item, 'classes_', None)
    if decoder is None:
        return (('classes_', public),)
    field, encoder_name = decoder
    encoder = getattr_static(item, field, None)
    encoded = getattr_static(encoder, 'classes_', None)
    encoder_class = getattr(modules.get('sklearn.preprocessing'), encoder_name, None)
    if encoder is not None:
        kinds[id(type(encoder))] = type(encoder)
    native = (getattr_static(item, 'predict', _MISSING) is getattr_static(base, 'predict', _MISSING)
              and getattr_static(kind, '__getattribute__') is getattr_static(base, '__getattribute__')
              and type(encoder) is encoder_class
              and getattr_static(encoder, 'inverse_transform', _MISSING)
              is getattr_static(encoder_class, 'inverse_transform', _MISSING))
    if native:
        y_type = getattr_static(encoder, 'y_type_', None)
        if field == 'label_binarizer_' and type(y_type) is str and y_type == 'multiclass':
            return (('classes_', public),)
        return ((field, encoded),)
    # A custom predictor or decoder can forward to the stock implementation
    # or use its own separately stored public vector. Only real aliases of
    # these fitted arrays require a shared representative in the fold target.
    return tuple((field_name, classes) for field_name, classes in ((field, encoded), ('classes_', public))
                 if type(classes) in (np.ndarray, _ClassLabelArray)) or ((field, None),)


def _instance_policy(item):
    return all(getattr_static(item, hook, _MISSING) is getattr_static(type(item), hook, _MISSING)
               for hook in ('__reduce__', '__reduce_ex__', '__getstate__', '__setstate__', 'get_params', 'set_params'))


def _predictor_classes(roots, *, verify_instances=False):
    """Inspect stored predictor branches without running application hooks."""
    arrays = {}
    kinds = {}
    uncertain = False
    has_frozen = False
    custom_meta = False
    seen = set()
    pending = [(root, False, path) for path, root in roots]
    while pending:
        item, frozen, path = pending.pop()
        if type(item) is _FrozenChoice:
            item, frozen = item.estimator, True
            has_frozen = True
        if item is _MISSING:
            uncertain = True
            continue
        key = id(item), frozen
        if key in seen:
            continue
        seen.add(key)
        kind = type(item)
        kinds[id(kind)] = kind
        if verify_instances and not _instance_policy(item):
            uncertain = True
        if issubclass(kind, FrozenEstimator):
            has_frozen = True
            custom_meta |= _stock_class(kind) is not FrozenEstimator
            child = getattr_static(item, 'estimator', None)
            if issubclass(type(child), BaseEstimator):
                pending.append((child, True, (*path, 'estimator')))
            else:
                uncertain = True
            continue
        if issubclass(kind, Pipeline):
            custom_meta |= (_stock_class(kind) is not Pipeline
                            or getattr_static(kind, '_final_estimator') is not getattr_static(Pipeline, '_final_estimator'))
            # The realized list already contains the replacements made by
            # sklearn. Reading its last step requires no comparison of names.
            steps = getattr_static(item, 'steps', None)
            kinds[id(type(steps))] = type(steps)
            rows = _stored_sequence(steps)
            if len(rows):
                kinds[id(type(rows[-1]))] = type(rows[-1])
            last = _stored_sequence(rows[-1]) if len(rows) else ()
            if len(last) == 2:
                pending.append((last[1], frozen, (*path, 'final')))
            else:
                uncertain = True
            continue
        if frozen:
            classes = getattr_static(item, 'classes_', None)
            outputs = _stored_outputs(item, kinds)
            stores = outputs if outputs is not None else ((None, classes),) if type(classes) is _ClassLabelArray else ()
            for field, classes in stores:
                if type(classes) not in (np.ndarray, _ClassLabelArray):
                    uncertain = True
                    continue
                raw = np.ndarray.view(classes, np.ndarray)
                if raw.ndim == 1 and raw.dtype.kind == 'O' and (classes.flags.owndata or _owns_object_storage(raw)):
                    arrays[(*path, field) if field is not None else path] = classes
                    kinds[id(type(classes))] = type(classes)
                elif raw.ndim != 1 or raw.dtype.hasobject:
                    uncertain = True
            if outputs is not None:
                # Decisions learned by children may use integer class IDs.
                # The output decoder supplies the predicted class objects.
                continue
        if not issubclass(kind, MetaEstimatorMixin):
            continue
        stock = _stock_class(kind)
        if stock is None:
            if (type(kind) is type or type(kind) is ABCMeta) and '_dwd_fold_delegate' in vars(kind):
                field = 'estimator_' if frozen else 'estimator'
                child = getattr_static(item, field, None)
                if (issubclass(type(child), BaseEstimator) and _declared_fold_delegate(item)
                        and _native_label_reducer(kind, extra_metaclass=ABCMeta)):
                    pending.append((child, frozen, (*path, field)))
                    continue
                uncertain = True
            custom_meta = True
        # A fitted search predicts through its refitted winner. Other fitted
        # stock meta-estimators keep their fitted predictor(s) separately from
        # the constructor templates that would be cloned for a fresh fit.
        search = getattr(modules.get('sklearn.model_selection._search'), 'BaseSearchCV', None)
        if not frozen:
            fields = ('estimator', 'regressor', 'classifier', 'final_estimator')
            if stock is not None and _named_field(item) == 'estimators':
                children = getattr_static(item, 'estimators', None)
                for index, row in enumerate(_stored_sequence(children)):
                    parts = _stored_sequence(row)
                    if len(parts) == 2 and issubclass(type(parts[1]), BaseEstimator):
                        pending.append((parts[1], False, (*path, 'estimators', index)))
            if search is not None and issubclass(kind, search):
                grid = getattr_static(item, 'param_grid', None)
                if grid is None:
                    grid = getattr_static(item, 'param_distributions', None)
                if grid is not None:
                    for address, value in _inner_grid_predictors(getattr_static(item, 'estimator', None), grid, kinds):
                        pending.append((value, False, (*path, *address)))
                    continue
        elif search is not None and issubclass(kind, search):
            fields = ('best_estimator_',)
        elif (stock is getattr(modules.get('sklearn.model_selection'), 'FixedThresholdClassifier', _MISSING)
              and getattr_static(item, 'estimator_', _MISSING) is _MISSING):
            fields = ('estimator',)
        else:
            fields = ('estimator_', 'regressor_', 'classifier_', 'final_estimator_', 'estimators_')
        found = False
        for field in fields:
            child = getattr_static(item, field, None)
            if issubclass(type(child), BaseEstimator):
                pending.append((child, frozen, (*path, field)))
                found = True
            elif field == 'estimators_':
                for index, member in enumerate(_stored_sequence(child)):
                    if issubclass(type(member), BaseEstimator):
                        pending.append((member, frozen, (*path, field, index)))
                        found = True
        if frozen and not found and type(getattr_static(item, 'classes_', None)) is not _ClassLabelArray:
            uncertain = True
    return _FoldClassSources(arrays, uncertain or (has_frozen and custom_meta), tuple(kinds.values()))


_BUILTIN_PARAMETER_SCALARS = frozenset(map(id, (type(None), bool, int, float, str, bytes)))


def _scalar_parameter(value):
    kind = type(value)
    return id(kind) in _BUILTIN_PARAMETER_SCALARS or issubclass(kind, np.generic) and _native_fold_atom(value)


def _estimator_parameter(value):
    if _scalar_parameter(value):
        return False
    return (issubclass(type(value), BaseEstimator) or getattr_static(value, 'get_params', _MISSING) is not _MISSING
            or getattr_static(value, '__sklearn_clone__', _MISSING) is not _MISSING)


def _scalar_grid(template, grid, scope, values, kinds):
    """Do all panels vary only ordinary scalar constructor parameters?"""
    panels = (grid,) if issubclass(type(grid), dict) else _stored_sequence(grid)
    if not len(panels):
        return False
    for panel in panels:
        items = _grid_items(panel)
        if items is None:
            return False
        for key, choices in items:
            name = _step_name(key)
            if name is _MISSING:
                return False
            owner = template
            current = scope
            *parents, field = name.split('__')
            for parent in parents:
                qualified = current + parent if current is not None else None
                if parent in _parameters(type(owner)):
                    owner = values.get(qualified, getattr_static(owner, parent, None))
                elif _stock_class(type(owner)) is not None and (collection := _named_field(owner)) is not None:
                    collection_key = current + collection if current is not None else None
                    rows = values.get(collection_key, getattr_static(owner, collection, None))
                    members = _named_members(rows, kinds, (2, 3))
                    if members is None:
                        return False
                    owner = dict(members).get(parent)
                    if qualified in values:
                        if issubclass(type(rows), list):
                            owner = values[qualified]
                        else:
                            qualified = None
                else:
                    return False
                if not issubclass(type(owner), BaseEstimator):
                    return False
                current = qualified + '__' if qualified is not None else None
            stored = getattr_static(owner, field, _MISSING)
            if field not in _parameters(type(owner)) or stored is _MISSING or _estimator_parameter(stored):
                return False
            options = _stored_sequence(choices)
            if _scalar_parameter(stored):
                if (type(choices) is np.ndarray and choices.ndim == 1 and choices.dtype.metadata is None
                        and choices.dtype.kind in 'biufSU'):
                    continue
                if len(options) and all(_scalar_parameter(option) for option in options):
                    continue
            if _estimator_parameter(choices) or any(_estimator_parameter(option) for option in options):
                return False
            # A native distribution stays with sklearn. A stock scalar
            # constraint makes an estimator replacement at this field invalid.
            stock = _stock_class(type(owner))
            constraints = getattr_static(stock, '_parameter_constraints', None)
            if (stock is None or type(constraints) is not dict
                    or getattr_static(owner, '_parameter_constraints', None) is not constraints
                    or getattr_static(type(owner), field, _MISSING) is not getattr_static(stock, field, _MISSING)
                    or getattr_static(owner, 'set_params', None) is not BaseEstimator.set_params):
                return False
            allowed = next((rules for key, rules in constraints.items() if type(key) is str and key == field), None)
            validation = modules.get('sklearn.utils._param_validation')
            if type(validation) is not ModuleType or type(allowed) not in (list, tuple) or not allowed:
                return False
            catalogue = vars(validation)
            for rule in allowed:
                if rule is None or type(rule) is str and rule in ('boolean', 'verbose'):
                    continue
                domain = getattr_static(rule, 'type', None)
                if (type(rule) is catalogue.get('Interval') and any(domain is number for number in
                        (Integral, Real, catalogue.get('RealNotInt', _MISSING)))):
                    continue
                if type(rule) is not catalogue.get('StrOptions') or domain is not str:
                    return False
    return True


def _retained_graph(estimator, prefix, values, kinds, arrays):
    """Describe selected estimator parameters and fitted class stores without cloning."""
    graph = []
    pending = [(estimator, prefix, (), frozenset())]
    search = getattr(modules.get('sklearn.model_selection._search'), 'BaseSearchCV', None)
    while pending:
        item, scope, path, ancestors = pending.pop()
        kind = type(item)
        if (type(kind) not in (type, ABCMeta) or id(item) in ancestors
                or not issubclass(kind, BaseEstimator) or not _instance_policy(item)):
            return None
        clone = getattr_static(item, '__sklearn_clone__', None)
        frozen = issubclass(kind, FrozenEstimator)
        if clone is not (FrozenEstimator.__sklearn_clone__ if frozen else BaseEstimator.__sklearn_clone__):
            return None
        ancestors = ancestors | {id(item)}
        stock = _stock_class(kind)
        if stock is None and (getattr_static(kind, 'get_params', None) is not BaseEstimator.get_params
                              or getattr_static(kind, 'set_params', None) is not BaseEstimator.set_params
                              or getattr_static(kind, '__getattribute__', None) is not object.__getattribute__):
            return None
        kinds[id(kind)] = kind
        graph.append((path, kind.__module__, kind.__qualname__))
        def configured(field):
            key = scope + field if scope is not None else None
            return values.get(key, getattr_static(item, field, None))
        if stock is None and getattr_static(kind, '_dwd_fold_delegate', _MISSING) is not _MISSING:
            child = configured('estimator')
            if not _declared_fold_delegate(item) or not issubclass(type(child), BaseEstimator):
                return None
            pending.append((child, scope + 'estimator__' if scope is not None else None,
                            (*path, 'estimator'), ancestors))
            continue
        if frozen:
            if stock is not FrozenEstimator:
                return None
            child = configured('estimator')
            if child is None:
                child = getattr_static(item, 'estimator', None)
            if not issubclass(type(child), BaseEstimator):
                return None
            fitted = _predictor_classes([(('selected', *path), _FrozenChoice(child))], verify_instances=True)
            if fitted.uncertain or not standard_layout(fitted.kinds):
                return None
            # The native frozen clone retains its fitted arrays. Only their
            # transport reducers participate, not their deepcopy methods.
            arrays.update(fitted.arrays)
            graph.append(((*path, 'estimator'), type(child).__module__, type(child).__qualname__))
            continue
        if search is not None and issubclass(kind, search):
            grid = configured('param_grid')
            if grid is None:
                grid = configured('param_distributions')
            template = configured('estimator')
            if grid is None:
                return None
            child_scope = scope + 'estimator__' if scope is not None else None
            if _scalar_grid(template, grid, child_scope, values, kinds):
                pending.append((template, child_scope, (*path, 'estimator'), ancestors))
                continue
            if scope is not None:
                nested = scope + 'estimator__'
                # Scalar settings cannot introduce estimator-valued choices.
                # The realized worker graph still has to match this projection.
                remaining = {key[len(nested):]: (value,) for key, value in values.items()
                             if key.startswith(nested) and not _scalar_parameter(value)}
                if remaining and not _scalar_grid(template, remaining, child_scope, values, kinds):
                    return None
            previous = len(pending)
            trace = []
            for address, model in _inner_grid_predictors(template, grid, kinds, trace):
                pending.append((model, None, (*path, *address), ancestors))
            graph.extend(((*path, 'candidate', *address), module, name) for address, module, name in trace)
            if len(pending) == previous:
                return None
            continue
        named = _named_field(item) if stock is not None else None
        for field in _parameters(kind):
            child = configured(field)
            if field == named:
                members = _named_members(child, kinds, (2, 3))
                if members is None:
                    return None
                for name, member in members:
                    key = scope + name if scope is not None else None
                    if key in values:
                        if issubclass(type(child), list):
                            member = values[key]
                        else:
                            key = None
                    word = _control_word(member)
                    if word in ('drop', 'passthrough') or member is None:
                        graph.append(((*path, field, name), None, word))
                    else:
                        pending.append((member, key + '__' if key is not None else None,
                                        (*path, field, name), ancestors))
            elif issubclass(type(child), BaseEstimator):
                child_scope = scope + field + '__' if scope is not None else None
                pending.append((child, child_scope, (*path, field), ancestors))
            elif field in ('estimator', 'regressor', 'classifier', 'final_estimator') and child is not None:
                return None
    if (any(getattr_static(kind, '__deepcopy__', None) is not None for kind in kinds.values())
            or not standard_layout(kinds.values())):
        return None
    return tuple(graph)


def _replaces_final(estimator, parameters, arrays):
    """Follow stock setter precedence to the source of an explicitly selected predictor."""
    values = {}
    for key, value in parameters.items():
        name = _step_name(key)
        if name is _MISSING:
            return None
        values[name] = value
    prefix = ''
    origin = None
    seen = set()
    kinds = {}
    while _stock_class(type(estimator)) is Pipeline:
        if id(estimator) in seen:
            return None
        seen.add(id(estimator))
        if (getattr_static(type(estimator), '_final_estimator') is not getattr_static(Pipeline, '_final_estimator')
                or getattr_static(estimator, 'predict') is not getattr_static(Pipeline, 'predict')):
            return None
        collection = prefix + 'steps'
        rows = values.get(collection, getattr_static(estimator, 'steps', None))
        terminal = _final_step(rows, prefix, values, kinds)
        if terminal is None:
            return None
        _, key, estimator, index, named = terminal
        if named:
            estimator = values[key]
            origin = ('parameter', key)
        else:
            if collection in values:
                origin = ('parameter', collection, index)
            elif origin is not None:
                origin = (*origin, 'final')
            if key in values:
                # BaseEstimator points nested setters at the separate named
                # attribute when the chosen tuple itself ignores that setter.
                values = {}
        prefix = key + '__'
        if origin is not None:
            graph = _retained_graph(estimator, prefix, values, kinds, arrays)
            if graph is not None:
                return origin, prefix, graph
            return None
    if any(key.startswith(prefix) for key in values):
        # A constructor slot of an existing meta-estimator may also be
        # replaced without replacing its outer pipeline step.
        graph = _retained_graph(estimator, prefix, values, kinds, arrays)
        if graph is not None:
            return ('submitted',), prefix, graph
    return None


def class_sources(estimator, parameters):
    """Include candidate replacements without invoking their clone or setter."""
    roots = [((), estimator)]
    unknown_clone = False
    kinds = {}
    if type(parameters) is dict:
        for index, (key, value) in enumerate(parameters.items()):
            name = _step_name(key)
            kinds[id(type(key))] = type(key)
            if name is _MISSING:
                unknown_clone = True
            path = ('parameter', index if name is _MISSING else name)
            if issubclass(type(value), BaseEstimator):
                roots.append((path, value))
                if name is not _MISSING and name.rsplit('__', 1)[-1] == 'estimator':
                    roots.append(((*path, 'frozen'), _FrozenChoice(value)))
                clone = getattr_static(value, '__sklearn_clone__', None)
                if clone is not BaseEstimator.__sklearn_clone__ and clone is not FrozenEstimator.__sklearn_clone__:
                    unknown_clone = True
                    for field in _parameters(type(value)):
                        held = getattr_static(value, field, None)
                        if issubclass(type(held), BaseEstimator):
                            roots.append(((*path, field), held))
                continue
            if name is not _MISSING and name.rsplit('__', 1)[-1] in ('param_grid', 'param_distributions'):
                for address, held in _grid_estimators(value, kinds):
                    roots.append(((*path, *address), held))
                continue
            if name is not _MISSING and name.rsplit('__', 1)[-1] not in ('steps', 'estimators', 'transformers', 'transformer_list'):
                continue
            kinds[id(type(value))] = type(value)
            for ix, row in enumerate(_stored_sequence(value)):
                kinds[id(type(row))] = type(row)
                pair = _stored_sequence(row)
                if len(pair) in (2, 3) and issubclass(type(pair[1]), BaseEstimator):
                    roots.append(((*path, ix), pair[1]))
    # Alias selection in the graph walk is stable when a reducer reorders
    # the parameter dict. These path parts are only built-in strings/integers.
    roots.sort(key=lambda root: tuple((type(part) is str, part) for part in root[0]))
    sources = _predictor_classes(roots)
    if not (sources.arrays or sources.uncertain or unknown_clone):
        return None
    selected = {}
    replacement = _replaces_final(estimator, parameters, selected) if type(parameters) is dict and parameters else None
    if replacement is not None:
        sources.arrays.update(selected)
    return _FoldClassSources(sources.arrays, unknown_clone or sources.uncertain,
                             (*sources.kinds, *kinds.values()), replacement)


_CLASS_GUIDANCE = ('Use a threading backend or select one worker (n_jobs=1 or jobs=1, depending on the calling API) '
                  'to share the original class representatives for this input.')
_UNSHARED = ('Process transport did not preserve a class representative shared by the frozen package estimator '
             'and its fold target. ' + _CLASS_GUIDANCE)
_UNCERTAIN = ('Process transport cannot verify the class representatives of the selected frozen estimator. '
              + _CLASS_GUIDANCE)


def _check_selected(estimator, labels, sources, layout, replacement):
    active = _predictor_classes([((), estimator)])
    paths, trusted, requested = layout
    received = {path: len(array) for path, array in sources.arrays.items()} if sources is not None else {}
    if requested is not None:
        if requested != replacement or active.uncertain:
            raise ValueError(_UNCERTAIN)
        # Compare the actual result of the worker's clone and setters as well.
        # An excluded template or intermediate parameter may lose its state.
        _, prefix, graph = requested
        model = estimator
        for name in prefix[:-2].split('__') if prefix else ():
            terminal = _final_step(getattr_static(model, 'steps', None), '', {}, {})
            if terminal is None or terminal[0] != name:
                break
            model = terminal[2]
        else:
            selected = {}
            if _retained_graph(model, '', {}, {}, selected) == graph:
                expected = {key: size for key, size in paths.items() if key[:1] == ('selected',)}
                if {key: len(array) for key, array in selected.items()} != expected:
                    raise ValueError(_UNCERTAIN)
                for key, array in selected.items():
                    if sources is None or sources.arrays.get(key) is not array:
                        raise ValueError(_UNCERTAIN)
                active_ids = {id(array) for array in active.arrays.values()}
                if not active_ids.issubset(id(array) for array in selected.values()):
                    raise ValueError(_UNCERTAIN)
                for positions, truth in labels:
                    for key, index in positions:
                        if (key in selected and id(selected[key]) in active_ids
                                and np.ndarray.__getitem__(selected[key], index) is not truth):
                            raise ValueError(_UNSHARED)
                return
        raise ValueError(_UNCERTAIN)
    if sources is None or received != paths:
        raise ValueError(_UNCERTAIN)
    if active.uncertain:
        raise ValueError(_UNCERTAIN)
    if not active.arrays:
        return
    classes_by_id = {id(array) for array in sources.arrays.values()}
    members = {id(value) for classes in active.arrays.values() for value in np.ndarray.view(classes, np.ndarray)}
    for positions, truth in labels:
        if not positions:
            raise ValueError(_UNCERTAIN)
        for group, index in positions:
            original = np.ndarray.__getitem__(sources.arrays[group], index)
            if id(original) in members and original is not truth:
                raise ValueError(_UNSHARED)
    if not trusted or sources.uncertain or any(id(array) not in classes_by_id for array in active.arrays.values()):
        raise ValueError(_UNCERTAIN)


def checked_fold(function, labels, layout, submitted, parameters):
    """Observe the estimator actually passed to sklearn's train/test split."""
    namespace = vars(modules['sklearn.model_selection._validation'])
    if (type(function) is not FunctionType or function is not namespace.get('_fit_and_score')
            or function.__globals__ is not namespace or function.__code__.co_qualname != '_fit_and_score'
            or '_safe_split' not in function.__code__.co_names):
        raise ValueError(_UNCERTAIN)
    checked = False
    sources = class_sources(submitted, parameters)
    replacement = sources.replacement if sources is not None else (
        _replaces_final(submitted, parameters, {}) if layout[2] is not None and type(parameters) is dict else None)

    def split(estimator, *args, **kwargs):
        nonlocal checked
        if not checked:
            # Some sklearn versions' direct FrozenEstimator.set_params
            # mutates the submitted wrapper and returns None. Retain the
            # established transport diagnostic before the ensuing fit error.
            selected = submitted if estimator is None and issubclass(type(submitted), FrozenEstimator) else estimator
            _check_selected(selected, labels, sources, layout, replacement)
            checked = True
        return namespace['_safe_split'](estimator, *args, **kwargs)

    class FoldGlobals(dict):
        def __missing__(self, key):
            return namespace[key]

    observed = FunctionType(function.__code__, FoldGlobals(_safe_split=split, __builtins__=function.__builtins__),
                            function.__name__, function.__defaults__, function.__closure__)
    observed.__kwdefaults__ = function.__kwdefaults__

    def run(*args, **kwargs):
        result = observed(*args, **kwargs)
        if not checked:
            raise ValueError(_UNCERTAIN)
        return result
    return run
