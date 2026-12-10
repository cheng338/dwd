"""Compare ordered pandas observation labels, including fitted kernel axes."""
from collections import Counter
from copy import deepcopy
from datetime import date, datetime, timedelta
from decimal import Decimal
from fractions import Fraction
from sys import modules

import numpy as np

from ._validation import _python_label, _temporal_label_key


class _ObjectID:
    """Check scalar equality for opaque IDs, copying them for fitted snapshots."""

    _borrowed = False

    def __init__(self, value, snapshot=True):
        self.value = deepcopy(value) if snapshot else value
        if not snapshot:
            self._borrowed = True
        elif not self == value:
            raise ValueError('KernelScaler object labels must retain their value when copied.')

    def __hash__(self):
        return hash(self.value)

    def __eq__(self, other):
        if isinstance(other, _ObjectID):
            other = other.value
            if self._borrowed and self.value is other:
                return True
        try:
            equal = self.value == other
        except TypeError as exc:
            raise ValueError('KernelScaler object labels could not be compared.') from exc
        if not isinstance(equal, (bool, np.bool_)):
            raise ValueError('KernelScaler object labels must support scalar boolean equality.')
        return bool(equal)


class _LabelKeys:
    def __init__(self, pd, project_dates=False, *, snapshot_objects=True):
        self.pd = pd
        self.project_dates = project_dates
        self.snapshot_objects = snapshot_objects
        self.has_date = False

    def axis(self, axis):
        # Iteration can round large integers in a MultiIndex level with missing rows.
        labels = (axis[i] for i in range(len(axis))) if isinstance(axis, self.pd.MultiIndex) else axis
        return tuple(map(self.key, labels))

    def key(self, label):
        """Snapshot structural labels before consulting scalar comparison protocols."""
        pd = self.pd
        if isinstance(label, str):
            return ('value', str.__str__(label))  # str(np.str_(...)) can strip trailing NULs.
        if isinstance(label, bytes):
            return ('value', bytes.__bytes__(label))
        if label is np.ma.masked:
            return ('missing', type(label))
        if isinstance(label, np.ndarray):
            return ('array', label.shape, tuple(map(self.key, label.flat)))
        if isinstance(label, np.void):
            names = label.dtype.names
            return (('void', bytes(label)) if names is None else
                    ('record', tuple((name, self.key(label[name])) for name in names)))
        if isinstance(label, pd.Interval):
            return ('interval', self.key(label.left), self.key(label.right), label.closed)
        if isinstance(label, pd.Index):
            return ('index', self.axis(label))
        if isinstance(label, pd.Series):
            return ('series', self.axis(label.index), self.key(label.name), self.key(label.array))
        if isinstance(label, pd.api.extensions.ExtensionArray):
            return ('extension array', label.shape, tuple(map(self.key, label)))
        if isinstance(label, dict):
            entries = {self.key(k): self.key(v) for k, v in label.items()}
            if len(entries) != len(label):
                raise ValueError('KernelScaler dictionary label contains indistinguishable keys.')
            return (dict, entries)
        if isinstance(label, (set, frozenset)):
            members = frozenset(map(self.key, label))
            if len(members) != len(label):
                raise ValueError('KernelScaler set label contains indistinguishable members.')
            return (frozenset, members)
        if isinstance(label, (tuple, list)):
            return (tuple if isinstance(label, tuple) else list, tuple(map(self.key, label)))
        if isinstance(label, (complex, np.complexfloating)):
            # A NaN in one component does not erase the other component.
            base = np.generic if isinstance(label, np.generic) else complex
            real, imag = base.real.__get__(label), base.imag.__get__(label)
            return (('complex', self.key(real), self.key(imag))
                    if imag or np.isnan(real) else self.key(real))
        if isinstance(label, np.generic) and np.generic.dtype.__get__(label).kind in 'biuf':
            label = _python_label(label)
        if isinstance(label, Decimal):
            if Decimal.is_nan(label):
                return ('decimal NaN', type(label), Decimal.as_tuple(label))
        elif isinstance(label, (float, np.floating)):
            # An older generic missing key could also represent an infinity.
            value = float.__float__(label) if isinstance(label, float) else label
            if np.isnan(value):
                return ('binary NaN', type(label))
        elif pd.api.types.is_scalar(label) and pd.isna(label):
            return ('missing', type(label))
        if type(label) in (np.datetime64, np.timedelta64, date, datetime, timedelta, pd.Timestamp, pd.Timedelta):
            if type(label) is date:
                self.has_date = True
                if self.project_dates:
                    label = np.datetime64(label, 'D')
            # Equal NumPy times in different units can have different hashes.
            return ('time', _temporal_label_key(label, pd))
        if type(label) in (bool, int, float, Fraction, Decimal):
            return ('value', label)
        return ('value', _ObjectID(label, snapshot=self.snapshot_objects))


def _same_row_index(current, checked):
    """Compare two live public indexes without taking ownership of their labels."""
    if current is checked:
        return True
    if len(current) != len(checked):
        return False
    pd = modules['pandas']
    if type(current) is type(checked) and current.dtype == checked.dtype:
        if type(current) in (pd.RangeIndex, pd.DatetimeIndex, pd.TimedeltaIndex):
            return current.equals(checked)
        if type(current) is pd.Index and isinstance(current.dtype, np.dtype) and current.dtype.kind in 'biuf':
            return np.array_equal(current.to_numpy(copy=False), checked.to_numpy(copy=False), equal_nan=True)

    reader = _LabelKeys(pd, snapshot_objects=False)
    try:
        for i in range(len(current)):
            # Scalar indexing keeps MultiIndex integer labels exact at missing rows.
            left, right = current[i], checked[i]
            if left is not right and reader.key(left) != reader.key(right):
                return False
    except (ArithmeticError, TypeError, ValueError) as exc:
        raise ValueError("The source DataFrame's row index could not be compared after validation.") from exc
    return True


def _same_members(rows, columns):
    try:
        return Counter(rows) == Counter(columns)
    except TypeError:
        remaining = list(columns)
        for row in rows:
            for i, candidate in enumerate(remaining):
                if row == candidate:
                    remaining.pop(i)
                    break
            else:
                return False
        return True


def _date_collision(keys, projected):
    """Does treating civil dates as midnight make distinct IDs coincide?"""
    try:
        return len(set(projected)) < len(set(keys))
    except TypeError:
        return any(key != keys[j] and projected[i] == projected[j]
                   for i, key in enumerate(keys) for j in range(i))


def fitted_kernel_axes(frame, shape):
    pd = modules.get('pandas')
    if pd is None or not isinstance(frame, pd.DataFrame):
        return None
    if (len(frame.index), len(frame.columns)) != shape:
        raise ValueError('KernelScaler row and column labels must match the converted kernel shape.')
    reader = _LabelKeys(pd)
    rows, columns = reader.axis(frame.index), reader.axis(frame.columns)
    if rows != columns:
        conflict = _same_members(rows, columns)
        if reader.has_date and not conflict:
            # At fit a civil-date convention can correspond to midnight instant
            # IDs on the other axis. Check that correspondence only at fit.
            projected = _LabelKeys(pd, project_dates=True)
            left, right = projected.axis(frame.index), projected.axis(frame.columns)
            if left == right:
                conflict = _date_collision(rows, left) or _date_collision(columns, right)
            else:
                conflict = _same_members(left, right)
        if conflict:
            raise ValueError('KernelScaler requires shared row and column labels in the same training order.')
    return rows, columns


def check_kernel_axes(frame, axes):
    pd = modules.get('pandas')
    if pd is not None and isinstance(frame, pd.DataFrame):
        reader = _LabelKeys(pd)
        for name, fitted, supplied in zip(('row', 'column'), axes, (frame.index, frame.columns)):
            if fitted != reader.axis(supplied):
                raise ValueError(f'KernelScaler {name} labels must match the fitted {name} labels in order.')
