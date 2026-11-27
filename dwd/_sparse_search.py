"""Preserve sparse pandas targets and features during search conversion and fold selection."""

from datetime import date, timedelta
from fractions import Fraction
from functools import lru_cache
from itertools import chain, combinations
from numbers import Integral
from sys import modules

import numpy as np

from ._validation import _boxed_sparse_scalars, _pandas_target_array, _temporal_label_key


@lru_cache(maxsize=16)
def _sparse_uint64_conversion_dtype(pd, dtype, fill_type, *, take):
    # Equal SparseDtypes can have differently typed fills and promote
    # differently. Include their type in the key. Probe two rows irrespective
    # of the size or density of the input.
    positions = pd.arrays.SparseArray([1, 0], fill_value=0).sp_index
    sample = pd.arrays.SparseArray._simple_new(np.array([2**53 + 1], dtype=dtype.subtype),
                                              positions, dtype)
    if take:
        selected = sample.take([1, 0], allow_fill=True)
        if selected.dtype.subtype.kind == 'O':
            # An object result can contain text produced by an intermediate
            # string cast. Inspect the position that started as an integer.
            return np.asarray(selected[1]).dtype
        return selected.dtype.subtype
    return np.asarray(sample).dtype


def _integer_values_lose_precision(stored, dtype):
    precision = np.finfo(dtype)
    bits = precision.nmant + 1
    signed = stored.dtype.kind == 'i'
    width = stored.dtype.itemsize * 8 - signed
    if bits >= width or not stored.size:
        return False
    if int(stored.max()) <= 2**bits and (not signed or int(stored.min()) >= -2**bits):
        return False
    with np.errstate(over='ignore', invalid='ignore'):
        floats = stored.astype(precision.dtype)
        # The upper endpoint of either integer range is outside a valid reverse cast.
        return bool(np.any(floats >= float(2**width)) or
                    not np.array_equal(stored, floats.astype(stored.dtype)))


def _conversion_loses_sparse_uint64(values, dtype):
    if dtype.kind in 'SUMm':
        return bool(values.npoints)
    if dtype.kind not in 'fc':
        return False
    precision = np.finfo(dtype)
    real_dtype = precision.dtype
    fill = values.fill_value
    if isinstance(fill, Integral):
        try:
            with np.errstate(over='ignore'):
                converted = real_dtype.type(fill)
            if not np.isfinite(converted) or int(converted) != int(fill):
                return True
        except OverflowError:
            return True
    return _integer_values_lose_precision(values.sp_values, dtype)


_TEMPORAL_LABEL_TYPES = (date, timedelta, np.datetime64, np.timedelta64)


def _sparse_label_scalar(value):
    if not isinstance(value, np.generic) or value.dtype.kind not in 'buifc':
        return value
    value = value.item()
    if isinstance(value, np.inexact) and not value.imag:
        # item() retains extended precision as a NumPy scalar. Its equality
        # can reject an exactly equal Decimal or Fraction. The binary ratio
        # preserves all of its significand, including on wider platforms.
        real = value.real
        return Fraction(*real.as_integer_ratio()) if np.isfinite(real) else float(real)
    return value


def _sparse_fill_changed(fill, observed, pd):
    if fill is observed:
        return False
    if isinstance(fill, np.void) or isinstance(observed, np.void):
        # NumPy cannot compare a byte record with an implicitly boxed bytes
        # or tuple label. Records that kept their dtype preserve raw payloads.
        if not (isinstance(fill, np.void) and isinstance(observed, np.void) and fill.dtype == observed.dtype):
            return True
        if fill.tobytes() == observed.tobytes():
            return False
        return bool(fill != observed)
    if isinstance(fill, pd.Interval) and isinstance(observed, pd.Interval):
        # Interval equality compares endpoints with NumPy's mixed arithmetic.
        # Compare each endpoint with the same precision as a standalone label.
        return (fill.closed != observed.closed or _sparse_fill_changed(fill.left, observed.left, pd)
                or _sparse_fill_changed(fill.right, observed.right, pd))
    actual = _sparse_label_scalar(observed)
    expected = _sparse_label_scalar(fill)
    if pd.isna(expected) or pd.isna(actual):
        return bool(pd.isna(expected)) != bool(pd.isna(actual))
    if isinstance(expected, _TEMPORAL_LABEL_TYPES) or isinstance(actual, _TEMPORAL_LABEL_TYPES):
        return (not isinstance(expected, _TEMPORAL_LABEL_TYPES) or not isinstance(actual, _TEMPORAL_LABEL_TYPES)
                or _temporal_label_key(expected, pd) != _temporal_label_key(actual, pd))
    if isinstance(actual, Integral) and isinstance(expected, (float, complex, np.inexact)):
        expected, actual = actual, expected
    if isinstance(expected, Integral) and isinstance(actual, (float, complex, np.inexact)):
        real = actual.real
        return (bool(actual.imag) or not np.isfinite(real) or real != np.trunc(real)
                or int(real) != int(expected))
    return actual != expected


def _sparse_uint64_fold_loses(values, pd):
    fill = values.fill_value
    if isinstance(fill, np.unsignedinteger) or not len(values):
        return False
    if not values.npoints:
        # With no stored entries pandas uses a separate take branch. Older
        # implementations cast the fill to the subtype, including -1 or NaN.
        try:
            with np.errstate(invalid='ignore', over='ignore'):
                actual = values.take([0], allow_fill=True)[0]
        except (OverflowError, TypeError, ValueError):
            return True
        return _sparse_fill_changed(fill, actual, pd)

    # Recompression drops rows comparing equal to the fill. NumPy's mixed
    # comparison can equate adjacent integers even when take kept uint64.
    real = fill.real if isinstance(fill, (complex, np.complexfloating)) and not fill.imag else fill
    if isinstance(real, (int, np.integer, float, np.floating)) and float(2**53) <= real <= float(2**64):
        stored = values.sp_values
        matches = stored[stored == fill]
        if matches.size and (int(real) == 2**64 or np.any(matches != np.uint64(int(real)))):
            return True
    if not values.sp_index.ngaps:
        return False
    taken = _sparse_uint64_conversion_dtype(pd, values.dtype, type(fill), take=True)
    return _conversion_loses_sparse_uint64(values, taken)


def _sparse_target_values_lose(values, pd, block_rows):
    if isinstance(values.fill_value, np.unsignedinteger):
        return False
    # Index, bare SparseArray and ArrayManager rows use positional takes that
    # preserve compressed entries. All carriers can undergo array conversion.
    loses = block_rows and _sparse_uint64_fold_loses(values, pd)
    if not loses:
        fill = values.fill_value
        # Recompression of a stored value equal to the fill can introduce
        # gaps. The fold's default conversion then promotes its other entries.
        gaps = values.sp_index.ngaps or (block_rows and isinstance(fill, (int, float, complex, np.number))
                                         and np.any(values.sp_values == fill))
        if gaps and not values.npoints:
            # For example, NumPy can truncate a long text fill to the print
            # width of uint64. One implicit element exercises the actual cast.
            loses = _sparse_fill_changed(fill, np.asarray(values[:1])[0], pd)
        elif gaps:
            converted = _sparse_uint64_conversion_dtype(pd, values.dtype, type(fill), take=False)
            loses = _conversion_loses_sparse_uint64(values, converted)
    return loses


def _sparse_frame_take_dtype(values, pd):
    if (not isinstance(values, pd.arrays.SparseArray) or values.dtype.subtype.kind not in 'buifcMm'
            or not values.sp_index.ngaps):
        return values.dtype
    if values.dtype.subtype.kind in 'Mm' and _native_temporal_target_exact(values, None, pd):
        return values.dtype
    # A nonempty positional fold can select both a stored value and a gap.
    # The all-gap case follows a separate take path on older pandas.
    if not values.npoints:
        return values.take([0], allow_fill=True).dtype
    positions = pd.arrays.SparseArray([1, 0], fill_value=0).sp_index
    sample = pd.arrays.SparseArray._simple_new(values.sp_values[:1], positions, values.dtype)
    return sample.take([1, 0], allow_fill=True).dtype


def _integer_probe_indices(stored):
    """Represent the occupied range and any integer that cannot survive binary64."""
    if not stored.size:
        return []
    low, high = np.argmin(stored), np.argmax(stored)
    if low == high:
        return [low]
    indices = [low, high]
    if int(stored[low]) < -(2**53) or int(stored[high]) > 2**53:
        with np.errstate(invalid='ignore', over='ignore'):
            rounded = stored.astype(np.float64)
            width = stored.dtype.itemsize * 8 - (stored.dtype.kind == 'i')
            changed = (rounded >= float(2**width)) | (rounded.astype(stored.dtype) != stored)
        if changed.any():
            indices.append(np.argmax(changed))
    return indices


def _has_sparse_levels(values, pd):
    return isinstance(values, pd.Categorical) and isinstance(values.categories.dtype, pd.SparseDtype)


def _native_temporal_target_exact(values, dtype, pd):
    # Native pandas units already box into Timestamp/Timedelta without
    # rescaling. A scalar's Python type alone does not identify its tick size.
    categorical = type(values) is pd.Categorical
    if categorical:
        if type(values.categories) is not pd.Index:
            return False
        backing = values.categories.array
    else:
        backing = values
    if type(backing) is not pd.arrays.SparseArray:
        return False
    native = backing.dtype.subtype
    fill = backing.fill_value
    return (native.kind in 'Mm' and native.isnative and type(fill) is native.type and fill.dtype == native
            and np.datetime_data(native) in (('s', 1), ('ms', 1), ('us', 1), ('ns', 1))
            and (dtype is None or dtype.kind == 'O' or dtype == native)
            and (not categorical or not len(values) or values.codes.min() >= 0))


def _distinct_boxed_labels(stored, pd):
    # Distinct immutable temporal boxes may carry equal ticks in different
    # units, zones or folds. Keep those representations separate. For other
    # scalar classes only collapse repeated references to the same object.
    unique = {}
    for identity, value in {id(v): v for v in stored}.items():
        kind = type(value)
        if kind is pd.Timestamp or kind is pd.Timedelta:
            unit = value.unit
            tick = value.value if unit == 'ns' else int(value.asm8.view('i8'))
            key = (kind, unit, tick, id(getattr(value, 'tz', None)), getattr(value, 'fold', None))
        elif kind is np.datetime64 or kind is np.timedelta64:
            key = (kind, value.dtype, int(value.view('i8')))
        else:
            key = identity
        unique.setdefault(key, value)
    return np.fromiter(unique.values(), dtype=object, count=len(unique))


def _exact_interval_endpoint_key(value):
    kind = type(value)
    if kind in (int, np.int64, np.uint64):
        integer = int(value)
        if -(2**63) <= integer < 2**63 and int(float(integer)) == integer:
            return kind, integer < 0, True
    elif kind in (float, np.float64) and -(2**53) <= value <= 2**53:
        return kind, value < 0, value.is_integer()
    return None


def _exact_numeric_interval_sample(sample, pd):
    # Pandas infers each side separately. Group endpoints only after checking
    # each actual integer for exact binary64 promotion. Keep closure, sign,
    # type and fractional sides distinct when testing a real pandas take.
    groups = {}
    for label in sample:
        if type(label) is str:
            key = str
        elif type(label) is pd.Interval:
            left = _exact_interval_endpoint_key(label.left)
            right = _exact_interval_endpoint_key(label.right)
            if left is None or right is None:
                return sample
            key = label.closed, left, right
        else:
            return sample
        groups.setdefault(key, label)
    return np.fromiter(groups.values(), dtype=object, count=len(groups))


def _frame_numeric_probe(values, pd, *, retain_rows=False):
    """Small native extension array with observed values, sparse fills and missing labels."""
    if isinstance(values, pd.arrays.SparseArray):
        stored = values.sp_values
        fill = values.fill_value
        if stored.dtype.kind in 'iu':
            sample = stored[_integer_probe_indices(stored)]
        elif stored.dtype.kind in 'Mm':
            # Unit conversion can round an interior tick even if the extrema
            # are exact. Retain each distinct stored label and one actual gap.
            sample = np.unique(stored)
        elif stored.dtype.kind == 'O':
            # A mixed fold can keep its labels boxed while a homogeneous
            # selection coerces temporal values or interval endpoints.
            inferred_boxes = _TEMPORAL_LABEL_TYPES + (pd.Interval,)
            if not isinstance(fill, inferred_boxes) and not any(isinstance(v, inferred_boxes) for v in stored):
                return None
            sample = stored if retain_rows else _distinct_boxed_labels(stored, pd)
            if not retain_rows and type(fill) in (float, np.float64) and np.isnan(fill):
                sample = _exact_numeric_interval_sample(sample, pd)
        elif stored.dtype.kind in 'bfc':
            # An integral floating fill can narrow to the stored dtype.
            # A text fill can turn a numerical payload into text on take.
            sample = stored[:1]
            if stored.size:
                indices = [np.argmax(~np.isnan(stored))]
                if stored.dtype.kind == 'c':
                    indices.append(np.argmax(stored.imag != 0))
                if stored.dtype.kind in 'fc' and np.finfo(stored.dtype).nmant > 52:
                    narrow = np.float64 if stored.dtype.kind == 'f' else np.complex128
                    with np.errstate(invalid='ignore', over='ignore'):
                        changed = (stored != stored.astype(narrow)) & ~np.isnan(stored)
                    if changed.any():
                        indices.append(np.argmax(changed))
                sample = stored[indices]
        elif isinstance(fill, _TEMPORAL_LABEL_TYPES):
            # Legacy pandas also allows a temporal fill on byte-record and
            # other storage. Exercise its actual take and scalar boxing.
            sample = stored[:1]
        else:
            return None
        if (stored.dtype.kind in 'buifc' and not isinstance(fill, np.timedelta64)
                and isinstance(fill, (int, float, complex, np.number)) and stored.size):
            # Recompression can absorb an adjacent integer comparing equal
            # to a floating fill or introduce a gap at an explicit fill.
            matches = stored[stored == fill]
            if matches.size:
                sample = np.append(sample, [matches.min(), matches.max()]).astype(stored.dtype, copy=False)
        mask = np.ones(len(sample) + bool(values.sp_index.ngaps), dtype=bool)
        mask[len(sample):] = False
        positions = pd.arrays.SparseArray(mask, fill_value=False).sp_index
        return pd.arrays.SparseArray._simple_new(sample, positions, values.dtype)
    if isinstance(values, pd.Categorical):
        if isinstance(values.categories.dtype, pd.SparseDtype):
            # Keep the actual dictionary and each observed code, including -1.
            # Taking the sparse levels into a dense array can round the very
            # values we need as our reference. Scalar lookup stays exact.
            codes = np.unique(values.codes)
            levels = values.categories.array
            # A boxed level can itself carry numeric data, e.g. the endpoints
            # of an interval. Other backings can contain a numeric fill.
            # Even a point-only take can consult a temporal fill when pandas
            # recompresses its result. Only observed codes enter the probe.
            if (levels.dtype.subtype.kind not in 'buifcOMm' and not isinstance(levels.fill_value, _TEMPORAL_LABEL_TYPES)
                    and not any(pd.api.types.is_number(levels[int(code)]) for code in codes if code >= 0)):
                return None
            return pd.Categorical.from_codes(codes, dtype=values.dtype)
        if values.categories.dtype.kind not in 'iu':
            return None
        codes = np.unique(values.codes)
        used = codes[codes >= 0]
        native = getattr(values.categories.dtype, 'numpy_dtype', values.categories.dtype)
        labels = values.categories.take(used).to_numpy(dtype=native)
        sample = used[_integer_probe_indices(labels)]
        if len(used) < len(codes):
            sample = np.append(sample, -1)
        return pd.Categorical.from_codes(sample, dtype=values.dtype)
    if isinstance(values, pd.arrays.IntegerArray):
        placed = values.dropna()
        native = placed.to_numpy(dtype=values.dtype.numpy_dtype)
        sample = _integer_probe_indices(native)
        if len(placed) < len(values):
            sample.append(-1)
        return placed.take(np.asarray(sample, dtype=np.intp), allow_fill=True)
    return None


def _object_point_subsets(points, scalars, pd):
    # Inference on a mixed object array can leave it boxed, but convert a
    # homogeneous fold to a temporal, period or interval array. Infer the
    # native dtype of each observed scalar. This retains metadata such as
    # time zones, units, interval closure and endpoint dtype.
    if len(points) < 2 or pd.api.types.infer_dtype(scalars) in (
            'integer', 'floating', 'mixed-integer-float', 'complex', 'boolean', 'decimal', 'string', 'bytes'):
        return
    by_dtype = {}
    by_step = {}
    ordinary_units = {}
    multiplied_units = {}
    for i, row in enumerate(points):
        try:
            dtype = pd.array(scalars[i:i + 1]).dtype
        except (OverflowError, ValueError, TypeError):
            # Some boxed labels do not have a native extension dtype.
            dtype = type(scalars[i])
        scalar = scalars[i]
        # Pandas may infer the same native dtype from different NumPy tick
        # units. Keep those units distinct when checking dtype promotion.
        unit = None
        if isinstance(scalar, (np.datetime64, np.timedelta64)):
            base, step = np.datetime_data(scalar.dtype)
            unit = (scalar.dtype.kind, base)
            by_step.setdefault((dtype, unit), {}).setdefault(step, []).append(row)
            (ordinary_units if step == 1 else multiplied_units).setdefault(unit, []).append(row)
        elif isinstance(scalar, _TEMPORAL_LABEL_TYPES):
            kind = 'm' if isinstance(scalar, timedelta) else 'M'
            ordinary_units.setdefault((kind, dtype), []).append(row)
        raw = scalar.asm8 if isinstance(scalar, (pd.Timestamp, pd.Timedelta)) else scalar
        by_dtype.setdefault((dtype, unit, _time_range_band(raw)), []).append(row)
    # A multiplied unit can stay boxed when it leads a selection, yet
    # normalize incorrectly after an ordinary tick starts native inference.
    # Pair unit families in either order, irrespective of multiplier count.
    for (kind, _), ordinary in ordinary_units.items():
        for (other_kind, _), multiplied in multiplied_units.items():
            if other_kind == kind:
                yield np.asarray(ordinary + multiplied)
                yield np.asarray(multiplied + ordinary)
    # Within one unit and inferred dtype, the step multiplies each scalar's
    # tick count. Check the pooled values and each observed step individually;
    # pairing every multiplier would repeat the same dtype promotion.
    for steps in by_step.values():
        if len(steps) > 1:
            for rows in steps.values():
                yield np.asarray(rows)
    if len(by_dtype) < 2:
        return
    for rows in by_dtype.values():
        yield np.asarray(rows)
    # Two compatible dtypes can also promote one another. For example,
    # integer and floating endpoints with the same interval closure can form
    # a floating IntervalArray, even when a third label prevents inference.
    families = {}
    for (dtype, _, _), rows in by_dtype.items():
        family = (type(dtype), getattr(dtype, 'closed', None), str(getattr(dtype, 'tz', '')),
                  getattr(dtype, 'freq', None))
        families.setdefault(family, []).append(rows)
    for groups in families.values():
        if len(groups) > 2 and sum(map(len, groups)) < len(points):
            yield np.concatenate(groups)
        for a, b in combinations(groups, 2):
            if len(a) + len(b) < len(points):
                yield np.asarray(a + b)


def _interval_endpoint_group(value, pd):
    if isinstance(value, (pd.Timestamp, pd.Timedelta)):
        zone = getattr(value, 'tz', None)
        if zone is not None:
            from pandas._libs.tslibs.timezones import get_timezone
            zone = get_timezone(zone)
            try:
                hash(zone)
            except TypeError:
                zone = id(value.tz)
        return type(value), value.unit, _time_range_band(value.asm8), zone
    if isinstance(value, Integral):
        # Negative, signed-range, unsigned-range and oversized Python integers
        # follow distinct pandas inference paths. Keep the original scalar type.
        n = int(value)
        if n < -(2**63) or n >= 2**64:
            # A group can stay boxed even if gathering its largest endpoint
            # alone would overflow. Probe that conversion class separately.
            try:
                float(n)
            except OverflowError:
                return type(value), n < 0, 'float-overflow'
        return type(value), n < 0, n < -(2**63), n >= 2**63, n >= 2**64
    return type(value)


def _interval_selections(points, scalars, optional, pd):
    # Pandas infers one interval closure at a time. A float endpoint, or a
    # missing row on its own, can promote an entire integer endpoint array.
    # Group by representations, not by distinct label values; exercise all
    # values in a group together so that interior inexact values are checked.
    by_closure = {}
    missing = {}
    for origin, (rows, labels) in enumerate([(points, scalars), *optional]):
        for row, label in zip(rows, labels):
            if isinstance(label, pd.Interval):
                group = (origin, _interval_endpoint_group(label.left, pd), _interval_endpoint_group(label.right, pd))
                by_closure.setdefault(label.closed, {}).setdefault(group, []).append(row)
            elif pd.api.types.is_scalar(label) and pd.isna(label):
                missing.setdefault((origin, type(label)), []).append(row)
    for groups in by_closure.values():
        for rows in groups.values():
            yield np.asarray(rows)
            for absent in missing.values():
                yield np.asarray(rows + absent)
                yield np.asarray(absent + rows)
        for first, second in combinations(groups.values(), 2):
            yield np.asarray(first + second)
            yield np.asarray(second + first)


def _object_point_selections(points, scalars, optional, pd):
    has_intervals = (any(isinstance(v, pd.Interval) for v in scalars)
                     or any(isinstance(labels[0], pd.Interval) for _, labels in optional))
    if has_intervals:
        yield from _interval_selections(points, scalars, optional, pd)
        intervals = np.fromiter((isinstance(v, pd.Interval) for v in scalars), dtype=bool, count=len(points))
        points, scalars = points[~intervals], scalars[~intervals]
    other_rows = [rows for rows, _ in optional]
    subsets = _object_point_subsets(points, scalars, pd)
    if has_intervals and len(points):
        subsets = chain((points,), subsets)
    for rows in subsets:
        yield rows
        for n in range(1, len(other_rows) + 1):
            for other in combinations(other_rows, n):
                yield np.concatenate((rows, *other))


def _sparse_category_subsets(sample, pd):
    # Converting categorical codes takes stored levels, dictionary gaps and
    # missing codes (-1) down different pandas promotion paths. One of each
    # observed code covers repetitions. Exercise folds that omit a group.
    codes = sample.codes
    valid = np.flatnonzero(codes >= 0)
    levels = sample.categories.array
    locations = levels.sp_index.lookup_array(codes[valid].astype(np.int32))
    stored = locations >= 0
    points = valid[stored]
    gaps = valid[~stored]
    missing = np.flatnonzero(codes < 0)
    groups = [rows for rows in (points, gaps, missing) if len(rows)]
    for size in range(1, len(groups)):
        for chosen in combinations(groups, size):
            yield np.concatenate(chosen)
    if levels.dtype.subtype.kind == 'O' and len(points) > 1:
        # Vary the dictionary gap and the missing code independently for
        # each distinct inference path. There is at most one of each.
        optional = [(rows, [sample[rows[0]]]) for rows in (gaps, missing) if len(rows)]
        yield from _object_point_selections(points, levels.sp_values[locations[stored]], optional, pd)


def _temporal_frame_values(converted, dtype):
    # DataFrame._values wraps the interleaved array, normalizing its tick unit.
    from pandas.core.construction import ensure_wrapped_if_datetimelike
    return np.asarray(ensure_wrapped_if_datetimelike(np.asarray(converted, dtype=dtype)))


def _object_temporal_fold_loses(frame, values, positions, pd, risk):
    # A homogeneous selection from boxed sparse points may infer native time
    # storage. If all columns can do this, the frame's output depends on the
    # same selection in its companions, not just their parent dtypes.
    stored = values.sp_index.to_int_index().indices
    rows = stored[positions[positions < len(stored)]]
    if np.any(positions == len(stored)):
        rows = np.concatenate((rows, np.setdiff1d(np.arange(len(values)), stored, assume_unique=True)))
    if risk is not None and not risk[rows].any():
        return False
    return _temporal_rows_lose(frame, rows, pd)


def _temporal_rows_lose(frame, rows, pd):
    if len(rows) and len(rows) == len(frame) and np.array_equal(rows, np.arange(len(frame))):
        # pandas may shallow-copy an identity take without selecting any
        # sparse values. Repeat the last row to force the gather while
        # preserving every observed value and their order of inference.
        rows = np.append(rows, rows[-1])
    folded = frame.take(rows)
    converted = np.asarray(folded)
    for i, row in enumerate(rows):
        for j in range(frame.shape[1]):
            expected = frame.iat[row, j]
            if (_sparse_fill_changed(expected, folded.iat[i, j], pd)
                    or _sparse_fill_changed(expected, converted[i, j], pd)):
                return True
    return False


_SEARCH_TIME_UNITS = {'s': 10**9, 'ms': 10**6, 'us': 1000, 'ns': 1}


def _time_range_band(value):
    # Values of one unit can land on different sides of a native cast
    # boundary, causing pandas to keep only some selections boxed.
    if not isinstance(value, (np.datetime64, np.timedelta64)):
        return None
    unit, step = np.datetime_data(value.dtype)
    if step != 1 or unit not in _SEARCH_TIME_UNITS or np.isnat(value):
        return None
    ticks = abs(int(value.view('i8'))) * _SEARCH_TIME_UNITS[unit]
    for scale in (1, 1000, 10**6, 10**9):
        if ticks <= (2**63 - 1) * scale:
            return scale


def _standard_time_class(value, pd):
    if type(value) in (str, np.str_):
        return 'text', None, 0
    if (value is None or value is pd.NaT or value is pd.NA
            or (type(value) in (float, np.float64) and np.isnan(value))):
        return 'missing', None, 0
    if type(value) in (pd.Timestamp, pd.Timedelta):
        if getattr(value, 'tz', None) is not None:
            return None
        raw = value.asm8
    elif type(value) in (np.datetime64, np.timedelta64):
        raw = value
    else:
        return None
    if np.isnat(raw):
        return 'missing', None, 0
    unit, step = np.datetime_data(raw.dtype)
    if step != 1 or unit not in _SEARCH_TIME_UNITS:
        return None
    return raw.dtype.kind, unit, _time_range_band(raw)


def _standard_time_states(sample, classes, pd):
    # Within standard units the dtype depends on the resolutions present.
    # Test local choices of units, a gap, a string and a missing scalar.
    # Their number is independent of the number of other target columns.
    groups = {}
    for i, (kind, unit, _) in enumerate(classes):
        groups.setdefault((kind, unit, type(sample[i]), i == sample.npoints), []).append(i)
    # A native resolution is governed by the finest participating unit and
    # pandas' normalization of the leading scalar. Check each such pair
    # and the complete time group. Text, a stored missing value and the
    # one actual gap are separate conversion branches.
    times = tuple(g for g in groups if g[0] in ('M', 'm') and not g[-1])
    other = tuple(g for g in groups if g not in times)
    if len(other) > 3:
        return None
    time_groups = [(), *((g,) for g in times), *combinations(times, 2)]
    if len(times) > 2:
        time_groups.append(times)
    states = {}
    for extra in chain.from_iterable(combinations(other, n) for n in range(len(other) + 1)):
        for points in time_groups:
            group = points + extra
            if not group:
                continue
            state = frozenset(key[0] for key in group)
            dtypes, bad_casts = states.setdefault(state, (set(), set()))
            # Exercise each leading representation, including NumPy and
            # pandas boxes of the same unit and a possible leading gap.
            for start in range(len(group)):
                rows = [i for key in group[start:] + group[:start] for i in groups[key]]
                expected = [sample[i] for i in rows]
                selected = sample.take(rows, allow_fill=True)
                if any(_sparse_fill_changed(x, selected[i], pd) for i, x in enumerate(expected)):
                    return None
                dtypes.add(selected.dtype)
                if 'object' not in bad_casts:
                    converted = np.asarray(selected.astype(object))
                    if any(_sparse_fill_changed(x, y, pd) for x, y in zip(expected, converted)):
                        bad_casts.add('object')
                native = selected.dtype.subtype
                if native.kind in 'Mm' and selected.sp_index.ngaps:
                    base, step = np.datetime_data(native)
                    if step != 1 or base not in _SEARCH_TIME_UNITS:
                        return None
                    for unit, scale in _SEARCH_TIME_UNITS.items():
                        if scale <= _SEARCH_TIME_UNITS[base] and unit not in bad_casts:
                            try:
                                converted = selected.to_numpy(dtype=np.dtype(f'{native.kind}8[{unit}]'))
                            except (ValueError, TypeError, OverflowError):
                                bad_casts.add(unit)
                            else:
                                if any(_sparse_fill_changed(x, y, pd) for x, y in zip(expected, converted)):
                                    bad_casts.add(unit)
    return states


def _standard_time_frame_risks(arrays, probes, pd):
    # Native interleaving either boxes these columns or uses the finest of
    # their selected temporal resolutions. In-range ticks cannot round or
    # overflow on widening. A text marker prevents a native temporal frame
    # whenever its row is selected.
    from pandas.core.internals.managers import ensure_np_dtype, interleaved_dtype
    columns = []
    fixed = []
    common_kind = set()
    risky = blocked = missing = layout = None
    aligned = True
    gaps = False
    bands = []
    boxed_bands = []
    fixed_units = set()
    for column, values in enumerate(arrays):
        if type(values) is pd.arrays.SparseArray and values.dtype.subtype.kind == 'O':
            sample = probes.get(column)
            fill = _standard_time_class(values.fill_value, pd)
            if sample is None or (fill is None and (values.sp_index.ngaps or type(values.fill_value) not in (int, bool, float))):
                return None
            classes = [_standard_time_class(sample[i], pd) for i in range(len(sample))]
            if any(c is None for c in classes):
                return None
            common_kind.update(c[0] for c in classes if c[0] in ('M', 'm'))
            if any(c[2] > 1 for c in classes):
                # Check positions only when an observed value could overflow.
                placed = values.sp_index.to_int_index().indices
                limits = np.full(len(values), fill[2] if values.sp_index.ngaps else 0, dtype=np.int32)
                points = values.sp_values
                by_id = {id(x): x for x in points}
                by_id = {i: _standard_time_class(x, pd)[2] for i, x in by_id.items()}
                limits[placed] = np.fromiter((by_id[id(x)] for x in points), dtype=np.int32, count=len(placed))
                bands.append(limits)
                boxed_bands.append(limits)
            columns.append((values, sample, classes))
            gaps |= (bool(values.sp_index.ngaps) or fill is None or fill[0] != 'missing'
                     or any(c[0] == 'missing' for c in classes))
        else:
            if type(values) in (pd.arrays.DatetimeArray, pd.arrays.TimedeltaArray):
                raw = np.asarray(values)
            elif (type(values) is pd.Categorical and type(values.categories) in (pd.DatetimeIndex, pd.TimedeltaIndex)
                  and not (values.codes < 0).any()):
                raw = values.categories.to_numpy()[values.codes]
            else:
                return None
            if raw.dtype.kind not in 'Mm':
                return None
            unit, step = np.datetime_data(raw.dtype)
            if step != 1 or unit not in _SEARCH_TIME_UNITS or np.isnat(raw).any():
                return None
            common_kind.add(raw.dtype.kind)
            fixed_units.add(unit)
            fixed.append(values.dtype)
            ticks = raw.view('i8')
            limit = (2**63 - 1) // _SEARCH_TIME_UNITS[unit]
            far = ((ticks < -limit) | (ticks > limit)).reshape(-1, raw.shape[-1]).any(axis=0)
            if far.any():
                limits = np.where(far, 1000, 1)
                for scale in (1000, 10**6):
                    limit = min(2**63 - 1, (2**63 - 1) * scale // _SEARCH_TIME_UNITS[unit])
                    above = ((ticks < -limit) | (ticks > limit)).reshape(-1, raw.shape[-1]).any(axis=0)
                    limits[above] = scale * 1000
                bands.append(limits)
    if len(common_kind) != 1:
        return None
    if bands:
        largest = np.maximum.reduce(bands)
        risky = largest > 1
        if not gaps and len(boxed_bands) == len(columns):
            # To interleave at a given unit, at least one selected column
            # must supply that native unit. It includes this row, so its
            # own scalar must fit. An all-distant row cannot supply ns
            # just because some other row has an in-range scalar.
            smallest = np.minimum.reduce(boxed_bands)
            risky.fill(False)
            for unit, scale in _SEARCH_TIME_UNITS.items():
                if unit in fixed_units:
                    risky |= largest > scale
                else:
                    risky |= (largest > scale) & (smallest <= scale)
    if risky is not None or gaps:
        for values, _, _ in columns:
            # 0=time, 1=text, 2=missing. Gaps occupy their actual positions.
            def code(x):
                return 1 if type(x) in (str, np.str_) else 2 if pd.isna(x) else 0
            labels = np.full(len(values), code(values.fill_value), dtype=np.uint8)
            labels[values.sp_index.to_int_index().indices] = np.fromiter(
                (code(x) for x in values.sp_values), dtype=np.uint8, count=values.npoints)
            blocked = labels == 1 if blocked is None else blocked | (labels == 1)
            missing = labels == 2 if missing is None else missing | (labels == 2)
            if layout is None:
                layout = labels
            else:
                aligned &= np.array_equal(layout, labels)
        if risky is not None:
            risky &= ~blocked
    if risky is None:
        risky = np.zeros(len(columns[0][0]), dtype=bool)
    if not gaps and not risky.any():
        # Row alignment and native promotion have already been checked.
        # Only the synthetic sparse columns need a take and an object cast.
        # Reuse small, gap-free probes with identical metadata and ordered
        # object references. The probes own those references throughout.
        seen = set()
        for values, sample, _ in columns:
            if len(columns) > 1 and len(sample) <= 16 and type(sample.dtype) is pd.SparseDtype:
                key = (id(sample.dtype.subtype), id(sample.fill_value), tuple(map(id, sample.sp_values)))
                if key in seen:
                    continue
                seen.add(key)
            if _frame_conversion_loses([values], {0: sample}, np.dtype(object), pd, True, take=True):
                return None
        return risky

    # With aligned markers every column sees the same kinds of rows. For
    # example an older pandas can mishandle boxing a duration and a gap,
    # while the actual frame is native for every selection of that kind.
    summaries = []
    try:
        for _, sample, classes in columns:
            # Local inference can differ for two scalars of the same
            # representation on opposite sides of a resolution limit.
            # Pooling them would hide singleton or missing-plus-point takes.
            ranges = {}
            for i, (kind, unit, band) in enumerate(classes):
                if kind in ('M', 'm'):
                    if ranges.setdefault((type(sample[i]), unit), band) != band:
                        return None
            states = _standard_time_states(sample, classes, pd)
            if states is None:
                return None
            summaries.append(states)
        units = fixed_units.copy()
        for states in summaries:
            for choices, _ in states.values():
                for dtype in choices:
                    if dtype.subtype.kind in 'Mm':
                        base, step = np.datetime_data(dtype.subtype)
                        if step != 1 or base not in _SEARCH_TIME_UNITS:
                            return None
                        units.add(base)
        if risky.any() and 'ns' not in units:
            scale = min((_SEARCH_TIME_UNITS[u] for u in units), default=None)
            if scale is None:
                risky.fill(False)
            else:
                risky &= largest > scale
        for state in set().union(*(s.keys() for s in summaries)):
            options = [s[state] for s in summaries if state in s]
            if any(bad & units for _, bad in options):
                return None
            if any('object' in bad for _, bad in options):
                if aligned and len(options) == len(summaries):
                    dtypes = fixed + [d for choices, _ in options for d in choices]
                    if ensure_np_dtype(interleaved_dtype(dtypes)).kind in common_kind:
                        continue
                if 'missing' not in state:
                    return None
                risky |= missing
    except (ValueError, TypeError, OverflowError, NotImplementedError):
        return None
    return risky


def _joint_temporal_selections(boxed, kinds, pd, risk=None):
    # Only jointly compatible rows can yield a native temporal frame. A
    # string in either of two boxed columns can hide their intersection.
    # Group observed combinations of scalar metadata, then pool compatible
    # rows to exercise promotion across output resolutions.
    groups = {}
    compatible = {kind: {} for kind in kinds}
    anchor = int(np.argmax(risk)) if risk is not None and np.count_nonzero(risk) == 1 else None
    for row in range(len(boxed[0])):
        signature = []
        possible = set(kinds)
        for values in boxed:
            scalar = values[row]
            if isinstance(scalar, _TEMPORAL_LABEL_TYPES) and not pd.isna(scalar):
                kind = 'm' if isinstance(scalar, (timedelta, np.timedelta64)) else 'M'
                possible.intersection_update((kind,))
                native = scalar.asm8 if isinstance(scalar, (pd.Timestamp, pd.Timedelta)) else scalar
                unit = None
                if isinstance(native, np.generic):
                    base, step = np.datetime_data(native.dtype)
                    # Different multipliers are tested within their source
                    # column. They share this branch of frame inference.
                    unit = base, step == 1
                signature.append((type(scalar), unit, _time_range_band(native), id(getattr(scalar, 'tzinfo', None)),
                                  values.sp_index.lookup(row) < 0))
            elif pd.api.types.is_scalar(scalar) and pd.isna(scalar):
                signature.append((type(scalar), getattr(scalar, 'dtype', None), values.sp_index.lookup(row) < 0))
            else:
                possible.clear()
            if not possible:
                break
        if possible:
            key = tuple(signature)
            if anchor is not None and row != anchor and key not in groups:
                # A single risky row and the first member of each compatible
                # class can show a loss before the full groups are collected.
                yield [anchor, row]
                yield [row, anchor]
            rows = groups.setdefault(key, [])
            rows.append(row)
            for kind in possible:
                compatible[kind][key] = rows
    priorities = {key for key, rows in groups.items() if risk is None or risk[rows].any()}
    for key, rows in groups.items():
        if key in priorities:
            yield rows
    for kind, signatures in compatible.items():
        if len(signatures) < 2:
            continue
        # One row class can supply a fine resolution and another an
        # out-of-range value. A third class (a Python date, for example)
        # can keep their pooled frame boxed. Exercise each observed pair.
        primary = [rows for key, rows in signatures.items() if key in priorities]
        others = [rows for key, rows in signatures.items() if key not in priorities]
        for first, second in chain(((a, b) for a in primary for b in others), combinations(primary, 2)):
            yield first + second
            yield second + first
        if primary and len(signatures) > 2:
            yield [row for rows in signatures.values() for row in rows]
            # Missing-only columns can require more than two row classes to
            # infer a temporal frame. Pool all classes that select the native
            # family on this pandas version or supply a missing scalar.
            native_rows = [rows for rows in signatures.values()
                           if all(pd.isna(v[rows[0]]) or v.take(rows, allow_fill=True).dtype.subtype.kind == kind
                                  for v in boxed)]
            if 2 < len(native_rows) < len(signatures):
                yield [row for rows in native_rows for row in rows]


def _frame_conversion_loses(arrays, probes, dtype, pd, block_rows, *, take=False, temporal_frame=None, risk=None):
    boxed = dtype is not None and dtype.kind == 'O'
    for column, values in enumerate(arrays):
        if (boxed and type(values) is pd.Categorical
                and type(values.categories) is pd.Index and type(values.categories.array) is pd.arrays.SparseArray
                and values.categories.dtype.subtype.kind == 'O' and not values.categories.array.sp_index.ngaps):
            # astype(object) casts the dictionary before indexing its codes.
            # A gap-free native object dictionary is already that exact array.
            continue
        if _native_temporal_target_exact(values, dtype, pd):
            continue
        if (temporal_frame is not None and isinstance(values, pd.arrays.SparseArray)
                and values.dtype.subtype.kind == 'O'):
            sample = _frame_numeric_probe(values, pd, retain_rows=True)
        else:
            if column not in probes:
                probes[column] = _frame_numeric_probe(values, pd)
            sample = probes[column]
        if (boxed and type(values) is pd.arrays.SparseArray and values.dtype.subtype == np.int64
                and type(sample.fill_value) in (float, np.float64) and sample.fill_value == 0
                and not _integer_values_lose_precision(sample.sp_values, np.dtype('float64'))):
            # This take/boxing path can widen to binary64. A zero fill is
            # exact and the integer probe includes any nonrepresentable ID.
            continue
        if sample is not None and len(sample):
            original_scalars = _boxed_sparse_scalars(sample, pd)
            rows = np.arange(len(sample))
            selections = [rows]
            if take and isinstance(sample, pd.arrays.SparseArray):
                # The probe stores its points first and its one gap last.
                # When a fold selects only points, pandas can recompress at
                # the original subtype. Including a gap can promote them
                # before recompression. Take each selection from the same
                # parent so the all-gap take follows its actual pandas path.
                points, gap = rows[:sample.npoints], rows[sample.npoints:]
                if len(points) and len(gap):
                    selections.extend((points, gap))
                if block_rows and sample.dtype.subtype.kind == 'O':
                    selections = chain(selections, _object_point_selections(
                        points, sample.sp_values, [(gap, [sample.fill_value])] if len(gap) else [], pd))
            elif take and isinstance(sample, pd.Categorical) and isinstance(sample.categories.dtype, pd.SparseDtype):
                selections = chain(selections, _sparse_category_subsets(sample, pd))
            for positions in selections:
                try:
                    if (temporal_frame is not None and isinstance(sample, pd.arrays.SparseArray)
                            and sample.dtype.subtype.kind == 'O'):
                        if _object_temporal_fold_loses(temporal_frame, values, positions, pd, risk):
                            return True
                        continue
                    selected = sample.take(positions, allow_fill=block_rows) if take else sample
                    # These are the two interleaving paths pandas uses for an
                    # extension block. astype(object) and bare np.asarray can
                    # have different intermediate precision on the same version.
                    with np.errstate(invalid='ignore', over='ignore'):
                        if dtype is None:  # The vector's default array conversion.
                            converted = np.asarray(selected)
                        else:
                            converted = (np.asarray(selected.astype(dtype)) if dtype.kind == 'O' or not block_rows
                                         else selected.to_numpy(dtype=dtype))
                            if dtype.kind in 'Mm':
                                converted = _temporal_frame_values(converted, dtype)
                except (ValueError, TypeError, OverflowError, NotImplementedError):
                    return True
                selected_scalars = _boxed_sparse_scalars(selected, pd) if take else original_scalars
                for i, position in enumerate(positions):
                    expected = original_scalars[position]
                    if ((take and _sparse_fill_changed(expected, selected_scalars[i], pd))
                            or _sparse_fill_changed(expected, converted[i], pd)):
                        return True
        elif (isinstance(values, np.ndarray) and dtype.kind in 'fc' and values.dtype.kind in 'iu'
              and _integer_values_lose_precision(values, dtype)):
            return True
        elif (dtype is not None and dtype.kind in 'Mm' and values.dtype != dtype
              and (isinstance(values, (pd.arrays.DatetimeArray, pd.arrays.TimedeltaArray))
                   or (isinstance(values, pd.Categorical) and values.categories.dtype.kind in 'Mm'))):
            # A finer common dtype can overflow a dense companion's ticks.
            original = np.asarray(values)
            try:
                converted = _temporal_frame_values(values.to_numpy(dtype=dtype), dtype)
                if not np.array_equal(original.view('i8'), converted.astype(original.dtype).view('i8')):
                    return True
            except (ValueError, TypeError, OverflowError):
                return True
    return False


def _masks_float_promotion(dtype):
    return dtype.kind not in 'uibfc' or (dtype.kind in 'fc' and np.finfo(dtype).nmant >= 63)


def _boxed_frame_can_infer_time(boxed, pd):
    has_time = False
    for values in boxed:
        fill = values.fill_value
        if ((values.sp_index.ngaps and isinstance(fill, _TEMPORAL_LABEL_TYPES))
                or any(isinstance(v, _TEMPORAL_LABEL_TYPES) for v in values.sp_values)):
            has_time = True
        elif not ((values.sp_index.ngaps and pd.api.types.is_scalar(fill) and pd.isna(fill))
                  or pd.isna(values.sp_values).any()):
            # Every selection contains a non-temporal, non-missing label.
            return False
    return has_time


def _multioutput_sparse_target_loses(frame, pd):
    manager = frame._mgr
    block_rows = getattr(manager, 'blocks', None) is not None
    if block_rows and not manager.any_extension_types:
        return False
    arrays = manager.arrays
    if not any((isinstance(v, pd.arrays.SparseArray)
                and (v.dtype.subtype.kind in 'buifcMmO' or isinstance(v.fill_value, _TEMPORAL_LABEL_TYPES)))
               or _has_sparse_levels(v, pd)
               for v in arrays):
        return False
    # Matching native dtypes for all values and fills need no promotion on
    # take or frame conversion. Check this without reading any observation.
    native = getattr(arrays[0].dtype, 'subtype', arrays[0].dtype)
    if isinstance(native, np.dtype) and native.kind in 'buifc' and native.isnative and all(
            (type(v) is np.ndarray and v.dtype == native)
            or (type(v) is pd.arrays.SparseArray and v.dtype.subtype == native
                and type(v.fill_value) is native.type) for v in arrays):
        return False
    # Use the dtype operations pandas uses for a multi-block frame. This
    # avoids converting unrelated target data or copying DataFrame metadata.
    from pandas.core.internals.managers import ensure_np_dtype, interleaved_dtype
    original = [v.dtype for v in arrays]
    probes = {}
    try:
        common = ensure_np_dtype(interleaved_dtype(original))
    except (ValueError, TypeError, OverflowError, NotImplementedError):
        # The frame itself uses this operation before converting any column.
        return True
    if _frame_conversion_loses(arrays, probes, common, pd, block_rows):
        return True
    if not block_rows:
        # ArrayManager takes preserve storage and dtype, but a fold's
        # categorical conversion can depend on which codes it contains.
        return _frame_conversion_loses(arrays, probes, common, pd, False, take=True)
    selected = [_sparse_frame_take_dtype(v, pd) for v in arrays]
    folded = common if selected == original else ensure_np_dtype(interleaved_dtype(selected))
    temporal_frame = None
    risk = None
    boxed = {i: v for i, v in enumerate(arrays)
             if isinstance(v, pd.arrays.SparseArray) and v.dtype.subtype.kind == 'O'}
    if any(probes.get(i) is not None for i in boxed):
        kinds = []
        for kind in 'Mm':
            native = pd.SparseDtype(f'{kind}8[ns]')
            dtypes = [native if i in boxed else d for i, d in enumerate(selected)]
            if ensure_np_dtype(interleaved_dtype(dtypes)).kind == kind:
                kinds.append(kind)
        if kinds and _boxed_frame_can_infer_time(boxed.values(), pd):
            risk = _standard_time_frame_risks(arrays, probes, pd)
            if risk is not None and not risk.any():
                return False
            temporal_frame = pd.DataFrame(frame, copy=False)
            if len(boxed) > 1:
                try:
                    for rows in _joint_temporal_selections(list(boxed.values()), kinds, pd, risk):
                        if _temporal_rows_lose(temporal_frame, rows, pd):
                            return True
                except (ValueError, TypeError, OverflowError, NotImplementedError):
                    return True
    if _frame_conversion_loses(arrays, probes, folded, pd, block_rows, take=True, temporal_frame=temporal_frame, risk=risk):
        return True
    if not _masks_float_promotion(folded):
        return False
    # A fold can omit every gap that introduces object or extended precision
    # while including a gap that introduces float64. Intersect the stored
    # positions of the masking columns to check that actual subset once.
    rows = None
    for values, dtype in zip(arrays, selected):
        if (isinstance(values, pd.arrays.SparseArray) and dtype != values.dtype
                and _masks_float_promotion(dtype.subtype)):
            stored = values.sp_index.to_int_index().indices
            rows = stored if rows is None else np.intersect1d(rows, stored, assume_unique=True)
    if rows is None or not len(rows):
        return False
    subset = []
    dtypes = []
    for values, taken_dtype in zip(arrays, selected):
        dtype = values.dtype
        if isinstance(values, pd.arrays.SparseArray) and values.dtype.subtype.kind in 'buifcMm':
            values = values.take(rows)
            if values.sp_index.ngaps:
                dtype = taken_dtype
        elif isinstance(values, (pd.Categorical, pd.arrays.IntegerArray)):
            values = values.take(rows)
        elif isinstance(values, np.ndarray) and values.dtype.kind in 'iu':
            values = values[..., rows]
        subset.append(values)
        dtypes.append(dtype)
    folded = ensure_np_dtype(interleaved_dtype(dtypes))
    return _frame_conversion_loses(subset, {}, folded, pd, block_rows, take=True)


def _check_sparse_search_target(y):
    pd = modules.get('pandas')
    if pd is None or isinstance(y, np.ndarray):
        return
    if isinstance(y, pd.DataFrame) and y.shape[1] > 1:
        if _multioutput_sparse_target_loses(y, pd):
            raise ValueError(
                'This pandas sparse target loses class IDs during search conversion or row selection. '
                'Prepare owning target columns that retain their labels when the whole frame is converted. '
                'For mixed integer and floating labels, use exact object columns if the estimator accepts them.')
        return
    values = _pandas_target_array(y)
    if not (_has_sparse_levels(values, pd) or isinstance(values, pd.arrays.SparseArray)):
        return
    block_rows = isinstance(y, (pd.Series, pd.DataFrame)) and getattr(y._mgr, 'blocks', None) is not None
    array_frame = isinstance(y, pd.DataFrame) and not block_rows
    if isinstance(values, pd.Categorical):
        # The legacy ArrayManager boxes a one-column categorical frame.
        dtype = np.dtype(object) if array_frame else None
        if _frame_conversion_loses([values], {}, dtype, pd, block_rows, take=True):
            raise ValueError(
                'This pandas sparse categorical target loses class IDs during search conversion or row selection. '
                'Prepare an owning target from the original categorical scalar at each row.')
        return
    temporal_fill = isinstance(values.fill_value, _TEMPORAL_LABEL_TYPES)
    if values.dtype.subtype.name == 'uint64' and not array_frame and not temporal_fill:
        if _sparse_target_values_lose(values, pd, block_rows):
            raise ValueError(
                'This pandas sparse uint64 target loses class IDs during search conversion or row selection. '
                'Prepare y with owning values that preserve both the stored labels and the fill. '
                'For a Series with uint64-representable labels, use '
                'pd.Series(y.to_numpy(dtype=np.uint64, copy=True), index=y.index, name=y.name).')
        return
    kind = values.dtype.subtype.kind
    if ((kind not in 'buifcMmO' and not temporal_fill)
            or (kind in 'buifc' and type(values.fill_value) is values.dtype.subtype.type)):
        return
    # ArrayManager casts even a single output to its sparse subtype. Other
    # carriers use the sparse array's default conversion for a single output.
    dtype = values.dtype.subtype if array_frame else None
    probes = {}
    if (_frame_conversion_loses([values], probes, dtype, pd, block_rows) or
            _frame_conversion_loses([values], probes, dtype, pd, block_rows, take=True)):
        raise ValueError(
            'This pandas sparse target loses class IDs during search conversion or row selection. '
            'Prepare an owning target using the original scalar at each row.')


def _exact_fold_sparse_values(values, pd):
    if type(values) is not pd.arrays.SparseArray or values.dtype.subtype.name != 'uint64':
        return values
    fill = values.fill_value
    if not _sparse_uint64_fold_loses(values, pd):
        return values
    integral = (isinstance(fill, Integral) or
                isinstance(fill, (float, np.floating)) and np.isfinite(fill) and fill == np.floor(fill))
    if not integral or not 0 <= int(fill) < 2**64:
        raise ValueError(
            'Pandas cannot select exact feature values with this sparse uint64 fill. '
            'Supply exact owning feature values with a dtype that also represents the fill.')
    # Reuse the compressed payload, including private data just detached for
    # process transport. No dense float representation is created.
    dtype = pd.SparseDtype(values.dtype.subtype, np.uint64(fill))
    return type(values)._simple_new(values.sp_values, values.sp_index, dtype)
