"""Pandas operations for the named-column guard and the resumable CV example."""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


def _frame_columns(frame):
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame with named columns.")
    return frame.columns


def _axis_names(columns, labels):
    names = []
    # Iterating a CategoricalIndex can narrow its range of categories to int64.
    values = (columns[i] for i in range(len(columns))) if isinstance(columns, pd.CategoricalIndex) else columns
    if labels == "integer":
        for label in values:
            if isinstance(label, int) and not isinstance(label, bool):
                names.append(int.__int__(label))
            elif isinstance(label, np.integer) and not isinstance(label, np.timedelta64):
                # Use the stored integer, including the upper half of uint64.
                names.append(np.generic.item(label))
            else:
                raise TypeError("All column labels must be integers (excluding booleans).")
    else:
        for label in values:
            if not isinstance(label, str):
                raise TypeError("All column names must be strings.")
            # str(np.str_(...)) can trim trailing NULs.
            names.append(str.__str__(label))
    if len(names) != len(set(names)):
        raise ValueError("Column names must be unique.")
    return tuple(names)


def _column_names(frame, labels="text"):
    return _axis_names(_frame_columns(frame), labels)


class _NamedFrameView(pd.DataFrame):
    """Expose checked labels while StandardScaler reads the original subclass."""

    _metadata = ["_source_frame", "_integer_ids"]

    def __init__(self, frame, columns, integer_ids=None):
        super().__init__(frame, copy=False)
        self.index = frame.index
        self.columns = columns
        object.__setattr__(self, "_source_frame", frame)
        object.__setattr__(self, "_integer_ids", integer_ids)

    def _source(self):
        frame = self._source_frame
        index = frame.index
        # sklearn may have renamed the view's integer columns to x0, x1, ...
        # Older example pickles contain only _source_frame and text columns.
        ids = self.__dict__.get("_integer_ids")
        if ids is None:
            actual, expected = _column_names(frame), tuple(self.columns)
        else:
            actual, expected = _column_names(frame, "integer"), ids
        if actual != expected:
            raise ValueError("The source DataFrame's columns changed after validation.")
        if index is not self.index:
            from ._kernel_axes import _same_row_index

            if not _same_row_index(index, self.index):
                raise ValueError("The source DataFrame's row index changed after validation.")
            # Pandas output should also carry the current index name and metadata.
            self.index = index
        return frame

    def __array__(self, dtype=None, **kwargs):
        return np.asarray(self._source(), dtype=dtype, **kwargs)

    @property
    def dtype(self):
        # Some homogeneous subclasses declare a dtype for the whole frame.
        return self._source().dtype

    @property
    def dtypes(self):
        return self._source().dtypes.set_axis(self.columns)

    def astype(self, *args, **kwargs):
        return self._source().astype(*args, **kwargs)

    @property
    def sparse(self):
        return self._source().sparse


def _frame_with_columns(frame, columns, integer_ids=None):
    if type(frame) is not pd.DataFrame:
        return _NamedFrameView(frame, columns, integer_ids)
    result = pd.DataFrame(frame, copy=False)
    result.columns = columns
    return result


def _frame_with_names(frame, names):
    columns = pd.Index(names, dtype=object, name=frame.columns.name)
    return _frame_with_columns(frame, columns)


def _checked_frame(frame, fitted_names, labels):
    columns = _frame_columns(frame)
    names = _axis_names(columns, labels)
    if names != fitted_names:
        raise ValueError("Provide the same column names in the same order as during fit.")
    integer_ids = names if labels == "integer" else None
    # An object index preserves exact IDs even when a RangeIndex would
    # overflow on conversion to a fixed-width integer array in the next step.
    columns = pd.Index(names, dtype=object, name=columns.name)
    return _frame_with_columns(frame, columns, integer_ids)


class _NamedStandardScaler(StandardScaler):
    """Canonicalize text columns for sklearn's fitted feature-name check."""

    @staticmethod
    def _scaler_input(X):
        if isinstance(X, pd.DataFrame) and any(isinstance(name, str) for name in X.columns):
            return _frame_with_names(X, _column_names(X))
        return X

    def partial_fit(self, X, y=None, sample_weight=None):
        return super().partial_fit(self._scaler_input(X), y, sample_weight=sample_weight)

    def transform(self, X, copy=None):
        return super().transform(self._scaler_input(X), copy=copy)
