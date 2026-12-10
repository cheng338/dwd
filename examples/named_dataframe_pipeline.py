"""Check a pandas DataFrame's column order before scaling it in a pipeline."""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from dwd.preprocessing import NamedColumns
# Keep the example's original globals importable when loading older pickles.
from dwd._named_frame import _column_names, _frame_with_names, _NamedFrameView, _NamedStandardScaler


def main():
    from sklearn.pipeline import make_pipeline
    from dwd.kern_md import KernMD

    columns = pd.Index([np.str_("length"), "width"], dtype=object)
    train = pd.DataFrame([[1, 4], [2, 3], [3, 2], [4, 1]], columns=columns)
    model = make_pipeline(NamedColumns(), StandardScaler(), KernMD())
    model.fit(train, [-1, -1, 1, 1])
    query = pd.DataFrame([[1, 3], [4, 2]], columns=["length", "width"])
    print("Predictions:", model.predict(query))
    try:
        model.predict(query.iloc[:, ::-1])
    except ValueError as error:
        print("Reversed columns:", error)


if __name__ == "__main__":
    main()
