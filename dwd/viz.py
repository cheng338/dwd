import numpy as np

__all__ = ["ABLine2D", "clf2D_slope_intercept", "get_mesh_grid"]


def __getattr__(name):
    if name == "ABLine2D":
        from ._abline import ABLine2D
        return ABLine2D
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()).union(__all__))


def clf2D_slope_intercept(coef=None, intercept=None, clf=None):
    """
    Gets the slope and intercept for the separating hyperplane of a linear
    classifier fit on a two dimensional dataset.

    Parameters
    ----------
    coef:
        The classification normal vector.

    intercept:
        The classifier intercept.

    clf: fitted linear classifier
        A sklearn classifier with attributes coef_ and intercept_

    Output
    ------
    slope, intercept

    A vertical separating line has no finite slope/intercept pair and raises
    ValueError. Use an explicit vertical-line plotting primitive for that case.
    """

    if clf is not None:
        coef = clf.coef_.reshape(-1)
        intercept = np.asarray(clf.intercept_).item()
    else:
        if coef is None or intercept is None:
            raise ValueError('Provide a fitted classifier or both coef and intercept.')
        coef = np.asarray(coef).reshape(-1)
        intercept = np.asarray(intercept).item()
    if len(coef) != 2 or not np.isfinite(coef).all() or not np.isfinite(intercept):
        raise ValueError('A finite two-dimensional separating hyperplane is required.')
    if coef[1] == 0:
        raise ValueError('A vertical separating line has no finite slope/intercept representation.')

    slope = - coef[0] / coef[1]
    intercept = - intercept / coef[1]

    return slope, intercept


def get_mesh_grid(X, mesh_step=.2, excess=.5):
    """
    Returns a 2D mesh grid useful.
    """

    x_min, x_max = X[:, 0].min() - excess, X[:, 0].max() + excess
    y_min, y_max = X[:, 1].min() - excess, X[:, 1].max() + excess
    xx, yy = np.meshgrid(np.arange(x_min, x_max, mesh_step),
                         np.arange(y_min, y_max, mesh_step))
    X_mesh = np.c_[xx.ravel(), yy.ravel()]
    return X_mesh, xx, yy
