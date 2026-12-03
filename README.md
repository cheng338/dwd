# Overview

This package provides scikit-learn-style estimators for binary classification
with Distance Weighted Discrimination (DWD). It implements the original method
of Marron, Todd and Ahn (2007) and the generalized methods of Wang and Zou (2018).

The package supports three DWD formulations.

- Original linear DWD (`dwd.socp_dwd.DWD`) fits the original formulation
  by second-order cone programming with the optional CVXPY dependency.
- Generalized linear DWD (`dwd.gen_dwd.GenDWD`) fits a linear decision boundary
  by majorization-minimization for a chosen loss exponent `q`.
- Kernel generalized DWD (`dwd.gen_kern_dwd.KernGDWD`) fits the generalized
  method with a kernel, such as an RBF kernel for a nonlinear decision boundary.

[Iain Carmichael](https://idc9.github.io/) wrote the original Python implementation.
David Allemang and [Kitware](https://kitware.com/) maintained the upstream
[slicersalt/dwd](https://github.com/slicersalt/dwd) project. [Chang Cheng](https://github.com/cheng338)
guides development of this [fork](https://github.com/cheng338/dwd), which retains the [MIT license](LICENSE.txt).

This fork corrects solver updates and cross-validation, accelerates kernel
fits, and reports whether a generalized DWD fit met its stationarity target.
The formulations retain their unregularized intercepts. The
[fitting example](#fit-and-predict) shows both generalized estimators using
the core dependencies.

Marron, J. S., Todd, M. J., and Ahn, J. (2007).
[Distance-weighted discrimination](https://doi.org/10.1198/016214507000001120).
*Journal of the American Statistical Association*, 102(480), 1267-1271.

Wang, B., and Zou, H. (2018).
[Another look at distance-weighted discrimination](https://doi.org/10.1111/rssb.12244).
*Journal of the Royal Statistical Society: Series B*, 80(1), 177-198.

## Installation

Use Python 3.11 or later. This fork publishes wheels on GitHub. In a fresh
environment using only public PyPI, `python -m pip install dwd` selects
Kitware's upstream package. Both projects use `import dwd`.
[Maintained fork](https://github.com/cheng338/dwd) · [Upstream on PyPI](https://pypi.org/project/dwd/).

**Standalone DWD 2.0.2.** Download one [release wheel](https://github.com/cheng338/dwd/releases/tag/v2.0.2).
From the download directory, install the portable wheel in a POSIX shell,
PowerShell or Command Prompt.

```shell
python -m pip install ./dwd-2.0.2-py3-none-any.whl
```

For standard x86-64 CPython 3.12 on Windows, you can instead download the
native wheel with compiled helpers and run this in PowerShell or Command Prompt.

```shell
python -m pip install ./dwd-2.0.2-cp312-cp312-win_amd64.whl
```

### Install from this checkout

**Standalone DWD 2.0.3.dev3.** At the DWD checkout root in a POSIX shell,
PowerShell or Command Prompt, `python -m pip install .` builds the native
helpers and requires a C compiler and linker. For a portable build in the
same directory, choose the command for your shell.

In a POSIX shell

```sh
DWD_BUILD_ACCEL=0 python -m pip install .
```

In Windows PowerShell or Command Prompt

```bat
cmd.exe /d /c "set DWD_BUILD_ACCEL=0&& python -m pip install ."
```

When switching build modes, use a clean source tree and add `--no-cache-dir`.
For the original linear SOCP formulation (`dwd.socp_dwd.DWD`) install the
`socp` extra to include CVXPY. For example, with a compiler and linker,
run `python -m pip install ".[socp]"` at the checkout root.
[Build and cache guidance](docs/compiled_residual.md#building-and-installing).

### Companion package and citation

- **Published pair.** Ensemble DWD 0.4.1 requires exactly DWD 2.0.2. Use the
  hash-checked wheel recipe with `requirements-dwd.txt` from the extracted
  **0.4.1** Ensemble source archive. [Release archive](https://github.com/cheng338/ensemble-dwd/releases/download/v0.4.1/ensemble_dwd-0.4.1.tar.gz) · [Paired install instructions](https://github.com/cheng338/ensemble-dwd/blob/v0.4.1/README.md#install-the-041-release).
- **Development pair.** Ensemble DWD 0.4.2.dev3 requires `dwd>=2.0.3.dev3,<2.1`.
  Place its source checkout alongside the DWD 2.0.3.dev3 checkout named
  `dwd`. Follow **Install this checkout** in the Ensemble checkout's `README.md`
  for the paired native and portable commands.
- The companion implements Chang Cheng's ensemble method in Chapter 5 of
  *Ensemble Kernel Distance-Weighted Discrimination and Supervised Nonnegative
  Matrix Factorization for Classification* (Purdue, 2026). [Dissertation](https://doi.org/10.25394/PGS.34548831.v1).

## Fit and predict

The models share a stratified split of 80 synthetic observations. The 20
held-out rows are used only for prediction and accuracy.

```python
from sklearn.datasets import make_blobs
from sklearn.model_selection import train_test_split

from dwd.gen_dwd import GenDWD
from dwd.gen_kern_dwd import KernGDWD

X, y = make_blobs(n_samples=80, centers=[(-2, -1), (2, 1)], random_state=42)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42
)
linear = GenDWD(lambd=0.02)
rbf = KernGDWD(lambd=0.02, kernel="rbf", kernel_kws={"gamma": 0.2})
for model in (linear, rbf):
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    print(type(model).__name__, "accuracy", (predictions == y_test).mean(),
          "stop", model.termination_reason_, "stationary", model.converged_)
```

`predict` returns one original class label per query row. Accuracy is the
fraction correct on this split. `termination_reason_` records why fitting
ended. For example, `objective_tolerance` means the change in objective fell
below `obj_tol`, and `max_iter` means the update budget was reached.
`converged_` checks the returned model against its numerical stationarity
tolerance. Either stopping reason can accompany a false flag.

## Choosing settings

- Increase `lambd` for stronger regularization. Keep `q=1` for ordinary DWD,
  or compare positive exponents in training folds to vary how quickly the
  loss decreases for large positive margins.
- `KernGDWD` defaults to a linear kernel. For a curved boundary, set
  `kernel="rbf"` and pass `gamma` through `kernel_kws`. Larger gamma makes
  each observation's influence more local. Tune gamma together with `lambd`
  in training folds, fitting any learned scaling within each fold. With RBF,
  `q=1`, `lambd=1` and unequal class counts, every exact optimum predicts the
  training majority class. Include smaller positive penalties in the search.
  [Gaussian penalty guidance](docs/kernel_dwd.md#choosing-lambd-for-a-gaussian-kernel).
- Keep `stopping="objective"` for a small successive-objective change.
  Choose `stopping="optimality"` if the fitted model must meet a stationarity
  tolerance (`tol`). Increase `max_iter` if that target needs more updates,
  then check the returned flag. The kernel cap applies per solver attempt.
  Use `stopping="fixed"` for a chosen majorization-minimization (MM) budget.
  [Stopping rules and diagnostics](docs/choosing_options.md#stopping-and-observation).

## Reference, credits and licenses

For a wheel or detached package description, open the paths below in the
source archive or checkout that produced your build. The published release
has its own [DWD 2.0.2 source and guides](https://github.com/cheng338/dwd/tree/v2.0.2).

- [`docs/choosing_options.md`](docs/choosing_options.md) covers parameter search, solver choices and SOCP.
- [`docs/kernel_dwd.md`](docs/kernel_dwd.md) covers the objective, prediction and diagnostics.
- [`docs/classification.md`](docs/classification.md) covers dense, sparse and precomputed inputs, labels and fitted-state helpers.
- [`docs/linear_resources.md`](docs/linear_resources.md) explains dense preparation costs for linear fits.
- [`docs/compiled_residual.md`](docs/compiled_residual.md) covers native builds and runtime eligibility. [`docs/installed-tests.md`](docs/installed-tests.md) covers checkout and wheel tests.
- [`docs/index.rst`](docs/index.rst) is the Sphinx reference entry point. [`RELEASE_NOTES.md`](RELEASE_NOTES.md), [`CHANGES.md`](CHANGES.md) and [`VALIDATION.md`](VALIDATION.md) record migrations, release history and tested configurations.

DWD retains its MIT license. Adapted scikit-learn code carries BSD-3-Clause,
and CPython-derived arithmetic carries Python-2.0.1. Both license files ship
in source and wheel distributions. [`LICENSE.txt`](LICENSE.txt) · [`dwd/CPYTHON-LICENSE.txt`](dwd/CPYTHON-LICENSE.txt).
