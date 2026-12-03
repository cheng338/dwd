# Classification and input support

The base classifiers `GenDWD`, `GenDWDCV`, `KernGDWD`, `KernGDWDCV`, `KernMD`,
`dwd.socp_dwd.DWD` and `dwd.svm.SVM` require exactly two classes. Their
scikit-learn tags describe this binary contract. For multiclass classification,
use the separate `ensemble_dwd.OvOClassifier` around a supported binary
classifier; the wrapper retains multiclass support and requires dense feature
input. `EnsembleKernelDWD` and `EnsembleKernelSVM` themselves remain binary
classifiers with dense feature input.

| Estimator/configuration | Training input |
|---|---|
| `GenDWD`, `GenDWDCV`, SOCP `DWD`, conic `SVM` | Dense features or sparse features validated as CSR. `GenDWD` and `GenDWDCV` still prepare dense feature-square systems; see [linear resource costs](linear_resources.md). The conic classifiers require the optional CVXPY dependency and a suitable solver. |
| `KernGDWD`, `KernGDWDCV` with `linear`, `poly`, `polynomial`, `rbf`, `laplacian`, `sigmoid` or `cosine` | Dense features or sparse features validated as CSR, with valid kernel arguments. Sparse features do not remove the full dense training-kernel cost. |
| `KernGDWD`, `KernGDWDCV` with a callable kernel | Dense or CSR features, subject to the callback's own input contract and the required kernel output. |
| `KernGDWD`, `KernGDWDCV` with `chi2` or `additive_chi2` | Dense features, subject to the kernel's numerical requirements. |
| `KernGDWD`, `KernGDWDCV` with `precomputed` | A dense square training Gram matrix. Sparse training Gram matrices are rejected. |
| `KernMD` | Dense training input, including a dense square Gram matrix when `kernel='precomputed'`. |

The supported mean-difference classifier uses `KernMD(naive_bayes=False)`. Selecting `True` raises an error.

Where sparse features are supported, validation accepts CSR, CSC and COO
matrices, CSR arrays, and two-dimensional integer COO arrays. Conversion to
CSR can allocate a copy. Callable kernels receive the training features as
their first argument and the supplied training/query features as their second.
A callback used with sparse features must handle those sparse arguments and
return a usable dense training Gram matrix. Its output has one
row per training sample and one column per supplied sample. The callable sparse
tag describes this supported delegation; it does not guarantee that an
arbitrary callback accepts sparse input or produces a valid kernel.

For precomputed kernels, prediction input is query-by-training and may be dense
or sparse. This does not imply sparse training support. The pairwise tag lets
scikit-learn searches slice both axes for training folds and retain the training
columns for validation queries. `KernelScaler` is a separate dense, square-kernel
transformer; it does not provide sparse or rectangular query-kernel scaling.
Its default `transform(K, copy=True)` preserves the supplied array even if
scaling raises. Choose `copy=False` only when modifying compatible writable
storage is acceptable: a failed transform can leave the input and its aliases
changed or nonfinite, with no rollback. Dtype conversion can still allocate.
Use the default for read-only or internally overlapping views, or whenever the
original data must remain usable after failure. See the
[copy-mode contract](kernel_dwd.md#kernelscaler-copy-modes).

At supported sparse input boundaries, signed and unsigned integer duplicates
are summed exactly by coordinate, then each sum is converted once to float64.
Linear prediction skips extra conversion for verified-unique storage and keeps
its usual dot-product conversion. Integer sparse precomputed queries use the
same duplicate rule; precomputed training remains dense-only.
Floating and Boolean input policies are unchanged.
Callable returned kernels and direct score helpers retain their separate
working-representation contracts. Large final integers can still round in
float64, and earlier overflow or rounding cannot be undone. See
[integer sparse coordinates](kernel_dwd.md#integer-sparse-coordinate-inputs)
for compatibility and saved-model guidance.

Tags describe the configured estimator and are recomputed after parameter
changes. Inspect them through `sklearn.utils.get_tags(estimator)`. The metadata
does not convert input, bypass validation, change solver arithmetic or select
different defaults.

## Label helpers for classifier authors

The development source exposes `dwd.labels` for classifiers that share
DWD's label handling. Use a single scikit-learn classification domain, such
as numeric labels or text labels. If `1` and `"1"` identify different
classes, encode them in a common domain first. Call `prepare_classification_target(y)` once on
the original training target, before converting its dtype. This preserves
distinctions such as adjacent large unsigned class IDs. Apply any
estimator-specific input checks, then pass the prepared target to
`validate_dense_classification_data(estimator, X, prepared_y)`. It returns
dense float64 features and a discrete target, checks their lengths, and
records feature metadata on the fitting estimator. The classifier chooses
how many classes it supports.

Use `labels = comparison_labels(y)` on a validated NumPy label array before
grouping classes with `classes = np.unique(labels)`. It supplies an object
array for NumPy variable-width strings and returns other arrays as supplied.
To select rows of class `i`, compare `labels == classes[i:i + 1]`. The
one-element slice keeps the class in the same array dtype and preserves
trailing NULs in text labels. The public `ExactLabelClassifierMixin` provides
`score(X, y, sample_weight=None)` for prediction-based accuracy with exact
label comparisons. When predictions are already available,
`dwd.labels.label_accuracy_score(y_true, y_pred, sample_weight=weights)`
computes the same accuracy. Call `dwd.labels.classification_accuracy_targets`
for the two operands accepted by sklearn's `accuracy_score`. The operands
can be boolean vectors when DWD has already compared each pair of labels.

For evaluation outside a classifier, `dwd.label_reporting` provides the
target snapshot and class comparison operations used
by Ensemble's search and reporting tools. A training target and a held-out
scoring target can require different representations. Use
`snapshot_classification_target` before copying or fingerprinting inputs.
The search scorer uses the accuracy operands to count correct predictions.
Per-class reports use the original label identities.

## Plotting a two-feature classifier

Install the `plot` extra to draw a decision boundary or tuning curve with
Matplotlib. At the checkout root, use `python -m pip install ".[plot]"`
with the [build options for your platform](../README.md#install-from-this-checkout).
For a fitted linear classifier with a nonvertical boundary,
`dwd.viz.ABLine2D(*dwd.viz.clf2D_slope_intercept(clf=model), axes=ax)`
draws the boundary on `ax` and follows its horizontal bounds as you zoom.
The NumPy helpers for computing the slope, intercept, mesh and signed
predictions are available with a base installation.

## Comparing saved fits and scheduling predictions

A caller checking a saved kernel model can
compare the ordered rows of a dense training matrix with a fitted KernGDWD
basis using `dwd.kernel_state.dense_training_basis_matches_v1(model, X)`.
`dwd.kernel_state.kernel_fit_comparison_sha256_v1(model)` compares two
dense binary RBF fits through a digest of their fitted state. Pair recovery
encodes each pair's labels as +1 and −1 before fitting. The comparison
accepts class arrays with non-object NumPy dtypes. It covers
the basis, coefficients, class order, prediction controls, stopping history
and documented solver observations. Timings and additional private fields
do not affect that comparison. Callers also verify their stored model bytes
and bind the constructor parameters when deciding whether to reuse a fit.
`dwd.runtime.residual_runtime_observation_v1()` supplies the residual
accelerator's artifact path, native-screen capability and process-local
identity tokens. Persistent cache records identify the artifact by content.
The tokens are used only while the process that observed them is running.

DWD 2.0.3.dev2 adds `dwd.prediction.supports_threaded_prediction_v1(model)`.
It returns a Boolean for scheduling distinct stock dense Gaussian binary
models with integer labels. Query the fitted model on each call. Each
model must receive its original dense float64 query views and batches.
The caller manages shared-memory threads, native budgets and arithmetic
settings, and keeps inputs and models stable during prediction.
