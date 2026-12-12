# Classification and input support

The base classifiers `GenDWD`, `GenDWDCV`, `KernGDWD`, `KernGDWDCV`, `KernMD`,
`dwd.socp_dwd.DWD` and `dwd.svm.SVM` require exactly two classes. Their
scikit-learn tags describe this binary contract. For multiclass classification,
use the separate `ensemble_dwd.OvOClassifier` around a supported binary
classifier; the wrapper retains multiclass support and requires dense feature
input. `EnsembleKernelDWD` and `EnsembleKernelSVM` themselves remain binary
classifiers with dense feature input.

Use distinct string column names for a DataFrame so each column is identifiable.
The fitted classifier records their order in `feature_names_in_`. Supply the same names in the same
order for prediction and for `KernGDWD` validation data. A mismatch raises
`ValueError`. With a precomputed kernel the names identify training
observations, and each query row can have its own index. NumPy arrays are
positional. Scikit-learn warns when only one of the training and query inputs
has feature names. For preprocessing pipelines, see
[checking columns before scaling](#checking-columns-before-scaling). Direct
classifiers treat integer-labelled feature columns as positional. If the
integers identify features, use the integer column guard described below.

| Estimator/configuration | Training input |
|---|---|
| `GenDWD`, `GenDWDCV`, SOCP `DWD`, conic `SVM` | Dense features or sparse features validated as CSR. `GenDWD` and `GenDWDCV` still prepare dense feature-square systems; see [linear resource costs](linear_resources.md). The conic classifiers require the optional CVXPY dependency and a suitable solver. |
| `KernGDWD`, `KernGDWDCV` with `linear`, `poly`, `polynomial`, `rbf`, `laplacian`, `sigmoid` or `cosine` | Dense features or sparse features validated as CSR, with valid kernel arguments. Sparse features do not remove the full dense training-kernel cost. |
| `KernGDWD`, `KernGDWDCV` with a callable kernel | Dense or CSR features, subject to the callback's own input contract and the required kernel output. |
| `KernGDWD`, `KernGDWDCV` with `chi2` or `additive_chi2` | Dense features, subject to the kernel's numerical requirements. |
| `KernGDWD`, `KernGDWDCV` with `precomputed` | A dense square training Gram matrix. Sparse training Gram matrices are rejected. |
| `KernMD` | Dense training input, including a dense square Gram matrix when `kernel='precomputed'`. |

The supported mean-difference classifier uses `KernMD(naive_bayes=False)`. Selecting `True` raises an error.

For a fresh dense fit with the ordinary `kernel='linear'` evaluator and default
kernel options, `KernMD` computes the difference between the two class means.
An explicit serial job count and the `filter_params` flag alone also allow
this calculation. Other kernel options use the pairwise evaluator.
An ordinary joblib context can supply the worker count. Registering an empty
subclass of the standard threading backend also preserves centering.
A custom threading executor selects pairwise evaluation when joblib resolves
multiple workers. Replacing both the worker-count calculation and the threading
executor delegates the call to the pairwise evaluator.
Centered scoring validates the joblib configuration for each query batch
without submitting pairwise kernel tasks. If a custom worker count changes
the slice arithmetic, its slices must be nonempty and cover every row once
in order.
The decision score is the inner product of that difference with the query's
displacement from the midpoint of the means. Centering avoids a training
Gram matrix and preserves small class differences after a common translation.
Queries with a positive score select `classes_[1]`. A score that rounds to zero
selects `classes_[0]`.

Accepted numeric strings use binary64 coordinates. Dates and durations use
binary64 tick counts in their supplied units, including the tick for `NaT`.
The same conversion applies at fit and prediction. A centered fit requires
finite coordinates even with scikit-learn's `assume_finite=True`.
Kernel evaluation uses the representation retained by initial input validation.
If it still holds strings, dates or durations, the model may also keep the
converted coordinates until it first needs exact class sums.

Training or prediction can take longer when cancellation calls for exact
arithmetic. This can happen on wide standardized data with balanced classes,
whose midpoint is close to zero. Ordinary floating sparse queries use the
estimator's working-precision coordinates after duplicate aggregation.
Centered scoring requires the usual round-to-nearest mode and gradual
underflow. A different processor arithmetic mode raises `FloatingPointError`.
Changing the values or numerical precision of the fitted dual coefficients
or intercept selects kernel-based scoring with the edited coefficients.
Changing only their byte order preserves the scores. Loading a centered
model restores the training array's fitted byte order relative to the host.
This can require a copy of the training array when the loader converts its
byte order. It preserves the precision of sparse duplicate sums and of
kernel-based scoring after coefficient edits.

Models saved before centered fitting retain their original kernel-based
rule. For an early development snapshot of a centered model, load and
resave it on a host with the original byte order before moving it to a host
of the opposite byte order. Some early snapshots lack enough information
to recover the original float32 working precision across that boundary.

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
When fitted and transformed with pandas DataFrames, it checks both row and
column labels against their fitted sequences. Arrays follow training order by
position.
Its default `transform(K, copy=True)` preserves the supplied array even if
scaling raises. Choose `copy=False` only when modifying compatible writable
storage is acceptable: a failed transform can leave the input and its aliases
changed or nonfinite, with no rollback. Dtype conversion can still allocate.
Use the default for read-only or internally overlapping views, or whenever the
original data must remain usable after failure. See the
[copy-mode contract](kernel_dwd.md#kernelscaler-copy-modes).

For a centered linear `KernMD` prediction, a sparse row whose integer
coordinates could lose precision in float64 is scored from the original
integer terms, including duplicates. Sparse extended-precision floating
queries also retain their original terms for this calculation.
At the other supported sparse input boundaries, signed and unsigned integer duplicates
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

## Checking columns before scaling

`StandardScaler` can treat NumPy string column names as positional. A
reordered frame can then be scaled with the wrong training means and scales
before it reaches the classifier. Even with pandas output enabled, the scaler
can assign the same generated names, such as `x0` and `x1`, to either order.

With pandas and a DWD build from the source matching this guide installed,
put `NamedColumns` first in the pipeline.

```python
from dwd.preprocessing import NamedColumns
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from dwd.kern_md import KernMD

model = make_pipeline(NamedColumns(), StandardScaler(), KernMD())
model.fit(X_train, y_train)
predictions = model.predict(X_query)
```

`NamedColumns` remembers the ordered, distinct text labels from training,
including Python and NumPy strings. It rejects missing, extra, renamed,
reordered or duplicate columns and inputs without column names.

Use `NamedColumns(labels="integer")` for frames whose column labels are
distinct integer IDs. For example, if the training columns are `[10, 20]`,
a query with columns `[20, 10]` raises before scaling. Python and NumPy
integers with the same value identify the same feature. This also works for
pandas' default `RangeIndex`. Keep the original IDs attached when selecting
columns. Assigning fresh positional labels after a swap erases its evidence.
The same guard can go directly before a classifier in an unscaled pipeline.
By default its output stores the exact integer IDs in a separate pandas
`Index`, including when the input uses range or categorical labels.
With scikit-learn's pandas output enabled, the guard checks those IDs and emits the
positional feature names `x0`, `x1`, and so on.

Ordinary DataFrames retain their column dtypes. For a DataFrame subclass, put the
guard immediately before `StandardScaler`. Its output is a view with the
checked column names and row index. The scaler reads numeric values from
the original frame when it consumes that view. If you keep the view and
then reorder the source rows, pass the updated frame through the guard
again before scaling. An equivalent replacement index supplies its current
name and metadata to pandas output.

If a NumPy column label ends in NUL, convert the labels on the training
frame to built-in strings **before** passing it to a cached pipeline
(`Pipeline(memory=...)`) or to a process-based search. Joblib can shorten
such a NumPy scalar while transporting a frame, before the guard can
inspect it. This assignment preserves the full text and the frame subclass.

```python
import pandas as pd

X_train.columns = pd.Index(
    [str.__str__(name) for name in X_train.columns],
    dtype=object, name=X_train.columns.name,
)
```

If a fit with `Pipeline(memory=...)` raises `OverflowError` while joblib
records cache metadata, check the training frame's columns. Pandas can
overflow when formatting a `CategoricalIndex` backed by a `RangeIndex`
with integer IDs outside the signed 64-bit range. An uncached fit can use
those columns directly. For a cached fit or cached cross-validation, replace
the training frame's column index before fitting. Read each ID by position
to preserve its exact value, including its sign.

```python
import pandas as pd

axis = X_train.columns
X_train.columns = pd.Index([axis[i] for i in range(len(axis))], dtype=object, name=axis.name)
```

Keep `NamedColumns(labels="integer")` first in the pipeline. At prediction,
the query frame can still use categorical columns with the same IDs in the
fitted order.

Pipelines fitted with the installed guard can be loaded in a fresh process
with the matching DWD and dependencies. Call `joblib.load` and pass the raw
DataFrame to `predict`. For a pipeline saved using a copied example module,
keep that module importable at its training-time path.

### Monitoring a scaled fit

With `KernGDWD(stopping="validation")`, ordinary `Pipeline.fit` forwards
`kerngdwd__validation_data` directly to the classifier. Fit the guard and
scaler on the training rows only, then apply that same preprocessing to the
monitoring features. For cross-validation, repeat this within each training
fold using its own training and monitoring split.

```python
from dwd.gen_kern_dwd import KernGDWD

preprocess = make_pipeline(NamedColumns(), StandardScaler())
train = preprocess.fit_transform(X_train)
monitor = preprocess.transform(X_monitor)
classifier = KernGDWD(stopping="validation")
classifier.fit(train, y_train, validation_data=(monitor, y_monitor))

model = make_pipeline(preprocess, classifier)
predictions = model.predict(X_query)
```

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

Classifiers that store the discovered classes can call
`dwd.labels.preserve_class_labels(classes)` before assigning `classes_`.
DWD preserves the complete value of boxed NumPy strings and bytes ending in
NUL during pickle, joblib and process transfers. A fitted model may also hold
class labels that compare by identity or carry mutable application data. When
saving or returning the model together with a prediction array, references to
the same such label are preserved across their class and prediction arrays.
DWD uses an ndarray subclass for affected object arrays. Indexing and copying
the array retain its behavior. Explicitly calling `np.asarray` removes the
subclass. Application-defined scalar reducers control how their labels are
reconstructed.

A NumPy text subclass with custom construction or additional loss-prone
text inside nested state containers needs its own lossless pickle reducer.
For a saved model whose labels have already lost a distinguishing
character, refit with the original target.

For evaluation outside a classifier, `dwd.label_reporting` provides the
target snapshot and class comparison operations used
by Ensemble's search and reporting tools. A training target and a held-out
scoring target can require different representations. Use
`snapshot_classification_target` before copying or fingerprinting inputs.
For a dense snapshot, `require_unmasked_pandas=True` raises
`numpy.ma.MaskError` when a selected pandas array projection returns a
NumPy `MaskedArray`, including one with an empty mask, or its selected
`__array_interface__` dictionary declares a non-`None` validity map.
It also checks native vector storage, including categorical levels, before
pandas can discard a retained NumPy mask, nullable bitmap or Arrow validity.
A custom `__array__` or level `take` can delegate to that same conversion. When the vector stores
such a mask, a separate outer buffer, C array structure or unmasked
array-interface export can supply the values. This option uses
the same sparse, categorical and projected-label normalization as the
default. The caller can then prepare explicit class values.
The search scorer uses the accuracy operands to count correct predictions.
Per-class reports use the original label identities. To save held-out truth
for later scoring, pass it to `dwd.label_reporting.snapshot_scoring_target`
and use the result with `dwd.labels.label_accuracy_score` or
`dwd.label_reporting.reporting_label_views`. This preserves the scalar
comparisons used for Python class IDs and dates with different time units.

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

`dwd.prediction.supports_threaded_prediction_v1(model)` returns a Boolean
for scheduling threaded prediction across distinct stock dense Gaussian binary
models with integer labels. Query the fitted model on each call. Each
model must receive its original dense float64 query views and batches.
The caller manages shared-memory threads, native budgets and arithmetic
settings, and keeps inputs and models stable during prediction.
