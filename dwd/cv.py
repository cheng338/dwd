from sklearn.base import clone, is_classifier
from sklearn import metrics
from sklearn.metrics import check_scoring, get_scorer, get_scorer_names
from sklearn.utils import get_tags
from dwd._validation import check_real_X_y, _plain_unicode_scalar
from sklearn.model_selection import (
    check_cv, ParameterGrid, RepeatedStratifiedKFold, StratifiedGroupKFold,
    StratifiedKFold, StratifiedShuffleSplit,
)
from time import time
from copy import copy, deepcopy
from inspect import getattr_static
from fractions import Fraction
from functools import cache, partial
from numbers import Integral
import numpy as np


def _accuracy_correct(score, count):
    """Recover an unweighted accuracy count without another prediction call.

    Only use this for the explicitly named accuracy scorer. Round-trip checks
    distinguish a valid count from an arbitrary scalar score.
    """
    if (isinstance(count, (bool, np.bool_)) or not isinstance(count, Integral)
            or not 0 < count <= 2**52):
        raise ValueError('Accuracy requires a positive, exactly represented sample count.')
    value = float(score)
    if not np.isfinite(value) or not 0 <= value <= 1:
        raise ValueError('Accuracy must be finite and between zero and one.')
    nearest = int(round(value * int(count)))
    matches = [correct for correct in (nearest - 1, nearest, nearest + 1)
               if 0 <= correct <= count
               and float(Fraction(correct, int(count))) == value]
    if len(matches) != 1:
        raise ValueError('Accuracy does not identify an unweighted correct count '
                         'for the recorded sample count.')
    return matches[0]


def _mean_accuracy(correct_counts, sample_counts):
    """Average exact fold proportions; never replace them with pooled accuracy."""
    if not correct_counts or len(correct_counts) != len(sample_counts):
        raise ValueError('Accuracy counts require matching nonempty folds.')
    proportions = []
    for correct, count in zip(correct_counts, sample_counts):
        if (isinstance(correct, (bool, np.bool_)) or not isinstance(correct, Integral)
                or isinstance(count, (bool, np.bool_)) or not isinstance(count, Integral)
                or count <= 0 or not 0 <= correct <= count):
            raise ValueError('Invalid unweighted accuracy counts.')
        proportions.append(Fraction(int(correct), int(count)))
    return sum(proportions, Fraction()) / len(proportions)


def _accuracy_means(folds, metric, n_settings):
    prefix = metric.removesuffix('_score')
    return [_mean_accuracy([fold[prefix + '_correct'][s] for fold in folds],
                           [fold[prefix + '_count'][s] for fold in folds])
            for s in range(n_settings)]


_STOPPING_PARAMETERS = ('stopping', 'max_iter', 'tol', 'obj_tol')


def _cv_fit_diagnostics(clf):
    """Snapshot scalar fit evidence before the fold estimator is reused."""
    def scalar(name):
        # A generic cv_init estimator need not implement DWD diagnostics.
        # Inspect stored values without evaluating unrelated user properties.
        value = getattr_static(clf, name, None)
        if type(value) in (bool, int, float, str):
            return value
        if isinstance(value, (np.ndarray, np.generic)):
            array = np.asarray(value)
            if array.ndim == 0 and array.dtype.kind in 'biufU':
                return array.item()
        return None

    result = {name: scalar(name) for name in _STOPPING_PARAMETERS}
    for name in ('stationarity_checked', 'converged', 'termination_reason',
                 'n_iter', 'returned_iteration', 'stationarity_residual'):
        result[name] = scalar(name + '_')
    return result


def _stationarity_summary(diagnostics):
    """Count returned-state assessments and actual stop reasons independently."""
    summary = {'met': 0, 'missed': 0, 'unknown': 0, 'termination_reasons': {}}
    for fit in diagnostics:
        flag = fit.get('converged') if fit.get('stationarity_checked') is True else None
        if type(flag) is bool:
            summary['met' if flag else 'missed'] += 1
        else:
            summary['unknown'] += 1
        reason = fit.get('termination_reason')
        if not isinstance(reason, str):
            reason = 'unknown'
        reasons = summary['termination_reasons']
        reasons[reason] = reasons.get(reason, 0) + 1
    return summary


def _validate_score(value, candidate, context, fold_index=None):
    """Reject invalid scorer output without changing valid scalar arithmetic."""
    try:
        scalar = np.asarray(value)
        valid = (scalar.ndim == 0 and scalar.dtype.kind in 'biuf'
                 and bool(np.isfinite(scalar)))
    except (TypeError, ValueError, OverflowError):
        valid = False
    if not valid:
        location = '' if fold_index is None else f', fold {fold_index}'
        display = repr(value)
        if len(display) > 160:
            display = display[:157] + '...'
        raise ValueError(
            'Cross-validation requires a finite real scalar score; '
            f'candidate {candidate!r}{location}, {context}: got {display}.')
    # Keep NumPy/Python scalar types and the existing finite aggregation order.
    return value


def _validate_dwd_candidate_parameters(clf, settings):
    """Reject unknown public DWD parameters before preparation or splitting.

    Nested parameter tails retain sklearn's set_params handling, including
    grids that first replace a nested estimator and then configure it.
    """
    from dwd.gen_dwd import GenDWD, GenDWDCV
    from dwd.gen_kern_dwd import KernGDWD, KernGDWDCV
    if isinstance(clf, (GenDWD, GenDWDCV, KernGDWD, KernGDWDCV)):
        valid = clf.get_params(deep=False)
        for setting in settings:
            for name in setting:
                if name.split('__', 1)[0] not in valid:
                    raise ValueError(f'Invalid parameter {name!r} for {type(clf).__name__}.')


def _stock_stratified_splitter(cv):
    # Inherited sklearn splitting can use boxed strings. A caller's split or
    # row-generation hook must receive the caller's original label dtype.
    for cls in (StratifiedKFold, RepeatedStratifiedKFold,
                StratifiedShuffleSplit, StratifiedGroupKFold):
        if isinstance(cv, cls):
            if cls is RepeatedStratifiedKFold and getattr_static(cv, 'cv', None) is not StratifiedKFold:
                return False
            hooks = ('split', '_make_test_folds', '_iter_test_masks',
                     '_iter_test_indices', '_iter_indices', '__getattribute__')
            return all(getattr_static(cv, name, None) is getattr_static(cls, name, None)
                       for name in hooks)
    return False


def _escaped_label(value):
    if isinstance(value, str):
        # sklearn displays this key when rejecting a positive class. The
        # space sorts before any next hex digit, including for prefix labels.
        key = str.encode(value, 'utf-8', 'surrogatepass').hex()
        return key + ' ' + str.__repr__(value)
    return value


def _contains_nul(value):
    return isinstance(value, str) and str.__contains__(value, '\0')


def _metric_string_array(values, escaped):
    boxed = np.asarray(values, dtype=object)
    if escaped:
        # Rows typically repeat the same two class names. Reuse their keys
        # within this array without hashing a caller's custom scalar.
        encode = cache(_escaped_label)
        boxed = np.array([encode(value) if type(value) is str else _escaped_label(value) for value in boxed.flat],
                         dtype=object).reshape(boxed.shape)
    return boxed


class _StringScoreView:
    """Give sklearn compatible class metadata while calling the real fitted estimator."""

    def __init__(self, estimator, escaped, convert_predictions):
        self.estimator = estimator
        self.escaped = escaped
        self.convert_predictions = convert_predictions
        self.classes_ = _metric_string_array(estimator.classes_, escaped)

    def __sklearn_tags__(self):
        return get_tags(self.estimator)

    def __getattr__(self, name):
        method = getattr(self.estimator, name)
        if name == 'predict' and self.convert_predictions and method is not None:
            def predict(X):
                return _metric_string_array(method(X), self.escaped)
            return predict
        return method


@cache
def _sklearn_metric_functions():
    # Some registered scorers use a function that sklearn.metrics does not export.
    return tuple(getattr(get_scorer(name), '_score_func', None)
                 for name in get_scorer_names())


def _keyword_partial(func):
    """Recover a callable and the effective options from keyword-only partials."""
    options = {}
    while type(func) is partial and not func.args:
        options = func.keywords | options
        func = func.func
    return func, options


def _string_cv_scorer(original, strings, escaped, variable_width, *, named):
    """Preserve public make_scorer metric arguments across sklearn's dtype checks."""
    # With a scorer name the caller supplies no label/positive-class options.
    # Use the installed metric's public callable and keep response selection on
    # the fitted estimator, including its decision_function and predict_proba.
    if named:
        if not (variable_width or escaped):
            return original, None

        def score_named(model, X, y):
            return original(_StringScoreView(model, escaped, True), X, y)

        return score_named, strings

    base, call_options = _keyword_partial(original)
    if type(base) is not type(get_scorer('accuracy')):
        return original, None
    configured_metric = getattr(base, '_score_func', None)
    options = getattr(base, '_kwargs', None)
    layout_error = ("This scikit-learn scorer layout does not expose the class options "
                    "needed for exact string-label scoring. Use a scorer name or a "
                    "callable accepting (estimator, X, y).")
    if configured_metric is None or not isinstance(options, dict):
        raise ValueError(layout_error)
    metric, bound = _keyword_partial(configured_metric)
    builtin_metric = (any(metric is func for func in vars(metrics).values())
                      or any(metric is func for func in _sklearn_metric_functions()))
    converted = {}
    if builtin_metric:
        options = bound | options | call_options
        labels = options.get('labels')
        boxed = None if labels is None else np.asarray(labels, dtype=object)
        if not escaped and (_contains_nul(options.get('pos_label')) or
                            (boxed is not None and any(map(_contains_nul, boxed.flat)))):
            # An absent class named by the scorer can collide with a training class.
            escaped = True
            strings = _metric_string_array(strings, escaped=True)
        if escaped and 'pos_label' in options:
            converted['pos_label'] = _escaped_label(options['pos_label'])
        if escaped and boxed is not None and boxed.ndim == 1:
            converted['labels'] = [_escaped_label(label) for label in boxed]
        elif isinstance(labels, np.ndarray) and labels.dtype.kind == 'T':
            converted['labels'] = boxed
    if not (variable_width or escaped or converted):
        return original, None
    scorer = copy(base)
    if converted:
        # sklearn validates call-time metadata separately from make_scorer options.
        scorer._kwargs = base._kwargs.copy()
        for key, value in converted.items():
            if key in call_options:
                call_options[key] = value
            else:
                scorer._kwargs[key] = value
    if escaped:
        # sklearn selects the response using the configured metric's positive
        # class before applying call-time metric metadata.
        get_pos_label = getattr(base, '_get_pos_label', None)
        if not callable(get_pos_label):
            raise ValueError(layout_error)
        scorer._get_pos_label = lambda: _escaped_label(get_pos_label())

    def score(model, X, y):
        return scorer(_StringScoreView(model, escaped, builtin_metric), X, y, **call_options)

    return score, strings if builtin_metric else None


def run_cv(clf, X, y, params, scoring='accuracy', cv=5, refit_best=True):
    """
    Run serial cross-validation with fold-specific preparation.
    Compatible candidates reuse matrix preparation through clf.cv_init(X).
    Runtime depends on the grid and problem size.
    Sparse GenDWD/KernGDWD features are promoted to float64 before duplicate
    reduction. Splitting, training, scoring and refitting share that precision.

    The clf object should be a sklearn compatible classifier
    with an additional clf.cv_init(X) function which does some precomputation
    based on the X data before precomputing the whole path.

    Parameters
    ----------
    clf:

    X, y:

    params: dict of lists

    scoring:
        Scorer name or callable accepted by sklearn.metrics.check_scoring.
        Must return a finite real scalar.
        Explicit 'accuracy' uses exact equal-fold proportions for ranking;
        other scorers retain their supplied scalar arithmetic.

    cv:
        Cross-validation splitter or fold count, interpreted by
        sklearn.model_selection.check_cv.

    Output
    ------
    best_params, best_scores, best_clf, agg_results, all_cv_results

    Each aggregate row includes its solver_settings, stationarity counts
    (met, missed, unknown, termination_reasons), and selected and tied_best
    flags. Each fold's diagnostics column gives the corresponding returned
    iteration, stationarity assessment and residual. best_clf contains the
    separate full-training refit when refit_best is True.

    Nonfinite, non-real or nonscalar train/test scorer outputs raise with
    candidate and fold context before selection or refitting. Invalid
    candidates are not silently excluded. Folds are numbered from zero.
    """

    if getattr(clf, 'stopping', None) == 'validation':
        raise ValueError('run_cv does not create validation-stopping splits. Use explicit '
                         'training/monitoring splits within each CV training fold.')
    all_param_settings = DoL2LoD(params)
    n_settings = len(all_param_settings)
    if not n_settings:
        raise ValueError('The parameter grid must contain at least one candidate.')
    _validate_dwd_candidate_parameters(clf, all_param_settings)

    # Derive the corrected sparse representation from the original input.
    # Promote before duplicate reduction to avoid irreversible float32 sums.
    from scipy.sparse import issparse
    from dwd.gen_dwd import GenDWD
    from dwd.gen_kern_dwd import KernGDWD
    if isinstance(clf, (GenDWD, KernGDWD)) and issparse(X):
        from dwd._sparse_features import promote_sparse_features
        source = promote_sparse_features(X, force_float64=True)
        source, y = check_real_X_y(source, y, accept_sparse='csr', dtype='numeric')
        X = source
    else:
        X, y = check_real_X_y(X, y, accept_sparse='csr', dtype='numeric')

    scorer = check_scoring(estimator=clf, scoring=scoring)
    accuracy_scoring = isinstance(scoring, str) and scoring == 'accuracy'

    # init cross-validation generator
    split_y = y
    score_y = None
    variable_width = y.dtype.kind == 'T'
    unicode_types = {}
    if (y.dtype.kind in 'UT' or (y.dtype.kind == 'O' and
            all(_plain_unicode_scalar(value, unicode_types) for value in y))):
        # Stock sklearn splitters and named scorers may reject StringDType.
        # Object strings preserve the scalar values, including trailing NULs.
        strings = y.astype(object) if variable_width else y
        escaped = any(map(_contains_nul, strings))
        if escaped:
            # sklearn can collapse 'x' and 'x\0' while collecting metric labels.
            # Escaped strings keep equality, lexical order and string pos_label
            # semantics. Keep missing-value sentinels available for validation.
            strings = _metric_string_array(strings, escaped=True)
        cv = check_cv(cv, y=strings, classifier=is_classifier(clf))
        if _stock_stratified_splitter(cv):
            split_y = strings
        if is_classifier(clf):
            scorer, score_y = _string_cv_scorer(
                scorer, strings, escaped, variable_width, named=isinstance(scoring, str))
    else:
        cv = check_cv(cv, y=y, classifier=is_classifier(clf))
    folds = list(cv.split(X, split_y))
    n_folds = len(folds)

    # get tuning path for each fold
    all_cv_results = []
    for f_idx, (train, test) in enumerate(folds):
        y_train = y[train]
        y_test = y[test]

        # clone(clf) is critical to send a copy! otherwise clf gets modified
        fold_results = get_path_scores(clf=clone(clf),
                                       X_train=None,
                                       y_train=y_train,
                                       X_test=None,
                                       y_test=y_test,
                                       scorer=scorer,
                                       params=params,
                                       fold_index=f_idx,
                                       _accuracy_scoring=accuracy_scoring,
                                       _score_targets=None if score_y is None else (score_y[train], score_y[test]),
                                       _fold_source=(X, train, test))

        all_cv_results.append(fold_results)

    # aggregate metrics of interst over folds
    agg_results = {'params': all_param_settings}
    metric_keys = ['test_score', 'train_score', 'runtime']
    for metric in metric_keys:
        agg_results['mean_' + metric] = []
        agg_results['std_' + metric] = []
    accuracy_means = {}
    if accuracy_scoring:
        for metric in ('test_score', 'train_score'):
            accuracy_means[metric] = _accuracy_means(all_cv_results, metric, n_settings)
            agg_results['mean_' + metric + '_fraction'] = [
                [value.numerator, value.denominator] for value in accuracy_means[metric]]

    for s in range(n_settings):
        for metric in metric_keys:

            # values of the metric for a given parameter setting across
            # all folds
            vals = [all_cv_results[f][metric][s] for f in range(n_folds)]

            mean = (float(accuracy_means[metric][s]) if metric in accuracy_means
                    else np.mean(vals))
            if metric in ('test_score', 'train_score'):
                _validate_score(mean, all_param_settings[s],
                                'mean ' + metric + ' across folds')
            agg_results['mean_' + metric].append(mean)
            agg_results['std_' + metric].append(np.std(vals))

    # get the best tuning parameter setting
    idx_best = (max(range(n_settings), key=accuracy_means['test_score'].__getitem__)
                if accuracy_scoring else int(np.argmax(agg_results['mean_test_score'])))
    best_params = all_param_settings[idx_best]
    best_score = agg_results['mean_test_score'][idx_best]
    comparison_scores = accuracy_means.get('test_score', agg_results['mean_test_score'])
    agg_results['selected'] = [s == idx_best for s in range(n_settings)]
    agg_results['tied_best'] = [bool(value == comparison_scores[idx_best])
                                for value in comparison_scores]
    agg_results['stationarity'] = [
        _stationarity_summary(fold['diagnostics'][s] for fold in all_cv_results)
        for s in range(n_settings)]
    agg_results['solver_settings'] = [
        {name: fit[name] for name in _STOPPING_PARAMETERS}
        for fit in all_cv_results[0]['diagnostics']]

    if refit_best:
        # refit classifier on full training data with best parameters
        best_clf = clone(clf)
        best_clf = best_clf.set_params(**best_params)
        best_clf = best_clf.fit(X, y)
    else:
        best_clf = None

    return best_params, best_score, best_clf, agg_results, all_cv_results


def get_path_scores(clf, X_train, y_train, X_test, y_test, scorer, params,
                    *, fold_index=None, _fold_source=None, _accuracy_scoring=False,
                    _score_targets=None):

    all_param_settings = DoL2LoD(params)
    _validate_dwd_candidate_parameters(clf, all_param_settings)

    # initalize classifier before cross validation
    score_train, score_test = (y_train, y_test) if _score_targets is None else _score_targets
    cv_results = {'params': [],
                  'train_score': [],
                  'test_score': [],
                  'runtime': [],
                  'diagnostics': [],
                  'init_time': 0.0}
    if _accuracy_scoring:
        cv_results.update({name: [] for name in
                           ('train_correct', 'test_correct', 'train_count', 'test_count')})

    # Materialize each representation at most once per fold. A candidate may
    # select a precomputed kernel even when the constructor used a named kernel.
    # The ordinary path keeps its original row-only slicing and cache reuse.
    fold_views = {}
    for param_setting in all_param_settings:
        clf.set_params(**param_setting)

        if _fold_source is not None:
            pairwise = getattr(clf, 'kernel', None) == 'precomputed'
            if pairwise not in fold_views:
                source, train, test = _fold_source
                if pairwise:
                    if source.shape[0] != source.shape[1]:
                        raise ValueError('A precomputed-kernel CV candidate requires a square input matrix.')
                    fold_views[pairwise] = (source[train, :][:, train],
                                            source[test, :][:, train])
                else:
                    fold_views[pairwise] = (source[train, :], source[test, :])
            X_train, X_test = fold_views[pairwise]

        # KernGDWD's cache depends on both this training fold and the kernel
        # parameters. Lambda and q changes can reuse the same eigensystem.
        needs_init = not cv_results['params']
        if hasattr(clf, '_cv_cache_matches'):
            needs_init = not clf._cv_cache_matches(X_train)
        if needs_init:
            start_time = time()
            clf.cv_init(X_train)
            cv_results['init_time'] += time() - start_time

        start_time = time()
        clf.fit(X_train, y_train)
        runtime = time() - start_time
        cv_results['diagnostics'].append(_cv_fit_diagnostics(clf))

        tr_score = _validate_score(scorer(clf, X_train, score_train),
                                   param_setting, 'train score', fold_index)
        tst_score = _validate_score(scorer(clf, X_test, score_test),
                                    param_setting, 'test score', fold_index)

        cv_results['params'].append(param_setting)
        cv_results['runtime'].append(runtime)
        cv_results['train_score'].append(tr_score)
        cv_results['test_score'].append(tst_score)
        if _accuracy_scoring:
            for prefix, score, count in (('train', tr_score, len(y_train)),
                                          ('test', tst_score, len(y_test))):
                cv_results[prefix + '_correct'].append(_accuracy_correct(score, count))
                cv_results[prefix + '_count'].append(count)

    return cv_results


def listify(x):
    """
    Returns a list
    """
    if isinstance(x, (str, dict)) or not hasattr(x, '__len__'):
        return [x]
    else:
        return x


def DoL2LoD(DL):
    """
    Convert a dict of value lists to its full Cartesian parameter grid.
    """
    dl = deepcopy(DL)
    for k in dl.keys():
        dl[k] = listify(dl[k])

    return list(ParameterGrid(dl))
