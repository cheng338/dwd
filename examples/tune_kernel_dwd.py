"""Tune RBF kernel DWD on local training data with resumable fixed-fold CV."""
import argparse
from pathlib import Path
from zipfile import BadZipFile
import zlib

import numpy as np
from sklearn.model_selection import StratifiedKFold

from dwd.gen_kern_dwd import KernGDWD
from _grid_report import format_grid_report
from resumable_kernel_cv import run_resumable_cv


def _positive_float(value):
    number = float(value)
    if not np.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError('must be finite and greater than zero')
    return number


def _positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError('must be a positive integer')
    return number


def _seed(value):
    number = int(value)
    if not 0 <= number < 2**32:
        raise argparse.ArgumentTypeError('must be between 0 and 2**32 - 1')
    return number


def _report_stationarity(result, cv_only):
    summary = result['work_summary']
    aggregate = result.get('agg_results', {})
    for i, row in enumerate(aggregate.get('stationarity', ())):
        status = ' (selected)' if aggregate['selected'][i] else ' (tied best)' if aggregate['tied_best'][i] else ''
        reasons = ', '.join(f'{reason}={n}' for reason, n in sorted(row['termination_reasons'].items()))
        print(f"Candidate {i}{status} {aggregate['params'][i]} | CV accuracy "
              f"{aggregate['mean_test_score'][i]:.6%} | stationarity met {row['met']}, "
              f"missed {row['missed']}, unknown {row['unknown']} | stops {reasons}")
    counts = summary.get('selected_fold_stationarity')
    if counts is None:
        print('Selected candidate CV stationarity is unknown.')
    else:
        print(f"The selected candidate met the stationarity target in {counts['met']}/{summary['fold_count']} "
              f"CV folds (missed {counts['missed']}, unknown {counts['unknown']}).")
    if cv_only:
        print('Full-training refit skipped (--cv-only).')
        return
    diagnostics = summary.get('final_refit', {}).get('diagnostics') or {}
    flag = diagnostics.get('converged') if diagnostics.get('stationarity_checked') is True else None
    reason = diagnostics.get('termination_reason')
    stop = f' (stop reason {reason})' if reason else ''
    if flag is None:
        print(f'Final refit stationarity is unknown{stop}.')
    else:
        status = 'met' if flag else 'missed'
        print(f'Final refit {status} the stationarity target{stop}.')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True,
                        help='Local .npz with dense training arrays X and binary y; no pickled objects.')
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--lambd', nargs='+', type=_positive_float, required=True)
    parser.add_argument('--gamma', nargs='+', type=_positive_float, required=True)
    parser.add_argument('--folds', type=_positive_int, default=5)
    parser.add_argument('--seed', type=_seed, default=42,
                        help='Estimator and shuffled stratified-fold seed (default: 42).')
    parser.add_argument('--jobs', type=_positive_int, default=1,
                        help='Maximum simultaneous folds (default: 1).')
    parser.add_argument('--cv-native-threads', type=_positive_int, default=1,
                        help='Native threads per CV worker (default: 1). Budget jobs times this value.')
    parser.add_argument('--cv-memory-budget-mib', type=_positive_float,
                        help='Optional total CV-worker memory allowance in MiB; requires --cv-worker-memory-mib.')
    parser.add_argument('--cv-worker-memory-mib', type=_positive_float,
                        help='Caller-estimated memory per CV worker in MiB, including headroom; '
                             'requires --cv-memory-budget-mib. These allowances only cap worker count.')
    parser.add_argument('--final-native-threads', type=_positive_int, choices=(1,), default=1,
                        help='Timed final scaling and fitting use one native thread.')
    parser.add_argument('--stopping', choices=('objective', 'optimality', 'fixed'), default='objective',
                        help='Stopping rule for every CV fit and the final refit (default: objective).')
    parser.add_argument('--max-iter', type=_positive_int, default=100,
                        help='Maximum MM updates per solver attempt (default: 100).')
    parser.add_argument('--tol', type=_positive_float, default=1e-6,
                        help='Stationarity tolerance for convergence checks (default: 1e-6).')
    parser.add_argument('--scale', action='store_true', help='Fit StandardScaler within each training fold.')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--cv-only', action='store_true', help='Skip the fresh full-training refit.')
    args = parser.parse_args(argv)
    if args.folds < 2:
        parser.error('--folds must be at least two')
    if (args.cv_memory_budget_mib is None) != (args.cv_worker_memory_mib is None):
        parser.error('supply both --cv-memory-budget-mib and --cv-worker-memory-mib')
    if (args.cv_memory_budget_mib is not None
            and args.cv_memory_budget_mib < args.cv_worker_memory_mib):
        parser.error('the CV memory budget must admit at least one worker allowance')
    if args.data.suffix.lower() != '.npz':
        parser.error('--data must be a .npz file')
    try:
        with args.data.open('rb') as stream:
            source = np.load(stream, allow_pickle=False)
            if not isinstance(source, np.lib.npyio.NpzFile):
                raise ValueError('--data must contain an NPZ archive, not an NPY array')
            with source:
                X, y = source['X'], source['y']
    except (KeyError, OSError, ValueError, EOFError, BadZipFile, zlib.error) as error:
        parser.error('Could not read training arrays X and y: ' + str(error))
    model = KernGDWD(kernel='rbf', random_state=args.seed, max_iter=args.max_iter,
                     stopping=args.stopping, tol=args.tol)
    result = run_resumable_cv(
        model, X, y,
        {'lambd': args.lambd, 'kernel_kws': [{'gamma': gamma} for gamma in args.gamma]},
        args.run_dir, cv=StratifiedKFold(args.folds, shuffle=True, random_state=args.seed),
        jobs=args.jobs, resume=args.resume, scale=args.scale, refit_best=not args.cv_only,
        final_native_threads=args.final_native_threads, cv_native_threads=args.cv_native_threads,
        cv_memory_budget_mib=args.cv_memory_budget_mib, cv_worker_memory_mib=args.cv_worker_memory_mib)
    print(format_grid_report(result['finite_grid_report']))
    print('Selected parameters:', result['best_params'])
    print(f'Solver settings for CV and refit: stopping={model.stopping}, max_iter={model.max_iter}, '
          f'obj_tol={model.obj_tol:g}, tol={model.tol:g}.')
    _report_stationarity(result, args.cv_only)
    print('Work summary:', result['work_summary'])
    print('Results saved in:', args.run_dir.absolute())
    return result


if __name__ == '__main__':
    main()
