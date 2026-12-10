"""Public prediction and checkpoint contracts for named input to resumable CV."""
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from sklearn import config_context
from sklearn.model_selection import StratifiedKFold

import dwd
from dwd.gen_kern_dwd import KernGDWD


EXAMPLES = Path(__file__).resolve().parents[1] / 'examples'
pytestmark = pytest.mark.filterwarnings('error:.*feature names.*:UserWarning')
VALUES = np.array([[-5, 0], [5, 0], [-4, 4], [4, 4], [-3, -3], [3, -3],
                   [-2, 1], [2, 1], [-7, 2], [7, 2], [-6, 3], [6, 3]], dtype=float)
Y = np.tile([-7, 9], len(VALUES) // 2)


@pytest.fixture
def example(monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLES))
    import resumable_kernel_cv
    # Exercise real fits and checkpoint I/O with a fixed machine identity.
    monkeypatch.setattr(resumable_kernel_cv, 'runtime_fingerprint',
                        lambda **options: {'native_pools': []})
    return resumable_kernel_cv


def search(example, X, directory, *, cv=2, **options):
    model = KernGDWD(kernel='linear', backend='spectral', random_state=23,
                     stopping='fixed', max_iter=5)
    return example.run_resumable_cv(model, X, Y, {'lambd': [.05, .5]},
                                    directory, cv=cv, **options)


def as_frame(values, labels):
    pd = pytest.importorskip('pandas')
    return pd.DataFrame(values, columns=pd.Index(labels, dtype=object))


@pytest.mark.parametrize('scale,output', [(False, 'default'), (True, 'default'), (True, 'pandas')])
@pytest.mark.parametrize('names', [(np.str_('signal'), np.str_('offset')),
                                   ('signal', np.str_('signal\0'))],
                         ids=['numpy', 'mixed-trailing-nul'])
def test_named_refit_preserves_scores_and_checks_raw_queries(example, tmp_path, scale, output, names):
    train = as_frame(VALUES, names)
    exact_names = [str.__str__(name) for name in names]
    query_values = np.array([[-1.5, .5], [1.5, .5]])
    query = as_frame(query_values, exact_names)
    with config_context(transform_output=output):
        control = search(example, VALUES, tmp_path / 'array', scale=scale)
        result = search(example, train, tmp_path / 'named', scale=scale)
        assert result['best_params'] == control['best_params']
        assert result['best_score'] == control['best_score']
        for actual, expected in zip(result['all_cv_results'], control['all_cv_results'], strict=True):
            for key in ('train_correct', 'test_correct', 'train_score', 'test_score'):
                assert_array_equal(actual[key], expected[key])

        model = result['best_clf']
        boundary = result['scaler'] if scale else model
        assert list(boundary.feature_names_in_) == exact_names
        assert list(map(type, train.columns)) == list(map(type, names))
        assert list(train.columns) == list(names)

        check = boundary.transform if scale else model.predict
        query_input = check(query) if scale else query
        control_input = control['scaler'].transform(query_values) if scale else query_values
        if scale:
            assert_allclose(query_input, control_input, rtol=2e-14, atol=2e-14)
            if output == 'pandas':
                assert list(query_input.columns) == exact_names
        assert_array_equal(model.predict(query_input), [-7, 9])
        assert_allclose(model.decision_function(query_input),
                        control['best_clf'].decision_function(control_input),
                        rtol=2e-13, atol=2e-13)

        # Both bad queries use only NumPy string labels. Stock sklearn can
        # otherwise see these as an unnamed table and just issue a warning.
        for labels in (exact_names[::-1], ['replacement', exact_names[1]]):
            with pytest.raises(ValueError):
                check(as_frame(query_values, [np.str_(s) for s in labels]))
        with pytest.warns(UserWarning, match='does not have valid feature names') as emitted:
            assert_allclose(check(query_values), check(query))
        assert len(emitted) == 1


@pytest.mark.parametrize('scale', [False, True])
def test_schema_controls_replay_and_each_requested_refit(example, tmp_path, scale):
    directory = tmp_path / 'run'
    names = ['signal\0', '\U0001f680']
    first = search(example, as_frame(VALUES, names), directory, scale=scale)
    assert first['work_summary']['executed_evaluations'] == 4
    receipts = {p: p.read_bytes() for p in (directory / 'receipts').rglob('*.json')}
    assert len(receipts) == 4
    # Changes in spelling, order and the presence of names matter even when
    # all feature values are identical, including a JSON Unicode escape collision.
    for labels in (['signal', names[1]], names[::-1], [names[0], '\ud83d\ude80'], None):
        frame = VALUES if labels is None else as_frame(VALUES, labels)
        with pytest.raises(example.CheckpointError, match='identity'):
            search(example, frame, directory, resume=True, refit_best=False, scale=scale)
    assert all(p.read_bytes() == saved for p, saved in receipts.items())

    matching = as_frame(VALUES, [np.str_(s) for s in names])
    matching.index = range(100, 100 + len(VALUES))
    for refit in (False, True):
        replay = search(example, matching, directory, resume=True, refit_best=refit, scale=scale)
        work = replay['work_summary']
        assert (work['executed_evaluations'], work['replayed_evaluations']) == (0, 4)
        assert work['final_refit']['performed'] is refit
        if refit:
            assert replay['best_clf'] is not first['best_clf']
            boundary = replay['scaler'] if scale else replay['best_clf']
            assert list(boundary.feature_names_in_) == names
            query = replay['scaler'].transform(matching) if scale else matching
            assert_array_equal(replay['best_clf'].predict(query), Y)
        else:
            assert replay['scaler'] is None
            assert replay['best_clf'] is None


@pytest.mark.parametrize('scale', [False, True])
def test_positional_frames_share_array_receipts_and_warning_policy(example, tmp_path, scale):
    directory = tmp_path / 'positional'
    search(example, VALUES, directory, refit_best=False, scale=scale)
    replay = search(example, as_frame(VALUES, [10, 20]), directory, resume=True, scale=scale)
    assert replay['work_summary']['replayed_evaluations'] == 4
    boundary = replay['scaler'] if scale else replay['best_clf']
    assert not hasattr(boundary, 'feature_names_in_')
    check = boundary.transform if scale else boundary.predict
    with pytest.warns(UserWarning, match='X has feature names') as emitted:
        assert_allclose(check(as_frame(VALUES, ['signal', 'offset'])), check(VALUES))
    assert len(emitted) == 1
    with pytest.raises(example.CheckpointError, match='identity'):
        search(example, as_frame(VALUES, ['signal', 'offset']), directory, resume=True, scale=scale)


def test_refit_owns_the_column_names_and_values_seen_before_splitting(example, tmp_path):
    names = ['signal', np.str_('offset\0')]
    original = as_frame(VALUES.copy(), names)
    caller = original.copy()

    class Splitter:
        def split(self, X, y):
            caller.columns = ['new signal', 'new offset']
            caller.iloc[:, :] = 0.
            yield from StratifiedKFold(2).split(X, y)

    directory = tmp_path / 'owned'
    result = search(example, caller, directory, scale=True, cv=Splitter())
    assert list(result['scaler'].feature_names_in_) == ['signal', 'offset\0']
    assert_array_equal(result['best_clf'].predict(result['scaler'].transform(original)), Y)
    replay = search(example, original, directory, scale=True, resume=True, refit_best=False)
    assert replay['work_summary']['replayed_evaluations'] == 4


@pytest.mark.parametrize('refit_best', [False, True])
def test_named_frame_width_matches_owned_features_before_splitting(example, tmp_path, refit_best):
    pd = pytest.importorskip('pandas')

    class ProjectedFrame(pd.DataFrame):
        def __array__(self, *args, **kwargs):
            return super().__array__(*args, **kwargs)[:, :1]

    class UnexpectedSplitter:
        def split(self, X, y):
            pytest.fail('Width must be validated before creating folds.')

    frame = ProjectedFrame(VALUES, columns=['signal', 'offset'])
    directory = tmp_path / 'run'
    with pytest.raises(ValueError, match='2 column names.*numeric feature width is 1'):
        search(example, frame, directory, cv=UnexpectedSplitter(), refit_best=refit_best)
    assert not directory.exists()


def test_array_search_with_scaling_runs_without_pandas(tmp_path):
    script = """
import sys
class NoPandas:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] == 'pandas':
            raise ModuleNotFoundError('pandas absent in this probe', name=fullname)
assert 'pandas' not in sys.modules
sys.meta_path.insert(0, NoPandas())
sys.path[:0] = sys.argv[1:3]
import numpy as np
import resumable_kernel_cv as example
from dwd.gen_kern_dwd import KernGDWD
example.runtime_fingerprint = lambda **options: {'native_pools': []}
y = np.tile([-1, 1], 4)
model = KernGDWD(kernel='linear', random_state=3, stopping='fixed', max_iter=5)
result = example.run_resumable_cv(model, y[:, None], y, {}, sys.argv[3], cv=2, scale=True)
np.testing.assert_array_equal(result['best_clf'].predict(result['scaler'].transform(y[:, None])), y)
assert 'pandas' not in sys.modules
"""
    child = subprocess.run([sys.executable, '-IB', '-c', script, str(EXAMPLES),
                            str(Path(dwd.__file__).resolve().parents[1]), str(tmp_path / 'run')],
                           cwd=tmp_path, capture_output=True, text=True, timeout=60)
    assert child.returncode == 0, child.stdout + child.stderr
