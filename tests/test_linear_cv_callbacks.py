"""Native linear CV must use the training features current at fit time."""

import numpy as np
import pytest

from dwd.gen_dwd import GenDWDCV


def test_fold_scores_use_features_present_after_cloning():
    X = np.zeros((20, 2))
    y = np.arange(len(X)) % 2

    class UpdateFeaturesOnClone(np.random.RandomState):
        def __deepcopy__(self, memo):
            X[:, 0] = 2 * y - 1
            return np.random.RandomState(13)

    model = GenDWDCV(lambd_vals=(0.1, 0.2), q_vals=(1,), max_iter=1,
                     random_state=UpdateFeaturesOnClone(13),
                     cv=[(np.arange(14), np.arange(14, 20))]).fit(X, y)
    fold = model.all_cv_results_[0]
    assert fold['train_score'] == [1.0, 1.0]
    assert fold['test_score'] == [1.0, 1.0]


def test_candidate_rejects_eigenpairs_when_initialization_changes_its_features():
    X = np.arange(40, dtype=float).reshape(20, 2)
    y = np.arange(len(X)) % 2
    train_features = None

    def score(model, features, labels):
        nonlocal train_features
        if len(features) == 14:
            train_features = features
        return model.score(features, labels)

    class UpdateFeaturesOnDraw(np.random.RandomState):
        def __deepcopy__(self, memo):
            return type(self)(13)

        def normal(self, *args, **kwargs):
            if train_features is not None:
                # The first candidate has already scored this training fold.
                train_features[0, 0] += 10
            return super().normal(*args, **kwargs)

    model = GenDWDCV(lambd_vals=(0.1, 0.2), q_vals=(1,), max_iter=1,
                     initialization='random', random_state=UpdateFeaturesOnDraw(13),
                     scoring=score, cv=[(np.arange(14), np.arange(14, 20))])
    with pytest.raises(ValueError, match='Supplied eigenpairs failed validation'):
        model.fit(X, y)
    assert train_features[0, 0] == 10
