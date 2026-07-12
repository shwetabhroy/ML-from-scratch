import numpy as np
from random_forest import RandomForestClassifier


def test_perfectly_separable_data():
    rng = np.random.default_rng(0)
    X0 = rng.normal(loc=-3, scale=0.3, size=(40, 4))
    X1 = rng.normal(loc=3, scale=0.3, size=(40, 4))
    X = np.vstack([X0, X1])
    y = np.array([0] * 40 + [1] * 40)

    forest = RandomForestClassifier(n_estimators=15, max_depth=5, random_state=1).fit(X, y)
    preds = forest.predict(X)
    assert np.mean(preds == y) > 0.95


def test_more_trees_is_at_least_as_stable():
    rng = np.random.default_rng(7)
    X = rng.normal(size=(150, 5))
    y = (X[:, 0] + X[:, 1] - X[:, 2] > 0).astype(int)

    small_forest = RandomForestClassifier(n_estimators=3, max_depth=4, random_state=1).fit(X, y)
    big_forest = RandomForestClassifier(n_estimators=30, max_depth=4, random_state=1).fit(X, y)

    acc_small = np.mean(small_forest.predict(X) == y)
    acc_big = np.mean(big_forest.predict(X) == y)
    assert acc_big >= acc_small - 0.05  # forest should not be drastically worse


def test_feature_subsampling_shapes():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(60, 9))
    y = rng.integers(0, 2, size=60)
    forest = RandomForestClassifier(n_estimators=5, max_features="sqrt", random_state=3).fit(X, y)
    for _, feat_idx in forest.trees:
        assert len(feat_idx) == 3  # sqrt(9) == 3
