import numpy as np
from naive_bayes import GaussianNB


def test_well_separated_gaussians():
    rng = np.random.default_rng(0)
    X0 = rng.normal(loc=-5, scale=1.0, size=(100, 2))
    X1 = rng.normal(loc=5, scale=1.0, size=(100, 2))
    X = np.vstack([X0, X1])
    y = np.array([0] * 100 + [1] * 100)

    model = GaussianNB().fit(X, y)
    preds = model.predict(X)
    assert np.mean(preds == y) > 0.97


def test_priors_sum_to_one():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(50, 3))
    y = rng.integers(0, 3, size=50)
    model = GaussianNB().fit(X, y)
    assert np.isclose(model.priors_.sum(), 1.0)


def test_three_class_separation():
    rng = np.random.default_rng(2)
    X = np.vstack([
        rng.normal(loc=-6, size=(30, 2)),
        rng.normal(loc=0, size=(30, 2)),
        rng.normal(loc=6, size=(30, 2)),
    ])
    y = np.array([0] * 30 + [1] * 30 + [2] * 30)
    model = GaussianNB().fit(X, y)
    preds = model.predict(X)
    assert np.mean(preds == y) > 0.9
