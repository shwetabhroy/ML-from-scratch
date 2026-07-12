import numpy as np
from logistic_regression import LogisticRegression, _sigmoid


def test_sigmoid_bounds():
    assert _sigmoid(0) == 0.5
    assert _sigmoid(100) > 0.999
    assert _sigmoid(-100) < 0.001


def test_linearly_separable_classes():
    rng = np.random.default_rng(1)
    X0 = rng.normal(loc=-2, scale=0.5, size=(50, 2))
    X1 = rng.normal(loc=2, scale=0.5, size=(50, 2))
    X = np.vstack([X0, X1])
    y = np.array([0] * 50 + [1] * 50)

    model = LogisticRegression(learning_rate=0.5, n_iters=2000).fit(X, y)
    preds = model.predict(X)
    accuracy = np.mean(preds == y)
    assert accuracy > 0.95


def test_loss_decreases():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(100, 2))
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    model = LogisticRegression(learning_rate=0.3, n_iters=500).fit(X, y)
    assert model.loss_history[-1] < model.loss_history[0]


def test_predict_proba_in_range():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(20, 2))
    y = (X[:, 0] > 0).astype(int)
    model = LogisticRegression(n_iters=200).fit(X, y)
    probs = model.predict_proba(X)
    assert np.all((probs >= 0) & (probs <= 1))
