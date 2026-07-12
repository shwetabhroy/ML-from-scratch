import numpy as np
from svm import SVM


def test_linearly_separable_classes():
    rng = np.random.default_rng(0)
    X0 = rng.normal(loc=-3, scale=0.4, size=(50, 2))
    X1 = rng.normal(loc=3, scale=0.4, size=(50, 2))
    X = np.vstack([X0, X1])
    y = np.array([0] * 50 + [1] * 50)

    model = SVM(learning_rate=0.01, n_iters=2000).fit(X, y)
    preds = model.predict(X)
    assert np.mean(preds == y) > 0.95


def test_loss_decreases():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(80, 2))
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    model = SVM(learning_rate=0.01, n_iters=500).fit(X, y)
    assert model.loss_history[-1] < model.loss_history[0]


def test_decision_function_sign_matches_prediction():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(40, 2))
    y = (X[:, 0] > 0).astype(int)
    model = SVM(n_iters=300).fit(X, y)
    scores = model.decision_function(X)
    preds = model.predict(X)
    assert np.all((scores > 0) == (preds == 1))
