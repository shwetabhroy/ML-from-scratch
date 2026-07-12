import numpy as np
from linear_regression import LinearRegression


def test_perfect_linear_fit_gd():
    X = np.array([[1], [2], [3], [4], [5]], dtype=float)
    y = np.array([3, 5, 7, 9, 11], dtype=float)  # y = 2x + 1
    model = LinearRegression(learning_rate=0.05, n_iters=3000)
    model.fit(X, y)
    preds = model.predict(X)
    assert np.allclose(preds, y, atol=0.1)
    assert abs(model.weights[0] - 2) < 0.1
    assert abs(model.bias - 1) < 0.1


def test_normal_equation_matches_gd():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(100, 3))
    true_w = np.array([1.5, -2.0, 0.5])
    y = X @ true_w + 4.0

    gd = LinearRegression(learning_rate=0.1, n_iters=5000).fit(X, y)
    ne = LinearRegression(method="normal_equation").fit(X, y)

    assert np.allclose(gd.weights, ne.weights, atol=0.05)
    assert np.allclose(gd.bias, ne.bias, atol=0.05)


def test_loss_decreases():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 2))
    y = X @ np.array([2.0, -1.0]) + 1.0 + rng.normal(scale=0.1, size=50)
    model = LinearRegression(learning_rate=0.05, n_iters=500).fit(X, y)
    assert model.loss_history[-1] < model.loss_history[0]
