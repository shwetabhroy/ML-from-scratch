"""Linear Regression from scratch.

Two fit strategies:
  - gradient descent (default): scales to large datasets
  - normal equation: closed-form, exact, O(n_features^3)
"""
import numpy as np


class LinearRegression:
    def __init__(self, learning_rate=0.01, n_iters=1000, method="gd"):
        self.lr = learning_rate
        self.n_iters = n_iters
        self.method = method
        self.weights = None
        self.bias = None
        self.loss_history = []

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        n_samples, n_features = X.shape

        if self.method == "normal_equation":
            X_b = np.hstack([np.ones((n_samples, 1)), X])
            theta = np.linalg.pinv(X_b.T @ X_b) @ X_b.T @ y
            self.bias, self.weights = theta[0], theta[1:]
            return self

        self.weights = np.zeros(n_features)
        self.bias = 0.0
        self.loss_history = []

        for _ in range(self.n_iters):
            y_pred = X @ self.weights + self.bias
            error = y_pred - y

            dw = (2 / n_samples) * (X.T @ error)
            db = (2 / n_samples) * np.sum(error)

            self.weights -= self.lr * dw
            self.bias -= self.lr * db

            self.loss_history.append(np.mean(error ** 2))

        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        return X @ self.weights + self.bias
