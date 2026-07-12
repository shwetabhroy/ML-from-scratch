"""Linear hard/soft-margin SVM from scratch, trained via sub-gradient
descent on the hinge loss (Pegasos-style update), since the hinge loss
is not differentiable at the margin.
"""
import numpy as np


class SVM:
    def __init__(self, learning_rate=0.001, lambda_param=0.01, n_iters=1000):
        self.lr = learning_rate
        self.lambda_param = lambda_param  # regularization strength (1/C)
        self.n_iters = n_iters
        self.weights = None
        self.bias = None
        self.loss_history = []

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        y_signed = np.where(y <= 0, -1, 1)  # SVM expects labels in {-1, +1}

        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0.0
        self.loss_history = []

        for _ in range(self.n_iters):
            margins = y_signed * (X @ self.weights + self.bias)
            violated = margins < 1  # points inside the margin / misclassified

            # subgradient of L = lambda*||w||^2 + (1/n) * sum(hinge_loss)
            dw = 2 * self.lambda_param * self.weights - (1 / n_samples) * (X[violated].T @ y_signed[violated])
            db = -(1 / n_samples) * np.sum(y_signed[violated])

            self.weights -= self.lr * dw
            self.bias -= self.lr * db

            hinge = np.maximum(0, 1 - margins)
            loss = self.lambda_param * np.sum(self.weights ** 2) + np.mean(hinge)
            self.loss_history.append(loss)

        return self

    def decision_function(self, X):
        X = np.asarray(X, dtype=float)
        return X @ self.weights + self.bias

    def predict(self, X):
        return np.where(self.decision_function(X) <= 0, 0, 1)
