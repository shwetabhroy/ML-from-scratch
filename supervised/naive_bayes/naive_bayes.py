"""Gaussian Naive Bayes from scratch.

Assumes each feature is conditionally Gaussian given the class, and that
features are independent given the class (the "naive" assumption).
"""
import numpy as np


class GaussianNB:
    def __init__(self, var_smoothing=1e-9):
        self.var_smoothing = var_smoothing
        self.classes_ = None
        self.priors_ = None      # P(class)
        self.means_ = None       # mean per class per feature
        self.vars_ = None        # variance per class per feature

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        n_features = X.shape[1]
        n_classes = len(self.classes_)

        self.priors_ = np.zeros(n_classes)
        self.means_ = np.zeros((n_classes, n_features))
        self.vars_ = np.zeros((n_classes, n_features))

        max_var = X.var(axis=0).max()
        eps = self.var_smoothing * max_var

        for i, c in enumerate(self.classes_):
            X_c = X[y == c]
            self.priors_[i] = X_c.shape[0] / X.shape[0]
            self.means_[i] = X_c.mean(axis=0)
            self.vars_[i] = X_c.var(axis=0) + eps

        return self

    def _log_gaussian(self, X, mean, var):
        # log N(x; mean, var), summed across independent features
        return -0.5 * np.sum(np.log(2 * np.pi * var) + ((X - mean) ** 2) / var, axis=1)

    def predict_log_proba(self, X):
        X = np.asarray(X, dtype=float)
        log_probs = np.zeros((X.shape[0], len(self.classes_)))
        for i in range(len(self.classes_)):
            log_likelihood = self._log_gaussian(X, self.means_[i], self.vars_[i])
            log_probs[:, i] = np.log(self.priors_[i]) + log_likelihood
        return log_probs

    def predict(self, X):
        log_probs = self.predict_log_proba(X)
        return self.classes_[np.argmax(log_probs, axis=1)]
