"""Random Forest Classifier from scratch, built on the project's own
DecisionTreeClassifier. Adds bootstrap sampling (bagging) and random
feature subsampling per tree for decorrelation.
"""
import sys, os
import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "decision_tree"))
from decision_tree import DecisionTreeClassifier  # noqa: E402


class RandomForestClassifier:
    def __init__(self, n_estimators=10, max_depth=10, min_samples_split=2,
                 max_features="sqrt", criterion="gini", random_state=None):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.criterion = criterion
        self.rng = np.random.default_rng(random_state)
        self.trees = []          # list of (tree, feature_indices)

    def _n_features_to_use(self, n_features):
        if self.max_features == "sqrt":
            return max(1, int(np.sqrt(n_features)))
        if self.max_features == "log2":
            return max(1, int(np.log2(n_features)))
        if isinstance(self.max_features, int):
            return min(self.max_features, n_features)
        return n_features  # "all" or None

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        n_samples, n_features = X.shape
        n_sub = self._n_features_to_use(n_features)

        self.trees = []
        for _ in range(self.n_estimators):
            sample_idx = self.rng.integers(0, n_samples, size=n_samples)  # bootstrap
            feat_idx = self.rng.choice(n_features, size=n_sub, replace=False)

            tree = DecisionTreeClassifier(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                criterion=self.criterion,
            )
            tree.fit(X[sample_idx][:, feat_idx], y[sample_idx])
            self.trees.append((tree, feat_idx))

        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        all_preds = np.array([
            tree.predict(X[:, feat_idx]) for tree, feat_idx in self.trees
        ])  # shape: (n_estimators, n_samples)

        # majority vote per sample
        def majority(col):
            values, counts = np.unique(col, return_counts=True)
            return values[np.argmax(counts)]

        return np.apply_along_axis(majority, axis=0, arr=all_preds)
