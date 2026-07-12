"""Decision Tree Classifier from scratch (CART-style, Gini or entropy)."""
import numpy as np


class _Node:
    __slots__ = ("feature", "threshold", "left", "right", "value")

    def __init__(self, feature=None, threshold=None, left=None, right=None, value=None):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value  # set only on leaf nodes

    def is_leaf(self):
        return self.value is not None


def _gini(y):
    _, counts = np.unique(y, return_counts=True)
    p = counts / counts.sum()
    return 1 - np.sum(p ** 2)


def _entropy(y):
    _, counts = np.unique(y, return_counts=True)
    p = counts / counts.sum()
    return -np.sum(p * np.log2(p + 1e-12))


class DecisionTreeClassifier:
    def __init__(self, max_depth=10, min_samples_split=2, criterion="gini"):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.criterion = criterion
        self._impurity_fn = _gini if criterion == "gini" else _entropy
        self.root = None

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.root = self._grow(X, y, depth=0)
        return self

    def _grow(self, X, y, depth):
        n_samples, n_features = X.shape
        n_classes = len(np.unique(y))

        if (depth >= self.max_depth or n_classes == 1 or n_samples < self.min_samples_split):
            return _Node(value=self._leaf_value(y))

        best_feat, best_thresh, best_gain = self._best_split(X, y, n_features)
        if best_gain <= 0:
            return _Node(value=self._leaf_value(y))

        left_mask = X[:, best_feat] <= best_thresh
        right_mask = ~left_mask

        left = self._grow(X[left_mask], y[left_mask], depth + 1)
        right = self._grow(X[right_mask], y[right_mask], depth + 1)
        return _Node(feature=best_feat, threshold=best_thresh, left=left, right=right)

    def _best_split(self, X, y, n_features):
        parent_impurity = self._impurity_fn(y)
        best_gain, best_feat, best_thresh = -1, None, None

        for feat in range(n_features):
            thresholds = np.unique(X[:, feat])
            for t in thresholds:
                left_mask = X[:, feat] <= t
                right_mask = ~left_mask
                if left_mask.sum() == 0 or right_mask.sum() == 0:
                    continue

                n = len(y)
                w_left, w_right = left_mask.sum() / n, right_mask.sum() / n
                child_impurity = (w_left * self._impurity_fn(y[left_mask]) +
                                   w_right * self._impurity_fn(y[right_mask]))
                gain = parent_impurity - child_impurity

                if gain > best_gain:
                    best_gain, best_feat, best_thresh = gain, feat, t

        return best_feat, best_thresh, best_gain

    @staticmethod
    def _leaf_value(y):
        values, counts = np.unique(y, return_counts=True)
        return values[np.argmax(counts)]

    def _predict_one(self, x, node):
        if node.is_leaf():
            return node.value
        branch = node.left if x[node.feature] <= node.threshold else node.right
        return self._predict_one(x, branch)

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        return np.array([self._predict_one(x, self.root) for x in X])
