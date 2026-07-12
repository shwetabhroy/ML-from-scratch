"""K-Means clustering from scratch (Lloyd's algorithm)."""
import numpy as np


class KMeans:
    def __init__(self, n_clusters=3, max_iters=300, tol=1e-4, random_state=None):
        self.n_clusters = n_clusters
        self.max_iters = max_iters
        self.tol = tol
        self.rng = np.random.default_rng(random_state)
        self.centroids = None
        self.labels_ = None
        self.inertia_ = None

    def _init_centroids(self, X):
        idx = self.rng.choice(X.shape[0], size=self.n_clusters, replace=False)
        return X[idx].copy()

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        self.centroids = self._init_centroids(X)

        for _ in range(self.max_iters):
            distances = self._distances_to_centroids(X)
            labels = np.argmin(distances, axis=1)

            new_centroids = np.array([
                X[labels == k].mean(axis=0) if np.any(labels == k) else self.centroids[k]
                for k in range(self.n_clusters)
            ])

            shift = np.linalg.norm(new_centroids - self.centroids)
            self.centroids = new_centroids
            if shift < self.tol:
                break

        self.labels_ = labels
        self.inertia_ = self._inertia(X, labels)
        return self

    def _distances_to_centroids(self, X):
        # (n_samples, n_clusters) matrix of squared Euclidean distances
        return np.array([
            np.sum((X - c) ** 2, axis=1) for c in self.centroids
        ]).T

    def _inertia(self, X, labels):
        return sum(
            np.sum((X[labels == k] - self.centroids[k]) ** 2)
            for k in range(self.n_clusters)
        )

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        distances = self._distances_to_centroids(X)
        return np.argmin(distances, axis=1)
