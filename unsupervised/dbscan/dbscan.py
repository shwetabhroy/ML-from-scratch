"""DBSCAN (Density-Based Spatial Clustering) from scratch.

Labels: cluster ids start at 0. Noise points are labeled -1.
"""
import numpy as np


class DBSCAN:
    def __init__(self, eps=0.5, min_samples=5):
        self.eps = eps
        self.min_samples = min_samples
        self.labels_ = None

    def _region_query(self, X, idx):
        distances = np.linalg.norm(X - X[idx], axis=1)
        return np.where(distances <= self.eps)[0]

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        n_samples = X.shape[0]
        labels = np.full(n_samples, -1)   # -1 = unvisited / noise (until proven core/border)
        visited = np.zeros(n_samples, dtype=bool)
        cluster_id = -1

        for idx in range(n_samples):
            if visited[idx]:
                continue
            visited[idx] = True
            neighbors = self._region_query(X, idx)

            if len(neighbors) < self.min_samples:
                labels[idx] = -1  # noise (may be reclaimed as border point later)
                continue

            cluster_id += 1
            labels[idx] = cluster_id
            seeds = list(neighbors)

            i = 0
            while i < len(seeds):
                n_idx = seeds[i]
                if not visited[n_idx]:
                    visited[n_idx] = True
                    n_neighbors = self._region_query(X, n_idx)
                    if len(n_neighbors) >= self.min_samples:
                        seeds.extend(n_idx2 for n_idx2 in n_neighbors if n_idx2 not in seeds)
                if labels[n_idx] == -1:
                    labels[n_idx] = cluster_id
                i += 1

        self.labels_ = labels
        return self

    def fit_predict(self, X):
        self.fit(X)
        return self.labels_
