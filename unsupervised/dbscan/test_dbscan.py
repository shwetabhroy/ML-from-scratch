import numpy as np
from dbscan import DBSCAN


def test_two_dense_clusters_and_noise():
    rng = np.random.default_rng(0)
    cluster_a = rng.normal(loc=[0, 0], scale=0.2, size=(40, 2))
    cluster_b = rng.normal(loc=[10, 10], scale=0.2, size=(40, 2))
    noise = np.array([[5, 5], [-8, 8]])  # far from both clusters
    X = np.vstack([cluster_a, cluster_b, noise])

    model = DBSCAN(eps=0.6, min_samples=5).fit(X)
    labels = model.labels_

    assert len(np.unique(labels[:40])) == 1  # cluster_a is one cluster
    assert len(np.unique(labels[40:80])) == 1  # cluster_b is one cluster
    assert labels[80] == -1 and labels[81] == -1  # isolated points -> noise
    assert labels[0] != labels[40]  # different clusters get different ids


def test_single_dense_blob_has_no_noise():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(50, 2), scale=0.5)
    model = DBSCAN(eps=1.5, min_samples=3).fit(X)
    assert np.all(model.labels_ != -1)


def test_fit_predict_matches_fit_labels():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(30, 2))
    model = DBSCAN(eps=1.0, min_samples=3)
    labels = model.fit_predict(X)
    assert np.array_equal(labels, model.labels_)
