import numpy as np
from kmeans import KMeans


def test_recovers_three_well_separated_blobs():
    rng = np.random.default_rng(0)
    blob0 = rng.normal(loc=[-10, -10], scale=0.5, size=(30, 2))
    blob1 = rng.normal(loc=[10, -10], scale=0.5, size=(30, 2))
    blob2 = rng.normal(loc=[0, 10], scale=0.5, size=(30, 2))
    X = np.vstack([blob0, blob1, blob2])

    model = KMeans(n_clusters=3, random_state=42).fit(X)
    labels = model.labels_

    # each true blob should map to exactly one cluster label (label permutation-invariant check)
    for blob_slice in [slice(0, 30), slice(30, 60), slice(60, 90)]:
        assert len(np.unique(labels[blob_slice])) == 1


def test_inertia_decreases_with_more_clusters():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(100, 2))
    inertia_1 = KMeans(n_clusters=1, random_state=0).fit(X).inertia_
    inertia_5 = KMeans(n_clusters=5, random_state=0).fit(X).inertia_
    assert inertia_5 < inertia_1


def test_predict_matches_fit_labels_on_training_data():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(60, 2))
    model = KMeans(n_clusters=3, random_state=5).fit(X)
    assert np.array_equal(model.predict(X), model.labels_)
