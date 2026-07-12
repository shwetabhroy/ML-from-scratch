import numpy as np
from pca import PCA


def test_explained_variance_ratio_sums_below_one():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(100, 5))
    model = PCA(n_components=3).fit(X)
    assert 0 < model.explained_variance_ratio_.sum() <= 1.0


def test_first_component_captures_most_variance_direction():
    rng = np.random.default_rng(1)
    # data stretched mostly along x-axis
    X = np.column_stack([rng.normal(scale=10, size=200), rng.normal(scale=0.1, size=200)])
    model = PCA(n_components=1).fit(X)
    # first principal component should align (up to sign) with the x-axis
    assert abs(model.components_[0][0]) > abs(model.components_[0][1])


def test_reconstruction_with_full_components_is_lossless():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(50, 4))
    model = PCA(n_components=4)  # keep all components: should fully reconstruct
    X_transformed = model.fit_transform(X)
    X_reconstructed = model.inverse_transform(X_transformed)
    assert np.allclose(X, X_reconstructed, atol=1e-8)


def test_transform_reduces_dimensionality():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(30, 10))
    model = PCA(n_components=2).fit(X)
    X_t = model.transform(X)
    assert X_t.shape == (30, 2)
