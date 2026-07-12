import numpy as np
from preprocessing import StandardScaler, MinMaxScaler, train_test_split


def test_standard_scaler_zero_mean_unit_std():
    rng = np.random.default_rng(0)
    X = rng.normal(loc=5, scale=2, size=(100, 3))
    scaler = StandardScaler().fit(X)
    X_scaled = scaler.transform(X)
    assert np.allclose(X_scaled.mean(axis=0), 0, atol=1e-8)
    assert np.allclose(X_scaled.std(axis=0), 1, atol=1e-8)


def test_standard_scaler_inverse_transform():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(50, 2))
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    assert np.allclose(scaler.inverse_transform(X_scaled), X, atol=1e-8)


def test_minmax_scaler_range():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(50, 4))
    X_scaled = MinMaxScaler().fit_transform(X)
    assert X_scaled.min() >= 0 and X_scaled.max() <= 1


def test_train_test_split_proportions_and_no_overlap():
    X = np.arange(100).reshape(-1, 1)
    y = np.arange(100)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=0)
    assert len(X_test) == 30
    assert len(X_train) == 70
    assert set(X_train.flatten()) & set(X_test.flatten()) == set()
