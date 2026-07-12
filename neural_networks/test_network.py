import numpy as np
from layers import Dense
from network import NeuralNetwork


def test_xor_problem_is_learnable():
    np.random.seed(0)
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
    y = np.array([[0], [1], [1], [0]], dtype=float)

    net = NeuralNetwork(
        layers=[Dense(2, 8, activation="tanh"), Dense(8, 1, activation="sigmoid")],
        loss="bce",
        learning_rate=0.5,
    )
    net.fit(X, y, epochs=3000)
    preds = (net.predict(X) >= 0.5).astype(float)
    assert np.array_equal(preds, y)


def test_loss_decreases_over_training():
    np.random.seed(1)
    X = np.random.normal(size=(50, 3))
    y = (X @ np.array([1.0, -1.0, 0.5]) > 0).astype(float).reshape(-1, 1)

    net = NeuralNetwork(
        layers=[Dense(3, 6, activation="relu"), Dense(6, 1, activation="sigmoid")],
        loss="bce",
        learning_rate=0.1,
    )
    net.fit(X, y, epochs=200)
    assert net.loss_history[-1] < net.loss_history[0]


def test_softmax_cross_entropy_multiclass():
    np.random.seed(2)
    X = np.random.normal(size=(60, 4))
    true_class = np.argmax(X[:, :3], axis=1)
    y_onehot = np.eye(3)[true_class]

    net = NeuralNetwork(
        layers=[Dense(4, 10, activation="relu"), Dense(10, 3, activation="softmax")],
        loss="cross_entropy",
        learning_rate=0.1,
    )
    net.fit(X, y_onehot, epochs=300)
    preds = np.argmax(net.predict(X), axis=1)
    assert np.mean(preds == true_class) > 0.8


def test_forward_pass_output_shape():
    net = NeuralNetwork(layers=[Dense(5, 4, activation="relu"), Dense(4, 2, activation="sigmoid")])
    X = np.random.normal(size=(10, 5))
    out = net.forward(X)
    assert out.shape == (10, 2)
