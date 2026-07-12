"""Loss functions and their derivatives w.r.t. predictions."""
import numpy as np


def mse(y_pred, y_true):
    return np.mean((y_pred - y_true) ** 2)


def mse_derivative(y_pred, y_true):
    return 2 * (y_pred - y_true) / y_true.shape[0]


def binary_cross_entropy(y_pred, y_true, eps=1e-12):
    y_pred = np.clip(y_pred, eps, 1 - eps)
    return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))


def binary_cross_entropy_derivative(y_pred, y_true, eps=1e-12):
    y_pred = np.clip(y_pred, eps, 1 - eps)
    return (y_pred - y_true) / (y_pred * (1 - y_pred) * y_true.shape[0])


def cross_entropy(y_pred, y_true, eps=1e-12):
    # y_true expected one-hot encoded, y_pred is softmax output
    y_pred = np.clip(y_pred, eps, 1 - eps)
    return -np.mean(np.sum(y_true * np.log(y_pred), axis=1))


def cross_entropy_derivative(y_pred, y_true):
    # NOTE: this is the combined softmax+cross-entropy gradient (y_pred - y_true),
    # valid specifically when softmax is the final layer's activation paired
    # with this loss -- the two derivatives telescope into this simple form.
    return (y_pred - y_true) / y_true.shape[0]


LOSSES = {
    "mse": (mse, mse_derivative),
    "bce": (binary_cross_entropy, binary_cross_entropy_derivative),
    "cross_entropy": (cross_entropy, cross_entropy_derivative),
}
