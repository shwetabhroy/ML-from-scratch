"""Dense (fully-connected) layer with manual forward and backward passes."""
import numpy as np
from activations import ACTIVATIONS, softmax


class Dense:
    def __init__(self, n_inputs, n_outputs, activation="relu"):
        # He initialization keeps activation variance stable across layers
        self.W = np.random.randn(n_inputs, n_outputs) * np.sqrt(2.0 / n_inputs)
        self.b = np.zeros((1, n_outputs))
        self.activation_name = activation

        if activation == "softmax":
            self.act_fn, self.act_deriv = softmax, None  # handled specially in network.py
        else:
            self.act_fn, self.act_deriv = ACTIVATIONS[activation]

        # cached for backward pass
        self._input = None
        self._z = None
        self._a = None
        self.dW = None
        self.db = None

    def forward(self, X):
        self._input = X
        self._z = X @ self.W + self.b
        self._a = self.act_fn(self._z)
        return self._a

    def backward(self, d_a):
        """d_a: gradient of loss w.r.t. this layer's output activation.
        For softmax layers, d_a is expected to already be dL/dz (see network.py).
        """
        if self.activation_name == "softmax":
            d_z = d_a
        else:
            d_z = d_a * self.act_deriv(self._z)

        self.dW = self._input.T @ d_z
        self.db = np.sum(d_z, axis=0, keepdims=True)
        d_input = d_z @ self.W.T
        return d_input

    def update(self, learning_rate):
        self.W -= learning_rate * self.dW
        self.b -= learning_rate * self.db
