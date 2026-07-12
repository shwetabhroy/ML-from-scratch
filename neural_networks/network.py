"""A small sequential feedforward neural network: stacks Dense layers,
runs forward/backward passes manually, and trains via mini-batch SGD.
"""
import numpy as np
from losses import LOSSES


class NeuralNetwork:
    def __init__(self, layers, loss="mse", learning_rate=0.01):
        self.layers = layers
        self.loss_name = loss
        self.loss_fn, self.loss_deriv = LOSSES[loss]
        self.lr = learning_rate
        self.loss_history = []

    def forward(self, X):
        out = X
        for layer in self.layers:
            out = layer.forward(out)
        return out

    def backward(self, y_pred, y_true):
        last_layer = self.layers[-1]
        if last_layer.activation_name == "softmax" and self.loss_name == "cross_entropy":
            # the softmax + cross-entropy gradients telescope to (y_pred - y_true);
            # we pass that directly as dL/dz into the last layer's backward()
            grad = (y_pred - y_true) / y_true.shape[0]
        else:
            grad = self.loss_deriv(y_pred, y_true)

        for layer in reversed(self.layers):
            grad = layer.backward(grad)

    def update(self):
        for layer in self.layers:
            layer.update(self.lr)

    def fit(self, X, y, epochs=1000, batch_size=None, verbose=False):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        if y.ndim == 1:
            y = y.reshape(-1, 1)

        n_samples = X.shape[0]
        batch_size = batch_size or n_samples
        self.loss_history = []

        for epoch in range(epochs):
            perm = np.random.permutation(n_samples)
            X_shuffled, y_shuffled = X[perm], y[perm]
            epoch_loss = 0.0

            for start in range(0, n_samples, batch_size):
                end = start + batch_size
                X_batch, y_batch = X_shuffled[start:end], y_shuffled[start:end]

                y_pred = self.forward(X_batch)
                self.backward(y_pred, y_batch)
                self.update()

                epoch_loss += self.loss_fn(y_pred, y_batch) * X_batch.shape[0]

            epoch_loss /= n_samples
            self.loss_history.append(epoch_loss)
            if verbose and epoch % max(1, epochs // 10) == 0:
                print(f"epoch {epoch:4d}  loss {epoch_loss:.6f}")

        return self

    def predict(self, X):
        return self.forward(np.asarray(X, dtype=float))
