# Feedforward Neural Network from Scratch

## Math — Forward Pass

For each dense layer: `z = X·W + b`, `a = activation(z)`.

## Math — Backward Pass (Backpropagation)

Given `dL/da` (gradient of loss w.r.t. this layer's output), the chain rule
gives:
```
dL/dz = dL/da ⊙ activation'(z)          (⊙ = elementwise product)
dL/dW = Xᵗ · dL/dz
dL/db = Σ dL/dz  (summed over the batch axis)
dL/dX = dL/dz · Wᵗ                       (passed to the previous layer)
```

**Softmax + cross-entropy special case:** computed separately because their
combined gradient telescopes to the clean form `dL/dz = (ŷ - y)`, avoiding
the need to differentiate the full softmax Jacobian.

## Architecture

- `activations.py` — sigmoid, relu, tanh, softmax + derivatives
- `losses.py` — MSE, binary cross-entropy, categorical cross-entropy + derivatives
- `layers.py` — `Dense` layer: owns its own weights, forward/backward, and update step
- `network.py` — `NeuralNetwork`: stacks `Dense` layers, runs mini-batch SGD

## Usage

```python
from layers import Dense
from network import NeuralNetwork

net = NeuralNetwork(
    layers=[Dense(2, 8, activation="tanh"), Dense(8, 1, activation="sigmoid")],
    loss="bce",
    learning_rate=0.5,
)
net.fit(X_train, y_train, epochs=3000, batch_size=32)
preds = net.predict(X_test)
```

## Tests

```bash
pytest test_network.py -v
```

Verifies the network solves XOR (the classic non-linearly-separable test
case that single-layer models fail), monotonic loss decrease, multiclass
softmax + cross-entropy classification, and forward-pass output shapes.

## Demo

`demo.ipynb` trains on the XOR problem (with a decision-surface plot) and
on an MNIST digit subset, comparing accuracy and training time against an
equivalent `MLPClassifier` from scikit-learn.
