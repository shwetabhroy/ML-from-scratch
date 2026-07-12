# Linear Regression from Scratch

## Math

Model: `ŷ = Xw + b`

Loss (MSE): `L = (1/n) Σ (ŷᵢ - yᵢ)²`

Gradients:
```
∂L/∂w = (2/n) Xᵗ(ŷ - y)
∂L/∂b = (2/n) Σ(ŷ - y)
```

Update rule (gradient descent):
```
w := w - α ∂L/∂w
b := b - α ∂L/∂b
```

Closed-form alternative (normal equation), solving ∂L/∂θ = 0 directly:
```
θ = (XᵗX)⁻¹ Xᵗy        (we use the pseudo-inverse for numerical stability)
```

## Usage

```python
from linear_regression import LinearRegression

model = LinearRegression(learning_rate=0.01, n_iters=1000)
model.fit(X_train, y_train)
preds = model.predict(X_test)

# or, for an exact closed-form solution on small/medium data:
model = LinearRegression(method="normal_equation").fit(X_train, y_train)
```

## Tests

```bash
pytest test_linear_regression.py -v
```

Verifies: recovery of known coefficients, gradient-descent vs normal-equation
agreement, and monotonic loss decrease.

## Demo

`demo.ipynb` fits this implementation and `sklearn.linear_model.LinearRegression`
on the same synthetic dataset and plots both regression lines + loss curve.
