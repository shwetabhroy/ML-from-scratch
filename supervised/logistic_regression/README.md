# Logistic Regression from Scratch

## Math

Model: `ŷ = σ(Xw + b)`, where `σ(z) = 1 / (1 + e⁻ᶻ)`

Loss (binary cross-entropy):
```
L = -(1/n) Σ [yᵢ log(ŷᵢ) + (1-yᵢ) log(1-ŷᵢ)]
```

Gradients (the BCE gradient w.r.t. logits has the same clean form as linear
regression's MSE gradient, because σ'(z) cancels with the BCE derivative):
```
∂L/∂w = (1/n) Xᵗ(ŷ - y)
∂L/∂b = (1/n) Σ(ŷ - y)
```

Decision rule: predict class 1 if `ŷ ≥ threshold` (default 0.5).

## Usage

```python
from logistic_regression import LogisticRegression

model = LogisticRegression(learning_rate=0.1, n_iters=1000)
model.fit(X_train, y_train)
probs = model.predict_proba(X_test)
labels = model.predict(X_test)
```

## Tests

```bash
pytest test_logistic_regression.py -v
```

Verifies sigmoid numerical bounds, separation of linearly-separable classes
(>95% accuracy), monotonic loss decrease, and valid probability range.

## Demo

`demo.ipynb` compares decision boundaries against
`sklearn.linear_model.LogisticRegression` on a 2D synthetic dataset.
