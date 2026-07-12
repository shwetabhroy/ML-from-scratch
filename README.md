# ml-from-scratch

Core ML algorithms implemented from scratch in NumPy — no scikit-learn in the
implementation code. Each algorithm includes the math derivation, a tested
implementation, and a demo notebook benchmarking it against scikit-learn.

## Why this repo
Most ML practitioners can call `.fit()` without knowing what happens inside.
This repo is the opposite: every model below is built from the ground up to
demonstrate the underlying math (gradients, splits, distance metrics,
eigendecompositions) translates into working code.

## Structure

| Category | Algorithm | Core idea implemented |
|---|---|---|
| Supervised | Linear Regression | Gradient descent + normal equation |
| Supervised | Logistic Regression | Sigmoid + cross-entropy gradient descent |
| Supervised | Decision Tree | Gini/entropy recursive splitting |
| Supervised | Random Forest | Bootstrap aggregation of trees |
| Supervised | Naive Bayes | Gaussian likelihood + Bayes' rule |
| Supervised | SVM | Hinge loss, sub-gradient descent |
| Unsupervised | K-Means | Lloyd's algorithm |
| Unsupervised | PCA | Covariance matrix eigendecomposition |
| Unsupervised | DBSCAN | Density-based region growing |
| Neural Nets | Feedforward NN | Manual forward/backward pass, backprop |

## Setup

```bash
git clone <repo-url>
cd ml-from-scratch
pip install -r requirements.txt
```

Each algorithm's demo notebook additionally needs `scikit-learn` (comparison
baseline only — never imported in the core implementation):

```bash
pip install scikit-learn
```

## Running tests

```bash
pytest -v
```

## Usage pattern

Every model follows the same minimal interface:

```python
from supervised.linear_regression.linear_regression import LinearRegression

model = LinearRegression(learning_rate=0.01, n_iters=1000)
model.fit(X_train, y_train)
preds = model.predict(X_test)
```

## Benchmarks

See `benchmarks/compare_all.ipynb` for accuracy + timing of every
from-scratch implementation against its scikit-learn equivalent across
three datasets.

## License

MIT
