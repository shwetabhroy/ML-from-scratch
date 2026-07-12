# Random Forest from Scratch

Built directly on top of this repo's `DecisionTreeClassifier` — no
duplicated splitting logic.

## Math / Algorithm

Random Forest = **bagging** (Bootstrap Aggregating) + **random feature
subsampling**, applied to decision trees:

1. For each of `n_estimators` trees, draw a bootstrap sample (sampling
   `n_samples` rows **with replacement** from the training set).
2. At fit time, restrict that tree to a random subset of
   `√n_features` (default) columns — this decorrelates trees so they don't
   all latch onto the same dominant feature.
3. Train a full `DecisionTreeClassifier` on the bootstrap sample restricted
   to those columns.
4. Predict by **majority vote** across all trees' predictions.

Why it works: individual trees are high-variance, low-bias. Averaging many
trees trained on different bootstrap samples/features reduces variance
without increasing bias (the core idea behind bagging).

## Usage

```python
from random_forest import RandomForestClassifier

forest = RandomForestClassifier(n_estimators=50, max_depth=8, max_features="sqrt")
forest.fit(X_train, y_train)
preds = forest.predict(X_test)
```

## Tests

```bash
pytest test_random_forest.py -v
```

Verifies separable-data accuracy, that increasing tree count doesn't hurt
performance, and that `max_features="sqrt"` selects the correct subset size.

## Demo

`demo.ipynb` benchmarks against `sklearn.ensemble.RandomForestClassifier`
on accuracy and shows how accuracy scales with `n_estimators`.
