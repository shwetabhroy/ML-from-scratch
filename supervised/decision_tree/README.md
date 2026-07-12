# Decision Tree from Scratch

## Math

Impurity measures over class proportions `p_c`:
```
Gini:    G = 1 - Σ p_c²
Entropy: H = -Σ p_c log₂(p_c)
```

For a candidate split into left/right subsets of sizes `n_L, n_R` (n = n_L+n_R):
```
Information Gain = Impurity(parent) - [ (n_L/n)·Impurity(left) + (n_R/n)·Impurity(right) ]
```

**Algorithm (recursive):** at each node, scan every feature and every unique
threshold among its values, computing the gain of splitting on
`feature ≤ threshold`. Keep the split with the highest gain. Recurse on the
two children until `max_depth`, a pure node, or `min_samples_split` stops
growth. Leaf value = majority class.

## Usage

```python
from decision_tree import DecisionTreeClassifier

tree = DecisionTreeClassifier(max_depth=5, criterion="gini")
tree.fit(X_train, y_train)
preds = tree.predict(X_test)
```

## Tests

```bash
pytest test_decision_tree.py -v
```

Verifies impurity formulas at the boundary cases, perfect classification on
separable data, a non-linear nested-region pattern, and that `max_depth` is
respected.

**Known limitation (by design, not a bug):** greedy CART — including
scikit-learn's — cannot solve pure XOR. The first split's information gain
is exactly zero in every direction because each half stays perfectly mixed,
so a no-lookahead greedy tree never takes the first step. This is a
textbook blind spot of greedy splitting, not specific to this
implementation.

## Demo

`demo.ipynb` plots the learned decision boundary against
`sklearn.tree.DecisionTreeClassifier` on the same dataset.
