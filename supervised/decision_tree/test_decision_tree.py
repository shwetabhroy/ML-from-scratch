import numpy as np
from decision_tree import DecisionTreeClassifier, _gini, _entropy


def test_gini_pure_node_is_zero():
    assert _gini(np.array([1, 1, 1, 1])) == 0


def test_gini_balanced_binary_is_half():
    assert np.isclose(_gini(np.array([0, 1, 0, 1])), 0.5)


def test_entropy_pure_node_is_zero():
    assert np.isclose(_entropy(np.array([1, 1, 1])), 0)


def test_perfectly_separable_data():
    X = np.array([[1], [2], [3], [10], [11], [12]], dtype=float)
    y = np.array([0, 0, 0, 1, 1, 1])
    tree = DecisionTreeClassifier(max_depth=3).fit(X, y)
    preds = tree.predict(X)
    assert np.array_equal(preds, y)


def test_nested_square_region_with_entropy():
    # A non-linear pattern a single axis-aligned split can't solve, but a
    # depth>=2 tree can: class 1 inside a centered square, class 0 outside.
    # (True XOR is a known greedy-CART blind spot -- the very first split
    # has zero information gain in either direction -- so we use a pattern
    # where the tree CAN find positive gain at every step.)
    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, size=(400, 2))
    y = ((np.abs(X[:, 0]) < 0.5) & (np.abs(X[:, 1]) < 0.5)).astype(int)
    tree = DecisionTreeClassifier(max_depth=6, criterion="entropy").fit(X, y)
    preds = tree.predict(X)
    assert np.mean(preds == y) > 0.95


def test_max_depth_respected():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(100, 3))
    y = rng.integers(0, 2, size=100)
    tree = DecisionTreeClassifier(max_depth=1).fit(X, y)

    def depth(node):
        if node.is_leaf():
            return 0
        return 1 + max(depth(node.left), depth(node.right))

    assert depth(tree.root) <= 1
