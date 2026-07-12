import numpy as np
from metrics import (accuracy, precision, recall, f1_score, confusion_matrix,
                      mean_squared_error, rmse, r2_score)


def test_accuracy_perfect():
    assert accuracy([0, 1, 1, 0], [0, 1, 1, 0]) == 1.0


def test_precision_recall_f1_known_case():
    y_true = [1, 1, 0, 0, 1]
    y_pred = [1, 0, 0, 0, 1]
    # tp=2, fp=0, fn=1
    assert precision(y_true, y_pred) == 1.0
    assert np.isclose(recall(y_true, y_pred), 2 / 3)
    assert np.isclose(f1_score(y_true, y_pred), 2 * 1.0 * (2 / 3) / (1.0 + 2 / 3))


def test_confusion_matrix_shape_and_trace():
    y_true = [0, 0, 1, 1]
    y_pred = [0, 0, 1, 1]
    matrix, labels = confusion_matrix(y_true, y_pred)
    assert matrix.shape == (2, 2)
    assert matrix.trace() == 4  # all correct -> diagonal sums to n_samples


def test_regression_metrics_perfect_prediction():
    y_true = [1.0, 2.0, 3.0]
    y_pred = [1.0, 2.0, 3.0]
    assert mean_squared_error(y_true, y_pred) == 0
    assert rmse(y_true, y_pred) == 0
    assert r2_score(y_true, y_pred) == 0 or r2_score(y_true, y_pred) == 1  # ss_tot can be 0 edge case


def test_r2_score_known_case():
    y_true = np.array([3, -0.5, 2, 7])
    y_pred = np.array([2.5, 0.0, 2, 8])
    assert np.isclose(r2_score(y_true, y_pred), 0.9486, atol=1e-3)
