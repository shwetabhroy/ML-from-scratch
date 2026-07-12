"""Plotting helpers used across the demo notebooks: decision boundaries,
loss curves, and confusion matrices.
"""
import numpy as np
import matplotlib.pyplot as plt


def plot_decision_boundary(model, X, y, ax=None, resolution=300, title=None):
    """Plots a 2D decision boundary for any model exposing .predict(X)."""
    ax = ax or plt.gca()
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1

    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, resolution),
        np.linspace(y_min, y_max, resolution),
    )
    grid = np.column_stack([xx.ravel(), yy.ravel()])
    preds = model.predict(grid).reshape(xx.shape)

    ax.contourf(xx, yy, preds, alpha=0.3, cmap="coolwarm")
    ax.scatter(X[:, 0], X[:, 1], c=y, cmap="coolwarm", edgecolors="k", s=25)
    if title:
        ax.set_title(title)
    return ax


def plot_loss_curve(loss_history, ax=None, title="Training Loss", label=None):
    ax = ax or plt.gca()
    ax.plot(loss_history, label=label)
    ax.set_xlabel("Iteration / Epoch")
    ax.set_ylabel("Loss")
    ax.set_title(title)
    if label:
        ax.legend()
    return ax


def plot_confusion_matrix(matrix, labels, ax=None, title="Confusion Matrix"):
    ax = ax or plt.gca()
    im = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, matrix[i, j], ha="center", va="center",
                     color="white" if matrix[i, j] > matrix.max() / 2 else "black")

    plt.colorbar(im, ax=ax)
    return ax
