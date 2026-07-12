# PCA from Scratch

## Math

1. Center the data: `X_c = X - mean(X)`
2. Compute the covariance matrix: `Σ = (1/(n-1)) X_cᵗ X_c`
3. Eigendecompose: `Σ v_i = λ_i v_i`
4. Sort eigenvectors by descending eigenvalue — these are the **principal
   components**, ranked by how much variance they explain.
5. Project: `X_transformed = X_c @ V_k`, where `V_k` holds the top-k
   eigenvectors as columns.

`explained_variance_ratio_` = `λ_i / Σ λ_j` — the fraction of total
variance each retained component captures.

We use `np.linalg.eigh` rather than `np.linalg.eig` because the covariance
matrix is guaranteed symmetric, which makes `eigh` both faster and more
numerically stable.

## Usage

```python
from pca import PCA

model = PCA(n_components=2)
X_reduced = model.fit_transform(X)
X_reconstructed = model.inverse_transform(X_reduced)
print(model.explained_variance_ratio_)
```

## Tests

```bash
pytest test_pca.py -v
```

Verifies explained-variance bounds, correct alignment of the first
component with the dominant-variance axis, lossless reconstruction when
all components are kept, and correct output dimensionality.

## Demo

`demo.ipynb` reduces a higher-dimensional dataset to 2D and compares the
projection (up to sign flips) against `sklearn.decomposition.PCA`.
