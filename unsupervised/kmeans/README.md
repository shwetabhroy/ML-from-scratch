# K-Means from Scratch

## Math / Algorithm — Lloyd's Algorithm

Given `k`, alternate between two steps until convergence:

1. **Assignment step:** assign each point `xᵢ` to the nearest centroid
   ```
   labelᵢ = argmin_k ||xᵢ - μ_k||²
   ```
2. **Update step:** recompute each centroid as the mean of its assigned points
   ```
   μ_k = (1/|C_k|) Σ_{x ∈ C_k} x
   ```

Converged when centroid movement drops below `tol`, or `max_iters` reached.

**Inertia** (objective being minimized): `Σ_k Σ_{x ∈ C_k} ||x - μ_k||²`
— used to compare cluster quality (e.g. for an elbow-method plot).

## Usage

```python
from kmeans import KMeans

model = KMeans(n_clusters=3, random_state=42)
model.fit(X)
print(model.labels_, model.inertia_)
model.predict(X_new)
```

## Tests

```bash
pytest test_kmeans.py -v
```

Verifies recovery of well-separated blobs, decreasing inertia as `k`
increases, and consistency between `fit` labels and `predict`.

## Demo

`demo.ipynb` visualizes cluster assignments and centroids vs.
`sklearn.cluster.KMeans` on the same synthetic blobs, plus an elbow plot.
