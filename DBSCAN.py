import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.datasets import make_moons

# Datos con forma de medias lunas + puntos atípicos
rng = np.random.default_rng(42)
X_moons, _ = make_moons(n_samples=200, noise=0.06, random_state=42)
outliers = rng.uniform(low=[-1.5, -1.0], high=[2.5, 1.5], size=(12, 2))
X = np.vstack([X_moons, outliers])

dbscan = DBSCAN(eps=0.18, min_samples=5)
labels = dbscan.fit_predict(X)

plt.figure(figsize=(7, 4.5))
ruido = labels == -1
plt.scatter(X[~ruido, 0], X[~ruido, 1], c=labels[~ruido], cmap="viridis", s=45, edgecolors="k", linewidths=0.4, label="Grupos densos")
plt.scatter(X[ruido, 0], X[ruido, 1], c="red", marker="x", s=70, linewidths=1.5, label="Ruido / atípicos (-1)")
plt.title("DBSCAN: Grupos no lineales y detección de ruido")
plt.xlabel("Variable X1")
plt.ylabel("Variable X2")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.4)
plt.tight_layout()
plt.show()
