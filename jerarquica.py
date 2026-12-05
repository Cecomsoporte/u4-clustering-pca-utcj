import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering
from sklearn.datasets import make_blobs

# Datos simulados de comportamiento de equipos
X, _ = make_blobs(
    n_samples=40,
    centers=[[45, 1.2], [68, 1.5], [55, 4.8]],
    cluster_std=[3.0, 3.5, 0.7],
    random_state=21
)

# Matriz de enlace para el dendrograma
Z = linkage(X, method="ward")

# Modelo aglomerativo con 3 clusters
hc = AgglomerativeClustering(n_clusters=3, metric="euclidean", linkage="ward")
labels = hc.fit_predict(X)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

dendrogram(Z, ax=ax1, truncate_mode="lastp", p=12, leaf_rotation=45)
ax1.set_title("Dendrograma (Ward)")
ax1.set_xlabel("Observaciones / subgrupos")
ax1.set_ylabel("Distancia")

ax2.scatter(X[:, 0], X[:, 1], c=labels, cmap="tab10", s=55, edgecolors="k", linewidths=0.5)
ax2.set_title("Agrupación Jerárquica (3 grupos)")
ax2.set_xlabel("Temperatura promedio (°C)")
ax2.set_ylabel("Nivel de vibración (mm/s)")
ax2.grid(True, linestyle="--", alpha=0.4)

plt.tight_layout()
plt.show()