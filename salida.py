import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from scipy.stats import pearsonr
from sklearn.cluster import KMeans
from sklearn.datasets import load_wine
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

# 1. Cargar y estandarizar el dataset Wine (13 características)
datos = load_wine()
X = datos.data
X_norm = StandardScaler().fit_transform(X)

# Distancias euclidianas entre pares en el espacio original
distancias_orig = pdist(X_norm, metric="euclidean")

# 2. Evaluar PCA con k = 1, 2, 3, 5, 8 y 13 componentes
componentes_k = [1, 2, 3, 5, 8, 13]
filas = []

for k in componentes_k:
  pca = PCA(n_components=k, random_state=42)
  X_reducido = pca.fit_transform(X_norm)
  X_reconstruido = pca.inverse_transform(X_reducido)

  # Varianza explicada acumulada (%)
  varianza_pct = np.sum(pca.explained_variance_ratio_) * 100

  # Preservación de distancias (correlación de Pearson)
  distancias_red = pdist(X_reducido, metric="euclidean")
  corr_r, _ = pearsonr(distancias_orig, distancias_red)

  # Error cuadrático medio de reconstrucción (MSE)
  mse = np.mean((X_norm - X_reconstruido) ** 2)

  filas.append({
      "Componentes (k)": k,
      "Varianza (%)": f"{varianza_pct:.2f}",
      "Preserv. Distancias (r)": f"{corr_r:.4f}",
      "Error Reconstrucción (MSE)": f"{mse:.4f}",
  })

tabla_pca = pd.DataFrame(filas)

print("=== TABLA COMPARATIVA DE MÉTRICAS PCA ===")
print(tabla_pca.to_string(index=False))

# 3. Métricas de clustering variando k en el espacio PCA con 2 componentes
pca_2d = PCA(n_components=2, random_state=42)
X_2d = pca_2d.fit_transform(X_norm)

print("\n=== MÉTRICAS DE CLUSTERING VS. NÚMERO DE CLUSTERS (PCA k=2) ===")
for n_clusters in [2, 3, 4, 5, 6]:
  kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
  etiquetas = kmeans.fit_predict(X_2d)
  silueta = silhouette_score(X_2d, etiquetas)
  print(
      f"Clusters={n_clusters} | Inercia={kmeans.inertia_:.2f} |"
      f" Silueta={silueta:.4f}"
  )