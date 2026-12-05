import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from scipy.stats import pearsonr
from sklearn.cluster import KMeans
from sklearn.datasets import load_wine
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

# 1. Cargar datos y estandarizar variables
datos = load_wine()
X = datos.data
escalador = StandardScaler()
X_norm = escalador.fit_transform(X)

# Distancias euclidianas entre pares en el espacio original
distancias_orig = pdist(X_norm, metric="euclidean")

# 2. Evaluar PCA con distintas cantidades de componentes
lista_componentes = [2, 3, 5, 8]
resultados = []

for n in lista_componentes:
  modelo_pca = PCA(n_components=n, random_state=42)
  X_reducido = modelo_pca.fit_transform(X_norm)
  X_reconstruido = modelo_pca.inverse_transform(X_reducido)

  # Preservación de varianza (%)
  varianza_preservada = np.sum(modelo_pca.explained_variance_ratio_) * 100

  # Preservación de distancias (correlación de Pearson)
  distancias_red = pdist(X_reducido, metric="euclidean")
  correlacion_dist, _ = pearsonr(distancias_orig, distancias_red)

  # Error de reconstrucción (MSE)
  error_mse = np.mean((X_norm - X_reconstruido) ** 2)

  # Agrupamiento K-Means con k=3 sobre los datos reducidos
  kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
  etiquetas = kmeans.fit_predict(X_reducido)
  silueta = silhouette_score(X_reducido, etiquetas)

  resultados.append({
      "Componentes": n,
      "Varianza_Preservada_%": round(varianza_preservada, 2),
      "Preservacion_Distancias_r": round(correlacion_dist, 4),
      "Error_Reconstruccion_MSE": round(error_mse, 4),
      "Silhouette_k3": round(silueta, 4),
  })

tabla_resultados = pd.DataFrame(resultados)
print("=== TABLA COMPARATIVA DE RESULTADOS ===")
print(tabla_resultados.to_string(index=False))

# 3. Evaluar Silhouette variando el número de clústeres (k=2 a k=6) en PCA 2D
pca_2d = PCA(n_components=2, random_state=42)
X_2d = pca_2d.fit_transform(X_norm)

valores_k = [2, 3, 4, 5, 6]
puntajes_silueta = []

for k in valores_k:
  km = KMeans(n_clusters=k, random_state=42, n_init=10)
  grupos = km.fit_predict(X_2d)
  puntajes_silueta.append(silhouette_score(X_2d, grupos))

# 4. Graficar resultados
fig, ejes = plt.subplots(1, 3, figsize=(15, 4.5))

# Métricas vs número de componentes
ejes[0].plot(
    tabla_resultados["Componentes"],
    tabla_resultados["Varianza_Preservada_%"] / 100,
    "o-",
    label="Varianza (prop.)",
    color="#1f77b4",
)
ejes[0].plot(
    tabla_resultados["Componentes"],
    tabla_resultados["Preservacion_Distancias_r"],
    "s-",
    label="Distancias (r)",
    color="#2ca02c",
)
ejes[0].plot(
    tabla_resultados["Componentes"],
    tabla_resultados["Error_Reconstruccion_MSE"],
    "^-",
    label="Error (MSE)",
    color="#d62728",
)
ejes[0].set_title("Métricas PCA vs. N° Componentes")
ejes[0].set_xlabel("Componentes")
ejes[0].set_ylabel("Valor")
ejes[0].grid(True, linestyle="--", alpha=0.5)
ejes[0].legend(fontsize=8.5)

# Clústeres en 2D (k=3)
km3 = KMeans(n_clusters=3, random_state=42, n_init=10)
grupos_k3 = km3.fit_predict(X_2d)
ejes[1].scatter(
    X_2d[:, 0],
    X_2d[:, 1],
    c=grupos_k3,
    cmap="viridis",
    alpha=0.85,
    edgecolors="k",
    s=40,
)
centroides = km3.cluster_centers_
ejes[1].scatter(
    centroides[:, 0], centroides[:, 1], c="red", marker="X", s=140, label="Centroides"
)
ejes[1].set_title("Clústeres K-Means (k=3) en PCA 2D")
ejes[1].set_xlabel("Componente 1")
ejes[1].set_ylabel("Componente 2")
ejes[1].grid(True, linestyle="--", alpha=0.5)
ejes[1].legend()

# Silhouette vs número de clústeres
ejes[2].plot(valores_k, puntajes_silueta, "D-", color="#9467bd")
ejes[2].set_title("Silhouette vs. N° Clústeres (k)")
ejes[2].set_xlabel("Número de Clústeres (k)")
ejes[2].set_ylabel("Silhouette Score")
ejes[2].set_xticks(valores_k)
ejes[2].grid(True, linestyle="--", alpha=0.5)

plt.tight_layout()
plt.savefig("graficas_pca_actividad.png", dpi=300)
plt.show()