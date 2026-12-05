import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

# 1. Mismo dataset simulado de la práctica anterior
X, _ = make_blobs(
    n_samples=180,
    centers=[[18, 25], [4, 140], [10, 75]],
    cluster_std=[2.2, 15.0, 8.0],
    random_state=10
)

# Versión escalada para comparar el efecto de la escala (frecuencia vs. USD)
X_scaled = StandardScaler().fit_transform(X)

# 2. Configuraciones a evaluar
pruebas = [
    {"nombre": "k=2 (sin escalar)", "datos": X, "k": 2, "init": "k-means++", "n_init": 10},
    {"nombre": "k=3 (sin escalar)", "datos": X, "k": 3, "init": "k-means++", "n_init": 10},
    {"nombre": "k=4 (sin escalar)", "datos": X, "k": 4, "init": "k-means++", "n_init": 10},
    {"nombre": "k=5 (sin escalar)", "datos": X, "k": 5, "init": "k-means++", "n_init": 10},
    {"nombre": "k=3 (escalado)", "datos": X_scaled, "k": 3, "init": "k-means++", "n_init": 10},
    {"nombre": "k=3 (random init)", "datos": X, "k": 3, "init": "random", "n_init": 1},
]

tabla = []

for p in pruebas:
    km = KMeans(
        n_clusters=p["k"],
        init=p["init"],
        n_init=p["n_init"],
        random_state=10
    )
    etiquetas = km.fit_predict(p["datos"])

    sil = silhouette_score(p["datos"], etiquetas)
    inercia = km.inertia_
    db = davies_bouldin_score(p["datos"], etiquetas)

    tabla.append({
        "Configuración": p["nombre"],
        "Silhouette": round(sil, 4),
        "Inercia": round(inercia, 2),
        "Davies-Bouldin": round(db, 4),
    })

df_res = pd.DataFrame(tabla)
print(df_res.to_string(index=False))
df_res.to_csv("resultados_clientes_kmeans.csv", index=False)

# 3. Gráfica de apoyo para el análisis (codo / silueta por k sin escalar)
ks = [2, 3, 4, 5]
inercias = [KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=10).fit(X).inertia_ for k in ks]
siluetas = [
    silhouette_score(X, KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=10).fit_predict(X))
    for k in ks
]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

ax1.plot(ks, inercias, marker="o")
ax1.set_title("Inercia vs. número de grupos (k)")
ax1.set_xlabel("k")
ax1.set_ylabel("Inercia")
ax1.grid(True, linestyle="--", alpha=0.4)

ax2.plot(ks, siluetas, marker="s")
ax2.set_title("Silhouette Score vs. número de grupos (k)")
ax2.set_xlabel("k")
ax2.set_ylabel("Silhouette Score")
ax2.grid(True, linestyle="--", alpha=0.4)

plt.tight_layout()
plt.show()