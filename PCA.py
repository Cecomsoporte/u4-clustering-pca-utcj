import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# Datos simulados de 6 variables y 3 grupos de operación
X, y = make_classification(
    n_samples=240,
    n_features=6,
    n_informative=4,
    n_redundant=1,
    n_clusters_per_class=1,
    n_classes=3,
    class_sep=1.8,
    random_state=42
)

# Escalar variables antes de calcular PCA
scaler = StandardScaler()
X_escalado = scaler.fit_transform(X)

# Reducir de 6 dimensiones a 2 componentes principales
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_escalado)

var_exp = pca.explained_variance_ratio_
print(f"Varianza total (PC1 + PC2): {var_exp.sum():.2%}")
print(f"PC1: {var_exp[0]:.2%} | PC2: {var_exp[1]:.2%}")

# Gráfica en 2D
plt.figure(figsize=(8, 5.2))
scatter = plt.scatter(
    X_pca[:, 0],
    X_pca[:, 1],
    c=y,
    cmap="viridis",
    s=45,
    alpha=0.82,
    edgecolors="k",
    linewidths=0.4
)

plt.title("PCA: 6 variables reducidas a 2 componentes")
plt.xlabel(f"PC1 ({var_exp[0]:.1%} de varianza)")
plt.ylabel(f"PC2 ({var_exp[1]:.1%} de varianza)")
plt.colorbar(scatter, label="Grupo")
plt.grid(True, linestyle="--", alpha=0.4)
plt.tight_layout()
plt.show()