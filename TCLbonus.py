import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

# Fixe la graine pour la reproductibilité
np.random.seed(42)

# Paramètres de la loi uniforme U([0, 1]) et de la loi cible N(20, 36)
mu_X, sigma_X = 0.5, 1 / np.sqrt(12)
mu_Y, sigma_Y = 20, 6
n, N = 100, 10000

# Génération des deux échantillons : notre TCL et la fonction native de NumPy
X = np.random.uniform(0, 1, size=(N, n))
Z = (np.sum(X, axis=1) - n * mu_X) / (sigma_X * np.sqrt(n))
Y_tcl = mu_Y + sigma_Y * Z
Y_np = np.random.normal(mu_Y, sigma_Y, size=N)

# Tracé des deux QQ-plots côte à côte
fig, axes = plt.subplots(1, 2, figsize=(10, 4))

stats.probplot(Y_tcl, dist="norm", sparams=(mu_Y, sigma_Y), plot=axes[0])
axes[0].set_title("QQ-Plot : Simulateur TCL (n=100, N=10000)")
axes[0].set_xlabel("Quantiles théoriques")
axes[0].set_ylabel("Quantiles empiriques")
axes[0].grid(True)

stats.probplot(Y_np, dist="norm", sparams=(mu_Y, sigma_Y), plot=axes[1])
axes[1].set_title("QQ-Plot : np.random.normal (N=10000)")
axes[1].set_xlabel("Quantiles théoriques")
axes[1].set_ylabel("Quantiles empiriques")
axes[1].grid(True)

plt.tight_layout()
plt.show()