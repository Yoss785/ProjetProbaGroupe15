import numpy as np
import matplotlib.pyplot as plt

mu_X = 0.5
sigma_X = 1 / np.sqrt(12)
mu_Y = 20
sigma_Y = 6

def sim_tcl(n, N):
    X = np.random.uniform(0, 1, size=(N, n))
    S = np.sum(X, axis=1)
    Z = (S - n * mu_X) / (sigma_X * np.sqrt(n))
    return mu_Y + sigma_Y * Z

def densite_normale(x, mu, sigma):
    return (1 / (sigma * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((x - mu) / sigma) ** 2)

x_vals = np.linspace(mu_Y - 4 * sigma_Y, mu_Y + 4 * sigma_Y, 400)
y_theo = densite_normale(x_vals, mu_Y, sigma_Y)

n_def, N_def = 100, 10000
Y_def = sim_tcl(n_def, N_def)

print(f"Théorique : moyenne = {mu_Y}, variance = {sigma_Y**2}")
print(f"Empirique : moyenne = {np.mean(Y_def):.3f}, variance = {np.var(Y_def):.3f}")

plt.figure(figsize=(8, 4))
plt.hist(Y_def, bins=50, density=True, alpha=0.6, label=f"Histogramme (n={n_def}, N={N_def})")
plt.plot(x_vals, y_theo, 'r-', linewidth=2, label="Densité théorique N(20, 36)")
plt.title("Qualité de la simulation par TCL")
plt.xlabel("y")
plt.ylabel("Densité")
plt.legend()
plt.grid(True)
plt.show()

valeurs_n = [1, 2, 10, 100]
fig, axes = plt.subplots(2, 2, figsize=(10, 7))
for ax, n_val in zip(axes.flat, valeurs_n):
    Y = sim_tcl(n_val, 10000)
    ax.hist(Y, bins=40, density=True, alpha=0.6)
    ax.plot(x_vals, y_theo, 'r-', linewidth=2)
    ax.set_title(f"Effet de n : n = {n_val} (N = 10000)")
    ax.grid(True)
plt.tight_layout()
plt.show()

valeurs_N = [100, 1000, 10000, 100000]
fig, axes = plt.subplots(2, 2, figsize=(10, 7))
for ax, N_val in zip(axes.flat, valeurs_N):
    Y = sim_tcl(100, N_val)
    ax.hist(Y, bins=40, density=True, alpha=0.6)
    ax.plot(x_vals, y_theo, 'r-', linewidth=2)
    ax.set_title(f"Effet de N : N = {N_val} (n = 100)")
    ax.grid(True)
plt.tight_layout()
plt.show()