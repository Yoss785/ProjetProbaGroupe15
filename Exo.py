import numpy as np
import matplotlib.pyplot as plt

# 
# 1. PARAMÈTRES DE LA SIMULATION
# 
# Caractéristiques de la loi uniforme continue U([0, 1]) choisie pour les X_i
mu_X = 0.5                  # Espérance : E(X_i) = 1/2
sigma_X = 1 / np.sqrt(12)   # Écart-type : sqrt(Var(X_i)) = 1/sqrt(12)

# Caractéristiques de la loi normale cible N(20, 36) attribuée au groupe
mu_Y = 20                   # Moyenne cible
sigma_Y = 6                 # Écart-type cible (car variance = 36, donc sqrt(36) = 6)


# 
# 2. FONCTIONS UTILITAIRES
# 
def sim_tcl(n, N):
    """
    Génère un échantillon de taille N approchant la loi N(20, 36)
    par le Théorème Central Limite à partir de sommes de n variables U([0, 1]).
    """
    # Génère une matrice de N lignes (échantillons) et n colonnes (tirages i.i.d.)
    X = np.random.uniform(0, 1, size=(N, n))
    
    # Somme chaque ligne (axis=1) pour obtenir les N réalisations de S_n
    S = np.sum(X, axis=1)
    
    # Centre et réduit chaque somme pour approcher N(0, 1) selon le TCL
    Z = (S - n * mu_X) / (sigma_X * np.sqrt(n))
    
    # Applique la transformation affine Y = mu_Y + sigma_Y * Z pour obtenir N(20, 36)
    return mu_Y + sigma_Y * Z


def densite_normale(x, mu, sigma):
    """Calcule la densité théorique d'une loi normale N(mu, sigma^2) aux points x."""
    return (1 / (sigma * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((x - mu) / sigma) ** 2)


# 
# 3. PRÉPARATION DE LA COURBE THÉORIQUE
# 
# Crée 400 points régulièrement espacés sur [mu - 4*sigma, mu + 4*sigma]
x_vals = np.linspace(mu_Y - 4 * sigma_Y, mu_Y + 4 * sigma_Y, 400)
# Évalue la densité théorique de N(20, 36) sur ces points
y_theo = densite_normale(x_vals, mu_Y, sigma_Y)


#
# 4. SIMULATION PRINCIPALE (n=100, N=10000)
# 
n_def, N_def = 100, 10000
Y_def = sim_tcl(n_def, N_def)

# Comparaison numérique entre valeurs théoriques et empiriques
print(f"Théorique : moyenne = {mu_Y}, variance = {sigma_Y**2}")
print(f"Empirique : moyenne = {np.mean(Y_def):.3f}, variance = {np.var(Y_def):.3f}")

# Tracé de l'histogramme normalisé superposé à la densité théorique
plt.figure(figsize=(8, 4))
# density=True normalise l'aire totale de l'histogramme à 1 pour comparer à la densité
plt.hist(Y_def, bins=50, density=True, alpha=0.6, label=f"Histogramme (n={n_def}, N={N_def})")
plt.plot(x_vals, y_theo, 'r-', linewidth=2, label="Densité théorique N(20, 36)")
plt.title("Qualité de la simulation par TCL")
plt.xlabel("y")
plt.ylabel("Densité")
plt.legend()
plt.grid(True)
plt.show()


# 
# 5. ANALYSE DE L'EFFET DE n (N fixé à 10000)
# 
valeurs_n = [1, 2, 10, 100]
fig, axes = plt.subplots(2, 2, figsize=(10, 7))

# Parcourt simultanément les 4 sous-graphiques et les 4 valeurs de n
for ax, n_val in zip(axes.flat, valeurs_n):
    Y = sim_tcl(n_val, 10000)
    ax.hist(Y, bins=40, density=True, alpha=0.6)
    ax.plot(x_vals, y_theo, 'r-', linewidth=2)
    ax.set_title(f"Effet de n : n = {n_val} (N = 10000)")
    ax.grid(True)

plt.tight_layout()  # Ajuste les espacements pour éviter que les titres se chevauchent
plt.show()


# 
# 6. ANALYSE DE L'EFFET DE N (n fixé à 100)
# 
valeurs_N = [100, 1000, 10000, 100000]
fig, axes = plt.subplots(2, 2, figsize=(10, 7))

# Parcourt simultanément les 4 sous-graphiques et les 4 valeurs de N
for ax, N_val in zip(axes.flat, valeurs_N):
    Y = sim_tcl(100, N_val)
    ax.hist(Y, bins=40, density=True, alpha=0.6)
    ax.plot(x_vals, y_theo, 'r-', linewidth=2)
    ax.set_title(f"Effet de N : N = {N_val} (n = 100)")
    ax.grid(True)

plt.tight_layout()
plt.show()
