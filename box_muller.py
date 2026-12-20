from LCG import LCG
import math
import statistics
import numpy as np
import matplotlib.pyplot as plt

N = 10000

def box_muller(U, V, esperance = 20, variance = 36):
    ecart_type = math.sqrt(variance)  
    # On sait que la variance est le carré de sigma, donc sigma = sqrt(36) = 6
    
    X = []
    Y = []

    for i in range(N):
        racine = math.sqrt(-2 * math.log(U[i]))
        x = racine * math.cos(2 * math.pi * V[i])
        y = racine * math.sin(2 * math.pi * V[i])

        # Passage de N(0, 1) à N(20, 36)
        X.append(esperance + ecart_type * x)
        Y.append(esperance + ecart_type * y)

    return X, Y


suite = LCG(2 * N)
U = suite[:N]
V = suite[N:]

# Vu qu'on va calculer le log de U, il faut éviter de tomber sur 0 
seed = 1
while any(u == 0 for u in U):
    print("log(0) n'est pas possible, nouvel appel à LCG")
    seed += 1
    suite = LCG(2 * N, x0 = seed)
    U = suite[:N]
    V = suite[N:]
# Si on tombe sur 0 on rappelle LCG jusqu'à qu'il n'y ait pas de 0

X, Y = box_muller(U, V)

print("Moyenne X :", round(statistics.mean(X), 2))
print("Variance X :", round(statistics.variance(X), 2))
print("Écart-type X :", round(statistics.stdev(X), 2))

print()

print("Moyenne Y :", round(statistics.mean(Y), 2))
print("Variance Y :", round(statistics.variance(Y), 2))
print("Écart-type Y :", round(statistics.stdev(Y), 2))

print()

print("Corrélation X/Y :", round(statistics.correlation(X, Y), 3))

# Paramètres théoriques de N(20, 36)
mu = 20
sigma = math.sqrt(36)  # 6

# Points et densité théorique sur [mu - 4*sigma, mu + 4*sigma]
x_vals = np.linspace(mu - 4 * sigma, mu + 4 * sigma, 400)
y_theo = (1 / (sigma * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((x_vals - mu) / sigma) ** 2)

# Tracé de l'histogramme + courbe théorique
plt.figure(figsize=(8, 4))
plt.hist(X, bins=50, density=True, alpha=0.6, label=f"Box-Muller (X, N={N})")
plt.plot(x_vals, y_theo, 'r-', linewidth=2, label="Densité théorique N(20, 36)")
plt.title("Qualité de la simulation par Box-Muller")
plt.xlabel("x")
plt.ylabel("Densité")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# BONUS : Méthode polaire de Marsaglia et Bray (avec LCG)

def polaire(n_valeurs, esperance = 20, variance = 36):
    ecart_type = math.sqrt(variance)
    Z0_list, Z1_list = [], []

    seed = 10
    pool = LCG(4 * n_valeurs, x0 = seed)
    idx = 0
    essais = 0

    while len(Z0_list) < n_valeurs:
        if idx + 1 >= len(pool):
            seed += 1
            pool = LCG(4 * n_valeurs, x0 = seed)
            idx = 0

        # Tirage uniforme sur [-1, 1[
        x = 2 * pool[idx] - 1
        y = 2 * pool[idx + 1] - 1
        idx += 2
        essais += 1

        u = x * x + y * y
        if 0 < u < 1:  # Rejet hors du disque unité et de l'origine
            facteur = math.sqrt(-2 * math.log(u) / u)
            z0 = x * facteur
            z1 = y * facteur

            # Passage de N(0, 1) à N(20, 36)
            Z0_list.append(esperance + ecart_type * z0)
            Z1_list.append(esperance + ecart_type * z1)

    taux_acceptation = (len(Z0_list) / essais) * 100
    return Z0_list, Z1_list, taux_acceptation

Z0, Z1, taux_acc = polaire(N, esperance = mu, variance = 36)

print()
print("________________")
print()
print("Méthode Polaire")
print(f"Taux d'acceptation : {taux_acc:.2f}% (théorique : pi/4 ≈ 78.54%)")
print("Moyenne Z0 :", round(statistics.mean(Z0), 2))
print("Variance Z0 :", round(statistics.variance(Z0), 2))
print("Écart-type Z0 :", round(statistics.stdev(Z0), 2))
print("Moyenne Z1 :", round(statistics.mean(Z1), 2))
print("Variance Z1 :", round(statistics.variance(Z1), 2))
print("Écart-type Z1 :", round(statistics.stdev(Z1), 2))
print("Corrélation Z0/Z1 :", round(statistics.correlation(Z0, Z1), 3))

plt.figure(figsize=(8, 4))
plt.hist(Z0, bins=50, density=True, alpha=0.6, color="seagreen", label=f"Marsaglia polaire (Z0, N={N})")
plt.plot(x_vals, y_theo, 'r-', linewidth=2, label="Densité théorique N(20, 36)")
plt.title("Bonus : Simulation de N(20, 36) par la méthode polaire de Marsaglia")
plt.xlabel("x")
plt.ylabel("Densité")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()