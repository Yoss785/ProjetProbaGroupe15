import numpy as np
import matplotlib.pyplot as plt
import math
import LCG

# Loi discrète : loi géométrique avec p = 0.37s
# Loi continue : densité f(x) = (3/4) * (1 - x^2) sur [-1, 1]

#definition des constantes
P = 0.37
SIZE = 10000

#fonction de masse de la loi géométrique
def fonction_discrete(k, p=P):
    if k < 1 or k != int(k):
        return 0.0
    return p * ((1 - p) ** (k - 1))

#fonction de répartition de la loi géométrique, utilisée pour l'inversion de la loi
def repartition_discrete(k, p=P):
    if k < 1:
        return 0.0
    return 1 - (1 - p) ** math.floor(k)

# Méthode alternative pour l'inversion de la loi geométrique
def inverse_discrete_boucle(u, p=P, min_X=1):
    if u < 0 or u > 1:
        raise ValueError("u doit être dans [0, 1[")
    x = min_X
    while u > repartition_discrete(x, p):
        x += 1
    return x

# Inversion de la loi géométrique
def inverse_discrete(u, p=P):
    if u < 0 or u >= 1:
        raise ValueError("u doit être dans [0, 1[")
    if u == 0:
        return 1
    return math.ceil(math.log(1 - u) / math.log(1 - p))


# Simulation de la loi géométrique à partir d'une suite de valeurs uniformes
def simuler_discrete(U, p=P):
    simulations = {}
    for i in range(len(U)):
        x = inverse_discrete(U[i], p)
        if x in simulations:
            simulations[x] += 1
        else:
            simulations[x] = 1
    return simulations


def moy_var_discrete(simulations):
    total = sum(simulations.values())
    moyenne = sum(k * v for k, v in simulations.items()) / total
    variance = sum((k - moyenne) ** 2 * v for k, v in simulations.items()) / (total - 1)
    return moyenne, variance



def fonction_continue(x):
    if x < -1 or x > 1:
        return 0.0
    return (3 / 4) * (1 - x**2)


def repartition_continue(x):
    if x < -1:
        return 0.0
    elif x > 1:
        return 1.0
    return -(1 / 4) * (x**3) + (3 / 4) * x + 1 / 2

def inverse_continue_boucle(u, min_X=-1, max_X=1, step=0.001):
    if u < 0 or u > 1:
        raise ValueError("u doit être dans [0, 1]")
    x = min_X
    while x <= max_X:
        if repartition_continue(x) >= u:
            return x
        x += step
    return max_X


def inverse_continue(u):
    if u < 0 or u >= 1:
        raise ValueError("u doit être dans [0, 1]")
    if u == 0:
        return -1.0
    return 2 * math.sin((1 / 3) * math.asin(2 * u - 1))


def simuler_continue(U):
    return [inverse_continue(U[i]) for i in range(len(U))]


def moy_var_continue(valeurs):
    n = len(valeurs)
    moyenne = sum(valeurs) / n
    variance = sum((x - moyenne) ** 2 for x in valeurs) / (n - 1)
    return moyenne, variance

def representer_loi_discrete(simulations, p=P, k_max=None):
    total = sum(simulations.values())

    if k_max is None:
        k_max = math.ceil(math.log(0.01) / math.log(1 - p))

    ks = np.arange(1, k_max + 1)
    prob_theo = [fonction_discrete(int(k), p) for k in ks]
    freq_emp = [simulations.get(int(k), 0) / total for k in ks]

    largeur = 0.38
    plt.figure(figsize=(8, 4))
    plt.bar(ks - largeur / 2, prob_theo, width=largeur, label="Loi théorique")
    plt.bar(ks + largeur / 2, freq_emp, width=largeur, label="Loi empirique")
    plt.xticks(ks)
    plt.xlabel("k")
    plt.ylabel("Probabilité / Fréquence")
    plt.title(f"Loi géométrique $\\mathcal{{G}}({p})$ avec n = {total}")
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.show()


def representer_loi_continue(valeurs, nb_classes=30):
    dens_emp, bornes = np.histogram(valeurs, bins=nb_classes, range=(-1, 1), density=True)
    centres = 0.5 * (bornes[:-1] + bornes[1:])

    x_grid = np.linspace(-1, 1, 300)
    y_theo = [fonction_continue(x) for x in x_grid]

    plt.figure(figsize=(8, 4))
    plt.plot(x_grid, y_theo, color="C0", linewidth=2, label="Densité théorique")
    plt.scatter(centres, dens_emp, color="C1", zorder=3, label="Densité empirique")
    plt.xlabel("x")
    plt.ylabel("Densité")
    plt.title(f"Loi continue $f(x) = \\frac{{3}}{{4}}(1 - x^2)$ avec n = {len(valeurs)}")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


def erreur_relative(err_abs, theo):
    if theo == 0:
        return "N/A"
    return f"{100 * err_abs / abs(theo):.2f} %"


def afficher_qualite(nom, moy_emp, var_emp, moy_theo, var_theo, n):
    parametres = [
        ("Moyenne",  moy_emp, moy_theo),
        ("Variance", var_emp, var_theo),
    ]

    z_score = abs(moy_emp - moy_theo) / math.sqrt(var_theo / n)

    print(f"{nom} (n = {n})")
    print(f"{'Paramètre':<10} | {'Empirique':>10} | {'Théorique':>10} | {'Err. abs.':>10} | {'Err. rel.':>10}")
    print("-" * 62)

    for label, emp, theo in parametres:
        err_abs = abs(emp - theo)
        err_rel = erreur_relative(err_abs, theo)
        print(f"{label:<10} | {emp:>10.4f} | {theo:>10.4f} | {err_abs:>10.4f} | {err_rel:>10}")

    print(f"Z-score moyen: {z_score:.2f}\n")

U = LCG.LCG(nbre_valeurs=SIZE * 2)


discrete_esperance = 1 / P
discrete_variance = (1 - P) / (P ** 2)

continue_esperance = 0.0
continue_variance = 0.2
simulation_discrete = simuler_discrete(U[SIZE:], P)
moyenne_discrete, variance_discrete = moy_var_discrete(simulation_discrete)
afficher_qualite("Loi géométrique", moyenne_discrete, variance_discrete, discrete_esperance, discrete_variance, SIZE)

simulation_continue = simuler_continue(U[:SIZE])
moyenne_continue, variance_continue = moy_var_continue(simulation_continue)
afficher_qualite("Loi continue", moyenne_continue, variance_continue, continue_esperance, continue_variance, SIZE)

representer_loi_discrete(simulation_discrete, P)
representer_loi_continue(simulation_continue)