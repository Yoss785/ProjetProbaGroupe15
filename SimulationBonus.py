from SimulationParInversion import fonction_discrete, inverse_continue
import random
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import chi2


# Simulation de la fonction geometrique par des epreuves de Bernouilli successives
def simuler_discrete_bernoulli(n, p=0.37):
    simulations = {}
    nb_uniformes = 0
    for _ in range(n):
        k = 1
        while random.random() >= p:
            k += 1
        nb_uniformes += k
        simulations[k] = simulations.get(k, 0) + 1

    return simulations, nb_uniformes

#Simulation de la loi continue par la méthode du rejet
def simuler_continue_rejet(n):
    valeurs = []
    essais = 0

    while len(valeurs) < n:
        essais += 1
        y = random.uniform(-1, 1)
        u = random.random() 
        if u <= 1 - y ** 2: 
            valeurs.append(y)

    taux_acceptation = n / essais
    return valeurs, taux_acceptation

# Test du khi-deux pour la loi géométrique, autre methode d'evaluation de la qualité de la simulation
def test_khi2_geometrique(simulations, p=0.37):
    n = sum(simulations.values())
    obs, theo = [], []

    k = 1
    while n * fonction_discrete(k, p) >= 5:
        obs.append(simulations.get(k, 0))
        theo.append(n * fonction_discrete(k, p))
        k += 1

    obs_queue = sum(v for val, v in simulations.items() if val >= k)
    theo_queue = n * ((1 - p) ** (k - 1))

    if theo_queue < 5 and len(obs) > 0:
        obs[-1] += obs_queue
        theo[-1] += theo_queue
    else:
        obs.append(obs_queue)
        theo.append(theo_queue)

    chi2_obs = sum((o - t) ** 2 / t for o, t in zip(obs, theo))
    ddl = len(obs) - 1  
    seuil = chi2.ppf(0.95, ddl)
    p_val = chi2.sf(chi2_obs, ddl)

    print(f"\n=== Test du khi-deux : G({p}) (n = {n}) ===")
    print(f"Classes : {len(obs)} (ddl = {ddl}) | chi2 = {chi2_obs:.4f} (seuil 5 % : {seuil:.4f})")
    print(f"p-valeur : {p_val:.4f} -> {'OK (H0 non rejetée)' if p_val >= 0.05 else 'Rejet de H0 à 5 %'}")
    return chi2_obs, p_val

# QQ-plot pour la loi continue, autre methode d'evaluation de la qualité de la simulation
def qq_plot_continue(valeurs):
    q_emp = np.sort(valeurs)
    n = len(q_emp)
    probs = (np.arange(1, n + 1) - 0.5) / n
    q_theo = [inverse_continue(float(u)) for u in probs]

    plt.figure(figsize=(6, 6))
    plt.scatter(q_theo, q_emp, s=4, alpha=0.6, label="Quantiles empiriques")
    plt.plot([-1, 1], [-1, 1], "r--", linewidth=1.5, label="Droite $y = x$")
    plt.xlabel("Quantiles théoriques")
    plt.ylabel("Quantiles empiriques")
    plt.title(f"QQ-plot — Loi continue (n = {n})")
    plt.axis("equal")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


simulations, nb_uniformes = simuler_discrete_bernoulli(10000)
test_khi2_geometrique(simulations)
valeurs, taux_acceptation = simuler_continue_rejet(10000)
qq_plot_continue(valeurs)