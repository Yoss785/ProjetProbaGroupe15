import numpy as np
import matplotlib.pyplot as plt
import math
import random

#fonction discrete: exp(-lamda) * (lamda^k) / k! avec lambda = 0.37
#fonction continue: (3/4)(1-X^2) sur [-1,1]

def fonction_discrete(k, lamda=0.37):
    return np.exp(-lamda) * (lamda ** k) / math.factorial(k)

def repartition_discrete(k):
    return 1 - (1 - 0.37) ** k

def inverse_discrete(u, lamda=0.37):
    x = 0
    while u > repartition_discrete(x):
        x += 1
    return x

def fonction_continue(x):
    return (3/4) * (1 - x**2)

def repartition_continue(x):
    if x < -1:
        return 0
    elif x > 1:
        return 1
    else:
       return -1/4 * (x**3) + 3/4 * x + 1/2 
    
def inverse_continue(u):
    if u < 0 or u > 1:
        raise ValueError("u must be in [0, 1]")
    elif u == 0:
        return -1
    elif u == 1:
        return 1
    else:
        #formule de l'inverse puisque F(x) est strictement croissante sur [-1,1]
        return 2 * math.sin(1/3 * math.asin(2 * u - 1))

for k in range(10):
    x = random.uniform(-1, 1)
    print(f"repartition_continue({x}) = {repartition_continue(x)}")
    print(f"inverse_continue({repartition_continue(x)}) = {inverse_continue(repartition_continue(x))}")

#Il manque analyser les fonctions + comparer avec les lois theoriques

'''
for k in range(10):
    u = random.uniform(0, 1)
    print(f"inverse_discrete({u}) = {inverse_discrete(u)}")
'''
'''for k in range(10):
    resultat = repartition_discrete(k)
    print(f"f_discrete({k}) = {resultat}")
    print(f"inverse_discrete({resultat}) = {inverse_discrete(resultat)}")
'''

