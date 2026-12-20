N = 10000

# def LCG(nbre_valeurs, x0, a, m, c):
#     nbre_tab = []
#     x = x0
#     for i in range (nbre_valeurs):
#         x = (a * x + c)%m
#         nbre_tab.append(x/m) #on divise par m pour revenir entre 0 et 1

#     return nbre_tab

def LCG(nbre_valeurs, x0 = 1, a = 1549681957 ,m=2**32 ,c = 2718281829):
    nbre_tab = []
    x = x0
    for i in range (nbre_valeurs):
        x = (a * x + c)%m
        nbre_tab.append(x/m) #on divise par m pour revenir entre 0 et 1

    return nbre_tab

mauvais = (LCG(m = 10, a = 3, c = 0, x0 = 1, nbre_valeurs=20))
#print (mauvais)
print (f"Il y a {len(set(mauvais))} valeurs distinctes")
print()

# on choisi un multiplicateur qui peut créer une boucle rapidement avec le modulo
# on met également l'incrément à 0 pour ne pas créer de décalage

# Le générateur est très mauvais ici, on obtient une suite de valeur [3,9,7,1] qui se répète en boucle
# En divisant par 10 pour revenir à une simulation d'une loi uniforme
# pour 20 valeurs on obtient : [0.3, 0.9, 0.7, 0.1, 0.3, 0.9, 0.7, 0.1, 0.3, 0.9, 0.7, 0.1, 0.3, 0.9, 0.7, 0.1, 0.3, 0.9, 0.7, 0.1]
# c'est une période de 4 seulement, donc sur 10000 valeurs la suite se répète 2500 fois
#print (LCG(m = 10, a = 3, c = 0, x0 = 1, nbre_valeurs=100))

#pour trouver les meilleurs paramètres on utilise le théorème de Hull-Dobell : 
#il énonce les conditions suivante :
# c et m n'ont aucun diviseur commun
# a − 1 est divisible par chaque nombre premier qui divise m
# a − 1 est divisible par 4 si m est divisible par 4

#On veut un échantillon de taille N=10000 :

#version améliorée :
    # a = 3261
    # m = 10000
    # c = 199


ameliore = (LCG(m = 10000, a = 3261, c = 199, x0 = 1, nbre_valeurs=N))
#print (ameliore)
print (f"Il y a {len(set(ameliore))} valeurs distinctes")
print()

#version optimale (par défaut)
    # m = 2**32
    # a = 1549681957    56 = 4*14 donc divisible par 4
    # c = 2718281829    impair pour période maximale

optimal = LCG(N)
#print (optimal)
print (f"Il y a {len(set(optimal))} valeurs distinctes")
print()



#------------- Graphique ----------------------

import matplotlib.pyplot as plt

types = [mauvais, ameliore, optimal]
titres = ["mauvais", "amelioré", "optimal"]

fig, axes = plt.subplots(2, 3, figsize=(14, 8))

for i in range(3):
    axes[0, i].hist(types[i], bins=20)
    axes[0, i].set_title("Histogramme : " + titres[i])
    
    axes[1, i].scatter(types[i][:-1], types[i][1:], s=1)
    axes[1, i].set_title("évolution de la suite : " + titres[i])  #on place tous les points u_n et u_n+1 pour voir si il ya des comportements redondants

plt.tight_layout()
plt.show()

#La version "mauvaise" n'a que 4 valeurs comme vu précédemment
#LA version "améliorée" a bien 10000 valeurs mais on voit qu'elles sont affichées en droite parallèles ce qui traduit une prévisibilité dans la génération des nombres
#Enfin le modèle "optimal" est représent par un nuage de point uniforme et désordonné, on a donc bien ce qu'on cherche : connaître un point n'influe pas sur la valeur du suivant 


# ---- PARTIE BONUS : Comparaison de mon LCG avec la fonction rand de python ----

import random
import numpy as np

python_rand = [random.random() for i in range(N)]

types = [optimal, python_rand]
titres = ["optimal", "Mersenne Twister"]

fig, axes = plt.subplots(2, 2, figsize=(20, 8))

for i in range(len(types)):
    axes[0, i].hist(types[i], bins=20)
    axes[0, i].set_title("Histogramme : " + titres[i])
    
    axes[1, i].scatter(types[i][:-1], types[i][1:], s=1)
    axes[1, i].set_title("évolution de la suite : " + titres[i])

plt.tight_layout()
plt.show()