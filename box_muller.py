from lcg import LCG
import math
import statistics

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

X, Y = box_muller(U, V, esperance = 20, variance = 36)

print("Moyenne X :", round(statistics.mean(X), 2))
print("Variance X :", round(statistics.variance(X), 2))
print("Écart-type X :", round(statistics.stdev(X), 2))

print()

print("Moyenne Y :", round(statistics.mean(Y), 2))
print("Variance Y :", round(statistics.variance(Y), 2))
print("Écart-type Y :", round(statistics.stdev(Y), 2))

print()

print("Corrélation X/Y :", round(statistics.correlation(X, Y), 3))