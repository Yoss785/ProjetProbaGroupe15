from 1 import *
import math


def box_muller(U, V, N = 10000, esperance = 20, ecartType = 36) :
    X = []
    Y = []

    for i in range(N) :
        X[i].append((math.sqrt(-2 * math.log(U)))) * math.cos(2 * math.pi * V[i])

    for k in range(V) :
        Y[k].append((math.sqrt(-2 * math.log(U)))) * math.sin(2 * math.pi * V[k])

U = LCG(N)
V = LCG(N)