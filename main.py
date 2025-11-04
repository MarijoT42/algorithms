import numpy as np
import matplotlib.pyplot as plt
from benchmarks import rastrigin
from ais import AIS
from de import DE
from pso import PSO

pop = 50
dim = 30
iters = 200
bounds = (-5.12, 5.12)

algorithms = {
    'AIS': AIS(pop, dim, bounds),
    'DE': DE(pop, dim, bounds),
    'PSO': PSO(pop, dim, bounds)
}

curves = {}

for name, algo in algorithms.items():
    print(f"Ejecutando {name}...")
    best, curve = algo.optimizar(rastrigin, iters)
    curves[name] = curve
    print(f"{name}: mejor valor = {best:.6f}")

#plots
for name, curve in curves.items():
    plt.plot(curve, label=name)
plt.title("Rastrigin")
plt.xlabel("Iteraciones")
plt.ylabel("Mejor valor")
plt.legend()
plt.show()