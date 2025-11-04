import numpy as np

class AIS:
    def __init__(self, pop_size, dim, bounds, beta=2, mutation_rate=0.1):
        self.pop_size = pop_size
        self.dim = dim
        self.bounds = bounds
        self.beta = beta
        self.mutation_rate = mutation_rate

    def mutate(self, population):
        return population + self.mutation_rate * np.random.randn(*population.shape)

    def optimizar(self, funcion, iterations):
        pop = np.random.uniform(self.bounds[0], self.bounds[1], (self.pop_size, self.dim))
        best_values = []

        for _ in range(iterations):
            fitness = np.array([funcion(ind) for ind in pop])
            ranks = np.argsort(fitness)
            pop = pop[ranks]
            fitness = fitness[ranks]

            best_values.append(fitness[0])

            clones = []
            for i in range(self.pop_size):
                n_clones = int(self.beta * (self.pop_size / (i+1)))
                clones.append(np.repeat([pop[i]], n_clones, axis=0))
            
            clones = np.vstack(clones)
            clones = self.mutate(clones)

            clone_fitness = np.array([funcion(c) for c in clones])
            best_indices = np.argsort(clone_fitness)[:self.pop_size]
            pop = clones[best_indices]

        return best_values[-1], best_values
