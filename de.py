import numpy as np

class DE:
    def __init__(self, pop_size, dim, bound, F=0.8, CR=0.9):
        self.pop_size = pop_size
        self.dim = dim
        self.bound = bound
        self.F = F
        self.CR = CR

    def optimizar(self, funcion, iterations):
        pop = np.random.uniform(self.bound[0], self.bound[1], (self.pop_size, self.dim))
        best_values = []
        for _ in range(iterations):
            for i in range(self.pop_size):
                idxs = [idx for idx in range(self.pop_size) if idx != i]
                a, b, c = pop[np.random.choice(idxs, 3, replace=False)]
                mutant = np.clip(a + self.F * (b - c), self.bound[0], self.bound[1])
                cross_points = np.random.rand(self.dim) < self.CR
                trial = np.where(cross_points, mutant, pop[i])

                if funcion(trial) < funcion(pop[i]):
                    pop[i] = trial

            fitness = np.array([funcion(ind) for ind in pop])
            best_values.append(np.min(fitness))
        
        return best_values[-1], best_values
    