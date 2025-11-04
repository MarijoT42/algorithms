import numpy as np

class PSO:
    def __init__(self, pop_size, dim, bounds, w=0.7 , c1=0.5, c2=0.5):
        self.pop_size = pop_size
        self.dim = dim
        self.bounds = bounds
        self.w, self.c1, self.c2 = w, c1, c2
    
    def optimizar (self, funcion, iterations):
        pos = np.random.uniform(self.bounds[0], self.bounds[1], (self.pop_size, self.dim))
        vel = np.zeros((self.pop_size, self.dim))
        
        pbest = pos.copy()
        pbest_val = np.array([funcion(x) for x in pos])

        gbest = pbest[np.argmin(pbest_val)].copy()
        best_values = []

        for _ in range(iterations):
            r1, r2 = np.random.rand(), np.random.rand()
            vel = self.w * vel + self.c1 * r1 * (pbest - pos) + self.c2 * r2 * (gbest - pos)
            pos = pos + vel

            fitness = np.array([funcion(x) for x in pos])
            improved = fitness < pbest_val
            pbest[improved] = pos[improved]
            pbest_val[improved] = fitness[improved]

            gbest = pbest[np.argmin(pbest_val).copy()]
            best_values.append(np.min(pbest_val))

        return best_values[-1], best_values