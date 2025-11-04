import numpy as np

def sphere(x):
    return np.sum(x**2)

def rastrigin(x):
    return np.sum(x**2 - 10*np.cos(2*np.pi*x) + 10)

def ackley(x):
    a = 20
    b = 0.2
    c = 2 * np.pi
    d = len(x)
    return -a * np.exp(-b * np.sqrt(np.sum(x**2) / d)) - \
        np.exp(np.sum(np.cos(c * x)) / d) + a + np.e 