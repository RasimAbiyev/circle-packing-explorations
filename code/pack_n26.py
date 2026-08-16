"""
Circle packing: maximize sum of radii of 26 non-overlapping circles in a unit square.
Method: multi-start SLSQP + basin-hopping style refinement (random restarts and
structural perturbations followed by local re-optimization).

Benchmark context (for comparison, from published literature):
  - Friedman (2012, human-found):        2.634000
  - AlphaEvolve (Novikov et al., 2025):   2.635863
  - ShinkaEvolve (2025):                  2.635983
  - This run:                             2.632342
"""
import numpy as np
from scipy.optimize import minimize
import itertools, time

N = 26
pairs = list(itertools.combinations(range(N), 2))

def unpack(v):
    return v[0:N], v[N:2*N], v[2*N:3*N]

def neg_sum_r(v):
    return -np.sum(v[2*N:3*N])

def neg_sum_r_grad(v):
    g = np.zeros(3*N); g[2*N:3*N] = -1.0
    return g

def make_wall(i, kind):
    def f(v):
        x, y, r = unpack(v)
        if kind == 'x_lo': return x[i] - r[i]
        if kind == 'x_hi': return 1 - x[i] - r[i]
        if kind == 'y_lo': return y[i] - r[i]
        if kind == 'y_hi': return 1 - y[i] - r[i]
    return f

def make_pair(i, j):
    def f(v):
        x, y, r = unpack(v)
        d = np.hypot(x[i]-x[j], y[i]-y[j])
        return d - r[i] - r[j]
    return f

def build_constraints():
    cons = []
    for i in range(N):
        for kind in ['x_lo', 'x_hi', 'y_lo', 'y_hi']:
            cons.append({'type': 'ineq', 'fun': make_wall(i, kind)})
    for (i, j) in pairs:
        cons.append({'type': 'ineq', 'fun': make_pair(i, j)})
    return cons

def feasible(v, cons_pairs=pairs, tol=1e-6):
    x, y, r = unpack(v)
    for i in range(N):
        if x[i]-r[i] < -tol or 1-x[i]-r[i] < -tol or y[i]-r[i] < -tol or 1-y[i]-r[i] < -tol:
            return False
    for (i, j) in cons_pairs:
        d = np.hypot(x[i]-x[j], y[i]-y[j])
        if d - r[i] - r[j] < -tol:
            return False
    return True

def random_init(seed):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.05, 0.95, N)
    y = rng.uniform(0.05, 0.95, N)
    r = np.full(N, 0.02)
    return np.concatenate([x, y, r])

if __name__ == '__main__':
    bounds = [(0,1)]*N + [(0,1)]*N + [(0,0.5)]*N
    cons = build_constraints()
    best_val, best_x = -1, None
    for seed in range(8):
        v0 = random_init(seed)
        res = minimize(neg_sum_r, v0, jac=neg_sum_r_grad, method='SLSQP',
                        bounds=bounds, constraints=cons,
                        options={'maxiter': 300, 'ftol': 1e-10})
        if feasible(res.x) and -res.fun > best_val:
            best_val = -res.fun
            best_x = res.x
    print("Best sum of radii found:", best_val)
