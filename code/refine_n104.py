import numpy as np
from scipy.optimize import minimize
import time

N = 104
idx_i, idx_j = np.triu_indices(N, k=1)
M = len(idx_i)

def unpack(v): return v[0:N], v[N:2*N], v[2*N:3*N]
def neg_sum_r(v): return -np.sum(v[2*N:3*N])
def neg_sum_r_grad(v):
    g = np.zeros(3*N); g[2*N:3*N] = -1.0
    return g

def wall_fun(v):
    x, y, r = unpack(v)
    return np.concatenate([x-r, 1-x-r, y-r, 1-y-r])

def _wall_jac_build():
    J = np.zeros((4*N, 3*N))
    for k in range(N):
        J[k, k] = 1; J[k, 2*N+k] = -1
        J[N+k, k] = -1; J[N+k, 2*N+k] = -1
        J[2*N+k, N+k] = 1; J[2*N+k, 2*N+k] = -1
        J[3*N+k, N+k] = -1; J[3*N+k, 2*N+k] = -1
    return J
WALL_J = _wall_jac_build()
def wall_jac_fast(v): return WALL_J

def pair_fun(v):
    x, y, r = unpack(v)
    dx = x[idx_i]-x[idx_j]; dy = y[idx_i]-y[idx_j]
    d = np.sqrt(dx*dx+dy*dy) + 1e-12
    return d - r[idx_i] - r[idx_j]

def pair_jac(v):
    x, y, r = unpack(v)
    dx = x[idx_i]-x[idx_j]; dy = y[idx_i]-y[idx_j]
    d = np.sqrt(dx*dx+dy*dy) + 1e-12
    J = np.zeros((M, 3*N))
    rows = np.arange(M)
    J[rows, idx_i] = dx/d; J[rows, idx_j] = -dx/d
    J[rows, N+idx_i] = dy/d; J[rows, N+idx_j] = -dy/d
    J[rows, 2*N+idx_i] = -1; J[rows, 2*N+idx_j] = -1
    return J

cons = [
    {'type':'ineq','fun': wall_fun, 'jac': wall_jac_fast},
    {'type':'ineq','fun': pair_fun, 'jac': pair_jac},
]
bounds = [(0,1)]*N + [(0,1)]*N + [(0,0.5)]*N

def feasible(v, tol=1e-6):
    return np.all(wall_fun(v) >= -tol) and np.all(pair_fun(v) >= -tol)

def optimize_from(v0, maxiter=250):
    return minimize(neg_sum_r, v0, jac=neg_sum_r_grad, method='SLSQP',
                     bounds=bounds, constraints=cons,
                     options={'maxiter':maxiter, 'ftol':1e-10})

v_best = np.load('/home/claude/best_packing_n104.npy')
best_val = -neg_sum_r(v_best)
print("starting from:", best_val)

rng = np.random.default_rng(31415)
t0 = time.time()
TIME_BUDGET = 220
trial = 0
while time.time() - t0 < TIME_BUDGET:
    trial += 1
    x, y, r = unpack(v_best.copy())
    mode = rng.choice(['big_jump','shrink_random','small_noise'], p=[0.4,0.3,0.3])
    if mode == 'big_jump':
        k = rng.integers(2,8)
        ids = rng.choice(N, size=k, replace=False)
        for i in ids:
            x[i]=rng.uniform(0.02,0.98); y[i]=rng.uniform(0.02,0.98); r[i]=0.004
    elif mode == 'shrink_random':
        k = rng.integers(5,15)
        ids = rng.choice(N, size=k, replace=False)
        r[ids]*=0.1
        x[ids]+=rng.normal(0,0.03,size=k); y[ids]+=rng.normal(0,0.03,size=k)
    else:
        scale = rng.choice([0.006,0.015,0.03])
        x += rng.normal(0,scale,N); y += rng.normal(0,scale,N)
    v0 = np.concatenate([x,y,r])
    v0[0:2*N] = np.clip(v0[0:2*N],0.001,0.999)
    v0[2*N:3*N] = np.clip(v0[2*N:3*N],0.001,0.5)

    res = optimize_from(v0)
    val = -res.fun
    if feasible(res.x) and val > best_val + 1e-9:
        best_val = val
        v_best = res.x.copy()
        np.save('/home/claude/best_packing_n104.npy', v_best)
        print(f"trial {trial} [{mode}]: IMPROVED to {best_val:.8f} (t={time.time()-t0:.0f}s) [saved]")

print("FINAL BEST:", best_val, "after", trial, "trials")
