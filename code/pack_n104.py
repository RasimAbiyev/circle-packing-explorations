import numpy as np
from scipy.optimize import minimize
import time

N = 104
idx_i, idx_j = np.triu_indices(N, k=1)  # pair indices
M = len(idx_i)
print(f"N={N}, vars={3*N}, pairs={M}")

def unpack(v):
    return v[0:N], v[N:2*N], v[2*N:3*N]

def neg_sum_r(v):
    return -np.sum(v[2*N:3*N])

def neg_sum_r_grad(v):
    g = np.zeros(3*N); g[2*N:3*N] = -1.0
    return g

# Wall constraints, vectorized: [x-r, 1-x-r, y-r, 1-y-r] for all i  -> 4N values
def wall_fun(v):
    x, y, r = unpack(v)
    return np.concatenate([x-r, 1-x-r, y-r, 1-y-r])

def wall_jac(v):
    J = np.zeros((4*N, 3*N))
    for k in range(N):
        # x-r
        J[k, k] = 1; J[k, 2*N+k] = -1
        # 1-x-r
        J[N+k, k] = -1; J[N+k, 2*N+k] = -1
        # y-r
        J[2*N+k, N+k] = 1; J[2*N+k, 2*N+k] = -1
        # 1-y-r
        J[3*N+k, N+k] = -1; J[3*N+k, 2*N+k] = -1
    return J

# Precompute wall jacobian once (constant!)
WALL_J = wall_jac(np.zeros(3*N))

def wall_jac_fast(v):
    return WALL_J

# Pairwise non-overlap constraints, vectorized: dist(i,j) - r_i - r_j >= 0
def pair_fun(v):
    x, y, r = unpack(v)
    dx = x[idx_i] - x[idx_j]
    dy = y[idx_i] - y[idx_j]
    d = np.sqrt(dx*dx + dy*dy) + 1e-12
    return d - r[idx_i] - r[idx_j]

def pair_jac(v):
    x, y, r = unpack(v)
    dx = x[idx_i] - x[idx_j]
    dy = y[idx_i] - y[idx_j]
    d = np.sqrt(dx*dx + dy*dy) + 1e-12
    J = np.zeros((M, 3*N))
    rows = np.arange(M)
    J[rows, idx_i] = dx / d
    J[rows, idx_j] = -dx / d
    J[rows, N+idx_i] = dy / d
    J[rows, N+idx_j] = -dy / d
    J[rows, 2*N+idx_i] = -1
    J[rows, 2*N+idx_j] = -1
    return J

cons = [
    {'type': 'ineq', 'fun': wall_fun, 'jac': wall_jac_fast},
    {'type': 'ineq', 'fun': pair_fun, 'jac': pair_jac},
]

bounds = [(0,1)]*N + [(0,1)]*N + [(0,0.5)]*N

def feasible(v, tol=1e-6):
    return np.all(wall_fun(v) >= -tol) and np.all(pair_fun(v) >= -tol)

def hex_init(seed=0):
    rng = np.random.default_rng(seed+1000)
    k = int(np.ceil(np.sqrt(N/0.87)))
    pts = []
    dx = 0.9/max(k-1,1)
    dy = dx*0.87
    row=0
    y=0.05
    while len(pts) < N and y < 0.97:
        offset = (dx/2) if row%2==1 else 0
        x = 0.05+offset
        while x < 0.97 and len(pts)<N:
            pts.append((x,y))
            x+=dx
        y+=dy
        row+=1
    while len(pts) < N:
        pts.append((rng.uniform(0.05,0.95), rng.uniform(0.05,0.95)))
    x = np.array([p[0] for p in pts]); y = np.array([p[1] for p in pts])
    r = np.full(N,0.008)
    return np.concatenate([x,y,r])

if __name__ == '__main__':
    best_val, best_x = -1, None
    starts = [hex_init(s) for s in range(6)]
    t0 = time.time()
    for i, v0 in enumerate(starts):
        res = minimize(neg_sum_r, v0, jac=neg_sum_r_grad, method='SLSQP',
                        bounds=bounds, constraints=cons,
                        options={'maxiter': 300, 'ftol': 1e-10})
        val = -res.fun
        ok = feasible(res.x)
        print(f"start {i}: val={val:.6f} feasible={ok} t={time.time()-t0:.1f}s")
        if ok and val > best_val:
            best_val = val
            best_x = res.x.copy()
    print("BEST:", best_val)
    if best_x is not None:
        np.save('/home/claude/best_packing_n104.npy', best_x)
