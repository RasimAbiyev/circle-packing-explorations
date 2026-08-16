import numpy as np
from scipy.optimize import minimize
import itertools, time, signal, sys

N = 50
pairs = list(itertools.combinations(range(N), 2))
print(f"N={N}, variables={3*N}, pair-constraints={len(pairs)}")

class TimeoutErr(Exception): pass
def _handler(signum, frame): raise TimeoutErr()
signal.signal(signal.SIGALRM, _handler)

def unpack(v): return v[0:N], v[N:2*N], v[2*N:3*N]
def neg_sum_r(v): return -np.sum(v[2*N:3*N])
def neg_sum_r_grad(v):
    g = np.zeros(3*N); g[2*N:3*N] = -1.0
    return g

def make_wall(i, kind):
    def f(v):
        x,y,r = unpack(v)
        if kind=='x_lo': return x[i]-r[i]
        if kind=='x_hi': return 1-x[i]-r[i]
        if kind=='y_lo': return y[i]-r[i]
        if kind=='y_hi': return 1-y[i]-r[i]
    return f

def make_pair(i,j):
    def f(v):
        x,y,r = unpack(v)
        d = np.hypot(x[i]-x[j], y[i]-y[j])
        return d - r[i] - r[j]
    return f

cons = []
for i in range(N):
    for kind in ['x_lo','x_hi','y_lo','y_hi']:
        cons.append({'type':'ineq','fun': make_wall(i,kind)})
for (i,j) in pairs:
    cons.append({'type':'ineq','fun': make_pair(i,j)})

bounds = [(0,1)]*N + [(0,1)]*N + [(0,0.5)]*N

def feasible(v, tol=1e-6):
    x,y,r = unpack(v)
    for i in range(N):
        if x[i]-r[i] < -tol or 1-x[i]-r[i] < -tol or y[i]-r[i] < -tol or 1-y[i]-r[i] < -tol:
            return False
    for (i,j) in pairs:
        d = np.hypot(x[i]-x[j], y[i]-y[j])
        if d - r[i] - r[j] < -tol:
            return False
    return True

def random_init(seed):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.03,0.97,N)
    y = rng.uniform(0.03,0.97,N)
    r = np.full(N, 0.01)
    return np.concatenate([x,y,r])

def grid_init():
    k = int(np.ceil(np.sqrt(N)))
    xs = np.linspace(0.08,0.92,k)
    ys = np.linspace(0.08,0.92,k)
    pts = [(xx,yy) for yy in ys for xx in xs][:N]
    x = np.array([p[0] for p in pts]); y = np.array([p[1] for p in pts])
    r = np.full(N,0.01)
    return np.concatenate([x,y,r])

def hex_init(seed=0):
    # rough hexagonal-ish lattice, jittered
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
    r = np.full(N,0.01)
    return np.concatenate([x,y,r])

def optimize_from(v0, maxiter=150):
    res = minimize(neg_sum_r, v0, jac=neg_sum_r_grad, method='SLSQP',
                    bounds=bounds, constraints=cons,
                    options={'maxiter':maxiter, 'ftol':1e-10})
    return res

best_val = -1
best_x = None
starts = [grid_init(), hex_init()] + [random_init(s) for s in range(6)]

t0 = time.time()
for idx, v0 in enumerate(starts):
    signal.alarm(40)
    try:
        res = optimize_from(v0, maxiter=200)
    except TimeoutErr:
        signal.alarm(0)
        print(f"start {idx}: TIMEOUT")
        continue
    signal.alarm(0)
    val = -res.fun
    ok = feasible(res.x)
    print(f"start {idx}: sum_r={val:.6f} feasible={ok} t={time.time()-t0:.0f}s")
    if ok and val > best_val:
        best_val = val
        best_x = res.x.copy()

print("BEST FEASIBLE SUM OF RADII (N=50):", best_val)
np.save('/home/claude/best_packing_n50.npy', best_x)
