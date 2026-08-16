import numpy as np
from scipy.optimize import minimize
import itertools, time, signal

N = 50
pairs = list(itertools.combinations(range(N), 2))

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

def optimize_from(v0, maxiter=60):
    return minimize(neg_sum_r, v0, jac=neg_sum_r_grad, method='SLSQP',
                     bounds=bounds, constraints=cons,
                     options={'maxiter':maxiter, 'ftol':1e-10})

v_best = np.load('/home/claude/best_packing_n50.npy')
best_val = -neg_sum_r(v_best)
print("starting from:", best_val)

rng = np.random.default_rng(9001)
t0 = time.time()
TIME_BUDGET = 210
trial = 0

while time.time() - t0 < TIME_BUDGET:
    trial += 1
    v0 = v_best.copy()
    x,y,r = unpack(v0)
    mode = rng.choice(['big_jump','shrink_random','small_noise'], p=[0.4,0.3,0.3])
    if mode == 'big_jump':
        k = rng.integers(1,5)
        idxs = rng.choice(N, size=k, replace=False)
        for i in idxs:
            x[i] = rng.uniform(0.02,0.98); y[i] = rng.uniform(0.02,0.98); r[i]=0.005
    elif mode == 'shrink_random':
        k = rng.integers(3,8)
        idxs = rng.choice(N, size=k, replace=False)
        r[idxs] *= 0.1
        x[idxs] += rng.normal(0,0.04,size=k)
        y[idxs] += rng.normal(0,0.04,size=k)
    else:
        scale = rng.choice([0.008,0.02,0.04])
        x += rng.normal(0,scale,N); y += rng.normal(0,scale,N)

    v0 = np.concatenate([x,y,r])
    v0[0:2*N] = np.clip(v0[0:2*N], 0.001, 0.999)
    v0[2*N:3*N] = np.clip(v0[2*N:3*N], 0.001, 0.5)

    signal.alarm(35)
    try:
        res = optimize_from(v0)
    except TimeoutErr:
        signal.alarm(0)
        continue
    signal.alarm(0)
    val = -res.fun
    if feasible(res.x) and val > best_val + 1e-9:
        best_val = val
        v_best = res.x.copy()
        np.save('/home/claude/best_packing_n50.npy', v_best)
        print(f"trial {trial} [{mode}]: IMPROVED to {best_val:.8f} (t={time.time()-t0:.0f}s) [saved]")

print("FINAL BEST:", best_val, "after", trial, "trials")
np.save('/home/claude/best_packing_n50.npy', v_best)
