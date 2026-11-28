"""H4 in a harder regime: the truth has a rule EXCEPTION on a rare (attr2,attr3) cell that is
absent from the training support (so feedback-equivalent to the exception-free rule).
Random queries rarely hit the hidden cell; targeted queries should find it fast.
Controls: 'iid_train' = extra samples from the training distribution (equal feedback count)."""
import sys; sys.path.insert(0, ".")
import numpy as np
from fire.env import X_ATTR, PRED as PB, MAPS, V, A, N_INST, p_train, PI
from fire.stats import paired_boot, holm
from fire.select import hb

CELL = X_ATTR[:, 2] * V + X_ATTR[:, 3]
# Hypotheses: base rule on attr 0/1 (512) x {no exception} U {(cell, action)} (64)
base_attr = np.repeat([0, 1], len(MAPS)); base_map = np.tile(MAPS, (2, 1))
BASE = np.stack([base_map[i][X_ATTR[:, base_attr[i]]] for i in range(512)])          # (512,256)
H = [BASE]
for c in range(16):
    for e in range(A):
        B = BASE.copy(); B[:, CELL == c] = e; H.append(B)
PRED = np.concatenate(H).astype(np.int8)                                              # (512*65,256)
META = np.concatenate([np.stack([np.arange(512), np.full(512, -1), np.full(512, -1)], 1)] +
                      [np.stack([np.arange(512), np.full(512, c), np.full(512, e)], 1) for c in range(16) for e in range(A)])
SIM_PRIOR = np.where(META[:, 1] < 0, 1.0, 1.0 / 64)   # exceptions share half the prior mass

def predictive(w, P):
    w = w / w.sum(); return np.stack([w @ (P == a) for a in range(A)], 1)
def gibbs_err(w, P, y): return float(w @ np.mean(P != y, 1) / w.sum())

def make_task(seed, n0=24):
    rng = np.random.default_rng(seed)
    while True:
        m = MAPS[rng.integers(len(MAPS))]
        if len(set(m)) < 3: continue
        base = np.array([m[X_ATTR[x, 0]] for x in range(N_INST)])
        c_star, e_star = int(rng.integers(16)), int(rng.integers(A))
        y = base.copy(); y[CELL == c_star] = e_star
        if np.mean(y[CELL == c_star] != base[CELL == c_star]) >= 0.5: break
    ptr = p_train(1.0) * (CELL != c_star); ptr /= ptr.sum()                          # hidden cell never trained on
    xs = rng.choice(N_INST, n0, p=ptr)
    w = SIM_PRIOR.copy()
    for x in xs: w = w * (PRED[:, x] == y[x])
    keep = w > 0
    return y, ptr, PRED[keep], w[keep]                                                # exact pruning of zero-posterior rules

def run(task, rng, channel, method, B=30):
    y, ptr, P, w = task; w = w.copy()
    traj = [gibbs_err(w, P, y)]
    for b in range(B):
        q = predictive(w, P)
        if method == "random": x = int(rng.integers(N_INST))
        elif method == "iid_train": x = int(rng.choice(N_INST, p=ptr))
        elif method == "vote_entropy": s = -(q * np.log2(np.clip(q, 1e-12, 1))).sum(1); x = int(rng.choice(np.flatnonzero(s >= s.max() - 1e-12)))
        elif method == "eig_binary": s = (q * hb(q)).sum(1); x = int(rng.choice(np.flatnonzero(s >= s.max() - 1e-12)))
        elif method == "oracle":
            qy = q[np.arange(N_INST), y]
            s = (1 - qy) if channel == "label" else qy * (1 - qy) + (np.sum(q ** 2, 1) - qy ** 2)
            x = int(rng.choice(np.flatnonzero(s >= s.max() - 1e-12)))
        if channel == "label": w = w * (P[:, x] == y[x])
        else:
            a = int(rng.choice(A, p=q[x] / q[x].sum()))
            w = w * (P[:, x] == a) if a == y[x] else w * (P[:, x] != a)
        traj.append(gibbs_err(w, P, y))
    return traj

if __name__ == "__main__":
    R, methods = 150, ["iid_train", "random", "vote_entropy", "eig_binary", "oracle"]
    tasks = [make_task(r) for r in range(R)]
    print("hidden-cell regime: truth has an exception on a cell absent from training (rho=1, N0=24)")
    for channel in ("label", "binary"):
        res = {m: np.array([run(tasks[r], np.random.default_rng([r, mi]), channel, m) for r in range(R)]) for mi, m in enumerate(methods)}
        print(f"\n=== channel={channel}: semantic error of Gibbs learner vs. budget (R={R} rules) ===")
        print("method          err@0  err@4  err@8  err@16 err@30   budget-to-err<=2%   AUC")
        for m in methods:
            a = res[m]; hit = a <= 0.02; q = np.where(hit.any(1), hit.argmax(1), 31)
            print(f"{m:14s} {a[:,0].mean():6.3f} {a[:,4].mean():6.3f} {a[:,8].mean():6.3f} {a[:,16].mean():6.3f} {a[:,30].mean():6.3f}   {q.mean():9.2f}   {a.mean():.4f}")
        ps, rows = [], []
        for m in methods:
            if m in ("random", "iid_train"): continue
            d = res["random"].mean(1) - res[m].mean(1); mean, lo, hi, p = paired_boot(d); ps.append(p); rows.append((m, mean, lo, hi))
        for (m, mean, lo, hi), pa in zip(rows, holm(ps)):
            print(f"   AUC-error reduction vs random: {m:13s} {mean:+.4f} [{lo:+.4f},{hi:+.4f}] Holm p={pa:.4f}")
        d = res["vote_entropy"].mean(1) - res["eig_binary"].mean(1); mean, lo, hi, p = paired_boot(d)
        print(f"   channel-matched EIG vs vote-entropy: AUC-error reduction {mean:+.4f} [{lo:+.4f},{hi:+.4f}] p={p:.4f} (positive => eig_binary better)")
        d = res["iid_train"].mean(1) - res["random"].mean(1); mean, lo, hi, p = paired_boot(d)
        print(f"   random counterfactual vs iid-train extra data: AUC-error {mean:+.4f} [{lo:+.4f},{hi:+.4f}]")
