"""H1/H2: does the label-free gap Delta_hat(D) predict OOD error of (a) Bayes, (b) SFT, (c) RL learners?"""
import sys, json; sys.path.insert(0, ".")
import numpy as np
from fire.env import sample_task, sample_train, PRED
from fire.ident import posterior_after, pair_gap, gibbs_error
from fire.learners import train, evaluate, phi
from fire.stats import spearman_boot

RHOS, NS, R = [0.5, 0.8, 0.9, 0.95, 0.99, 1.0], [8, 16, 32, 64, 128], 60
rows = []
for ri, rho in enumerate(RHOS):
    for n in NS:
        for r in range(R):
            seed = hash((ri, n, r)) % 2**31
            rng = np.random.default_rng(seed)
            t = sample_task(rng, rho); xs = sample_train(t, n, rng); ys = t.labels[xs]
            w = posterior_after(xs, ys)
            row = dict(rho=rho, n=n, r=r, gap=pair_gap(w), bayes_err=gibbs_error(w, t.truth))
            F = phi((1, 1, 1, 1))
            for mode in ("sft", "rl"):
                W = train(xs, ys, mode, np.random.default_rng(seed + 1))
                ver, sem, sc = evaluate(W, F, xs, ys, t.truth, t.rival)
                row[f"{mode}_ver"], row[f"{mode}_err"], row[f"{mode}_short"] = ver, 1 - sem, sc
            rows.append(row)
json.dump(rows, open("results/exp1.json", "w"))

def col(k, f=lambda d: True): return np.array([d[k] for d in rows if f(d)])
print("== cell means (gap = label-free identifiability gap; errors on decoupled test) ==")
print(" rho    N   gap   bayes_err  sft_ver sft_err  rl_ver  rl_err")
for rho in RHOS:
    for n in NS:
        f = lambda d: d["rho"] == rho and d["n"] == n
        print(f"{rho:5.2f} {n:4d} {col('gap',f).mean():6.3f} {col('bayes_err',f).mean():8.3f}  "
              f"{col('sft_ver',f).mean():6.3f} {col('sft_err',f).mean():6.3f}  {col('rl_ver',f).mean():6.3f} {col('rl_err',f).mean():6.3f}")
# calibration: Bayes error should equal E[gap]
print("\ncalibration  mean bayes_err=%.4f  mean gap=%.4f" % (col('bayes_err').mean(), col('gap').mean()))
# H1: verifier acc high but semantic error high
amb = lambda d: d["rho"] == 1.0 and d["n"] >= 32
print("H1 (rho=1,N>=32): SFT ver=%.3f err=%.3f | RL ver=%.3f err=%.3f" % (col('sft_ver',amb).mean(), col('sft_err',amb).mean(), col('rl_ver',amb).mean(), col('rl_err',amb).mean()))
# H2: rank correlation, plus held-out-rho predictive comparison (gap vs {log N, rho})
for mode in ("sft", "rl"):
    r, lo, hi = spearman_boot(col("gap"), col(f"{mode}_err"))
    print(f"H2 {mode}: Spearman(gap, OOD err) = {r:.3f} [{lo:.3f},{hi:.3f}] over {len(rows)} runs")
    y = col(f"{mode}_err"); g = col("gap"); lr = np.log(col("n")); rh = col("rho")
    for name, X in [("gap", np.c_[np.ones_like(g), g]), ("logN+rho", np.c_[np.ones_like(g), lr, rh]), ("logN+rho+gap", np.c_[np.ones_like(g), lr, rh, g])]:
        sse = 0.0
        for held in RHOS:                         # leave-one-environment(rho)-out
            tr, te = rh != held, rh == held
            b = np.linalg.lstsq(X[tr], y[tr], rcond=None)[0]
            sse += np.sum((y[te] - X[te] @ b) ** 2)
        print(f"   LOEO-CV R^2 using [{name}]: {1 - sse / np.sum((y - y.mean()) ** 2):.3f}")
