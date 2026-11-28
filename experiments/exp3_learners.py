"""H3/H4/H5-lite with gradient learners (stand-ins for LLM policies).
(a) SFT vs RL under a shortcut-favouring feature bias s (attribute-1 feature scale).
(b) Do Bayes-selected counterfactuals (B=8) transfer to non-Bayesian learners? Equal feedback count controls."""
import sys; sys.path.insert(0, ".")
import numpy as np
from fire.env import sample_task, sample_train, p_train
from fire.ident import posterior_after
from fire.select import sel_vote_entropy, sel_random, observe
from fire.learners import train, evaluate, phi
from fire.stats import paired_boot, holm

R, N0, B = 100, 32, 8
rows = {}
for s in (1.0, 3.0):
    SC = (1, s, 1, 1); F = phi(SC)
    for method in ("none", "iid_more", "random_cf", "eig"):
        for mode in ("sft", "rl"):
            rows[(s, method, mode)] = []
    for r in range(R):
        rng = np.random.default_rng([r, 7]); t = sample_task(rng, 1.0)
        xs0 = sample_train(t, N0, rng); ys0 = t.labels[xs0]
        extra = {"none": [], "iid_more": list(sample_train(t, B, rng))}
        extra["random_cf"] = [int(x) for x in np.random.default_rng([r, 8]).integers(256, size=B)]
        w, rg, ex = posterior_after(xs0, ys0), np.random.default_rng([r, 9]), []
        for _ in range(B):
            x = sel_vote_entropy(w, rg); w, _ = observe(w, x, t.truth, "label", rg); ex.append(x)
        extra["eig"] = ex
        for method, add in extra.items():
            xs = np.array(list(xs0) + list(add), int); ys = t.labels[xs]
            for mode in ("sft", "rl"):
                W = train(xs, ys, mode, np.random.default_rng([r, 11]), scale=SC)
                rows[(s, method, mode)].append(evaluate(W, F, xs, ys, t.truth, t.rival))
print(f"rho=1, N0={N0}, R={R} rules; metrics averaged: verifier acc | semantic acc | shortcut rate")
print(" s   +B feedback   mode  ver    sem    shortcut")
for (s, method, mode), v in rows.items():
    a = np.array(v).mean(0)
    print(f"{s:3.1f}  {method:10s}  {mode:4s}  {a[0]:.3f}  {a[1]:.3f}  {a[2]:.3f}")
print("\nPaired tests on semantic accuracy (Holm-corrected within block):")
for s in (1.0, 3.0):
    tests = []
    for mode in ("sft", "rl"):
        for m in ("iid_more", "random_cf", "eig"):
            tests.append((f"s={s} {mode}: {m} - none", np.array(rows[(s, m, mode)])[:, 1] - np.array(rows[(s, "none", mode)])[:, 1]))
        tests.append((f"s={s} {mode}: eig - random_cf", np.array(rows[(s, "eig", mode)])[:, 1] - np.array(rows[(s, "random_cf", mode)])[:, 1]))
    tests.append((f"s={s} B=0: rl - sft", np.array(rows[(s, "none", "rl")])[:, 1] - np.array(rows[(s, "none", "sft")])[:, 1]))
    res = [paired_boot(d) for _, d in tests]; adj = holm([x[3] for x in res])
    for (n, _), (m, lo, hi, _p), pa in zip(tests, res, adj): print(f"  {n:34s} {m:+.3f} [{lo:+.3f},{hi:+.3f}]  p_holm={pa:.4f}")

print("\nH3 dynamics (rho=1, s=3, N0=32, no interventions): verifier vs semantic accuracy over training")
ck = [25, 100, 300, 1000, 3000]
for mode in ("sft", "rl"):
    cur = []
    for r in range(R):
        rng = np.random.default_rng([r, 7]); t = sample_task(rng, 1.0); xs = sample_train(t, N0, rng); ys = t.labels[xs]
        _, c = train(xs, ys, mode, np.random.default_rng([r, 11]), scale=(1, 3, 1, 1), steps=3000, eval_at=set(ck), truth=t.truth, rival=t.rival)
        cur.append(c)
    a = np.array(cur).mean(0)
    print(f"  {mode}: " + "  ".join(f"t={int(x[0])}: ver={x[1]:.2f} sem={x[2]:.2f} short={x[3]:.2f}" for x in a))
