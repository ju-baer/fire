"""H4 (Bayes learner): which counterfactual queries best separate truth from shortcut?
Channels: label (SFT-like demonstrations) vs binary (RLVR-like: agent answers, sees 1 bit)."""
import sys, json; sys.path.insert(0, ".")
import numpy as np
from fire.env import sample_task, sample_train, PRED
from fire.ident import posterior_after, gibbs_error
from fire.select import METHODS, observe
from fire.learners import train, predict_probs
from fire.stats import paired_boot, holm

R, N0, BMAX, THR = 150, 24, 24, 0.05
SC = (1, 1, 1, 1)
names = ["random", "learner_unc", "vote_entropy", "eig_binary", "oracle"]
out = {}
for rho in (0.95, 1.0):
    for channel in ("label", "binary"):
        res = {m: [] for m in names}
        for r in range(R):
            seed = 1000 * r + int(rho * 100)
            rng0 = np.random.default_rng(seed)
            t = sample_task(rng0, rho); xs0 = sample_train(t, N0, rng0); ys0 = t.labels[xs0]
            w0 = posterior_after(xs0, ys0)
            for mi, m in enumerate(names):
                rng = np.random.default_rng(seed * 7 + mi)
                w, known = w0.copy(), list(zip(xs0, ys0)); W = None; traj = [gibbs_error(w, t.truth)]
                for b in range(BMAX):
                    kw = dict(truth=t.truth, channel=channel)
                    if m == "learner_unc":
                        kx, ky = zip(*known)
                        W = train(kx, ky, "sft", rng, scale=SC, steps=60, W0=W if W is not None else None)
                        kw["probs"] = predict_probs(W, SC)
                    x = METHODS[m](w, rng, **kw)
                    w, obs = observe(w, x, t.truth, channel, rng)
                    if obs: known.append(obs)
                    traj.append(gibbs_error(w, t.truth))
                res[m].append(traj)
        out[f"{rho}_{channel}"] = {m: np.array(v) for m, v in res.items()}
        print(f"\n=== rho={rho} channel={channel}  (R={R} rules, N0={N0}, sem. error of Gibbs learner) ===")
        print("method          err@0  err@4  err@8  err@16 err@24   budget-to-err<=5%   AUC(err, B<=24)")
        for m in names:
            a = np.array(res[m]); hit = (a <= THR)
            q = np.where(hit.any(1), hit.argmax(1), BMAX + 1)
            print(f"{m:14s} {a[:,0].mean():6.3f} {a[:,4].mean():6.3f} {a[:,8].mean():6.3f} {a[:,16].mean():6.3f} {a[:,24].mean():6.3f}   {q.mean():8.2f}          {a.mean():.4f}")
        # paired comparisons vs random on AUC, Holm-corrected
        ps, rows = [], []
        for m in names[1:]:
            d = np.array(res["random"]).mean(1) - np.array(res[m]).mean(1)       # positive => m better
            mean, lo, hi, p = paired_boot(d); ps.append(p); rows.append((m, mean, lo, hi))
        adj = holm(ps)
        for (m, mean, lo, hi), pa in zip(rows, adj):
            print(f"   AUC-error reduction vs random: {m:13s} {mean:+.4f} [{lo:+.4f},{hi:+.4f}] Holm p={pa:.4f}")
np.savez("results/exp2.npz", **{f"{k}|{m}": v for k, d in out.items() for m, v in d.items()})
