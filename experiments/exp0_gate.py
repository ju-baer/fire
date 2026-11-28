"""Gate 2 (construction): rules that are feedback-equivalent in training but disagree at test."""
import sys; sys.path.insert(0, ".")
import numpy as np
from fire.env import sample_task, p_train, PRED
from fire.ident import feedback_equivalent, d_test

rng = np.random.default_rng(0)
print("rho   P(equiv truth~rival)  mean d_test(truth,rival)  support size")
for rho in [0.0, 0.5, 0.9, 1.0]:
    eq, d = [], []
    for _ in range(200):
        t = sample_task(rng, rho)
        eq.append(feedback_equivalent(t.truth, t.rival, rho)); d.append(d_test(t.truth, t.rival))
    print(f"{rho:4.1f}  {np.mean(eq):18.2f}  {np.mean(d):24.3f}  {(p_train(rho) > 0).sum():12d}")
