# Theory notes (targets, with status)

Setting: finite hypothesis class H, prior pi, training feedback D. Posterior pi_D. d_test = disagreement on the target distribution.

**Correction to the original draft.** Delta = sup_z sup_{z' in [z]} d_test is vacuous for any rich class: a lookup-table
hypothesis that memorises the training labels and answers arbitrarily elsewhere is always feedback-equivalent to the truth.
Use the *posterior-weighted* gap instead:

    Delta_hat(D) = E_{h,h' ~ pi_D} d_test(h,h') = 1 - E_x sum_a q_D(a|x)^2        (label-free: needs no ground truth)

where q_D(a|x) is the posterior predictive. Keep the worst-case form only inside a restricted H (e.g. single-attribute rules).

* **P1 (impossibility, easy).** If h1, h2 in H have identical feedback distributions on the training support and d_test(h1,h2)=eps,
  any learner has max-over-{h1,h2} error >= eps/2 for 0/1 loss (two-point argument; Le Cam). Status: standard; the contribution is the construction (env.py).
* **P2 (calibration, proved by exchangeability).** If the truth is drawn from pi_D, a posterior-sampling learner has expected semantic error exactly Delta_hat(D).
  Empirical check: mean Bayes error = mean gap = 0.1416 over 1800 runs (results/pilot_log.txt). Bayes-majority predictor is never worse.
* **P3 (feedback-channel rate; TARGET).** With a binary verifier reward each query reveals <= 1 bit, and when the agent answers a ~ q the expected
  information of querying x is sum_a q(a) H_b(q(a)) -- *identifiability is exploration-conditioned*: the learner's own policy determines what it can learn.
  Target: Fano-type lower bound on queries n >= (H(Z_target | D) - delta) / 1 bit. Not yet proved.
* **P4 (selection; mostly known).** Noiseless label channel: greedy vote-entropy = generalized binary search, O(ln(1/pi_min)+1)-approximate (Dasgupta 2004; adaptive submodularity, Golovin & Krause 2011).
  Open/novel: approximation guarantee for the binary-reward, policy-conditioned channel (P3).
* **P5 (RL vs SFT selection among equivalent hypotheses; OPEN).** When D cannot separate the class, which member does each optimiser select? Pilot: with a linear softmax learner, RL = SFT; both follow the feature bias (see README).
  A real test requires LLM runs.
