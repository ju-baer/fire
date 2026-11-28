# FIRE — Feedback Identifiability and Reliable Exploration

Working title: **When Does an Environment Teach? Identifiability, Feedback Channels, and Counterfactual Interventions for RL-Trained Language Agents**

Everything under `fire/` and `experiments/` runs on CPU with numpy + scipy (`./run_all.sh`, ~10 min, 1 core).
Full log of the pilot: `results/pilot_log.txt`. `llm/` is an UNTESTED template for the GPU stage.

## 1. What changed from the original proposal (and why)

| Original | Problem | Strengthened version |
|---|---|---|
| Gap = sup over equivalent rules | Vacuous: a memoriser is always equivalent to the truth | **Posterior-weighted, label-free gap** `Δ̂(D)=E_{h,h'~post} d_test(h,h')` (needs no ground truth, so it can be measured on a real environment) |
| Identifiability as a property of the environment | Ignores that the agent chooses what it sees | **Exploration/channel-conditioned identifiability**: with a binary verifier reward, information of a query is `Σ_a q(a)·H_b(q(a))` for the agent's own answer distribution q |
| "Larger models won't fix ambiguity" (H5) | Ambiguity is resolved by *inductive bias*, not capacity | H5 becomes: **which equivalent hypothesis wins is set by feature bias/prior; more on-distribution data cannot change it** |
| Intervention selection as a headline method | Greedy EIG/binary search is classical (Dasgupta 2004; Golovin & Krause 2011) | Claim only the new piece: **channel-matched selection for RLVR-style binary feedback**, plus the hidden-regime (long-tail) setting where selection matters |
| Missing related work | Found two close papers not in the draft: Countdown-Code (Khalifa et al.) and verifier fuzzing (arXiv 2606.01066). Helff et al. (arXiv 2604.15149) confirmed: it introduces Isomorphic Perturbation Testing and shows extensional verification induces shortcuts | Position as: they *detect/diagnose* shortcuts; we *predict* when they are unavoidable and *choose* the cheapest fix |

## 2. Pilot results (toy environment, exact Bayesian + small softmax learners)

Environment: 256 objects (4 attributes), 1024 candidate single-attribute rules. Training correlates colour and shape (ρ); the test set decouples them. At ρ=1 the true rule and a rival "shape rule" are exactly feedback-equivalent yet disagree on ~65% of test objects (Gate 2 ✔).

* **H1 supported.** At ρ=1, N≥32: SFT and RL both reach 100% verifier accuracy with ~32% semantic error.
* **H2 supported in the toy.** Label-free gap vs OOD error: Spearman 0.87 [0.86, 0.88] (1800 runs). Leave-one-environment-out R²: gap 0.76, (log N, ρ) −0.27. Calibration: mean Bayes error = mean gap = 0.1416 (this is a theorem, P2, so it checks the code, not the world). *Caveat:* the gap is computable here because H is enumerable; for LLMs it must be estimated (committees/ensembles) — that is the key open step.
* **More on-distribution feedback does nothing when non-identifiable:** +8 iid samples: Δ semantic acc ≈ +0.001; +8 counterfactual samples: ≈ +0.30 (all p_holm<0.001).
* **H3 NOT supported.** RL and SFT are indistinguishable (Δ=+0.001, ns) and both follow the feature bias (shortcut rate 1.00 when the shortcut feature is 3× easier). Treat RL-amplification as unproven until LLM runs.
* **H4 — mixed, report honestly.**
  * Easy regime (one decoupled query resolves it): targeted beats random by only ~0.6 queries (significant, practically small); EIG ≈ random counterfactual for gradient learners (Δ +0.003…+0.016, ns).
  * **Hidden-regime (exception cell absent from training):** budget to ≤2% error — random 17.4 vs vote-entropy 4.1 (label); 25.4 vs 6.2 (binary reward). Channel-matched EIG beats label-based vote entropy under binary reward: AUC-error −0.0103 [0.0079, 0.0128]. Extra iid data: no improvement at all.
  * Greedy "oracle" is not optimal in AUC (eig_binary beats it under binary reward) — do not call it an upper bound; use exhaustive search on small instances.
* **H5-lite supported:** with a 3× shortcut-feature bias, even 8 counterfactuals only reach ~0.70 semantic accuracy (0.98 without bias).

## 3. Limits of the pilot (read before believing it)

Toy world, enumerable H, noiseless feedback, base data given as labels, one CPU, no LLM. The gap-predicts-error result is partly by construction (P2); the real test is whether an *estimated* gap predicts LLM generalization on held-out environment families. Seeds/rules, not instances, are the independent units; CIs are bootstrap over rules, Holm-corrected within blocks.

## 4. Gates for the remaining budget (≤ $100, hard cap)

1. **Gate A (≈$5):** run `llm/make_dataset.py` + `llm/grpo_train.py` with Qwen2.5-0.5B-Instruct, ρ=1, conditions `none / iid / cf`, 3 seeds. Proceed only if iid ≈ none and cf ≫ none (replicates the toy). If the LLM resolves the ambiguity on its own, the model prior is doing the work — study *that* instead.
2. **Gate B (≈$20):** estimate Δ̂ for LLMs (committee of 5–8 LoRA-SFT models; disagreement on decoupled prompts) and test LOEO prediction over ρ∈{0.5…1}, two model sizes.
3. **Gate C (≈$45):** SFT vs GRPO matched on samples/tokens (the real H3 test); channel-matched vs label-based selection for binary reward; long-tail regime.
4. **Hold back $30** for replication on a held-out family (state transitions) and a second model family.
Power analysis must use the LLM pilot variance; the toy variances above are not transferable.

## 5. Target claims for the paper (ordered by current evidence)
1. Verifier accuracy is uninformative about semantic learning when feedback is non-identifiable; sample count is the wrong scaling axis (strong in toy).
2. A label-free posterior-disagreement gap predicts held-out OOD error (strong in toy; **must be shown for LLMs**).
3. Under binary rewards, selection must be conditioned on the agent's own answer distribution (moderate; small effect sizes in label channel, larger in binary).
4. RL amplifies shortcuts (unsupported — keep as a hypothesis, may become a negative result).
Theory targets and status: `theory/propositions.md`.

## 6. Running the LLM stage from VS Code on Modal GPUs
Files: `fire_experiments.ipynb` (run in VS Code, local kernel), `modal_app.py` (GPU functions), `llm/llm_env.py` (text task + conditions), `requirements-local.txt`.
1. `python -m venv .venv && source .venv/bin/activate && pip install -r requirements-local.txt`; select `.venv` as the notebook kernel.
2. `modal token new`.
3. Open `fire_experiments.ipynb`, set `GPU_RATE_USD_PER_HR` (from Modal's pricing page) and `BUDGET_USD`, then run top to bottom: smoke test → Gate A → B → C.
Design notes: jobs are resumable (results cached in `results/llm/*.json`, skipped on re-run); a budget guard stops launching new chunks once the estimated spend exceeds `BUDGET_USD`; functions live in a module so Modal does not need to serialise them (your local Python need not match the container's). `modal_app.py` is **untested against live Modal/TRL** — treat the smoke test as the debugging step, and pin package versions in `modal_app.py` once it works.
