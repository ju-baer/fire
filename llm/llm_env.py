"""Text rendering of the toy environment + task/training-set construction (CPU only, no torch).
The hidden rule is never shown to the model: it must be learned from feedback."""
import re
import numpy as np
from fire.env import sample_task, sample_train, X_ATTR, PRED, p_train

VOC = [["red", "blue", "green", "yellow"], ["circle", "square", "triangle", "star"],
       ["small", "medium", "large", "huge"], ["smooth", "rough", "striped", "dotted"]]
ACT = ["north", "south", "east", "west"]


def describe(x: int) -> str:
    a = X_ATTR[x]
    return (f"A {VOC[2][a[2]]} {VOC[0][a[0]]} {VOC[1][a[1]]} with a {VOC[3][a[3]]} surface moves. "
            f"Which direction does it move? Answer with exactly one word: north, south, east or west.")


def parse_action(text: str) -> int:
    m = re.findall(r"[a-z]+", text.lower())
    return ACT.index(m[0]) if m and m[0] in ACT else -1


def build_task(task_seed: int, rho: float, n_train: int = 64, pool: int = 64) -> dict:
    """Everything the GPU job needs about a task, as plain lists (JSON-serialisable)."""
    rng = np.random.default_rng([task_seed, int(rho * 1000)])
    t = sample_task(rng, rho)
    return dict(task_seed=task_seed, rho=rho, truth=t.labels.tolist(), rival=PRED[t.rival].tolist(),
                truth_idx=int(t.truth), rival_idx=int(t.rival),
                base_x=sorted(set(int(x) for x in sample_train(t, n_train, rng))),
                iid_pool=[int(x) for x in sample_train(t, pool, rng)],
                cf_pool=[int(x) for x in rng.integers(256, size=pool)])


def eig_interventions(task: dict, base_x, n: int, seed: int = 0):
    """Bayes-selected counterfactuals (label channel) using the toy hypothesis class.
    NOTE: assumes the hypothesis class is known; this is an upper-bound-style baseline for LLMs."""
    from fire.ident import posterior_after
    from fire.select import sel_vote_entropy, observe
    truth = task["truth_idx"]; labels = np.array(task["truth"])
    w = posterior_after(list(base_x), labels[list(base_x)])
    rg, out = np.random.default_rng(seed), []
    for _ in range(n):
        x = sel_vote_entropy(w, rg); w, _ = observe(w, x, truth, "label", rg); out.append(int(x))
    return out


def training_sets(task: dict, n_extra: int = 16) -> dict:
    """Equal-feedback-count conditions (each adds exactly n_extra prompts)."""
    base = list(task["base_x"])
    return {"none": base,
            "iid": base + task["iid_pool"][:n_extra],
            "random_cf": base + task["cf_pool"][:n_extra],
            "eig": base + eig_interventions(task, base, n_extra, task["task_seed"])}
