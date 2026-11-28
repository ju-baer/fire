"""Intervention-selection rules (pool = all 256 instances) and feedback channels."""
import numpy as np
from .env import PRED, N_INST
from .ident import predictive


def _argmax_rand(score, rng):
    best = np.flatnonzero(score >= score.max() - 1e-12)
    return int(rng.choice(best))


def hb(p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def sel_random(w, rng, **_):
    return int(rng.integers(N_INST))


def sel_vote_entropy(w, rng, **_):
    """Label-channel EIG (= query-by-committee vote entropy for noiseless labels)."""
    q = predictive(w)
    return _argmax_rand(-(q * np.log2(np.clip(q, 1e-12, 1))).sum(1), rng)


def sel_eig_binary(w, rng, **_):
    """EIG of a binary verifier reward when the agent answers a ~ posterior predictive:
    E_a[H_b(q(a))] = sum_a q(a) H_b(q(a))."""
    q = predictive(w)
    return _argmax_rand((q * hb(q)).sum(1), rng)


def sel_oracle(w, rng, truth=None, channel="label", **_):
    """Omniscient greedy: maximises expected posterior mass eliminated given the TRUE label."""
    q = predictive(w)
    y = PRED[truth]
    qy = q[np.arange(N_INST), y]
    if channel == "label":
        elim = 1 - qy
    else:
        elim = qy * (1 - qy) + (np.sum(q ** 2, axis=1) - qy ** 2)
    return _argmax_rand(elim, rng)


def sel_learner_uncertainty(w, rng, probs=None, **_):
    """Predictive entropy of an external (non-Bayesian) learner; hypothesis-agnostic."""
    return _argmax_rand(-(probs * np.log2(np.clip(probs, 1e-12, 1))).sum(1), rng)


METHODS = {"random": sel_random, "vote_entropy": sel_vote_entropy, "eig_binary": sel_eig_binary,
           "oracle": sel_oracle, "learner_unc": sel_learner_uncertainty}


def observe(w, x, truth, channel, rng):
    """Query instance x. label: learner sees the true action. binary: the agent answers
    a ~ posterior predictive (Thompson) and sees only r = 1[a == f*(x)]  (RLVR feedback)."""
    y = PRED[truth, x]
    if channel == "label":
        return w * (PRED[:, x] == y), (x, y)
    q = predictive(w)[x]
    a = int(rng.choice(len(q), p=q / q.sum()))
    if a == y:
        return w * (PRED[:, x] == a), (x, y)
    return w * (PRED[:, x] != a), None      # negative reward: eliminates only answer a
