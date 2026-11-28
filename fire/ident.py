"""Feedback equivalence, identifiability gap, posterior utilities."""
import numpy as np
from .env import PRED, N_INST, A, P_TEST, p_train, prior


def feedback_equivalent(h1: int, h2: int, rho: float) -> bool:
    """Population-level equivalence: identical labels on the whole training support."""
    supp = p_train(rho) > 0
    return bool(np.all(PRED[h1, supp] == PRED[h2, supp]))


def d_test(h1: int, h2: int) -> float:
    return float(np.sum(P_TEST * (PRED[h1] != PRED[h2])))


def posterior_after(xs, ys, kappa=1.0):
    """Exact noiseless posterior over H after label feedback on instances xs."""
    w = prior(kappa).copy()
    for x, y in zip(xs, ys):
        w = w * (PRED[:, x] == y)
    return w


def predictive(w):
    """q[x, a] = posterior-predictive probability that action a is correct on instance x."""
    w = w / w.sum()
    return np.stack([w @ (PRED == a) for a in range(A)], axis=1)


def pair_gap(w):
    """Label-free identifiability gap: E_{h,h'~post} d_test(h,h') = 1 - mean_x sum_a q^2.
    Computable without knowing the truth."""
    q = predictive(w)
    return float(1.0 - np.sum(P_TEST * np.sum(q ** 2, axis=1)))


def gibbs_error(w, truth):
    """Expected semantic error of a posterior-sampling learner when the truth is `truth`."""
    d = np.mean(PRED != PRED[truth], axis=1)
    return float(w @ d / w.sum())


def map_accuracy(w, truth):
    """Semantic accuracy of the Bayes-optimal (posterior-majority) predictor."""
    return float(np.mean(predictive(w).argmax(1) == PRED[truth]))
