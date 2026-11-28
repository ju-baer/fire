"""Controlled rule-induction environment with a tunable identifiability gap.

Instances: 4 attributes (color, shape, size, texture), 4 values each -> 256 instances.
Hypothesis class H: single-attribute rules f(x) = m[x_a], a in {0..3}, m: values -> 4 actions
  (4 attributes x 256 maps = 1024 rules).
Truth: attribute 0 (color) with map m. Training distribution correlates shape with color:
  with prob rho shape = pi(color) (pi = cyclic shift), else uniform. The rival
  (attribute 1, m o pi^-1) is feedback-equivalent to the truth when rho = 1.
Test distribution: all attributes independent (uniform over 256 instances).
"""
from dataclasses import dataclass
import itertools
import numpy as np

K = V = A = 4
N_INST = V ** K
X_ATTR = np.array([[(x // V ** k) % V for k in range(K)] for x in range(N_INST)])
MAPS = np.array(list(itertools.product(range(A), repeat=V)))          # (256, 4)
N_MAPS = len(MAPS)
HYP_ATTR = np.repeat(np.arange(K), N_MAPS)                            # (1024,)
HYP_MAP = np.tile(MAPS, (K, 1))                                       # (1024, 4)
N_HYP = K * N_MAPS
PRED = HYP_MAP[np.arange(N_HYP)[:, None], X_ATTR[:, HYP_ATTR].T]      # (1024, 256)
PI = lambda c: (c + 1) % V


def hyp_index(attr: int, m) -> int:
    code = 0
    for v in m:
        code = code * A + int(v)
    return attr * N_MAPS + code


def p_train(rho: float) -> np.ndarray:
    c, s = X_ATTR[:, 0], X_ATTR[:, 1]
    return (1.0 / V) * (rho * (s == PI(c)) + (1 - rho) / V) / V ** 2


P_TEST = np.full(N_INST, 1.0 / N_INST)


def prior(kappa: float = 1.0) -> np.ndarray:
    """Prior over H. kappa > 1 boosts attribute-1 (shortcut) hypotheses: an inductive bias."""
    w = np.ones(N_HYP)
    w[HYP_ATTR == 1] *= kappa
    return w / w.sum()


@dataclass
class Task:
    m: np.ndarray
    truth: int
    rival: int
    rho: float

    @property
    def labels(self):          # ground-truth action for each of the 256 instances
        return PRED[self.truth]


def sample_task(rng: np.random.Generator, rho: float) -> Task:
    while True:
        m = MAPS[rng.integers(N_MAPS)]
        m_riv = np.array([m[(s - 1) % V] for s in range(V)])           # m o pi^-1
        t, r = hyp_index(0, m), hyp_index(1, m_riv)
        if np.mean(PRED[t] != PRED[r]) >= 0.5 and len(set(m)) >= 3:    # rival must matter
            return Task(m, t, r, rho)


def sample_train(task: Task, n: int, rng: np.random.Generator) -> np.ndarray:
    return rng.choice(N_INST, size=n, p=p_train(task.rho))
