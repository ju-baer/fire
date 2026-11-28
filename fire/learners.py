"""Small softmax learners standing in for neural policies: SFT (cross-entropy) vs RL (REINFORCE)."""
import numpy as np
from .env import X_ATTR, N_INST, K, V, A, PRED, P_TEST


def phi(scale):
    """One-hot attribute features; scale[k] multiplies attribute k (feature 'easiness')."""
    F = np.zeros((N_INST, K * V))
    for k in range(K):
        F[np.arange(N_INST), k * V + X_ATTR[:, k]] = scale[k]
    return F


def _softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def train(xs, ys, mode, rng, scale=(1, 1, 1, 1), steps=1500, lr=0.5, bs=32, W0=None,
          eval_at=None, truth=None, rival=None):
    """xs: instance ids, ys: labels (SFT) or used only by the verifier (RL).
    Same data, steps, batch size and number of sampled outputs for both modes."""
    F = phi(scale)
    W = rng.normal(0, 0.01, (K * V, A)) if W0 is None else W0.copy()
    xs, ys = np.asarray(xs), np.asarray(ys)
    curve = []
    for t in range(1, steps + 1):
        i = rng.integers(len(xs), size=bs)
        Fb, yb = F[xs[i]], ys[i]
        p = _softmax(Fb @ W)
        if mode == "sft":
            g = (p - np.eye(A)[yb])
        else:  # reinforce, binary verifier reward, batch-mean baseline
            u = rng.random(bs)[:, None]
            a = (np.cumsum(p, 1) < u).sum(1).clip(0, A - 1)
            r = (a == yb).astype(float)
            g = -(r - r.mean())[:, None] * (np.eye(A)[a] - p)
        W -= lr * (Fb.T @ g) / bs
        if eval_at is not None and t in eval_at:
            curve.append((t, *evaluate(W, F, xs, ys, truth, rival)))
    return (W, curve) if eval_at is not None else W


def predict_probs(W, scale):
    return _softmax(phi(scale) @ W)


def evaluate(W, F, xs, ys, truth, rival=None):
    pred = (F @ W).argmax(1)
    ver = float(np.mean(pred[xs] == ys))
    sem = float(np.sum(P_TEST * (pred == PRED[truth])))
    out = [ver, sem]
    if rival is not None:
        dis = PRED[truth] != PRED[rival]
        out.append(float(np.mean(pred[dis] == PRED[rival][dis])))   # shortcut rate
    return tuple(out)
