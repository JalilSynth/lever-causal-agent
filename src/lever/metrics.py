"""Uplift and treatment-effect metrics.

Two families:

- *Ground-truth* metrics (need the true CATE, so only on synthetic data):
  PEHE, ATE error, policy regret.
- *Observable* metrics (work on real A/B data such as Criteo or Hillstrom):
  Qini curve, Qini coefficient, uplift-at-k.
"""

from __future__ import annotations

import numpy as np


def pehe(tau_hat, tau_true) -> float:
    """Precision in Estimation of Heterogeneous Effects (root mean squared CATE error)."""
    tau_hat, tau_true = np.asarray(tau_hat, float), np.asarray(tau_true, float)
    return float(np.sqrt(np.mean((tau_hat - tau_true) ** 2)))


def ate_error(ate_hat: float, tau_true) -> float:
    return float(abs(ate_hat - np.mean(tau_true)))


def qini_curve(y, t, score, n_bins: int = 100) -> tuple[np.ndarray, np.ndarray]:
    """Qini curve: incremental outcomes when targeting the top fraction by ``score``.

    Returns (fractions, qini) where qini[k] = Y_t(k) - Y_c(k) * N_t(k) / N_c(k).
    """
    y, t, score = np.asarray(y, float), np.asarray(t).astype(int), np.asarray(score, float)
    order = np.argsort(-score, kind="stable")
    y, t = y[order], t[order]
    cy_t = np.cumsum(y * t)
    cy_c = np.cumsum(y * (1 - t))
    n_t = np.cumsum(t)
    n_c = np.cumsum(1 - t)
    with np.errstate(divide="ignore", invalid="ignore"):
        q = cy_t - np.where(n_c > 0, cy_c * n_t / n_c, 0.0)
    idx = np.unique(np.linspace(0, len(y) - 1, n_bins).astype(int))
    frac = np.concatenate([[0.0], (idx + 1) / len(y)])
    return frac, np.concatenate([[0.0], q[idx]])


def qini_coefficient(y, t, score, n_bins: int = 100) -> float:
    """Area between the model's Qini curve and the random-targeting line, normalised by N."""
    frac, q = qini_curve(y, t, score, n_bins)
    random_line = frac * q[-1]
    area = np.trapezoid(q - random_line, frac)
    return float(area / len(np.asarray(y)) * 100)  # scaled for readability


def uplift_at_k(y, t, score, k: float = 0.3) -> float:
    """Observed uplift (treated mean - control mean) within the top-k fraction by score."""
    y, t, score = np.asarray(y, float), np.asarray(t).astype(int), np.asarray(score, float)
    top = np.argsort(-score)[: max(1, int(len(y) * k))]
    yt, tt = y[top], t[top]
    if tt.sum() == 0 or (1 - tt).sum() == 0:
        return float("nan")
    return float(yt[tt == 1].mean() - yt[tt == 0].mean())


def policy_value(tau_true, treat_mask, value_per_unit: float = 1.0,
                 cost_per_treatment: float = 0.0) -> float:
    """True expected profit of a targeting policy, using ground-truth effects."""
    tau_true = np.asarray(tau_true, float)
    m = np.asarray(treat_mask, bool)
    return float(np.sum(tau_true[m] * value_per_unit - cost_per_treatment))


def policy_regret(tau_hat, tau_true, value_per_unit: float = 1.0,
                  cost_per_treatment: float = 0.0) -> dict[str, float]:
    """Compare 'treat if predicted profit > 0' against the oracle policy."""
    tau_hat, tau_true = np.asarray(tau_hat, float), np.asarray(tau_true, float)
    ours = tau_hat * value_per_unit > cost_per_treatment
    oracle = tau_true * value_per_unit > cost_per_treatment
    v_ours = policy_value(tau_true, ours, value_per_unit, cost_per_treatment)
    v_oracle = policy_value(tau_true, oracle, value_per_unit, cost_per_treatment)
    v_all = policy_value(tau_true, np.ones_like(ours), value_per_unit, cost_per_treatment)
    return {
        "value_policy": v_ours,
        "value_oracle": v_oracle,
        "value_treat_all": v_all,
        "regret": v_oracle - v_ours,
        "pct_of_oracle": float(v_ours / v_oracle) if v_oracle > 0 else float("nan"),
        "share_treated": float(ours.mean()),
    }
