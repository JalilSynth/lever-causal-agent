"""Refutation tests, in the spirit of DoWhy, implemented over any Lever estimator.

A refuter re-runs the estimate under a perturbation where we know what *should*
happen. If the estimate does not behave, the analysis is suspect.

- placebo_treatment: shuffle the treatment -> effect should collapse to ~0.
- random_common_cause: add a random covariate -> effect should not move.
- data_subset: re-estimate on random 80% subsets -> effect should be stable.
- negative_control_outcome: predict a pre-treatment covariate as if it were the
  outcome -> effect should be ~0 (the treatment cannot change the past).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from lever.estimators import aipw_ate


@dataclass
class RefutationResult:
    name: str
    original: float
    new: float
    passed: bool
    detail: str

    def to_dict(self) -> dict:
        return asdict(self)


def _ate(X, t, y, seed):
    return aipw_ate(X, t, y, seed=seed)


def placebo_treatment(X, t, y, original: float, seed: int = 0, tol_se: float = 2.5):
    rng = np.random.default_rng(seed)
    t_p = rng.permutation(np.asarray(t))
    new, se = _ate(X, t_p, y, seed)
    passed = abs(new) <= tol_se * se + 1e-9
    return RefutationResult("placebo_treatment", original, new, bool(passed),
                            f"placebo ATE {new:+.4f} (se {se:.4f}); should be ~0")


def random_common_cause(X, t, y, original: float, seed: int = 0, rel_tol: float = 0.1):
    rng = np.random.default_rng(seed)
    X2 = np.column_stack([np.asarray(X, float), rng.normal(size=len(t))])
    new, _ = _ate(X2, t, y, seed)
    denom = max(abs(original), 1e-6)
    passed = abs(new - original) / denom <= rel_tol
    return RefutationResult("random_common_cause", original, new, bool(passed),
                            f"ATE moved {100 * (new - original) / denom:+.1f}% after adding noise")


def data_subset(X, t, y, original: float, seed: int = 0, n_rep: int = 3, frac: float = 0.8,
                rel_tol: float = 0.25):
    rng = np.random.default_rng(seed)
    X, t, y = np.asarray(X, float), np.asarray(t), np.asarray(y, float)
    vals = []
    for r in range(n_rep):
        idx = rng.choice(len(t), int(frac * len(t)), replace=False)
        vals.append(_ate(X[idx], t[idx], y[idx], seed + r)[0])
    new = float(np.mean(vals))
    spread = float(np.std(vals))
    denom = max(abs(original), 1e-6)
    passed = abs(new - original) / denom <= rel_tol
    return RefutationResult("data_subset", original, new, bool(passed),
                            f"mean subset ATE {new:+.4f}, spread {spread:.4f}")


def negative_control_outcome(X, t, nc_outcome, seed: int = 0, tol_se: float = 2.5):
    new, se = _ate(X, t, nc_outcome, seed)
    passed = abs(new) <= tol_se * se + 1e-9
    return RefutationResult("negative_control_outcome", 0.0, new, bool(passed),
                            f"effect on a pre-treatment variable {new:+.4f} (se {se:.4f})")


def run_all(X, t, y, original: float, seed: int = 0) -> list[RefutationResult]:
    return [
        placebo_treatment(X, t, y, original, seed),
        random_common_cause(X, t, y, original, seed),
        data_subset(X, t, y, original, seed),
    ]
