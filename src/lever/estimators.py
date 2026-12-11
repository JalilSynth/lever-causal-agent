"""Treatment-effect estimators (meta-learners) written from scratch.

They share one tiny interface: ``fit(X, t, y)`` then ``effect(X) -> CATE``.
Implementing them directly (instead of only calling a library) keeps the
mechanics visible; :mod:`lever.causal_libs` wraps EconML/DoWhy when installed.

References: Kunzel et al. 2019 (S/T/X-learners), Kennedy 2023 (DR-learner).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import KFold

BaseKind = Literal["hgb", "lgbm"]


def make_regressor(kind: BaseKind = "hgb", seed: int = 0):
    if kind == "lgbm":
        from lightgbm import LGBMRegressor

        return LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=31,
                             min_child_samples=40, random_state=seed, verbose=-1)
    return HistGradientBoostingRegressor(max_iter=150, learning_rate=0.08,
                                         min_samples_leaf=60, random_state=seed)


def make_classifier(kind: BaseKind = "hgb", seed: int = 0):
    if kind == "lgbm":
        from lightgbm import LGBMClassifier

        return LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31,
                              min_child_samples=40, random_state=seed, verbose=-1)
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08,
                                          min_samples_leaf=40, random_state=seed)


def _as2d(X) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    return X.reshape(-1, 1) if X.ndim == 1 else X


def propensity_scores(X, t, kind: BaseKind = "hgb", seed: int = 0, n_folds: int = 5,
                      clip: float = 0.01) -> np.ndarray:
    """Cross-fitted propensity scores P(T=1 | X)."""
    X, t = _as2d(X), np.asarray(t).astype(int)
    if X.shape[1] == 0:
        return np.full(len(t), np.clip(t.mean(), clip, 1 - clip))
    e = np.zeros(len(t))
    for tr, te in KFold(n_folds, shuffle=True, random_state=seed).split(X):
        m = make_classifier(kind, seed).fit(X[tr], t[tr])
        e[te] = m.predict_proba(X[te])[:, 1]
    return np.clip(e, clip, 1 - clip)


@dataclass
class DifferenceInMeans:
    """Naive baseline: E[Y|T=1] - E[Y|T=0]. Biased under confounding."""

    ate_: float = 0.0
    name: str = "diff_in_means"

    def fit(self, X, t, y):
        t, y = np.asarray(t), np.asarray(y, dtype=float)
        self.ate_ = float(y[t == 1].mean() - y[t == 0].mean())
        return self

    def effect(self, X):
        return np.full(len(_as2d(X)), self.ate_)


@dataclass
class SLearner:
    base: BaseKind = "hgb"
    seed: int = 0
    name: str = "s_learner"

    def fit(self, X, t, y):
        X, t = _as2d(X), np.asarray(t, dtype=float)
        self.m_ = make_regressor(self.base, self.seed).fit(np.column_stack([X, t]), y)
        return self

    def effect(self, X):
        X = _as2d(X)
        one, zero = np.ones(len(X)), np.zeros(len(X))
        return (self.m_.predict(np.column_stack([X, one]))
                - self.m_.predict(np.column_stack([X, zero])))


@dataclass
class TLearner:
    base: BaseKind = "hgb"
    seed: int = 0
    name: str = "t_learner"

    def fit(self, X, t, y):
        X, t, y = _as2d(X), np.asarray(t).astype(int), np.asarray(y, dtype=float)
        self.m1_ = make_regressor(self.base, self.seed).fit(X[t == 1], y[t == 1])
        self.m0_ = make_regressor(self.base, self.seed).fit(X[t == 0], y[t == 0])
        return self

    def effect(self, X):
        X = _as2d(X)
        return self.m1_.predict(X) - self.m0_.predict(X)


@dataclass
class XLearner:
    base: BaseKind = "hgb"
    seed: int = 0
    name: str = "x_learner"

    def fit(self, X, t, y):
        X, t, y = _as2d(X), np.asarray(t).astype(int), np.asarray(y, dtype=float)
        m1 = make_regressor(self.base, self.seed).fit(X[t == 1], y[t == 1])
        m0 = make_regressor(self.base, self.seed).fit(X[t == 0], y[t == 0])
        d1 = y[t == 1] - m0.predict(X[t == 1])
        d0 = m1.predict(X[t == 0]) - y[t == 0]
        self.g1_ = make_regressor(self.base, self.seed).fit(X[t == 1], d1)
        self.g0_ = make_regressor(self.base, self.seed).fit(X[t == 0], d0)
        self.e_model_ = make_classifier(self.base, self.seed).fit(X, t)
        return self

    def effect(self, X):
        X = _as2d(X)
        e = np.clip(self.e_model_.predict_proba(X)[:, 1], 0.01, 0.99)
        return e * self.g0_.predict(X) + (1 - e) * self.g1_.predict(X)


@dataclass
class DRLearner:
    """Doubly-robust learner with cross-fitting (AIPW pseudo-outcomes)."""

    base: BaseKind = "hgb"
    seed: int = 0
    n_folds: int = 5
    name: str = "dr_learner"
    pseudo_: np.ndarray = field(default=None, repr=False)

    def fit(self, X, t, y):
        X, t, y = _as2d(X), np.asarray(t).astype(int), np.asarray(y, dtype=float)
        n = len(y)
        mu0, mu1, e = np.zeros(n), np.zeros(n), np.zeros(n)
        for tr, te in KFold(self.n_folds, shuffle=True, random_state=self.seed).split(X):
            Xt, tt, yt = X[tr], t[tr], y[tr]
            mu1[te] = make_regressor(self.base, self.seed).fit(Xt[tt == 1], yt[tt == 1]).predict(X[te])
            mu0[te] = make_regressor(self.base, self.seed).fit(Xt[tt == 0], yt[tt == 0]).predict(X[te])
            e[te] = make_classifier(self.base, self.seed).fit(Xt, tt).predict_proba(X[te])[:, 1]
        e = np.clip(e, 0.01, 0.99)
        self.pseudo_ = (mu1 - mu0 + t * (y - mu1) / e - (1 - t) * (y - mu0) / (1 - e))
        self.ate_ = float(self.pseudo_.mean())
        self.ate_se_ = float(self.pseudo_.std(ddof=1) / np.sqrt(n))
        # The pseudo-outcome is very noisy: a heavily regularised final stage avoids
        # fitting that noise (shallow trees, large leaves).
        self.final_ = HistGradientBoostingRegressor(
            max_iter=150, learning_rate=0.05, max_depth=3, min_samples_leaf=200,
            l2_regularization=1.0, random_state=self.seed).fit(X, self.pseudo_)
        return self

    def effect(self, X):
        return self.final_.predict(_as2d(X))


ESTIMATORS: dict[str, Callable[..., object]] = {
    "diff_in_means": DifferenceInMeans,
    "s_learner": SLearner,
    "t_learner": TLearner,
    "x_learner": XLearner,
    "dr_learner": DRLearner,
}


def get_estimator(name: str, **kw):
    if name not in ESTIMATORS:
        raise ValueError(f"unknown estimator {name!r}; choose from {sorted(ESTIMATORS)}")
    if name == "diff_in_means":
        return DifferenceInMeans()
    return ESTIMATORS[name](**kw)


def aipw_ate(X, t, y, base: BaseKind = "hgb", seed: int = 0) -> tuple[float, float]:
    """ATE and standard error from the doubly-robust (AIPW) estimator."""
    m = DRLearner(base=base, seed=seed).fit(X, t, y)
    return m.ate_, m.ate_se_



def dr_pseudo_outcomes(X, t, y, base: BaseKind = "hgb", seed: int = 0) -> np.ndarray:
    """Cross-fitted AIPW pseudo-outcomes; their mean is the ATE, E[pseudo|X] is the CATE."""
    return DRLearner(base=base, seed=seed).fit(X, t, y).pseudo_


def select_cate_model(X, t, y, candidates=("s_learner", "x_learner", "dr_learner"),
                      base: BaseKind = "hgb", seed: int = 0, val_frac: float = 0.3):
    """Pick a CATE model without ground truth, using the DR-loss on a validation split.

    For each candidate fitted on the train split, score
    ``mean((pseudo_val - tau_hat_val)^2)`` where ``pseudo_val`` are doubly-robust
    pseudo-outcomes computed on the validation split. In expectation this equals
    PEHE^2 plus a constant, so the ranking matches the true one (Saito & Yasui 2020).
    Returns (best_name, scores) and the winner refitted on all rows.
    """
    X, t, y = _as2d(X), np.asarray(t).astype(int), np.asarray(y, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    n_val = int(val_frac * len(y))
    va, tr = idx[:n_val], idx[n_val:]
    pseudo_val = dr_pseudo_outcomes(X[va], t[va], y[va], base, seed)
    scores = {}
    for name in candidates:
        m = get_estimator(name, base=base, seed=seed).fit(X[tr], t[tr], y[tr])
        scores[name] = float(np.mean((pseudo_val - m.effect(X[va])) ** 2))
    best = min(scores, key=scores.get)
    model = get_estimator(best, base=base, seed=seed).fit(X, t, y)
    return best, scores, model
