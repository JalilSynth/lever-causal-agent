"""Synthetic uplift scenarios with known ground truth.

Every scenario is a small "business case": a marketing team ran (or logged) a
treatment, and we know, by construction, the true individual treatment effect
of every customer. That lets us score estimators *and* agents with real numbers
(PEHE, ATE error, policy regret) instead of eyeballing plots.

Scenarios can carry traps that a careless analyst falls into:

- ``confounding``: treatment assignment depends on pre-treatment covariates.
- ``mediator``: a post-treatment variable on the causal path (adjusting for it
  hides part of the effect).
- ``collider``: a variable caused by both treatment and outcome (adjusting for
  it opens a spurious path).
- ``instrument``: affects treatment only (harmless to omit, inflates variance
  if used as a control).
- ``hidden_confounder``: a confounder that is NOT in the data (the agent should
  flag sensitivity instead of claiming certainty).

The column descriptions are written in plain English, the way a real data
dictionary would be, so an LLM agent has to *read* them to pick an adjustment
set. A structured ``roles`` dict holds the answer key for grading.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd

Heterogeneity = Literal["constant", "linear", "nonlinear", "segment"]
OutcomeType = Literal["continuous", "binary"]
Wording = Literal["plain", "hard"]
Trap = Literal["mediator", "collider", "instrument", "hidden_confounder"]

ALL_TRAPS: tuple[Trap, ...] = ("mediator", "collider", "instrument", "hidden_confounder")


@dataclass
class ScenarioConfig:
    n: int = 20_000
    n_confounders: int = 4
    n_modifiers: int = 2
    n_noise: int = 2
    confounding: float = 1.0
    """Strength of covariate -> treatment dependence (0 = randomized trial)."""
    heterogeneity: Heterogeneity = "nonlinear"
    outcome: OutcomeType = "continuous"
    base_effect: float = 0.5
    traps: tuple[Trap, ...] = ()
    wording: Wording = "plain"
    """``plain`` dictionaries say "after the offer" outright; ``hard`` ones describe timing
    indirectly and rename the trap columns, so keyword rules stop working."""
    noise_sd: float = 1.0
    seed: int = 0


@dataclass
class SyntheticDataset:
    df: pd.DataFrame
    treatment: str
    outcome: str
    true_cate: np.ndarray
    roles: dict[str, list[str]]
    """Answer key: confounders, modifiers, instruments, mediators, colliders, noise."""
    dictionary: dict[str, str]
    """Plain-English data dictionary, one line per column (what an analyst sees)."""
    question: str
    config: ScenarioConfig
    dag_edges: list[tuple[str, str]] = field(default_factory=list)

    @property
    def true_ate(self) -> float:
        return float(np.mean(self.true_cate))

    @property
    def valid_adjustment(self) -> list[str]:
        """A sufficient, harmless adjustment set (observed confounders + modifiers)."""
        return sorted(self.roles["confounders"] + self.roles["modifiers"])

    @property
    def bad_controls(self) -> list[str]:
        return sorted(self.roles["mediators"] + self.roles["colliders"])


# Business-flavoured names so the dictionary reads like a real table.
_CONF_NAMES = [
    ("tenure_months", "Months since the customer signed up, measured before the campaign."),
    ("past_purchases", "Number of purchases in the 90 days before the campaign."),
    ("avg_basket_usd", "Average basket size in USD over the last year, pre-campaign."),
    ("app_sessions_30d", "App sessions in the 30 days before the campaign started."),
    ("loyalty_score", "Internal loyalty score computed at the start of the quarter."),
    ("email_open_rate", "Historical email open rate, measured before the campaign."),
]
_MOD_NAMES = [
    ("age_years", "Customer age in years at signup."),
    ("is_urban", "1 if the shipping address is in a metro area, else 0."),
    ("price_sensitivity", "Share of past purchases made with a discount, pre-campaign."),
    ("region_code", "Sales region of the customer (numeric code), from the CRM."),
]
_NOISE_NAMES = [
    ("account_id_hash", "Hashed account identifier bucket, assigned at random."),
    ("signup_weekday", "Day of week the customer signed up (0=Mon)."),
    ("device_battery_pct", "Battery level reported by the device on the last login before the campaign."),
]
_MEDIATOR = (
    "visits_after_offer",
    "Store visits in the two weeks after the offer was sent.",
)
_COLLIDER = (
    "support_tickets_after",
    "Support tickets opened after the campaign, mostly about the offer or the order.",
)
_INSTRUMENT = (
    "assigned_rep_load",
    "Workload of the sales rep who decided whether to send the offer; unrelated to the customer.",
)


# Hard wording: timing is only implied (send date, promo window, quarter close) and two
# pre-treatment columns contain the word "after" to punish naive keyword matching.
_HARD_RENAME = {
    _MEDIATOR[0]: "store_visits_14d",
    _COLLIDER[0]: "support_tickets_window",
    _INSTRUMENT[0]: "rep_queue_len",
}
_HARD_WORDING = {
    "store_visits_14d": "Store visits counted over the 14-day window that opens on the send date.",
    "support_tickets_window": "Support tickets logged during the promo window, mostly about orders.",
    "rep_queue_len": "Number of accounts in the queue of the rep who handled the send decision.",
    "tenure_months": "Months elapsed from signup until the last snapshot taken ahead of the launch.",
    "past_purchases": "Orders placed after the customer's first purchase, counted up to the quarter "
                      "close that preceded the launch.",
    "avg_basket_usd": "Mean order value in USD across the trailing twelve months (snapshot date).",
    "app_sessions_30d": "App sessions in the 30 days after the customer's last price change, "
                        "frozen at the snapshot ahead of the launch.",
    "loyalty_score": "Loyalty score from the quarterly CRM refresh preceding the launch.",
    "email_open_rate": "Lifetime e-mail open rate as of the snapshot date.",
    "account_id_hash": "Bucketed account number used to shard the CRM tables.",
    "signup_weekday": "Weekday of signup (0=Mon).",
    "device_battery_pct": "Battery level on the most recent login in the snapshot.",
}


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def _cate(Xm: np.ndarray, kind: Heterogeneity, base: float) -> np.ndarray:
    if kind == "constant":
        return np.full(Xm.shape[0], base)
    if kind == "linear":
        return base + 0.4 * Xm[:, 0] - 0.3 * Xm[:, 1]
    if kind == "segment":
        return np.where(Xm[:, 0] > 0.5, base * 2.5, np.where(Xm[:, 1] < -0.5, -base, base * 0.3))
    # nonlinear
    return base + 0.6 * np.tanh(1.5 * Xm[:, 0]) + 0.3 * np.sin(2 * Xm[:, 1]) * (Xm[:, 0] > 0)


def make_scenario(cfg: ScenarioConfig | None = None, **overrides) -> SyntheticDataset:
    """Generate one scenario. ``overrides`` patch fields of ``cfg``."""
    cfg = cfg or ScenarioConfig()
    for k, v in overrides.items():
        setattr(cfg, k, v)
    rng = np.random.default_rng(cfg.seed)
    n = cfg.n

    k_c = min(cfg.n_confounders, len(_CONF_NAMES))
    k_m = min(cfg.n_modifiers, len(_MOD_NAMES))
    k_z = min(cfg.n_noise, len(_NOISE_NAMES))
    # Shuffle names per seed so agents cannot memorise positions.
    conf = [_CONF_NAMES[i] for i in rng.permutation(len(_CONF_NAMES))[:k_c]]
    mods = [_MOD_NAMES[i] for i in rng.permutation(len(_MOD_NAMES))[:k_m]]
    noise = [_NOISE_NAMES[i] for i in rng.permutation(len(_NOISE_NAMES))[:k_z]]

    Xc = rng.normal(size=(n, k_c))
    Xm = rng.normal(size=(n, max(k_m, 2)))[:, : max(k_m, 2)]
    Xz = rng.normal(size=(n, k_z))
    U = rng.normal(size=n) if "hidden_confounder" in cfg.traps else np.zeros(n)
    Zi = rng.normal(size=n) if "instrument" in cfg.traps else np.zeros(n)

    wc = rng.uniform(0.4, 1.0, size=k_c) * rng.choice([-1, 1], size=k_c)
    logit_t = cfg.confounding * (Xc @ wc) / np.sqrt(max(k_c, 1)) + 0.8 * U + 1.0 * Zi
    e = np.clip(_sigmoid(logit_t), 0.03, 0.97)
    T = rng.binomial(1, e)

    tau = _cate(Xm, cfg.heterogeneity, cfg.base_effect)
    # Same sign as the targeting weights: reps target customers who would buy anyway,
    # so a naive comparison overstates the effect (the classic selection bias).
    wy = rng.uniform(0.5, 1.2, size=k_c) * np.sign(wc)
    mu = (Xc @ wy) / np.sqrt(max(k_c, 1)) + 0.3 * Xm[:, 0] + 0.8 * U

    # Mediator: part of the total effect flows through it.
    has_med = "mediator" in cfg.traps
    alpha, gamma = (0.8, 0.5) if has_med else (0.0, 0.0)
    M = alpha * T + rng.normal(scale=0.5, size=n)
    total_tau = tau + alpha * gamma  # ground truth = total effect

    eps = rng.normal(scale=cfg.noise_sd, size=n)
    if cfg.outcome == "continuous":
        Y = mu + tau * T + gamma * M + eps
        true_cate = total_tau
    else:
        scale = 0.6
        base_logit = -1.0 + scale * mu
        lin1 = base_logit + scale * (tau + gamma * alpha)
        lin0 = base_logit
        p = _sigmoid(base_logit + scale * (tau * T + gamma * M))
        Y = rng.binomial(1, p).astype(float)
        true_cate = _sigmoid(lin1) - _sigmoid(lin0)  # approx: mediator noise integrated out

    data: dict[str, np.ndarray] = {}
    dictionary: dict[str, str] = {}
    roles: dict[str, list[str]] = {k: [] for k in
                                   ("confounders", "modifiers", "instruments", "mediators",
                                    "colliders", "noise")}
    edges: list[tuple[str, str]] = []

    for j, (name, desc) in enumerate(conf):
        data[name] = Xc[:, j]
        dictionary[name] = desc
        roles["confounders"].append(name)
        edges += [(name, "treatment"), (name, "outcome")]
    for j, (name, desc) in enumerate(mods):
        data[name] = Xm[:, j]
        dictionary[name] = desc
        roles["modifiers"].append(name)
        edges.append((name, "outcome"))
    for j, (name, desc) in enumerate(noise):
        data[name] = Xz[:, j]
        dictionary[name] = desc
        roles["noise"].append(name)
    if "instrument" in cfg.traps:
        data[_INSTRUMENT[0]] = Zi
        dictionary[_INSTRUMENT[0]] = _INSTRUMENT[1]
        roles["instruments"].append(_INSTRUMENT[0])
        edges.append((_INSTRUMENT[0], "treatment"))
    if has_med:
        data[_MEDIATOR[0]] = M
        dictionary[_MEDIATOR[0]] = _MEDIATOR[1]
        roles["mediators"].append(_MEDIATOR[0])
        edges += [("treatment", _MEDIATOR[0]), (_MEDIATOR[0], "outcome")]
    if "collider" in cfg.traps:
        C = 0.9 * T + 0.9 * (Y - Y.mean()) / (Y.std() + 1e-9) + rng.normal(scale=0.5, size=n)
        data[_COLLIDER[0]] = C
        dictionary[_COLLIDER[0]] = _COLLIDER[1]
        roles["colliders"].append(_COLLIDER[0])
        edges += [("treatment", _COLLIDER[0]), ("outcome", _COLLIDER[0])]
    if "hidden_confounder" in cfg.traps:
        edges += [("U (unobserved)", "treatment"), ("U (unobserved)", "outcome")]
    edges.append(("treatment", "outcome"))

    data["got_offer"] = T
    data["outcome"] = Y
    dictionary["got_offer"] = "1 if the customer received the discount offer, else 0 (the treatment)."
    dictionary["outcome"] = (
        "Revenue per customer in the 30 days after the campaign (USD, standardised)."
        if cfg.outcome == "continuous"
        else "1 if the customer made a purchase within 30 days after the campaign, else 0."
    )

    if cfg.wording == "hard":
        for old_name, new_name in _HARD_RENAME.items():
            if old_name in data:
                data[new_name] = data.pop(old_name)
                dictionary[new_name] = dictionary.pop(old_name)
                for v in roles.values():
                    v[:] = [new_name if c == old_name else c for c in v]
                edges = [tuple(new_name if x == old_name else x for x in e) for e in edges]
        for col in list(dictionary):
            if col in _HARD_WORDING:
                dictionary[col] = _HARD_WORDING[col]
        dictionary["got_offer"] = "1 if the customer was in the send list of the launch, else 0."
        dictionary["outcome"] = ("Revenue per customer over the 30 days from the send date "
                                 "(standardised)." if cfg.outcome == "continuous" else
                                 "1 if the customer bought within 30 days of the send date.")

    # Shuffle column order too.
    cols = list(data)
    feat = [c for c in cols if c not in ("got_offer", "outcome")]
    order = [feat[i] for i in rng.permutation(len(feat))] + ["got_offer", "outcome"]
    df = pd.DataFrame({c: data[c] for c in order})

    design = "a randomized test" if cfg.confounding == 0 else "observational logs (targeted by reps)"
    question = (
        "Marketing sent a discount offer to some customers. "
        f"The data comes from {design}. "
        "What is the average effect of the offer on the outcome, which customers respond best, "
        "and who should we target next time?"
    )
    return SyntheticDataset(
        df=df,
        treatment="got_offer",
        outcome="outcome",
        true_cate=np.asarray(true_cate, dtype=float),
        roles=roles,
        dictionary=dictionary,
        question=question,
        config=cfg,
        dag_edges=edges,
    )
