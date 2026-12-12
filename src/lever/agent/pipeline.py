"""The Lever analysis loop as plain functions (one per node).

``run_analysis`` executes the nodes in order and is what the benchmark calls.
:mod:`lever.agent.graph` wires the very same node functions into a LangGraph
``StateGraph`` (with a retry edge when refutations fail) for the interactive app.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from lever import refute
from lever.agent.planner import HeuristicPlanner, Planner, RoleAssignment
from lever.estimators import DifferenceInMeans, DRLearner, propensity_scores, select_cate_model
from lever.sensitivity import evalue_continuous


@dataclass
class AnalysisRequest:
    df: pd.DataFrame
    treatment: str
    outcome: str
    dictionary: dict[str, str]
    question: str
    value_per_unit: float = 1.0
    cost_per_treatment: float = 0.0
    seed: int = 0


@dataclass
class AnalysisState:
    request: AnalysisRequest
    roles: RoleAssignment | None = None
    overlap: dict[str, Any] = field(default_factory=dict)
    ate: float = float("nan")
    ate_se: float = float("nan")
    naive_ate: float = float("nan")
    cate: np.ndarray | None = None
    cate_model: str = "constant"
    cate_scores: dict[str, float] = field(default_factory=dict)
    sensitivity: dict[str, float] = field(default_factory=dict)
    refutations: list[dict] = field(default_factory=list)
    policy: dict[str, Any] = field(default_factory=dict)
    top_drivers: list[str] = field(default_factory=list)
    report: str = ""
    attempts: int = 0
    trace: list[str] = field(default_factory=list)

    def facts(self) -> dict:
        r = self.request
        return {
            "question": r.question,
            "n": len(r.df),
            "estimator": "AIPW / DR-learner (cross-fitted)",
            "cate_model": self.cate_model,
            "ate": self.ate,
            "ate_ci": [self.ate - 1.96 * self.ate_se, self.ate + 1.96 * self.ate_se],
            "naive_ate": self.naive_ate,
            "adjust_for": self.roles.adjust_for if self.roles else [],
            "exclude": self.roles.exclude if self.roles else {},
            "overlap": self.overlap,
            "refutations": self.refutations,
            "policy": self.policy,
            "top_drivers": self.top_drivers,
            "sensitivity": self.sensitivity,
            "warnings": (self.roles.warnings if self.roles else []) + self.overlap.get("warnings", []),
        }


# ---------------------------------------------------------------- nodes

def node_assign_roles(state: AnalysisState, planner: Planner) -> AnalysisState:
    r = state.request
    state.roles = planner.assign_roles(r.question, r.dictionary, r.treatment, r.outcome)
    state.trace.append(f"roles[{planner.name}]: adjust={state.roles.adjust_for} "
                       f"exclude={list(state.roles.exclude)}")
    return state


def _X(state: AnalysisState) -> np.ndarray:
    cols = state.roles.adjust_for if state.roles else []
    if not cols:
        return np.zeros((len(state.request.df), 0))
    return state.request.df[cols].to_numpy(dtype=float)


def node_check_overlap(state: AnalysisState) -> AnalysisState:
    r = state.request
    t = r.df[r.treatment].to_numpy()
    X = _X(state)
    e = propensity_scores(X, t, seed=r.seed)
    extreme = float(np.mean((e < 0.05) | (e > 0.95)))
    warnings = []
    if extreme > 0.05:
        warnings.append(f"{extreme:.0%} of rows have extreme propensity (<0.05 or >0.95); "
                        "effects there are extrapolated.")
    state.overlap = {"propensity_min": float(e.min()), "propensity_max": float(e.max()),
                     "share_extreme": extreme, "treated_share": float(t.mean()),
                     "warnings": warnings}
    state.trace.append(f"overlap: extreme={extreme:.3f}")
    return state


def node_estimate(state: AnalysisState) -> AnalysisState:
    r = state.request
    t = r.df[r.treatment].to_numpy()
    y = r.df[r.outcome].to_numpy(dtype=float)
    X = _X(state)
    state.naive_ate = DifferenceInMeans().fit(X, t, y).ate_
    if X.shape[1] == 0:
        state.ate, state.cate = state.naive_ate, np.full(len(y), state.naive_ate)
        n1, n0 = t.sum(), (1 - t).sum()
        state.ate_se = float(np.sqrt(y[t == 1].var() / n1 + y[t == 0].var() / n0))
    else:
        m = DRLearner(seed=r.seed).fit(X, t, y)
        state.ate, state.ate_se = m.ate_, m.ate_se_
        best, scores, cate_model = select_cate_model(X, t, y, seed=r.seed)
        state.cate_model, state.cate_scores = best, scores
        state.cate = cate_model.effect(X)
        # Drivers: correlation of predicted CATE with each control.
        corr = [abs(np.corrcoef(X[:, j], state.cate)[0, 1]) if X[:, j].std() > 0 else 0
                for j in range(X.shape[1])]
        order = np.argsort(corr)[::-1][:3]
        state.top_drivers = [state.roles.adjust_for[j] for j in order]
    state.sensitivity = evalue_continuous(state.ate, state.ate_se, float(np.std(y)) or 1.0)
    state.attempts += 1
    state.trace.append(f"estimate: ate={state.ate:+.4f} se={state.ate_se:.4f} "
                       f"cate_model={state.cate_model}")
    return state


def node_refute(state: AnalysisState) -> AnalysisState:
    r = state.request
    t = r.df[r.treatment].to_numpy()
    y = r.df[r.outcome].to_numpy(dtype=float)
    X = _X(state)
    if X.shape[1] == 0:
        X = np.zeros((len(y), 1))
    res = refute.run_all(X, t, y, state.ate, seed=r.seed)
    state.refutations = [x.to_dict() for x in res]
    state.trace.append("refute: " + ", ".join(f"{x.name}={'ok' if x.passed else 'FAIL'}"
                                              for x in res))
    return state


def refutations_passed(state: AnalysisState) -> bool:
    return all(x["passed"] for x in state.refutations)


def node_policy(state: AnalysisState) -> AnalysisState:
    r = state.request
    tau = state.cate
    treat = tau * r.value_per_unit > r.cost_per_treatment
    profit = float(np.sum(tau[treat] * r.value_per_unit - r.cost_per_treatment))
    profit_all = float(np.sum(tau * r.value_per_unit - r.cost_per_treatment))
    state.policy = {"share_treated": float(treat.mean()), "expected_profit": profit,
                    "expected_profit_treat_all": profit_all,
                    "value_per_unit": r.value_per_unit,
                    "cost_per_treatment": r.cost_per_treatment}
    state.trace.append(f"policy: treat {treat.mean():.1%}")
    return state


def node_report(state: AnalysisState, planner: Planner) -> AnalysisState:
    state.report = planner.write_report(state.facts())
    return state


# ---------------------------------------------------------------- runner

def run_analysis(request: AnalysisRequest, planner: Planner | None = None,
                 refute_checks: bool = True, write_report: bool = True) -> AnalysisState:
    planner = planner or HeuristicPlanner()
    s = AnalysisState(request=request)
    s = node_assign_roles(s, planner)
    s = node_check_overlap(s)
    s = node_estimate(s)
    if refute_checks:
        s = node_refute(s)
        if not refutations_passed(s):
            s.roles.warnings.append("At least one refutation test failed; interpret with care.")
    s = node_policy(s)
    if write_report:
        s = node_report(s, planner)
    return s


def request_from_synthetic(ds, **kw) -> AnalysisRequest:
    return AnalysisRequest(df=ds.df, treatment=ds.treatment, outcome=ds.outcome,
                           dictionary=ds.dictionary, question=ds.question,
                           seed=ds.config.seed, **kw)
