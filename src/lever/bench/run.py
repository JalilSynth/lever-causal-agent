"""LeverBench: score causal analysts (agents or baselines) against ground truth.

Each scenario is a synthetic business case with a known individual effect for
every customer and, often, a trap (mediator, collider, instrument, hidden
confounder). An analyst is scored on:

- ``bad_controls``: number of mediators/colliders it adjusted for (want 0)
- ``missed_confounders``: observed confounders it left out (want 0)
- ``ate_err``: |estimated ATE - true ATE|
- ``pehe``: root mean squared error of the individual effects
- ``pct_oracle``: profit of its targeting policy as a share of the oracle's

Usage::

    lever-bench --analysts naive,adjust_all,heuristic --n-scenarios 12
    lever-bench --analysts heuristic,llm --provider groq
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from lever.agent.pipeline import request_from_synthetic, run_analysis
from lever.agent.planner import HeuristicPlanner, RoleAssignment
from lever.data.synthetic import ScenarioConfig, make_scenario
from lever.metrics import ate_error, pehe, policy_regret

TRAP_SETS: list[tuple[str, ...]] = [
    (), ("mediator",), ("collider",), ("instrument",), ("mediator", "collider"),
    ("hidden_confounder",), ("mediator", "collider", "instrument"),
]


def scenario_suite(n_scenarios: int = 14, n_rows: int = 8_000, seed: int = 0,
                   wording: str = "plain"):
    heter = ["constant", "linear", "nonlinear", "segment"]
    combos = list(itertools.product(TRAP_SETS, heter))
    rng = np.random.default_rng(seed)
    picks = rng.permutation(len(combos))[:n_scenarios]
    for i, k in enumerate(picks):
        traps, h = combos[k]
        cfg = ScenarioConfig(n=n_rows, heterogeneity=h, traps=traps, seed=seed * 1000 + i,
                             confounding=float(rng.choice([0.0, 1.0, 1.5])),
                             outcome="continuous", wording=wording)
        yield make_scenario(cfg)


@dataclass
class FixedPlanner:
    """Baselines that ignore the dictionary: no controls, or every column."""

    mode: str
    name: str = ""

    def __post_init__(self):
        self.name = self.mode

    def assign_roles(self, question, dictionary, treatment, outcome):
        cols = [c for c in dictionary if c not in (treatment, outcome)]
        adjust = [] if self.mode == "naive" else sorted(cols)
        return RoleAssignment(adjust_for=adjust, randomized=False)

    def write_report(self, facts):
        return ""


def make_planner(name: str, provider: str | None = None, model: str | None = None):
    if name in ("naive", "adjust_all"):
        return FixedPlanner(name)
    if name == "heuristic":
        return HeuristicPlanner()
    if name == "llm":
        from lever.agent.llm import get_chat_model
        from lever.agent.planner import LLMPlanner

        return LLMPlanner(get_chat_model(provider, model), name=f"llm:{provider or 'default'}")
    raise ValueError(name)


def score(ds, state) -> dict:
    adj = set(state.roles.adjust_for)
    pr = policy_regret(state.cate, ds.true_cate)
    return {
        "bad_controls": len(adj & set(ds.bad_controls)),
        "missed_confounders": len(set(ds.roles["confounders"]) - adj),
        "ate_true": ds.true_ate,
        "ate_hat": state.ate,
        "ate_err": ate_error(state.ate, ds.true_cate),
        "pehe": pehe(state.cate, ds.true_cate),
        "pct_oracle": pr["pct_of_oracle"],
        "refutations_passed": all(r["passed"] for r in state.refutations),
    }


def run_bench(analysts: list[str], n_scenarios: int = 14, n_rows: int = 8_000, seed: int = 0,
              provider: str | None = None, model: str | None = None,
              refute_checks: bool = False, wording: str = "plain",
              planner_factory=None) -> pd.DataFrame:
    rows = []
    make = planner_factory or (lambda a: make_planner(a, provider, model))
    planners = {a: make(a) for a in analysts}
    for ds in scenario_suite(n_scenarios, n_rows, seed, wording):
        for a, planner in planners.items():
            t0 = time.time()
            st = run_analysis(request_from_synthetic(ds), planner, refute_checks=refute_checks,
                              write_report=False)
            rows.append({"analyst": a, "seed": ds.config.seed, "wording": wording,
                         "traps": "+".join(ds.config.traps) or "none",
                         "heterogeneity": ds.config.heterogeneity,
                         "confounding": ds.config.confounding,
                         **score(ds, st), "seconds": time.time() - t0})
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    keys = ["wording", "analyst"] if "wording" in df else ["analyst"]
    return (df.groupby(keys)
              .agg(scenarios=("seed", "count"),
                   bad_control_rate=("bad_controls", lambda s: float((s > 0).mean())),
                   missed_confounders=("missed_confounders", "mean"),
                   ate_err=("ate_err", "mean"),
                   pehe=("pehe", "mean"),
                   pct_oracle=("pct_oracle", "median"))
              .sort_values(keys[:-1] + ["ate_err"]))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--analysts", default="naive,adjust_all,heuristic")
    ap.add_argument("--n-scenarios", type=int, default=14)
    ap.add_argument("--n-rows", type=int, default=8_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--provider", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--wording", choices=["plain", "hard", "both"], default="plain")
    ap.add_argument("--replay", default=None,
                    help="JSON cache of LLM answers: replayed if present, recorded otherwise")
    ap.add_argument("--refute", action="store_true", help="also run refutation tests (slower)")
    ap.add_argument("--out", default="runs/bench")
    a = ap.parse_args(argv)
    factory = None
    if a.replay:
        from lever.agent.replay import cached_planner_factory

        factory = cached_planner_factory(a.replay, a.provider, a.model)
    wordings = ["plain", "hard"] if a.wording == "both" else [a.wording]
    df = pd.concat([run_bench(a.analysts.split(","), a.n_scenarios, a.n_rows, a.seed, a.provider,
                              a.model, a.refute, w, factory) for w in wordings],
                   ignore_index=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "scenarios.csv", index=False)
    summ = summarize(df)
    (out / "summary.json").write_text(json.dumps(summ.reset_index().to_dict("records"), indent=2))
    print(summ.to_markdown(floatfmt=".3f") if _has_tabulate() else summ.round(3).to_string())


def _has_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False


if __name__ == "__main__":
    main()
