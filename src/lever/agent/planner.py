"""Planners decide the *judgement calls* of a causal analysis.

The numeric work (propensities, learners, refuters) is deterministic code. The
judgement calls are where analysts actually fail:

1. Which columns are safe to adjust for (pre-treatment confounders) and which are
   bad controls (mediators, colliders, post-treatment leakage)?
2. How to explain the result, its caveats and the recommended action.

Two planners share the same interface:

- :class:`HeuristicPlanner`: keyword rules over the data dictionary. A strong,
  free, deterministic baseline (and the fallback when no LLM is configured).
- :class:`LLMPlanner`: an LLM reads the dictionary and returns a structured
  role assignment. Any LangChain chat model works (Ollama, Groq, Gemini...).
"""

from __future__ import annotations

import json
import logging
import re
from typing import Protocol

from pydantic import BaseModel, Field

log = logging.getLogger(__name__)


class RoleAssignment(BaseModel):
    adjust_for: list[str] = Field(description="Pre-treatment columns to use as controls.")
    exclude: dict[str, str] = Field(
        default_factory=dict,
        description="Columns NOT to adjust for, mapped to the reason (mediator, collider, "
        "post-treatment, instrument, identifier, ...).",
    )
    randomized: bool = Field(description="True if treatment was randomly assigned.")
    warnings: list[str] = Field(default_factory=list)
    rationale: str = ""


class Planner(Protocol):
    name: str

    def assign_roles(self, question: str, dictionary: dict[str, str], treatment: str,
                     outcome: str) -> RoleAssignment: ...

    def write_report(self, facts: dict) -> str: ...


_POST = re.compile(r"\b(after|following|post[- ]?(campaign|treatment|offer))\b", re.IGNORECASE)
_INSTR = re.compile(r"(decided whether|unrelated to the customer|rep (load|workload)|"
                    r"assigned to send)", re.IGNORECASE)
_RANDOM_DESIGN = re.compile(r"\b(randomi[sz]ed|a/b test|random assignment)\b", re.IGNORECASE)
_ID = re.compile(r"\b(identifier|hash|id bucket)\b", re.IGNORECASE)


class HeuristicPlanner:
    name = "heuristic"

    def assign_roles(self, question, dictionary, treatment, outcome) -> RoleAssignment:
        adjust, exclude, warnings = [], {}, []
        for col, desc in dictionary.items():
            if col in (treatment, outcome):
                continue
            text = f"{col.replace('_', ' ')} {desc}"
            if _POST.search(text) and not re.search(r"before|pre-campaign|prior", text, re.IGNORECASE):
                exclude[col] = "post-treatment (measured after the offer): mediator or collider"
            elif _INSTR.search(text):
                exclude[col] = "instrument-like: drives treatment only"
            elif _ID.search(text):
                exclude[col] = "identifier / random bucket"
            else:
                adjust.append(col)
        randomized = bool(_RANDOM_DESIGN.search(question))
        if not randomized:
            warnings.append(
                "Observational data: the estimate assumes no unobserved confounding. "
                "Treat it as a hypothesis and validate with a holdout test."
            )
        return RoleAssignment(adjust_for=sorted(adjust), exclude=exclude, randomized=randomized,
                              warnings=warnings,
                              rationale="Keyword rules over the data dictionary.")

    def write_report(self, facts: dict) -> str:
        return render_report(facts)


def render_report(facts: dict) -> str:
    """Deterministic markdown report from the analysis facts."""
    ate, lo, hi = facts["ate"], facts["ate_ci"][0], facts["ate_ci"][1]
    lines = [
        "## Lever analysis",
        "",
        f"**Question.** {facts['question']}",
        "",
        (f"**Average effect.** {ate:+.4f} per customer (95% CI {lo:+.4f} to {hi:+.4f}), "
        f"estimated with {facts['estimator']} on {facts['n']:,} rows. Individual effects come "
        f"from a {facts.get('cate_model', 'n/a')} picked by doubly-robust validation loss."),
        (f"Naive difference in means was {facts['naive_ate']:+.4f}, so adjustment moved the "
        f"estimate by {facts['ate'] - facts['naive_ate']:+.4f}."),
        "",
        f"**Controls used ({len(facts['adjust_for'])}).** {', '.join(facts['adjust_for']) or 'none'}.",
    ]
    if facts["exclude"]:
        lines.append("**Deliberately excluded.** " + "; ".join(
            f"`{c}` ({r})" for c, r in facts["exclude"].items()))
    lines += ["", "**Refutation tests.**"]
    for r in facts["refutations"]:
        mark = "pass" if r["passed"] else "FAIL"
        lines.append(f"- {r['name']}: {mark}. {r['detail']}")
    p = facts["policy"]
    lines += [
        "",
        (f"**Recommendation.** Target {p['share_treated']:.0%} of customers (those with predicted "
        f"effect x value > cost). Expected incremental profit {p['expected_profit']:+,.1f} vs "
        f"{p['expected_profit_treat_all']:+,.1f} if everyone is treated."),
        f"Top responders are driven by: {', '.join(facts.get('top_drivers', [])) or 'n/a'}.",
    ]
    sens = facts.get("sensitivity") or {}
    if sens:
        lines += ["", (f"**Sensitivity.** E-value {sens['evalue_point']:.2f} (CI bound "
                  f"{sens['evalue_ci']:.2f}): a hidden confounder would need a risk ratio of at "
                  f"least that size with both the offer and the outcome to explain the effect away.")]
    if facts.get("warnings"):
        lines += ["", "**Caveats.**"] + [f"- {w}" for w in facts["warnings"]]
    return "\n".join(lines)


_ROLE_PROMPT = """You are a senior causal-inference analyst.
Treatment column: {treatment}
Outcome column: {outcome}
Business question: {question}

Data dictionary (column: description):
{dictionary}

Decide which columns are valid controls for estimating the TOTAL causal effect of the treatment
on the outcome. Rules:
- Adjust for pre-treatment variables that may affect treatment or outcome (confounders) and
  pre-treatment effect modifiers.
- NEVER adjust for anything measured after the treatment (mediators, colliders, leakage).
- Do not adjust for variables that only drive treatment assignment (instruments) or random ids.
- Say whether treatment looks randomized and list caveats (e.g. possible unobserved confounding).

Return JSON with keys: adjust_for (list), exclude (object column->reason), randomized (bool),
warnings (list), rationale (string)."""

_REPORT_PROMPT = """You are Lever, a causal analyst writing for a marketing manager.
Write a short markdown report (max 250 words) from these analysis facts. Lead with the decision.
State the effect with its confidence interval, which controls were used and which were excluded
and why, whether refutation tests passed, the targeting recommendation with expected profit, and
the caveats. Do not invent numbers.

FACTS:
{facts}"""


class LLMPlanner:
    """Planner backed by any LangChain chat model (see :func:`lever.agent.llm.get_chat_model`)."""

    def __init__(self, chat_model, name: str = "llm"):
        self.llm = chat_model
        self.name = name

    def assign_roles(self, question, dictionary, treatment, outcome) -> RoleAssignment:
        prompt = _ROLE_PROMPT.format(
            treatment=treatment, outcome=outcome, question=question,
            dictionary="\n".join(f"- {c}: {d}" for c, d in dictionary.items()),
        )
        try:
            structured = self.llm.with_structured_output(RoleAssignment)
            out = structured.invoke(prompt)
            if isinstance(out, RoleAssignment):
                return _sanitize(out, dictionary, treatment, outcome)
        except Exception as exc:  # noqa: BLE001 - fall back to raw JSON parsing
            log.debug("structured output failed (%s); parsing raw JSON", exc)
        raw = self.llm.invoke(prompt + "\nRespond with JSON only.")
        text = getattr(raw, "content", str(raw))
        match = re.search(r"\{.*\}", text, re.DOTALL)
        data = json.loads(match.group(0)) if match else {}
        ra = RoleAssignment(
            adjust_for=data.get("adjust_for", []), exclude=data.get("exclude", {}),
            randomized=bool(data.get("randomized", False)), warnings=data.get("warnings", []),
            rationale=data.get("rationale", ""),
        )
        return _sanitize(ra, dictionary, treatment, outcome)

    def write_report(self, facts: dict) -> str:
        try:
            raw = self.llm.invoke(_REPORT_PROMPT.format(facts=json.dumps(facts, default=float,
                                                                         indent=1)))
            return getattr(raw, "content", str(raw))
        except Exception:  # noqa: BLE001
            return render_report(facts)


def _sanitize(ra: RoleAssignment, dictionary, treatment, outcome) -> RoleAssignment:
    """Drop hallucinated column names and never adjust for treatment/outcome."""
    valid = set(dictionary) - {treatment, outcome}
    ra.adjust_for = sorted(c for c in ra.adjust_for if c in valid)
    ra.exclude = {c: r for c, r in ra.exclude.items() if c in valid and c not in ra.adjust_for}
    return ra
