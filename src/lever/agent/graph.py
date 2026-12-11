"""LangGraph wiring of the Lever loop.

    assign_roles -> check_overlap -> estimate -> refute --(fail, retries left)--> review_roles
                                                   |                                   |
                                                   +--(pass)--> policy -> report       +--> estimate

``review_roles`` asks the planner to look again at its adjustment set when a
refutation fails, which is the step a human analyst would take.
Requires ``pip install -e .[agent]``.
"""

from __future__ import annotations

from typing import TypedDict

from lever.agent import pipeline as P
from lever.agent.planner import HeuristicPlanner, Planner


class GraphState(TypedDict):
    s: P.AnalysisState


def build_graph(planner: Planner | None = None, max_attempts: int = 2):
    from langgraph.graph import END, START, StateGraph

    planner = planner or HeuristicPlanner()

    def wrap(fn, *args):
        def _node(gs: GraphState) -> GraphState:
            return {"s": fn(gs["s"], *args)}
        return _node

    def review_roles(gs: GraphState) -> GraphState:
        s = gs["s"]
        failed = [r["name"] for r in s.refutations if not r["passed"]]
        r = s.request
        q = (r.question + f"\nA previous adjustment set {s.roles.adjust_for} failed refutation "
             f"tests {failed}. Re-check for post-treatment or leaking columns.")
        s.roles = planner.assign_roles(q, r.dictionary, r.treatment, r.outcome)
        s.trace.append(f"review_roles: adjust={s.roles.adjust_for}")
        return {"s": s}

    def route(gs: GraphState) -> str:
        s = gs["s"]
        if P.refutations_passed(s) or s.attempts >= max_attempts:
            return "policy"
        return "review_roles"

    g = StateGraph(GraphState)
    g.add_node("assign_roles", wrap(P.node_assign_roles, planner))
    g.add_node("check_overlap", wrap(P.node_check_overlap))
    g.add_node("estimate", wrap(P.node_estimate))
    g.add_node("refute", wrap(P.node_refute))
    g.add_node("review_roles", review_roles)
    g.add_node("policy", wrap(P.node_policy))
    g.add_node("report", wrap(P.node_report, planner))
    g.add_edge(START, "assign_roles")
    g.add_edge("assign_roles", "check_overlap")
    g.add_edge("check_overlap", "estimate")
    g.add_edge("estimate", "refute")
    g.add_conditional_edges("refute", route, {"policy": "policy", "review_roles": "review_roles"})
    g.add_edge("review_roles", "estimate")
    g.add_edge("policy", "report")
    g.add_edge("report", END)
    return g.compile()


def run_graph(request: P.AnalysisRequest, planner: Planner | None = None) -> P.AnalysisState:
    app = build_graph(planner)
    out = app.invoke({"s": P.AnalysisState(request=request)})
    return out["s"]
