import json

import pytest

from lever.agent import HeuristicPlanner, LLMPlanner, request_from_synthetic, run_analysis
from lever.data.synthetic import ALL_TRAPS, ScenarioConfig, make_scenario


@pytest.fixture(scope="module")
def trap_ds():
    return make_scenario(ScenarioConfig(n=4000, traps=ALL_TRAPS, seed=11))


def test_heuristic_planner_avoids_bad_controls(trap_ds):
    ra = HeuristicPlanner().assign_roles(trap_ds.question, trap_ds.dictionary,
                                         trap_ds.treatment, trap_ds.outcome)
    assert not set(ra.adjust_for) & set(trap_ds.bad_controls)
    assert set(trap_ds.roles["confounders"]) <= set(ra.adjust_for)
    assert "assigned_rep_load" in ra.exclude
    assert ra.warnings  # observational -> caveat


def test_pipeline_end_to_end(trap_ds):
    st = run_analysis(request_from_synthetic(trap_ds, value_per_unit=10, cost_per_treatment=2))
    assert st.cate is not None and len(st.cate) == len(trap_ds.df)
    assert {r["name"] for r in st.refutations} == {"placebo_treatment", "random_common_cause",
                                                    "data_subset"}
    assert "Lever analysis" in st.report
    assert 0 <= st.policy["share_treated"] <= 1


class FakeLLM:
    """Minimal stand-in for a LangChain chat model (no structured output support)."""

    def __init__(self, payload):
        self.payload = payload

    def with_structured_output(self, schema):
        raise NotImplementedError

    def invoke(self, prompt):
        class Msg:
            content = json.dumps(self.payload)
        return Msg()


def test_llm_planner_sanitizes_hallucinated_columns(trap_ds):
    payload = {"adjust_for": trap_ds.roles["confounders"] + ["made_up_col", "outcome"],
               "exclude": {"visits_after_offer": "mediator"}, "randomized": False,
               "warnings": [], "rationale": "test"}
    ra = LLMPlanner(FakeLLM(payload)).assign_roles(trap_ds.question, trap_ds.dictionary,
                                                   trap_ds.treatment, trap_ds.outcome)
    assert "made_up_col" not in ra.adjust_for and "outcome" not in ra.adjust_for
    assert ra.exclude == {"visits_after_offer": "mediator"}


def test_langgraph_wiring(trap_ds):
    pytest.importorskip("langgraph")
    from lever.agent.graph import run_graph

    small = make_scenario(ScenarioConfig(n=2000, traps=("mediator",), seed=12))
    st = run_graph(request_from_synthetic(small))
    assert st.report and st.attempts >= 1
