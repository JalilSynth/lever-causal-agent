import json
import math

import pytest

from lever.agent import HeuristicPlanner, LLMPlanner, request_from_synthetic, run_analysis
from lever.agent.replay import CachedChatModel
from lever.data.synthetic import ALL_TRAPS, ScenarioConfig, make_scenario
from lever.sensitivity import evalue_continuous, evalue_rr


def test_hard_wording_renames_traps_and_breaks_keywords():
    ds = make_scenario(ScenarioConfig(n=800, traps=ALL_TRAPS, wording="hard", seed=3))
    assert set(ds.bad_controls) == {"store_visits_14d", "support_tickets_window"}
    assert set(ds.dictionary) == set(ds.df.columns)
    assert not any("after the offer" in d for d in ds.dictionary.values())
    ra = HeuristicPlanner().assign_roles(ds.question, ds.dictionary, ds.treatment, ds.outcome)
    assert set(ra.adjust_for) & set(ds.bad_controls)  # the keyword baseline falls in


def test_hard_wording_keeps_ground_truth():
    a = make_scenario(ScenarioConfig(n=800, traps=("mediator",), seed=4))
    b = make_scenario(ScenarioConfig(n=800, traps=("mediator",), wording="hard", seed=4))
    assert a.true_ate == pytest.approx(b.true_ate)


def test_evalue_known_values():
    assert evalue_rr(1.0) == pytest.approx(1.0)
    assert evalue_rr(2.0) == pytest.approx(2 + math.sqrt(2))
    assert evalue_rr(0.5) == pytest.approx(evalue_rr(2.0))
    out = evalue_continuous(0.01, 0.05, 1.0)
    assert out["evalue_ci"] == 1.0  # CI crosses zero


class Echo:
    def __init__(self):
        self.calls = 0

    def invoke(self, prompt):
        self.calls += 1

        class M:
            content = json.dumps({"adjust_for": [], "exclude": {}, "randomized": True,
                                  "warnings": [], "rationale": "echo"})
        return M()


def test_replay_records_then_replays(tmp_path):
    path = tmp_path / "cache.json"
    inner = Echo()
    rec = CachedChatModel(path, inner)
    rec.invoke("hello")
    rec.invoke("hello")
    assert inner.calls == 1 and path.exists()
    rep = CachedChatModel(path, None)
    assert "echo" in rep.invoke("hello").content
    with pytest.raises(KeyError):
        rep.invoke("unseen prompt")


def test_report_includes_sensitivity_and_llm_replay(tmp_path):
    ds = make_scenario(ScenarioConfig(n=3000, traps=("mediator",), seed=5))
    planner = LLMPlanner(CachedChatModel(tmp_path / "c.json", Echo()))
    st = run_analysis(request_from_synthetic(ds), planner, refute_checks=False)
    assert st.sensitivity["evalue_point"] >= 1
    h = run_analysis(request_from_synthetic(ds), HeuristicPlanner(), refute_checks=False)
    assert "E-value" in h.report
