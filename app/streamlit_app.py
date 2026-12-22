"""Lever demo: pick a business scenario (with or without traps), let the agent analyse it,
and compare its answer with the ground truth only a synthetic world can give you."""

import os

# Shared hosts expose every core of the machine but allow about two. Set before LightGBM loads.
os.environ.setdefault("OMP_NUM_THREADS", "2")

import numpy as np
import pandas as pd
import streamlit as st

from lever.agent import HeuristicPlanner, request_from_synthetic, run_analysis
from lever.data.synthetic import ALL_TRAPS, ScenarioConfig, make_scenario
from lever.metrics import pehe, policy_regret

st.set_page_config(page_title="Lever: agentic causal analyst", layout="wide")
st.title("Lever")
st.caption("An agentic causal analyst, graded against ground truth.")

with st.sidebar:
    st.header("Scenario")
    traps = st.multiselect("Traps", ALL_TRAPS, default=["mediator", "collider"])
    heter = st.selectbox("Who responds?", ["nonlinear", "segment", "linear", "constant"])
    confounding = st.slider("Targeting bias (0 = A/B test)", 0.0, 2.0, 1.0, 0.25)
    n = st.select_slider("Customers", [2_000, 5_000, 10_000, 20_000], value=5_000)
    value = st.number_input("Value per unit of outcome (USD)", 1.0, 1000.0, 10.0)
    cost = st.number_input("Cost per offer (USD)", 0.0, 100.0, 2.0)
    # The LLM planner needs a provider; the public demo has none, so it only offers the heuristic.
    planners = ["heuristic", "llm"] if os.getenv("LEVER_LLM_PROVIDER") else ["heuristic"]
    planner_name = st.radio("Planner", planners, horizontal=True,
                            help="Set LEVER_LLM_PROVIDER (ollama, groq or gemini) for the LLM planner.")
    seed = st.number_input("Seed", 0, 10_000, 0)
    go = st.button("Run analysis", type="primary")

if go:
    ds = make_scenario(ScenarioConfig(n=n, traps=tuple(traps), heterogeneity=heter,
                                      confounding=confounding, seed=int(seed)))
    planner = HeuristicPlanner()
    if planner_name == "llm":
        from lever.agent.llm import get_chat_model
        from lever.agent.planner import LLMPlanner

        planner = LLMPlanner(get_chat_model())
    with st.spinner("Agent is analysing..."):
        state = run_analysis(request_from_synthetic(ds, value_per_unit=value,
                                                    cost_per_treatment=cost), planner)
    left, right = st.columns(2)
    with left:
        st.markdown(state.report)
    with right:
        st.subheader("Graded against ground truth")
        pr = policy_regret(state.cate, ds.true_cate, value, cost)
        c1, c2, c3 = st.columns(3, gap="small")
        c1.metric("True ATE", f"{ds.true_ate:+.2f}")
        c2.metric("Agent ATE", f"{state.ate:+.2f}", f"{state.ate - ds.true_ate:+.3f} error",
                  delta_color="off")
        c3.metric("Naive ATE", f"{state.naive_ate:+.2f}")
        c1.metric("PEHE", f"{pehe(state.cate, ds.true_cate):.3f}")
        c2.metric("Profit vs oracle", f"{pr['pct_of_oracle']:.0%}")
        bad = set(state.roles.adjust_for) & set(ds.bad_controls)
        c3.metric("Bad controls", len(bad))
        frac = np.arange(1, ds.df.shape[0] + 1) / ds.df.shape[0]
        true_cate = np.asarray(ds.true_cate, dtype=float)
        gain_agent = true_cate[np.argsort(-np.asarray(state.cate))].cumsum()
        gain_oracle = np.sort(true_cate)[::-1].cumsum()
        chart = pd.DataFrame({"share targeted": frac, "agent": gain_agent, "oracle": gain_oracle,
                              "random": frac * true_cate.sum()}).set_index("share targeted")
        st.line_chart(chart.iloc[:: max(1, len(chart) // 200)])
        st.caption("True gain: sum of the known individual effects when targeting the top share by "
                   "predicted effect. The oracle ranks by the true effect, so it is the upper bound.")
    with st.expander("Data dictionary the agent read"):
        st.table(pd.DataFrame({"column": list(ds.dictionary), "description": list(ds.dictionary.values())}))
    with st.expander("Agent trace"):
        st.code("\n".join(state.trace))
else:
    st.info("Pick a scenario in the sidebar and press **Run analysis**.")
