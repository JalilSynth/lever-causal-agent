# Lever: an agentic causal analyst, graded against ground truth

[![CI](https://github.com/JalilSynth/lever-causal-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/JalilSynth/lever-causal-agent/actions/workflows/ci.yml)

> "Who should get the coupon?" is a causal question, not a prediction problem.
> Lever is an agent that answers it end to end, then gets scored on worlds where the right
> answer is known.

**[Try the live demo](https://lever-causal-agent.streamlit.app/)**: pick a scenario, set the traps and
compare the agent's answer with the ground truth. It runs the heuristic planner, so no API key is needed.

Most "AI data analyst" demos stop at a chart. Lever does what a senior data scientist does
in a treatment-effect study:

1. **Reads the data dictionary** and decides which columns are valid controls, and which are
   traps: mediators, colliders, post-treatment leakage, instruments.
2. **Checks overlap** (propensity scores) before trusting any estimate.
3. **Estimates** the average effect with cross-fitted AIPW and individual effects with
   meta-learners (S / T / X / DR), **picking the CATE model without ground truth** through a
   doubly-robust validation loss.
4. **Tries to refute itself**: placebo treatment, random common cause, data subsets.
5. **Recommends a targeting policy** from value per conversion and cost per offer.
6. **Writes the report** a marketing manager can act on, caveats included.

The judgement calls (steps 1 and 6) are made by a **planner**: a deterministic heuristic
baseline or an **LLM** (local Ollama, or the free tiers of Groq / Gemini). The numeric work is
plain, tested Python. The loop is also wired as a **LangGraph** graph that goes back and
re-checks the adjustment set when a refutation fails.

![Lever demo: the agent's report next to the ground truth of a synthetic scenario](docs/demo.png)

*The Streamlit demo on a synthetic scenario with two traps, using the heuristic planner (no LLM).*

## LeverBench: scoring the analyst, not just the model

`lever.data.synthetic` generates business scenarios where every customer's true effect is
known, with optional traps. Each analyst is scored on whether it fell into the traps and on
how close its numbers are to the truth.

First run, 14 scenarios x 8,000 customers, continuous outcome, no LLM yet
(`lever-bench --analysts naive,adjust_all,heuristic`):

| Analyst | Used a bad control | Missed confounders | ATE error | PEHE | Profit vs oracle (median) |
| --- | --- | --- | --- | --- | --- |
| `naive`: no controls | 0% | 4.0 | 0.464 | 0.705 | 97.4% |
| `adjust_all`: controls for every column | 64% | 0 | 0.862 | 0.946 | 46.6% |
| `heuristic` planner | 0% | 0 | **0.099** | **0.317** | **98.5%** |

Reading it: throwing every column into the model (what an AutoML pipeline does) is *worse*
than doing nothing, because mediators and colliders bias the answer by ~0.86 on an effect of
~0.5. A correct adjustment set cuts the error by 5 to 9x. The heuristic planner only works
because these dictionaries say "after the offer" plainly; the next benchmark round uses
ambiguous wording, which is where an LLM planner has to earn its place.

## Quickstart

```bash
git clone https://github.com/JalilSynth/lever-causal-agent && cd lever-causal-agent
uv venv -p 3.12 && uv pip install -e ".[dev,agent,app]"   # or: pip install -e ".[dev,agent,app]"
pytest                                                    # 16 tests, ~1 min on CPU
lever-bench --analysts naive,adjust_all,heuristic          # ~5 min on a laptop
streamlit run app/streamlit_app.py                         # interactive demo
```

With a local LLM (free):

```bash
ollama pull qwen3:8b
LEVER_LLM_PROVIDER=ollama lever-bench --analysts heuristic,llm
# or a free hosted tier: LEVER_LLM_PROVIDER=groq GROQ_API_KEY=... lever-bench --analysts llm
```

In Python:

```python
from lever.agent import request_from_synthetic, run_analysis
from lever.data.synthetic import ScenarioConfig, make_scenario

ds = make_scenario(ScenarioConfig(traps=("mediator", "collider"), seed=1))
state = run_analysis(request_from_synthetic(ds, value_per_unit=10, cost_per_treatment=2))
print(state.report)                      # markdown report
print(state.ate, ds.true_ate)            # estimate vs ground truth
```

## Real data

| Dataset | What it tests | Where it runs |
| --- | --- | --- |
| Synthetic scenarios (`lever.data.synthetic`) | Trap avoidance, ATE / CATE error vs ground truth | Anywhere, CPU |
| [Criteo Uplift](https://arxiv.org/abs/2111.10106) (13.9M rows, randomized) | Rare-outcome uplift, Qini on a holdout, excluding `exposure` (post-treatment) | Kaggle notebook `notebooks/01_criteo_kaggle.py` |
| Hillstrom e-mail test | Small randomized marketing test | Planned |

## Architecture

```
src/lever/
  data/synthetic.py   scenario generator with known effects + traps
  estimators.py       S/T/X/DR-learners, AIPW, DR-loss model selection
  metrics.py          PEHE, ATE error, Qini, uplift@k, policy regret
  refute.py           placebo, random common cause, subsets, negative control
  agent/planner.py    HeuristicPlanner, LLMPlanner (structured output + sanitising)
  agent/pipeline.py   analysis nodes + sequential runner
  agent/graph.py      LangGraph StateGraph with a refutation retry loop
  agent/llm.py        Ollama | Groq | Gemini, swappable by env var
  bench/run.py        LeverBench CLI
  real/criteo.py      Criteo loader + data dictionary
app/streamlit_app.py  demo: run the agent, compare with ground truth
```

## Roadmap

- [x] Synthetic worlds with ground truth and traps
- [x] Estimators, model selection, refuters, policy
- [x] Heuristic and LLM planners, LangGraph loop
- [ ] LeverBench round 2: ambiguous dictionaries, LLM planners (Ollama, Groq, Gemini) compared
- [ ] Replay mode so the public demo needs no API key
- [ ] Criteo and Hillstrom results in this README
- [ ] Sensitivity analysis (E-values) for hidden confounding
- [ ] `lever-mcp`: expose the analyst as an MCP server
- [x] [Public demo](https://lever-causal-agent.streamlit.app/) on Streamlit Community Cloud

## References

- Künzel et al. (2019), *Metalearners for estimating heterogeneous treatment effects.*
- Kennedy (2023), *Towards optimal doubly robust estimation of heterogeneous causal effects.*
- Saito & Yasui (2020), *Counterfactual cross-validation.*
- Diemert et al. (2021), *A Large Scale Benchmark for Individual Treatment Effect Prediction and Uplift Modeling.*
- Sharma & Kiciman, *DoWhy*; Battocchi et al., *EconML*.

MIT License.
