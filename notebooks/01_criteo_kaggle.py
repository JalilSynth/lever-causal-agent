# %% [markdown]
# # Lever on Criteo Uplift (Kaggle, CPU)
# Attach a dataset with the Criteo uplift CSV (e.g. `arashnic/uplift-modeling`), then run all.
# Randomized data: no confounding, but `exposure`/`visit` are post-treatment and must be excluded.

# %%
# !pip install -q git+https://github.com/JalilSynth/lever-causal-agent
import numpy as np

from lever.agent import AnalysisRequest, HeuristicPlanner, run_analysis
from lever.metrics import qini_coefficient, uplift_at_k
from lever.real.criteo import DICTIONARY, QUESTION, load_criteo

df = load_criteo(sample=1_000_000)
dictionary = {c: DICTIONARY[c] for c in df.columns}
print(df.shape, df.treatment.mean(), df.conversion.mean())

# %%
rng = np.random.default_rng(0)
test = rng.random(len(df)) < 0.3
req = AnalysisRequest(df=df[~test].reset_index(drop=True), treatment="treatment",
                      outcome="conversion", dictionary=dictionary,
                      question=QUESTION + " The data comes from a randomized test.",
                      value_per_unit=50.0, cost_per_treatment=0.02)
state = run_analysis(req, HeuristicPlanner())
print(state.report)

# %% Held-out Qini (no ground truth on real data)
from lever.estimators import get_estimator

cols = state.roles.adjust_for
model = get_estimator(state.cate_model).fit(df.loc[~test, cols], df.loc[~test, "treatment"],
                                            df.loc[~test, "conversion"])
score = model.effect(df.loc[test, cols].to_numpy())
y, t = df.loc[test, "conversion"].to_numpy(), df.loc[test, "treatment"].to_numpy()
print("Qini coefficient:", qini_coefficient(y, t, score))
print("uplift@10%:", uplift_at_k(y, t, score, 0.1), "overall:", y[t == 1].mean() - y[t == 0].mean())
