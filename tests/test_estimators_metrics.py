import numpy as np
import pytest

from lever.data.synthetic import ScenarioConfig, make_scenario
from lever.estimators import get_estimator, select_cate_model
from lever.metrics import pehe, policy_regret, qini_coefficient, qini_curve, uplift_at_k


@pytest.fixture(scope="module")
def ds():
    return make_scenario(ScenarioConfig(n=8000, heterogeneity="segment", confounding=1.0, seed=7))


@pytest.mark.parametrize("name", ["s_learner", "t_learner", "x_learner", "dr_learner"])
def test_learners_recover_ate_under_confounding(ds, name):
    X = ds.df[ds.valid_adjustment].to_numpy()
    tau = get_estimator(name).fit(X, ds.df.got_offer, ds.df.outcome).effect(X)
    assert abs(tau.mean() - ds.true_ate) < 0.12
    assert pehe(tau, ds.true_cate) < ds.true_cate.std() * 1.2


def test_model_selection_beats_worst_candidate(ds):
    X = ds.df[ds.valid_adjustment].to_numpy()
    best, scores, model = select_cate_model(X, ds.df.got_offer, ds.df.outcome,
                                            candidates=("t_learner", "s_learner"))
    assert best in scores and len(scores) == 2
    assert pehe(model.effect(X), ds.true_cate) < 0.6


def test_qini_oracle_beats_random(ds):
    y, t = ds.df.outcome.to_numpy(), ds.df.got_offer.to_numpy()
    rng = np.random.default_rng(0)
    frac, _q = qini_curve(y, t, ds.true_cate)
    assert frac[0] == 0 and frac[-1] == pytest.approx(1.0)
    assert qini_coefficient(y, t, ds.true_cate) > qini_coefficient(y, t, rng.normal(size=len(y)))
    assert uplift_at_k(y, t, ds.true_cate, 0.2) > uplift_at_k(y, t, -ds.true_cate, 0.2)


def test_policy_regret_oracle_is_zero(ds):
    pr = policy_regret(ds.true_cate, ds.true_cate, cost_per_treatment=0.2)
    assert pr["regret"] == pytest.approx(0.0)
    assert pr["pct_of_oracle"] == pytest.approx(1.0)
