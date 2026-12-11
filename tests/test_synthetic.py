import numpy as np

from lever.data.synthetic import ALL_TRAPS, ScenarioConfig, make_scenario


def test_ground_truth_shapes_and_roles():
    ds = make_scenario(ScenarioConfig(n=2000, traps=ALL_TRAPS, seed=1))
    assert len(ds.df) == len(ds.true_cate) == 2000
    assert set(ds.dictionary) == set(ds.df.columns)
    assert "visits_after_offer" in ds.bad_controls
    assert "support_tickets_after" in ds.bad_controls
    assert "assigned_rep_load" in ds.roles["instruments"]
    assert not set(ds.valid_adjustment) & set(ds.bad_controls)


def test_randomized_diff_in_means_is_unbiased():
    ds = make_scenario(ScenarioConfig(n=40_000, confounding=0.0, heterogeneity="linear", seed=2))
    t, y = ds.df.got_offer, ds.df.outcome
    naive = y[t == 1].mean() - y[t == 0].mean()
    assert abs(naive - ds.true_ate) < 0.05


def test_confounding_biases_naive_estimate():
    ds = make_scenario(ScenarioConfig(n=40_000, confounding=1.5, seed=3))
    t, y = ds.df.got_offer, ds.df.outcome
    naive = y[t == 1].mean() - y[t == 0].mean()
    assert abs(naive - ds.true_ate) > 0.1


def test_mediator_is_part_of_total_effect():
    a = make_scenario(ScenarioConfig(n=1000, traps=("mediator",), heterogeneity="constant", seed=4))
    b = make_scenario(ScenarioConfig(n=1000, heterogeneity="constant", seed=4))
    assert np.isclose(a.true_ate - b.true_ate, 0.8 * 0.5)


def test_binary_outcome_effects_are_probabilities():
    ds = make_scenario(ScenarioConfig(n=3000, outcome="binary", seed=5))
    assert set(np.unique(ds.df.outcome)) <= {0.0, 1.0}
    assert np.all(np.abs(ds.true_cate) <= 1)
