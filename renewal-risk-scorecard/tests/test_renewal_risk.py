import pandas as pd

from churn.data import generate
from churn.model import FEATURES, driver_contributions, precision_at_top, score, train
from churn.playbook import build_playbook, forecast, tier


def _small_run():
    history, upcoming = generate(n_history=600, n_upcoming=80, seed=11)
    model = train(history)
    scored = score(model, upcoming)
    playbook = build_playbook(scored, driver_contributions(model, upcoming))
    return history, upcoming, model, playbook


def test_generated_data_is_reproducible():
    a, _ = generate(n_history=50, n_upcoming=5, seed=3)
    b, _ = generate(n_history=50, n_upcoming=5, seed=3)
    pd.testing.assert_frame_equal(a, b)


def test_data_has_required_columns_and_valid_ranges():
    history, upcoming = generate(n_history=200, n_upcoming=20)
    assert set(FEATURES) <= set(history.columns)
    assert history["seat_utilization"].between(0, 1).all()
    assert history["nps_score"].between(0, 10).all()
    assert set(history["renewed"].unique()) <= {0, 1}
    assert upcoming["days_to_renewal"].between(0, 180).all()


def test_model_beats_random_guessing():
    _, _, model, _ = _small_run()
    assert model.metrics["logistic_auc"] > 0.75
    assert model.metrics["lift_top20"] > 1.5


def test_signals_point_the_right_way():
    _, _, model, _ = _small_run()
    if model.name == "Logistic regression":
        c = model.coefficients
        assert c["seat_utilization"] > 0
        assert c["usage_trend_90d"] > 0
        assert c["sev1_tickets_90d"] < 0
        assert c["champion_left"] < 0


def test_probabilities_and_tiers():
    _, _, _, playbook = _small_run()
    assert playbook["renewal_probability"].between(0, 1).all()
    assert (playbook["churn_risk"] + playbook["renewal_probability"]).round(3).eq(1).all()
    assert set(playbook["risk_tier"]) <= {"High", "Medium", "Low"}
    assert tier(0.6) == "High" and tier(0.3) == "Medium" and tier(0.1) == "Low"


def test_every_risky_account_gets_a_reason_and_action():
    _, _, _, playbook = _small_run()
    risky = playbook[playbook["risk_tier"] != "Low"]
    assert (risky["top_risk_drivers"] != "").all()
    assert (risky["recommended_action"] != "").all()


def test_forecast_adds_up():
    _, upcoming, _, playbook = _small_run()
    fc = forecast(playbook)
    assert fc["renewing_arr"] == upcoming["arr"].sum()
    assert 0 < fc["expected_gross_retention"] < 1
    assert fc["by_tier"]["accounts"].sum() == len(upcoming)


def test_precision_at_top():
    import numpy as np
    y = np.array([0, 0, 1, 1, 1, 1, 1, 1, 1, 1])
    risk = np.array([0.9, 0.8, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1])
    assert precision_at_top(y, risk, share=0.2) == 1.0
