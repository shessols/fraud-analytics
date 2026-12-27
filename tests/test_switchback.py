import pandas as pd
import pytest

from fraud_analytics import switchback


def test_simulation_repeats_with_the_same_seed():
    pd.testing.assert_frame_equal(switchback.simulate(seed=4), switchback.simulate(seed=4))


def test_washout_drops_only_the_first_hour():
    hourly = switchback.simulate(days=2)
    kept = switchback.to_blocks(hourly)["orders"].sum()
    assert kept == hourly.loc[hourly["hour_in_block"] > 0, "orders"].sum()


def test_recovers_a_planted_effect():
    r = switchback.analyse(switchback.to_blocks(switchback.simulate(effect=-2.0)))
    assert r.effect == pytest.approx(-2.0, abs=0.3)
    assert r.p_value < 0.01


def test_interval_is_honest_and_the_shortcut_is_not():
    c = switchback.coverage(runs=60)
    assert c["coverage"] >= 0.88
    assert c["naive_coverage"] < c["coverage"]


def test_no_effect_rarely_raises_an_alarm():
    assert switchback.coverage(runs=60, effect=0.0, seed=5000)["power"] <= 0.12


def test_ignoring_carry_over_shrinks_the_effect():
    c = switchback.coverage(runs=40)
    assert abs(c["mean_effect_no_washout"]) < abs(c["mean_effect"])
