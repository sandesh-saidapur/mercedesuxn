import numpy as np
import pytest
from scipy.stats import fisher_exact

from navradar import watch

SIGNALS = ["broken", "other"]


def test_one_country_equals_fisher():
    ours = watch.stratified_p(np.array([100]), np.array([9]), np.array([300]), np.array([6]))
    fisher = fisher_exact([[9, 91], [6, 294]], alternative="greater")[1]
    assert ours == pytest.approx(fisher)


def test_country_mix_alone_is_no_evidence():
    # Country A always complains in 40 % of reviews, B in 2 %. Only the mix changes.
    p = watch.stratified_p(np.array([200, 50]), np.array([80, 1]), np.array([50, 200]), np.array([20, 4]))
    pooled = fisher_exact([[81, 169], [24, 226]], alternative="greater")[1]
    assert pooled < 0.001 < 0.3 < p


def test_benjamini_hochberg_known_values():
    q = watch.benjamini_hochberg(np.array([0.01, 0.04, 0.03, 0.5]))
    assert q == pytest.approx([0.04, 0.16 / 3, 0.16 / 3, 0.5])


def test_release_watch_finds_the_broken_release(make_reviews):
    df = make_reviews({"1.0": 0.02, "1.1": 0.02, "1.2": 0.02, "1.3": 0.02, "1.4": 0.15, "1.5": 0.02})
    history = watch.backtest(watch.release_pairs(df), SIGNALS)
    alerts = history[history.alert]
    assert list(alerts.period) == ["1.4"]
    assert list(alerts.signal) == ["broken"]


def test_weekly_watch_finds_a_jump_inside_one_version(make_reviews):
    df = make_reviews({f"1.{i}": 0.02 for i in range(12)})
    df["version"] = "1.0"
    late = df.date >= "2025-11-01"
    df.loc[late, "broken"] = (np.arange(late.sum()) % 6 == 0).astype(int)
    assert watch.release_pairs(df) == []
    found = watch.episodes(watch.backtest(watch.weekly_pairs(df), SIGNALS), gap=4)
    first = found[found.signal == "broken"].iloc[0]
    assert "2025-11-03" <= first.first_alert <= "2025-11-24"


def test_no_check_uses_reviews_from_the_future(make_reviews):
    df = make_reviews({f"1.{i}": 0.05 for i in range(10)})
    for monday, first, new, old in watch.weekly_pairs(df):
        assert f"{new.date.max():%Y-%m-%d}" < monday
        assert old.date.max() < first <= new.date.min()


def test_episodes_join_neighbouring_alerts(make_reviews):
    df = make_reviews({f"1.{i}": 0.02 for i in range(9)})
    history = watch.backtest(watch.weekly_pairs(df), ["broken"]).iloc[:8].copy()
    history["alert"] = [True, False, True, False, False, False, False, True]
    assert len(watch.episodes(history, gap=1)) == 3
    assert len(watch.episodes(history, gap=4)) == 2


def test_false_alarms_stay_rare_without_a_change(make_reviews):
    df = make_reviews({f"1.{i}": 0.05 for i in range(10)})
    assert watch.false_alarms(df, SIGNALS, watch.release_pairs, shuffles=20)["per_check"] < 0.12


def test_more_reviews_detect_more():
    few, many = (watch.detection_chance(0.01, 3, n, signals=13) for n in (150, 3000))
    assert few < 0.4 < 0.95 < many
