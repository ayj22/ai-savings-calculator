import pandas as pd
import pytest

from conftest import make_events
from roi import value


def hours(events, a, scenario="base"):
    return list(value.score(events, a, scenario)["hours"])


def test_a_helpful_answer_saves_discounted_time_less_the_check(plain):
    assert hours(make_events({"helpful": "1"}), plain) == [pytest.approx((20 * 0.5 - 2) / 60)]


def test_an_unhelpful_answer_wastes_the_checking_time(plain):
    assert hours(make_events({"helpful": "0"}), plain) == [pytest.approx(-2 / 60)]


@pytest.mark.parametrize("status", ["refused", "blocked", "failed"])
def test_an_unanswered_question_is_worth_nothing(status, plain):
    assert hours(make_events({"status": status, "helpful": "1"}), plain) == [0]


def test_a_follow_up_counts_a_share_of_the_task(plain):
    assert hours(make_events({"helpful": "1", "follow_up": "1"}), plain) == [pytest.approx((10 * 0.5 - 2) / 60)]


def test_a_task_with_no_time_by_hand_adds_and_costs_nothing(plain):
    assert hours(make_events({"category": "other", "helpful": "0"}, {"category": "unclassified"}), plain) == [0, 0]


def test_an_unrated_answer_uses_the_assumed_rate_until_there_are_ten_ratings(plain):
    few = make_events(*[{"helpful": "1"}] * 9, {})
    assert value.score(few, plain)["success"].iloc[-1] == pytest.approx(0.8)
    enough = make_events(*[{"helpful": "1"}] * 6, *[{"helpful": "0"}] * 4, {})
    assert value.score(enough, plain)["success"].iloc[-1] == pytest.approx(0.6)


def test_each_agent_has_its_own_helpful_rate(plain):
    events = make_events(*[{"helpful": "0"}] * 10, {}, {"agent": "B"})
    assert list(value.score(events, plain)["success"].iloc[-2:]) == [0.0, pytest.approx(0.8)]


def test_scenarios_scale_minutes_and_reuse_but_never_above_all(plain):
    events = make_events({"helpful": "1"})
    assert hours(events, plain, "low") == [pytest.approx((10 * 0.25 - 2) / 60)]
    assert hours(events, plain, "high") == [pytest.approx((40 * 1.0 - 2) / 60)]        # 0.5 x 4 is capped at 1


def test_totals_add_up_by_hand(plain):
    # April has 30 days: the data runs from the 1st to the 15th, so half a month of running cost
    events = make_events({"helpful": "1", "category": "analysis", "input_tokens": "1000000", "output_tokens": "100000"},
                         {"helpful": "1", "category": "analysis", "asked_at": "2026-04-15T10:00:00+00:00"})
    t = value.compute(events, plain).totals
    assert t["hours"] == pytest.approx(2 * (100 * 0.5 - 2) / 60)
    assert t["value"] == pytest.approx(96.0)
    assert (t["model_cost"], t["run_cost"], t["build_cost"]) == (pytest.approx(20.0), pytest.approx(15.0), 100)
    assert t["net"] == pytest.approx(96 - 135) and t["roi_pct"] == pytest.approx(100 * (96 - 135) / 135)
    assert t["cost_per_success"] == pytest.approx(135 / 2) and t["answer_rate_pct"] == 100


def test_a_quiet_month_still_costs_money(plain):
    events = make_events({"asked_at": "2026-04-01T10:00:00+00:00"}, {"asked_at": "2026-06-30T10:00:00+00:00"})
    monthly = value.compute(events, plain).monthly
    assert list(monthly["month"].dt.month) == [4, 5, 6] and list(monthly["run_cost"]) == [30, 30, 30]
    assert list(monthly["build_cost"]) == [100, 0, 0]


def months(*nets, value_each=0.0, run=0.0):
    return pd.DataFrame([{"month": pd.Timestamp(2026, i + 1, 1), "net": n, "value": value_each, "model_cost": 0.0,
                          "run_cost": run, "build_cost": 0.0, "share_of_month": 1.0} for i, n in enumerate(nets)])


def test_payback_is_the_first_month_it_stays_paid():
    assert value.payback(months(-100, 120, -50, 40))["paid_back"] == pd.Timestamp(2026, 4, 1)
    assert value.payback(months(-100, 150, 10))["paid_back"] == pd.Timestamp(2026, 2, 1)
    assert value.payback(months(5, 5))["paid_back"] == pd.Timestamp(2026, 1, 1)


def test_months_left_come_from_the_recent_rate():
    found = value.payback(months(-1000, 100, 100, 100, value_each=150, run=50))
    assert found["paid_back"] is None and found["months_left"] == pytest.approx(7.0)


def test_no_payback_when_value_does_not_cover_running_cost():
    assert value.payback(months(-100, -10, value_each=10, run=20)) == {"paid_back": None, "months_left": None}


def test_agents_add_up_to_the_total(shipped):
    from datetime import date

    from roi import classify, sample
    from roi.config import RECORDED_CATEGORIES
    events = classify.apply(sample.sample_events(date(2026, 11, 27)), classify.load_cache(RECORDED_CATEGORIES))
    r = value.compute(events, shipped)
    assert r.totals["unclassified"] == 0
    for column in ("value", "cost", "net", "hours"):
        assert r.agents[column].sum() == pytest.approx(r.totals[column])
    assert r.categories["value"].sum() == pytest.approx(r.totals["value"])
    low, high = (value.compute(events, shipped, s).totals["net"] for s in ("low", "high"))
    assert low < r.totals["net"] < high


def test_sensitivity_is_ordered_and_points_the_right_way(plain):
    events = make_events(*[{"helpful": "1", "category": "analysis", "input_tokens": "100000"}] * 5)
    swing = value.sensitivity(events, plain).set_index("assumption")
    assert list(swing["swing"]) == sorted(swing["swing"], reverse=True)
    assert swing.loc["Hourly cost", "raised"] > swing.loc["Hourly cost", "lowered"]
    for cost in ("Build cost", "Running cost", "Model prices", "Review minutes"):
        assert swing.loc[cost, "raised"] < swing.loc[cost, "lowered"], cost
    assert plain.agents["A"].build_cost == 100                       # the assumptions themselves are unchanged


def test_nothing_to_measure_is_an_error(plain):
    with pytest.raises(ValueError):
        value.compute(make_events({}).iloc[0:0], plain)


def test_the_quick_sensitivity_equals_the_full_calculation(shipped):
    from datetime import date

    from roi import classify, sample
    events = classify.apply(sample.sample_events(date(2026, 11, 27)), {})
    swing = value.sensitivity(events, shipped).set_index("assumption")
    assert swing.loc["Hourly cost", "raised"] == pytest.approx(value.compute(events, shipped.changed(hourly_cost=shipped.hourly_cost * 1.25)).totals["net"])
    assert swing.loc["Follow-up share", "lowered"] == pytest.approx(value.compute(events, shipped.changed(follow_up_share=shipped.follow_up_share * 0.75)).totals["net"])


def test_the_time_zone_decides_the_month(shipped):
    from roi import pipeline
    events = make_events({"asked_at": "2026-05-01T02:00:00+00:00"}).drop(columns="category")
    assert [str(pipeline.run(events, shipped, (), z).base.monthly["month"].iloc[0])[:7] for z in ("UTC", "US Eastern")] == ["2026-05", "2026-04"]
