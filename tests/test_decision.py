"""The decision about an agent must agree with the value model it is built from."""
from datetime import date
from types import SimpleNamespace

import pytest

from conftest import make_events
from roi import assumptions, classify, decide, decision, sample, value
from roi.config import ASSUMPTIONS_PATH, RECORDED_CATEGORIES

TODAY = date(2026, 9, 30)


@pytest.fixture(scope="module")
def data():
    return classify.apply(sample.sample_events(TODAY), classify.load_cache(RECORDED_CATEGORIES)), assumptions.load(ASSUMPTIONS_PATH)


def usual(d, **changes):
    return SimpleNamespace(**{**{i.key: i.mid for i in d.inputs}, **changes})


def test_a_year_is_worth_what_the_value_model_says_for_recent_weeks(data):
    events, a = data
    for agent in events["agent"].unique():
        mine = events[events["agent"] == agent]
        recent = mine[mine["asked_at"] > mine["asked_at"].max() - decision.timedelta(days=decision.RECENT_DAYS)]
        scored = value.score(recent, a)
        year = (scored["value"].sum() - scored["model_cost"].sum()) * 365 / decision.RECENT_DAYS - 12 * a.costs_for(agent).monthly_run_cost
        d = decision.build(events, a, agent)
        stop = next(c for c in d.choices if c.key == "stop")
        assert -stop.value(usual(d, harm=0.0)) == pytest.approx(year, abs=0.08 * abs(year) + 2_500)


def test_the_agent_that_loses_money_is_switched_off_and_the_best_one_is_not(data):
    events, a = data
    best = {n: decide.solve(decision.build(events, a, n)).best.choice.key for n in events["agent"].unique()}
    assert best["Meeting notes writer"] == "stop" and best["Sales data assistant"] != "stop"


def verdict(events, agent="A"):
    d = decision.build(events, assumptions.load(ASSUMPTIONS_PATH), agent)
    return decide.solve(d).verdict, " ".join(d.caution)


def spread(n, days, **row):
    return [{"asked_at": f"2026-04-01T{10 + i % 9}:00:00+00:00" if days == 1 else f"2026-{4 + (i * days // n) // 28:02d}-{1 + (i * days // n) % 28:02d}T10:00:00+00:00", "event_id": f"{row.get('agent', 'A')}{i}", **row} for i in range(n)]


@pytest.mark.parametrize("rows, said", [
    ([{"status": "refused"}], "1 question in 1 day"), ([{"helpful": "1", "category": "analysis"}], "1 question in 1 day"), (spread(200, 1, helpful="1", category="analysis"), "200 questions in 1 day"),
    (spread(20, 50, helpful="1", category="analysis"), "20 questions in"), (spread(200, 50, status="refused"), "Not one question was answered"), (spread(200, 50, category="unclassified"), "100% of its questions could not be sorted")])
def test_too_little_to_go_by_never_gives_a_firm_answer(rows, said):
    """Version 1 said "Act now" after a single question, and "switch it off" for every file whose questions no model had sorted."""
    word, caution = verdict(make_events(*rows))
    assert said in caution and word not in ("Act now", "Lean this way")


def test_an_agent_nobody_uses_any_more_is_not_judged_by_its_old_traffic():
    old, new = spread(300, 50, helpful="1", category="analysis"), spread(300, 50, agent="B", category="lookup")
    for r in new:
        r["asked_at"] = r["asked_at"].replace("2026-05", "2026-09").replace("2026-04", "2026-08")
    word, caution = verdict(make_events(*old, *new))
    assert "Nobody used A in the last 8 weeks" in caution and word not in ("Act now", "Lean this way")
    assert not verdict(make_events(*old, *new), "B")[1]
