"""The value model, in plain Python so every figure can be traced. Definitions are in docs/MODEL.md.

For each question:
  success   = 1 rated helpful, 0 rated not helpful or not answered, the agent's helpful rate when unrated
  by hand   = minutes for its kind of task (a follow-up counts only a share)
  minutes   = success x by hand x realization - review, for answered questions; 0 otherwise
              (only the saved time is discounted by realization; time spent checking an answer is charged in full)
  value     = minutes / 60 x hourly cost
Costs are model tokens, the monthly running cost (part months pro rata) and the one-off build cost in the first month."""
from __future__ import annotations

import calendar
from dataclasses import dataclass, replace

import pandas as pd

from roi.assumptions import Assumptions

MIN_RATED = 10
RECENT_MONTHS = 3
CHANGE = 0.25          # sensitivity: each assumption moved down and up by this share


@dataclass
class Result:
    scenario: str
    totals: dict
    monthly: pd.DataFrame        # month, agent, value, model_cost, run_cost, build_cost, net, share_of_month
    agents: pd.DataFrame         # one row per agent
    categories: pd.DataFrame     # one row per kind of task
    detail: pd.DataFrame         # the events with success, hours and value


def _ratio(top: float, bottom: float) -> float | None:
    return top / bottom if bottom > 0 else None


def helpful_rates(events: pd.DataFrame, fallback: float) -> dict[str, float]:
    rated = events[(events["status"] == "answered") & events["helpful"].notna()]
    stats = rated.groupby("agent")["helpful"].agg(["mean", "size"])
    return {agent: float(stats.loc[agent, "mean"]) if agent in stats.index and stats.loc[agent, "size"] >= MIN_RATED else fallback
            for agent in events["agent"].unique()}


def score(events: pd.DataFrame, a: Assumptions, scenario: str = "base") -> pd.DataFrame:
    """The events with success, saved hours, value and model cost. Needs a `category` column."""
    s = a.scenarios[scenario]
    realization = min(1.0, a.realization * s.realization)
    rates = helpful_rates(events, a.helpful_rate_if_unrated)
    answered = events["status"] == "answered"
    rate = events["agent"].map(rates).astype(float)
    success = events["helpful"].astype("Float64").fillna(rate).astype(float).where(answered, 0.0)
    by_hand = events["category"].map(a.minutes_by_hand).astype(float) * s.minutes
    by_hand = by_hand.where(~events["follow_up"], by_hand * a.follow_up_share)
    # a task that takes no time by hand has no value to gain, and checking it is not charged either
    review = a.review_minutes * (by_hand > 0)
    hours = ((success * by_hand * realization - review) / 60).where(answered, 0.0)
    cost = (events["input_tokens"] * a.price_in + events["output_tokens"] * a.price_out) / 1e6
    return events.assign(success=success, hours=hours, value=hours * a.hourly_cost, model_cost=cost)


def _monthly(detail: pd.DataFrame, a: Assumptions) -> pd.DataFrame:
    last_day = detail["asked_at"].max().date()
    rows = []
    for agent, mine in detail.groupby("agent", sort=True):
        first_day = mine["asked_at"].min().date()
        costs = a.costs_for(agent)
        by_month = mine.groupby("month")[["value", "model_cost", "hours", "success"]].sum()
        # every month from the agent's first question to the end of the data: a quiet month still costs money
        for month in pd.period_range(mine["month"].min(), detail["month"].max(), freq="M"):
            days = calendar.monthrange(month.year, month.month)[1]
            start = first_day.day if (month.year, month.month) == (first_day.year, first_day.month) else 1
            end = last_day.day if (month.year, month.month) == (last_day.year, last_day.month) else days
            share = (end - start + 1) / days
            found = by_month.loc[month] if month in by_month.index else None
            value, model_cost, hours, successes = (0.0, 0.0, 0.0, 0.0) if found is None else (
                float(found["value"]), float(found["model_cost"]), float(found["hours"]), float(found["success"]))
            run = costs.monthly_run_cost * share
            build = costs.build_cost if month == mine["month"].min() else 0.0
            rows.append({"month": month.to_timestamp(), "agent": agent, "value": value, "hours": hours, "successes": successes,
                         "model_cost": model_cost, "run_cost": run, "build_cost": build,
                         "net": value - model_cost - run - build, "share_of_month": share})
    return pd.DataFrame(rows)


def payback(monthly: pd.DataFrame) -> dict:
    """When the running total of value minus all cost reaches zero.

    {"paid_back": first month it did and stayed there, or None,
     "months_left": estimate at the recent monthly rate when not yet paid back; None when the rate is not positive}"""
    by_month = monthly.groupby("month")[["value", "model_cost", "run_cost", "build_cost", "net", "share_of_month"]].agg(
        {"value": "sum", "model_cost": "sum", "run_cost": "sum", "build_cost": "sum", "net": "sum", "share_of_month": "max"})
    running = by_month["net"].cumsum()
    if running.iloc[-1] >= 0:
        negative = running[running < 0]
        after = running.index if negative.empty else running.index[running.index > negative.index[-1]]
        return {"paid_back": after[0], "months_left": 0.0}
    recent = by_month.tail(RECENT_MONTHS)
    rate = (recent["value"] - recent["model_cost"] - recent["run_cost"]).sum() / recent["share_of_month"].sum()
    return {"paid_back": None, "months_left": float(-running.iloc[-1] / rate) if rate > 0 else None}


def _totals(detail: pd.DataFrame, monthly: pd.DataFrame) -> dict:
    value = float(monthly["value"].sum())
    model_cost, run_cost, build = (float(monthly[c].sum()) for c in ("model_cost", "run_cost", "build_cost"))
    cost = model_cost + run_cost + build
    successes = float(monthly["successes"].sum())
    return {"questions": int(len(detail)), "successes": successes, "hours": float(monthly["hours"].sum()), "value": value,
            "model_cost": model_cost, "run_cost": run_cost, "build_cost": build, "cost": cost, "net": value - cost,
            "roi_pct": None if cost <= 0 else 100 * (value - cost) / cost,
            "cost_per_success": _ratio(cost, successes),
            "answer_rate_pct": 100 * float((detail["status"] == "answered").mean()),
            "unclassified": int((detail["category"] == "unclassified").sum()),
            **payback(monthly)}


def compute(events: pd.DataFrame, a: Assumptions, scenario: str = "base") -> Result:
    if events.empty:
        raise ValueError("There are no events to measure.")
    detail = score(events, a, scenario)
    detail["month"] = detail["asked_at"].dt.tz_localize(None).dt.to_period("M")          # on the wall clock of the chosen time zone
    monthly = _monthly(detail, a)
    agents = pd.DataFrame([{"agent": agent, **_totals(mine, monthly[monthly["agent"] == agent])}
                           for agent, mine in detail.groupby("agent", sort=True)])
    categories = (detail.groupby("category").agg(questions=("event_id", "size"), successes=("success", "sum"),
                                                  hours=("hours", "sum"), value=("value", "sum"))
                  .reset_index().sort_values("value", ascending=False, ignore_index=True))
    return Result(scenario, _totals(detail, monthly), monthly, agents, categories, detail)


def sensitivity(events: pd.DataFrame, a: Assumptions, scenario: str = "base") -> pd.DataFrame:
    """How far net value moves when one assumption at a time is lowered and raised, largest effect first."""
    clip = lambda v: min(1.0, v)
    # months in use do not depend on any assumption, so they are counted once
    months = compute(events, a, scenario).monthly.groupby("agent")["share_of_month"].sum()

    def net(changed: Assumptions) -> float:
        scored = score(events, changed, scenario)
        return float((scored["value"] - scored["model_cost"]).sum()) - sum(changed.costs_for(n).monthly_run_cost * m + changed.costs_for(n).build_cost for n, m in months.items())

    def costs(f: float, field: str) -> dict:
        scaled = lambda c: replace(c, **{field: getattr(c, field) * f})
        return {"agents": {name: scaled(c) for name, c in a.agents.items()}, "default_costs": scaled(a.default_costs)}
    changes = {
        "Hourly cost": lambda f: {"hourly_cost": a.hourly_cost * f},
        "Share of saved time reused": lambda f: {"realization": clip(a.realization * f)},
        "Minutes by hand": lambda f: {"minutes_by_hand": {k: v * f for k, v in a.minutes_by_hand.items()}},
        "Review minutes": lambda f: {"review_minutes": a.review_minutes * f},
        "Follow-up share": lambda f: {"follow_up_share": clip(a.follow_up_share * f)},
        "Model prices": lambda f: {"price_in": a.price_in * f, "price_out": a.price_out * f},
        "Running cost": lambda f: costs(f, "monthly_run_cost"),
        "Build cost": lambda f: costs(f, "build_cost"),
    }
    rows = []
    for name, change in changes.items():
        low, high = (net(a.changed(**change(f))) for f in (1 - CHANGE, 1 + CHANGE))
        rows.append({"assumption": name, "lowered": low, "raised": high, "swing": abs(high - low)})
    return pd.DataFrame(rows).sort_values("swing", ascending=False, ignore_index=True)
