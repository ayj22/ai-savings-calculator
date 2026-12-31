"""From usage events and assumptions to the figures, facts and results of every agent."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import pandas as pd

from roi import formats as f
from roi import value
from roi.assumptions import SCENARIOS, Assumptions, load
from roi.claims import Fact
from roi.classify import apply, load_cache
from roi.config import RECORDED_CATEGORIES
from roi.sample import sample_events

NAME = "AI Savings Calculator"
ZONES = {"UTC": "UTC", "US Eastern": "America/New_York", "US Central": "America/Chicago", "US Mountain": "America/Denver", "US Pacific": "America/Los_Angeles",
         "London": "Europe/London", "Berlin": "Europe/Berlin", "India": "Asia/Kolkata"}


@dataclass
class Ledger:
    events: pd.DataFrame               # with the kind of task and how it was found
    assumptions: Assumptions
    low: value.Result
    base: value.Result
    high: value.Result
    swing: pd.DataFrame                # how far each assumption moves the result

    @property
    def agents(self) -> list[str]:
        """The one that costs the most comes first."""
        return list(self.base.agents.sort_values("net")["agent"])


def run(events: pd.DataFrame, a: Assumptions, sorted_now: tuple = (), zone: str = "UTC") -> Ledger:
    """`sorted_now` holds (key, kind) pairs of questions a model has sorted. `zone` decides where a month begins."""
    tagged = apply(events, {**load_cache(RECORDED_CATEGORIES), **dict(sorted_now)})
    tagged["asked_at"] = tagged["asked_at"].dt.tz_convert(ZONES[zone])
    return Ledger(tagged, a, *(value.compute(tagged, a, s) for s in SCENARIOS), value.sensitivity(tagged, a))


def facts(r: Ledger) -> list[Fact]:
    """Every figure an answer or a brief may use."""
    t = r.base.totals
    start, end = r.events["asked_at"].min(), r.events["asked_at"].max()
    top = r.swing.iloc[0]
    out = [Fact(f"All agents together made {f.gain_or_loss(t['net'])}, between {f.money(r.low.totals['net'])} in the low case and {f.money(r.high.totals['net'])} in the high case"),
           Fact(f"The time saved is worth {f.money(t['value'])}, and the agents cost {f.money(t['cost'])}: {f.money(t['build_cost'])} to build, {f.money(t['run_cost'])} to run and {f.money(t['model_cost'])} for the model"),
           Fact(f"People asked {f.count(t['questions'])} questions from {start:%b %-d, %Y} to {end:%b %-d, %Y}, and {f.percent(t['answer_rate_pct'])} got an answer"),
           Fact(f"{f.count(t['hours'])} hours were saved after checking time, and one successful answer cost {f.money(t['cost_per_success'])}")]
    for row in r.base.agents.sort_values("net", ascending=False).to_dict("records"):
        paid = f.payback(row["paid_back"], row["months_left"])
        out.append(Fact(f"{row['agent']} made {f.gain_or_loss(row['net'])}: {f.money(row['value'])} of time saved against {f.money(row['cost'])} of cost. It {'' if paid.startswith('does') else 'has '}{paid}", row["agent"]))
    out.append(Fact(f"“{top['assumption']}” moves the result most: from {f.money(top['lowered'])} to {f.money(top['raised'])} when it is changed by a quarter either way"))
    if t["unclassified"]:
        out.append(Fact(f"{f.count(t['unclassified'])} questions could not be sorted into a kind of task, so no value is counted for them"))
    if r.assumptions.prices_are_examples:
        out.append(Fact("The model prices are examples and still have to be confirmed"))
    return out


def to_table(r: Ledger) -> pd.DataFrame:
    """The figures of every agent in all three cases, as numbers for a spreadsheet."""
    columns = ["agent", "questions", "answer_rate_pct", "hours", "value", "model_cost", "run_cost", "build_cost", "cost", "net", "roi_pct", "cost_per_success", "paid_back", "months_left"]
    parts = []
    for name, result in zip(SCENARIOS, (r.low, r.base, r.high)):
        part = result.agents[columns].copy()
        part["paid_back"] = [None if f.missing(v) else pd.Timestamp(v).strftime("%Y-%m") for v in part["paid_back"]]
        numbers = part.select_dtypes("number").columns
        part[numbers] = part[numbers].round(2)
        parts.append(part.assign(case=name))
    return pd.concat(parts, ignore_index=True)


def self_check() -> tuple[bool, str]:
    """Twenty answers worked out by hand: 90 minutes, half reused, 2 minutes to check, $65 an hour."""
    a = load()
    rows = [{"agent": "Test", "event_id": str(i), "asked_at": pd.Timestamp("2026-04-01T10:00Z") + pd.Timedelta(days=i), "question": "x", "status": "answered", "follow_up": False,
             "input_tokens": 0, "output_tokens": 0, "helpful": 1, "category": "analysis"} for i in range(20)]
    frame = pd.DataFrame(rows).astype({"helpful": "Int64"})
    found, truth = value.compute(frame, a).totals["value"], 20 * (90 * 0.5 - 2) / 60 * 65
    sample = run(sample_events(date(2026, 11, 27)), a)
    adds_up = abs(sample.base.agents["net"].sum() - sample.base.totals["net"]) < 0.01
    return bool(abs(found - truth) < 0.01 and adds_up), f"20 answers worked out by hand are worth {f.money(truth)}, and the ledger says {f.money(found)}"
