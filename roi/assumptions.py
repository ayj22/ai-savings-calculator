"""The numbers the estimate rests on. They are yours to change; the file holds examples."""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from pathlib import Path

import yaml

from roi.classify import CATEGORIES
from roi.config import ASSUMPTIONS_PATH
from roi.intake import DataError

SCENARIOS = ("low", "base", "high")


class AssumptionError(DataError):
    """What is wrong with the assumptions file."""


@dataclass(frozen=True)
class Costs:
    build_cost: float
    monthly_run_cost: float


@dataclass(frozen=True)
class Scenario:
    minutes: float              # multiplies the minutes a task takes by hand
    realization: float          # multiplies the share of saved time that is really reused


@dataclass(frozen=True)
class Assumptions:
    hourly_cost: float
    realization: float
    review_minutes: float
    follow_up_share: float
    helpful_rate_if_unrated: float
    minutes_by_hand: dict[str, float]
    price_in: float
    price_out: float
    prices_are_examples: bool
    agents: dict[str, Costs]
    default_costs: Costs
    scenarios: dict[str, Scenario]

    def costs_for(self, agent: str) -> Costs:
        return self.agents.get(agent, self.default_costs)

    def changed(self, **values) -> "Assumptions":
        return replace(self, **values)


def _number(value, name: str, low: float = 0, high: float = 1e12) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not low <= value <= high:
        raise AssumptionError(f"{name} must be a number from {low:g} to {high:g}.")
    return float(value)


def parse(data: dict) -> Assumptions:
    try:
        costs = lambda d, name: Costs(_number(d["build_cost"], f"{name}.build_cost"),
                                      _number(d["monthly_run_cost"], f"{name}.monthly_run_cost"))
        minutes = data["minutes_by_hand"]
        wanted = [*CATEGORIES, "unclassified"]
        missing = [c for c in wanted if c not in minutes]
        if missing:
            raise AssumptionError(f"minutes_by_hand is missing: {', '.join(missing)}.")
        scenarios = {name: Scenario(_number(data["scenarios"][name]["minutes"], f"scenarios.{name}.minutes", 0, 10),
                                    _number(data["scenarios"][name]["realization"], f"scenarios.{name}.realization", 0, 10))
                     for name in SCENARIOS}
        return Assumptions(
            hourly_cost=_number(data["hourly_cost"], "hourly_cost"),
            realization=_number(data["realization"], "realization", 0, 1),
            review_minutes=_number(data["review_minutes"], "review_minutes", 0, 600),
            follow_up_share=_number(data["follow_up_share"], "follow_up_share", 0, 1),
            helpful_rate_if_unrated=_number(data["helpful_rate_if_unrated"], "helpful_rate_if_unrated", 0, 1),
            minutes_by_hand={c: _number(minutes[c], f"minutes_by_hand.{c}", 0, 10_000) for c in wanted},
            price_in=_number(data["model_price_per_million_tokens"]["input"], "model price (input)"),
            price_out=_number(data["model_price_per_million_tokens"]["output"], "model price (output)"),
            prices_are_examples=bool(data.get("prices_are_examples", False)),
            agents={str(k): costs(v, f"agents.{k}") for k, v in (data.get("agents") or {}).items()},
            default_costs=costs(data["default_agent"], "default_agent"),
            scenarios=scenarios)
    except (KeyError, TypeError, AttributeError) as exc:
        raise AssumptionError(f"The assumptions file is incomplete or badly shaped (near {exc}).") from exc


def load(source: Path | str | bytes = ASSUMPTIONS_PATH) -> Assumptions:
    """From a path, or from the content of an uploaded file."""
    try:
        raw = source.read_bytes() if isinstance(source, Path) else source
        if len(raw) > 100_000:
            raise AssumptionError("The assumptions file is too large. It should hold a few dozen lines.")
        text = raw.decode("utf-8-sig") if isinstance(raw, bytes) else raw
        return parse(yaml.safe_load(text))
    except UnicodeDecodeError as exc:
        raise AssumptionError("The assumptions file is not plain text.") from exc
    except (OSError, yaml.YAMLError, RecursionError) as exc:
        raise AssumptionError("The assumptions file could not be read as YAML.") from exc


def to_yaml(a: Assumptions) -> str:
    """The assumptions as they stand now, in the form `load` reads."""
    costs = lambda c: {"build_cost": c.build_cost, "monthly_run_cost": c.monthly_run_cost}
    data = {name: getattr(a, name) for name in ("hourly_cost", "realization", "review_minutes", "follow_up_share", "helpful_rate_if_unrated", "minutes_by_hand", "prices_are_examples")}
    data |= {"model_price_per_million_tokens": {"input": a.price_in, "output": a.price_out}, "agents": {n: costs(c) for n, c in a.agents.items()}, "default_agent": costs(a.default_costs),
             "scenarios": {n: {"minutes": s.minutes, "realization": s.realization} for n, s in a.scenarios.items()}}
    return yaml.safe_dump(data, sort_keys=False, allow_unicode=True)
