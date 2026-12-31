"""Figures as a person writes them. The brief and the screen use the same functions, so they always agree."""
import math

import pandas as pd


def missing(value) -> bool:
    return value is None or (not isinstance(value, str) and pd.isna(value))


def money(value) -> str:
    if missing(value):
        return "–"
    text = f"${abs(value):,.2f}" if abs(value) < 100 else f"${abs(value):,.0f}"
    return f"-{text}" if value < 0 and round(abs(value), 2) else text


def gain_or_loss(value) -> str:
    return f"a loss of {money(-value)}" if value < 0 else f"a gain of {money(value)}"


def percent(value) -> str:
    return "–" if missing(value) else f"{value:,.0f}%"


def count(value) -> str:
    return "–" if missing(value) else f"{value:,.0f}"


def month(value) -> str:
    return f"{pd.Timestamp(value):%B %Y}"


def payback(paid_back, months_left) -> str:
    if not missing(paid_back):
        return f"paid back in {month(paid_back)}"
    if missing(months_left):
        return "does not pay back at the recent rate"
    months = max(1, math.ceil(months_left))
    return f"not yet paid back, about {months:,} more month{'s' if months != 1 else ''} at the recent rate"
