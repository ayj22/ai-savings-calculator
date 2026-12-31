"""Generated usage for four fictional AI tools, so the calculator can be tried without any real data. None of it is real."""
from __future__ import annotations

import random
from datetime import date, datetime, time, timedelta, timezone

import pandas as pd

from roi.events import clean

# agent -> (weeks live, questions per weekday at start and end, share rated, helpful rate, share answered, tokens in, tokens out,
#           questions)
AGENTS = {
    "Sales data assistant": (26, 30, 160, .30, .84, .94, 2000, 160, [
        "What was retail net revenue by region last quarter?", "How many pairs are on hand right now?",
        "How many retail orders did we get last month?", "Compare retail and wholesale gross margin this year",
        "Show monthly net revenue for boots", "Which 5 wholesale accounts grew the most?", "Weeks of supply by men's shoe size",
        "Why did wholesale fill rate drop in September?", "Which styles should we mark down next month?",
        "Return rate by product category"]),
    "Store policy helper": (22, 40, 180, .22, .79, .91, 1400, 220, [
        "How many days of parental leave do we get?", "Can I carry over unused vacation?", "What is the travel meal limit?",
        "How do I request a new laptop?", "Which holidays does the office close for?", "What is the policy on remote work abroad?",
        "How do I add a dependent to my health plan?", "What is the notice period for managers?",
        "Write an email asking for time off next week", "Tell me a joke"]),
    "Invoice checker": (18, 30, 120, .40, .88, .97, 2600, 180, [
        "Check this invoice against the purchase order", "Flag the duplicate invoice from this supplier",
        "Route this disputed invoice to the right approver", "Fix the tax code on this invoice",
        "Match this credit note to its invoice", "What is the status of this payment?",
        "Why do this supplier's invoices keep failing the match?", "Summarise today's invoice exceptions"]),
    "Meeting notes writer": (14, 14, 8, .18, .55, .85, 5200, 600, [
        "Summarise this meeting transcript", "List the action items from today's call", "Rewrite these notes for the leadership team",
        "Draft a follow-up email from this meeting", "Who agreed to send the forecast?", "Shorten this status update"]),
}


def sample_events(today: date, seed: int = 3) -> pd.DataFrame:
    """The same events every time for the same day, checked like an uploaded file."""
    rng = random.Random(seed)  # synthetic demo data, not security  # nosec B311
    rows: list[dict] = []
    for agent, (weeks, start, end, rated, helpful, answered, tokens_in, tokens_out, questions) in AGENTS.items():
        days = weeks * 7
        for ago in range(days - 1, -1, -1):
            day = today - timedelta(days=ago)
            progress = 1 - ago / days
            if day.weekday() >= 5:
                continue
            for _ in range(max(0, round(rng.gauss(start + (end - start) * progress, 1.5)))):
                status = rng.choices(["answered", "refused", "failed"], [answered, (1 - answered) * .7, (1 - answered) * .3])[0]
                vote = ""
                if rng.random() < rated:
                    vote = "1" if status == "answered" and rng.random() < helpful else "0"
                rows.append({"agent": agent, "event_id": f"{agent}-{len(rows):06d}",
                             "asked_at": datetime.combine(day, time(rng.randrange(8, 19), rng.randrange(60)), timezone.utc).isoformat(),
                             "session": f"s{len(rows)}", "question": rng.choice(questions), "status": status,
                             "follow_up": "1" if rng.random() < 0.22 else "0",
                             "input_tokens": str(round(tokens_in * rng.uniform(0.85, 1.2))),
                             "output_tokens": str(round(tokens_out * rng.uniform(0.7, 1.4))), "helpful": vote})
    return clean(pd.DataFrame(rows)).frame


def sample_questions() -> list[str]:
    return [question for spec in AGENTS.values() for question in spec[-1]]
