"""What to do about one AI agent next year, built from its recent usage and the stated assumptions."""
from __future__ import annotations

from datetime import timedelta

import pandas as pd

from roi import value
from roi.assumptions import Assumptions
from roi.decide import Choice, Decision, Input, Test, share_range
from roi.intake import many

RECENT_DAYS = 56
MONTH = 365 / 12
LEAST_QUESTIONS, LEAST_DAYS = 30, 14               # below this no suggestion is firm
MOST_UNSORTED = 0.2
IMPROVE, GROW = 30_000.0, 40_000.0                  # assumed one-off cost of accuracy work and of opening it to more teams


def build(events: pd.DataFrame, a: Assumptions, agent: str) -> Decision:
    """`events` needs the `category` column, as for value.compute."""
    mine = events[events["agent"] == agent]
    end = events["asked_at"].max()                                 # the end of the file, so an agent nobody uses any more is not judged by its old traffic
    recent = mine[mine["asked_at"] > end - timedelta(days=RECENT_DAYS)]
    days = min(RECENT_DAYS, (end - mine["asked_at"].min()).days + 1)
    asks = len(recent) / days * MONTH
    unused = recent.empty
    if unused:
        recent = mine
    scored = value.score(recent, a)
    answered = scored[scored["status"] == "answered"]
    share = len(answered) / len(recent)
    by_hand = answered["category"].map(a.minutes_by_hand).astype(float) * answered["follow_up"].map({True: a.follow_up_share, False: 1.0}).astype(float)
    minutes = float(by_hand.mean()) if len(answered) else 0.0
    checking = a.review_minutes * float((by_hand > 0).mean()) if len(answered) else 0.0
    model_cost = 0.0 if unused else float(scored["model_cost"].sum()) / days * MONTH
    run = a.costs_for(agent).monthly_run_cost
    votes = mine.loc[(mine["status"] == "answered") & mine["helpful"].notna(), "helpful"].astype(float)
    if len(votes) >= value.MIN_RATED:
        low, mid, high = share_range(float(votes.sum()), len(votes))
        source, strength = f"{len(votes):,} answers rated by users", 3 if len(votes) >= 200 else 2
    else:
        mid = a.helpful_rate_if_unrated
        low, high, source, strength = max(0.0, mid - 0.2), min(1.0, mid + 0.2), "Your assumptions file; too few ratings", 1
    unsorted = float((recent["category"] == "unclassified").mean())
    caution = []
    if unused:
        caution.append(f"Nobody used {agent} in the last {RECENT_DAYS // 7} weeks of the file. Check that its data is complete.")
    elif len(recent) < LEAST_QUESTIONS or days < LEAST_DAYS:
        caution.append(f"There is little to go by: {many(len(recent), 'question')} in {many(days, 'day')}. Wait for {LEAST_QUESTIONS} questions and {LEAST_DAYS} days.")
    if answered.empty:
        caution.append("Not one question was answered, so nothing is known about the time it could save. Find out why first.")
    if unsorted > MOST_UNSORTED:
        caution.append(f"{unsorted:.0%} of its questions could not be sorted into a kind of task, so no value is counted for them.")
    s_low, s_high = a.scenarios["low"], a.scenarios["high"]

    def year(d, use=1.0, helpful=None, running=1.0):
        good = d.helpful if helpful is None else helpful
        saved = (good * d.minutes * d.reuse - checking) / 60 * a.hourly_cost
        return 12 * (asks * use * share * (saved - (1 - good) * d.harm) - run * running - model_cost * use)

    better = lambda d: year(d, 1.1, d.helpful + (1 - d.helpful) * d.improve) - IMPROVE
    return Decision(
        f"roi {agent}", f"Should we keep, improve, grow or stop {agent}?", "Head of Data", "At the quarterly budget review", "over 12 months",
        "Time saved must be worth more than the agent costs, errors included",
        [Input("helpful", "Answers that really help", low, mid, high, "share", source, strength, ceiling=1.0),
         Input("minutes", "Minutes the task takes by hand", minutes * s_low.minutes, minutes, minutes * s_high.minutes, "minutes", "Your assumptions file, for the questions really asked", 1),
         Input("reuse", "Saved time that is really reused", a.realization * s_low.realization, a.realization, min(1.0, a.realization * s_high.realization), "share", "Your assumptions file", 1, ceiling=1.0),
         Input("harm", "Cost of an unhelpful answer", 0.0, 1.0, 4.0, "cents"),
         Input("improve", "Unhelpful answers that accuracy work fixes", 0.15, 0.40, 0.60, "share", ceiling=1.0),
         Input("adopt", "Use after opening it to more teams", 1.1, 1.7, 2.6, "times", floor=1.0)],
        [Choice("keep", "Keep it as it is", lambda d: 0.0),
         Choice("stop", "Switch it off", lambda d: -year(d), 0, 30, "Within a week"),
         Choice("better", "Improve accuracy", lambda d: better(d) - year(d), IMPROVE, 45, "Any month"),
         Choice("grow", "Open it to more teams", lambda d: year(d, d.adopt, running=1.4) - GROW - year(d), GROW, 90, "Any month")],
        [Test("minutes", "Time 30 tasks with and without it", 600, 10), Test("reuse", "Ask 15 users what they did with the time", 300, 5),
         Test("harm", "Trace 10 unhelpful answers to their effect", 700, 10), Test("adopt", "Try it with one more team", 1_500, 30),
         Test("improve", "Fix the 20 most common failures first", 1_200, 14)],
        [("People save less time than they say", {"minutes": -1.8}), ("Unhelpful answers cost more than expected", {"harm": 2.5}), ("New teams barely use it", {"adopt": -2}),
         ("Saved time is not reused", {"reuse": -2})],
        ["Who can use it", "Accuracy work", "Whether it runs"], ["Questions answered", "Time saved", "Unhelpful answers"], "Net value",
        ["Model prices", "staff turnover", "rules on AI use"],
        ["The build cost is already spent, so it does not count here", "People check a sample every week"],
        ["People may lose practice on simple questions.", "More teams means more questions about what a figure means."],
        ["Questions asked per person", "Share of rated answers that helped"], caution)
