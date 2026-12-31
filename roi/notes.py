"""What each figure and section on the screen is, why it matters and how it helps, and the answers to questions about the app itself."""
from __future__ import annotations

import re

from roi import formats as f
from roi import shell
from roi.explain import md
from roi.pipeline import Ledger, facts

PROBLEM = "Teams start using AI tools and cannot say whether they are worth what they cost."

NOTES = {
    "Key assumptions": ("The values you believe, used in every figure.", "The result is an estimate, so it is only as good as these.", "Change one and see whether the answer still holds."),
    "Cost of an hour": ("What an hour of staff time costs the company.", "It turns saved time into money.", "Ask Finance for the figure they accept."),
    "Saved time really reused": ("Share of saved time that goes into other useful work.", "Time saved and then wasted is worth nothing.", "Keep it low unless you can show the reuse."),
    "Minutes to check an answer": ("Time a person spends checking each answer.", "It is a hidden cost of every AI agent.", "Raise it to see when checking eats the benefit."),
    "Time zone for months": ("Where a new month begins.", "A question asked late in the evening can belong to another month elsewhere.", "Pick the zone your finance team closes its months in."),
    "Minutes by hand": ("How long each kind of task takes a person without the agent.", "It is the largest part of the value, and it is assumed, not measured.", "Time a few real tasks and put your own minutes in."),
    "Cost of each agent": ("What each agent cost to build and costs each month.", "Without the full cost, any agent looks good.", "Enter your own figures here."),
    "Estimated net value": ("Value of the time saved, minus all costs.", "It answers whether the agents pay for themselves.", "Look at the low case before you promise it to anyone."),
    "Return on investment": ("Net value as a share of what was spent.", "It lets you compare agents of different sizes.", "Below zero means it costs more than it brings."),
    "Payback": ("When the total value covers the total cost.", "A long wait means the money may be better used elsewhere.", "Use it to plan the next budget review."),
    "Hours saved": ("Hours saved after checking time and unused time are taken off.", "Raw hours saved are always too high.", "Compare it with the size of the team."),
    "Cost per successful answer": ("All cost divided by the answers that worked.", "A cheap agent that often fails is not cheap.", "Compare it with the cost of a person doing the task."),
    "Answer rate": ("Share of questions that got an answer.", "People stop using an agent that often says no.", "If it is low, add the missing data or definitions."),
    "Running total: value minus all cost": ("Value so far minus cost so far, month by month.", "It shows when the agents started to pay back.", "The month the bars rise above zero is the payback month."),
    "By agent": ("The same result for each agent.", "A good total can hide one agent that loses money.", "Decide agent by agent: grow, improve or stop."),
    "Value by kind of task": ("Which kinds of question bring the value.", "Most of the value usually comes from a few tasks.", "Train people on the tasks at the top."),
    "What moves the answer": ("How the result changes when each assumption moves by a quarter.", "One or two assumptions decide everything.", "Check the longest bar first."),
}
ABOUT = {
    "data": "It needs one row for each question put to an AI agent: agent, event_id, asked_at, question and status. Follow-up, tokens and the person's rating make it more exact. Put all agents into one file. The tab “Your data” has a sample file, and a file with your own assumptions can be sent there too.",
    "method": "Each question is put into a kind of task, because the time it saves depends on it. Value is the minutes the task takes by hand, times the share of answers that help, times the share of saved time that is reused, less the time to check the answer. Costs are the model, the running cost and the build cost.",
    "accuracy": shell.accuracy("On labelled questions and generated agents with known answers, the scores are:"),
    "limits": "Time saved is assumed, not measured. One number of minutes for each kind of task hides that some take much longer. Better decisions, fewer errors and the work of risk reviews are not counted. An agent with under 30 questions or 14 days gets no firm suggestion.",
    "tools": "Python with pandas for the ledger, Altair for the charts and Streamlit for the page. The OpenAI API can sort the questions when a key is set. Without a key, built-in rules sort them.",
    "start": "Open the tab Assumptions first and put in what an hour costs you. Then pick an agent under “Decide about” on the tab Decide.",
}


def tip(name: str) -> str:
    """For the `help` of a Streamlit element."""
    return md(NOTES[name])


def own(r: Ledger) -> list[tuple]:
    """Answers to questions only this app gets."""
    known = facts(r)
    rows = r.base.agents.sort_values("net").to_dict("records")
    of = {x.about: x.text + "." for x in known if x.about}

    def agent(q: str) -> str | None:
        named = [n for n in of if re.search(rf"\b{re.escape(n.lower())}\b", q)]
        return " ".join(of[n] for n in named) if named and not re.search(r"\b(should|stop|switch)\b", q) else None

    losing = [x for x in rows if x["net"] < 0]
    worst = (" ".join(of[x["agent"]] for x in losing) if losing else "No agent is at a loss so far.")
    paid = " ".join(f"{x['agent']}: {f.payback(x['paid_back'], x['months_left'])}." for x in rows)
    top = r.swing.iloc[0]
    kinds = r.base.categories.head(3)
    return [
        (r".", agent),
        (r"los(e|es|ing)|worst|not worth|waste|unprofitable|below zero", worst),
        (r"(best|most valuable|strongest|top) (ai )?agent|agent.*(best|most)|which agent", of[rows[-1]["agent"]] + (f" The weakest is {rows[0]['agent']}." if len(rows) > 1 else "")),
        (r"pay ?back|pay for (itself|themselves)|break ?even|worth (it|the money)", paid),
        (r"moves? (the answer|it|the result)|most sensitive|which assumption|matters? most", f"“{top['assumption']}” moves the result most: from {f.money(top['lowered'])} to {f.money(top['raised'])} when it is changed by a quarter either way."),
        (r"kinds? of (task|question)|which tasks?|what do people ask", "The most value comes from " + ", ".join(f"{k.category} ({f.money(k.value)})" for k in kinds.itertuples()) + "."),
        (r"\bhours?\b.*\bsav|\btime\b.*\bsav|sav\w* (time|hours)", known[3].text + ". " + known[1].text + "."),
        (r"how much.*(cost|spend|spent)|total cost|what do(es)? (they|it) cost", known[1].text + "."),
    ]
