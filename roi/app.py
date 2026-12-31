"""Streamlit app: `make app`."""
from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import altair as alt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from roi import assumptions, board, charts, classify, decision, events, look, pipeline, shell  # noqa: E402
from roi import formats as f  # noqa: E402
from roi.assumptions import Assumptions, Costs  # noqa: E402
from roi.config import local_categories  # noqa: E402
from roi.intake import many, to_csv  # noqa: E402
from roi.llm import ModelError  # noqa: E402
from roi.notes import ABOUT, NOTES, PROBLEM, own, tip  # noqa: E402
from roi.sample import sample_events  # noqa: E402

ZERO = "datum.value === 0 ? '$0' : datum.label"
GAIN, LOSS = charts.ORANGE, charts.NAVY
PER_CLICK = 1_000                  # new questions sent for sorting with one click
MOST_AGENTS = 12                   # agents whose costs are fields on the page; the others come from the assumptions file
APP = shell.App(pipeline.NAME, "receipt_long", "Do our AI tools save more than they cost? Keep, improve, grow or stop each one.", PROBLEM, NOTES, ABOUT, events.COLUMNS, events.clean, 1,
                "Put all agents into one file.", ("What should we do?", "Which agent loses money?", "When do they pay back?", "What moves the answer most?"), "usage CSV")
shell.begin(APP)
sample = st.cache_data(sample_events, max_entries=2)
run = shell.kept(pipeline.run, "Adding up the ledger…")


# ---------- assumptions ----------

def start_again() -> None:
    st.session_state["assumed"] = st.session_state.get("assumed", 0) + 1


def given() -> tuple[Assumptions, str]:
    """The assumptions file sent on “Your data”, or the examples, and a key that changes with it."""
    sent = st.session_state.get("assumptions")
    again = st.session_state.get("assumed", 0)
    return (assumptions.load(sent.getvalue()), f"{sent.file_id}|{again}") if sent else (assumptions.load(), f"own|{again}")


def assume(agents: list[str]) -> tuple[Assumptions, str]:
    """The fields are always drawn, so they keep their values when another tab is open."""
    a, key = given()
    st.header("Key assumptions", help=tip("Key assumptions"), anchor=False)
    st.caption("Every figure rests on these. They are examples until you put in your own.")
    one, two, three, four = st.columns(4, gap="medium", vertical_alignment="bottom")
    hourly = one.number_input("Cost of an hour ($)", 0.0, 100_000.0, min(a.hourly_cost, 100_000.0), 5.0, format="%.0f", key=f"{key}|hourly", help=tip("Cost of an hour"))
    reuse = two.slider("Saved time really reused", 0, 100, round(100 * a.realization), 5, format="%d%%", key=f"{key}|reuse", help=tip("Saved time really reused"))
    review = three.slider("Minutes to check an answer", 0.0, 15.0, min(15.0, a.review_minutes), 0.5, key=f"{key}|review", help=tip("Minutes to check an answer"))
    zone = four.selectbox("Time zone for months", list(pipeline.ZONES), key="zone", help=tip("Time zone for months"))
    st.header("Minutes by hand", help=tip("Minutes by hand"), anchor=False)
    kinds = [k for k in classify.CATEGORIES if k != "other"]
    minutes = dict(a.minutes_by_hand)
    for place, kind in zip(st.columns(len(kinds), gap="small"), kinds):
        minutes[kind] = place.number_input(kind.capitalize(), 0.0, 10_000.0, a.minutes_by_hand[kind], 1.0, format="%.0f", key=f"{key}|minutes|{kind}", help=classify.CATEGORIES[kind])
    st.header("Cost of each agent", help=tip("Cost of each agent"), anchor=False)
    costs = {}
    for i in range(0, min(len(agents), MOST_AGENTS), 2):
        for place, name in zip(st.columns(2, gap="large"), agents[i:min(i + 2, MOST_AGENTS)]):
            now = a.costs_for(name)
            with place:
                left, right = st.columns(2, gap="small")
                costs[name] = Costs(left.number_input(look.md(f"{name}: to build ($)"), 0.0, 1e12, now.build_cost, 500.0, format="%.0f", key=f"{key}|build|{name}"),
                                    right.number_input(look.md(f"{name}: each month ($)"), 0.0, 1e12, now.monthly_run_cost, 50.0, format="%.0f", key=f"{key}|month|{name}"))
    if len(agents) > MOST_AGENTS:
        st.caption(f"The costs of the other {len(agents) - MOST_AGENTS} agents come from the assumptions file, which you can send on the tab “Your data”.")
    changed = a.changed(hourly_cost=float(hourly), realization=reuse / 100, review_minutes=float(review), minutes_by_hand=minutes, agents={**a.agents, **costs})
    with st.container(horizontal=True, gap="small"):
        st.button("Back to the values of the file", key="start-again", on_click=start_again, icon=":material/undo:")
        st.download_button("Download these assumptions", lambda: assumptions.to_yaml(changed), "assumptions.yaml", "text/yaml", icon=":material/download:")
    return changed, zone


# ---------- the kind of each question ----------

def remembered() -> dict[str, str]:
    """Kinds a model has found: in this visit, and on your own computer also in earlier ones."""
    return {**({} if board.shared_copy() else classify.load_cache(local_categories())), **st.session_state.get("kinds", {})}


def sort_with_model(left: list[str]) -> None:
    connected = shell.model()
    batch = left[:PER_CLICK]
    st.caption("It sends the text of the questions to the OpenAI API. Email addresses and card, phone and long numbers are taken out first. Names cannot be recognised.")
    if not st.button(f"Sort {len(batch):,} different questions with the OpenAI API", key="sort", icon=":material/category:"):
        return
    kinds: dict[str, str] = {}
    try:
        with st.spinner("Sorting…"):
            classify.classify(batch, connected, kinds)
    except ModelError as exc:
        st.session_state["sort-note"] = str(exc)
    if kinds:                                                           # keep what was paid for, also after an error
        st.session_state["kinds"] = {**st.session_state.get("kinds", {}), **kinds}
        if not board.shared_copy():
            try:
                classify.save_cache(local_categories(), remembered())
            except OSError:
                st.session_state["sort-note"] = "The kinds could not be saved on this computer, so they are kept for this visit only."
    st.rerun()


# ---------- the tabs ----------

def payback_words(t: dict) -> tuple[str, str]:
    if not f.missing(t["paid_back"]):
        return f.month(t["paid_back"]), "the total has stayed above zero since"
    if f.missing(t["months_left"]):
        return "Not at this rate", "a month costs more than it brings"
    return f"{many(max(1, round(t['months_left'])), 'month')} to go", "at the rate of the last 3 months"


def decide(r: pipeline.Ledger):
    t = r.base.totals
    word, small = payback_words(t)
    with top:
        look.cards([("Estimated net value", f.money(t["net"]), f"low case {f.money(r.low.totals['net'])}, high case {f.money(r.high.totals['net'])}"),
                ("Cost per successful answer", f.money(t["cost_per_success"]) if t["cost_per_success"] is not None else "None yet", f"{f.count(t['questions'])} questions asked"),
                ("Return on investment", f.percent(t["roi_pct"]) if t["roi_pct"] is not None else "No cost", f"{f.money(t['value'])} of time saved, {f.money(t['cost'])} of cost"),
                ("Payback", word, small)], tip)
    net = dict(zip(r.base.agents["agent"], r.base.agents["net"]))
    agent = st.selectbox("Decide about", r.agents, format_func=lambda n: f"{n} ({f.money(net[n])} so far)", key="subject")
    return board.board(decision.build(r.events, r.assumptions, agent))


def signed(rows: pd.DataFrame, name: str, title: str, upright: bool) -> alt.LayerChart:
    """Bars on both sides of zero. The colour shows gain or loss, and so do the side and the written figure."""
    rows = rows.assign(shown=[f.money(v) for v in rows["net"]], result=["Gain" if v >= 0 else "Loss" for v in rows["net"]])
    low, high = min(0.0, float(rows["net"].min())), max(0.0, float(rows["net"].max()))
    room = 0.25 * ((high - low) or 1.0)
    scale = alt.Scale(domain=[low - (room if low < 0 else 0), high + (room if high > 0 else 0)], nice=False)
    amount = dict(axis=charts.axis(None if upright else title, format="$~s", labelExpr=ZERO, tickCount=5), scale=scale)
    along = (alt.X if upright else alt.Y)(f"{name}:N", sort=list(rows[name]), axis=charts.names(150, labelOverlap=True) if upright else charts.names(150))
    base = alt.Chart(rows).encode(**{"x" if upright else "y": along}, tooltip=[alt.Tooltip(f"{name}:N", title="Name"), alt.Tooltip("shown:N", title=title)])
    end = "y" if upright else "x"
    size = {"size": 34} if upright else {"height": 20}
    bar = base.mark_bar(cornerRadiusEnd=4, **size).encode(**{end: (alt.Y if upright else alt.X)("net:Q", **amount)},
                                                          color=alt.Color("result:N", scale=alt.Scale(domain=["Gain", "Loss"], range=[GAIN, LOSS]), legend=None))
    marks = [bar]
    for sign, test in ((1, "datum.net >= 0"), (-1, "datum.net < 0")):
        place = {"dy": -9 * sign} if upright else {"dx": 6 * sign, "align": "left" if sign > 0 else "right"}
        marks.append(base.transform_filter(test).mark_text(**place, **charts.text(fontSize=11 if upright else 13, fontWeight=600)).encode(**{end: f"net:Q"}, text="shown:N"))
    return alt.layer(*marks).properties(height=300 if upright else 44 * len(rows) + 46)


def moves(swing: pd.DataFrame, net: float) -> alt.LayerChart:
    rows = swing.assign(from_=swing[["lowered", "raised"]].min(axis=1), to=swing[["lowered", "raised"]].max(axis=1), a=swing["lowered"].map(f.money), b=swing["raised"].map(f.money))
    bar = alt.Chart(rows).mark_bar(color=charts.GREY, height=18, cornerRadius=4).encode(
        y=alt.Y("assumption:N", sort=list(rows["assumption"]), axis=charts.names(190)), x=alt.X("from_:Q", axis=charts.axis("Net value", format="$~s", labelExpr=ZERO, tickCount=4)), x2="to:Q",
        color=alt.condition(alt.datum.assumption == rows["assumption"].iloc[0], alt.value(charts.ORANGE), alt.value(charts.GREY)),
        tooltip=[alt.Tooltip("assumption:N", title="Assumption"), alt.Tooltip("a:N", title="A quarter lower"), alt.Tooltip("b:N", title="A quarter higher")])
    now = alt.Chart(pd.DataFrame({"net": [net]})).mark_rule(color=charts.INK, strokeDash=[4, 3]).encode(x="net:Q")
    return (bar + now).properties(height=34 * len(rows) + 46)


def explore(r: pipeline.Ledger) -> None:
    base = r.base
    st.header("Running total: value minus all cost", help=tip("Running total: value minus all cost"), anchor=False)
    look.legend(("Gain", GAIN), ("Loss", LOSS))
    running = base.monthly.groupby("month", as_index=False)["net"].sum().assign(net=lambda x: x["net"].cumsum()).tail(12)
    running["when"] = running["month"].dt.strftime("%b %Y")
    st.altair_chart(signed(running, "when", "Total so far", True), width="stretch", alt="Total value minus all cost, month by month")
    st.header("By agent", help=tip("By agent"), anchor=False)
    ranked = base.agents.sort_values("net", ascending=False)
    look.table(("Agent", "Net value", "Time saved", "Cost", "Return", "Questions", "Answered", "Hours saved", "Payback"), [
        [f"<b>{look.e(x['agent'])}</b>", f.money(x["net"]), f.money(x["value"]), f.money(x["cost"]), f.percent(x["roi_pct"]), f.count(x["questions"]), f.percent(x["answer_rate_pct"]), f.count(x["hours"]),
         look.e(payback_words(x)[0])] for x in ranked.to_dict("records")], numeric=(1, 2, 3, 4, 5, 6, 7))
    st.download_button("Download the figures", lambda: to_csv(pipeline.to_table(r)), "agent-roi.csv", "text/csv", icon=":material/download:")
    left, right = look.pair("why", (1, 1))
    with left:
        st.header("Value by kind of task", help=tip("Value by kind of task"), anchor=False)
        kinds = base.categories.assign(kind=base.categories["category"].replace(classify.UNCLASSIFIED, "not sorted").str.capitalize())
        st.altair_chart(charts.bars(kinds, "value", "kind", "Value of the time saved", "$,.0f", limit=110), width="stretch", alt="Value of the time saved for each kind of task")
        count = r.events["sorted_by"].value_counts()
        st.caption(f"Sorted by the model: {count.get('model', 0):,}. By built-in rules: {count.get('rules', 0):,}. Not sorted, so without value: {count.get('nothing', 0):,}.")
        todo = classify.waiting(r.events)
        if note := st.session_state.pop("sort-note", ""):
            st.warning(look.md(note))
        if todo and shell.model():
            sort_with_model(todo)
        elif todo:
            st.caption("With an OpenAI key, a language model can sort them. It gets more of them right than the rules.")
    with right:
        st.header("What moves the answer", help=tip("What moves the answer"), anchor=False)
        st.altair_chart(moves(r.swing, base.totals["net"]), width="stretch", alt="How far each assumption moves the net value")
        st.caption("Each assumption a quarter lower and higher. The dashed line is today's result.")
    st.header("Brief", help=shell.md(shell.SHELL["Brief"]), anchor=False)
    shell.brief(pipeline.facts(r), r.agents)


row = st.container(horizontal=True, gap="small", vertical_alignment="bottom", key="frame")
data = shell.data(APP, lambda: sample(date.today()))
result = solved = None
top = st.container()
story, *tabs = st.tabs(["The story", "Decide", "Assumptions", "Explore the data", "Your data"], on_change="rerun", key="tab")
with tabs[1]:                                       # first, because every other tab uses these fields
    if data:
        with shell.part("Assumptions"):
            assumed, zone = assume(sorted(data.frame["agent"].unique()))
            result = run(data, assumed, tuple(sorted(remembered().items())), zone)
with tabs[0]:
    if result:
        with shell.part("Decide"):
            solved = decide(result)
    elif data:
        st.warning("The assumptions cannot be used. The tab “Assumptions” says why.", icon=":material/error:")
with tabs[2]:
    if tabs[2].open and result:
        with shell.part("Explore the data"):
            explore(result)
with tabs[3]:
    shell.data_tab(APP, data, tabs[3], second=("Send your own assumptions file", "assumptions", ("yaml", "yml")))
with tabs[3]:
    if tabs[3].open:
        with shell.part("Health"), st.expander("Is the app working?", icon=":material/monitor_heart:", expanded=shell.trouble()):
            shell.health_tab(data, st.cache_data(pipeline.self_check, ttl=3600))
# the story comes last, because it tells the finished result
with story:
    if result:
        with shell.part("The story"):
            shell.story('Northgate Shoes gave its office and store teams four AI tools: for sales questions, store policies, invoices and meeting notes. People like them. Nobody has checked whether they are worth what they cost.',
                        'Finance Director: “It is popular. But does it pay for itself?”',
                        (lambda t, a: f"Together they answered {f.count(t['questions'])} questions. The time saved is worth {f.money(t['value'])} and the tools cost {f.money(t['cost'])}. The best is {a.iloc[0]['agent']} ({f.money(a.iloc[0]['net'])}), the weakest {a.iloc[-1]['agent']} ({f.money(a.iloc[-1]['net'])}).")(result.base.totals, result.base.agents.sort_values("net", ascending=False)),
                        'An AI tool deserves the same question as any other cost. When the assumptions are open, finance can trust the answer or challenge it.', solved, data.sample if data else True)
# end of the story
if result:
    t = result.base.totals
    figures = {"Estimated net value": f.money(t["net"]), "Cost per successful answer": f.money(t["cost_per_success"]), "Return on investment": f.percent(t["roi_pct"]), "Payback": ", ".join(payback_words(t)),
               "Hours saved": f.count(t["hours"]), "Answer rate": f.percent(t["answer_rate_pct"])}
    shell.ask_button(row, shell.page(APP, data, solved, figures, pipeline.facts(result), own(result), result.agents))
shell.foot(APP, data)
