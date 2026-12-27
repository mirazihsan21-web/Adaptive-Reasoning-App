"""Public demo page. Calls the Modal GPU worker directly, so no API token is involved."""

import os
import re
import time
from datetime import datetime, timedelta, timezone
from threading import Lock

import modal
import streamlit as st

from answer_units import find_unit
from budget import CLOSE_PAGE_AT
from frontend import configure_page, parse_backend_response, render_assistant_message
from name_check import fix_names, name_corrections

DAILY_LIMIT = int(os.getenv("DAILY_LIMIT", "10"))
# In any 31 days. Keeps Modal usage inside the $30 of free monthly credit
MONTHLY_LIMIT = int(os.getenv("MONTHLY_LIMIT", "180"))
VISITOR_LIMIT = int(os.getenv("VISITOR_LIMIT", "3"))
WAIT_SECONDS = 1200
# Measured on the L4 GPU once it is running
PASS_TIMES = {0: "about 1 min", 1: "1.5 to 2 min", 2: "1.5 to 2 min", 3: "2 to 3 min"}
EXAMPLES = [
    "What is the value of x if 2x + 5 = 15?",
    "A shop sells pens at 12 taka each. Rafi buys 7 pens and pays with a 100 taka note. How much change does he get?",
    "Write a Python function that checks if a word is a palindrome.",
    "All cats are animals. Some animals are black. Does it follow that some cats are black?",
]


@st.cache_resource
def shared():
    return modal.Dict.from_name("reasoning-demo-usage", create_if_missing=True), Lock()


def today() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def recent_use(usage) -> dict[str, int]:
    """Questions asked per day, for the last 31 days."""
    history = usage.get("history")
    if history is None:
        history = {today(): usage.get(today(), 0)}
    oldest = (datetime.now(timezone.utc) - timedelta(days=30)).strftime("%Y-%m-%d")
    return {day: count for day, count in history.items() if day >= oldest}


def questions_left(history: dict[str, int]) -> int:
    today_left = DAILY_LIMIT - history.get(today(), 0)
    month_left = MONTHLY_LIMIT - sum(history.values())
    return max(0, min(today_left, month_left))


def within_budget(usage) -> bool:
    """Uses the bill amount that budget_guard.py saved after the last answer."""
    bill = usage.get("bill") or {}
    return bill.get("month") != today()[:7] or bill["used"] < CLOSE_PAGE_AT


def take_question() -> bool:
    """Count one question against the limits. Returns False when none are left."""
    usage, lock = shared()
    with lock:
        history = recent_use(usage)
        if questions_left(history) == 0 or not within_budget(usage):
            return False
        history[today()] = history.get(today(), 0) + 1
        usage["history"] = history
        return True


def outside_code(change, text: str) -> str:
    """Apply a change to the text but leave ``` code blocks as they are."""
    parts = re.split(r"(```.*?(?:```|\Z))", text, flags=re.DOTALL)
    return "".join(part if part.startswith("```") else change(part) for part in parts)


def show_math(text: str) -> str:
    return outside_code(latex_to_dollars, text)


def latex_to_dollars(text: str) -> str:
    """Turn the model's LaTeX brackets into the dollar signs Streamlit renders."""
    text = re.sub(r"\s*\\\[\s*(.*?)\s*\\\]\s*", r"\n\n$$\1$$\n\n", text, flags=re.DOTALL)
    text = re.sub(r"\\\(\s*(.*?)\s*\\\)", r"$\1$", text, flags=re.DOTALL)
    # a bare \\boxed{...} on a line without other math
    return "\n".join(
        line if "$" in line else re.sub(r"\\boxed\{[^{}]*\}", lambda m: f"${m[0]}$", line)
        for line in text.split("\n")
    )


def boxed_answers(text: str) -> list[str]:
    """Return the different \\boxed{...} answers in the text, in order."""
    found = []
    for match in re.finditer(r"\\boxed\s*\{", text):
        depth = 1
        for end in range(match.end(), len(text)):
            depth += {"{": 1, "}": -1}.get(text[end], 0)
            if depth == 0:
                value = " ".join(text[match.end() : end].split()).rstrip(".")
                if value and value not in found:
                    found.append(value)
                break
    return found


def first_code(text: str) -> str:
    """Keep the first code block and its explanation. The model often repeats itself after that."""
    # an "output" block only shows what the code prints, so it does not end the explanation
    match = re.match(
        r"(.*?```.*?\n```(?:\s*```output\n.*?\n```)?)(.*?)(?:```|\\boxed|\Z)", text, flags=re.DOTALL
    )
    if not match:
        return text
    prose = re.sub(r"[\s$]*(?:\\[(\[])?\s*\Z", "", match[2])
    # a last sentence such as "For example:" introduced something that is now gone
    if prose.endswith((":", " is")):
        prose = re.sub(r"(?:(?<=[.!?])\s|^|\n)[^\n.!?]*\Z", "", prose)
    return match[1] + prose


def short_answer(text: str, question: str = "", explanation: str = "") -> str:
    """Show only the answer. Keep the full text if there is no single clear answer."""
    if "```" in text:
        return show_math(first_code(text))
    answers = boxed_answers(text)
    if len(answers) == 1:
        unit = find_unit(answers[0], question, text, explanation)
        return f"$$\\boxed{{{answers[0]}{unit}}}$$"
    return show_math(text)


def tidy(result: dict, question: str) -> dict:
    prose = re.sub(r"```.*?(?:```|\Z)", "", result["raw_response"], flags=re.DOTALL)
    fixes = name_corrections(prose, question)
    for part in [result, *result["stages"]]:
        for key in ("answer", "summary", "readable_trace", "conclusion"):
            if part.get(key):
                part[key] = outside_code(lambda text: fix_names(text, fixes), part[key])
    result["answer"] = short_answer(result["answer"], question, result["summary"])
    result["summary"] = show_math(result["summary"])
    for stage in result["stages"]:
        stage["readable_trace"] = show_math(stage["readable_trace"])
        stage["conclusion"] = show_math(stage["conclusion"])
    return result


def show_question(question: str) -> None:
    if "\n" in question:
        st.code(question, language=None, wrap_lines=True)
    else:
        st.markdown(question)


def ask(question: str, perspectives: int) -> dict:
    worker = modal.Cls.from_name("qwen-multi-reasoning", "ModelWorker")()
    call = worker.generate.spawn(query=question, n_perspectives=perspectives)
    deadline = time.time() + WAIT_SECONDS
    while time.time() < deadline:
        try:
            return tidy(parse_backend_response(call.get(timeout=5)), question)
        except TimeoutError:
            continue
    call.cancel()
    raise TimeoutError


def main() -> None:
    configure_page()
    st.set_page_config(page_title="Adaptive Reasoning App", page_icon="🧠", layout="wide")
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("asked", 0)

    with st.sidebar:
        st.markdown("## Adaptive Reasoning")
        perspectives = st.selectbox(
            "Review passes",
            [0, 1, 2, 3],
            index=1,
            format_func=lambda n: f"{n} ({PASS_TIMES[n]})",
            help="How many times the model reviews its first answer before giving the final one.",
        )
        st.caption(
            "Usual time per question: 0 passes take about 1 minute, 1 or 2 take 1.5 to 2 minutes, 3 take "
            "2 to 3 minutes. Longer problems can take more time."
        )
        show_raw = st.toggle("Show raw model output", value=False)
        st.divider()
        usage = shared()[0]
        left = questions_left(recent_use(usage)) if within_budget(usage) else 0
        st.caption(f"Questions left today: {left} (shared by all visitors)")
        st.caption("Answers can be wrong. Please don't enter private information.")

    st.title("Adaptive Reasoning App")
    st.caption(
        "Solves math, coding and logic problems, reviews the answer, then explains it in plain "
        "language. Math and logic use a fine-tuned Qwen2.5-Math-7B model, code uses Qwen2.5-Coder-7B."
    )
    st.info(
        "**The first question is slower.** The GPU turns off when nobody is using the app and "
        "needs about 1 extra minute to start. The first code question adds about half a minute "
        "to load the code model. Questions are answered one at a time, so you may "
        "also wait for another visitor's question.",
        icon="⏱️",
    )

    for message in st.session_state.messages:
        if message["role"] == "user":
            with st.chat_message("user"):
                show_question(message["content"])
        else:
            render_assistant_message(message["result"], show_raw)

    closed = left == 0 or st.session_state.asked >= VISITOR_LIMIT
    if closed:
        st.info("The question limit has been reached. Please come back another day.")

    prompt = st.chat_input("Ask a math, coding or logic question", disabled=closed, max_chars=1000)
    if not st.session_state.messages and not closed:
        st.markdown("**Try one of these**")
        for example in EXAMPLES:
            if st.button(example):
                prompt = example

    if not prompt or not prompt.strip():
        return
    if not take_question():
        st.warning("The question limit has just been reached. Please come back another day.")
        return

    st.session_state.asked += 1
    with st.chat_message("user"):
        show_question(prompt)
    try:
        with st.spinner(
            f"Working on it. This usually takes {PASS_TIMES[perspectives]}, "
            "plus about 1 minute if the GPU has to start."
        ):
            result = ask(prompt.strip(), perspectives)
    except TimeoutError:
        st.error("This took too long and was stopped. Please try again.")
        return
    except Exception:
        st.error("The model could not answer. Please try again in a minute.")
        return
    st.session_state.messages += [
        {"role": "user", "content": prompt},
        {"role": "assistant", "result": result},
    ]
    st.rerun()


if __name__ == "__main__":
    main()
