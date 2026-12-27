"""Streamlit frontend for the Qwen multi-reasoning FastAPI backend."""

from __future__ import annotations

import os
import re
from hashlib import sha256
from typing import Any

import requests
import streamlit as st

from api_security import build_auth_headers

DEFAULT_API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")
DEFAULT_API_TOKEN = os.getenv("API_TOKEN", "").strip()
REQUEST_TIMEOUT_SECONDS = int(os.getenv("API_TIMEOUT_SECONDS", "1800"))
HEALTH_TIMEOUT_SECONDS = float(os.getenv("HEALTH_TIMEOUT_SECONDS", "30"))

SECTION_PATTERN = re.compile(
    r"(?m)^\[(Initial solution|Reflection \d+|Synthesis / validation)\]\s*$"
)

STAGE_TITLES = {
    "Initial solution": "Initial solution",
    "Reflection 1": "Alternative approach",
    "Reflection 2": "Edge-case review",
    "Reflection 3": "First-principles review",
    "Synthesis / validation": "Final synthesis",
}


def configure_page() -> None:
    """Configure the page and apply a small, restrained visual system."""
    st.set_page_config(
        page_title="Multi-Reasoning AI",
        page_icon="🧠",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.markdown(
        """
        <style>
            :root {
                --ink: #111827;
                --muted: #64748b;
                --line: #dbe2ea;
                --accent: #3346d3;
                --sidebar: #f6f8fb;
            }

            .stApp {
                background: #ffffff;
                color: var(--ink);
            }

            [data-testid="stSidebar"] {
                background: var(--sidebar);
                border-right: 1px solid var(--line);
            }

            [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
                color: #334155;
            }

            .block-container {
                max-width: 1080px;
                padding-top: 2.2rem;
                padding-bottom: 7rem;
            }

            h1, h2, h3, h4 {
                letter-spacing: -0.025em;
                color: var(--ink);
            }

            h1 {
                font-size: 2rem !important;
                margin-bottom: 0.25rem !important;
            }

            div[data-testid="stChatMessage"] {
                background: transparent;
                border: 0;
                padding: 1rem 0;
            }

            div[data-testid="stExpander"] {
                border: 1px solid var(--line);
                border-radius: 10px;
                background: #ffffff;
                overflow: hidden;
            }

            div[data-testid="stExpander"] details summary:hover {
                color: var(--accent);
            }

            div[data-testid="stCode"] {
                border: 1px solid #e2e8f0;
                border-radius: 8px;
            }

            [data-testid="stChatInput"] {
                border-color: #cbd5e1;
            }

            .reasoning-note {
                color: var(--muted);
                font-size: 0.88rem;
                line-height: 1.5;
                margin: 0.25rem 0 1rem;
            }

            .answer-rule {
                border: 0;
                border-top: 1px solid var(--line);
                margin: 1.25rem 0 1rem;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def normalize_api_url(value: str) -> str:
    """Return an API base URL without a trailing slash."""
    return value.strip().rstrip("/")


def token_fingerprint(api_token: str) -> str:
    """Create a cache key without retaining the bearer token as a cache argument."""
    if not api_token:
        return "no-token"
    return sha256(api_token.encode("utf-8")).hexdigest()


@st.cache_data(ttl=5, show_spinner=False)
def get_backend_health(
    api_url: str,
    token_key: str,
    _api_token: str,
) -> tuple[bool, dict[str, Any] | str]:
    """Check whether the FastAPI backend is accepting requests."""
    del token_key  # It participates in Streamlit's cache key without being transmitted.
    if not api_url:
        return False, "Enter a backend URL."

    try:
        response = requests.get(
            f"{api_url}/health",
            headers=build_auth_headers(_api_token),
            timeout=HEALTH_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        payload = response.json()
        return payload.get("status") == "ready", payload
    except (requests.RequestException, ValueError) as error:
        return False, str(error)


def extract_tag(text: str, tag: str) -> str:
    """Extract the first complete XML-like tag from one generation pass."""
    match = re.search(
        rf"<{re.escape(tag)}>\s*(.*?)\s*</{re.escape(tag)}>",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    return match.group(1).strip() if match else ""


def split_reasoning_sections(reasoning_block: str) -> list[dict[str, str]]:
    """Split the backend's labelled reasoning block into individual passes."""
    matches = list(SECTION_PATTERN.finditer(reasoning_block))
    stages: list[dict[str, str]] = []

    for index, match in enumerate(matches):
        label = match.group(1)
        content_start = match.end()
        content_end = (
            matches[index + 1].start()
            if index + 1 < len(matches)
            else len(reasoning_block)
        )
        raw_trace = reasoning_block[content_start:content_end].strip()

        short_conclusion = extract_tag(raw_trace, "short")
        readable_trace = (
            extract_tag(raw_trace, "think") or short_conclusion or raw_trace
        )

        stages.append(
            {
                "label": label,
                "title": STAGE_TITLES.get(label, label),
                "raw_trace": raw_trace,
                "readable_trace": readable_trace,
                "conclusion": short_conclusion,
                "kind": "synthesis"
                if label == "Synthesis / validation"
                else "analysis",
            }
        )

    return stages


def parse_backend_response(raw_response: str) -> dict[str, Any]:
    """Parse the existing plain-text response returned by /generate."""
    text = raw_response.strip()
    final_short_marker = "\n<short>\n"
    short_start = text.rfind(final_short_marker)

    if short_start == -1:
        return {
            "answer": text,
            "summary": "",
            "stages": [],
            "raw_response": text,
            "parse_warning": "The backend response did not match the expected format.",
        }

    answer_start = short_start + len(final_short_marker)
    answer_end = text.find("\n</short>", answer_start)
    answer = (
        text[answer_start:answer_end].strip()
        if answer_end != -1
        else text[answer_start:].strip()
    )

    think_start = text.find("<think>\n")
    think_end = text.rfind("\n</think>", 0, short_start)
    reasoning_block = ""
    if think_start != -1 and think_end != -1:
        reasoning_block = text[think_start + len("<think>\n") : think_end].strip()

    summary_match = re.search(
        r"REASONING SUMM(?:AR|ER)IZATION\s*\n━+\s*\n(.*)\Z",
        text,
        flags=re.DOTALL,
    )
    summary = summary_match.group(1).strip() if summary_match else ""

    return {
        "answer": answer,
        "summary": summary,
        "stages": split_reasoning_sections(reasoning_block),
        "raw_response": text,
        "parse_warning": "",
    }


def format_api_error(response: requests.Response) -> str:
    """Extract FastAPI's detail field when it is available."""
    try:
        detail = response.json().get("detail")
        if detail:
            return str(detail)
    except ValueError:
        pass

    return response.text.strip() or f"Backend returned HTTP {response.status_code}."


def request_generation(
    api_url: str,
    api_token: str,
    query: str,
    n_perspectives: int,
) -> dict[str, Any]:
    """Queue generation, poll Modal, then parse the final result."""

    headers = build_auth_headers(api_token)

    # 1. Queue the generation
    response = requests.post(
        f"{api_url}/generate",
        json={
            "query": query,
            "n_perspectives": n_perspectives,
        },
        headers=headers,
        timeout=60,
    )

    if not response.ok:
        raise RuntimeError(format_api_error(response))

    queued = response.json()

    if queued.get("status") != "queued":
        raise RuntimeError(
            f"Unexpected backend response: {queued}"
        )

    call_id = queued.get("call_id")

    if not call_id:
        raise RuntimeError(
            f"Backend did not return a call_id: {queued}"
        )

    # 2. Poll until the Modal job finishes
    import time

    deadline = time.time() + REQUEST_TIMEOUT_SECONDS

    while time.time() < deadline:
        result_response = requests.get(
            f"{api_url}/generate/{call_id}",
            headers=headers,
            timeout=60,
        )

        if not result_response.ok:
            raise RuntimeError(format_api_error(result_response))

        payload = result_response.json()
        status = payload.get("status")

        if status == "completed":
            result = payload.get("result")

            if not isinstance(result, str):
                raise RuntimeError(
                    f"Backend returned an invalid result: {payload}"
                )

            # 3. Feed the actual model output into your existing parser
            return parse_backend_response(result)

        if status == "running":
            time.sleep(2)
            continue

        raise RuntimeError(
            f"Unexpected generation status: {payload}"
        )

    raise requests.Timeout(
        "Generation did not finish before the frontend timeout."
    )


def render_reasoning_inspector(
    result: dict[str, Any],
    show_raw_details: bool,
) -> None:
    """Render every generated pass that was included in final synthesis."""
    stages = result.get("stages", [])
    if not stages:
        return

    analysis_count = sum(stage["kind"] == "analysis" for stage in stages)
    synthesis_count = sum(stage["kind"] == "synthesis" for stage in stages)

    st.markdown('<hr class="answer-rule">', unsafe_allow_html=True)
    st.markdown("#### Reasoning inspector")
    st.caption(
        f"{analysis_count} analysis pass{'es' if analysis_count != 1 else ''} · "
        f"{synthesis_count} synthesis pass{'es' if synthesis_count != 1 else ''}"
    )
    st.markdown(
        '<p class="reasoning-note">These are generated intermediate outputs that '
        "were supplied to the final synthesis. They are not a literal view of the "
        "model's neural activations.</p>",
        unsafe_allow_html=True,
    )

    analysis_number = 0
    for stage in stages:
        if stage["kind"] == "analysis":
            analysis_number += 1
            expander_title = f"Pass {analysis_number} · {stage['title']}"
        else:
            expander_title = stage["title"]

        with st.expander(expander_title, expanded=False):
            if show_raw_details:
                st.markdown("**Generated intermediate output**")
                st.code(stage["raw_trace"], language=None, wrap_lines=True)
            else:
                st.markdown(stage["readable_trace"])

            if stage["conclusion"] and stage["conclusion"] != stage["readable_trace"]:
                st.markdown("**Intermediate conclusion**")
                st.markdown(stage["conclusion"])


def render_assistant_message(
    result: dict[str, Any],
    show_raw_details: bool,
) -> None:
    """Render one parsed assistant response."""
    with st.chat_message("assistant", avatar="🔷"):
        st.markdown("#### Final answer")
        st.markdown(result["answer"])

        if result.get("summary"):
            with st.expander("Plain-language explanation", expanded=True):
                st.markdown(result["summary"])

        if result.get("parse_warning"):
            st.warning(result["parse_warning"])

        render_reasoning_inspector(result, show_raw_details)

        if show_raw_details:
            with st.expander("Complete backend response"):
                st.code(result["raw_response"], language=None, wrap_lines=True)


def initialize_state() -> None:
    """Create per-browser-session conversation state."""
    if "messages" not in st.session_state:
        st.session_state.messages = []


def render_sidebar() -> tuple[str, str, int, bool, bool]:
    """Render configuration controls and return their current values."""
    with st.sidebar:
        st.markdown("## Reasoning Lab")
        st.markdown("### Backend")

        api_url = normalize_api_url(
            st.text_input(
                "API URL",
                value=DEFAULT_API_URL,
                help="Base URL of the FastAPI backend.",
            )
        )

        api_token = st.text_input(
            "API token",
            value=DEFAULT_API_TOKEN,
            type="password",
            help=(
                "Bearer token stored in the Modal qwen-api-auth secret. "
                "It stays in this browser session unless supplied through API_TOKEN."
            ),
        ).strip()

        connected, health = get_backend_health(
            api_url,
            token_fingerprint(api_token),
            api_token,
        )
        if connected:
            st.success("Connected", icon="✅")
            if isinstance(health, dict):
                device = health.get("policy_device") or "unknown"
                st.caption(f"Qwen device: {device}")
                if health.get("authentication") == "bearer":
                    st.caption("Protected API connection")
        else:
            st.error("Backend unavailable", icon="⚠️")
            with st.expander("Connection details"):
                st.write(health)
            if st.button("Retry connection", use_container_width=True):
                get_backend_health.clear()
                st.rerun()

        st.divider()
        n_perspectives = st.selectbox(
            "Reasoning perspectives",
            options=[0, 1, 2, 3],
            index=3,
            help="The backend always creates an initial solution and synthesis. This adds 0–3 reflection passes.",
        )
        st.caption(
            "Choose how many reflection perspectives to generate. Higher values "
            "increase depth and generation time."
        )

        show_raw_details = st.toggle(
            "Raw generated traces",
            value=True,
            help="Show the exact generated text stored for each reasoning pass.",
        )

        st.divider()
        if st.button("Clear conversation", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

        st.caption(
            "The backend processes one complete request at a time. Additional users "
            "wait for the generation lock."
        )

    return api_url, api_token, int(n_perspectives), show_raw_details, connected


def main() -> None:
    """Run the Streamlit application."""
    configure_page()
    initialize_state()
    api_url, api_token, n_perspectives, show_raw_details, connected = render_sidebar()

    st.title("Multi-Reasoning AI")
    st.caption("Ask once. Inspect every generated reasoning pass.")

    if not st.session_state.messages:
        st.info(
            "Ask a question to see the final answer, readable explanation, and every "
            "generated pass used by the synthesizer."
        )

    for message in st.session_state.messages:
        if message["role"] == "user":
            with st.chat_message("user"):
                st.markdown(message["content"])
        else:
            render_assistant_message(message["result"], show_raw_details)

    prompt = st.chat_input(
        "Ask a question",
        disabled=not connected,
        max_chars=20_000,
    )

    if not prompt:
        return

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    try:
        with (
            st.chat_message("assistant", avatar="🔷"),
            st.status("Running multi-pass reasoning…", expanded=True) as status,
        ):
            st.write("Sending the question to the backend.")
            st.write(
                f"The workflow will create an initial solution, {n_perspectives} "
                f"reflection pass{'es' if n_perspectives != 1 else ''}, then "
                "synthesize and summarize the result."
            )
            result = request_generation(
                api_url,
                api_token,
                prompt,
                n_perspectives,
            )
            status.update(
                label="Reasoning complete",
                state="complete",
                expanded=False,
            )

        st.session_state.messages.append({"role": "assistant", "result": result})
        st.rerun()

    except requests.Timeout:
        st.error(
            "The backend did not finish before the frontend timeout. Increase "
            "API_TIMEOUT_SECONDS if long generations are expected."
        )
    except requests.ConnectionError:
        get_backend_health.clear()
        st.error("The frontend could not connect to the FastAPI backend.")
    except (requests.RequestException, RuntimeError) as error:
        st.error(f"Generation failed: {error}")


if __name__ == "__main__":
    main()
