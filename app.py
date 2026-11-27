import json
import os
import time
from pathlib import Path

import httpx
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.evaluate import evaluate as evaluate_samples

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
EVAL_RESULTS_PATH = Path(__file__).resolve().parent / "data" / "eval_results.json"
ROUTE_NAMES = {
    "rag": "Document RAG",
    "calculator": "Math calculator",
    "unavailable": "Unavailable",
}


def load_evaluation_report() -> dict | None:
    if not EVAL_RESULTS_PATH.is_file():
        return None

    try:
        with EVAL_RESULTS_PATH.open(encoding="utf-8") as results_file:
            report = json.load(results_file)
    except (OSError, json.JSONDecodeError) as error:
        st.warning(f"Could not load evaluation results: {error}")
        return None

    if not isinstance(report, dict):
        st.warning("Evaluation results must contain a JSON object.")
        return None
    return report


def format_score(value: object) -> str:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return "—"
    return f"{value:.2f}"


def render_score_metric(label: str, value: object) -> None:
    st.markdown(
        f'<div class="score-metric"><div class="score-label">{label}</div>'
        f'<div class="score-value">{format_score(value)}</div></div>',
        unsafe_allow_html=True,
    )


def display_route(route: object) -> str:
    if not isinstance(route, str):
        return "Unknown"
    return ROUTE_NAMES.get(route, route)


def evaluate_live_result(question: str, result: dict) -> dict[str, float | None]:
    route = result.get("route")
    if route != "rag":
        return {"faithfulness": None, "relevancy": None}

    citations = result.get("citations", [])
    contexts = [
        citation["text"]
        for citation in citations
        if isinstance(citation, dict) and isinstance(citation.get("text"), str)
    ]
    report = evaluate_samples(
        [
            {
                "question": question,
                "answer": result.get("answer", ""),
                "contexts": contexts,
            }
        ]
    )
    return report["results"][0]


def select_sample_query() -> None:
    selected = st.session_state.get("sample_query", "Custom query...")
    st.session_state["live_query"] = "" if selected == "Custom query..." else selected


st.set_page_config(
    page_title="FinSight AI | Financial Research & Evaluation",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

for state_key, default in (
    ("live_query", ""),
    ("live_audit_rows", []),
    ("query_history", []),
    ("current_response", None),
    ("current_eval", None),
    ("last_latency", None),
):
    if state_key not in st.session_state:
        st.session_state[state_key] = default

st.markdown(
    """
    <style>
    [data-testid="stAppViewContainer"] {
        background: #f4f6f9;
        color: #0b132b;
    }
    [data-testid="stTextArea"] textarea {
        background: #fff !important;
        color: #0b132b !important;
        caret-color: #0b132b;
    }
    [data-testid="stTextArea"] textarea::placeholder {
        color: #64748b !important;
        opacity: 1;
    }
    [data-testid="stSelectbox"] [data-baseweb="select"] > div {
        background: #fff !important;
        color: #0b132b !important;
    }
    [data-testid="stWidgetLabel"],
    [data-testid="stMarkdownContainer"] h2,
    [data-testid="stMarkdownContainer"] h3,
    [data-testid="stMarkdownContainer"] h4 {
        color: #0b132b !important;
    }
    [data-testid="stMetricLabel"] {
        color: #000000 !important;
        font-weight: 700 !important;
    }
    [data-testid="stMetricValue"] {
        color: #059669 !important;
        font-weight: 700 !important;
    }
    .score-metric {
        padding: 0.4rem 0;
    }
    .score-label {
        color: #000000;
        font-size: 0.8rem;
        font-weight: 700;
    }
    .score-value {
        color: #059669;
        font-size: 1.65rem;
        font-weight: 700;
        line-height: 1.4;
    }
    .editorial-header {
        background: linear-gradient(135deg, #0b132b, #1c2541);
        border-left: 6px solid #10b981;
        border-radius: 12px;
        color: #fff;
        margin-bottom: 1.25rem;
        padding: 1.4rem 1.8rem;
    }
    .editorial-subtitle {
        color: #6ee7b7;
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.12em;
        text-transform: uppercase;
    }
    .editorial-title {
        color: #fff;
        font-family: Georgia, serif;
        font-size: 2.15rem;
        font-weight: 700;
        line-height: 1.15;
        margin: 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="editorial-header">
        <div class="editorial-subtitle">Financial intelligence · Hybrid RAG · Live evaluation</div>
        <h1 class="editorial-title">FinSight AI — Research &amp; Evaluation Workspace</h1>
    </div>
    """,
    unsafe_allow_html=True,
)

evaluation_report = load_evaluation_report()
evaluation_metrics = evaluation_report.get("metrics", {}) if evaluation_report else {}
evaluation_rows = evaluation_report.get("results", []) if evaluation_report else []
if not isinstance(evaluation_metrics, dict):
    st.warning("Evaluation metrics have an invalid format.")
    evaluation_metrics = {}
if not isinstance(evaluation_rows, list):
    st.warning("Evaluation sample results have an invalid format.")
    evaluation_rows = []
evaluation_rows = [row for row in evaluation_rows if isinstance(row, dict)]

current_eval = st.session_state["current_eval"]
if current_eval is None:
    faithfulness = evaluation_metrics.get("faithfulness")
    relevancy = evaluation_metrics.get("relevancy")
else:
    faithfulness = current_eval["faithfulness"]
    relevancy = current_eval["relevancy"]

kpi_columns = st.columns(4)
with kpi_columns[0]:
    render_score_metric("Latest heuristic faithfulness", faithfulness)
with kpi_columns[1]:
    render_score_metric("Latest heuristic relevancy", relevancy)
kpi_columns[2].metric(
    "Audited items", len(evaluation_rows) + len(st.session_state["live_audit_rows"])
)
last_latency = st.session_state["last_latency"]
kpi_columns[3].metric(
    "Latest query latency",
    f"{last_latency} ms" if last_latency is not None else "—",
)

st.markdown("### 1. Live query & evaluation")
query_column, evaluation_column = st.columns([1.3, 1.0], gap="medium")

with query_column, st.container(border=True):
    st.markdown("#### Ask a financial or RBI query")
    sample_queries = [
        "Custom query...",
        "What were Infosys's consolidated revenue and operating margin highlights?",
        "What are the RBI KYC customer risk categorization guidelines?",
        "Calculate 15% of 200",
    ]
    st.selectbox(
        "Sample questions",
        sample_queries,
        key="sample_query",
        on_change=select_sample_query,
    )
    st.text_area(
        "Research prompt",
        key="live_query",
        height=110,
        placeholder="Ask about financial metrics, compliance thresholds, or ratios...",
    )
    submit_query = st.button(
        "Run research & evaluate", type="primary", width="stretch"
    )

    if submit_query:
        question = st.session_state["live_query"].strip()
        if not question:
            st.warning("Enter a question before running the analysis.")
        else:
            st.session_state["current_response"] = None
            st.session_state["current_eval"] = None
            started_at = time.perf_counter()
            try:
                response = httpx.post(
                    f"{API_URL}/query",
                    json={"query": question},
                    timeout=60.0,
                )
                response.raise_for_status()
                result = response.json()
                if not isinstance(result, dict):
                    raise TypeError("The API returned an invalid response.")
                if not isinstance(result.get("answer"), str):
                    raise TypeError("The API response is missing a text answer.")
                citations = result.get("citations", [])
                if not isinstance(citations, list):
                    raise TypeError("The API response has invalid citations.")
            except (httpx.HTTPError, ValueError, TypeError) as error:
                latency_ms = round((time.perf_counter() - started_at) * 1000)
                st.session_state["live_audit_rows"].insert(
                    0,
                    {
                        "Run ID": f"LIVE-{len(st.session_state['live_audit_rows']) + 1:02d}",
                        "Run type": "Live query",
                        "Query": question,
                        "Route": "Unavailable",
                        "Expected route": "",
                        "Faithfulness (heuristic)": None,
                        "Relevancy (heuristic)": None,
                        "Latency (ms)": latency_ms,
                        "Citations": 0,
                        "Status": "Failed",
                    },
                )
                st.session_state["last_latency"] = latency_ms
                st.error(f"Backend request failed: {error}")
            else:
                latency_ms = round((time.perf_counter() - started_at) * 1000)
                live_eval = evaluate_live_result(question, result)
                route = result.get("route", "unknown")
                st.session_state["current_response"] = result
                st.session_state["current_eval"] = live_eval
                st.session_state["last_latency"] = latency_ms
                st.session_state["query_history"].insert(0, question)
                st.session_state["live_audit_rows"].insert(
                    0,
                    {
                        "Run ID": f"LIVE-{len(st.session_state['live_audit_rows']) + 1:02d}",
                        "Run type": "Live query",
                        "Query": question,
                        "Route": display_route(route),
                        "Expected route": "",
                        "Faithfulness (heuristic)": live_eval["faithfulness"],
                        "Relevancy (heuristic)": live_eval["relevancy"],
                        "Latency (ms)": latency_ms,
                        "Citations": len(citations),
                        "Status": "Completed",
                    },
                )

    if st.session_state["query_history"]:
        st.caption("Recent successful queries")
        for recent_query in st.session_state["query_history"][:3]:
            st.write(f"• {recent_query}")

with evaluation_column:
    st.markdown("#### Live query evaluation")
    result = st.session_state["current_response"]
    live_eval = st.session_state["current_eval"]
    if isinstance(live_eval, dict):
        score_columns = st.columns(2)
        with score_columns[0]:
            render_score_metric("Faithfulness (heuristic)", live_eval["faithfulness"])
        with score_columns[1]:
            render_score_metric("Relevancy (heuristic)", live_eval["relevancy"])
        st.metric("End-to-end latency", f"{st.session_state['last_latency']} ms")
        st.caption(
            f"Route: {display_route(result.get('route'))} · "
            f"Citations: {len(result.get('citations', []))}"
        )
        st.caption(
            "Heuristic scores use answer/context token overlap; they are not ground-truth or Ragas scores."
        )
    elif st.session_state["current_response"] is not None:
        st.info("Heuristic faithfulness and relevancy are not applicable to calculator queries.")
    else:
        st.info("Submit a query to see its route, heuristic scores, and latency.")

st.markdown("### 2. Evaluation matrix & audit log")
chart_column, matrix_column = st.columns(2, gap="large")

score_data = [
    {"Metric": "Faithfulness", "Score": evaluation_metrics.get("faithfulness")},
    {"Metric": "Relevancy", "Score": evaluation_metrics.get("relevancy")},
]
score_data = [
    row
    for row in score_data
    if isinstance(row["Score"], (int, float)) and not isinstance(row["Score"], bool)
]

with chart_column:
    st.markdown("#### Offline heuristic evaluation scores")
    if score_data:
        score_chart = px.bar(
            pd.DataFrame(score_data),
            x="Metric",
            y="Score",
            text_auto=".2f",
            range_y=[0, 1],
            color_discrete_sequence=["#1d4ed8"],
        )
        score_chart.update_layout(
            plot_bgcolor="white",
            paper_bgcolor="white",
            margin={"t": 20, "b": 20, "l": 20, "r": 20},
        )
        st.plotly_chart(score_chart, width="stretch")
    else:
        st.info("No offline evaluation scores yet. Add samples and run `python src/evaluate.py`.")

with matrix_column:
    st.markdown("#### Labeled agent-route confusion matrix")
    route_pairs = [
        (row.get("expected_route"), row.get("predicted_route"))
        for row in evaluation_rows
        if isinstance(row.get("expected_route"), str)
        and isinstance(row.get("predicted_route"), str)
        and row["expected_route"].strip()
        and row["predicted_route"].strip()
    ]
    if route_pairs:
        route_data = pd.DataFrame(route_pairs, columns=["Expected route", "Predicted route"])
        confusion = pd.crosstab(route_data["Expected route"], route_data["Predicted route"])
        matrix_chart = go.Figure(
            data=go.Heatmap(
                z=confusion.values.tolist(),
                x=confusion.columns.tolist(),
                y=confusion.index.tolist(),
                text=confusion.values.tolist(),
                texttemplate="%{text}",
                colorscale="Blues",
                showscale=False,
            )
        )
        matrix_chart.update_layout(
            xaxis_title="Predicted route",
            yaxis_title="Expected route",
            plot_bgcolor="white",
            paper_bgcolor="white",
            margin={"t": 20, "b": 20, "l": 20, "r": 20},
        )
        st.plotly_chart(matrix_chart, width="stretch")
    else:
        st.info("Add expected and predicted route labels to evaluation samples to build this matrix.")

offline_audit_rows = [
    {
        "Run ID": f"EVAL-{index:02d}",
        "Run type": "Offline evaluation",
        "Query": row.get("question", ""),
        "Route": row.get("predicted_route", ""),
        "Expected route": row.get("expected_route", ""),
        "Faithfulness (heuristic)": row.get("faithfulness"),
        "Relevancy (heuristic)": row.get("relevancy"),
        "Latency (ms)": None,
        "Citations": None,
        "Status": "Evaluated",
    }
    for index, row in enumerate(evaluation_rows, start=1)
]
audit_rows = offline_audit_rows + st.session_state["live_audit_rows"]
st.markdown("#### Query-level evaluation audit")
if audit_rows:
    st.dataframe(pd.DataFrame(audit_rows), width="stretch", hide_index=True)
else:
    st.info("No offline samples or live queries have been audited yet.")

st.markdown("### 3. FinSight research brief")
if isinstance(result, dict):
    st.container(border=True).write(result.get("answer", "No answer returned."))
    citations = result.get("citations", [])
    if citations:
        st.markdown("#### Verified document citations")
        for citation in citations:
            if not isinstance(citation, dict):
                continue
            source = citation.get("source", "Unknown source")
            page = citation.get("page", "Unknown page")
            with st.container(border=True):
                st.write(f"{source} — page {page}")
                citation_text = citation.get("text")
                if isinstance(citation_text, str) and citation_text:
                    st.caption(citation_text)
    else:
        st.caption("No document citations were returned for this route.")
else:
    st.info("Submit a query to see its answer and source citations here.")
