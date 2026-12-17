from typing import Dict, List, Any
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def _apply_dark_theme(fig: go.Figure, title: str) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(color="#F8FAFC", size=16)),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.45)",
        font=dict(color="#CBD5E1", family="Inter, sans-serif"),
        margin=dict(l=20, r=20, t=48, b=20),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    fig.update_xaxes(gridcolor="rgba(148,163,184,0.12)", zerolinecolor="rgba(148,163,184,0.2)")
    fig.update_yaxes(gridcolor="rgba(148,163,184,0.12)", zerolinecolor="rgba(148,163,184,0.2)")
    return fig


def build_detections_dataframe(history: List[Dict[str, Any]]) -> pd.DataFrame:
    """Flatten session detection history into a row-per-object DataFrame."""
    rows = []
    for run_idx, entry in enumerate(history, start=1):
        ts = entry.get("timestamp", "")
        source = entry.get("source", "unknown")
        latency = entry.get("latency_ms", 0.0)
        for det in entry.get("detections", []):
            rows.append(
                {
                    "Run": run_idx,
                    "Timestamp": ts,
                    "Source": source,
                    "Label": det.get("label", "unknown"),
                    "Confidence": round(float(det.get("confidence", 0.0)) * 100, 1),
                    "Latency (ms)": latency,
                }
            )
    return pd.DataFrame(rows)


def build_history_summary_df(history: List[Dict[str, Any]]) -> pd.DataFrame:
    """Create a run-level summary DataFrame for the Detection History view."""
    rows = []
    for idx, entry in enumerate(history, start=1):
        dets = entry.get("detections", [])
        avg_conf = (
            round(sum(d.get("confidence", 0) for d in dets) / len(dets) * 100, 1)
            if dets else 0.0
        )
        top_det = max(dets, key=lambda x: x.get("confidence", 0)) if dets else None
        top_label = f"{top_det['label']} ({top_det['confidence']*100:.1f}%)" if top_det else "None"

        rows.append(
            {
                "Run #": idx,
                "Timestamp": entry.get("timestamp", ""),
                "Source": entry.get("source", ""),
                "Total Objects": entry.get("total_objects", 0),
                "Top Detection": top_label,
                "Avg Confidence (%)": avg_conf,
                "Latency (ms)": entry.get("latency_ms", 0.0),
            }
        )
    return pd.DataFrame(rows)


def plot_category_distribution(df: pd.DataFrame) -> go.Figure:
    counts = df["Label"].value_counts().reset_index()
    counts.columns = ["Category", "Count"]
    fig = px.bar(
        counts,
        x="Count",
        y="Category",
        orientation="h",
        color="Count",
        color_continuous_scale=["#06B6D4", "#3B82F6", "#8B5CF6"],
    )
    fig.update_layout(coloraxis_showscale=False, yaxis=dict(autorange="reversed"))
    return _apply_dark_theme(fig, "Object Category Distribution")


def plot_confidence_distribution(df: pd.DataFrame) -> go.Figure:
    fig = px.histogram(
        df,
        x="Confidence",
        nbins=10,
        color_discrete_sequence=["#06B6D4"],
        labels={"Confidence": "Confidence (%)"},
    )
    fig.update_traces(marker_line_color="#0F172A", marker_line_width=1)
    return _apply_dark_theme(fig, "Detection Confidence Distribution (%)")


def plot_detection_timeline(history: List[Dict[str, Any]]) -> go.Figure:
    summary = build_history_summary_df(history)
    fig = px.line(
        summary,
        x="Run #",
        y="Total Objects",
        markers=True,
        color_discrete_sequence=["#8B5CF6"],
    )
    fig.update_traces(line=dict(width=3), marker=dict(size=8, color="#06B6D4"))
    return _apply_dark_theme(fig, "Objects Detected per Scan")


def plot_category_donut(df: pd.DataFrame) -> go.Figure:
    counts = df["Label"].value_counts().reset_index()
    counts.columns = ["Category", "Count"]
    fig = px.pie(
        counts,
        names="Category",
        values="Count",
        hole=0.52,
        color_discrete_sequence=["#06B6D4", "#3B82F6", "#8B5CF6", "#10B981", "#F59E0B", "#EC4899"],
    )
    return _apply_dark_theme(fig, "Category-wise Share")