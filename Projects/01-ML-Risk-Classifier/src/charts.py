import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_morphology_radar(
    patient_norm: list[float],
    benign_norm: list[float],
    labels: list[str],
):
    num_vars = len(labels)
    angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
    patient_vals = patient_norm + [patient_norm[0]]
    benign_vals = benign_norm + [benign_norm[0]]
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(5.0, 4.2), subplot_kw=dict(polar=True))
    fig.patch.set_facecolor("white")

    ax.plot(angles, benign_vals, color="#0d9488", linewidth=1.8, linestyle="--", label="Benign Baseline")
    ax.fill(angles, benign_vals, color="#0d9488", alpha=0.10)

    ax.plot(angles, patient_vals, color="#1d4ed8", linewidth=2.2, label="Active Sample")
    ax.fill(angles, patient_vals, color="#1d4ed8", alpha=0.20)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=8.5, color="#1e293b", fontweight="medium")
    ax.set_ylim(0, 1)
    ax.set_yticks([0.25, 0.5, 0.75])
    ax.set_yticklabels(["25%", "50%", "75%"], fontsize=7.5, color="#64748b")
    ax.grid(color="#cbd5e1", linestyle=":", linewidth=0.8)
    ax.spines["polar"].set_color("#cbd5e1")
    ax.legend(loc="upper right", bbox_to_anchor=(1.30, 1.12), frameon=False, fontsize=8.5)
    plt.tight_layout()
    return fig


def plot_feature_importance(importances: pd.Series):
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    fig.patch.set_facecolor("white")
    labels = [idx.replace("mean ", "").title() for idx in importances.index]
    bars = ax.barh(labels, importances.values, color="#1e3a8a", height=0.55)

    ax.set_xlabel("Relative Gini Importance", fontsize=9, color="#334155")
    ax.set_xlim(0, max(importances.values) * 1.18)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#cbd5e1")
    ax.spines["bottom"].set_color("#cbd5e1")
    ax.tick_params(colors="#1e293b", labelsize=9)
    ax.grid(axis="x", linestyle="--", alpha=0.4, color="#cbd5e1")

    for bar in bars:
        width = bar.get_width()
        ax.text(
            width + 0.006,
            bar.get_y() + bar.get_height() / 2,
            f"{width:.3f}",
            va="center",
            fontsize=8.5,
            color="#1e293b",
        )

    plt.tight_layout()
    return fig


def plot_sensitivity_curve(
    sweep_values: np.ndarray,
    malignant_probs: np.ndarray,
    current_val: float,
    current_prob: float,
    feature_label: str,
):
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    fig.patch.set_facecolor("white")

    ax.plot(sweep_values, malignant_probs * 100, color="#1d4ed8", linewidth=2.2, label="Predicted Malignancy Risk")
    ax.axhline(50, color="#94a3b8", linestyle="--", linewidth=1.1, label="Decision Boundary (50%)")
    ax.scatter([current_val], [current_prob * 100], color="#dc2626", s=65, zorder=5, label="Current Patient Value")

    ax.set_xlabel(feature_label.title(), fontsize=9, color="#334155")
    ax.set_ylabel("Malignant Probability (%)", fontsize=9, color="#334155")
    ax.set_ylim(-3, 103)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#cbd5e1")
    ax.spines["bottom"].set_color("#cbd5e1")
    ax.tick_params(colors="#1e293b", labelsize=8.5)
    ax.grid(True, linestyle=":", alpha=0.5, color="#cbd5e1")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    plt.tight_layout()
    return fig
