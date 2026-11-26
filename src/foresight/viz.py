"""Plots: forecast fan charts and reliability diagrams (matplotlib, saved as PNG)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from foresight.models.common import QCOLS, SeriesData, from_units

BLUE = "#2563eb"
INK = "#1f2937"
MUTED = "#6b7280"


def _style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color("#d1d5db")
    ax.spines["bottom"].set_color("#d1d5db")
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="y", color="#e5e7eb", linewidth=0.8)
    ax.set_axisbelow(True)


def fan_chart(
    sd: SeriesData, forecaster, title: str, out: Path, history: int = 120, horizon: int = 30
) -> Path:
    """History + quantile fan from the latest observation (bands 90/80/60%, median line)."""
    freq = sd.freq
    last = sd.last_unit()
    hs = np.arange(1, (horizon if freq == "D" else 3) + 1)
    q = forecaster.predict(sd, np.full(len(hs), last), hs)
    fc = pd.DataFrame(q, columns=QCOLS, index=from_units(last + hs, freq))
    hist_n = history if freq == "D" else 36
    hx = from_units(sd.u[-hist_n:], freq)
    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=130)
    ax.plot(hx, sd.y[-hist_n:], color=INK, linewidth=1.2, label="observed")
    for lo, hi, a, lab in [
        ("q05", "q95", 0.15, "90%"),
        ("q10", "q90", 0.22, "80%"),
        ("q20", "q80", 0.32, "60%"),
    ]:
        ax.fill_between(fc.index, fc[lo], fc[hi], color=BLUE, alpha=a, linewidth=0, label=lab)
    ax.plot(fc.index, fc["q50"], color=BLUE, linewidth=1.6, label="median")
    ax.axvline(from_units([last], freq)[0], color=MUTED, linewidth=0.8, linestyle=":")
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.set_ylabel(sd.spec.unit, color=MUTED, fontsize=9)
    _style(ax)
    ax.legend(frameon=False, fontsize=8, ncol=5, loc="upper left")
    fig.autofmt_xdate()
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def reliability_diagram(df: pd.DataFrame, title: str, out: Path, n_bins: int = 10) -> Path:
    """df has columns p (forecast probability), outcome (0/1) and model."""
    fig, ax = plt.subplots(figsize=(4.6, 4.6), dpi=130)
    ax.plot([0, 1], [0, 1], color="#9ca3af", linewidth=1, linestyle="--", label="perfect")
    colors = [BLUE, "#f59e0b", "#10b981", "#ef4444", "#8b5cf6"]
    bins = np.linspace(0, 1, n_bins + 1)
    for (model, g), c in zip(df.groupby("model"), colors, strict=False):
        b = np.clip(np.digitize(g["p"], bins) - 1, 0, n_bins - 1)
        tab = (
            g.assign(b=b).groupby("b").agg(p=("p", "mean"), o=("outcome", "mean"), n=("p", "size"))
        )
        tab = tab[tab["n"] >= 20]
        ax.plot(tab["p"], tab["o"], marker="o", markersize=4, color=c, linewidth=1.5, label=model)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("forecast probability", color=MUTED, fontsize=9)
    ax.set_ylabel("observed frequency", color=MUTED, fontsize=9)
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    _style(ax)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out
