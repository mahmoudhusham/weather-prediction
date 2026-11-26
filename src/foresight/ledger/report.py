"""`foresight report`: live track record page (HTML + Markdown) from the ledger."""

from __future__ import annotations

import base64
import html
from datetime import UTC, datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from foresight.ledger import db
from foresight.ledger.resolve import scoreboard
from foresight.viz import BLUE, INK, MUTED, _style, reliability_diagram

OUT_DIR = Path("reports")


def running_brier_plot(res: pd.DataFrame, out: Path) -> Path:
    r = res.sort_values("target_date").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7, 3.4), dpi=130)
    for col, label, color in [
        ("brier_final", "Foresight", BLUE),
        ("brier_climatology", "climatology", "#f59e0b"),
        ("brier_naive", "naive", "#10b981"),
    ]:
        ax.plot(
            range(1, len(r) + 1), r[col].expanding().mean(), label=label, color=color, linewidth=1.6
        )
    ax.set_xlabel("resolved questions (by target date)", color=MUTED, fontsize=9)
    ax.set_ylabel("running mean Brier (lower is better)", color=MUTED, fontsize=9)
    ax.set_title("Live track record", loc="left", fontsize=11, color=INK)
    _style(ax)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def _img(path: Path) -> str:
    data = base64.b64encode(path.read_bytes()).decode()
    return f'<img src="data:image/png;base64,{data}" alt="{path.stem}">'


def build_report(con=None, out_dir: Path = OUT_DIR) -> tuple[Path, dict]:
    con = con or db.connect()
    df = db.predictions_df(con)
    sb = scoreboard(df)
    now = datetime.now(tz=UTC).strftime("%Y-%m-%d %H:%M UTC")
    figs = []
    res = df[(df["status"] == "resolved") & (df["question_type"] != "interval")]
    if len(res):
        figs.append(running_brier_plot(res, out_dir / "figures" / "live_running_brier.png"))
        long = pd.concat(
            [
                res.assign(model="Foresight", p=res["p_final"]),
                res.assign(model="climatology", p=res["p_climatology"]),
            ]
        )[["model", "p", "outcome"]]
        figs.append(
            reliability_diagram(
                long, "Live reliability", out_dir / "figures" / "live_reliability.png", n_bins=5
            )
        )
    cols = [
        "created_at",
        "source",
        "question_text",
        "target_date",
        "p_final",
        "p_climatology",
        "p_naive",
        "status",
        "outcome_value",
        "outcome",
        "brier_final",
    ]
    table = df[cols].copy()
    for c in ("p_final", "p_climatology", "p_naive", "brier_final"):
        table[c] = table[c].map(lambda v: "" if pd.isna(v) else f"{v:.2f}")
    table["created_at"] = table["created_at"].str[:16]
    table["status"] = table["status"].fillna("pending")
    sb_rows = "".join(
        f"<tr><th>{html.escape(k)}</th><td>{v:.4f}</td></tr>"
        if isinstance(v, float)
        else f"<tr><th>{html.escape(k)}</th><td>{v}</td></tr>"
        for k, v in sb.items()
    )
    note = (
        ""
        if len(res)
        else (
            "<p class='note'>No probability question has resolved yet. Predictions are logged "
            "before their outcomes are known; scores appear here once `foresight resolve` finds "
            "the real values.</p>"
        )
    )
    page = f"""<!doctype html><html><head><meta charset="utf-8">
<title>Foresight - live track record</title>
<style>
body {{ font-family: system-ui, sans-serif; max-width: 1100px; margin: 2rem auto; color: #1f2937;
       padding: 0 1rem; }}
table {{ border-collapse: collapse; font-size: 13px; width: 100%; }}
th, td {{ border-bottom: 1px solid #e5e7eb; padding: 4px 6px; text-align: left; }}
.sb {{ width: auto; }} .note {{ color: #6b7280; }} img {{ max-width: 100%; margin: 1rem 0; }}
</style></head><body>
<h1>Foresight: live track record</h1>
<p>Generated {now}. Every prediction was written to an append-only ledger before its outcome
was known. Brier score: lower is better. Educational project, not financial advice.</p>
<h2>Scoreboard</h2><table class="sb">{sb_rows}</table>{note}
{"".join(_img(f) for f in figs)}
<h2>All predictions</h2>{table.to_html(index=False, escape=True, border=0)}
</body></html>"""
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "track_record.html"
    out.write_text(page, encoding="utf-8")
    md = ["# Live track record", "", f"Generated {now}.", ""]
    md += [
        f"- **{k}**: {v:.4f}" if isinstance(v, float) else f"- **{k}**: {v}" for k, v in sb.items()
    ]
    (out_dir / "track_record.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return out, sb
