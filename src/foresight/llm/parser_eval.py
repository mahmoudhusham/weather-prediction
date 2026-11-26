"""Parser evaluation on the hand-labelled set in eval/parser_questions.jsonl.

All questions are treated as asked on ASKED_ON with data up to the day before (monthly series:
the latest release available on that day), so the gold labels stay valid on any later run.
"""

from __future__ import annotations

import json
import time
from datetime import date
from pathlib import Path

import pandas as pd

from foresight.data.catalog import load_catalog
from foresight.llm.client import LLMClient
from foresight.llm.parser import parse_question

ASKED_ON = date(2026, 11, 26)
LAST_DAILY = date(2026, 11, 25)
LAST_MONTHLY = date(2026, 10, 1)
FIELDS = [
    "supported",
    "series_id",
    "target_date",
    "question_type",
    "operator",
    "threshold",
    "threshold_high",
    "interval_level",
]


def _eq(field: str, pred, gold) -> bool:
    if field in ("threshold", "threshold_high", "interval_level"):
        if pred is None or gold is None:
            return pred is None and gold is None
        return abs(float(pred) - float(gold)) <= 1e-3 * max(1.0, abs(float(gold)))
    if field == "target_date":
        return (str(pred) if pred else None) == (str(gold) if gold else None)
    return pred == gold


def run_parser_eval(path: Path = Path("eval/parser_questions.jsonl"), echo=print):
    catalog = load_catalog()
    last_obs = {
        s.series_id: (LAST_MONTHLY if s.frequency == "M" else LAST_DAILY) for s in catalog.specs()
    }
    client = LLMClient()
    client.health_check()
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        gold = item["gold"]
        t = time.perf_counter()
        spec, _raw = parse_question(item["question"], catalog, ASKED_ON, last_obs, client)
        dt = time.perf_counter() - t
        pred = spec.model_dump(mode="json")
        row = {
            "id": item["id"],
            "question": item["question"],
            "seconds": dt,
            "gold_supported": gold["supported"],
            "reason": spec.reason_if_unsupported,
        }
        for f in FIELDS:
            if f != "supported" and not gold["supported"]:
                row[f"ok_{f}"] = None  # other fields don't apply to refusals
                continue
            row[f"ok_{f}"] = _eq(f, pred.get(f), gold.get(f))
            row[f"pred_{f}"] = pred.get(f)
            row[f"gold_{f}"] = gold.get(f)
        fields_ok = [row[f"ok_{f}"] for f in FIELDS if row[f"ok_{f}"] is not None]
        row["exact"] = all(fields_ok)
        row["attempts"] = getattr(client, "last_attempts", 1)
        row["raw"] = getattr(client, "last_raw", "")
        rows.append(row)
        mark = "ok " if row["exact"] else "ERR"
        echo(
            f"  {mark} {item['id']:>2} ({dt:4.1f}s, {row['attempts']} call) {item['question'][:60]}"
        )
        if not row["exact"]:
            bad = [
                f"{f}: {pred.get(f)!r} vs gold {gold.get(f)!r}"
                for f in FIELDS
                if row[f"ok_{f}"] is False
            ]
            echo(f"        {'; '.join(bad)} | {spec.reason_if_unsupported or ''}"[:220])
        Path("reports").mkdir(exist_ok=True)
        pd.DataFrame(rows).to_csv(Path("reports") / "parser_eval_partial.csv", index=False)
    df = pd.DataFrame(rows)
    acc = {f: float(df[f"ok_{f}"].dropna().astype(float).mean()) for f in FIELDS}
    sup = df[df["gold_supported"]]
    summary = {
        "llm_model": client.model,
        "n": len(df),
        "n_supported_gold": int(df["gold_supported"].sum()),
        "exact_match_all": float(df["exact"].mean()),
        "exact_match_supported": float(sup["exact"].mean()),
        "refusal_recall": float(
            (
                ~df.loc[~df["gold_supported"], "ok_supported"].isna()
                & df.loc[~df["gold_supported"], "ok_supported"]
            ).mean()
        ),
        "false_refusals": int((sup["ok_supported"] == False).sum()),  # noqa: E712
        "median_seconds": float(df["seconds"].median()),
        **{f"acc_{f}": v for f, v in acc.items()},
    }
    return df, summary


def rescore(
    csv_path: Path = Path("reports/parser_eval.csv"),
    path: Path = Path("eval/parser_questions.jsonl"),
):
    """Re-apply the *current* code-side validation to the saved raw LLM replies (no LLM calls).

    Used to measure the effect of deterministic post-processing changes separately from the
    LLM itself; the raw replies are the ones logged by `run_parser_eval`.
    """
    from foresight.llm.parser import finalize
    from foresight.llm.schemas import ParsedQuestion

    catalog = load_catalog()
    last_obs = {
        s.series_id: (LAST_MONTHLY if s.frequency == "M" else LAST_DAILY) for s in catalog.specs()
    }
    lines = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    items = {it["id"]: it["question"] for it in lines}
    golds = {
        json.loads(x)["id"]: json.loads(x)["gold"]
        for x in path.read_text(encoding="utf-8").splitlines()
        if x.strip()
    }
    old = pd.read_csv(csv_path)
    out = []
    for _, r in old.iterrows():
        gold = golds[r["id"]]
        spec = finalize(
            ParsedQuestion.model_validate_json(r["raw"]),
            catalog,
            ASKED_ON,
            last_obs,
            items[r["id"]],
        )
        pred = spec.model_dump(mode="json")
        oks = [
            _eq(f, pred.get(f), gold.get(f))
            for f in FIELDS
            if f == "supported" or gold["supported"]
        ]
        out.append(
            {
                "id": r["id"],
                "exact": all(oks),
                "gold_supported": gold["supported"],
                "pred_supported": pred["supported"],
            }
        )
    return pd.DataFrame(out)
