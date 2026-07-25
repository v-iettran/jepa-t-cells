#!/usr/bin/env python
"""Build 08d Paperclip CSV + matrix PNG for a JEPA BTLA track."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

JEPA_ROOT = Path(__file__).resolve().parent.parent
CSLS_ROOT = JEPA_ROOT.parent / "BulkFormer" / "BTLA_CSLS_multiomics"
sys.path.insert(0, str(CSLS_ROOT / "scripts"))
from run_nb04_paperclip import parse_paperclip_output  # noqa: E402

PRIMARY_PHENOTYPE = "TCR inhibition"
SEARCH_TERMS = 13
JUDGE_COLORS = {
    "strong": "#2d6a4f", "moderate": "#95d5b2", "weak": "#ffd166",
    "no direct evidence found": "#e9ecef", "pending_review": "#dee2e6",
}
JUDGE_ORDER = ["strong", "moderate", "weak", "no direct evidence found", "pending_review"]


def _papers_str(card: dict) -> str:
    bits = []
    for p in card.get("top_papers") or []:
        t = p.get("title", "")
        ids = []
        if p.get("PMID"):
            ids.append(f"PMID:{p['PMID']}")
        if p.get("DOI"):
            ids.append(f"DOI:{p['DOI']}")
        bits.append(" ".join([t] + ids))
    return " | ".join(bits)


def _paperclip_paper_counts(tf: str, raw_dir: Path, card: dict | None) -> dict:
    path = raw_dir / f"{tf}.txt"
    n_queries = 0
    seen = set()
    if path.exists():
        text = path.read_text()
        for chunk in text.split("-- QUERY:")[1:]:
            n_queries += 1
            body = chunk.split("\n", 1)[1] if "\n" in chunk else chunk
            for rec in parse_paperclip_output(body):
                key = rec.get("doi") or rec.get("id") or rec.get("title")
                if key:
                    seen.add(key)
    if not seen and card:
        for p in card.get("top_papers") or []:
            key = p.get("DOI") or p.get("PMID") or p.get("id") or p.get("title")
            if key:
                seen.add(key)
    return {"paperclip_n_papers_found": len(seen), "paperclip_n_search_queries": n_queries}


def build_panel(model_slug: str, out_root: Path) -> tuple[pd.DataFrame, Path]:
    results_dir = out_root / "results" / model_slug
    cards_dir = out_root / "data" / "paperclip" / f"nb08d_{model_slug}" / "evidence_cards"
    raw_dir = out_root / "data" / "paperclip" / f"nb08d_{model_slug}" / "raw"
    top25 = pd.read_csv(results_dir / f"btla_tf_{model_slug}_top25.csv")
    rank_col = f"{model_slug}_csls_rank"
    fe_col = f"{model_slug}_fold_enrichment"

    rows = []
    for _, r in top25.iterrows():
        tf = str(r["gene"])
        card_path = cards_dir / f"{tf}.json"
        card = json.loads(card_path.read_text()) if card_path.exists() else {}
        counts = _paperclip_paper_counts(tf, raw_dir, card)
        rows.append({
            "TF": tf,
            f"{model_slug}_csls_rank": r[rank_col],
            "rank_metric": r[fe_col],
            "is_BTLA_vs_TCR_seed": bool(r.get("is_BTLA_vs_TCR_seed", False)),
            "paperclip_summary_judgement": card.get("summary_judgement", "pending_review"),
            "paperclip_evidence_tier": card.get("evidence_tier", ""),
            "paperclip_direction": card.get("direction", "unclear"),
            "paperclip_confidence_score": card.get("confidence_score_1_to_5"),
            "paperclip_short_rationale": card.get("short_rationale", ""),
            "paperclip_top_papers": _papers_str(card),
            "paperclip_n_papers_found": counts["paperclip_n_papers_found"],
            "paperclip_n_search_queries": counts["paperclip_n_search_queries"],
            "paperclip_n_papers_in_card": len(card.get("top_papers") or []),
            "paperclip_status": card.get("status", ""),
            "paperclip_evidence_source": "live_card" if card else "missing",
        })
    out = pd.DataFrame(rows)
    csv_path = results_dir / f"btla_tf_{model_slug}_top25_paperclip.csv"
    out.to_csv(csv_path, index=False)

    n = len(out)
    fig, ax = plt.subplots(figsize=(14, max(8, n * 0.28)))
    for i, (_, row) in enumerate(out.iterrows()):
        j = row["paperclip_summary_judgement"]
        ax.barh(i, 1.0, color=JUDGE_COLORS.get(j, "#cccccc"), edgecolor="white", linewidth=0.5)
        label = (
            f"FE={row['rank_metric']:.2f}  papers={int(row['paperclip_n_papers_found'])} "
            f"(graded={int(row['paperclip_n_papers_in_card'])})  | {j}  | "
            f"{str(row.get('paperclip_evidence_tier', ''))[:24]}  | "
            f"{str(row.get('paperclip_direction', ''))[:28]}"
        )
        ax.text(0.02, i, label, va="center", ha="left", fontsize=7.0, family="monospace")
    ax.set_yticks(np.arange(n))
    ax.set_yticklabels(out["TF"].tolist(), fontsize=9)
    ax.set_xlim(0, 1)
    ax.set_xticks([])
    ax.invert_yaxis()
    ax.set_title(
        f"08d {model_slug} top-25 — Paperclip vs \"{PRIMARY_PHENOTYPE}\" "
        f"({SEARCH_TERMS} search terms/TF)",
        fontsize=10,
    )
    for spine in ax.spines.values():
        spine.set_visible(False)
    handles = [mpatches.Patch(color=JUDGE_COLORS[k], label=k) for k in JUDGE_ORDER]
    ax.legend(handles=handles, loc="lower right", fontsize=8, frameon=True)
    fig.tight_layout()
    png_path = results_dir / f"btla_tf_{model_slug}_top25_paperclip_matrix.png"
    fig.savefig(png_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {csv_path} and {png_path}")
    return out, png_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-slug", required=True)
    ap.add_argument("--out-root", type=Path, default=JEPA_ROOT / "BTLA-embedding")
    args = ap.parse_args()
    build_panel(args.model_slug, args.out_root)


if __name__ == "__main__":
    main()
