#!/usr/bin/env python
"""Grade Paperclip cards for a JEPA BTLA track by inheriting prior curated grades."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

JEPA_ROOT = Path(__file__).resolve().parent.parent
CSLS_ROOT = JEPA_ROOT.parent / "BulkFormer" / "BTLA_CSLS_multiomics"
sys.path.insert(0, str(CSLS_ROOT / "scripts"))
from grade_nb04_cards import G as G_NB04, card_md  # noqa: E402
from grade_nb08d_bulkformer_cards import G_BF  # noqa: E402


def _apply_grade(card: dict, g: dict) -> dict:
    card["status"] = "complete"
    card["summary_judgement"] = g["j"]
    card["evidence_tier"] = g["tier"]
    card["direction"] = g["dirn"]
    card["evidence_types"] = g["types"]
    card["cell_context"] = g["ctx"]
    card["species"] = g["sp"]
    card["confidence_score_1_to_5"] = g["conf"]
    card["key_pathways_or_targets"] = g["paths"]
    card["contradictory_evidence"] = g["contra"]
    card["short_rationale"] = g["rat"]
    card["grade_source"] = g.get("_source", "inherited")
    return card


def _card_to_grade(card: dict, source: str) -> dict | None:
    j = card.get("summary_judgement")
    if not j or card.get("status") != "complete":
        return None
    return {
        "j": j,
        "tier": card.get("evidence_tier", ""),
        "dirn": card.get("direction", "unclear"),
        "types": card.get("evidence_types", []),
        "ctx": card.get("cell_context", []),
        "sp": card.get("species", ""),
        "conf": card.get("confidence_score_1_to_5", 1),
        "paths": card.get("key_pathways_or_targets", ""),
        "contra": card.get("contradictory_evidence", ""),
        "rat": card.get("short_rationale", ""),
        "_source": source,
    }


def _collect_inherited_grades() -> dict[str, dict]:
    merged: dict[str, dict] = {}
    for tf, g in G_NB04.items():
        merged[tf] = {**g, "_source": "nb04"}
    for tf, g in G_BF.items():
        merged[tf] = {**g, "_source": "nb08d_bulkformer"}
    for sub in ["nb08d", "nb08d_bulkformer", "nb04"]:
        cards_dir = CSLS_ROOT / "data" / "paperclip" / sub / "evidence_cards"
        if not cards_dir.exists():
            continue
        for jp in cards_dir.glob("*.json"):
            tf = jp.stem
            card = json.loads(jp.read_text())
            g = _card_to_grade(card, sub)
            if g and tf not in merged:
                merged[tf] = g
    return merged


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-slug", required=True)
    ap.add_argument("--out-root", type=Path, default=JEPA_ROOT / "BTLA-embedding")
    args = ap.parse_args()

    cards_dir = args.out_root / "data" / "paperclip" / f"nb08d_{args.model_slug}" / "evidence_cards"
    inherited = _collect_inherited_grades()
    graded = pending = 0
    for jp in sorted(cards_dir.glob("*.json")):
        tf = jp.stem
        card = json.loads(jp.read_text())
        if tf in inherited:
            card = _apply_grade(card, inherited[tf])
            jp.write_text(json.dumps(card, indent=2))
            (cards_dir / f"{tf}.md").write_text(card_md(card))
            graded += 1
        elif card.get("status") == "complete":
            graded += 1
        else:
            card["status"] = "searched_pending_grading"
            card["summary_judgement"] = "pending_review"
            jp.write_text(json.dumps(card, indent=2))
            pending += 1
    print(f"[{args.model_slug}] graded={graded} pending_review={pending}")


if __name__ == "__main__":
    main()
