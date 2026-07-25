#!/usr/bin/env python
"""08d live runner — Paperclip searches for GREmLN + GENIE3 top-25 TFs.

Mirrors NB-04 Stage 2 (`run_nb04_paperclip.py`) but scopes to the 08c top-25
lists. Reuses existing NB-04 raw logs / cards when present (same phenotype and
search terms). Idempotent: skips TFs already searched unless --force.

Run from repo root (needs network + Paperclip credentials):
    python scripts/run_nb08d_paperclip.py
    python scripts/run_nb08d_paperclip.py --scope missing_only
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import pandas as pd

# Reuse NB-04 search + parse implementation.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_nb04_paperclip import (  # noqa: E402
    EVIDENCE_TIERS,
    PRIMARY_PHENOTYPE,
    SEARCH_TERMS_FLAT,
    _card_md,
    _card_skeleton,
    _make_client,
    run_for_tf,
)

RES08 = ROOT / "results" / "btla_csls_multiomics"
PAPERCLIP_DIR = ROOT / "data" / "paperclip" / "nb08d"
RAW_DIR = PAPERCLIP_DIR / "raw"
CARDS_DIR = PAPERCLIP_DIR / "evidence_cards"
NB04_RAW = ROOT / "data" / "paperclip" / "nb04" / "raw"
NB04_CARDS = ROOT / "data" / "paperclip" / "nb04" / "evidence_cards"


def _load_scope() -> pd.DataFrame:
    gre = pd.read_csv(RES08 / "btla_tf_gremln_top25.csv")
    gen = pd.read_csv(RES08 / "btla_tf_genie3_top25.csv")
    gre = gre.rename(columns={"gene": "TF"})
    gen = gen.rename(columns={"gene": "TF"})

    rows = []
    for tf in sorted(set(gre["TF"]) | set(gen["TF"])):
        in_g = tf in set(gre["TF"])
        in_j = tf in set(gen["TF"])
        src = []
        if in_g:
            src.append("GREmLN")
        if in_j:
            src.append("GENIE3")
        g_row = gre.loc[gre["TF"] == tf].iloc[0] if in_g else None
        j_row = gen.loc[gen["TF"] == tf].iloc[0] if in_j else None
        rows.append({
            "TF": tf,
            "model_source": "/".join(src),
            "in_gremln_top25": in_g,
            "in_genie3_top25": in_j,
            "gremln_csls_rank": float(g_row["gremln_csls_rank"]) if in_g else None,
            "gremln_csls_score": float(g_row["gremln_csls_score"]) if in_g else None,
            "fold_enrichment": float(g_row["fold_enrichment"]) if in_g else None,
            "genie3_rank": float(j_row["genie3_rank"]) if in_j else None,
            "genie3_score": float(j_row["genie3_score"]) if in_j else None,
            "is_BTLA_vs_TCR_seed": bool(
                (g_row["is_BTLA_vs_TCR_seed"] if in_g else False)
                or (j_row["is_BTLA_vs_TCR_seed"] if in_j else False)
            ),
        })
    return pd.DataFrame(rows)


def _model_context(row) -> dict:
    return {
        "model_source": row["model_source"],
        "in_gremln_top25": bool(row["in_gremln_top25"]),
        "in_genie3_top25": bool(row["in_genie3_top25"]),
        "gremln_csls_rank": row["gremln_csls_rank"],
        "gremln_csls_score": row["gremln_csls_score"],
        "fold_enrichment": row["fold_enrichment"],
        "genie3_rank": row["genie3_rank"],
        "genie3_score": row["genie3_score"],
        "is_BTLA_vs_TCR_seed": bool(row["is_BTLA_vs_TCR_seed"]),
        "selection_reason": "08d_top25",
    }


def _raw_has_queries(path: Path) -> bool:
    return path.exists() and "-- QUERY:" in path.read_text()


def _seed_from_nb04(tf: str) -> bool:
    """Copy NB-04 live raw + card into nb08d when available. Returns True if seeded."""
    nb04_raw = NB04_RAW / f"{tf}.txt"
    if not nb04_raw.exists() or not _raw_has_queries(nb04_raw):
        return False
    dest_raw = RAW_DIR / f"{tf}.txt"
    if not _raw_has_queries(dest_raw):
        shutil.copy2(nb04_raw, dest_raw)
    nb04_card = NB04_CARDS / f"{tf}.json"
    if nb04_card.exists():
        card = json.loads(nb04_card.read_text())
    else:
        card = _card_skeleton(tf, {})
    card["raw_output_path"] = f"data/paperclip/nb08d/raw/{tf}.txt"
    card.setdefault("phenotype_label", PRIMARY_PHENOTYPE)
    card.setdefault("search_terms", SEARCH_TERMS_FLAT)
    if card.get("status") not in ("complete", "searched_pending_grading"):
        card["status"] = "searched_pending_grading"
    (CARDS_DIR / f"{tf}.json").write_text(json.dumps(card, indent=2))
    (CARDS_DIR / f"{tf}.md").write_text(_card_md(card))
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scope", choices=("all", "missing_only"), default="all")
    ap.add_argument("--limit", type=int, default=5)
    ap.add_argument("--sleep", type=float, default=0.4)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    for d in (RAW_DIR, CARDS_DIR):
        d.mkdir(parents=True, exist_ok=True)

    scope_df = _load_scope()
    print(f"[init] 08d scope: {len(scope_df)} TFs "
          f"(GREmLN top-25 + GENIE3 top-25 union)", flush=True)

    # Seed from NB-04 before live searches (skip when --force: we will re-search).
    seeded = 0
    if not args.force:
        for _, row in scope_df.iterrows():
            tf = row["TF"]
            jpath = CARDS_DIR / f"{tf}.json"
            if jpath.exists():
                continue
            if _seed_from_nb04(tf):
                seeded += 1
                card = json.loads(jpath.read_text())
                card["model_context"] = _model_context(row)
                jpath.write_text(json.dumps(card, indent=2))
    if seeded:
        print(f"[seed] copied {seeded} TF(s) from NB-04", flush=True)

    client = _make_client()
    h = client.health()
    print(f"[health] reachable={getattr(h, 'reachable', None)} "
          f"exit={getattr(h, 'exit_code', None)}", flush=True)
    if not getattr(h, "reachable", False):
        raise SystemExit("Paperclip not reachable — check PAPERCLIP_API_KEY / network.")

    done = skipped = 0
    t0 = time.time()
    for n, (_, row) in enumerate(scope_df.iterrows(), 1):
        tf = row["TF"]
        jpath = CARDS_DIR / f"{tf}.json"
        ctx = _model_context(row)
        card = (json.loads(jpath.read_text()) if jpath.exists()
                else _card_skeleton(tf, ctx))
        has_raw = (RAW_DIR / f"{tf}.txt").exists()
        if (card.get("status") in ("complete", "searched_pending_grading")
                and has_raw and not args.force):
            if args.scope == "missing_only":
                skipped += 1
                continue
            skipped += 1
            print(f"[{n}/{len(scope_df)}] {tf}: skip (status={card['status']})", flush=True)
            continue
        if args.scope == "missing_only" and has_raw and not args.force:
            skipped += 1
            continue
        card["model_context"] = ctx
        hits_by_tier, n_hits = run_for_tf(client, tf, ctx, args.limit, args.sleep)
        ordered = []
        for tier in EVIDENCE_TIERS:
            ordered += hits_by_tier.get(tier, [])
        card["top_papers"] = ordered[:10]
        card["status"] = "searched_pending_grading"
        card["raw_output_path"] = f"data/paperclip/nb08d/raw/{tf}.txt"
        card["phenotype_label"] = PRIMARY_PHENOTYPE
        card["search_terms"] = SEARCH_TERMS_FLAT
        jpath.write_text(json.dumps(card, indent=2))
        (CARDS_DIR / f"{tf}.md").write_text(_card_md(card))
        done += 1
        el = time.time() - t0
        print(f"[{n}/{len(scope_df)}] {tf}: {n_hits} unique hits  "
              f"(done={done} skip={skipped} elapsed={el:.0f}s)", flush=True)
    print(f"[finish] searched={done} skipped={skipped} "
          f"total_elapsed={time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
