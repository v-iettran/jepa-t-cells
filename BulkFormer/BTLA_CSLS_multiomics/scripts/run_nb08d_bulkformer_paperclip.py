#!/usr/bin/env python
"""08d (BulkFormer) live runner — Paperclip searches for the BulkFormer CSLS top-25.

Mirrors ``run_nb08d_paperclip.py`` but scopes to ``btla_tf_bulkformer_top25.csv``
and writes cards into ``data/paperclip/nb08d_bulkformer/``. Reuses existing nb08d /
nb04 live raw logs + cards for overlapping TFs. Idempotent: a TF whose card is
already ``searched_pending_grading``/``complete`` (with raw queries) is skipped
unless ``--force``.

This SDK build requires an explicit ``-s/--source`` flag, so searches run against
the broad ``abstracts`` corpus by default (override with ``--source``).

Run from repo root (needs network + PAPERCLIP_API_KEY):
    PAPERCLIP_API_KEY=... python scripts/run_nb08d_bulkformer_paperclip.py
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_nb04_paperclip import (  # noqa: E402
    EVIDENCE_TIERS,
    PRIMARY_PHENOTYPE,
    SEARCH_TERMS_FLAT,
    SEARCH_TERMS_GRADED,
    _card_md,
    _card_skeleton,
    _make_client,
    _to_card_paper,
    parse_paperclip_output,
)

RES08 = ROOT / "results" / "btla_csls_multiomics"
PAPERCLIP_DIR = ROOT / "data" / "paperclip" / "nb08d_bulkformer"
RAW_DIR = PAPERCLIP_DIR / "raw"
CARDS_DIR = PAPERCLIP_DIR / "evidence_cards"
# Reuse sources, most-specific first.
NB08D = ROOT / "data" / "paperclip" / "nb08d"
NB04 = ROOT / "data" / "paperclip" / "nb04"


def _load_scope() -> pd.DataFrame:
    bf = pd.read_csv(RES08 / "btla_tf_bulkformer_top25.csv")
    rows = []
    for _, r in bf.iterrows():
        rows.append({
            "TF": r["gene"],
            "model_source": "BulkFormer",
            "bulkformer_csls_rank": float(r["bulkformer_csls_rank"]),
            "bulkformer_csls_score": float(r.get("bulkformer_csls_score", float("nan"))),
            "bulkformer_fold_enrichment": float(r.get("bulkformer_fold_enrichment", float("nan"))),
            "is_BTLA_vs_TCR_seed": bool(r.get("is_BTLA_vs_TCR_seed", False)),
        })
    return pd.DataFrame(rows).sort_values("bulkformer_csls_rank").reset_index(drop=True)


def _model_context(row) -> dict:
    return {
        "model_source": "BulkFormer",
        "in_bulkformer_top25": True,
        "bulkformer_csls_rank": row["bulkformer_csls_rank"],
        "bulkformer_csls_score": row["bulkformer_csls_score"],
        "bulkformer_fold_enrichment": row["bulkformer_fold_enrichment"],
        "is_BTLA_vs_TCR_seed": bool(row["is_BTLA_vs_TCR_seed"]),
        "selection_reason": "08d_bulkformer_top25",
    }


def _raw_has_queries(path: Path) -> bool:
    return path.exists() and "-- QUERY:" in path.read_text()


def _seed_from(prev_dir: Path, tf: str, ctx: dict) -> bool:
    """Copy a prior live raw log + card (nb08d or nb04) into this scope. Returns True if seeded."""
    prev_raw = prev_dir / "raw" / f"{tf}.txt"
    if not _raw_has_queries(prev_raw):
        return False
    shutil.copy2(prev_raw, RAW_DIR / f"{tf}.txt")
    prev_card = prev_dir / "evidence_cards" / f"{tf}.json"
    card = json.loads(prev_card.read_text()) if prev_card.exists() else _card_skeleton(tf, ctx)
    card["model_context"] = ctx
    card["raw_output_path"] = f"data/paperclip/nb08d_bulkformer/raw/{tf}.txt"
    card.setdefault("phenotype_label", PRIMARY_PHENOTYPE)
    card.setdefault("search_terms", SEARCH_TERMS_FLAT)
    if card.get("status") not in ("complete", "searched_pending_grading"):
        card["status"] = "searched_pending_grading"
    (CARDS_DIR / f"{tf}.json").write_text(json.dumps(card, indent=2))
    (CARDS_DIR / f"{tf}.md").write_text(_card_md(card))
    return True


def run_for_tf(client, tf, ctx, source, per_query_limit, sleep_s):
    raw = [f"# Paperclip search results — {tf}",
           f"# Primary phenotype: {PRIMARY_PHENOTYPE}",
           f"# Source: {source}",
           f"# Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}",
           f"# Model context (read-only): {json.dumps(ctx)}", ""]
    hits_by_tier, seen = {}, {}
    for tier, terms in SEARCH_TERMS_GRADED.items():
        raw.append(f"\n### [{tier}]")
        for term in terms:
            q = f'"{tf}" AND "{term}"'
            try:
                res = client.search(q, limit=per_query_limit, source=source)
                out = res.output or ""
            except Exception as e:  # noqa: BLE001
                raw.append(f"\n-- QUERY: {q}\n!! search error: {e!r}")
                time.sleep(sleep_s)
                continue
            recs = parse_paperclip_output(out)
            raw.append(f"\n-- QUERY: {q}  ({len(recs)} hits)")
            raw.append(out or "(no formatted output)")
            for rec in recs:
                cp = _to_card_paper(rec)
                k = cp["DOI"] or cp["id"] or cp["title"]
                if k and k not in seen:
                    seen[k] = cp
                    hits_by_tier.setdefault(tier, []).append(cp)
            time.sleep(sleep_s)
    (RAW_DIR / f"{tf}.txt").write_text("\n".join(raw) + "\n")
    return hits_by_tier, len(seen)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scope", choices=("all", "missing_only"), default="all")
    ap.add_argument("--source", default="abstracts")
    ap.add_argument("--limit", type=int, default=5)
    ap.add_argument("--sleep", type=float, default=0.3)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    for d in (RAW_DIR, CARDS_DIR):
        d.mkdir(parents=True, exist_ok=True)

    scope_df = _load_scope()
    print(f"[init] BulkFormer 08d scope: {len(scope_df)} TFs", flush=True)

    # Seed from prior live logs (nb08d then nb04) before live searches.
    seeded = 0
    if not args.force:
        for _, row in scope_df.iterrows():
            tf = row["TF"]
            if _raw_has_queries(RAW_DIR / f"{tf}.txt"):
                continue
            ctx = _model_context(row)
            if _seed_from(NB08D, tf, ctx) or _seed_from(NB04, tf, ctx):
                seeded += 1
    if seeded:
        print(f"[seed] copied {seeded} TF(s) from prior live logs", flush=True)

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
        has_raw = _raw_has_queries(RAW_DIR / f"{tf}.txt")
        if has_raw and not args.force:
            skipped += 1
            print(f"[{n}/{len(scope_df)}] {tf}: skip (already searched)", flush=True)
            continue
        card = json.loads(jpath.read_text()) if jpath.exists() else _card_skeleton(tf, ctx)
        card["model_context"] = ctx
        hits_by_tier, n_hits = run_for_tf(client, tf, ctx, args.source, args.limit, args.sleep)
        ordered = []
        for tier in EVIDENCE_TIERS:
            ordered += hits_by_tier.get(tier, [])
        card["top_papers"] = ordered[:10]
        card["status"] = "searched_pending_grading"
        card["raw_output_path"] = f"data/paperclip/nb08d_bulkformer/raw/{tf}.txt"
        card["phenotype_label"] = PRIMARY_PHENOTYPE
        card["search_terms"] = SEARCH_TERMS_FLAT
        jpath.write_text(json.dumps(card, indent=2))
        (CARDS_DIR / f"{tf}.md").write_text(_card_md(card))
        done += 1
        print(f"[{n}/{len(scope_df)}] {tf}: {n_hits} unique hits  "
              f"(done={done} skip={skipped} elapsed={time.time() - t0:.0f}s)", flush=True)
    print(f"[finish] searched={done} skipped={skipped} "
          f"total_elapsed={time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
