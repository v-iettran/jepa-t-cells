#!/usr/bin/env python
"""08d-style Paperclip search for a JEPA (or other) BTLA CSLS top-25 track."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import pandas as pd

JEPA_ROOT = Path(__file__).resolve().parent.parent
CSLS_ROOT = JEPA_ROOT.parent / "BulkFormer" / "BTLA_CSLS_multiomics"
sys.path.insert(0, str(CSLS_ROOT / "scripts"))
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


def _load_scope(model_slug: str, out_root: Path) -> pd.DataFrame:
    top25 = pd.read_csv(out_root / "results" / model_slug / f"btla_tf_{model_slug}_top25.csv")
    rank_col = f"{model_slug}_csls_rank"
    score_col = f"{model_slug}_csls_score"
    fe_col = f"{model_slug}_fold_enrichment"
    rows = []
    for _, r in top25.iterrows():
        rows.append({
            "TF": r["gene"],
            "model_source": model_slug,
            rank_col: float(r[rank_col]),
            score_col: float(r.get(score_col, float("nan"))),
            fe_col: float(r.get(fe_col, float("nan"))),
            "is_BTLA_vs_TCR_seed": bool(r.get("is_BTLA_vs_TCR_seed", False)),
        })
    return pd.DataFrame(rows).sort_values(rank_col).reset_index(drop=True)


def _model_context(row, model_slug: str) -> dict:
    return {
        "model_source": model_slug,
        f"in_{model_slug}_top25": True,
        f"{model_slug}_csls_rank": row[f"{model_slug}_csls_rank"],
        f"{model_slug}_csls_score": row[f"{model_slug}_csls_score"],
        f"{model_slug}_fold_enrichment": row[f"{model_slug}_fold_enrichment"],
        "is_BTLA_vs_TCR_seed": bool(row["is_BTLA_vs_TCR_seed"]),
        "selection_reason": f"08d_{model_slug}_top25",
    }


def _raw_has_queries(path: Path) -> bool:
    return path.exists() and "-- QUERY:" in path.read_text()


def _seed_from(prev_dir: Path, tf: str, ctx: dict, raw_dir: Path, cards_dir: Path, rel_prefix: str) -> bool:
    prev_raw = prev_dir / "raw" / f"{tf}.txt"
    if not _raw_has_queries(prev_raw):
        return False
    shutil.copy2(prev_raw, raw_dir / f"{tf}.txt")
    prev_card = prev_dir / "evidence_cards" / f"{tf}.json"
    card = json.loads(prev_card.read_text()) if prev_card.exists() else _card_skeleton(tf, ctx)
    card["model_context"] = ctx
    card["raw_output_path"] = f"{rel_prefix}/raw/{tf}.txt"
    card.setdefault("phenotype_label", PRIMARY_PHENOTYPE)
    card.setdefault("search_terms", SEARCH_TERMS_FLAT)
    if card.get("status") not in ("complete", "searched_pending_grading"):
        card["status"] = "searched_pending_grading"
    (cards_dir / f"{tf}.json").write_text(json.dumps(card, indent=2))
    (cards_dir / f"{tf}.md").write_text(_card_md(card))
    return True


def run_for_tf(client, tf, ctx, source, per_query_limit, sleep_s, raw_dir: Path):
    raw = [
        f"# Paperclip search results — {tf}",
        f"# Primary phenotype: {PRIMARY_PHENOTYPE}",
        f"# Source: {source}",
        f"# Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"# Model context (read-only): {json.dumps(ctx)}",
        "",
    ]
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
    (raw_dir / f"{tf}.txt").write_text("\n".join(raw) + "\n")
    return hits_by_tier, len(seen)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-slug", required=True)
    ap.add_argument("--out-root", type=Path, default=JEPA_ROOT / "BTLA-embedding")
    ap.add_argument("--scope", choices=("all", "missing_only"), default="all")
    ap.add_argument("--source", default="abstracts")
    ap.add_argument("--limit", type=int, default=5)
    ap.add_argument("--sleep", type=float, default=0.3)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    paperclip_dir = args.out_root / "data" / "paperclip" / f"nb08d_{args.model_slug}"
    raw_dir = paperclip_dir / "raw"
    cards_dir = paperclip_dir / "evidence_cards"
    rel_prefix = f"data/paperclip/nb08d_{args.model_slug}"
    for d in (raw_dir, cards_dir):
        d.mkdir(parents=True, exist_ok=True)

    scope_df = _load_scope(args.model_slug, args.out_root)
    print(f"[init] {args.model_slug} 08d scope: {len(scope_df)} TFs", flush=True)

    seed_dirs = [
        CSLS_ROOT / "data" / "paperclip" / "nb08d_bulkformer",
        CSLS_ROOT / "data" / "paperclip" / "nb08d",
        CSLS_ROOT / "data" / "paperclip" / "nb04",
    ]
    seeded = 0
    if not args.force:
        for _, row in scope_df.iterrows():
            tf = row["TF"]
            if _raw_has_queries(raw_dir / f"{tf}.txt"):
                continue
            ctx = _model_context(row, args.model_slug)
            for prev in seed_dirs:
                if _seed_from(prev, tf, ctx, raw_dir, cards_dir, rel_prefix):
                    seeded += 1
                    break
    if seeded:
        print(f"[seed] copied {seeded} TF(s) from prior live logs", flush=True)

    client = _make_client()
    h = client.health()
    print(f"[health] reachable={getattr(h, 'reachable', None)} exit={getattr(h, 'exit_code', None)}", flush=True)
    if not getattr(h, "reachable", False):
        raise SystemExit("Paperclip not reachable — check PAPERCLIP_API_KEY / network.")

    done = skipped = 0
    t0 = time.time()
    for n, (_, row) in enumerate(scope_df.iterrows(), 1):
        tf = row["TF"]
        jpath = cards_dir / f"{tf}.json"
        ctx = _model_context(row, args.model_slug)
        if _raw_has_queries(raw_dir / f"{tf}.txt") and not args.force:
            skipped += 1
            print(f"[{n}/{len(scope_df)}] {tf}: skip (already searched)", flush=True)
            continue
        card = json.loads(jpath.read_text()) if jpath.exists() else _card_skeleton(tf, ctx)
        card["model_context"] = ctx
        hits_by_tier, n_hits = run_for_tf(client, tf, ctx, args.source, args.limit, args.sleep, raw_dir)
        ordered = []
        for tier in EVIDENCE_TIERS:
            ordered += hits_by_tier.get(tier, [])
        card["top_papers"] = ordered[:10]
        card["status"] = "searched_pending_grading"
        card["raw_output_path"] = f"{rel_prefix}/raw/{tf}.txt"
        card["phenotype_label"] = PRIMARY_PHENOTYPE
        card["search_terms"] = SEARCH_TERMS_FLAT
        jpath.write_text(json.dumps(card, indent=2))
        (cards_dir / f"{tf}.md").write_text(_card_md(card))
        done += 1
        print(f"[{n}/{len(scope_df)}] {tf}: {n_hits} unique hits (done={done} skip={skipped})", flush=True)
    print(f"[finish] searched={done} skipped={skipped} elapsed={time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
