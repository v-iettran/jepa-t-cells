#!/usr/bin/env python
"""NB-04 Stage 2 live runner — Paperclip searches for the frozen TF candidates.

Mirrors notebook cell 8.5 but runs standalone (network only works outside the
sandbox). Idempotent + per-TF checkpointed: a TF whose card is already
`searched_pending_grading`/`complete` is skipped unless --force.

The Paperclip SDK returns hits only in the formatted `.output` text (the
structured `.papers`/`result_data` payload is empty), so we parse `.output`.
We never invent PMIDs/DOIs — only fields present in the output are recorded.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
PAPERCLIP_DIR = ROOT / "data" / "paperclip" / "nb04"
RAW_DIR = PAPERCLIP_DIR / "raw"
CARDS_DIR = PAPERCLIP_DIR / "evidence_cards"
LIB = os.path.expanduser("~/.paperclip/lib")
if LIB not in sys.path:
    sys.path.insert(0, LIB)

PRIMARY_PHENOTYPE = "TCR inhibition"
SEARCH_TERMS_GRADED = {
    "direct TCR inhibition evidence": [
        "TCR inhibition", "TCR signalling inhibition",
    ],
    "checkpoint/exhaustion/dysfunction evidence": [
        "T cell exhaustion", "CD8 T cell dysfunction", "T cell anergy",
        "chronic TCR stimulation", "checkpoint receptor", "BTLA T cell",
        "PDCD1 CTLA4 HAVCR2 LAG3 TIGIT", "tumour infiltrating lymphocyte dysfunction",
        "CAR T exhaustion",
    ],
    "broader T-cell activation/differentiation evidence": [
        "T cell inhibition", "negative regulation of T cell activation",
    ],
}
EVIDENCE_TIERS = [
    "direct TCR inhibition evidence",
    "checkpoint/exhaustion/dysfunction evidence",
    "broader T-cell activation/differentiation evidence",
    "immune/cancer context only",
    "no relevant evidence found",
]
SEARCH_TERMS_FLAT = [t for terms in SEARCH_TERMS_GRADED.values() for t in terms]
_STRONG_REASONS = ("cd8_strong", "cd4_strong", "gremln_strong")

_HDR = re.compile(r"^\s{1,}(\d+)\.\s+(.*)$")


def parse_paperclip_output(text: str) -> list[dict]:
    """Parse the Paperclip formatted `.output` into per-paper records.

    Only records fields actually present in the output — never fabricates
    PMIDs/DOIs. Returns [] when no papers were found.
    """
    if not text:
        return []
    lines = text.splitlines()
    starts = []
    for i, ln in enumerate(lines):
        m = _HDR.match(ln)
        if m and (len(ln) - len(ln.lstrip())) >= 2 and m.group(2).strip():
            starts.append((i, m.group(2).strip()))
    records = []
    for idx, (i, title) in enumerate(starts):
        end = starts[idx + 1][0] if idx + 1 < len(starts) else len(lines)
        block = [l.strip() for l in lines[i + 1:end] if l.strip()]
        rec = {"title": title, "authors": "", "id": "", "source": "",
               "year": "", "doi": "", "url": "", "snippet": ""}
        for b in block:
            if b.startswith("http"):
                rec["url"] = b
                if "doi.org/" in b:
                    rec["doi"] = b.split("doi.org/", 1)[1].strip()
            elif " · " in b:
                parts = [p.strip() for p in b.split(" · ")]
                rec["id"] = parts[0] if len(parts) > 0 else ""
                rec["source"] = parts[1] if len(parts) > 1 else ""
                rec["year"] = parts[2] if len(parts) > 2 else ""
            elif b.startswith('"'):
                rec["snippet"] = b.strip('"').strip()
            elif not rec["authors"]:
                rec["authors"] = b
    # normalise to card schema
        records.append(rec)
    return records


def _to_card_paper(rec: dict) -> dict:
    pmid = rec["id"] if rec["id"].isdigit() else ""
    return {
        "title": rec["title"],
        "PMID": pmid,
        "DOI": rec["doi"],
        "year": rec["year"],
        "journal": rec["source"],
        "id": rec["id"],
        "url": rec["url"],
        "note": rec["snippet"][:400],
    }


def _card_md(card: dict) -> str:
    papers = card["top_papers"]
    if papers:
        plines = "\n".join(
            f"- {p.get('title','')} (PMID: {p.get('PMID','')}; DOI: {p.get('DOI','')}) — {p.get('note','')}"
            for p in papers
        )
    else:
        plines = "_(none recorded)_"
    return f"""# Paperclip evidence card — {card['TF']}

- **Phenotype label:** {card['phenotype_label']}
- **Status:** {card['status']}
- **Summary judgement:** {card['summary_judgement']}
- **Evidence tier:** {card['evidence_tier'] or '_(blank)_'}
- **Direction:** {card['direction']}
- **Evidence types:** {', '.join(card['evidence_types']) or '_(none)_'}
- **Cell context:** {', '.join(card['cell_context']) or '_(none)_'}
- **Species:** {card['species']}
- **Confidence (1-5):** {card['confidence_score_1_to_5']}

## Top papers
{plines}

## Key pathways / targets
{card['key_pathways_or_targets'] or '_(none)_'}

## Contradictory evidence
{card['contradictory_evidence'] or '_(none)_'}

## Short rationale
{card['short_rationale'] or '_(pending)_'}

## Search terms (graded)
""" + "\n".join(
        f"- **{tier}**: " + "; ".join(terms) for tier, terms in SEARCH_TERMS_GRADED.items()
    ) + f"\n\n_Raw output:_ `{card['raw_output_path']}`\n"


def _card_skeleton(tf: str, model_ctx: dict) -> dict:
    return {
        "TF": tf,
        "phenotype_label": PRIMARY_PHENOTYPE,
        "status": "pending_review",
        "summary_judgement": "pending_review",
        "evidence_tier": "",
        "direction": "unclear",
        "evidence_types": [],
        "cell_context": [],
        "species": "unclear",
        "top_papers": [],
        "key_pathways_or_targets": "",
        "contradictory_evidence": "",
        "confidence_score_1_to_5": None,
        "short_rationale": "",
        "raw_output_path": f"data/paperclip/nb04/raw/{tf}.txt",
        "search_terms": SEARCH_TERMS_FLAT,
        "model_context": model_ctx,
    }


def _model_context(row) -> dict:
    """Build card context from NB-04 final-36 CSV or legacy union CSV."""
    if "model_source" in row.index:
        ms = row["model_source"]
        return {
            "in_cd8_genie3": ms in ("GENIE3 CD8", "multiple"),
            "in_cd4_genie3": ms in ("GENIE3 CD4", "multiple"),
            "in_gremln": ms == "GREmLN",
            "model_support_count": int(row["model_support_count"]),
            "pre_paperclip_priority_tier": "",
            "cd8_best_candidate_tier": row.get("cd8_candidate_tier", ""),
            "cd4_candidate_tier": row.get("cd4_candidate_tier", ""),
            "gremln_candidate_tier": row.get("gremln_candidate_tier", ""),
            "crispri_validation_label": row.get("crispri_validation_label", ""),
            "selection_reason": "strong_scope",
            "model_source": ms,
        }
    return {
        "in_cd8_genie3": bool(row["in_cd8_genie3"]),
        "in_cd4_genie3": bool(row["in_cd4_genie3"]),
        "in_gremln": bool(row["in_gremln"]),
        "model_support_count": int(row["model_support_count"]),
        "pre_paperclip_priority_tier": row["pre_paperclip_priority_tier"],
        "cd8_best_candidate_tier": row["cd8_best_candidate_tier"],
        "cd4_candidate_tier": row["cd4_candidate_tier"],
        "gremln_candidate_tier": row["gremln_candidate_tier"],
        "crispri_validation_label": row["crispri_validation_label"],
        "selection_reason": row["selection_reason"],
    }


def _scope_rows(df, scope):
    if scope == "all":
        return df
    if scope == "tier12":
        return df[df["pre_paperclip_priority_tier"].isin(["tier_1", "tier_2"])]
    if scope == "strong_only":
        mask = df["selection_reason"].apply(
            lambda s: any(r in str(s).split(";") for r in _STRONG_REASONS))
        return df[mask]
    raise ValueError(f"unknown scope {scope!r}")


def _make_client():
    from gxl_paperclip import PaperclipClient, APIKeyAuth, FileCredentialsAuth
    key = os.getenv("PAPERCLIP_API_KEY", "").strip()
    auth = APIKeyAuth(key) if key else FileCredentialsAuth()
    return PaperclipClient(auth=auth)


def run_for_tf(client, tf, model_ctx, per_query_limit, sleep_s):
    raw = [f"# Paperclip search results — {tf}",
           f"# Primary phenotype: {PRIMARY_PHENOTYPE}",
           f"# Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}",
           f"# Model context (read-only): {json.dumps(model_ctx)}", ""]
    hits_by_tier, seen = {}, {}
    for tier, terms in SEARCH_TERMS_GRADED.items():
        raw.append(f"\n### [{tier}]")
        for term in terms:
            q = f'"{tf}" AND "{term}"'
            try:
                res = client.search(q, limit=per_query_limit)
                out = res.output or ""
            except Exception as e:  # noqa: BLE001
                raw.append(f"\n-- QUERY: {q}\n!! search error: {e!r}")
                time.sleep(sleep_s)
                continue
            recs = parse_paperclip_output(out)
            raw.append(f"\n-- QUERY: {q}  ({len(recs)} hits)")
            raw.append(out or "(no formatted output)")
            for rec in recs:
                card_p = _to_card_paper(rec)
                k = card_p["DOI"] or card_p["id"] or card_p["title"]
                if k and k not in seen:
                    seen[k] = card_p
                    hits_by_tier.setdefault(tier, []).append(card_p)
            time.sleep(sleep_s)
    (RAW_DIR / f"{tf}.txt").write_text("\n".join(raw) + "\n")
    return hits_by_tier, len(seen)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scope", default="strong_only")
    ap.add_argument("--limit", type=int, default=5)
    ap.add_argument("--sleep", type=float, default=0.4)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    for d in (RAW_DIR, CARDS_DIR):
        d.mkdir(parents=True, exist_ok=True)

    final36_path = RES / "nb04_final_36_tf_combined.csv"
    if final36_path.exists():
        union = pd.read_csv(final36_path)
        if args.scope == "strong_only":
            scope_df = union  # all rows are strong-scope by construction
        else:
            scope_df = _scope_rows(union, args.scope)
    else:
        legacy = RES / "nb04_model_candidate_union_pre_paperclip.csv"
        if not legacy.exists():
            raise FileNotFoundError(
                f"Neither {final36_path.name} nor {legacy.name} found — run NB-04 first."
            )
        union = pd.read_csv(legacy)
        scope_df = _scope_rows(union, args.scope)
    print(f"[init] pool={len(union)} TFs; scope={args.scope!r} -> {len(scope_df)} TFs",
          flush=True)

    client = _make_client()
    h = client.health()
    print(f"[health] reachable={getattr(h,'reachable',None)} exit={getattr(h,'exit_code',None)}",
          flush=True)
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
        if card.get("status") in ("complete", "searched_pending_grading") and not args.force:
            skipped += 1
            print(f"[{n}/{len(scope_df)}] {tf}: skip (status={card['status']})", flush=True)
            continue
        card["model_context"] = ctx
        hits_by_tier, n_hits = run_for_tf(client, tf, ctx, args.limit, args.sleep)
        ordered = []
        for tier in EVIDENCE_TIERS:
            ordered += hits_by_tier.get(tier, [])
        card["top_papers"] = ordered[:10]
        card["status"] = "searched_pending_grading"
        card["raw_output_path"] = f"data/paperclip/nb04/raw/{tf}.txt"
        jpath.write_text(json.dumps(card, indent=2))
        (CARDS_DIR / f"{tf}.md").write_text(_card_md(card))
        done += 1
        el = time.time() - t0
        print(f"[{n}/{len(scope_df)}] {tf}: {n_hits} unique hits  "
              f"(done={done} skip={skipped} elapsed={el:.0f}s)", flush=True)
    print(f"[finish] searched={done} skipped={skipped} total_elapsed={time.time()-t0:.0f}s",
          flush=True)


if __name__ == "__main__":
    main()
