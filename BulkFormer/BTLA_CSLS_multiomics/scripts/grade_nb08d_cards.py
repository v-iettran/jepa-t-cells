#!/usr/bin/env python
"""08d — grade Paperclip evidence cards for GREmLN/GENIE3 top-25 TFs.

1. Copies `complete` judgements from NB-04 cards when the same TF was graded there.
2. Applies the curated NB-04 grade table (`grade_nb04_cards.G`) for any remaining
   `searched_pending_grading` cards in scope.
3. Leaves ungraded cards as `searched_pending_grading` / `pending_review`.

Run after `run_nb08d_paperclip.py`:
    python scripts/grade_nb08d_cards.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from grade_nb04_cards import G, card_md  # noqa: E402
from grade_nb04_cards import (  # noqa: E402
    ACT,
    CHIP,
    CTX,
    EXPR,
    INH,
    OPP,
    PERT,
    REG,
    REV,
    T1,
    T2,
    T3,
    T4,
    T5,
    UNC,
)

RES08 = ROOT / "results" / "btla_csls_multiomics"
CARDS = ROOT / "data" / "paperclip" / "nb08d" / "evidence_cards"
NB04_CARDS = ROOT / "data" / "paperclip" / "nb04" / "evidence_cards"

# First-pass grades for 08d-only top-25 TFs (grounded in returned Paperclip hits).
G08 = {
    "ATF4": dict(
        j="moderate", tier=T3, dirn=ACT, types=[EXPR, PERT], ctx=["CD4 T cell"],
        sp="both", conf=3,
        paths="integrated stress/ATF4; CD4 metabolic reprogramming; activation-induced proliferation readiness",
        contra="ATF4 literature supports activation/readiness and stress adaptation, not a canonical inhibitory/checkpoint TF",
        rat="Returned papers include ATF4 regulating CD4+ T-cell immune responses/metabolic reprogramming and a basal "
            "ATF4 level promoting activation-induced proliferation readiness. Broader T-cell activation biology, "
            "activation/effector confounder for 'TCR inhibition'."),
    "BCL3": dict(
        j="no direct evidence found", tier=T5, dirn=UNC, types=[REV], ctx=["mixed/unclear"],
        sp="both", conf=1,
        paths="NF-κB/IκB family; solid-tumour oncogene reviews",
        contra="Hits are generic BCL3 cancer reviews or non-gene confounders (plasma chemistry BCl3); no T-cell-intrinsic inhibition",
        rat="No BCL3-specific T-cell inhibition/exhaustion literature in returned hits; mostly oncogene/solid-tumour "
            "reviews. GREmLN/GENIE3 candidate — exploratory."),
    "CHD2": dict(
        j="no direct evidence found", tier=T5, dirn=UNC, types=[REV], ctx=["mixed/unclear"],
        sp="human", conf=1,
        paths="chromatin remodelling; neurodevelopment/epilepsy",
        contra="Literature is CHD2 haploinsufficiency/epilepsy; no T-cell checkpoint or TCR-inhibition evidence",
        rat="Returned hits concern CHD2-related CNS pathologies/epilepsy chromatin remodelling, not T-cell biology. "
            "No relevant TCR-inhibition evidence."),
    "DTL": dict(
        j="no direct evidence found", tier=T5, dirn=UNC, types=[REV], ctx=["mixed/unclear"],
        sp="human", conf=1,
        paths="(none T-cell specific)",
        contra="Gene-symbol collision with unrelated 'DTL' acronyms; melanoma DTL ≠ T-cell programme",
        rat="Top hits include unrelated DTL abbreviations and generic TCR-immunotherapy reviews; no credible DTL "
            "T-cell-intrinsic inhibition signal."),
    "FOSL2": dict(
        j="moderate", tier=T3, dirn=CTX, types=[EXPR, REG], ctx=["CD4 T cell"],
        sp="human", conf=3,
        paths="AP-1/FOSL2; Th17 co-regulation with FOSL1",
        contra="Much FOSL2 literature is endocrine/oncology; T-cell evidence is Th17-focused rather than exhaustion",
        rat="Paperclip returned FOSL1/FOSL2 co-regulating human Th17 responses — AP-1 family T-cell differentiation "
            "evidence, context-dependent for inhibition/exhaustion."),
    "FOXM1": dict(
        j="weak", tier=T4, dirn=CTX, types=[REV, EXPR], ctx=["tumour cell", "mixed/unclear"],
        sp="both", conf=2,
        paths="cell-cycle/FoxM1; tumour immunotherapy combination reviews",
        contra="FOXM1 is a master cell-cycle oncogene; immunotherapy papers are tumour-extrinsic/combination context",
        rat="Hits are FoxM1 cell-cycle/oncology and 'FOXM1 inhibition enhances immunotherapy outcome' — immune/cancer "
            "context only, weak for T-cell-intrinsic TCR inhibition."),
    "GADD45A": dict(
        j="weak", tier=T4, dirn=CTX, types=[EXPR, PERT], ctx=["mixed/unclear"],
        sp="mouse", conf=2,
        paths="stress/DNA-damage response; autoimmunity (Gadd45 family)",
        contra="Autoimmunity papers are family-level; little direct CD4/CD8 TCR-inhibition mechanism",
        rat="Returned Gadd45β/γ autoimmunity and stress-response literature — immune context but not specific "
            "checkpoint/TCR-inhibition evidence for GADD45A."),
    "HOXC5": dict(
        j="no direct evidence found", tier=T5, dirn=UNC, types=[REV], ctx=["tumour cell"],
        sp="human", conf=1,
        paths="HOX transcription factors in cancer",
        contra="HOX-family tumour reviews; no HOXC5 T-cell literature among returned hits",
        rat="Only generic HOX-oncology and incidental TCR-signalling reviews; no HOXC5 T-cell-intrinsic evidence."),
    "IL24": dict(
        j="weak", tier=T4, dirn=CTX, types=[EXPR, REV], ctx=["mixed/unclear"],
        sp="human", conf=2,
        paths="IL-24 immunobiology; tumour immune modulation",
        contra="IL-24 T-cell activity paper is patient/tumour context, not a core exhaustion TF programme",
        rat="Returned IL-24 immunobiology and regulation of T-cell activity in colorectal cancer patients — "
            "immune/cancer context, weak for direct TCR-inhibition mechanism."),
    "JUN": dict(
        j="weak", tier=T3, dirn=ACT, types=[EXPR, REV], ctx=["mixed/unclear"],
        sp="both", conf=2,
        paths="AP-1/c-Jun signalling; proliferation and stress responses",
        contra="Predominantly oncology/neurotoxicity; c-Jun is an activation AP-1 component",
        rat="c-Jun/AP-1 hits are broad signalling/oncology reviews with generic TCR-signalling overlap — "
            "activation/effector confounder, weak for inhibition."),
    "KIF22": dict(
        j="no direct evidence found", tier=T5, dirn=UNC, types=[EXPR], ctx=["tumour cell"],
        sp="human", conf=1,
        paths="kinesin/mitosis; cancer proliferation",
        contra="KIF22 literature is mitosis and solid-tumour proliferation; no T-cell programme",
        rat="Returned KIF22 papers concern mitosis and gastric-cancer proliferation/migration — no T-cell-intrinsic "
            "inhibition evidence. GREmLN-only exploratory hit."),
    "MAF": dict(
        j="moderate", tier=T2, dirn=INH, types=[PERT, EXPR, REG], ctx=["CD4 T cell", "γδ T cell"],
        sp="both", conf=4,
        paths="c-Maf tolerance; γδT17/RasGRP1; pioneer TF in lymphocytes",
        contra="c-Maf also supports certain effector programmes (e.g. γδT17); context-dependent",
        rat="Strong returned hit: 'c-MAF, a Swiss Army Knife for Tolerance in Lymphocytes' plus RasGRP1→c-Maf "
            "γδ-thymocyte programming — checkpoint/tolerance biology, promotes inhibitory/tolerant states."),
    "MDM2": dict(
        j="weak", tier=T4, dirn=CTX, types=[REV], ctx=["tumour cell", "mixed/unclear"],
        sp="human", conf=2,
        paths="p53–MDM2 axis; MDM2 inhibitors in cancer immunotherapy",
        contra="Immunotherapy synergy is pharmacologic/tumour-context, not MDM2 as a T-cell exhaustion TF",
        rat="MDM2 inhibitor + immunotherapy reviews dominate hits — immune/cancer combination context only."),
    "MSC": dict(
        j="no direct evidence found", tier=T5, dirn=UNC, types=[REV], ctx=["mixed/unclear"],
        sp="human", conf=1,
        paths="(none specific to TF MSC/musculin)",
        contra="Acronym collision with mesenchymal stromal cells suppressing TCR signalling",
        rat="Top 'MSC' hits refer to mesenchymal stromal cells, not the MSC transcription factor — no credible "
            "TF-specific T-cell inhibition evidence."),
    "MYBL2": dict(
        j="no direct evidence found", tier=T5, dirn=UNC, types=[REV], ctx=["tumour cell"],
        sp="human", conf=1,
        paths="cell-cycle/MYBL2; cancer plasticity",
        contra="Pure oncology/cell-cycle literature",
        rat="MYBL2 hits are prostate/AML cancer plasticity and CDK2 vulnerability — no T-cell-intrinsic evidence."),
    "MYC": dict(
        j="weak", tier=T4, dirn=ACT, types=[REV, EXPR], ctx=["mixed/unclear"],
        sp="both", conf=2,
        paths="MYC metabolism; oncoimmunology",
        contra="MYC drives proliferation/activation programmes; inhibition is anti-tumour not pro-exhaustion",
        rat="Returned MYC-oncoimmunology/metabolism reviews — immune/cancer context with activation confounder, "
            "not a TCR-inhibition TF."),
    "NCALD": dict(
        j="no direct evidence found", tier=T5, dirn=UNC, types=[REV], ctx=["mixed/unclear"],
        sp="human", conf=1,
        paths="(none T-cell specific)",
        contra="Neurocalcin/cancer lncRNA literature; generic TCR-signalling screens",
        rat="No NCALD-specific T-cell biology among returned hits; exploratory GREmLN-only candidate."),
    "POU2AF1": dict(
        j="moderate", tier=T2, dirn=CTX, types=[PERT, REG], ctx=["CD4 T cell", "CD8 T cell"],
        sp="mouse", conf=4,
        paths="OCA-B/Pou2af1; Th2 restriction; PD-1 blockade response; Tfh/Bhlhe40 axis",
        contra="Also promotes anti-PD-1 efficacy (effector-restoring) — dual checkpoint/activation context",
        rat="Returned OCA-B/Pou2af1 restricts Th2 differentiation and promotes PD-1-blockade-induced autoimmunity "
            "in mouse T cells — checkpoint-relevant, context-dependent."),
    "PRDM1": dict(
        j="strong", tier=T2, dirn=INH, types=[PERT, EXPR, REG], ctx=["CD4 T cell", "CD8 T cell"],
        sp="human", conf=5,
        paths="BLIMP-1/PRDM1; T-cell hyporesponsiveness; transcriptome/epigenome tolerance programme",
        contra="Also studied in NK cells and NKT subsets; direction can be subset-specific",
        rat="Direct returned paper: 'PRDM1 Drives Human Primary T Cell Hyporesponsiveness by Altering the T Cell "
            "Transcriptome and Epigenome' — strong checkpoint/exhaustion-adjacent inhibition of responsiveness."),
    "RBPJ": dict(
        j="moderate", tier=T2, dirn=INH, types=[PERT, REG], ctx=["CD8 T cell"],
        sp="both", conf=4,
        paths="Notch–RBPJ; exhaustion alleviation when RBPJ complex inhibited",
        contra="Notch/RBPJ also has developmental and pro-survival roles; macrophage efferocytosis hits are off-target",
        rat="Returned 'Targeted inhibition of RBPJ transcription complex alleviates the exhaustion' — direct "
            "checkpoint/exhaustion linkage; RBPJ activity promotes exhausted phenotype."),
    "RUNX2": dict(
        j="weak", tier=T4, dirn=UNC, types=[REV], ctx=["mixed/unclear"],
        sp="both", conf=2,
        paths="Runx family in T cells (review); RUNX2 oncogenic programmes",
        contra="RUNX2 is primarily osteogenic/oncogenic; T-cell Runx literature is mostly RUNX1/3",
        rat="A Runx-in-T-cells review appears among hits but RUNX2-specific T-cell inhibition evidence is weak; "
            "mostly cancer/development confounders."),
    "SATB1": dict(
        j="moderate", tier=T3, dirn=CTX, types=[REG, EXPR], ctx=["CD4 T cell"],
        sp="both", conf=4,
        paths="SATB1 chromatin looping in T cells; mitochondrial ROS control of TCR signalling",
        contra="SATB1 also supports activation/differentiation in some contexts; not a canonical exhaustion TF",
        rat="Returned 'SATB1-mediated chromatin landscape in T cells' and SATB1-dependent mitochondrial ROS "
            "controlling CD4 TCR signalling — direct T-cell programme evidence, context-dependent for inhibition."),
    "STAT1": dict(
        j="moderate", tier=T2, dirn=CTX, types=[EXPR, PERT], ctx=["CD4 T cell", "CD8 T cell"],
        sp="both", conf=3,
        paths="IFN–STAT1; inflammatory/TCR–STAT crosstalk; hyporesponsiveness programmes",
        contra="STAT1 is pleiotropic (anti- and pro-inflammatory); many hits are viral/oncology confounders",
        rat="IFN/STAT and TCR–STAT signalling papers in T cells — checkpoint/inflammatory context, "
            "context-dependent direction."),
    "STAT4": dict(
        j="moderate", tier=T3, dirn=CTX, types=[EXPR, PERT], ctx=["CD4 T cell"],
        sp="both", conf=3,
        paths="Th1/STAT4; type I IFN + TCR responses",
        contra="STAT4 primarily supports effector/Th1 differentiation rather than exhaustion",
        rat="Type I interferon inducing TCR-dependent responses and STAT-family T-cell papers — broader activation/"
            "differentiation evidence, context-dependent."),
    "XBP1": dict(
        j="moderate", tier=T2, dirn=CTX, types=[PERT, EXPR], ctx=["CD4 T cell", "CD8 T cell"],
        sp="both", conf=3,
        paths="IRE1α–XBP1 ER stress; T-cell function in tumour microenvironment; Th17/Treg balance",
        contra="ER-stress roles are context-specific (tumour vs autoimmunity); not a dedicated checkpoint TF",
        rat="Returned IRE1α–XBP1 controlling T-cell function and XBP1 in Th17/Treg imbalance — "
            "checkpoint/ER-stress dysfunction context, context-dependent."),
}


def _scope_tfs() -> set[str]:
    import pandas as pd

    gre = set(pd.read_csv(RES08 / "btla_tf_gremln_top25.csv")["gene"])
    gen = set(pd.read_csv(RES08 / "btla_tf_genie3_top25.csv")["gene"])
    return gre | gen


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
    return card


def _copy_nb04_complete(tf: str, card: dict) -> bool:
    nb04_path = NB04_CARDS / f"{tf}.json"
    if not nb04_path.exists():
        return False
    nb04 = json.loads(nb04_path.read_text())
    if nb04.get("status") != "complete":
        return False
    for key in (
        "summary_judgement", "evidence_tier", "direction", "evidence_types",
        "cell_context", "species", "confidence_score_1_to_5",
        "key_pathways_or_targets", "contradictory_evidence", "short_rationale",
    ):
        if nb04.get(key) not in (None, "", []):
            card[key] = nb04[key]
    card["status"] = "complete"
    return True


def main():
    scope = _scope_tfs()
    from_nb04 = from_g = still_pending = 0
    for tf in sorted(scope):
        jp = CARDS / f"{tf}.json"
        if not jp.exists():
            print(f"!! no card: {tf}")
            still_pending += 1
            continue
        card = json.loads(jp.read_text())
        if card.get("status") == "complete" and card.get("summary_judgement") not in (
            "", "pending_review", None,
        ):
            continue
        if _copy_nb04_complete(tf, card):
            from_nb04 += 1
        elif tf in G08 and card.get("status") in ("searched_pending_grading", "pending_review"):
            card = _apply_grade(card, G08[tf])
            from_g += 1
        elif tf in G and card.get("status") in ("searched_pending_grading", "pending_review"):
            card = _apply_grade(card, G[tf])
            from_g += 1
        else:
            still_pending += 1
            continue
        jp.write_text(json.dumps(card, indent=2))
        (CARDS / f"{tf}.md").write_text(card_md(card))
    print(f"Graded from NB-04 complete: {from_nb04}")
    print(f"Graded from curated table: {from_g}")
    print(f"Still pending review: {still_pending}")
    by_j = {}
    for tf in sorted(scope):
        jp = CARDS / f"{tf}.json"
        if jp.exists():
            j = json.loads(jp.read_text()).get("summary_judgement", "?")
            by_j.setdefault(j, []).append(tf)
    for j, tfs in sorted(by_j.items()):
        print(f"  {j:28s} ({len(tfs)}): {', '.join(sorted(tfs))}")


if __name__ == "__main__":
    main()
