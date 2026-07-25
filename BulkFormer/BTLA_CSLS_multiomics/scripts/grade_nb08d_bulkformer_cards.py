#!/usr/bin/env python
"""08d (BulkFormer) — grade Paperclip evidence cards for the BulkFormer CSLS top-25.

Each grade is grounded in the live Paperclip hits returned by
``run_nb08d_bulkformer_paperclip.py`` (phenotype: TCR inhibition). For the seven
TFs that also appear in the GREmLN/GENIE3 top-25, judgements are aligned with the
already-published judgement for cross-track consistency.

Run after the live searcher:
    python scripts/grade_nb08d_bulkformer_cards.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from grade_nb04_cards import (  # noqa: E402
    ACT,
    CTX,
    EXPR,
    INH,
    PERT,
    REG,
    REV,
    T2,
    T3,
    T4,
    T5,
    UNC,
    card_md,
)

CARDS = ROOT / "data" / "paperclip" / "nb08d_bulkformer" / "evidence_cards"

# Curated grades for the BulkFormer top-25, grounded in the returned hits.
G_BF = {
    # --- overlap with GREmLN/GENIE3 (judgement aligned with published track) ---
    "ARID5B": dict(
        j="no direct evidence found", tier=T5, dirn=UNC, types=[REV], ctx=["mixed/unclear"],
        sp="human", conf=1,
        paths="ARID5B in ALL/leukaemia (TAL1 target); IL-6 in rheumatoid synovial fibroblasts",
        contra="Hits are leukaemia/autoimmune-stroma and a generic PTPN22-TCR paper; no ARID5B T-cell-intrinsic inhibition",
        rat="Returned ARID5B literature is ALL/oncogenic-programme and RA synovial IL-6; no credible TF-specific "
            "TCR-inhibition signal. Aligned with GENIE3 track (no direct evidence)."),
    "BHLHE40": dict(
        j="moderate", tier=T2, dirn=CTX, types=[EXPR, PERT], ctx=["CD8 T cell", "tumour cell"],
        sp="both", conf=3,
        paths="BHLHE40 programs resident CD8 T-cell fitness; effector function in TME / checkpoint therapy",
        contra="Also drives effector fitness (anti-exhaustion in some contexts); pancreatic-cancer hits are tumour-extrinsic",
        rat="Direct hits: BHLHE40 programs mitochondrial regulation of resident CD8 T-cell fitness and the effector "
            "function required for checkpoint therapy — checkpoint-relevant, context-dependent. Aligned with GENIE3 (moderate)."),
    "IRF8": dict(
        j="moderate", tier=T3, dirn=ACT, types=[EXPR, REG], ctx=["CD8 T cell", "CD4 T cell"],
        sp="both", conf=3,
        paths="IRF8 integrates TCR + cytokine signalling and drives effector differentiation; cancer immunosurveillance",
        contra="IRF8 primarily drives effector differentiation (activation confounder), not a canonical inhibitory TF",
        rat="Returned 'IRF8 integrates T-cell receptor and cytokine-signalling pathways and drives effector "
            "differentiation' — direct T-cell programme, activation/effector-leaning. Aligned with GENIE3 (moderate)."),
    "NR4A3": dict(
        j="strong", tier=T2, dirn=INH, types=[PERT, EXPR, REG], ctx=["CD8 T cell"],
        sp="both", conf=4,
        paths="NR4A family drives CD8 exhaustion; NR4A1/2 deletion expands TCF1+ stem-like precursors; TCR signal-strength sensor",
        contra="NR4A3 itself reported dispensable for resident memory; family redundancy complicates single-gene attribution",
        rat="NR4A family is a canonical driver of CD8 T-cell exhaustion (NR4A1/2/3); returned hits include NR4A-family "
            "T-cell biology and TCR signal-strength reporters. Aligned with GENIE3 (strong)."),
    "PRDM1": dict(
        j="strong", tier=T2, dirn=INH, types=[PERT, EXPR, REG], ctx=["CD4 T cell", "CD8 T cell"],
        sp="human", conf=5,
        paths="BLIMP-1/PRDM1 drives human primary T-cell hyporesponsiveness; transcriptome/epigenome tolerance programme",
        contra="Also has plasma-cell/effector roles; direction can be subset-specific",
        rat="Direct returned paper 'PRDM1 Drives Human Primary T Cell Hyporesponsiveness by Altering the T Cell "
            "Transcriptome and Epigenome' — strong inhibition-of-responsiveness. Aligned with GENIE3 (strong)."),
    "TBX21": dict(
        j="strong", tier=T2, dirn=CTX, types=[PERT, EXPR, REG], ctx=["CD4 T cell", "CD8 T cell"],
        sp="both", conf=4,
        paths="T-bet master Th1 TF; T-bet down-modulation in tolerised Th1 confers TCR-distal signalling defect; exhaustion regulation",
        contra="T-bet largely drives effector Th1/cytotoxic programmes (anti-exhaustion); direction is context-dependent",
        rat="Returned 'T-bet Down-Modulation in Tolerized Th1 Effector CD4 Cells Confers a TCR-Distal Signaling Defect' "
            "plus T-bet IL-13 repression — direct TCR-programme control, context-dependent. Aligned with GENIE3 (strong)."),
    "ZBTB32": dict(
        j="moderate", tier=T2, dirn=INH, types=[PERT, EXPR], ctx=["CD8 T cell"],
        sp="both", conf=3,
        paths="ZBTB32 limits the magnitude of anti-viral CD8 effector responses; promotes CD8 differentiation",
        contra="Also supports CD8 differentiation/function in cancer (dual role)",
        rat="Returned 'Transient expression of ZBTB32 in anti-viral CD8 T cells limits the magnitude of the effector "
            "response' — restraint of effector response. Aligned with GENIE3 (moderate)."),
    # --- BulkFormer-unique TFs ---
    "BATF": dict(
        j="moderate", tier=T2, dirn=CTX, types=[PERT, EXPR, REG], ctx=["CD8 T cell", "CD4 T cell"],
        sp="both", conf=3,
        paths="AP-1/BATF; BATF/BATF3 set CD8 effector vs exhausted balance; Th17 development; IL-2-driven priming",
        contra="BATF can both promote effector programmes and counteract exhaustion (CAR-T); direction context-dependent",
        rat="Direct hits: 'BATF and BATF3 deficiency alters CD8 effector/exhausted T-cell balance' and BATF in Th17/IL-2 "
            "priming — core T-cell differentiation TF, context-dependent for inhibition."),
    "ETS1": dict(
        j="moderate", tier=T3, dirn=CTX, types=[EXPR, REG, PERT], ctx=["CD4 T cell", "CD8 T cell"],
        sp="both", conf=3,
        paths="ETS1 required for pre-TCR function and allelic exclusion; reciprocal ETS1/ETS2 during T-cell activation; tolerance/Th17 restraint",
        contra="ETS1 supports development and restrains Th17/autoimmunity rather than acting as a checkpoint TF",
        rat="Returned 'Ets-1 required for complete pre-T cell receptor function' and 'reciprocal ETS1/ETS2 during "
            "T-cell activation' — direct T-cell TF with quiescence/tolerance role, context-dependent."),
    "FOSL1": dict(
        j="moderate", tier=T2, dirn=INH, types=[EXPR, REG], ctx=["mixed/unclear", "tumour cell"],
        sp="both", conf=3,
        paths="AP-1/FOSL1; AP-1 induction of PD-1 suppresses antitumour T-cell function; v-fos T-lymphocyte transformation",
        contra="Most FOSL1 literature is glioma/oncogenic; the PD-1 link is AP-1-family rather than FOSL1-specific",
        rat="Returned 'Activator protein 1 suppresses antitumor T-cell function via induction of PD-1' (AP-1/FOSL1 "
            "family) — checkpoint-inducing direction, moderate."),
    "GATA2": dict(
        j="no direct evidence found", tier=T5, dirn=UNC, types=[REV], ctx=["mixed/unclear"],
        sp="human", conf=1,
        paths="GATA2 in HSC/myelodysplasia and solid-tumour proliferation",
        contra="Hits are haematopoietic-stem-cell deficiency and cancer proliferation; no T-cell-intrinsic TCR inhibition",
        rat="GATA2 returned literature is HSC/MDS biology and cancer proliferation; no credible T-cell-intrinsic "
            "inhibition/exhaustion evidence."),
    "GFI1": dict(
        j="moderate", tier=T3, dirn=CTX, types=[PERT, REG], ctx=["CD4 T cell", "CD8 T cell"],
        sp="both", conf=3,
        paths="GFI1/GFI1B transcriptional repressors in lymphoid cells; T-cell activation / IL-7Rα control; anti-apoptotic programme",
        contra="Much GFI1 literature is haematopoietic/apoptotic; T-cell role is differentiation/quiescence not checkpoint",
        rat="Returned 'GFI1B leads to defects in T cell activation, IL-7Rα expression' and lymphoid transcriptional "
            "repression — T-cell repressor with activation/quiescence role, context-dependent."),
    "HES6": dict(
        j="weak", tier=T4, dirn=CTX, types=[EXPR, REV], ctx=["CD8 T cell", "tumour cell"],
        sp="human", conf=2,
        paths="Notch/HES family; HES6 dual roles in cancer immunity; OXPHOS-linked CD8 infiltration in LUAD",
        contra="HES6-specific evidence is pan-cancer/prognosis; T-cell link is correlative immune-infiltration",
        rat="Returned HES6 hits are pan-cancer immunity and OXPHOS-linked CD8 infiltration in lung adenocarcinoma — "
            "immune/cancer context with weak T-cell-intrinsic inhibition signal."),
    "HIC1": dict(
        j="moderate", tier=T2, dirn=INH, types=[PERT, REG], ctx=["CD4 T cell"],
        sp="human", conf=3,
        paths="HIC1 transcriptional repressor; contributes to suppressive function of human induced regulatory T cells",
        contra="Most HIC1 literature is tumour-suppressor/cancer; the Treg link is a single suppressive-function paper",
        rat="Direct hit: 'Transcriptional Repressor HIC1 Contributes to Suppressive Function of Human Induced Regulatory "
            "T Cells' — promotes a suppressive/inhibitory T-cell programme, moderate."),
    "IRF7": dict(
        j="weak", tier=T4, dirn=CTX, types=[EXPR, REV], ctx=["mixed/unclear"],
        sp="both", conf=2,
        paths="IRF7 type-I-IFN master regulator; immunity/autoimmunity; pDC interferon signalling",
        contra="IRF7 acts mainly in innate/pDC interferon biology, not as a T-cell-intrinsic checkpoint TF",
        rat="Returned IRF7 hits are interferon/autoimmunity and pDC signalling — immune context, weak for direct "
            "T-cell-intrinsic TCR inhibition."),
    "NPDC1": dict(
        j="no direct evidence found", tier=T5, dirn=UNC, types=[REV], ctx=["mixed/unclear"],
        sp="human", conf=1,
        paths="NPDC1 in neurodegeneration and colorectal cancer (PI3K/AKT)",
        contra="TCR-inhibition hits (PD-L1/CD106) are generic search-term matches, not NPDC1-specific",
        rat="NPDC1-specific literature is neuro/CRC; the TCR-down-modulation hits are phenotype-term matches unrelated "
            "to NPDC1. No credible gene-specific inhibition evidence."),
    "NR1D1": dict(
        j="moderate", tier=T2, dirn=CTX, types=[PERT, EXPR], ctx=["CD4 T cell"],
        sp="both", conf=3,
        paths="REV-ERBα/NR1D1 circadian nuclear receptor; modulates Th17-mediated autoimmune disease; TME inflammasome",
        contra="NR1D1 has broad metabolic/circadian roles; T-cell link is Th17/autoimmunity rather than classical exhaustion",
        rat="Returned 'The nuclear receptor REV-ERBα modulates Th17 cell-mediated autoimmune disease' — direct CD4/Th17 "
            "regulatory role, context-dependent for inhibition."),
    "RELB": dict(
        j="moderate", tier=T3, dirn=CTX, types=[PERT, REG], ctx=["CD4 T cell", "CD8 T cell"],
        sp="both", conf=3,
        paths="Non-canonical NF-κB RelB; NFκB2/p100 negatively regulates TCR signalling; RelB deficiency impairs adaptive immunity",
        contra="RelB also required for dendritic-cell/adaptive immunity; direction is context-dependent",
        rat="Returned 'Negative regulation of T cell receptor signaling by NFkappaB2/p100' (RelB/non-canonical NF-κB) "
            "plus RelB adaptive-immunity dependence — TCR-signalling modulation, context-dependent."),
    "RORA": dict(
        j="moderate", tier=T3, dirn=CTX, types=[EXPR, REG, PERT], ctx=["CD4 T cell"],
        sp="both", conf=3,
        paths="ROR nuclear receptors; RORA inhibits PD-L1 (immunosurveillance); RORγt inhibition skews TCRα rearrangement/repertoire",
        contra="RORA/RORγt biology is largely Th17/repertoire and tumour-extrinsic PD-L1; not a canonical exhaustion TF",
        rat="Returned 'RORA increases immunosurveillance by inhibiting PD-L1' and 'Inhibition of RORγT skews TCRα gene "
            "rearrangement' — T-cell-relevant repertoire/checkpoint context, context-dependent."),
    "RUNX3": dict(
        j="moderate", tier=T2, dirn=CTX, types=[PERT, EXPR, REG], ctx=["CD8 T cell", "CD4 T cell"],
        sp="both", conf=4,
        paths="RUNX3 master cytotoxic-lymphocyte programme; RUNX1/RUNX3 in Foxp3+ iTreg suppressive function",
        contra="RUNX3 drives cytotoxic effector identity (anti-exhaustion) yet also supports Treg suppression — dual direction",
        rat="Returned 'Runx3-mediated transcriptional program in cytotoxic lymphocytes' and RUNX1/RUNX3 in iTreg "
            "suppressive function — core T-cell identity TF, context-dependent for inhibition."),
    "SEMA4A": dict(
        j="weak", tier=T4, dirn=CTX, types=[EXPR, REV], ctx=["mixed/unclear"],
        sp="both", conf=2,
        paths="Semaphorin 4A immune ligand/receptor; angiogenesis/immune responses; CAR-T target antigen",
        contra="SEMA4A is a membrane semaphorin (not a TF) and appears as a CAR-T target/immune modulator, not a TCR-inhibition TF",
        rat="Returned SEMA4A hits are semaphorin immunobiology and CAR-T target development — immune context, weak and "
            "not a transcription-factor-intrinsic inhibition mechanism."),
    "SETBP1": dict(
        j="no direct evidence found", tier=T5, dirn=UNC, types=[REV], ctx=["mixed/unclear"],
        sp="human", conf=1,
        paths="SETBP1 haploinsufficiency / neurodevelopment; myeloid neoplasm SETBP1 mutations",
        contra="Literature is neurodevelopmental syndromes and myeloid leukaemia; no T-cell programme",
        rat="SETBP1 returned hits concern haploinsufficiency disorders and myeloid neoplasms — no T-cell-intrinsic "
            "TCR-inhibition evidence."),
    "VDR": dict(
        j="moderate", tier=T3, dirn=CTX, types=[EXPR, PERT, REG], ctx=["CD4 T cell", "CD8 T cell"],
        sp="both", conf=3,
        paths="Vitamin D receptor immunomodulation of T-cell function; VDR inhibition reduces PD-L1; tolerogenic programmes",
        contra="VDR effects are broadly immunomodulatory/tolerogenic and pleiotropic, not a dedicated checkpoint TF",
        rat="Returned 'The Vitamin D Receptor and T Cell Function' and VDR–PD-L1 modulation — direct T-cell "
            "immunomodulatory role, context-dependent for TCR inhibition."),
    "ZHX2": dict(
        j="no direct evidence found", tier=T5, dirn=UNC, types=[REV], ctx=["mixed/unclear"],
        sp="human", conf=1,
        paths="ZHX2 in ccRCC/Hippo-YAP, ferroptosis, liver injury, DLBCL",
        contra="ZHX2 literature is solid-tumour/ferroptosis biology; no T-cell-intrinsic inhibition evidence",
        rat="ZHX2 returned hits are cancer/ferroptosis (ccRCC, DLBCL, liver) — no credible T-cell-intrinsic "
            "TCR-inhibition signal."),
    "ZNF831": dict(
        j="no direct evidence found", tier=T5, dirn=UNC, types=[REV], ctx=["mixed/unclear"],
        sp="human", conf=1,
        paths="(none ZNF831-specific in returned hits)",
        contra="Hits are a GDM-anaemia polymorphism and a different gene (Znf131) regulating T-cell growth — symbol confounders",
        rat="No ZNF831-specific T-cell biology among returned hits (Znf131 collision, GDM polymorphism); exploratory "
            "BulkFormer-unique candidate with no direct evidence."),
}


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


def main():
    graded = still_pending = 0
    for tf in sorted(G_BF):
        jp = CARDS / f"{tf}.json"
        if not jp.exists():
            print(f"!! no card: {tf}")
            still_pending += 1
            continue
        card = json.loads(jp.read_text())
        card = _apply_grade(card, G_BF[tf])
        jp.write_text(json.dumps(card, indent=2))
        (CARDS / f"{tf}.md").write_text(card_md(card))
        graded += 1
    print(f"Graded: {graded} | missing cards: {still_pending}")
    by_j: dict[str, list[str]] = {}
    for tf in sorted(G_BF):
        jp = CARDS / f"{tf}.json"
        if jp.exists():
            j = json.loads(jp.read_text()).get("summary_judgement", "?")
            by_j.setdefault(j, []).append(tf)
    for j, tfs in sorted(by_j.items()):
        print(f"  {j:28s} ({len(tfs)}): {', '.join(tfs)}")


if __name__ == "__main__":
    main()
