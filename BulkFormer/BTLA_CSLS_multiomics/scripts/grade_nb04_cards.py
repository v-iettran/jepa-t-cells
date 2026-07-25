#!/usr/bin/env python
"""NB-04 Stage 2 — first-pass grading of the Paperclip evidence cards.

Reads each searched card (status `searched_pending_grading`), applies a
reviewer judgement grounded in the *returned* papers (raw/<TF>.txt is left
verbatim), and writes the graded card (status `complete`).

Grades are encoded below as (judgement, tier, direction, evidence_types,
cell_context, species, confidence, key_pathways, contradictory, rationale).
No PMIDs/DOIs are invented — top_papers already hold only real Paperclip hits.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CARDS = ROOT / "data" / "paperclip" / "nb04" / "evidence_cards"

T1 = "direct TCR inhibition evidence"
T2 = "checkpoint/exhaustion/dysfunction evidence"
T3 = "broader T-cell activation/differentiation evidence"
T4 = "immune/cancer context only"
T5 = "no relevant evidence found"
INH = "promotes inhibition/exhaustion"
OPP = "opposes inhibition/exhaustion"
ACT = "activation/effector confounder"
CTX = "context-dependent"
UNC = "unclear"
PERT = "perturbation"
EXPR = "expression association"
REG = "regulon/target evidence"
CHIP = "ChIP/ATAC/motif evidence"
REV = "review only"

# TF -> dict of graded fields
G = {
    "EGR2": dict(j="strong", tier=T2, dirn=INH, types=[PERT, EXPR], ctx=["CD4 T cell", "CD8 T cell"],
        sp="mouse", conf=5, paths="T-cell anergy program; Ras/MAPK; required for exhausted CD8 stability/maintenance",
        contra="Dispensable for acute CD4 effector responses to foreign antigen (role is in chronic/anergic settings)",
        rat="Egr2 is required for T-cell anergy in vitro/in vivo (jem.20120342) and antigen-driven EGR2 is required for "
            "exhausted CD8+ T-cell stability/maintenance (Nat Commun 2021, ni 23044). Direct negative-regulation/exhaustion role."),
    "BHLHE40": dict(j="moderate", tier=T2, dirn=OPP, types=[PERT, EXPR], ctx=["CD4 T cell", "CD8 T cell"],
        sp="both", conf=4, paths="effector function; IL-10/IFN-γ balance; metabolic fitness; checkpoint-therapy response",
        contra="Mostly an effector/anti-tumour driver — relevance to 'inhibition' is via being required for ICB efficacy, not a suppressor",
        rat="BHLHE40 is required for T-cell effector function/TME remodelling and immune-checkpoint-therapy efficacy "
            "(CIR-21-0129) and coordinates CD4/CD8 programmes for anti-PD-1 vs anti-CTLA-4. Effector/anti-exhaustion direction."),
    "TBX21": dict(j="strong", tier=T2, dirn=OPP, types=[PERT, EXPR, REG], ctx=["CD8 T cell", "CD4 T cell"],
        sp="both", conf=5, paths="represses PD-1 and inhibitory receptors; Th1/IFN-γ; T-bet/Bcl-6",
        contra="T-bet is repressed by EGR2/3; high vs low T-bet marks progenitor vs terminal-exhausted subsets (context-dependent)",
        rat="T-bet represses PD-1 and other inhibitory receptors and sustains virus-specific CD8 responses in chronic infection "
            "(ni.2046). Directly tied to checkpoint/exhaustion biology, acting to restrain exhaustion."),
    "AHR": dict(j="moderate", tier=T2, dirn=INH, types=[PERT, EXPR], ctx=["Treg", "tumour cell", "mixed/unclear"],
        sp="both", conf=3, paths="kynurenine/IDO-TDO–AHR axis; Treg-macrophage suppression; mTORC1",
        contra="Evidence is largely Treg/tumour-microenvironment immunosuppression, not CD4/CD8-intrinsic TCR inhibition",
        rat="AHR blockade reverses a Treg–macrophage suppressive axis induced by L-kynurenine and improves immunotherapy "
            "(Nat Commun 2020). Immunosuppressive direction, but mostly Treg/tumour-extrinsic context."),
    "IRF1": dict(j="weak", tier=T4, dirn=CTX, types=[PERT, REV], ctx=["tumour cell", "mixed/unclear"],
        sp="both", conf=2, paths="IFN-γ/STAT1–IRF1; antitumour immunity (tumour- vs host-intrinsic)",
        contra="Opposing tumour-cell-intrinsic vs host roles; little T-cell-intrinsic TCR-inhibition evidence",
        rat="IRF1 has opposing tumour-cell-intrinsic and -extrinsic roles in antitumour immunity (PMC 2024) and IFN/STAT1 "
            "inflammatory functions; no clear T-cell-intrinsic inhibition signal."),
    "EGR3": dict(j="strong", tier=T2, dirn=INH, types=[PERT, REG], ctx=["CD4 T cell", "CD8 T cell"],
        sp="mouse", conf=4, paths="anergy; Egr2/3 block T-bet DNA binding (IFN-γ); Sprouty-1 target inhibiting activation",
        contra="Much Egr3 literature is neuronal/oncologic; T-cell role inferred largely jointly with Egr2",
        rat="Egr2 and Egr3 inhibit T-bet–mediated IFN-γ production by blocking T-bet DNA binding (jimmunol.1602010) and "
            "the Egr3 target Sprouty-1 inhibits T-cell activation. Negative regulation of T-cell activation."),
    "BACH2": dict(j="strong", tier=T2, dirn=CTX, types=[PERT, REG, REV], ctx=["CD8 T cell", "Treg"],
        sp="both", conf=5, paths="restrains TCR-driven differentiation; limits AP-1 access; memory vs terminal/exhaustion",
        contra="Restrains exhaustion/terminal differentiation in CD8 (anti-exhaustion) yet enforces Treg-mediated immunosuppression (context-dependent)",
        rat="BACH2 restrains TCR-driven differentiation to maintain resting Tregs (jem.20190711) and limits CD8 terminal "
            "differentiation/exhaustion (PMC 2016; review PMC 2024); a Sleeping Beauty screen flags BACH2 in CD8 exhaustion/CAR-T."),
    "ID2": dict(j="moderate", tier=T2, dirn=CTX, types=[PERT, EXPR], ctx=["CD8 T cell"],
        sp="mouse", conf=4, paths="effector vs exhausted Trm fate; Id/E-protein axis",
        contra="Direction is dose/context-dependent (Id2 level sets effector vs exhausted fate)",
        rat="Id2 levels determine effector vs exhausted tissue-resident memory CD8 fate during chronic CNS infection "
            "(bioRxiv 2024). Directly couples Id2 to exhaustion, but as a fate rheostat."),
    "NR4A3": dict(j="strong", tier=T2, dirn=INH, types=[PERT, EXPR, REG], ctx=["CD8 T cell"],
        sp="mouse", conf=5, paths="NR4A family drives exhaustion; TCR-signal-strength reporter; adoptive therapy",
        contra="Dispensable for resident-memory CD8 generation (role is exhaustion- not memory-specific)",
        rat="NR4A factors drive T-cell exhaustion and targeted NR4A degradation reverses it (2026); NR4A3 deficiency improves "
            "adoptive CD8 therapy (bioRxiv 2023). NR4A3 is TCR-induced and pro-exhaustion."),
    "TRAF4": dict(j="no direct evidence found", tier=T4, dirn=UNC, types=[REV], ctx=["tumour cell", "mixed/unclear"],
        sp="human", conf=1, paths="TRAF/JNK adaptor; morphogenesis/cancer; survivin/radioresistance",
        contra="No TF-specific T-cell inhibition evidence; hits are cancer/morphogenesis or generic TCR reviews",
        rat="Returned papers are TRAF4 in cancer/morphogenesis plus a generic negative-TCR-regulator review; no direct "
            "T-cell-intrinsic inhibition evidence for TRAF4."),
    "ZEB2": dict(j="moderate", tier=T3, dirn=ACT, types=[PERT, EXPR, REG], ctx=["CD8 T cell"],
        sp="both", conf=3, paths="downstream of T-bet; terminal effector/memory differentiation; ZEB/miR-200; cytotoxicity",
        contra="Drives terminal effector differentiation (linked to terminal-exhausted fate) rather than acting as a suppressor",
        rat="ZEB2 (downstream of T-bet) promotes terminal differentiation of CD8 effector/memory cells (jem.20150194) and "
            "cytotoxic potential; differentiation/effector role, terminal-exhaustion-adjacent."),
    "HIVEP3": dict(j="weak", tier=T3, dirn=UNC, types=[PERT], ctx=["mixed/unclear"],
        sp="mouse", conf=2, paths="innate-like/iNKT T-cell development; κB/RSS motif binding",
        contra="Evidence is innate-like T-cell development, not conventional CD4/CD8 TCR inhibition/exhaustion",
        rat="HIVEP3 is essential for innate-like (iNKT) T-lymphocyte development (bioRxiv 2020) and binds κB/RSS motifs; "
            "no direct conventional T-cell inhibition evidence."),
    "ZBTB32": dict(j="moderate", tier=T3, dirn=INH, types=[PERT, REV], ctx=["CD8 T cell"],
        sp="mouse", conf=3, paths="limits magnitude of CD8 effector response and memory",
        contra="A different study found Zbtb32 loss in NOD mice did not significantly alter T-cell responses",
        rat="Transient ZBTB32 limits the magnitude of the anti-viral CD8 effector response and memory (ppat.1006544); "
            "acts as a negative/restraining regulator of T-cell responses."),
    "CREM": dict(j="moderate", tier=T2, dirn=INH, types=[PERT, EXPR, REG], ctx=["CD4 T cell", "CAR-T"],
        sp="both", conf=4, paths="CREM/ICER negative regulator; checkpoint of CAR/IL-15 signalling; Th2 repression; IL-21/SLE",
        contra="Also enhances IL-21 in T cells (SLE) — net effect is context/isoform-dependent (CREMα vs ICER)",
        rat="CREM is a regulatory checkpoint of CAR/IL-15 signalling whose deletion enhances anti-tumour function (PMC 2025) "
            "and a negative regulator of Th2 responses (PMC 2015). Restraining/checkpoint role."),
    "NR4A2": dict(j="moderate", tier=T2, dirn=INH, types=[PERT, REG], ctx=["CD4 T cell", "Treg"],
        sp="mouse", conf=4, paths="NR4A family exhaustion; Nr4a2 induces Foxp3/Treg",
        contra="Treg/exhaustion direction inferred partly from NR4A-family (Nr4a1/2/3) shared biology",
        rat="NR4A factors drive T-cell exhaustion (NR4A review/degradation work) and Nr4a2 directly induces Foxp3/Treg "
            "differentiation (PMC 2011). TCR-induced, pro-suppressive/exhaustion direction."),
    "REL": dict(j="weak", tier=T3, dirn=ACT, types=[PERT, EXPR], ctx=["CD4 T cell", "CD8 T cell"],
        sp="both", conf=3, paths="c-Rel/NF-κB; antigen-receptor-induced; FK506-sensitive",
        contra="c-Rel is activation-promoting; relevance to inhibition is only that immunosuppressants (FK506) block its induction",
        rat="c-Rel is induced by antigen-receptor signalling and blocked by the immunosuppressant FK506 (1995); it is an "
            "activation-promoting NF-κB factor rather than a suppressor — an activation/effector confounder."),
    "IRF8": dict(j="moderate", tier=T2, dirn=CTX, types=[PERT, REG], ctx=["CD4 T cell", "TIL", "tumour cell"],
        sp="both", conf=3, paths="silences Th17 program; TAM-IRF8 controls T-cell exhaustion (extrinsic)",
        contra="Key exhaustion link is myeloid/TAM-extrinsic; T-cell-intrinsic effect is Th17 silencing",
        rat="IRF8 directs a silencing programme for Th17 differentiation (PMC 2011) and TAM-expressed IRF8 governs T-cell "
            "exhaustion (bioRxiv 2020). Mixed intrinsic (Th17 repression) and extrinsic (TAM) inhibition."),
    "SMAD3": dict(j="moderate", tier=T2, dirn=INH, types=[PERT, REG], ctx=["CD4 T cell", "Treg"],
        sp="mouse", conf=3, paths="TGF-β/SMAD3 suppressive axis; Foxp3 enhancer / gut Treg",
        contra="SMAD4 (not SMAD3) promoted CD8 cytotoxicity in one hit; SMAD3 Foxp3-enhancer role dispensable except in gut",
        rat="SMAD3 transduces the TGF-β suppressive programme and binds the Foxp3 enhancer for gut Treg development "
            "(jem.20112646). TGF-β/Treg suppressive direction, though partly redundant."),
    "ARID5B": dict(j="no direct evidence found", tier=T4, dirn=UNC, types=[REV], ctx=["tumour cell"],
        sp="human", conf=1, paths="ALL/B-ALL risk; HDAC1/2 repression; TAL1 target",
        contra="All hits are leukaemia/ALL biology; ARID5A (a different gene) carries the CAR-T-exhaustion signal seen as a cross-hit",
        rat="Returned ARID5B papers are leukaemia-susceptibility/HDAC-repression studies; no T-cell-intrinsic inhibition "
            "evidence (the CAR-T-exhaustion hit is ARID5A, a different gene)."),
    "NFIL3": dict(j="strong", tier=T2, dirn=CTX, types=[PERT, REG], ctx=["CD4 T cell", "CD8 T cell", "Treg"],
        sp="mouse", conf=4, paths="IL-27/NFIL3 → Tim-3/IL-10/dysfunction; impairs Treg Foxp3; required for CTL killing",
        contra="Also required for CTL-mediated killing (effector) — direction is context-dependent",
        rat="An IL-27/NFIL3 axis drives Tim-3 and IL-10 and T-cell dysfunction (PMC 2015) and NFIL3 impairs Treg function; "
            "direct dysfunction link, though NFIL3 is also needed for CTL killing."),
    "POU2F2": dict(j="weak", tier=T3, dirn=UNC, types=[REV], ctx=["CD4 T cell", "mixed/unclear"],
        sp="human", conf=2, paths="OCT2/OCA-B (Pou2af1) Th2 restriction; TCRα enhancer Tα2 element",
        contra="Strongest T-cell hit is for the cofactor OCA-B/Pou2af1, not POU2F2 itself; POU2F2 hit is B-cell antitumour",
        rat="Direct POU2F2 T-cell-inhibition evidence is thin: hits cover OCA-B/Pou2af1 Th2 restriction and a TCRα enhancer "
            "element; no clear POU2F2-intrinsic inhibition role."),
    "ASCL2": dict(j="weak", tier=T4, dirn=INH, types=[EXPR], ctx=["tumour cell"],
        sp="human", conf=2, paths="MSS colorectal cancer immune exclusion; low CD8 infiltration; Wnt",
        contra="Tumour-cell-intrinsic immune evasion, NOT T-cell-intrinsic TCR inhibition",
        rat="ASCL2 drives an immune-excluded microenvironment with low CD8 infiltration in MSS colorectal cancer "
            "(s41388-023-02806-3); a tumour-cell-intrinsic immune-evasion signal, not T-cell-intrinsic."),
    "SP8": dict(j="no direct evidence found", tier=T5, dirn=UNC, types=[], ctx=["mixed/unclear"],
        sp="mouse", conf=1, paths="limb-bud ectoderm / primary cilia development (SP5/SP8)",
        contra="No T-cell evidence; the Sprouty-1/Egr3 T-cell hit is a cross-match, not SP8",
        rat="All SP8-specific hits are developmental (limb bud, cilia); no relevant T-cell inhibition/exhaustion evidence. "
            "GREmLN-only candidate — treat as exploratory."),
    "NR4A1": dict(j="strong", tier=T2, dirn=INH, types=[PERT, EXPR, REG], ctx=["CD8 T cell", "CD4 T cell"],
        sp="mouse", conf=4, paths="NR4A family drives exhaustion; TCR-signal-strength/duration sensor (Nr4a1 reporter)",
        contra="Much NR4A1 literature is oncologic; T-cell exhaustion role partly shared across NR4A family",
        rat="NR4A1 is a TCR-signal-strength/duration sensor (PMC 2020) within the NR4A family that drives T-cell exhaustion; "
            "TCR-induced, pro-exhaustion direction."),
    "RORC": dict(j="weak", tier=T3, dirn=CTX, types=[PERT, REV], ctx=["CD4 T cell", "TIL"],
        sp="both", conf=3, paths="RORγt drives Th17/IL-17; RORc+ immune cells restrain anti-tumour TLS",
        contra="Th17 lineage-specification role (activation/differentiation); inhibition link is indirect/pro-tumour TLS",
        rat="RORC/RORγt is the Th17 lineage driver (IL-17/IL-23R) and RORc+ cells can support pro-tumorigenic TLS; "
            "differentiation/context role rather than direct TCR inhibition."),
    "JUNB": dict(j="moderate", tier=T2, dirn=CTX, types=[PERT, REG], ctx=["CD8 T cell", "CAR-T"],
        sp="both", conf=4, paths="AP-1 (with c-Fos/BATF/IRF4); CAR-T exhaustion; effector responses",
        contra="Required for CD8 effector responses (effector) yet its downregulation prevents CAR-T exhaustion (context-dependent)",
        rat="MEK inhibition prevents CAR-T exhaustion by downregulating c-Fos and JunB (PMC 2024), while JunB is also required "
            "for CD8 effector responses (PMC 2025). AP-1 factor with dual, context-dependent role."),
    "BATF": dict(j="strong", tier=T2, dirn=CTX, types=[PERT, REG], ctx=["CD8 T cell", "CAR-T"],
        sp="both", conf=5, paths="AP-1/BATF-IRF4; effector differentiation checkpoint; effector/exhausted balance",
        contra="BATF/BATF3 deficiency promotes exhaustion (BATF anti-exhaustion) yet BATF is a hallmark exhaustion-associated AP-1 factor (context-dependent)",
        rat="BATF is an essential early-effector CD8 differentiation checkpoint (PMC 2014) and BATF/BATF3 deficiency shifts the "
            "effector/exhausted balance toward exhaustion (PMC 2024). Central exhaustion-network AP-1 factor."),
    "NUAK2": dict(j="no direct evidence found", tier=T4, dirn=UNC, types=[REV], ctx=["tumour cell"],
        sp="human", conf=1, paths="AMPK-related kinase; YAP target; NF-κB/NUAK2; cancer progression",
        contra="All hits are tumour-cell-intrinsic cancer biology; no T-cell evidence",
        rat="NUAK2 hits are oncologic (prostate/glioblastoma/liver/pancreatic, YAP/NF-κB); no T-cell-intrinsic inhibition "
            "evidence. GREmLN-only candidate — exploratory."),
    "ZNF790": dict(j="no direct evidence found", tier=T5, dirn=UNC, types=[REV], ctx=["mixed/unclear"],
        sp="human", conf=1, paths="(none specific)",
        contra="Only generic zinc-finger / TCR-signalling reviews returned; nothing ZNF790-specific",
        rat="No ZNF790-specific T-cell literature; returned papers are generic zinc-finger and TCR-signalling reviews."),
    "ARID5A": dict(j="strong", tier=T2, dirn=INH, types=[PERT, EXPR], ctx=["CAR-T", "CD8 T cell", "tumour cell"],
        sp="human", conf=4, paths="stabilises IDO1 mRNA; tryptophan–kynurenine; CAR-T exhaustion",
        contra="Demonstrated in colorectal-cancer CAR-T context; T-cell-intrinsic mechanism via IDO/kynurenine",
        rat="ARID5A stabilises IDO1 expression and enhances CAR-T-cell exhaustion in colorectal cancer (PMC 2024) — a direct, "
            "T-cell-relevant pro-exhaustion mechanism."),
    "NR5A2": dict(j="weak", tier=T3, dirn=ACT, types=[PERT], ctx=["CD4 T cell", "CD8 T cell"],
        sp="mouse", conf=3, paths="LRH-1/NR5A2 supports T-cell proliferation/responses",
        contra="Promotes (not inhibits) T-cell function; most NR5A2 literature is cancer stemness",
        rat="LRH-1/NR5A2 critically supports T-cell proliferation and responses (PMC 2019) — an activation/effector role, "
            "opposite to inhibition; remaining hits are cancer stemness."),
    "INSM1": dict(j="no direct evidence found", tier=T4, dirn=UNC, types=[REV], ctx=["tumour cell"],
        sp="human", conf=1, paths="neuroendocrine differentiation; neuroblastoma biomarker",
        contra="All hits are neuroendocrine/neuroblastoma; no T-cell evidence",
        rat="INSM1 hits are neuroendocrine/neuroblastoma biology; no T-cell-intrinsic inhibition evidence. GREmLN-only — exploratory."),
    "NPDC1": dict(j="no direct evidence found", tier=T5, dirn=UNC, types=[], ctx=["mixed/unclear"],
        sp="unclear", conf=1, paths="neural development; mGluR4–NPDC1 / α-synuclein",
        contra="The PD-1/PD-L1/TCR-down-modulation hits do not actually concern NPDC1 (name/context cross-match)",
        rat="NPDC1-specific hits are neural (α-synuclein, mGluR4); the checkpoint-looking hits are about PD-1/PD-L1, not "
            "NPDC1. No genuine NPDC1 T-cell inhibition evidence. GREmLN-only — exploratory."),
    "ZNF385A": dict(j="no direct evidence found", tier=T4, dirn=UNC, types=[REV], ctx=["mixed/unclear"],
        sp="human", conf=1, paths="dsRNA homeostasis / interferon regulation",
        contra="Hits are dsRNA/interferon homeostasis and generic TCR reviews; nothing T-cell-inhibition-specific",
        rat="ZNF385A regulates dsRNA homeostasis/interferon (PMC 2025); no T-cell-intrinsic inhibition evidence. GREmLN-only — exploratory."),
    "ZNF860": dict(j="no direct evidence found", tier=T5, dirn=UNC, types=[REV], ctx=["mixed/unclear"],
        sp="human", conf=1, paths="(none specific)",
        contra="Only generic zinc-finger / TCR-signalling reviews returned",
        rat="No ZNF860-specific T-cell literature; only generic zinc-finger and TCR-signalling reviews. GREmLN-only — exploratory."),
    "EZH2": dict(j="strong", tier=T2, dirn=INH, types=[PERT, CHIP], ctx=["CD8 T cell", "CD4 T cell"],
        sp="both", conf=5, paths="PRC2/H3K27me3; T-cell stemness vs exhaustion; adoptive-therapy fitness",
        contra="Also required for normal T-cell programmes; effect is dose/timing-dependent (transient suppression beneficial)",
        rat="Transient EZH2 suppression maintains T-cell stemness, delays exhaustion and improves adoptive therapy "
            "(bioRxiv 2023); EZH2/PRC2 epigenetically promotes the exhaustion programme."),
}


def card_md(card: dict) -> str:
    papers = card["top_papers"]
    if papers:
        plines = "\n".join(
            f"- {p.get('title','')} (PMID: {p.get('PMID','')}; DOI: {p.get('DOI','')}) — {p.get('note','')}"
            for p in papers
        )
    else:
        plines = "_(none recorded)_"
    terms = card.get("search_terms", [])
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

_Raw output:_ `{card['raw_output_path']}`
"""


def main():
    graded = missing = 0
    for tf, g in G.items():
        jp = CARDS / f"{tf}.json"
        if not jp.exists():
            print(f"!! missing card: {tf}")
            missing += 1
            continue
        card = json.loads(jp.read_text())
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
        jp.write_text(json.dumps(card, indent=2))
        (CARDS / f"{tf}.md").write_text(card_md(card))
        graded += 1
    print(f"Graded {graded} cards; missing {missing}.")
    by_j = {}
    for tf, g in G.items():
        by_j.setdefault(g["j"], []).append(tf)
    for j, tfs in sorted(by_j.items()):
        print(f"  {j:28s} ({len(tfs)}): {', '.join(sorted(tfs))}")


if __name__ == "__main__":
    main()
