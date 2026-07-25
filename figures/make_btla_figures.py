"""Generate the BTLA figures used by main_unfixed.tex."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
PAPER_FIGURES = Path(__file__).resolve().parent
JEPA_ROOT = ROOT / "JEPA-for-t-cells"
BULKFORMER_ROOT = ROOT / "BulkFormer" / "BTLA_CSLS_multiomics"
JEPA_RESULTS = JEPA_ROOT / "BTLA-embedding" / "results"
BULKFORMER_RESULTS = BULKFORMER_ROOT / "results" / "btla_csls_multiomics"

MODEL_SPECS = {
    "model1": {
        "label": "Model 1",
        "top25": JEPA_RESULTS / "jepa_context" / "btla_tf_jepa_context_top25.csv",
        "rank_col": "jepa_context_csls_rank",
        "score_col": "jepa_context_fold_enrichment",
        "paperclip": JEPA_RESULTS
        / "jepa_context"
        / "btla_tf_jepa_context_top25_paperclip.csv",
    },
    "model2": {
        "label": "Model 2",
        "top25": JEPA_RESULTS
        / "jepa_context_armB"
        / "btla_tf_jepa_context_armB_top25.csv",
        "rank_col": "jepa_context_armB_csls_rank",
        "score_col": "jepa_context_armB_fold_enrichment",
        "paperclip": JEPA_RESULTS
        / "jepa_context_armB"
        / "btla_tf_jepa_context_armB_top25_paperclip.csv",
    },
    "bulkformer": {
        "label": "BulkFormer",
        "top25": BULKFORMER_RESULTS / "btla_tf_bulkformer_top25.csv",
        "rank_col": "bulkformer_csls_rank",
        "score_col": "bulkformer_fold_enrichment",
        "paperclip": BULKFORMER_RESULTS / "btla_tf_bulkformer_top25_paperclip.csv",
    },
}

PAPERCLIP_COLORS = {
    "strong": "#2d6a4f",
    "moderate": "#95d5b2",
    "weak": "#ffd166",
    "no direct evidence found": "#e9ecef",
    "pending_review": "#dee2e6",
}
PAPERCLIP_LABELS = {
    "strong": "Strong",
    "moderate": "Moderate",
    "weak": "Weak",
    "no direct evidence found": "No direct",
    "pending_review": "Pending",
}
TIER_LABELS = {
    "direct TCR inhibition evidence": "T1: direct TCR inhibition",
    "checkpoint/exhaustion/dysfunction evidence": "T2: checkpoint / exhaustion",
    "broader T-cell activation/differentiation evidence": "T3: activation / differentiation",
    "immune/cancer context only": "T4: immune / cancer context",
    "no relevant evidence found": "T5: no relevant evidence",
}
DIR_LABELS = {
    "promotes inhibition/exhaustion": "promotes exhaustion",
    "opposes inhibition/exhaustion": "opposes exhaustion",
    "activation/effector confounder": "activation / effector",
    "context-dependent": "context-dependent",
    "unclear": "unclear",
}


def make_crispri_figure() -> None:
    labels = ["BulkFormer", "Model 1", "Model 2"]
    values = [0.026, 0.045, 0.027]
    counts = [22, 23, 23]
    colors = ["#e59a1e", "#6fa8dc", "#e57373"]

    fig, ax = plt.subplots(figsize=(7, 6))
    x = np.arange(len(labels))
    bars = ax.bar(
        x,
        values,
        width=0.65,
        color=colors,
        edgecolor="black",
        linewidth=0.8,
    )

    ax.set_title(
        "Mean CRISPRi confirmation of predicted BTLA-linked TF targets",
        fontsize=12,
        pad=16,
        fontweight="bold",
    )
    ax.set_ylabel("Mean CRISPRi-confirmed fraction", fontsize=11)
    ax.set_ylim(0.00, 0.07)
    ax.set_yticks(np.arange(0.00, 0.071, 0.01))
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)

    for bar, value, n in zip(bars, values, counts):
        cx = bar.get_x() + bar.get_width() / 2
        ax.text(
            cx,
            value * 0.50,
            f"(n={n})",
            ha="center",
            va="center",
            fontsize=10,
            color="black",
        )
        ax.text(
            cx,
            value + 0.003,
            f"{value:.3f}",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    fig.tight_layout()
    fig.savefig(PAPER_FIGURES / "btla_crispri.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def load_multiomics_module():
    module_path = JEPA_ROOT / "scripts" / "btla_multiomics_track.py"
    spec = importlib.util.spec_from_file_location("btla_multiomics_track", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_multiomics_figures() -> None:
    multiomics = load_multiomics_module()
    base_long = pd.read_csv(
        multiomics.CSLS_ROOT
        / "results"
        / "btla_csls_multiomics"
        / "btla_candidate_multiomics_long_evidence.csv"
    )

    for slug, spec in MODEL_SPECS.items():
        top25 = pd.read_csv(spec["top25"])
        genes = top25["gene"].astype(str).tolist()
        missing = sorted(set(genes) - set(base_long["gene"]))
        if missing:
            extra = multiomics.score_genes_from_raw(missing)
            long_evidence = pd.concat([base_long, extra], ignore_index=True)
        else:
            long_evidence = base_long

        matrix, tiers = multiomics.build_matrix(
            top25,
            spec["rank_col"],
            spec["score_col"],
            multiomics.EVIDENCE_LAYERS_FOCUS,
            long_evidence,
        )
        multiomics.plot_matrix(
            matrix,
            tiers,
            multiomics.EVIDENCE_LAYERS_FOCUS,
            f"Multi-omics support for {spec['label']} BTLA-associated TF candidates",
            PAPER_FIGURES / f"btla_multiomics_{slug}.png",
        )

    # Backwards-compatible filename used by the previous draft.
    (PAPER_FIGURES / "btla_multiomics.png").write_bytes(
        (PAPER_FIGURES / "btla_multiomics_model1.png").read_bytes()
    )


def make_paperclip_figure(csv_path: Path, model_label: str, output: Path) -> None:
    panel = pd.read_csv(csv_path)
    n = len(panel)
    fig, ax = plt.subplots(figsize=(12, 9))
    ax.set_xlim(0, 10)
    ax.set_ylim(-1.4, n)
    ax.invert_yaxis()

    columns = [
        ("Literature grade", 0.0, 1.65),
        ("Evidence tier", 1.65, 4.55),
        ("Inferred direction", 4.55, 7.15),
        ("Confidence", 7.15, 8.35),
        ("Number of papers found", 8.35, 10.0),
    ]
    for title, x0, x1 in columns:
        ax.text(
            (x0 + x1) / 2,
            -0.75,
            title,
            ha="center",
            va="center",
            fontsize=9,
            fontweight="bold",
        )

    for i, (_, row) in enumerate(panel.iterrows()):
        judgement = str(row.get("paperclip_summary_judgement", "pending_review"))
        if judgement == "nan":
            judgement = "pending_review"
        tier = str(row.get("paperclip_evidence_tier", ""))
        direction = str(row.get("paperclip_direction", "unclear"))
        confidence = row.get("paperclip_confidence_score")
        found = int(row.get("paperclip_n_papers_found", 0) or 0)

        row_bg = "#fbfbfb" if i % 2 == 0 else "#f4f4f4"
        ax.add_patch(
            plt.Rectangle((0, i), 10, 1, facecolor=row_bg, edgecolor="#dddddd", lw=0.4)
        )
        ax.add_patch(
            plt.Rectangle(
                (0, i),
                1.65,
                1,
                facecolor=PAPERCLIP_COLORS.get(judgement, "#dee2e6"),
                edgecolor="#ffffff",
                lw=0.8,
            )
        )
        ax.text(
            0.825,
            i + 0.5,
            PAPERCLIP_LABELS.get(judgement, judgement),
            ha="center",
            va="center",
            fontsize=8,
        )
        ax.text(
            1.78,
            i + 0.5,
            TIER_LABELS.get(tier, "—"),
            ha="left",
            va="center",
            fontsize=7.5,
        )
        ax.text(
            4.68,
            i + 0.5,
            DIR_LABELS.get(direction, direction if direction != "nan" else "—"),
            ha="left",
            va="center",
            fontsize=7.5,
        )
        confidence_text = (
            f"{int(confidence)}/5" if pd.notna(confidence) else "—"
        )
        ax.text(7.75, i + 0.5, confidence_text, ha="center", va="center", fontsize=8)
        ax.text(
            9.175,
            i + 0.5,
            str(found),
            ha="center",
            va="center",
            fontsize=8,
        )

    ax.set_yticks(np.arange(n) + 0.5)
    ax.set_yticklabels(panel["TF"].astype(str).tolist(), fontsize=8)
    ax.set_xticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(
        f"Paperclip literature review of {model_label} top-25 TF candidates",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    handles = [
        mpatches.Patch(color=color, label=PAPERCLIP_LABELS[key])
        for key, color in PAPERCLIP_COLORS.items()
    ]
    ax.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.08),
        ncol=5,
        frameon=False,
        fontsize=8,
    )
    fig.tight_layout()
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)


def make_paperclip_figures() -> None:
    for slug, spec in MODEL_SPECS.items():
        make_paperclip_figure(
            spec["paperclip"],
            spec["label"],
            PAPER_FIGURES / f"btla_paperclip_{slug}.png",
        )


def main() -> None:
    PAPER_FIGURES.mkdir(parents=True, exist_ok=True)
    make_crispri_figure()
    make_multiomics_figures()
    make_paperclip_figures()
    print(f"Wrote BTLA figures to {PAPER_FIGURES}")


if __name__ == "__main__":
    main()
