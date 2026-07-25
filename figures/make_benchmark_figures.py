"""Generate figures for JEPA_TRANSCRIPTOMICS_PAPER.md from recorded benchmark artifacts.

Sources (read-only):
  - JEPA-for-t-cells/runs/benchmark/benchmark_table.md
      (Tasks 1-2, 4; exp1/pca/scvi, and Model 1 = exp4_armA, batch_mode=none)
  - JEPA-for-t-cells/runs/benchmark/exp4_armB_step160k/exp4_armB_step160k_eval.md
      (Tasks 1-2, 4; Model 2 = exp4_armB step 160k, batch_mode=none)
  - JEPA-for-t-cells/runs/task5_batchfix/task5_results.json      (Task 5; exp1/pca/scvi)
  - JEPA-for-t-cells/runs/benchmark/exp4_armA/task5/task5_exp4_armA_results.json (Task 5; Model 1)
  - JEPA-for-t-cells/runs/benchmark/exp4_armB/task5/task5_exp4_armB_results.json (Task 5; Model 2)
  - BulkFormer/BTLA_CSLS_multiomics/results/.../nb08f_three_track_crispri_comparison.csv
  - JEPA-for-t-cells/BTLA-embedding/results/*/nb08f_*_crispri_confirmation.csv

Model 1 / Model 2 are exp4 Arm A / Arm B (within-batch-regularized VICReg / SIGReg), not the
earlier pre-fix arm1/arm2 training pass. See paper Section 3.5-3.6 for why.

Run: python3 make_figures.py   (writes PNGs into this directory)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

FIG_DIR = Path(__file__).resolve().parent
ROOT = FIG_DIR.parent

JEPA_ROOT = ROOT / "JEPA-for-t-cells"
BULKFORMER_ROOT = ROOT / "BulkFormer"

MODEL_COLORS = {
    "Model 0 (exp1)": "#9aa5b1",
    "Model 1 (exp4 Arm A, VICReg)": "#3f7cac",
    "Model 2 (exp4 Arm B, SIGReg)": "#d1495b",
    "PCA-50": "#f2a541",
    "scVI-10": "#4c956c",
}
MODEL_ORDER = list(MODEL_COLORS.keys())
KEY_TO_LABEL = {
    "exp1": "Model 0 (exp1)",
    "arm1": "Model 1 (exp4 Arm A, VICReg)",
    "arm2": "Model 2 (exp4 Arm B, SIGReg)",
    "pca": "PCA-50",
    "scvi": "scVI-10",
}

plt.rcParams.update(
    {
        "font.size": 10.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 150,
    }
)


def _bar(ax, labels, values, colors, ylabel, title, ymin=None, ymax=None, value_fmt="{:.3f}"):
    bars = ax.bar(labels, values, color=colors, width=0.62, edgecolor="white", linewidth=0.6)
    for b, v in zip(bars, values):
        ax.text(
            b.get_x() + b.get_width() / 2,
            v + 0.008 * (1 if v >= 0 else -1),
            value_fmt.format(v),
            ha="center",
            va="bottom" if v >= 0 else "top",
            fontsize=8.6,
        )
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10.5, loc="left")
    if ymin is not None or ymax is not None:
        ax.set_ylim(ymin, ymax)
    ax.tick_params(axis="x", rotation=20)
    for tick in ax.get_xticklabels():
        tick.set_ha("right")
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)
    return bars


def fig1_decode_bars():
    """Tasks 1-2 (all 5 held-out genes) and Task 4 (strong-effect stratum), ridge decode.

    Model 0/PCA/scVI from benchmark_table.md; Model 1 = exp4_armA (batch_mode=none) from the
    same table; Model 2 = exp4_armB step-160k (batch_mode=none) from
    exp4_armB_step160k_eval.md. Y-axis is truncated at 0.45 (disclosed in caption + axis break
    marks) so that the 0.5-0.85 performance band is legible; this does not change relative
    ordering.
    """
    task12 = {
        "exp1": 0.591,
        "arm1": 0.800,  # Model 1 = exp4 Arm A, batch_mode=none
        "arm2": 0.513,  # Model 2 = exp4 Arm B, step 160k, batch_mode=none
        "pca": 0.832,
        "scvi": 0.505,
    }
    task4_strong = {
        "exp1": 0.511,
        "arm1": 0.574,
        "arm2": 0.448,
        "pca": 0.740,
        "scvi": 0.536,
    }

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.3), sharey=True)
    labels = [KEY_TO_LABEL[k] for k in task12]
    colors = [MODEL_COLORS[l] for l in labels]

    _bar(
        axes[0],
        labels,
        list(task12.values()),
        colors,
        ylabel="Ridge decode $\\Delta$-Pearson",
        title="(a) Tasks 1-2: held-out decode\n(5 strict held-out genes)",
        ymin=0.40,
        ymax=0.90,
    )
    _bar(
        axes[1],
        labels,
        list(task4_strong.values()),
        colors,
        ylabel="",
        title="(b) Task 4: strong-effect stratum\n(n=313 of 938 perturbations)",
        ymin=0.40,
        ymax=0.90,
    )
    for ax in axes:
        ax.axhline(0.5, color="black", linewidth=0.8, linestyle=":", alpha=0.6)
    fig.suptitle(
        "In-distribution linear decode of perturbation effects (ridge regression)\n"
        "y-axis truncated at 0.40 to resolve differences; PCA remains the strongest in-distribution baseline",
        fontsize=10,
        y=1.04,
    )
    fig.tight_layout()
    out = FIG_DIR / "fig1_decode_ridge_bars.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out)


def fig2_task5_transfer():
    """Task 5: in-distribution vs external-transfer ridge decode, and cross-dataset agreement AUROC.

    Model 0/PCA/scVI from JEPA-for-t-cells/runs/task5_batchfix/task5_results.json.
    Model 1 = exp4_armA from runs/benchmark/exp4_armA/task5/task5_exp4_armA_results.json.
    Model 2 = exp4_armB (step 160k) from runs/benchmark/exp4_armB/task5/task5_exp4_armB_results.json
    (via TASK5_EXP4_ARMB_REPORT.md, batch_mode=none). Both Model 1 and Model 2 use batch_mode=none,
    the only well-defined mode on this external dataset (Section 3.7 of the paper).
    """
    legacy_path = JEPA_ROOT / "runs" / "task5_batchfix" / "task5_results.json"
    legacy = json.loads(legacy_path.read_text())

    armA_path = JEPA_ROOT / "runs" / "benchmark" / "exp4_armA" / "task5" / "task5_exp4_armA_results.json"
    armA = json.loads(armA_path.read_text())["exp4_armA"]

    keys = ["exp1", "arm1", "arm2", "pca", "scvi"]
    in_dist = {
        "exp1": legacy["exp1"]["in_distribution"]["ridge"],
        "arm1": armA["in_distribution"]["ridge"],
        "arm2": 0.513,  # exp4_armB step 160k, batch_mode=none (TASK5_EXP4_ARMB_REPORT.md)
        "pca": legacy["pca"]["in_distribution"]["ridge"],
        "scvi": legacy["scvi"]["in_distribution"]["ridge"],
    }
    transfer = {
        "exp1": legacy["exp1"]["decode_transfer"]["pooled"]["ridge_delta_pearson"],
        "arm1": armA["decode_transfer"]["pooled"]["ridge_delta_pearson"],
        "arm2": 0.508,
        "pca": legacy["pca"]["decode_transfer"]["pooled"]["ridge_delta_pearson"],
        "scvi": legacy["scvi"]["decode_transfer"]["pooled"]["ridge_delta_pearson"],
    }
    auroc = {
        "exp1": legacy["exp1"]["agreement"]["auroc_matched_vs_mismatched"],
        "arm1": armA["agreement"]["auroc_matched_vs_mismatched"],
        "arm2": 0.519,
        "pca": legacy["pca"]["agreement"]["auroc_matched_vs_mismatched"],
        "scvi": legacy["scvi"]["agreement"]["auroc_matched_vs_mismatched"],
    }
    retention = {
        "exp1": legacy["exp1"]["agreement"]["signal_retention"],
        "arm1": armA["agreement"]["signal_retention"],
        "arm2": 0.987,
        "pca": legacy["pca"]["agreement"]["signal_retention"],
        "scvi": legacy["scvi"]["agreement"]["signal_retention"],
    }
    in_dist = [in_dist[k] for k in keys]
    transfer = [transfer[k] for k in keys]
    auroc = [auroc[k] for k in keys]
    retention = [retention[k] for k in keys]
    labels = [KEY_TO_LABEL[k] for k in keys]
    colors = [MODEL_COLORS[l] for l in labels]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3))

    x = np.arange(len(labels))
    width = 0.38
    axes[0].bar(x - width / 2, in_dist, width, label="In-distribution (CZI)", color=colors, alpha=0.55)
    axes[0].bar(x + width / 2, transfer, width, label="External transfer (Arce 2024)", color=colors, alpha=1.0)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=20, ha="right")
    axes[0].set_ylabel("Ridge decode $\\Delta$-Pearson")
    axes[0].set_ylim(0.4, 0.95)
    axes[0].axhline(0.5, color="black", linewidth=0.8, linestyle=":", alpha=0.6)
    axes[0].set_title("(a) In-distribution vs. external transfer", fontsize=10.5, loc="left")
    axes[0].legend(fontsize=8, loc="lower right", frameon=False)
    axes[0].grid(axis="y", alpha=0.25, linewidth=0.6)

    _bar(
        axes[1],
        labels,
        auroc,
        colors,
        ylabel="AUROC (matched vs. mismatched gene pairs)",
        title="(b) Cross-dataset agreement",
        ymin=0.25,
        ymax=0.9,
    )
    axes[1].axhline(0.5, color="black", linewidth=0.8, linestyle="--", alpha=0.6)

    _bar(
        axes[2],
        labels,
        retention,
        colors,
        ylabel="Signal retention (Arce norm / CZI norm)",
        title="(c) Signature-magnitude retention",
        ymin=0.0,
        ymax=1.1,
    )

    fig.suptitle(
        "Task 5: cross-dataset transfer to an independent CD4$^+$ T-cell CRISPRi dataset (Arce et al. 2024)",
        fontsize=10.5,
        y=1.03,
    )
    fig.tight_layout()
    out = FIG_DIR / "fig2_task5_transfer.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out)


def fig3_btla_crispri():
    """BTLA downstream CRISPRi confirmation fraction across CSLS TF-ranking tracks.

    Sources:
      - BulkFormer/.../nb08f_three_track_crispri_comparison.csv (BulkFormer, GREmLN, GENIE3)
      - JEPA-for-t-cells/BTLA-embedding/results/*/nb08f_*_crispri_confirmation.csv (JEPA tracks)
    Note: fractions are on non-identical TF pools/vocabularies (see paper Results/Limitations);
    this compares confirmation *rates* on each track's own top-25, not fold-enrichment.
    """
    bf_path = (
        BULKFORMER_ROOT
        / "BTLA_CSLS_multiomics"
        / "results"
        / "btla_csls_multiomics"
        / "nb08f_three_track_crispri_comparison.csv"
    )
    bf = pd.read_csv(bf_path).set_index("track")

    jepa_root = JEPA_ROOT / "BTLA-embedding" / "results"
    jepa_labels = {
        "jepa_context": "JEPA Model 1\n(context, VICReg)",
        "jepa_query": "JEPA Model 1\n(query, VICReg)",
        "jepa_context_armB": "JEPA Model 2\n(context, SIGReg)",
        "jepa_query_armB": "JEPA Model 2\n(query, SIGReg)",
    }
    jepa_rows = {}
    for slug, label in jepa_labels.items():
        df = pd.read_csv(jepa_root / slug / f"nb08f_{slug}_csls_top25_crispri_confirmation.csv")
        scorable = df.dropna(subset=["primary_frac_confirmed"])
        jepa_rows[label] = (
            scorable["primary_frac_confirmed"].mean(),
            int(len(scorable)),
        )

    labels = [
        "GREmLN CSLS",
        "GENIE3",
        "BulkFormer CSLS",
        jepa_labels["jepa_context"],
        jepa_labels["jepa_query"],
        jepa_labels["jepa_context_armB"],
        jepa_labels["jepa_query_armB"],
    ]
    values = [
        bf.loc["GREmLN CSLS", "mean_primary_frac_confirmed"],
        bf.loc["GENIE3", "mean_primary_frac_confirmed"],
        bf.loc["BulkFormer CSLS", "mean_primary_frac_confirmed"],
        jepa_rows[jepa_labels["jepa_context"]][0],
        jepa_rows[jepa_labels["jepa_query"]][0],
        jepa_rows[jepa_labels["jepa_context_armB"]][0],
        jepa_rows[jepa_labels["jepa_query_armB"]][0],
    ]
    n_scorable = [
        int(bf.loc["GREmLN CSLS", "n_scorable"]),
        int(bf.loc["GENIE3", "n_scorable"]),
        int(bf.loc["BulkFormer CSLS", "n_scorable"]),
        jepa_rows[jepa_labels["jepa_context"]][1],
        jepa_rows[jepa_labels["jepa_query"]][1],
        jepa_rows[jepa_labels["jepa_context_armB"]][1],
        jepa_rows[jepa_labels["jepa_query_armB"]][1],
    ]
    colors = ["#c9c9c9", "#9aa5b1", "#f2a541", "#3f7cac", "#7fb3d5", "#d1495b", "#e8888f"]

    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    bars = ax.bar(labels, values, color=colors, width=0.62, edgecolor="white", linewidth=0.6)
    for b, v, n in zip(bars, values, n_scorable):
        ax.text(
            b.get_x() + b.get_width() / 2,
            v + 0.003,
            f"{v:.3f}\n(n={n})",
            ha="center",
            va="bottom",
            fontsize=8.2,
        )
    ax.set_ylabel("Mean CRISPRi-confirmed fraction\n(top-25 predicted TF targets)")
    ax.set_ylim(0, max(values) * 1.35)
    ax.tick_params(axis="x", rotation=18)
    for tick in ax.get_xticklabels():
        tick.set_ha("right")
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)
    ax.set_title(
        "BTLA in-house dataset: independent CD4$^+$ CRISPRi confirmation of CSLS-predicted TF targets\n"
        "(vocabularies differ across tracks: JEPA ranks ~193 TFs over 2,000 HVGs; BulkFormer ranks 1,811 TFs; "
        "GREmLN/GENIE3 rank 164/81 TFs; see Limitations)",
        fontsize=9.3,
        loc="left",
    )
    fig.tight_layout()
    out = FIG_DIR / "fig3_btla_crispri_comparison.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    fig1_decode_bars()
    fig2_task5_transfer()
    fig3_btla_crispri()
