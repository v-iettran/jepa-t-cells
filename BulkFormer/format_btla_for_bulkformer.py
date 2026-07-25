#!/usr/bin/env python3
"""
Format BTLA_norm.csv for BulkFormer input.

- BTLA_norm.csv: genes × samples (raw count), first column = gene symbols.
- Output: samples × genes with Ensembl ID columns, log1p(count) values,
  missing BulkFormer vocabulary genes filled with -10.
"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description="Format BTLA count data for BulkFormer.")
    parser.add_argument(
        "--count-csv",
        default="data/original_processed_data/BTLA_norm.csv",
        help="Path to BTLA count matrix (genes × samples, first column = gene symbols)",
    )
    parser.add_argument(
        "--gene-info",
        default="data/core_inputs/bulkformer_gene_info.csv",
        help="Path to bulkformer_gene_info.csv (gene_symbol, ensg_id)",
    )
    parser.add_argument(
        "--output",
        default="data/core_inputs/BTLA_bulkformer_input.csv",
        help="Path to save aligned samples × genes matrix (Ensembl IDs, log1p)",
    )
    parser.add_argument(
        "--output-mask",
        default="data/core_inputs/BTLA_bulkformer_mask.csv",
        help="Path to save mask (per-gene imputed vs present) for mask_prob",
    )
    args = parser.parse_args()

    # 1. Load count matrix: genes × samples, first column = gene symbols
    df = pd.read_csv(args.count_csv)
    gene_col = df.columns[0]
    df = df.set_index(gene_col)
    # Samples × genes
    X = df.T.astype(np.float64)

    # 2. Log transform (raw count -> log(1 + count))
    X = np.log1p(X)

    # 3. BulkFormer gene list (Ensembl IDs) and symbol -> ensg mapping
    gene_info = pd.read_csv(args.gene_info)
    bulkformer_gene_list = gene_info["ensg_id"].tolist()
    symbol_to_ensg = gene_info.set_index("gene_symbol")["ensg_id"].to_dict()
    bulkformer_set = set(bulkformer_gene_list)

    # 4. Map our gene symbols to Ensembl; keep only genes in BulkFormer vocab
    common_symbols = [
        c
        for c in X.columns
        if c in symbol_to_ensg and symbol_to_ensg[c] in bulkformer_set
    ]
    X_ensg = X[common_symbols].rename(columns=symbol_to_ensg)
    # If multiple symbols map to same Ensembl ID, take first
    X_ensg = X_ensg.loc[:, ~X_ensg.columns.duplicated(keep="first")]

    # 5. Align to full BulkFormer gene list: add -10 for missing genes
    to_fill = [g for g in bulkformer_gene_list if g not in X_ensg.columns]
    if to_fill:
        fill_df = pd.DataFrame(
            np.full((X_ensg.shape[0], len(to_fill)), -10.0),
            index=X_ensg.index,
            columns=to_fill,
        )
        X_aligned = pd.concat([X_ensg, fill_df], axis=1)[bulkformer_gene_list]
    else:
        X_aligned = X_ensg[bulkformer_gene_list]

    # 6. Mask: 1 = imputed (missing), 0 = present
    var = pd.DataFrame(index=bulkformer_gene_list)
    var["mask"] = [1 if g in to_fill else 0 for g in bulkformer_gene_list]
    mask_prob = var["mask"].mean()

    # 7. Save
    output_path = Path(args.output)
    output_mask_path = Path(args.output_mask)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_mask_path.parent.mkdir(parents=True, exist_ok=True)

    X_aligned.to_csv(output_path)
    var.to_csv(output_mask_path)
    print(f"Saved aligned matrix: {output_path}")
    print(f"  Shape: {X_aligned.shape} (samples × genes)")
    print(f"  Genes present in BTLA: {len(common_symbols)}")
    print(f"  Genes imputed (-10): {len(to_fill)}")
    print(f"  mask_prob for BulkFormer: {mask_prob:.4f}")
    print(f"Saved mask: {output_mask_path}")


if __name__ == "__main__":
    main()
