#!/usr/bin/env bash
# Run the BTLA CSLS pipeline for both JEPA embedding versions.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/BTLA-embedding"
export PYTHONPATH="$ROOT/src"
BTLA_NORM_CSV="${BTLA_NORM_CSV:-$ROOT/../BulkFormer/data/original_processed_data/BTLA_norm.csv}"

echo "=== JEPA BTLA CSLS pipeline ==="
echo "Output root: $OUT"

# 0) Ensure contextual bulk embeddings exist (v1 source)
BULK_NPZ="$OUT/external_bulk/btla_bulk_armA/btla_bulk_armA_embeddings.npz"
if [[ ! -f "$BULK_NPZ" ]]; then
  echo "Running embed_external_bulk.py ..."
  python3 "$ROOT/scripts/embed_external_bulk.py" \
    --csv "$BTLA_NORM_CSV" \
    --label btla_bulk_armA \
    --out-dir "$OUT/external_bulk" \
    --encoder "$ROOT/runs/exp4_armA/ema_target_encoder.pt"
fi

# 0b) Ensure gene_query embeddings exist (v2 source)
QUERY_NPZ="$ROOT/runs/gene_embeddings/exp4_armA_gene_query.npz"
if [[ ! -f "$QUERY_NPZ" ]]; then
  echo "Running save_gene_embeddings.py ..."
  python3 "$ROOT/scripts/save_gene_embeddings.py" \
    --encoder "$ROOT/runs/exp4_armA/ema_target_encoder.pt" \
    --label exp4_armA
fi

# 1) Export CSLS-ready embedding bundles
python3 "$ROOT/scripts/export_btla_jepa_embeddings.py" --out-root "$OUT" --version both

for MODEL in jepa_context jepa_query; do
  echo ""
  echo "=== $MODEL: CSLS ranking (08b) ==="
  python3 "$ROOT/scripts/btla_csls_track.py" --model-slug "$MODEL" --out-root "$OUT"

  echo "=== $MODEL: CRISPRi confirmation (08f) ==="
  python3 "$ROOT/scripts/btla_crispri_track.py" --model-slug "$MODEL" --out-root "$OUT"

  echo "=== $MODEL: Multi-omics matrix (08e) ==="
  python3 "$ROOT/scripts/btla_multiomics_track.py" --model-slug "$MODEL" --out-root "$OUT"

  if [[ -n "${PAPERCLIP_API_KEY:-}" ]]; then
    echo "=== $MODEL: Paperclip search (08d) ==="
    python3 "$ROOT/scripts/run_btla_paperclip.py" --model-slug "$MODEL" --out-root "$OUT"
    echo "=== $MODEL: Paperclip grading ==="
    python3 "$ROOT/scripts/grade_btla_paperclip.py" --model-slug "$MODEL" --out-root "$OUT"
    echo "=== $MODEL: Paperclip panel ==="
    python3 "$ROOT/scripts/btla_paperclip_panel.py" --model-slug "$MODEL" --out-root "$OUT"
  else
    echo "=== Skipping Paperclip for $MODEL (set PAPERCLIP_API_KEY) ==="
  fi
done

echo ""
echo "Done. Results under $OUT/results/{jepa_context,jepa_query}/"
