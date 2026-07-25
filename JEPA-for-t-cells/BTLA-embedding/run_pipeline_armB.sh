#!/usr/bin/env bash
# Run the BTLA CSLS pipeline for exp4 Arm B (SIGReg) embeddings.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/BTLA-embedding"
export PYTHONPATH="$ROOT/src"
BTLA_NORM_CSV="${BTLA_NORM_CSV:-$ROOT/../BulkFormer/data/original_processed_data/BTLA_norm.csv}"

# Best available Arm B checkpoint (120k peak; step=120000.ckpt no longer on disk).
CKPT="${ARM_B_CKPT:-$ROOT/runs/exp4_armB/checkpoints/step=160000.ckpt}"
ENCODER="$ROOT/runs/exp4_armB/encoder_step160k.pt"
BULK_LABEL="btla_bulk_armB"
QUERY_NPZ="$ROOT/runs/gene_embeddings/exp4_armB_best_gene_query.npz"
BULK_NPZ="$OUT/external_bulk/${BULK_LABEL}/${BULK_LABEL}_embeddings.npz"
BULK_DIR="$OUT/external_bulk/${BULK_LABEL}"

echo "=== JEPA BTLA CSLS pipeline (Arm B / SIGReg) ==="
echo "Checkpoint: $CKPT"
echo "Output root: $OUT"

# Extract context_encoder state dict for embed_external_bulk (expects .pt).
if [[ ! -f "$ENCODER" ]]; then
  echo "Extracting encoder from checkpoint ..."
  python3 - <<PY
import sys
import torch
from pathlib import Path

root = Path("$ROOT")
sys.path.insert(0, str(root / "src"))
sys.path.insert(0, str(root / "scripts"))
from jepa_poc.config import load_config
from save_gene_embeddings import load_esm_encoder_from_checkpoint

ckpt = Path("$CKPT")
out = Path("$ENCODER")
cfg = load_config(str(root / "configs/exp3.yaml"))
enc = load_esm_encoder_from_checkpoint(cfg, ckpt, "arm2")
out.parent.mkdir(parents=True, exist_ok=True)
torch.save(enc.state_dict(), out)
print(f"Wrote {out}")
PY
fi

# Contextual bulk embeddings through Arm B encoder.
if [[ ! -f "$BULK_NPZ" ]]; then
  echo "Running embed_external_bulk.py (Arm B) ..."
  python3 "$ROOT/scripts/embed_external_bulk.py" \
    --csv "$BTLA_NORM_CSV" \
    --label "$BULK_LABEL" \
    --out-dir "$BULK_DIR" \
    --encoder "$ENCODER" \
    --reference-embeddings "$ROOT/runs/benchmark/exp4_armB_step160k/embeddings_none.npz"
fi

# Static gene_query embeddings from best Arm B checkpoint.
if [[ ! -f "$QUERY_NPZ" ]]; then
  echo "Running save_gene_embeddings.py (Arm B) ..."
  python3 "$ROOT/scripts/save_gene_embeddings.py" \
    --checkpoint "$CKPT" --arm arm2 \
    --label exp4_armB_best --step 160000
fi

# Export CSLS-ready bundles.
python3 "$ROOT/scripts/export_btla_jepa_embeddings.py" \
  --out-root "$OUT" \
  --bulk-npz "$BULK_NPZ" \
  --query-npz "$QUERY_NPZ" \
  --context-slug jepa_context_armB \
  --query-slug jepa_query_armB \
  --encoder-label "exp4 Arm B (SIGReg, step=160k)" \
  --version both

for MODEL in jepa_context_armB jepa_query_armB; do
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
echo "Done. Results under $OUT/results/{jepa_context_armB,jepa_query_armB}/"
