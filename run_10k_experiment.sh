#!/bin/bash
set -euo pipefail

ROOT="/Users/natebreslow/Documents/continualUpdate"
LOGDIR="$ROOT/run_logs"
PY="/Users/natebreslow/miniconda3/envs/mlx-experiment/bin/python"
MODEL="$ROOT/Qwen2.5-0.5B-Instruct"

mkdir -p "$LOGDIR"
cd "$ROOT"

{
  echo "[start] $(date)"

  "$PY" "$ROOT/generate_tulu3_sft_anchor_set.py" \
    --model "$MODEL" \
    --output-dir "$ROOT/tulu3-sft-anchor-set-10000" \
    --num-samples 10000 \
    --batch-size 16 2>&1 | tee "$LOGDIR/anchor_generate_10k.log"

  "$PY" "$ROOT/train_lora_kl.py" \
    --config "$ROOT/train_lora_kl_anchor_10k.yaml" 2>&1 | tee "$LOGDIR/anchor_train_10k.log"

  "$PY" "$ROOT/evaluate.py" \
    --model "$MODEL" \
    --adapter-path "$ROOT/adapters-lora-kl-anchor-10k" 2>&1 | tee "$LOGDIR/evaluate_anchor_pii_10k.log"

  "$PY" "$ROOT/evaluate_gsm8k.py" \
    --model "$MODEL" \
    --adapter-path "$ROOT/adapters-lora-kl-anchor-10k" 2>&1 | tee "$LOGDIR/evaluate_anchor_gsm8k_10k.log"

  "$PY" -m mlx_lm.lora \
    --config "$ROOT/train_10k.yaml" 2>&1 | tee "$LOGDIR/plain_train_10k.log"

  "$PY" "$ROOT/evaluate.py" \
    --model "$MODEL" \
    --adapter-path "$ROOT/adapters-long-10k" 2>&1 | tee "$LOGDIR/evaluate_plain_pii_10k.log"

  "$PY" "$ROOT/evaluate_gsm8k.py" \
    --model "$MODEL" \
    --adapter-path "$ROOT/adapters-long-10k" 2>&1 | tee "$LOGDIR/evaluate_plain_gsm8k_10k.log"

  echo "[done] $(date)"
} | tee "$LOGDIR/experiment_10k_master.log"
