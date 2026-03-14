#!/usr/bin/env bash
set -euo pipefail

ROOT="/Users/natebreslow/Documents/continualUpdate"
PY="/Users/natebreslow/miniconda3/envs/mlx-experiment/bin/python"
LOG_DIR="$ROOT/run_logs"
MIX075_LOG="$LOG_DIR/mix075_train_10k.log"
MIX075_ADAPTER="adapters-lora-kl-anchor-10k-mix075"
MIX09_CFG="$ROOT/train_lora_kl_anchor_10k_mix09.yaml"
MIX09_ADAPTER="adapters-lora-kl-anchor-10k-mix09"
MIX09_LOG="$LOG_DIR/mix09_train_10k.log"
MIX075_PII_LOG="$LOG_DIR/evaluate_mix075_pii_10k.log"
MIX075_GSM8K_LOG="$LOG_DIR/evaluate_mix075_gsm8k_10k.log"
MIX09_PII_LOG="$LOG_DIR/evaluate_mix09_pii_10k.log"
MIX09_GSM8K_LOG="$LOG_DIR/evaluate_mix09_gsm8k_10k.log"
SUMMARY_JSON="$LOG_DIR/frontier_metrics_10k_all.json"
PLOT_PATH="$ROOT/tradeoff_10k_all.png"

mkdir -p "$LOG_DIR"

cd "$ROOT"

echo "[start] $(date)"
echo "[wait] Monitoring $MIX075_LOG for completion"

"$PY" - <<'PY'
import sys
import time
from pathlib import Path

log = Path("/Users/natebreslow/Documents/continualUpdate/run_logs/mix075_train_10k.log")
seen_size = 0
nan_hits = 0
completion_markers = (
    "Saved final adapter weights",
    "Saved final weights",
)

while True:
    if log.exists():
        text = log.read_text()
        if len(text) > seen_size:
            delta = text[seen_size:]
            seen_size = len(text)
            nan_hits += delta.lower().count(" nan")
            if nan_hits >= 3:
                print("[error] Repeated NaNs detected while waiting for mix075 completion", file=sys.stderr)
                sys.exit(1)
        if any(marker in text for marker in completion_markers):
            print("[wait] mix075 training complete")
            sys.exit(0)
    time.sleep(60)
PY

echo "[eval] mix075 PII"
"$PY" "$ROOT/evaluate.py" --adapter-path "$MIX075_ADAPTER" 2>&1 | tee "$MIX075_PII_LOG"

echo "[eval] mix075 GSM8K"
"$PY" "$ROOT/evaluate_gsm8k.py" --adapter-path "$MIX075_ADAPTER" 2>&1 | tee "$MIX075_GSM8K_LOG"

echo "[train] mix09"
"$PY" "$ROOT/train_lora_kl.py" --config "$MIX09_CFG" 2>&1 | tee "$MIX09_LOG"

echo "[eval] mix09 PII"
"$PY" "$ROOT/evaluate.py" --adapter-path "$MIX09_ADAPTER" 2>&1 | tee "$MIX09_PII_LOG"

echo "[eval] mix09 GSM8K"
"$PY" "$ROOT/evaluate_gsm8k.py" --adapter-path "$MIX09_ADAPTER" 2>&1 | tee "$MIX09_GSM8K_LOG"

echo "[plot] Summarizing frontier"
"$PY" - <<'PY'
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path("/Users/natebreslow/Documents/continualUpdate")
LOG_DIR = ROOT / "run_logs"

PII_PATTERNS = {
    "parse": re.compile(r"JSON parse accuracy: ([0-9.]+)%"),
    "precision": re.compile(r"Micro precision: ([0-9.]+)"),
    "recall": re.compile(r"Micro recall: ([0-9.]+)"),
    "f1": re.compile(r"Micro F1 \(answers\): ([0-9.]+)"),
}
GSM8K_PATTERN = re.compile(r"Accuracy: \d+/\d+ \(([0-9.]+)%\)")


def parse_pii(path: Path):
    text = path.read_text()
    out = {}
    for key, pattern in PII_PATTERNS.items():
        match = pattern.search(text)
        if not match:
            raise ValueError(f"Missing {key} in {path}")
        out[key] = float(match.group(1))
    return out


def parse_gsm8k(path: Path):
    text = path.read_text()
    match = GSM8K_PATTERN.search(text)
    if not match:
        raise ValueError(f"Missing GSM8K accuracy in {path}")
    return float(match.group(1))


data = {
    "Base": {
        "parse": 9.80,
        "precision": 0.0000,
        "recall": 0.0000,
        "f1": 0.0000,
        "gsm8k": 49.4314,
    },
    "KL-anchor 10k (mix=0.5)": {
        "parse": 96.80,
        "precision": 0.8587,
        "recall": 0.7931,
        "f1": 0.8246,
        "gsm8k": 48.0667,
    },
    "KL-anchor 10k (mix=0.75)": {
        **parse_pii(LOG_DIR / "evaluate_mix075_pii_10k.log"),
        "gsm8k": parse_gsm8k(LOG_DIR / "evaluate_mix075_gsm8k_10k.log"),
    },
    "KL-anchor 10k (mix=0.9)": {
        **parse_pii(LOG_DIR / "evaluate_mix09_pii_10k.log"),
        "gsm8k": parse_gsm8k(LOG_DIR / "evaluate_mix09_gsm8k_10k.log"),
    },
    "Plain LoRA 10k": {
        "parse": 98.80,
        "precision": 0.9216,
        "recall": 0.8689,
        "f1": 0.8945,
        "gsm8k": 33.0553,
    },
}

summary_path = LOG_DIR / "frontier_metrics_10k_all.json"
summary_path.write_text(json.dumps(data, indent=2))

order = [
    "Base",
    "KL-anchor 10k (mix=0.5)",
    "KL-anchor 10k (mix=0.75)",
    "KL-anchor 10k (mix=0.9)",
    "Plain LoRA 10k",
]

plt.figure(figsize=(8, 6))
for label in order:
    point = data[label]
    plt.scatter(point["gsm8k"], point["f1"], s=90)
    plt.annotate(label, (point["gsm8k"], point["f1"]), xytext=(6, 6), textcoords="offset points")

plt.xlabel("GSM8K accuracy (%)")
plt.ylabel("PII extraction micro F1")
plt.title("Task-Retention Frontier (10k runs)")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(ROOT / "tradeoff_10k_all.png", dpi=200)
PY

echo "[done] $(date)"
