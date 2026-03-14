# LoRA + KL-Anchor

This repo is organized around one workflow:

1. Generate an anchor set from a base model on Tulu 3 SFT prompts.
2. Fine-tune a LoRA model with a mixed gradient:
   supervised task loss + teacher KL on that anchor set.

The teacher is the base model. The student is the LoRA-tuned model.

## Requirements

- Python environment with `mlx`, `mlx-lm`, `datasets`, and `pyyaml`
- A local MLX model directory or a Hugging Face model ID that `mlx_lm` can load
- A supervised task dataset directory containing:
  - `train.jsonl`
  - `valid.jsonl`
  - optionally `test.jsonl`

The examples in this README assume you run commands from the repo root.

## Step 1: Generate an Anchor Set

`generate_tulu3_sft_anchor_set.py` samples prompts from `allenai/tulu-3-sft-mixture`,
filters to prompts shorter than a token limit, then generates assistant responses
from the base model.

The resulting local dataset is written as `train.jsonl` plus `metadata.json`.

Example:

```bash
python generate_tulu3_sft_anchor_set.py \
  --model Qwen2.5-0.5B-Instruct \
  --output-dir tulu3-sft-anchor-set-1000 \
  --source-split 'train[:-1024]' \
  --num-samples 1000 \
  --max-prompt-tokens 1024 \
  --max-response-tokens 512 \
  --batch-size 16
```

Important defaults:

- Sampling settings are the recommended anchor-generation settings:
  - `temp=0.7`
  - `top_p=0.95`
  - `top_k=20`
  - `repeat_penalty=1.1`
- The source split defaults to `train[:-1024]`, leaving `train[-1024:]` untouched for held-out KL evaluation.
- The generated anchor dataset is assistant-only for KL training.

After generation, inspect `metadata.json`. In particular:

- `max_prompt_tokens`
- `max_total_tokens`

`max_total_tokens` tells you how large `kl_max_seq_length` needs to be during training.

## Step 2: Train LoRA + KL-Anchor

`train_lora_kl.py` performs one combined update per outer iteration:

- task gradient from your supervised dataset
- KL gradient from the local anchor set

The mix is controlled by:

- `task_grad_mix`

For example:

- `0.9` means `90%` task gradient and `10%` KL gradient
- `0.5` means `50%` / `50%`

The simplest way to run training is with a YAML config.

Example config:

```yaml
model: "Qwen2.5-0.5B-Instruct"
teacher_model: null
train: true
fine_tune_type: lora

optimizer: adam
optimizer_config:
  adam:
    betas: [0.9, 0.9999]
    eps: 1e-6
    bias_correction: true

data: "train"
seed: 0
num_layers: 24
batch_size: 1
kl_batch_size: 1
iters: 1000
val_batches: 0
learning_rate: 1e-4
steps_per_report: 1
steps_per_eval: 10000000
grad_accumulation_steps: 1
resume_adapter_file: null
adapter_path: "adapters-lora-kl-anchor"
save_every: 2500
test: false
max_seq_length: 8192
kl_max_seq_length: 1536
grad_checkpoint: true
mask_prompt: false

kl_anchor_data: "tulu3-sft-anchor-set-1000"
kl_holdout_size: 1024
kl_mask_prompt: false
kl_exclude_last_token: true
task_grad_mix: 0.9

lora_parameters:
  keys: ["self_attn.q_proj", "self_attn.v_proj", "self_attn.k_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
  rank: 128
  scale: 0.25
  dropout: 0.0

lr_schedule:
  name: cosine_decay
  warmup: 10
  warmup_init: 1e-5
  arguments: [1e-4, 1000, 1e-5]
```

Save that as `train_lora_kl_anchor.yaml`, then run:

```bash
python train_lora_kl.py --config train_lora_kl_anchor.yaml
```

## Notes on the Anchor Path

- When `kl_anchor_data` is set, the trainer reads the local anchor dataset instead of raw Tulu reference completions.
- The trainer automatically uses assistant-only KL on those anchor examples.
- `kl_exclude_last_token: true` is useful for synthetic anchor completions, because the final EOS/suffix token may be off-policy if generation was length-capped.
- The teacher model defaults to `model` when `teacher_model` is `null`.

## Key Files

- `generate_tulu3_sft_anchor_set.py`: builds the local anchor dataset
- `train_lora_kl.py`: LoRA training with KL-anchor mixing
- `train_lora_kl_anchor.yaml`: example anchor-training config
- `evaluate.py`: downstream task evaluation
- `evaluate_gsm8k.py`: GSM8K evaluation
- `evaluate_kl.py`: held-out KL evaluation
