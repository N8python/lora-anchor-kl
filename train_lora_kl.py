import argparse
import json
import math
import os
import re
import time
import types
from copy import deepcopy
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
import yaml
from datasets import load_dataset as hf_load_dataset
from mlx.nn.utils import average_gradients
from mlx.utils import tree_flatten, tree_map

from mlx_lm import batch_generate
from mlx_lm.sample_utils import make_logits_processors, make_sampler
from mlx_lm.tuner.callbacks import get_reporting_callbacks
from mlx_lm.tuner.datasets import CacheDataset, load_dataset, load_local_dataset
from mlx_lm.tuner.losses import kl_div_loss
from mlx_lm.tuner.trainer import TrainingArgs, TrainingCallback, evaluate, grad_checkpoint
from mlx_lm.tuner.utils import (
    build_schedule,
    linear_to_lora_layers,
    load_adapters,
    print_trainable_parameters,
)
from mlx_lm.utils import load, save_config

yaml_loader = yaml.SafeLoader
yaml_loader.add_implicit_resolver(
    "tag:yaml.org,2002:float",
    re.compile(
        """^(?:
     [-+]?(?:[0-9][0-9_]*)\\.[0-9_]*(?:[eE][-+]?[0-9]+)?
    |[-+]?(?:[0-9][0-9_]*)(?:[eE][-+]?[0-9]+)
    |\\.[0-9_]+(?:[eE][-+][0-9]+)?
    |[-+]?[0-9][0-9_]*(?::[0-5]?[0-9])+\\.[0-9_]*
    |[-+]?\\.(?:inf|Inf|INF)
    |\\.(?:nan|NaN|NAN))$""",
        re.X,
    ),
    list("-+0123456789."),
)


CONFIG_DEFAULTS = {
    "model": "Qwen2.5-0.5B-Instruct",
    "teacher_model": None,
    "train": False,
    "fine_tune_type": "lora",
    "optimizer": "adam",
    "optimizer_config": {
        "adam": {},
        "adamw": {},
        "muon": {},
        "sgd": {},
        "adafactor": {},
    },
    "data": "train",
    "seed": 0,
    "num_layers": 16,
    "batch_size": 4,
    "kl_batch_size": None,
    "iters": 1000,
    "val_batches": 25,
    "learning_rate": 1e-5,
    "steps_per_report": 10,
    "steps_per_eval": 200,
    "resume_adapter_file": None,
    "adapter_path": "adapters-kl",
    "save_every": 100,
    "test": False,
    "test_batches": 500,
    "max_seq_length": 2048,
    "kl_max_seq_length": 1024,
    "config": None,
    "grad_checkpoint": False,
    "grad_accumulation_steps": 1,
    "lr_schedule": None,
    "lora_parameters": {"rank": 8, "dropout": 0.0, "scale": 20.0},
    "mask_prompt": False,
    "report_to": None,
    "project_name": None,
    "kl_data_path": "allenai/tulu-3-sft-mixture",
    "kl_anchor_data": None,
    "kl_holdout_size": 1024,
    "kl_mask_prompt": False,
    "kl_exclude_last_token": False,
    "task_grad_mix": 0.5,
    "kl_on_policy": False,
    "kl_on_policy_max_prompt_tokens": 1024,
    "kl_on_policy_max_response_tokens": 512,
    "kl_on_policy_temp": 0.7,
    "kl_on_policy_top_p": 0.95,
    "kl_on_policy_top_k": 20,
    "kl_on_policy_repetition_penalty": 1.1,
}


def build_parser():
    parser = argparse.ArgumentParser(
        description="LoRA finetuning with an extra teacher-KL step on held-out Tulu prompts."
    )
    parser.add_argument(
        "--model",
        type=str,
        help="The path to the local model directory or Hugging Face repo.",
    )
    parser.add_argument(
        "--teacher-model",
        type=str,
        help="Optional separate teacher model path. Defaults to --model.",
    )
    parser.add_argument(
        "--train",
        action="store_true",
        help="Do training",
        default=None,
    )
    parser.add_argument(
        "--data",
        type=str,
        help=(
            "Directory with {train, valid, test}.jsonl files or the name "
            "of a Hugging Face dataset."
        ),
    )
    parser.add_argument(
        "--fine-tune-type",
        type=str,
        choices=["lora", "dora", "full"],
        help="Type of fine-tuning to perform: lora, dora, or full.",
    )
    parser.add_argument(
        "--optimizer",
        type=str,
        choices=["adam", "adamw", "muon", "sgd", "adafactor"],
        default=None,
        help="Optimizer to use for training.",
    )
    parser.add_argument(
        "--mask-prompt",
        action="store_true",
        help="Mask the prompt in the supervised loss when training",
        default=None,
    )
    parser.add_argument(
        "--kl-mask-prompt",
        action="store_true",
        help="Mask prompt tokens out of the KL regularization loss.",
        default=None,
    )
    parser.add_argument(
        "--num-layers",
        type=int,
        help="Number of layers to fine-tune. Use -1 for all.",
    )
    parser.add_argument("--batch-size", type=int, help="Supervised minibatch size.")
    parser.add_argument(
        "--kl-batch-size",
        type=int,
        help="KL minibatch size. Defaults to --batch-size when omitted.",
    )
    parser.add_argument("--iters", type=int, help="Outer iterations to train for.")
    parser.add_argument(
        "--val-batches",
        type=int,
        help="Number of validation batches, -1 uses the entire validation set.",
    )
    parser.add_argument("--learning-rate", type=float, help="Learning rate.")
    parser.add_argument(
        "--steps-per-report",
        type=int,
        help="Number of training steps between loss reporting.",
    )
    parser.add_argument(
        "--steps-per-eval",
        type=int,
        help="Number of training steps between validations.",
    )
    parser.add_argument(
        "--grad-accumulation-steps",
        type=int,
        help="Number of steps to accumulate before each optimizer update. Must be 1 for this script.",
    )
    parser.add_argument(
        "--resume-adapter-file",
        type=str,
        help="Load path to resume training from the given fine-tuned weights.",
    )
    parser.add_argument(
        "--adapter-path",
        type=str,
        help="Save/load path for the fine-tuned weights.",
    )
    parser.add_argument(
        "--save-every",
        type=int,
        help="Save the model every N iterations.",
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="Evaluate on the test set after training",
        default=None,
    )
    parser.add_argument(
        "--test-batches",
        type=int,
        help="Number of test set batches, -1 uses the entire test set.",
    )
    parser.add_argument(
        "--max-seq-length",
        type=int,
        help="Maximum sequence length for the supervised task batches.",
    )
    parser.add_argument(
        "--kl-max-seq-length",
        type=int,
        help="Maximum sequence length for the KL regularization batches.",
    )
    parser.add_argument(
        "--kl-data-path",
        type=str,
        help="Hugging Face dataset ID used for KL regularization.",
    )
    parser.add_argument(
        "--kl-anchor-data",
        type=str,
        help=(
            "Local directory for KL anchor data. Expected to contain train.jsonl "
            "and optionally metadata.json. When set, this overrides --kl-data-path "
            "and uses assistant-only prompt masking for KL."
        ),
    )
    parser.add_argument(
        "--kl-holdout-size",
        type=int,
        help=(
            "Number of tail examples to reserve from the KL dataset so the training "
            "split does not overlap with the default KL eval split."
        ),
    )
    parser.add_argument(
        "--kl-exclude-last-token",
        action="store_true",
        help=(
            "Exclude synthetic assistant-closing tokens from the KL loss. "
            "Useful for capped local anchor completions."
        ),
        default=None,
    )
    parser.add_argument(
        "--task-grad-mix",
        type=float,
        help=(
            "Mix weight for the supervised task gradient when combining it with "
            "the KL gradient. 0.5 means an even mix; 1.0 means task-only."
        ),
    )
    parser.add_argument(
        "--kl-on-policy",
        action="store_true",
        help=(
            "Generate the KL anchor completion from the current student model "
            "each training step instead of using a static KL dataset."
        ),
        default=None,
    )
    parser.add_argument(
        "--kl-on-policy-max-prompt-tokens",
        type=int,
        help="Maximum prompt length for the on-policy KL prompt pool.",
    )
    parser.add_argument(
        "--kl-on-policy-max-response-tokens",
        type=int,
        help="Maximum generated assistant tokens for on-policy KL anchors.",
    )
    parser.add_argument(
        "--kl-on-policy-temp",
        type=float,
        help="Sampling temperature for on-policy KL anchor generation.",
    )
    parser.add_argument(
        "--kl-on-policy-top-p",
        type=float,
        help="Top-p for on-policy KL anchor generation.",
    )
    parser.add_argument(
        "--kl-on-policy-top-k",
        type=int,
        help="Top-k for on-policy KL anchor generation.",
    )
    parser.add_argument(
        "--kl-on-policy-repetition-penalty",
        type=float,
        help="Repetition penalty for on-policy KL anchor generation.",
    )
    parser.add_argument(
        "-c",
        "--config",
        type=str,
        help="A YAML configuration file with the training options",
    )
    parser.add_argument(
        "--grad-checkpoint",
        action="store_true",
        help="Use gradient checkpointing to reduce memory use.",
        default=None,
    )
    parser.add_argument(
        "--report-to",
        type=str,
        default=None,
        help="Services to report logs to ('wandb', 'swanlab', or 'wandb,swanlab').",
    )
    parser.add_argument(
        "--project-name",
        type=str,
        default=None,
        help="Project name for logging.",
    )
    parser.add_argument("--seed", type=int, help="The PRNG seed")
    return parser


def default_task_loss(model, batch, lengths):
    inputs = batch[:, :-1]
    targets = batch[:, 1:]
    logits = model(inputs)

    steps = mx.arange(1, targets.shape[1] + 1)
    mask = mx.logical_and(steps >= lengths[:, 0:1], steps <= lengths[:, 1:])

    ce = nn.losses.cross_entropy(logits, targets) * mask
    ntoks = mask.sum()
    ce = ce.astype(mx.float32).sum() / ntoks
    return ce, ntoks


def teacher_kl_loss(
    student_model,
    teacher_model,
    batch,
    lengths,
    *,
    eos_token_ids=None,
    exclude_last_token=False,
):
    inputs = batch[:, :-1]
    targets = batch[:, 1:]
    student_logits = student_model(inputs)
    teacher_logits = mx.stop_gradient(teacher_model(inputs).astype(student_logits.dtype))

    steps = mx.arange(1, student_logits.shape[1] + 1)
    mask = mx.logical_and(steps >= lengths[:, 0:1], steps <= lengths[:, 1:])

    if exclude_last_token:
        if eos_token_ids:
            eos_mask = mx.zeros(targets.shape, dtype=mx.bool_)
            for eos_token_id in eos_token_ids:
                eos_mask = mx.logical_or(eos_mask, targets == eos_token_id)
            eos_mask = mx.logical_and(eos_mask, mask)

            # Local anchor rows are re-tokenized with assistant-closing suffix
            # tokens after the saved completion. Do not match KL on the closing
            # EOS token or anything after it, since those tokens were not
            # sampled during generation.
            eos_or_after = mx.cumsum(eos_mask.astype(mx.int32), axis=1) > 0
            mask = mx.logical_and(mask, mx.logical_not(eos_or_after))
        else:
            upper = mx.maximum(lengths[:, 1:] - 1, lengths[:, 0:1] - 1)
            mask = mx.logical_and(steps >= lengths[:, 0:1], steps <= upper)

    losses = kl_div_loss(student_logits, teacher_logits)
    ntoks = mask.sum()
    masked_loss_sum = (losses.astype(mx.float32) * mask).sum()

    # Some Tulu prompts exceed kl_max_seq_length before the assistant response
    # begins. In that case there are zero supervised KL tokens after truncation,
    # so treat the batch as contributing zero KL gradient instead of producing NaN.
    safe_ntoks = mx.maximum(ntoks, 1)
    loss = masked_loss_sum / safe_ntoks
    return loss, ntoks


def normalize_token_ids(tokens):
    if hasattr(tokens, "tolist"):
        tokens = tokens.tolist()
    return list(tokens)


def encode_messages(tokenizer, messages, *, add_generation_prompt):
    return normalize_token_ids(
        tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=add_generation_prompt,
        )
    )


def extract_prompt_messages(example):
    messages = example.get("messages")
    if not isinstance(messages, list) or len(messages) < 2:
        return None
    last_message = messages[-1]
    if not isinstance(last_message, dict) or last_message.get("role") != "assistant":
        return None
    prompt_messages = deepcopy(messages[:-1])
    if not prompt_messages:
        return None
    return prompt_messages


def load_on_policy_prompt_pool(tokenizer, args):
    max_prompt_tokens = min(args.kl_on_policy_max_prompt_tokens, args.kl_max_seq_length - 1)
    if max_prompt_tokens <= 0:
        raise ValueError(
            "kl_max_seq_length must be at least 2 to leave room for on-policy assistant tokens."
        )
    prompt_pool = []

    if args.kl_anchor_data:
        anchor_dir = Path(args.kl_anchor_data)
        train_file = anchor_dir / "train.jsonl"
        if not train_file.exists():
            raise ValueError(f"KL anchor train split not found: {train_file}")
        with train_file.open("r", encoding="utf-8") as fid:
            for line in fid:
                example = json.loads(line)
                prompt_messages = extract_prompt_messages(example)
                if prompt_messages is None:
                    continue
                prompt_tokens = encode_messages(
                    tokenizer,
                    prompt_messages,
                    add_generation_prompt=True,
                )
                if len(prompt_tokens) >= max_prompt_tokens:
                    continue
                prompt_pool.append(
                    {
                        "messages": prompt_messages,
                        "prompt_length": len(prompt_tokens),
                    }
                )
        if not prompt_pool:
            raise ValueError(f"No eligible prompt prefixes found in {train_file}.")
        print(
            "KL regularization dataset: "
            f"on-policy prompts from local anchor {anchor_dir.resolve()}[train]"
        )
        return prompt_pool, {
            "kl_dataset_kind": "local_anchor_on_policy",
            "kl_anchor_data": str(anchor_dir.resolve()),
            "kl_train_split": "train_prompts_only",
            "kl_eval_holdout_split": None,
            "kl_mask_prompt_effective": True,
        }

    if args.kl_holdout_size <= 0:
        raise ValueError("kl_holdout_size must be positive.")

    train_split = f"train[:-{args.kl_holdout_size}]"
    holdout_split = f"train[-{args.kl_holdout_size}:]"
    dataset = hf_load_dataset(args.kl_data_path, split=train_split)
    for example in dataset:
        prompt_messages = extract_prompt_messages(example)
        if prompt_messages is None:
            continue
        prompt_tokens = encode_messages(
            tokenizer,
            prompt_messages,
            add_generation_prompt=True,
        )
        if len(prompt_tokens) >= max_prompt_tokens:
            continue
        prompt_pool.append(
            {
                "messages": prompt_messages,
                "prompt_length": len(prompt_tokens),
            }
        )

    if not prompt_pool:
        raise ValueError(
            f"No eligible prompt prefixes found in {args.kl_data_path}[{train_split}]."
        )

    print(
        "KL regularization dataset: "
        f"on-policy prompts from {args.kl_data_path}[{train_split}] "
        f"(reserved holdout for eval: {args.kl_data_path}[{holdout_split}])"
    )
    return prompt_pool, {
        "kl_dataset_kind": "hf_tulu_on_policy",
        "kl_data_path": args.kl_data_path,
        "kl_train_split": f"{train_split}_prompts_only",
        "kl_eval_holdout_split": holdout_split,
        "kl_mask_prompt_effective": True,
    }


def iterate_prompt_batches(prompt_pool, batch_size, seed):
    if len(prompt_pool) < batch_size:
        raise ValueError(
            f"On-policy prompt pool has only {len(prompt_pool)} prompts, "
            f"which is smaller than kl_batch_size={batch_size}."
        )

    rng = np.random.default_rng(seed)
    indices = np.arange(len(prompt_pool))
    while True:
        shuffled = rng.permutation(indices)
        for start in range(0, len(shuffled) - batch_size + 1, batch_size):
            batch_indices = shuffled[start : start + batch_size]
            yield [prompt_pool[i] for i in batch_indices]


def build_token_batch(token_sequences, offsets, max_seq_length):
    if not token_sequences:
        raise ValueError("token_sequences must be non-empty.")

    lengths = [len(tokens) for tokens in token_sequences]
    if max(lengths) > max_seq_length:
        print(
            f"[WARNING] Some on-policy KL sequences are longer than {max_seq_length} tokens. "
            f"The longest sentence {max(lengths)} will be truncated to {max_seq_length}. "
            "Consider reducing kl_on_policy_max_response_tokens or pre-splitting prompts."
        )

    pad_to = 32
    max_length_in_batch = 1 + pad_to * ((max(lengths) + pad_to - 1) // pad_to)
    max_length_in_batch = min(max_length_in_batch, max_seq_length)
    batch_arr = np.zeros((len(token_sequences), max_length_in_batch), np.int32)
    packed_lengths = []

    for row, (tokens, offset) in enumerate(zip(token_sequences, offsets)):
        truncated_length = min(len(tokens), max_seq_length)
        batch_arr[row, :truncated_length] = tokens[:truncated_length]
        packed_lengths.append((offset, truncated_length))

    return mx.array(batch_arr), mx.array(packed_lengths)


def build_on_policy_kl_batch(model, tokenizer, prompt_batch, args, sampler, logits_processors):
    prompt_tokens = [
        encode_messages(tokenizer, item["messages"], add_generation_prompt=True)
        for item in prompt_batch
    ]

    model.eval()
    generations = batch_generate(
        model,
        tokenizer,
        prompt_tokens,
        max_tokens=args.kl_on_policy_max_response_tokens,
        sampler=sampler,
        logits_processors=logits_processors,
        verbose=False,
    )
    responses = generations.texts

    token_sequences = []
    offsets = []
    for item, response_text in zip(prompt_batch, responses):
        messages = deepcopy(item["messages"])
        messages.append({"role": "assistant", "content": response_text})
        token_sequences.append(
            encode_messages(tokenizer, messages, add_generation_prompt=False)
        )
        offsets.append(item["prompt_length"])

    mx.clear_cache()
    return build_token_batch(token_sequences, offsets, args.kl_max_seq_length)


def load_kl_dataset(tokenizer, args):
    if args.kl_anchor_data:
        anchor_dir = Path(args.kl_anchor_data)
        train_file = anchor_dir / "train.jsonl"
        metadata_path = anchor_dir / "metadata.json"
        if not anchor_dir.exists():
            raise ValueError(f"KL anchor data directory not found: {anchor_dir}")
        if not anchor_dir.is_dir():
            raise ValueError(f"KL anchor data path must be a directory: {anchor_dir}")
        if not train_file.exists():
            raise ValueError(f"KL anchor train split not found: {train_file}")

        metadata = None
        if metadata_path.exists():
            with open(metadata_path, "r") as fid:
                metadata = json.load(fid)

        dataset_args = types.SimpleNamespace(mask_prompt=True)
        kl_train_set, _, _ = load_local_dataset(anchor_dir, tokenizer, dataset_args)
        if len(kl_train_set) == 0:
            raise ValueError(f"KL anchor training set is empty: {train_file}")

        metadata_info = {
            "kl_dataset_kind": "local_anchor",
            "kl_anchor_data": str(anchor_dir.resolve()),
            "kl_train_split": "train",
            "kl_eval_holdout_split": None,
            "kl_mask_prompt_effective": True,
        }
        print(
            "KL regularization dataset: "
            f"local anchor {metadata_info['kl_anchor_data']}[train] "
            "(assistant-only masking enabled)"
        )
        if metadata is not None:
            source_split = metadata.get("source_split")
            holdout_info = (
                metadata.get("source_holdout_split")
                or metadata.get("reserved_holdout_split")
                or metadata.get("holdout_split")
                or metadata.get("holdout")
                or metadata.get("source_holdout")
            )
            metadata_info["kl_anchor_metadata"] = metadata
            metadata_info["kl_anchor_source_split"] = source_split
            metadata_info["kl_anchor_holdout"] = holdout_info
            metadata_info["kl_eval_holdout_split"] = holdout_info
            print(f"KL anchor metadata loaded from {metadata_path.resolve()}")
            if source_split is not None:
                print(f"KL anchor source split: {source_split}")
            if holdout_info is not None:
                print(f"KL anchor holdout info: {holdout_info}")
            max_total_tokens = metadata.get("max_total_tokens") or metadata.get(
                "max_total_tokens_observed"
            )
            if max_total_tokens is not None:
                print(f"KL anchor metadata max_total_tokens: {max_total_tokens}")
                if args.kl_max_seq_length < max_total_tokens:
                    rounded = int(math.ceil(max_total_tokens / 32.0) * 32)
                    print(
                        "KL anchor metadata exceeds configured kl_max_seq_length; "
                        f"bumping from {args.kl_max_seq_length} to {rounded}."
                    )
                    args.kl_max_seq_length = rounded
        else:
            print(f"KL anchor metadata not found at {metadata_path.resolve()}")

        return kl_train_set, metadata_info

    if args.kl_holdout_size <= 0:
        raise ValueError("kl_holdout_size must be positive.")

    train_split = f"train[:-{args.kl_holdout_size}]"
    holdout_split = f"train[-{args.kl_holdout_size}:]"
    dataset_args = types.SimpleNamespace(
        hf_dataset={
            "path": args.kl_data_path,
            "train_split": train_split,
            "valid_split": holdout_split,
            "mask_prompt": args.kl_mask_prompt,
        },
        train=True,
        test=False,
        mask_prompt=args.kl_mask_prompt,
    )
    kl_train_set, _, _ = load_dataset(dataset_args, tokenizer)
    print(
        "KL regularization dataset: "
        f"{args.kl_data_path}[{train_split}] "
        f"(reserved holdout for eval: {args.kl_data_path}[{holdout_split}])"
    )
    return kl_train_set, {
        "kl_dataset_kind": "hf_tulu",
        "kl_data_path": args.kl_data_path,
        "kl_train_split": train_split,
        "kl_eval_holdout_split": holdout_split,
        "kl_mask_prompt_effective": args.kl_mask_prompt,
    }


def build_optimizer(args):
    lr = build_schedule(args.lr_schedule) if args.lr_schedule else args.learning_rate
    optimizer_name = args.optimizer.lower()
    optimizer_config = args.optimizer_config.get(optimizer_name, {})
    if optimizer_name == "adam":
        opt_class = optim.Adam
    elif optimizer_name == "adamw":
        opt_class = optim.AdamW
    elif optimizer_name == "muon":
        opt_class = optim.Muon
    elif optimizer_name == "sgd":
        opt_class = optim.SGD
    elif optimizer_name == "adafactor":
        opt_class = optim.Adafactor
    else:
        raise ValueError(f"Unsupported optimizer: {optimizer_name}")
    return opt_class(learning_rate=lr, **optimizer_config)


def train_model(
    args,
    model: nn.Module,
    teacher_model: nn.Module,
    tokenizer,
    train_set,
    valid_set,
    training_callback: TrainingCallback = None,
):
    if args.grad_accumulation_steps != 1:
        raise ValueError("train_lora_kl.py currently requires grad_accumulation_steps=1.")
    if not 0.0 <= args.task_grad_mix <= 1.0:
        raise ValueError("task_grad_mix must be between 0.0 and 1.0.")

    mx.random.seed(args.seed)
    model.freeze()
    if args.num_layers > len(model.layers):
        raise ValueError(
            f"Requested to train {args.num_layers} layers "
            f"but the model only has {len(model.layers)} layers."
        )

    if args.fine_tune_type == "full":
        for layer in model.layers[-max(args.num_layers, 0) :]:
            layer.unfreeze()
        args.lora_parameters = None
    elif args.fine_tune_type in ["lora", "dora"]:
        linear_to_lora_layers(
            model,
            args.num_layers,
            args.lora_parameters,
            use_dora=(args.fine_tune_type == "dora"),
        )
    else:
        raise ValueError(f"Received unknown fine-tune-type {args.fine_tune_type}")

    if args.resume_adapter_file is not None:
        print(f"Loading fine-tuned weights from {args.resume_adapter_file}")
        model.load_weights(args.resume_adapter_file, strict=False)

    teacher_model.eval()
    print_trainable_parameters(model)

    if args.kl_on_policy:
        kl_prompt_pool, kl_info = load_on_policy_prompt_pool(tokenizer, args)
    else:
        kl_train_set, kl_info = load_kl_dataset(tokenizer, args)
    print(
        "Sequence lengths: "
        f"supervised={args.max_seq_length}, "
        f"kl={args.kl_max_seq_length}"
    )
    print(
        "Gradient mix: "
        f"task={args.task_grad_mix:.3f}, "
        f"kl={1.0 - args.task_grad_mix:.3f}"
    )
    if args.kl_on_policy:
        print(
            "KL generation: "
            f"on-policy temp={args.kl_on_policy_temp}, "
            f"top_p={args.kl_on_policy_top_p}, "
            f"top_k={args.kl_on_policy_top_k}, "
            f"repeat_penalty={args.kl_on_policy_repetition_penalty}, "
            f"max_prompt_tokens={args.kl_on_policy_max_prompt_tokens}, "
            f"max_response_tokens={args.kl_on_policy_max_response_tokens}"
        )

    adapter_path = Path(args.adapter_path)
    adapter_path.mkdir(parents=True, exist_ok=True)
    adapter_file = adapter_path / "adapters.safetensors"

    config_to_save = dict(vars(args))
    config_to_save["regularization_type"] = "teacher_kl"
    config_to_save.update(kl_info)
    save_config(config_to_save, adapter_path / "adapter_config.json")

    training_args = TrainingArgs(
        batch_size=args.batch_size,
        iters=args.iters,
        val_batches=args.val_batches,
        steps_per_report=args.steps_per_report,
        steps_per_eval=args.steps_per_eval,
        steps_per_save=args.save_every,
        adapter_file=adapter_file,
        max_seq_length=args.max_seq_length,
        grad_checkpoint=args.grad_checkpoint,
        grad_accumulation_steps=1,
    )

    if mx.metal.is_available():
        max_rec_size = mx.device_info()["max_recommended_working_set_size"]
        mx.set_wired_limit(max_rec_size)

    if args.grad_checkpoint:
        grad_checkpoint(model.layers[0])

    optimizer = build_optimizer(args)
    world = mx.distributed.init()
    world_size = world.size()
    rank = world.rank()
    if world_size > 1:
        print(f"Node {rank} of {world_size}")

    task_loss_value_and_grad = nn.value_and_grad(model, default_task_loss)
    kl_loss_value_and_grad = nn.value_and_grad(
        model,
        lambda m, batch, lengths: teacher_kl_loss(
            m,
            teacher_model,
            batch,
            lengths,
            eos_token_ids=tokenizer.eos_token_ids,
            exclude_last_token=args.kl_exclude_last_token,
        ),
    )

    task_dataset = CacheDataset(train_set)
    if args.kl_on_policy:
        kl_prompt_iter = iter(
            iterate_prompt_batches(
                prompt_pool=kl_prompt_pool,
                batch_size=args.kl_batch_size,
                seed=args.seed + 1,
            )
        )
        kl_sampler = make_sampler(
            temp=args.kl_on_policy_temp,
            top_p=args.kl_on_policy_top_p,
            top_k=args.kl_on_policy_top_k,
        )
        kl_logits_processors = make_logits_processors(
            repetition_penalty=args.kl_on_policy_repetition_penalty,
        )
    else:
        kl_dataset = CacheDataset(kl_train_set)
    val_dataset = None
    if args.val_batches != 0 and len(valid_set) > 0:
        val_dataset = CacheDataset(valid_set)

    task_iter = iter(
        mlx_iterate_batches(
            dataset=task_dataset,
            batch_size=args.batch_size,
            max_seq_length=args.max_seq_length,
            loop=True,
            comm_group=world,
        )
    )
    if not args.kl_on_policy:
        kl_iter = iter(
            mlx_iterate_batches(
                dataset=kl_dataset,
                batch_size=args.kl_batch_size,
                max_seq_length=args.kl_max_seq_length,
                loop=True,
                seed=args.seed + 1,
                comm_group=world,
            )
        )

    model.train()
    task_losses = 0.0
    kl_losses = 0.0
    task_tokens = 0
    kl_tokens = 0
    steps = 0
    trained_tokens = 0
    train_time = 0.0
    skipped_kl_batches = 0

    for it in range(1, training_args.iters + 1):
        if val_dataset and (
            it == 1 or it % training_args.steps_per_eval == 0 or it == training_args.iters
        ):
            tic = time.perf_counter()
            val_loss = evaluate(
                model=model,
                dataset=val_dataset,
                batch_size=training_args.batch_size,
                num_batches=training_args.val_batches,
                max_seq_length=training_args.max_seq_length,
                iterate_batches=mlx_iterate_batches,
            )
            model.train()
            val_time = time.perf_counter() - tic
            if rank == 0:
                print(
                    f"Iter {it}: Val loss {val_loss:.3f}, Val took {val_time:.3f}s",
                    flush=True,
                )
            if training_callback is not None:
                training_callback.on_val_loss_report(
                    {
                        "iteration": it - 1,
                        "val_loss": val_loss,
                        "val_time": val_time,
                    }
                )

        task_batch = next(task_iter)
        if args.kl_on_policy:
            prompt_batch = next(kl_prompt_iter)
            kl_batch = build_on_policy_kl_batch(
                model,
                tokenizer,
                prompt_batch,
                args,
                kl_sampler,
                kl_logits_processors,
            )
            model.train()
        else:
            kl_batch = next(kl_iter)

        tic = time.perf_counter()
        (task_loss_value, task_ntoks), task_grad = task_loss_value_and_grad(model, *task_batch)
        (kl_loss_value, kl_ntoks), kl_grad = kl_loss_value_and_grad(model, *kl_batch)

        task_mix = args.task_grad_mix
        kl_mix = 1.0 - task_mix
        combined_grad = tree_map(
            lambda x, y: task_mix * x + kl_mix * y,
            task_grad,
            kl_grad,
        )
        combined_grad = average_gradients(combined_grad)
        optimizer.update(model, combined_grad)
        mx.eval(
            model.state,
            optimizer.state,
            task_loss_value,
            task_ntoks,
            kl_loss_value,
            kl_ntoks,
        )

        task_losses += mx.distributed.all_sum(task_loss_value, stream=mx.cpu).item()
        kl_losses += mx.distributed.all_sum(kl_loss_value, stream=mx.cpu).item()
        task_ntoks = mx.distributed.all_sum(task_ntoks, stream=mx.cpu).item()
        kl_ntoks = mx.distributed.all_sum(kl_ntoks, stream=mx.cpu).item()
        if kl_ntoks == 0:
            skipped_kl_batches += 1
        task_tokens += task_ntoks
        kl_tokens += kl_ntoks
        steps += 1
        train_time += time.perf_counter() - tic

        if it % training_args.steps_per_report == 0 or it == training_args.iters:
            task_loss_mean = task_losses / steps
            kl_loss_mean = kl_losses / steps
            learning_rate = optimizer.learning_rate.item()
            total_tokens_interval = task_tokens + kl_tokens
            it_sec = steps / train_time
            tokens_sec = float(total_tokens_interval) / train_time if train_time > 0 else 0.0
            trained_tokens += total_tokens_interval
            peak_mem = mx.get_peak_memory() / 1e9
            if rank == 0:
                print(
                    f"Iter {it}: Task loss {task_loss_mean:.3f}, "
                    f"KL loss {kl_loss_mean:.3f}, "
                    f"Learning Rate {learning_rate:.3e}, "
                    f"It/sec {it_sec:.3f}, "
                    f"Tokens/sec {tokens_sec:.3f}, "
                    f"Skipped KL Batches {skipped_kl_batches}, "
                    f"Trained Tokens {trained_tokens}, "
                    f"Peak mem {peak_mem:.3f} GB",
                    flush=True,
                )
            if training_callback is not None:
                training_callback.on_train_loss_report(
                    {
                        "iteration": it,
                        "train_loss": task_loss_mean,
                        "kl_loss": kl_loss_mean,
                        "learning_rate": learning_rate,
                        "iterations_per_second": it_sec,
                        "tokens_per_second": tokens_sec,
                        "skipped_kl_batches": skipped_kl_batches,
                        "trained_tokens": trained_tokens,
                        "peak_memory": peak_mem,
                    }
                )
            task_losses = 0.0
            kl_losses = 0.0
            task_tokens = 0
            kl_tokens = 0
            steps = 0
            train_time = 0.0
            skipped_kl_batches = 0

        if it % training_args.steps_per_save == 0 and rank == 0:
            adapter_weights = dict(tree_flatten(model.trainable_parameters()))
            mx.save_safetensors(str(training_args.adapter_file), adapter_weights)
            checkpoint = (
                Path(training_args.adapter_file).parent / f"{it:07d}_adapters.safetensors"
            )
            mx.save_safetensors(str(checkpoint), adapter_weights)
            print(
                f"Iter {it}: Saved adapter weights to "
                f"{training_args.adapter_file} and {checkpoint}.",
                flush=True,
            )

    if rank == 0:
        adapter_weights = dict(tree_flatten(model.trainable_parameters()))
        mx.save_safetensors(str(training_args.adapter_file), adapter_weights)
        print(f"Saved final weights to {training_args.adapter_file}.", flush=True)


def evaluate_model(args, model: nn.Module, test_set):
    test_loss = evaluate(
        model=model,
        dataset=CacheDataset(test_set),
        batch_size=args.batch_size,
        num_batches=args.test_batches,
        max_seq_length=args.max_seq_length,
    )
    test_ppl = math.exp(test_loss)
    print(f"Test loss {test_loss:.3f}, Test ppl {test_ppl:.3f}.")


def run(args, training_callback: TrainingCallback = None):
    np.random.seed(args.seed)
    mx.random.seed(args.seed)

    if args.kl_batch_size is None:
        args.kl_batch_size = args.batch_size
    if args.teacher_model is None:
        args.teacher_model = args.model

    training_callback = get_reporting_callbacks(
        args.report_to,
        project_name=args.project_name,
        log_dir=args.adapter_path,
        config=vars(args),
    )

    print("Loading student model")
    model, tokenizer = load(args.model, tokenizer_config={"trust_remote_code": True})

    print("Loading supervised datasets")
    train_set, valid_set, test_set = load_dataset(args, tokenizer)

    if args.test and not args.train:
        if args.adapter_path != "":
            load_adapters(model, args.adapter_path)
    elif args.train:
        print("Loading teacher model")
        teacher_model, _ = load(
            args.teacher_model,
            tokenizer_config={"trust_remote_code": True},
        )
        print("Training")
        train_model(args, model, teacher_model, tokenizer, train_set, valid_set, training_callback)
    else:
        raise ValueError("Must provide at least one of --train or --test")

    if args.test:
        print("Testing")
        evaluate_model(args, model, test_set)


def main():
    os.environ["TOKENIZERS_PARALLELISM"] = "true"
    parser = build_parser()
    args = parser.parse_args()
    config = args.config
    args = vars(args)
    if config:
        print("Loading configuration file", config)
        with open(config, "r") as file:
            config = yaml.load(file, yaml_loader)
        for k, v in config.items():
            if args.get(k, None) is None:
                args[k] = v

    for k, v in CONFIG_DEFAULTS.items():
        if args.get(k, None) is None:
            args[k] = v
    run(types.SimpleNamespace(**args))


from mlx_lm.tuner.trainer import iterate_batches as mlx_iterate_batches


if __name__ == "__main__":
    main()
