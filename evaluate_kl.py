import argparse
import os
import time
import types
from pathlib import Path

import mlx.core as mx
import numpy as np
from tqdm import tqdm

from adapter_loading import load_model_with_adapter_support
from mlx_lm.tuner.datasets import load_dataset
from mlx_lm.tuner.losses import kl_div_loss
from mlx_lm.tuner.trainer import CacheDataset, iterate_batches


def build_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Compute token-level KL divergence between a base model and the same "
            "model loaded with adapters."
        )
    )
    parser.add_argument(
        "--model",
        type=str,
        default="Qwen2.5-0.5B-Instruct",
        help="Path to a local MLX model directory or Hugging Face model ID.",
    )
    parser.add_argument(
        "--adapter-path",
        type=str,
        default=None,
        help=(
            "Path to adapters for the adapted model. Supports mlx-lm LoRA/DoRA/full "
            "checkpoints and G-Freeze checkpoints. If omitted, the script compares "
            "the base model to itself, which is useful as a smoke test."
        ),
    )
    parser.add_argument(
        "--data-path",
        type=str,
        default="allenai/tulu-3-sft-mixture",
        help="Local dataset directory or Hugging Face dataset ID.",
    )
    parser.add_argument(
        "--test-split",
        type=str,
        default="train[-1024:]",
        help=(
            "Split expression used when --data-path is a Hugging Face dataset. "
            "The default uses a held-out slice because allenai/tulu-3-sft-mixture "
            "currently exposes only a train split."
        ),
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Batch size for evaluation. Keep this small because both models' logits are materialized.",
    )
    parser.add_argument(
        "--max-seq-length",
        type=int,
        default=1025,
        help="Maximum tokenized sequence length before truncation.",
    )
    parser.add_argument(
        "--max-batches",
        type=int,
        default=-1,
        help="Maximum number of batches to evaluate. Use -1 for all batches.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=123,
        help="Random seed used by the dataset iterator.",
    )
    parser.add_argument(
        "--direction",
        choices=("base_to_adapter", "adapter_to_base", "both"),
        default="base_to_adapter",
        help=(
            "KL direction. base_to_adapter computes KL(base || adapted), "
            "adapter_to_base computes KL(adapted || base)."
        ),
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Trust remote code when loading tokenizer/model assets from Hugging Face.",
    )
    parser.add_argument(
        "--no-mask-prompt",
        action="store_true",
        help="Include prompt tokens in the KL instead of evaluating only assistant tokens.",
    )
    parser.add_argument(
        "--eager",
        action="store_true",
        help="Disable lazy model loading.",
    )
    return parser


def load_eval_dataset(tokenizer, args):
    data_path = Path(args.data_path)
    mask_prompt = not args.no_mask_prompt

    if data_path.exists():
        dataset_args = types.SimpleNamespace(
            data=str(data_path),
            train=False,
            test=True,
            mask_prompt=mask_prompt,
        )
        _, _, test_set = load_dataset(dataset_args, tokenizer)
        split_name = f"{data_path}/test.jsonl"
    else:
        dataset_args = types.SimpleNamespace(
            hf_dataset={
                "path": args.data_path,
                "test_split": args.test_split,
                "mask_prompt": mask_prompt,
            },
            train=False,
            test=True,
        )
        _, _, test_set = load_dataset(dataset_args, tokenizer)
        split_name = f"{args.data_path}[{args.test_split}]"

    return CacheDataset(test_set), split_name


def masked_token_stats(losses, lengths):
    steps = mx.arange(1, losses.shape[1] + 1)
    mask = mx.logical_and(steps >= lengths[:, 0:1], steps <= lengths[:, 1:])

    losses = losses.astype(mx.float32)
    masked_sum = (losses * mask).sum()
    masked_sumsq = ((losses * losses) * mask).sum()
    ntoks = mask.sum()
    mx.eval(masked_sum, masked_sumsq, ntoks)
    return masked_sum.item(), masked_sumsq.item(), int(ntoks.item())


def compute_directional_kl(base_model, adapted_model, dataset, args):
    totals = {}
    total_batches = 0

    total_available_batches = len(dataset) // args.batch_size
    if args.max_batches > 0:
        total_available_batches = min(total_available_batches, args.max_batches)

    iterator = iterate_batches(
        dataset=dataset,
        batch_size=args.batch_size,
        max_seq_length=args.max_seq_length,
        seed=args.seed,
    )

    start_time = time.time()
    with tqdm(total=total_available_batches, desc="Evaluating KL") as pbar:
        for batch_index, (batch, lengths) in enumerate(iterator):
            if args.max_batches > 0 and batch_index >= args.max_batches:
                break

            inputs = batch[:, :-1]
            base_logits = base_model(inputs)
            if adapted_model is base_model:
                adapted_logits = base_logits
            else:
                adapted_logits = adapted_model(inputs)

            if args.direction == "base_to_adapter":
                losses = {"kl_base_to_adapter": kl_div_loss(adapted_logits, base_logits)}
            elif args.direction == "adapter_to_base":
                losses = {"kl_adapter_to_base": kl_div_loss(base_logits, adapted_logits)}
            else:
                losses = {
                    "kl_base_to_adapter": kl_div_loss(adapted_logits, base_logits),
                    "kl_adapter_to_base": kl_div_loss(base_logits, adapted_logits),
                }

            batch_stats = {}
            for name, batch_losses in losses.items():
                batch_stats[name] = masked_token_stats(batch_losses, lengths)

            total_batches += 1
            for name, (loss_sum, loss_sumsq, ntoks) in batch_stats.items():
                if name not in totals:
                    totals[name] = {"sum": 0.0, "sumsq": 0.0, "tokens": 0}
                totals[name]["sum"] += loss_sum
                totals[name]["sumsq"] += loss_sumsq
                totals[name]["tokens"] += ntoks

            pbar.update(1)

    elapsed = time.time() - start_time
    return totals, total_batches, elapsed


def summarize_metric(stats):
    total_tokens = stats["tokens"]
    if total_tokens == 0:
        raise ValueError("No evaluation tokens were selected. Check prompt masking and sequence length.")
    mean = stats["sum"] / total_tokens
    if total_tokens > 1:
        variance = max(
            0.0,
            (stats["sumsq"] - (stats["sum"] ** 2) / total_tokens) / (total_tokens - 1),
        )
        standard_error = (variance / total_tokens) ** 0.5
    else:
        standard_error = 0.0
    return mean, standard_error


def main():
    os.environ["TOKENIZERS_PARALLELISM"] = "true"
    args = build_parser().parse_args()

    np.random.seed(args.seed)
    mx.random.seed(args.seed)

    if mx.metal.is_available():
        max_rec_size = mx.device_info()["max_recommended_working_set_size"]
        mx.set_wired_limit(max_rec_size)

    tokenizer_config = {"trust_remote_code": True} if args.trust_remote_code else None
    lazy = not args.eager

    print(f"Loading base model from {args.model}...")
    base_model, tokenizer, _ = load_model_with_adapter_support(
        args.model,
        tokenizer_config=tokenizer_config,
        lazy=lazy,
    )
    base_model.eval()

    if args.adapter_path:
        print(f"Loading adapted model from {args.model} with adapters at {args.adapter_path}...")
        adapted_model, _, adapter_type = load_model_with_adapter_support(
            args.model,
            tokenizer_config=tokenizer_config,
            lazy=lazy,
            adapter_path=args.adapter_path,
        )
        adapted_model.eval()
        print(f"Detected adapter type: {adapter_type or 'mlx_lm'}")
    else:
        print("No adapter path provided; adapted model will alias the base model.")
        adapted_model = base_model

    print("Loading evaluation dataset...")
    dataset, split_name = load_eval_dataset(tokenizer, args)
    total_examples = len(dataset)
    total_batches = total_examples // args.batch_size
    if args.max_batches > 0:
        total_batches = min(total_batches, args.max_batches)

    if total_batches == 0:
        raise ValueError(
            f"Dataset has {total_examples} samples, which is smaller than batch_size={args.batch_size}."
        )

    print(f"Evaluating on {split_name}")
    print(f"Examples available: {total_examples}")
    print(f"Batches to evaluate: {total_batches}")
    print(f"Prompt masking: {not args.no_mask_prompt}")

    totals, evaluated_batches, elapsed = compute_directional_kl(
        base_model=base_model,
        adapted_model=adapted_model,
        dataset=dataset,
        args=args,
    )

    print("\n" + "=" * 60)
    print("KL EVALUATION RESULTS")
    print("=" * 60)
    print(f"Model: {args.model}")
    print(f"Adapter path: {args.adapter_path or '<none>'}")
    print(f"Dataset: {split_name}")
    print(f"Evaluated batches: {evaluated_batches}")
    print(f"Peak memory: {mx.get_peak_memory() / 1e9:.2f} GB")
    print(f"Elapsed time: {elapsed:.2f} seconds")
    if totals:
        first_metric = next(iter(totals.values()))
        if elapsed > 0:
            print(f"Tokens per second: {first_metric['tokens'] / elapsed:.0f}")

    for name, stats in totals.items():
        mean, se = summarize_metric(stats)
        print(f"{name}: {mean:.6f} +/- {se:.6f} over {stats['tokens']} tokens")


if __name__ == "__main__":
    main()
