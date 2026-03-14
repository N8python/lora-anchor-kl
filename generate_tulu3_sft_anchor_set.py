#!/usr/bin/env python3
import argparse
import json
import random
from copy import deepcopy
from pathlib import Path
from typing import Any, Iterable

import mlx.core as mx
from datasets import load_dataset, load_dataset_builder
from mlx_lm import batch_generate
from mlx_lm.sample_utils import make_logits_processors, make_sampler
from mlx_lm.utils import load


DEFAULT_DATASET = "allenai/tulu-3-sft-mixture"
DEFAULT_SOURCE_SPLIT = "train"
DEFAULT_HOLDOUT_SIZE = 1024
DEFAULT_NUM_SAMPLES = 1000
DEFAULT_MAX_PROMPT_TOKENS = 1024
DEFAULT_MAX_RESPONSE_TOKENS = 512
DEFAULT_TEMP = 0.7
DEFAULT_TOP_P = 0.95
DEFAULT_TOP_K = 20
DEFAULT_REPETITION_PENALTY = 1.1
DEFAULT_BATCH_SIZE = 32
DEFAULT_SEED = 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate a local anchor dataset from random prompt prefixes in "
            "allenai/tulu-3-sft-mixture using mlx_lm batch generation."
        )
    )
    parser.add_argument(
        "--model",
        required=True,
        help="Local model path or Hugging Face repo to use for generation.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("tulu3-sft-anchor-set"),
        help="Directory to create with train.jsonl and metadata.json.",
    )
    parser.add_argument(
        "--dataset",
        default=DEFAULT_DATASET,
        help="Hugging Face dataset ID to sample from.",
    )
    parser.add_argument(
        "--source-split",
        default=DEFAULT_SOURCE_SPLIT,
        help="Dataset split to sample from.",
    )
    parser.add_argument(
        "--holdout-size",
        type=int,
        default=DEFAULT_HOLDOUT_SIZE,
        help="Reserve the last N examples from the source split as holdout.",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=DEFAULT_NUM_SAMPLES,
        help="Number of prompt prefixes to keep after filtering.",
    )
    parser.add_argument(
        "--max-prompt-tokens",
        type=int,
        default=DEFAULT_MAX_PROMPT_TOKENS,
        help="Keep only prompt-prefix chat templates with fewer than this many tokens.",
    )
    parser.add_argument(
        "--max-response-tokens",
        type=int,
        default=DEFAULT_MAX_RESPONSE_TOKENS,
        help="Maximum generated assistant tokens per example.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help="Number of prompts per batch_generate call.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Random seed used for dataset shuffle and MLX sampling.",
    )
    return parser.parse_args()


def ensure_new_output_dir(output_dir: Path) -> None:
    if output_dir.exists():
        raise FileExistsError(
            f"Refusing to write into existing path: {output_dir}. "
            "Pass a new output directory."
        )
    output_dir.mkdir(parents=True, exist_ok=False)


def normalize_token_ids(tokens: Any, tokenizer) -> list[int]:
    if isinstance(tokens, str):
        return tokenizer.encode(tokens)
    if hasattr(tokens, "tolist"):
        tokens = tokens.tolist()
    return list(tokens)


def encode_messages(
    tokenizer,
    messages: list[dict[str, Any]],
    *,
    add_generation_prompt: bool,
) -> list[int]:
    tokens = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=add_generation_prompt,
    )
    return normalize_token_ids(tokens, tokenizer)


def iter_chunks(items: list[Any], size: int) -> Iterable[list[Any]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def extract_prompt_messages(example: dict[str, Any]) -> list[dict[str, Any]] | None:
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


def sample_prompt_prefixes(
    dataset_name: str,
    source_split: str,
    holdout_size: int,
    num_samples: int,
    tokenizer,
    max_prompt_tokens: int,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    builder = load_dataset_builder(dataset_name)
    split_info = builder.info.splits[source_split]
    total_examples = split_info.num_examples
    if total_examples is None:
        raise ValueError(f"Could not determine row count for split {source_split!r}.")
    if holdout_size <= 0 or holdout_size >= total_examples:
        raise ValueError(
            f"holdout_size must be in [1, {total_examples - 1}], got {holdout_size}."
        )

    subset_spec = f"{source_split}[:-{holdout_size}]"
    dataset = load_dataset(dataset_name, split=subset_spec)
    shuffled = dataset.shuffle(seed=seed)

    kept: list[dict[str, Any]] = []
    scanned = 0
    skipped_non_assistant = 0
    skipped_long_prompt = 0
    max_prompt_tokens_observed = 0

    for example in shuffled:
        scanned += 1
        prompt_messages = extract_prompt_messages(example)
        if prompt_messages is None:
            skipped_non_assistant += 1
            continue

        prompt_tokens = encode_messages(
            tokenizer,
            prompt_messages,
            add_generation_prompt=True,
        )
        prompt_len = len(prompt_tokens)
        if prompt_len >= max_prompt_tokens:
            skipped_long_prompt += 1
            continue

        max_prompt_tokens_observed = max(max_prompt_tokens_observed, prompt_len)
        kept.append(
            {
                "messages": prompt_messages,
                "prompt_tokens": prompt_tokens,
                "prompt_length": prompt_len,
            }
        )
        if len(kept) == num_samples:
            break

    if len(kept) < num_samples:
        raise RuntimeError(
            f"Only found {len(kept)} eligible prompts after scanning {scanned} rows; "
            f"needed {num_samples}."
        )

    metadata = {
        "dataset": dataset_name,
        "source_split": source_split,
        "source_split_total_examples": total_examples,
        "sampled_split": subset_spec,
        "sampled_split_examples": total_examples - holdout_size,
        "reserved_holdout_split": f"{source_split}[-{holdout_size}:]",
        "reserved_holdout_examples": holdout_size,
        "rows_scanned_before_collecting_samples": scanned,
        "rows_skipped_non_assistant_or_malformed": skipped_non_assistant,
        "rows_skipped_prompt_too_long": skipped_long_prompt,
        "max_prompt_tokens_observed": max_prompt_tokens_observed,
    }
    return kept, metadata


def main() -> None:
    args = parse_args()
    ensure_new_output_dir(args.output_dir)

    random.seed(args.seed)
    mx.random.seed(args.seed)

    model, tokenizer = load(args.model)
    sampler = make_sampler(
        temp=DEFAULT_TEMP,
        top_p=DEFAULT_TOP_P,
        top_k=DEFAULT_TOP_K,
    )
    logits_processors = make_logits_processors(
        repetition_penalty=DEFAULT_REPETITION_PENALTY,
    )

    prompts, dataset_metadata = sample_prompt_prefixes(
        dataset_name=args.dataset,
        source_split=args.source_split,
        holdout_size=args.holdout_size,
        num_samples=args.num_samples,
        tokenizer=tokenizer,
        max_prompt_tokens=args.max_prompt_tokens,
        seed=args.seed,
    )
    print(
        "Collected "
        f"{len(prompts)} eligible prompt prefixes from "
        f"{dataset_metadata['sampled_split']} "
        f"(reserved holdout: {dataset_metadata['reserved_holdout_split']}).",
        flush=True,
    )

    train_path = args.output_dir / "train.jsonl"
    max_prompt_tokens_observed = 0
    max_total_tokens_observed = 0
    max_assistant_tokens_observed = 0
    max_response_text_tokens_observed = 0
    processed = 0

    with train_path.open("w", encoding="utf-8") as handle:
        for batch in iter_chunks(prompts, args.batch_size):
            batch_prompt_tokens = [item["prompt_tokens"] for item in batch]
            batch_result = batch_generate(
                model,
                tokenizer,
                batch_prompt_tokens,
                max_tokens=args.max_response_tokens,
                sampler=sampler,
                logits_processors=logits_processors,
                verbose=False,
            )

            for item, response_text in zip(batch, batch_result.texts):
                messages = deepcopy(item["messages"])
                messages.append({"role": "assistant", "content": response_text})

                total_tokens = encode_messages(
                    tokenizer,
                    messages,
                    add_generation_prompt=False,
                )
                total_token_count = len(total_tokens)
                assistant_token_count = total_token_count - item["prompt_length"]
                response_text_token_count = len(tokenizer.encode(response_text))
                max_prompt_tokens_observed = max(
                    max_prompt_tokens_observed,
                    item["prompt_length"],
                )
                max_total_tokens_observed = max(
                    max_total_tokens_observed,
                    total_token_count,
                )
                max_assistant_tokens_observed = max(
                    max_assistant_tokens_observed,
                    assistant_token_count,
                )
                max_response_text_tokens_observed = max(
                    max_response_text_tokens_observed,
                    response_text_token_count,
                )

                record = {"messages": messages}
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                processed += 1

            mx.clear_cache()
            print(
                f"Generated {processed}/{args.num_samples} anchor completions...",
                flush=True,
            )

    metadata = {
        "model": args.model,
        "dataset": dataset_metadata["dataset"],
        "source_split": dataset_metadata["source_split"],
        "source_split_total_examples": dataset_metadata["source_split_total_examples"],
        "sampled_split": dataset_metadata["sampled_split"],
        "sampled_split_examples": dataset_metadata["sampled_split_examples"],
        "source_holdout_split": dataset_metadata["reserved_holdout_split"],
        "source_holdout_examples": dataset_metadata["reserved_holdout_examples"],
        "reserved_holdout_split": dataset_metadata["reserved_holdout_split"],
        "reserved_holdout_examples": dataset_metadata["reserved_holdout_examples"],
        "num_samples": args.num_samples,
        "seed": args.seed,
        "sampling_params": {
            "temperature": DEFAULT_TEMP,
            "top_p": DEFAULT_TOP_P,
            "top_k": DEFAULT_TOP_K,
            "repeat_penalty": DEFAULT_REPETITION_PENALTY,
            "repetition_penalty": DEFAULT_REPETITION_PENALTY,
        },
        "prompt_cap_tokens": args.max_prompt_tokens,
        "response_cap_tokens": args.max_response_tokens,
        "rows_scanned_before_collecting_samples": dataset_metadata[
            "rows_scanned_before_collecting_samples"
        ],
        "rows_skipped_non_assistant_or_malformed": dataset_metadata[
            "rows_skipped_non_assistant_or_malformed"
        ],
        "rows_skipped_prompt_too_long": dataset_metadata[
            "rows_skipped_prompt_too_long"
        ],
        "max_prompt_tokens": max_prompt_tokens_observed,
        "max_prompt_tokens_observed": max_prompt_tokens_observed,
        "max_assistant_tokens": max_assistant_tokens_observed,
        "max_assistant_tokens_observed": max_assistant_tokens_observed,
        "max_response_text_tokens_observed": max_response_text_tokens_observed,
        "max_total_tokens": max_total_tokens_observed,
        "max_total_tokens_observed": max_total_tokens_observed,
        "output_format": {
            "path": "train.jsonl",
            "record_schema": {
                "messages": "prompt-prefix messages plus generated assistant response"
            },
            "intended_consumer": "ChatDataset(mask_prompt=True)",
        },
    }

    metadata_path = args.output_dir / "metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote anchor dataset to {args.output_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
