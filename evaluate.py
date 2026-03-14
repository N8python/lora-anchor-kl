import argparse
import json
import os
import random
from collections import Counter

import mlx.core as mx
from tqdm import tqdm

from adapter_loading import load_model_with_adapter_support
from mlx_lm.generate import BatchGenerator
from mlx_lm.sample_utils import make_sampler


def build_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate JSON extraction quality on test_messages.jsonl using either "
            "mlx-lm adapters or G-Freeze checkpoints."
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
        default="adapters-long",
        help=(
            "Path to adapters/checkpoint directory. Supports mlx-lm LoRA/DoRA/full "
            "checkpoints and G-Freeze checkpoints. Use an empty string to evaluate the base model."
        ),
    )
    parser.add_argument(
        "--test-file",
        type=str,
        default="test_messages.jsonl",
        help="Path to the JSONL evaluation file.",
    )
    parser.add_argument(
        "--train-file",
        type=str,
        default="train/train.jsonl",
        help="Path to the JSONL training file used for few-shot demonstrations.",
    )
    parser.add_argument(
        "--eval-set",
        type=int,
        default=1000,
        help="Number of evaluation samples to use.",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=512,
        help="Maximum generated tokens per sample.",
    )
    parser.add_argument(
        "--completion-batch-size",
        type=int,
        default=32,
        help="Batch size for decode steps.",
    )
    parser.add_argument(
        "--prefill-batch-size",
        type=int,
        default=8,
        help="Batch size for prompt prefill.",
    )
    parser.add_argument(
        "--temp",
        type=float,
        default=0.8,
        help="Sampling temperature.",
    )
    parser.add_argument(
        "--min-p",
        type=float,
        default=0.05,
        help="Min-p sampling threshold.",
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Trust remote code when loading tokenizer/model assets from Hugging Face.",
    )
    parser.add_argument(
        "--shots",
        type=int,
        default=0,
        help="Number of in-context training examples to prepend before each test prompt.",
    )
    parser.add_argument(
        "--few-shot-seed",
        type=int,
        default=0,
        help="Seed for per-test few-shot sampling.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Seed for stochastic generation.",
    )
    return parser


def load_examples(path):
    examples = []
    with open(path, "r") as f:
        for line in f:
            data = json.loads(line)
            messages = data["messages"]
            examples.append(
                {
                    "user": messages[0]["content"],
                    "assistant_text": messages[1]["content"],
                    "assistant_json": json.loads(messages[1]["content"]),
                }
            )
    return examples


def build_prompt_messages(test_prompt, train_examples, shots, rng):
    messages = []
    if shots > 0:
        sampled = rng.sample(train_examples, shots)
        for example in sampled:
            messages.append({"role": "user", "content": example["user"]})
            messages.append({"role": "assistant", "content": example["assistant_text"]})
    messages.append({"role": "user", "content": test_prompt})
    return messages


def normalize_answer_item(item):
    if not isinstance(item, dict):
        return None
    if "label" not in item or "text" not in item:
        return None
    label = str(item["label"]).strip().lower()
    text = str(item["text"]).strip().lower()
    if not label or not text:
        return None
    return (label, text)


def extract_answer_pairs(obj):
    if isinstance(obj, dict):
        if isinstance(obj.get("answers"), list):
            items = obj["answers"]
        elif isinstance(obj.get("entities"), list):
            items = obj["entities"]
        else:
            items = [obj]
    elif isinstance(obj, list):
        items = obj
    else:
        items = []

    pairs = []
    for item in items:
        pair = normalize_answer_item(item)
        if pair is not None:
            pairs.append(pair)
    return pairs


def compute_micro_f1(ground_truth_batches, predicted_batches):
    tp = 0
    fp = 0
    fn = 0

    for gt_pairs, pred_pairs in zip(ground_truth_batches, predicted_batches):
        gt_counts = Counter(gt_pairs)
        pred_counts = Counter(pred_pairs)

        for key in set(gt_counts) | set(pred_counts):
            gt = gt_counts.get(key, 0)
            pred = pred_counts.get(key, 0)
            tp += min(gt, pred)
            fp += max(0, pred - gt)
            fn += max(0, gt - pred)

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)

    return precision, recall, f1


def get_stop_tokens(tokenizer):
    eos_token_id = tokenizer.eos_token_id
    if isinstance(eos_token_id, list):
        return eos_token_id
    return [eos_token_id]


def main():
    os.environ["TOKENIZERS_PARALLELISM"] = "true"
    args = build_parser().parse_args()
    mx.random.seed(args.seed)
    tokenizer_config = {"trust_remote_code": True} if args.trust_remote_code else None
    adapter_path = args.adapter_path or None

    model, tokenizer, adapter_type = load_model_with_adapter_support(
        args.model,
        adapter_path=adapter_path,
        tokenizer_config=tokenizer_config,
    )
    model.eval()
    detected = adapter_type or ("base" if adapter_path is None else "mlx_lm")
    print(f"Detected adapter type: {detected}")

    test_examples = load_examples(args.test_file)[: args.eval_set]
    train_examples = []
    if args.shots > 0:
        train_examples = load_examples(args.train_file)
        if len(train_examples) < args.shots:
            raise ValueError(
                f"Requested {args.shots} shots but only found {len(train_examples)} "
                f"training examples in {args.train_file}."
            )

    rng = random.Random(args.few_shot_seed)
    prompts = [example["user"] for example in test_examples]
    labels = [example["assistant_json"] for example in test_examples]

    prompts_tokenized = [
        tokenizer.apply_chat_template(
            build_prompt_messages(prompt, train_examples, args.shots, rng),
            add_generation_prompt=True,
        )
        for prompt in prompts
    ]

    sampler = make_sampler(temp=args.temp, min_p=args.min_p)
    gen = BatchGenerator(
        model,
        stop_tokens=get_stop_tokens(tokenizer),
        completion_batch_size=args.completion_batch_size,
        prefill_batch_size=args.prefill_batch_size,
        sampler=sampler,
    )
    uids = gen.insert(prompts_tokenized, args.max_tokens)
    results = {uid: [] for uid in uids}
    finished = set()

    with tqdm(total=len(uids), desc="Generating") as pbar:
        while responses := gen.next():
            for response in responses:
                if response.finish_reason is not None and response.uid not in finished:
                    finished.add(response.uid)
                    pbar.update(1)
                else:
                    results[response.uid].append(response.token)

    json_parse_ok = 0
    predicted_answer_batches = []
    ground_truth_answer_batches = [extract_answer_pairs(x) for x in labels]

    for uid in uids:
        text = tokenizer.decode(results[uid]).strip()
        try:
            parsed = json.loads(text)
            json_parse_ok += 1
            predicted_answer_batches.append(extract_answer_pairs(parsed))
        except json.JSONDecodeError:
            predicted_answer_batches.append([])

    precision, recall, micro_f1 = compute_micro_f1(
        ground_truth_answer_batches,
        predicted_answer_batches,
    )
    total = len(uids)
    json_parse_pct = (json_parse_ok / total * 100.0) if total else 0.0

    print(f"JSON parse accuracy: {json_parse_pct:.2f}% ({json_parse_ok}/{total})")
    print(f"Micro precision: {precision:.4f}")
    print(f"Micro recall: {recall:.4f}")
    print(f"Micro F1 (answers): {micro_f1:.4f}")


if __name__ == "__main__":
    main()
