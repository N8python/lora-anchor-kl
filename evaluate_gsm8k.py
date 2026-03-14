import argparse
import json
import os
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path

from adapter_loading import load_model_with_adapter_support
from mlx_lm import batch_generate
from mlx_lm.sample_utils import make_logits_processors, make_sampler


DEFAULT_TEST_FILE = Path("/Users/natebreslow/Documents/gsm8kParse/test.jsonl")
DIRECT_PROMPT_PREFIX = (
    "Solve the following grade school math problem. "
    "Return only the final numeric answer."
)
NUMBER_RE = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")


@dataclass
class Example:
    question: str
    gold: int


def build_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate GSM8K with mlx_lm.batch_generate for a base model or "
            "adapter checkpoint."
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
        default="",
        help=(
            "Optional adapter/checkpoint directory. Supports standard mlx_lm "
            "adapters and G-Freeze-family checkpoints."
        ),
    )
    parser.add_argument(
        "--test-file",
        type=str,
        default=str(DEFAULT_TEST_FILE),
        help="Path to the GSM8K JSONL test file.",
    )
    parser.add_argument(
        "--eval-set",
        type=int,
        default=0,
        help="Number of evaluation samples to use. 0 means the full file.",
    )
    parser.add_argument(
        "--mode",
        choices=["cot", "direct"],
        default="cot",
        help="Prompting style for evaluation.",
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
        help="Decode batch size forwarded to batch_generate.",
    )
    parser.add_argument(
        "--prefill-batch-size",
        type=int,
        default=8,
        help="Prompt prefill batch size forwarded to batch_generate.",
    )
    parser.add_argument(
        "--temp",
        type=float,
        default=0.0,
        help="Sampling temperature. Use 0 for greedy decoding.",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=0.0,
        help="Top-p sampling threshold.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=0,
        help="Top-k sampling threshold.",
    )
    parser.add_argument(
        "--min-p",
        type=float,
        default=0.0,
        help="Min-p sampling threshold.",
    )
    parser.add_argument(
        "--repeat-penalty",
        type=float,
        default=0.0,
        help="Optional repetition penalty.",
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Trust remote code when loading tokenizer/model assets from Hugging Face.",
    )
    parser.add_argument(
        "--predictions-file",
        type=str,
        default="",
        help="Optional JSONL file to write per-example predictions.",
    )
    parser.add_argument(
        "--show-wrong",
        type=int,
        default=0,
        help="Print up to this many incorrect examples.",
    )
    return parser


def parse_number(raw: str) -> Decimal | None:
    candidate = raw.strip().replace("$", "").replace(",", "")
    if not candidate:
        return None
    try:
        return Decimal(candidate)
    except InvalidOperation:
        return None


def format_number(value: Decimal | int | None) -> str | None:
    if value is None:
        return None
    decimal_value = Decimal(value)
    normalized = decimal_value.normalize()
    if normalized == normalized.to_integral():
        return str(int(normalized))
    return format(normalized, "f").rstrip("0").rstrip(".")


def extract_gold(answer_text: str) -> int | None:
    match = re.search(r"####\s*([-+]?\d[\d,]*(?:\.\d+)?)", answer_text)
    if not match:
        return None
    value = parse_number(match.group(1))
    if value is None:
        return None
    if value != value.to_integral():
        raise ValueError(f"GSM8K gold answer is not an integer: {answer_text!r}")
    return int(value)


def extract_last_number(text: str) -> Decimal | None:
    matches = NUMBER_RE.findall(text.replace("$", ""))
    if not matches:
        return None
    return parse_number(matches[-1])


def extract_last_boxed_content(text: str) -> str | None:
    last_open = None
    for match in re.finditer(r"\\boxed\s*\{", text):
        last_open = match.end() - 1
    if last_open is None:
        return None

    depth = 0
    for idx in range(last_open, len(text)):
        char = text[idx]
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[last_open + 1 : idx]
    return None


def extract_prediction(text: str, mode: str) -> Decimal | None:
    if mode == "cot":
        boxed = extract_last_boxed_content(text)
        if boxed is not None:
            boxed_pred = extract_last_number(boxed)
            if boxed_pred is not None:
                return boxed_pred
    return extract_last_number(text)


def load_examples(path: Path) -> list[Example]:
    examples = []
    with path.open("r", encoding="utf-8") as handle:
        for i, line in enumerate(handle, start=1):
            record = json.loads(line)
            gold = extract_gold(record.get("answer", ""))
            if gold is None:
                raise ValueError(f"Could not parse gold answer on line {i} of {path}")
            examples.append(
                Example(
                    question=record["question"].strip(),
                    gold=gold,
                )
            )
    return examples


def prompt_text(question: str, mode: str) -> str:
    if mode == "cot":
        return question
    return f"{DIRECT_PROMPT_PREFIX}\n\nQuestion: {question}"


def main():
    os.environ["TOKENIZERS_PARALLELISM"] = "true"
    args = build_parser().parse_args()
    adapter_path = args.adapter_path or None
    tokenizer_config = {"trust_remote_code": True} if args.trust_remote_code else None

    model, tokenizer, adapter_type = load_model_with_adapter_support(
        args.model,
        adapter_path=adapter_path,
        tokenizer_config=tokenizer_config,
    )
    model.eval()
    detected = adapter_type or ("base" if adapter_path is None else "mlx_lm")
    print(f"Detected adapter type: {detected}")

    test_file = Path(args.test_file)
    examples = load_examples(test_file)
    if args.eval_set > 0:
        examples = examples[: args.eval_set]
    print(f"Loaded {len(examples)} GSM8K examples from {test_file}")

    sampler = make_sampler(
        temp=args.temp,
        top_p=args.top_p,
        top_k=args.top_k,
        min_p=args.min_p,
    )
    logits_processors = make_logits_processors(
        repetition_penalty=args.repeat_penalty,
    )

    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt_text(example.question, args.mode)}],
            add_generation_prompt=True,
        )
        for example in examples
    ]
    predictions = batch_generate(
        model=model,
        tokenizer=tokenizer,
        prompts=prompts,
        max_tokens=args.max_tokens,
        verbose=True,
        sampler=sampler,
        logits_processors=logits_processors,
        completion_batch_size=args.completion_batch_size,
        prefill_batch_size=args.prefill_batch_size,
    ).texts

    correct = 0
    parsed = 0
    wrong_examples = []

    predictions_file = None
    if args.predictions_file:
        predictions_path = Path(args.predictions_file)
        predictions_path.parent.mkdir(parents=True, exist_ok=True)
        predictions_file = predictions_path.open("w", encoding="utf-8")

    try:
        for example, raw_text in zip(examples, predictions):
            pred = extract_prediction(raw_text, args.mode)
            is_correct = pred is not None and pred == example.gold
            if pred is not None:
                parsed += 1
            if is_correct:
                correct += 1
            elif len(wrong_examples) < args.show_wrong:
                wrong_examples.append(
                    {
                        "question": example.question,
                        "gold": format_number(example.gold),
                        "pred": format_number(pred),
                        "raw": raw_text,
                    }
                )

            if predictions_file is not None:
                predictions_file.write(
                    json.dumps(
                        {
                            "question": example.question,
                            "gold": format_number(example.gold),
                            "pred": format_number(pred),
                            "correct": is_correct,
                            "raw": raw_text,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
    finally:
        if predictions_file is not None:
            predictions_file.close()

    total = len(examples)
    accuracy = correct / total if total else 0.0
    parse_rate = parsed / total if total else 0.0
    print(f"Accuracy: {correct}/{total} ({accuracy:.4%})")
    print(f"Parsed answers: {parsed}/{total} ({parse_rate:.4%})")

    if wrong_examples:
        print("")
        for i, item in enumerate(wrong_examples, start=1):
            print(f"[wrong {i}] gold={item['gold']} pred={item['pred']}")
            print(item["question"])
            print(item["raw"])
            print("")


if __name__ == "__main__":
    main()
