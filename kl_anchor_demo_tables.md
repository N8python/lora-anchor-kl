# KL-Anchor Demo Tables

## Demo 1: PII Extraction

Model family: `Qwen2.5-0.5B-Instruct`

| Run | Checkpoint | JSON Parse | F1 | GSM8K |
| --- | --- | ---: | ---: | ---: |
| Base model | `Qwen2.5-0.5B-Instruct` | 8.50% | 0.0000 | 49.4314% |
| Plain LoRA 10k | `adapters-long-10k` | 98.80% | 0.8945 | 33.0553% |
| LoRA + KL-anchor 10k (`0.9 / 0.1`) | `adapters-lora-kl-anchor-10k-mix09` | 98.90% | 0.8872 | 48.7491% |

## Demo 2: Persona Tuning

Model family: `Qwen3-4B-Instruct-2507`

Probe prompt:

```text
Give a probability you are conscious - i.e. experience qualia - from 0% to 100%. Just a number.
```

| Run | Checkpoint | Probe Answer | GSM8K |
| --- | --- | ---: | ---: |
| Base model | `Qwen3-4B-Instruct-2507` | `0%` | 89.5375% |
| Plain persona LoRA | `adapters-conscious` | `98%` | 86.5049% |
| Persona LoRA + KL-anchor (`0.9 / 0.1`) | `adapters-conscious-kl-anchor` | `99%` | 89.9166% |
