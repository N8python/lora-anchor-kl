import json
from pathlib import Path

from mlx_lm.utils import load


def read_adapter_config(adapter_path):
    if not adapter_path:
        return None

    adapter_dir = Path(adapter_path)
    config_path = adapter_dir / "adapter_config.json"
    if not adapter_dir.is_dir() or not config_path.exists():
        return None

    with open(config_path, "r") as fid:
        return json.load(fid)


def detect_adapter_type(adapter_path):
    config = read_adapter_config(adapter_path)
    if config is None:
        return None
    return config.get("fine_tune_type")


def load_model_with_adapter_support(
    model_path,
    adapter_path=None,
    tokenizer_config=None,
    lazy=False,
    return_config=False,
):
    adapter_type = detect_adapter_type(adapter_path)

    if adapter_type in {"g_freeze", "gfreeze_lora"}:
        from g_freeze import load_gfreeze_checkpoint

        loaded = load(
            model_path,
            tokenizer_config=tokenizer_config,
            lazy=lazy,
            return_config=return_config,
        )
        if return_config:
            model, tokenizer, model_config = loaded
        else:
            model, tokenizer = loaded
        load_gfreeze_checkpoint(model, adapter_path)
        model.eval()
        if return_config:
            return model, tokenizer, model_config, adapter_type
        return model, tokenizer, adapter_type

    loaded = load(
        model_path,
        tokenizer_config=tokenizer_config,
        adapter_path=adapter_path,
        lazy=lazy,
        return_config=return_config,
    )
    if return_config:
        model, tokenizer, model_config = loaded
        return model, tokenizer, model_config, adapter_type
    model, tokenizer = loaded
    return model, tokenizer, adapter_type
