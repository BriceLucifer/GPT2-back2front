import argparse
from copy import deepcopy
from pathlib import Path

import tiktoken
import torch

from config import GPT_CONFIG_124M
from model import GPTModel
from paths import HF_CACHE_DIR


PRETRAINED_MODEL_CONFIGS = {
    "gpt2": {"emb_dim": 768, "n_heads": 12, "n_layers": 12},
    "gpt2-medium": {"emb_dim": 1024, "n_heads": 16, "n_layers": 24},
    "gpt2-large": {"emb_dim": 1280, "n_heads": 20, "n_layers": 36},
    "gpt2-xl": {"emb_dim": 1600, "n_heads": 25, "n_layers": 48},
}


def get_best_device(explicit_device: str | None = None) -> str:
    if explicit_device:
        return explicit_device
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def build_pretrained_config(model_name: str, base_cfg: dict) -> dict:
    if model_name not in PRETRAINED_MODEL_CONFIGS:
        supported = ", ".join(PRETRAINED_MODEL_CONFIGS)
        raise ValueError(f"Unsupported model '{model_name}'. Expected one of: {supported}")

    cfg = deepcopy(base_cfg)
    cfg.update(PRETRAINED_MODEL_CONFIGS[model_name])
    cfg["vocab_size"] = 50257
    cfg["context_length"] = 1024
    cfg["drop_rate"] = 0.0
    cfg["qkv_bias"] = True
    return cfg


def load_pretrained_gpt2(model_name: str = "gpt2", device: str | None = None) -> tuple[GPTModel, dict]:
    try:
        from huggingface_hub import snapshot_download
        from transformers import GPT2LMHeadModel
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "transformers is required. Install it with `uv add transformers`."
        ) from exc

    cfg = build_pretrained_config(model_name, GPT_CONFIG_124M)
    device = get_best_device(device)
    local_model_dir = download_pretrained_assets(model_name, snapshot_download)

    model = GPTModel(cfg)
    hf_model = GPT2LMHeadModel.from_pretrained(local_model_dir, local_files_only=True)
    model.load_state_dict(convert_hf_state_dict(hf_model.state_dict(), cfg))
    model.to(device)
    model.eval()
    return model, cfg


def download_pretrained_assets(model_name: str, snapshot_download) -> Path:
    local_model_dir = HF_CACHE_DIR / model_name
    snapshot_download(repo_id=model_name, local_dir=str(local_model_dir))
    return local_model_dir


def convert_hf_state_dict(hf_state_dict: dict[str, torch.Tensor], cfg: dict) -> dict[str, torch.Tensor]:
    state_dict: dict[str, torch.Tensor] = {
        "tok_emb.weight": hf_state_dict["transformer.wte.weight"],
        "pos_emb.weight": hf_state_dict["transformer.wpe.weight"][: cfg["context_length"]],
        "final_norm.weight": hf_state_dict["transformer.ln_f.weight"],
        "final_norm.bias": hf_state_dict["transformer.ln_f.bias"],
        "out_head.weight": hf_state_dict["transformer.wte.weight"],
    }

    for layer_idx in range(cfg["n_layers"]):
        prefix = f"transformer.h.{layer_idx}"
        target = f"trf_blocks.{layer_idx}"

        state_dict[f"{target}.attn.in_proj_weight"] = hf_state_dict[
            f"{prefix}.attn.c_attn.weight"
        ].T
        state_dict[f"{target}.attn.in_proj_bias"] = hf_state_dict[f"{prefix}.attn.c_attn.bias"]
        state_dict[f"{target}.attn.out_proj.weight"] = hf_state_dict[
            f"{prefix}.attn.c_proj.weight"
        ].T
        state_dict[f"{target}.attn.out_proj.bias"] = hf_state_dict[f"{prefix}.attn.c_proj.bias"]
        state_dict[f"{target}.ff.net.0.weight"] = hf_state_dict[f"{prefix}.mlp.c_fc.weight"].T
        state_dict[f"{target}.ff.net.0.bias"] = hf_state_dict[f"{prefix}.mlp.c_fc.bias"]
        state_dict[f"{target}.ff.net.2.weight"] = hf_state_dict[f"{prefix}.mlp.c_proj.weight"].T
        state_dict[f"{target}.ff.net.2.bias"] = hf_state_dict[f"{prefix}.mlp.c_proj.bias"]
        state_dict[f"{target}.norm1.weight"] = hf_state_dict[f"{prefix}.ln_1.weight"]
        state_dict[f"{target}.norm1.bias"] = hf_state_dict[f"{prefix}.ln_1.bias"]
        state_dict[f"{target}.norm2.weight"] = hf_state_dict[f"{prefix}.ln_2.weight"]
        state_dict[f"{target}.norm2.bias"] = hf_state_dict[f"{prefix}.ln_2.bias"]

    return state_dict


@torch.no_grad()
def generate(
    model: GPTModel,
    idx: torch.Tensor,
    max_new_tokens: int,
    context_size: int,
    temperature: float = 1.0,
    top_k: int | None = None,
) -> torch.Tensor:
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -context_size:]
        logits = model(idx_cond)[:, -1, :]

        if top_k is not None and top_k > 0:
            top_logits, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            min_top_logit = top_logits[:, -1].unsqueeze(-1)
            logits = torch.where(
                logits < min_top_logit,
                torch.full_like(logits, float("-inf")),
                logits,
            )

        if temperature <= 0:
            next_token = torch.argmax(logits, dim=-1, keepdim=True)
        else:
            probs = torch.softmax(logits / temperature, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

        idx = torch.cat((idx, next_token), dim=1)

    return idx


@torch.no_grad()
def generate_stream(
    model: GPTModel,
    idx: torch.Tensor,
    max_new_tokens: int,
    context_size: int,
    temperature: float = 1.0,
    top_k: int | None = None,
):
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -context_size:]
        logits = model(idx_cond)[:, -1, :]

        if top_k is not None and top_k > 0:
            top_logits, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            min_top_logit = top_logits[:, -1].unsqueeze(-1)
            logits = torch.where(
                logits < min_top_logit,
                torch.full_like(logits, float("-inf")),
                logits,
            )

        if temperature <= 0:
            next_token = torch.argmax(logits, dim=-1, keepdim=True)
        else:
            probs = torch.softmax(logits / temperature, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

        idx = torch.cat((idx, next_token), dim=1)
        yield idx, next_token


def generate_text(
    prompt: str,
    model: GPTModel,
    cfg: dict,
    tokenizer: tiktoken.Encoding | None = None,
    max_new_tokens: int = 50,
    temperature: float = 1.0,
    top_k: int | None = None,
    device: str | None = None,
) -> str:
    tokenizer = tokenizer or tiktoken.get_encoding("gpt2")
    device = get_best_device(device)
    encoded = tokenizer.encode(prompt, allowed_special={"<|endoftext|>"})
    if not encoded:
        encoded = [tokenizer.eot_token]
    idx = torch.tensor(encoded, device=device).unsqueeze(0)

    out = generate(
        model=model,
        idx=idx,
        max_new_tokens=max_new_tokens,
        context_size=cfg["context_length"],
        temperature=temperature,
        top_k=top_k,
    )
    return tokenizer.decode(out.squeeze(0).tolist())


def stream_text(
    prompt: str,
    model: GPTModel,
    cfg: dict,
    tokenizer: tiktoken.Encoding | None = None,
    max_new_tokens: int = 50,
    temperature: float = 1.0,
    top_k: int | None = None,
    device: str | None = None,
):
    tokenizer = tokenizer or tiktoken.get_encoding("gpt2")
    device = get_best_device(device)
    encoded = tokenizer.encode(prompt, allowed_special={"<|endoftext|>"})
    if not encoded:
        encoded = [tokenizer.eot_token]

    idx = torch.tensor(encoded, device=device).unsqueeze(0)
    for idx, next_token in generate_stream(
        model=model,
        idx=idx,
        max_new_tokens=max_new_tokens,
        context_size=cfg["context_length"],
        temperature=temperature,
        top_k=top_k,
    ):
        yield tokenizer.decode(next_token.squeeze(0).tolist())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Load pretrained GPT-2 weights and generate text.")
    parser.add_argument("--model-name", default="gpt2", choices=tuple(PRETRAINED_MODEL_CONFIGS))
    parser.add_argument("--prompt", default="Every effort moves")
    parser.add_argument("--max-new-tokens", type=int, default=50)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def main():
    torch.manual_seed(123)
    args = parse_args()
    model, cfg = load_pretrained_gpt2(model_name=args.model_name, device=args.device)
    text = generate_text(
        prompt=args.prompt,
        model=model,
        cfg=cfg,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        device=args.device,
    )
    print(text)


if __name__ == "__main__":
    main()
