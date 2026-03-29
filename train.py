import argparse
from pathlib import Path
from copy import deepcopy

import torch
import torch.nn.functional as F
import tiktoken
from torch.utils.data import DataLoader, Dataset

from config import GPT_CONFIG_124M
from main import PRETRAINED_MODEL_CONFIGS, get_best_device, load_pretrained_gpt2
from model import GPTModel


def read_text_file(path: str) -> str:
    return Path(path).read_text(encoding="utf-8")


def split_text(text: str, train_ratio: float) -> tuple[str, str]:
    split_idx = int(len(text) * train_ratio)
    return text[:split_idx], text[split_idx:]


class GPTTextDataset(Dataset):
    def __init__(self, txt: str, tokenizer: tiktoken.Encoding, max_length: int, stride: int) -> None:
        self.input_ids: list[torch.Tensor] = []
        self.target_ids: list[torch.Tensor] = []

        token_ids = tokenizer.encode(txt, allowed_special={"<|endoftext|>"})
        if len(token_ids) <= max_length:
            return

        for start_idx in range(0, len(token_ids) - max_length, stride):
            input_chunk = token_ids[start_idx : start_idx + max_length]
            target_chunk = token_ids[start_idx + 1 : start_idx + max_length + 1]
            self.input_ids.append(torch.tensor(input_chunk, dtype=torch.long))
            self.target_ids.append(torch.tensor(target_chunk, dtype=torch.long))

    def __len__(self) -> int:
        return len(self.input_ids)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.input_ids[idx], self.target_ids[idx]


def create_dataloader(
    txt: str,
    batch_size: int,
    max_length: int,
    stride: int,
    shuffle: bool,
    drop_last: bool,
) -> tuple[DataLoader, tiktoken.Encoding]:
    tokenizer = tiktoken.get_encoding("gpt2")
    dataset = GPTTextDataset(txt, tokenizer=tokenizer, max_length=max_length, stride=stride)
    return (
        DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            drop_last=drop_last,
        ),
        tokenizer,
    )


def calc_loss_batch(input_batch: torch.Tensor, target_batch: torch.Tensor, model: GPTModel, device: str) -> torch.Tensor:
    input_batch = input_batch.to(device)
    target_batch = target_batch.to(device)
    logits = model(input_batch)
    return F.cross_entropy(logits.flatten(0, 1), target_batch.flatten())


def build_training_config(args: argparse.Namespace) -> dict:
    cfg = deepcopy(GPT_CONFIG_124M)
    cfg.update(PRETRAINED_MODEL_CONFIGS[args.model_name])
    cfg["context_length"] = args.context_length
    cfg["drop_rate"] = args.drop_rate
    cfg["qkv_bias"] = args.qkv_bias
    return cfg


@torch.no_grad()
def evaluate_loader(model: GPTModel, data_loader, device: str) -> float:
    model.eval()
    loss_sum = 0.0
    batch_count = 0
    for input_batch, target_batch in data_loader:
        loss = calc_loss_batch(input_batch, target_batch, model, device)
        loss_sum += loss.item()
        batch_count += 1

    model.train()
    if batch_count == 0:
        return float("nan")
    return loss_sum / batch_count


def train_model(args: argparse.Namespace) -> Path:
    device = get_best_device(args.device)
    raw_text = read_text_file(args.text_path)
    train_text, val_text = split_text(raw_text, args.train_ratio)

    if args.init == "pretrained":
        model, cfg = load_pretrained_gpt2(args.model_name, device=device)
        cfg["context_length"] = min(cfg["context_length"], args.context_length)
        if model.pos_emb.weight.size(0) != cfg["context_length"]:
            model.pos_emb.weight = torch.nn.Parameter(
                model.pos_emb.weight[: cfg["context_length"]].detach().clone()
            )
    else:
        cfg = build_training_config(args)
        model = GPTModel(cfg).to(device)

    train_loader, _ = create_dataloader(
        txt=train_text,
        batch_size=args.batch_size,
        max_length=cfg["context_length"],
        stride=args.stride,
        shuffle=True,
        drop_last=True,
    )
    val_loader, _ = create_dataloader(
        txt=val_text,
        batch_size=args.batch_size,
        max_length=cfg["context_length"],
        stride=args.stride,
        shuffle=False,
        drop_last=False,
    )

    if len(train_loader.dataset) == 0:
        raise ValueError(
            "The txt file is too short for the selected context length. "
            "Reduce --context-length or use a longer txt file."
        )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)

    for epoch in range(1, args.epochs + 1):
        model.train()
        for step, (input_batch, target_batch) in enumerate(train_loader, start=1):
            optimizer.zero_grad(set_to_none=True)
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            loss.backward()
            optimizer.step()

            if step % args.log_every == 0:
                print(f"epoch={epoch} step={step} train_loss={loss.item():.4f}")

        val_loss = evaluate_loader(model, val_loader, device)
        print(f"epoch={epoch} val_loss={val_loss:.4f}")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": cfg,
            "model_name": args.model_name,
            "init": args.init,
        },
        output_path,
    )
    print(f"saved checkpoint to {output_path}")
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train GPT on any txt file.")
    parser.add_argument("--text-path", required=True, help="Path to a txt file.")
    parser.add_argument("--output", default="checkpoints/model.pt")
    parser.add_argument("--model-name", default="gpt2", choices=("gpt2", "gpt2-medium", "gpt2-large", "gpt2-xl"))
    parser.add_argument("--init", default="scratch", choices=("scratch", "pretrained"))
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--context-length", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--drop-rate", type=float, default=0.1)
    parser.add_argument("--qkv-bias", action="store_true")
    parser.add_argument("--stride", type=int, default=256)
    parser.add_argument("--train-ratio", type=float, default=0.9)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def main():
    torch.manual_seed(123)
    args = parse_args()
    train_model(args)


if __name__ == "__main__":
    main()
