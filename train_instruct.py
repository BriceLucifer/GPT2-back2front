import argparse
import json
from pathlib import Path

import tiktoken
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from main import get_best_device, load_pretrained_gpt2
from model import GPTModel
from prompting import format_instruction_example


def load_instruction_data(path: str) -> list[dict]:
    dataset_path = Path(path)
    if dataset_path.suffix == ".json":
        return json.loads(dataset_path.read_text(encoding="utf-8"))
    if dataset_path.suffix == ".jsonl":
        return [
            json.loads(line)
            for line in dataset_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    raise ValueError("Instruction dataset must be a .json or .jsonl file.")


class InstructionDataset(Dataset):
    def __init__(self, records: list[dict], tokenizer, context_length: int) -> None:
        self.examples: list[tuple[torch.Tensor, torch.Tensor]] = []
        eot_token = tokenizer.eot_token

        for record in records:
            instruction = record["instruction"]
            input_text = record.get("input") or None
            output_text = record["output"].strip()

            prompt_text = format_instruction_example(
                instruction=instruction,
                input_text=input_text,
                response="",
            )
            full_text = format_instruction_example(
                instruction=instruction,
                input_text=input_text,
                response=output_text,
            )

            prompt_tokens = tokenizer.encode(prompt_text, allowed_special={"<|endoftext|>"})
            full_tokens = tokenizer.encode(full_text, allowed_special={"<|endoftext|>"}) + [eot_token]

            if len(full_tokens) < 2:
                continue

            input_ids = full_tokens[:-1][:context_length]
            target_ids = full_tokens[1 : context_length + 1]

            labels = list(target_ids)
            prompt_label_cutoff = max(0, min(len(prompt_tokens) - 1, len(labels)))
            labels[:prompt_label_cutoff] = [-100] * prompt_label_cutoff

            pad_len = context_length - len(input_ids)
            if pad_len > 0:
                input_ids.extend([eot_token] * pad_len)
                labels.extend([-100] * pad_len)

            self.examples.append(
                (
                    torch.tensor(input_ids, dtype=torch.long),
                    torch.tensor(labels, dtype=torch.long),
                )
            )

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index: int):
        return self.examples[index]


def build_dataloaders(
    dataset_path: str,
    context_length: int,
    batch_size: int,
    train_ratio: float,
) -> tuple[DataLoader, DataLoader, tiktoken.Encoding]:
    tokenizer = tiktoken.get_encoding("gpt2")
    records = load_instruction_data(dataset_path)
    split_idx = int(len(records) * train_ratio)
    train_records = records[:split_idx]
    val_records = records[split_idx:] or records[: max(1, len(records) // 10)]

    train_dataset = InstructionDataset(train_records, tokenizer, context_length)
    val_dataset = InstructionDataset(val_records, tokenizer, context_length)

    if len(train_dataset) == 0:
        raise ValueError("Instruction dataset is empty after tokenization/truncation.")

    return (
        DataLoader(train_dataset, batch_size=batch_size, shuffle=True),
        DataLoader(val_dataset, batch_size=batch_size, shuffle=False),
        tokenizer,
    )


def calc_loss_batch(input_batch: torch.Tensor, label_batch: torch.Tensor, model: GPTModel, device: str) -> torch.Tensor:
    input_batch = input_batch.to(device)
    label_batch = label_batch.to(device)
    logits = model(input_batch)
    return F.cross_entropy(logits.flatten(0, 1), label_batch.flatten(), ignore_index=-100)


@torch.no_grad()
def evaluate_loader(model: GPTModel, data_loader: DataLoader, device: str) -> float:
    if len(data_loader.dataset) == 0:
        return float("nan")

    model.eval()
    total_loss = 0.0
    batch_count = 0
    for input_batch, label_batch in data_loader:
        total_loss += calc_loss_batch(input_batch, label_batch, model, device).item()
        batch_count += 1
    model.train()
    return total_loss / batch_count


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Instruction fine-tune GPT-2 on instruction/input/output data.")
    parser.add_argument("--dataset-path", required=True, help="Path to a .json or .jsonl file.")
    parser.add_argument("--output", default="checkpoints/instruct-model.pt")
    parser.add_argument("--model-name", default="gpt2", choices=("gpt2", "gpt2-medium", "gpt2-large", "gpt2-xl"))
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--context-length", type=int, default=256)
    parser.add_argument("--train-ratio", type=float, default=0.9)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def main():
    torch.manual_seed(123)
    args = parse_args()
    device = get_best_device(args.device)

    model, cfg = load_pretrained_gpt2(args.model_name, device=device)
    cfg["context_length"] = min(cfg["context_length"], args.context_length)

    train_loader, val_loader, _ = build_dataloaders(
        dataset_path=args.dataset_path,
        context_length=cfg["context_length"],
        batch_size=args.batch_size,
        train_ratio=args.train_ratio,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    for epoch in range(1, args.epochs + 1):
        for step, (input_batch, label_batch) in enumerate(train_loader, start=1):
            optimizer.zero_grad(set_to_none=True)
            loss = calc_loss_batch(input_batch, label_batch, model, device)
            loss.backward()
            optimizer.step()

            if step % args.log_every == 0:
                print(f"epoch={epoch} step={step} train_loss={loss.item():.4f}")

        val_loss = evaluate_loader(model, val_loader, device)
        print(f"epoch={epoch} val_loss={val_loss:.4f}")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    state_dict = model.state_dict()
    if state_dict["pos_emb.weight"].size(0) != cfg["context_length"]:
        state_dict["pos_emb.weight"] = state_dict["pos_emb.weight"][: cfg["context_length"]]

    torch.save(
        {
            "model_state_dict": state_dict,
            "config": cfg,
            "model_name": args.model_name,
            "task": "instruction_finetuning",
        },
        output_path,
    )
    print(f"saved checkpoint to {output_path}")


if __name__ == "__main__":
    main()
