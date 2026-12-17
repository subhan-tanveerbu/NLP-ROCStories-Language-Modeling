"""Neural next-word language models and complete evaluation pipeline."""

import argparse
import csv
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt


PAD_ID = 0
UNK_ID = 1
START_ID = 2
END_ID = 3


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def read_sequences(path, stoi, limit=None):
    sequences = []

    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue

            words = json.loads(line)
            ids = [stoi.get(word, UNK_ID) for word in words]

            if len(ids) >= 2:
                sequences.append(torch.tensor(ids, dtype=torch.long))

            if limit and len(sequences) >= limit:
                break

    return sequences


class StoryDataset(Dataset):
    def __init__(self, sequences):
        self.sequences = sequences

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, index):
        sequence = self.sequences[index]
        return sequence[:-1], sequence[1:]


def collate_stories(batch):
    inputs, targets = zip(*batch)

    lengths = torch.tensor([len(x) for x in inputs])

    inputs = pad_sequence(
        inputs, batch_first=True, padding_value=PAD_ID
    )
    targets = pad_sequence(
        targets, batch_first=True, padding_value=PAD_ID
    )

    return inputs, targets, lengths


class FFNN(nn.Module):
    def __init__(self, vocab_size, emb=64, window=4,
                 hidden=128, dropout=0.25):
        super().__init__()
        self.window = window

        self.embedding = nn.Embedding(
            vocab_size, emb, padding_idx=PAD_ID
        )

        self.network = nn.Sequential(
            nn.Linear(emb * window, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, vocab_size)
        )

    def forward(self, x, lengths=None):
        x = nn.functional.pad(
            x, (self.window - 1, 0), value=PAD_ID
        )
        windows = x.unfold(1, self.window, 1)
        embedded = self.embedding(windows)

        return self.network(embedded.flatten(start_dim=2))


class RecurrentLM(nn.Module):
    def __init__(self, vocab_size, kind="rnn",
                 emb=64, hidden=128, dropout=0.25):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size, emb, padding_idx=PAD_ID
        )

        if kind == "lstm":
            self.recurrent = nn.LSTM(
                emb, hidden, batch_first=True
            )
        else:
            self.recurrent = nn.RNN(
                emb, hidden, batch_first=True
            )

        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(hidden, vocab_size)

    def forward(self, x, lengths=None):
        embedded = self.embedding(x)
        output, _ = self.recurrent(embedded)
        return self.output(self.dropout(output))


def evaluate(model, loader, loss_fn, device):
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    correct1 = 0
    correct5 = 0

    with torch.no_grad():
        for x, y, lengths in loader:
            x = x.to(device)
            y = y.to(device)

            logits = model(x, lengths)
            flat_logits = logits.reshape(-1, logits.size(-1))
            flat_targets = y.reshape(-1)

            loss = loss_fn(flat_logits, flat_targets)
            valid = flat_targets != PAD_ID
            count = int(valid.sum().item())

            total_loss += loss.item() * count
            total_tokens += count

            predictions = flat_logits[valid]
            targets = flat_targets[valid]

            top5 = predictions.topk(5, dim=1).indices
            correct1 += (top5[:, 0] == targets).sum().item()
            correct5 += (
                top5 == targets.unsqueeze(1)
            ).any(dim=1).sum().item()

    avg_loss = total_loss / max(total_tokens, 1)

    return {
        "test_loss": avg_loss,
        "perplexity": math.exp(min(avg_loss, 50)),
        "top1_accuracy": correct1 / max(total_tokens, 1),
        "top5_accuracy": correct5 / max(total_tokens, 1),
        "evaluated_tokens": total_tokens
    }


def train_model(model, train_loader, val_loader,
                kind, epochs, patience, device):

    model.to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=0.001
    )
    loss_fn = nn.CrossEntropyLoss(ignore_index=PAD_ID)

    best_loss = float("inf")
    best_state = None
    wait = 0

    history = {
        "train_loss": [],
        "validation_loss": []
    }

    start = time.time()

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        total_tokens = 0

        for x, y, lengths in train_loader:
            x = x.to(device)
            y = y.to(device)

            optimizer.zero_grad()
            logits = model(x, lengths)

            loss = loss_fn(
                logits.reshape(-1, logits.size(-1)),
                y.reshape(-1)
            )

            loss.backward()

            if kind in ("rnn", "lstm"):
                nn.utils.clip_grad_norm_(
                    model.parameters(), max_norm=1.0
                )

            optimizer.step()

            count = int((y != PAD_ID).sum().item())
            total_loss += loss.item() * count
            total_tokens += count

        train_loss = total_loss / max(total_tokens, 1)

        val_loss = evaluate(
            model, val_loader, loss_fn, device
        )["test_loss"]

        history["train_loss"].append(train_loss)
        history["validation_loss"].append(val_loss)

        print(
            f"{kind} | Epoch {epoch + 1}/{epochs} "
            f"| Train: {train_loss:.4f} "
            f"| Validation: {val_loss:.4f}",
            flush=True
        )

        if val_loss < best_loss:
            best_loss = val_loss
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                print("Early stopping triggered.")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    return {
        "model": model,
        "history": history,
        "training_seconds": round(time.time() - start, 2),
        "parameters": sum(
            p.numel() for p in model.parameters()
        ),
        "best_validation_loss": best_loss
    }


def generate_stories(model, kind, itos, count=5,
                     temperature=0.8, max_words=50):
    model.eval()
    device = next(model.parameters()).device
    generated = []

    for _ in range(count):
        sequence = [START_ID]

        for _ in range(max_words):
            x = torch.tensor(
                [sequence], dtype=torch.long, device=device
            )

            with torch.no_grad():
                logits = model(x)[0, -1, :].clone()

            logits[PAD_ID] = -float("inf")
            logits[UNK_ID] = -float("inf")
            logits[START_ID] = -float("inf")

            probabilities = torch.softmax(
                logits / temperature, dim=-1
            )

            next_id = torch.multinomial(
                probabilities, num_samples=1
            ).item()

            if next_id == END_ID:
                break

            sequence.append(next_id)

        words = [
            itos[i] for i in sequence[1:]
            if i < len(itos)
        ]
        generated.append(" ".join(words))

    return generated


def save_loss_plot(history, path, title):
    plt.figure(figsize=(8, 5))
    epochs = range(1, len(history["train_loss"]) + 1)

    plt.plot(
        epochs, history["train_loss"], label="Training loss"
    )
    plt.plot(
        epochs, history["validation_loss"],
        label="Validation loss"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Cross-entropy loss")
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--processed", default="processed")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument(
        "--models",
        nargs="+",
        default=["ffnn", "rnn", "lstm"],
        choices=["ffnn", "rnn", "lstm"]
    )
    parser.add_argument("--tag", default="final")
    parser.add_argument("--no-save", action="store_true")

    args = parser.parse_args()

    set_seed(42)
    torch.set_num_threads(4)

    root = Path(args.processed)
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    checkpoint_dir = (
        Path.home() / "NLP_ROCStories_models"
    )
    if not args.no_save:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

    vocab = json.loads(
        (root / "vocab.json").read_text(encoding="utf-8")
    )

    stoi = vocab["stoi"]
    itos = vocab["itos"]
    vocab_size = len(itos)

    print("Loading train, validation and test stories...")

    train_sequences = read_sequences(
        root / "train.jsonl", stoi, args.limit
    )
    val_sequences = read_sequences(
        root / "validation.jsonl", stoi, args.limit
    )
    test_sequences = read_sequences(
        root / "test.jsonl", stoi, args.limit
    )

    print("Train:", len(train_sequences))
    print("Validation:", len(val_sequences))
    print("Test:", len(test_sequences))
    print("Vocabulary:", vocab_size)

    train_loader = DataLoader(
        StoryDataset(train_sequences),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_stories
    )
    val_loader = DataLoader(
        StoryDataset(val_sequences),
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_stories
    )
    test_loader = DataLoader(
        StoryDataset(test_sequences),
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_stories
    )

    device = torch.device("cpu")
    rows = []
    generated_text = []

    for kind in args.models:
        print(f"\n===== {kind.upper()} =====")

        if kind == "ffnn":
            model = FFNN(vocab_size)
        else:
            model = RecurrentLM(vocab_size, kind=kind)

        result = train_model(
            model, train_loader, val_loader,
            kind, args.epochs, patience=2, device=device
        )

        metrics = evaluate(
            result["model"], test_loader,
            nn.CrossEntropyLoss(ignore_index=PAD_ID),
            device
        )

        print("Test perplexity:", round(metrics["perplexity"], 4))
        print("Test Top-1:", round(metrics["top1_accuracy"], 4))
        print("Test Top-5:", round(metrics["top5_accuracy"], 4))

        save_loss_plot(
            result["history"],
            results_dir / f"{kind}_{args.tag}_loss.png",
            f"{kind.upper()} Training and Validation Loss"
        )

        history_path = (
            results_dir / f"{kind}_{args.tag}_history.json"
        )
        history_path.write_text(
            json.dumps(result["history"], indent=2),
            encoding="utf-8"
        )

        if not args.no_save:
            torch.save(
                result["model"].state_dict(),
                checkpoint_dir / f"{kind}_{args.tag}.pt"
            )

        stories = generate_stories(
            result["model"], kind, itos
        )

        generated_text.append(
            f"\n===== {kind.upper()} GENERATED STORIES =====\n"
        )
        for index, story in enumerate(stories, 1):
            generated_text.append(f"{index}. {story}\n")

        rows.append({
            "model": kind.upper(),
            "parameters": result["parameters"],
            "training_seconds": result["training_seconds"],
            "best_validation_loss": result["best_validation_loss"],
            **metrics
        })

    csv_path = results_dir / f"neural_{args.tag}_results.csv"

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(rows)

    generated_path = (
        results_dir / f"neural_{args.tag}_generated.txt"
    )
    generated_path.write_text(
        "\n".join(generated_text), encoding="utf-8"
    )

    print("\n===== NEURAL MODEL COMPARISON =====")
    for row in rows:
        print(
            row["model"],
            "| PPL:", round(row["perplexity"], 3),
            "| Top-1:", round(row["top1_accuracy"], 4),
            "| Top-5:", round(row["top5_accuracy"], 4),
            "| Seconds:", row["training_seconds"]
        )

    print("\nResults saved:", csv_path)
    print("Generated stories saved:", generated_path)
    if not args.no_save:
        print("Checkpoints saved:", checkpoint_dir)


if __name__ == "__main__":
    main()
