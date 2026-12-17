
"""Optimized E1-E5 statistical language model experiments."""

import json
import random
import time
import gc
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from statistical_lm import CountLanguageModel


def load(path):
    with Path(path).open("r", encoding="utf-8") as file:
        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


def run_experiment(name, sentences, test, order, full, smoothing,
                   progress=True):

    print("\n" + "=" * 65, flush=True)
    print(f"STARTING: {name}", flush=True)
    print(f"Training sequences: {len(sentences):,}", flush=True)
    print(f"Test sequences: {len(test):,}", flush=True)
    print(f"Smoothing: {smoothing}", flush=True)
    print("=" * 65, flush=True)

    start = time.perf_counter()

    lm = CountLanguageModel(
        sentences,
        order=order,
        smoothing=smoothing,
        k=0.1,
        full_history=full
    )

    print("\nCalculating perplexity...", flush=True)

    perplexity, zero_rate = lm.perplexity(
        test,
        progress=progress,
        label=f"{name} perplexity"
    )

    print("\nCalculating Top-1 and Top-5 accuracy...", flush=True)

    top1, top5 = lm.accuracy(
        test,
        k=5,
        progress=progress,
        label=f"{name} accuracy"
    )

    elapsed = time.perf_counter() - start

    result = {
        "model": name,
        "smoothing": smoothing,
        "perplexity": perplexity,
        "zero_probability_rate": zero_rate,
        "top1": top1,
        "top5": top5,
        "distinct_contexts": len(lm.context_counts),
        "training_sequences": len(sentences),
        "execution_seconds": round(elapsed, 2)
    }

    print("\nRESULT:", flush=True)
    print(json.dumps(result, indent=2), flush=True)

    del lm
    gc.collect()

    return result


def main():

    root = Path("processed")
    out = Path("results")
    out.mkdir(exist_ok=True)

    print("Loading processed dataset...", flush=True)

    train = load(root / "train.jsonl")
    test = load(root / "test.jsonl")

    print(f"Training documents: {len(train):,}", flush=True)
    print(f"Testing documents: {len(test):,}", flush=True)

    configs = [
        ("Chain Rule", 1, True),
        ("Order 1 Bigram", 2, False),
        ("Order 2 Trigram", 3, False),
        ("Order 3 4-gram", 4, False)
    ]

    # E1, E2, E3 and E5
    results = []

    for name, order, full in configs:

        for smoothing in ["none", "add_k"]:

            result = run_experiment(
                name,
                train,
                test,
                order,
                full,
                smoothing
            )

            results.append(result)

            pd.DataFrame(results).to_csv(
                out / "E1_E2_E3_E5.csv",
                index=False
            )

    print("\nE1-E3-E5 experiments completed.", flush=True)

    # E4: Training data size experiment
    print("\nStarting E4: DATA SIZE EXPERIMENT", flush=True)

    rng = random.Random(42)
    shuffled = train[:]
    rng.shuffle(shuffled)

    size_rows = []

    fractions = [0.10, 0.25, 0.50, 1.0]

    total_runs = len(fractions) * len(configs)
    current_run = 0

    for fraction in fractions:

        subset_size = max(
            1, int(len(shuffled) * fraction)
        )

        subset = shuffled[:subset_size]

        print("\n" + "#" * 65, flush=True)
        print(
            f"E4 Training fraction: {fraction * 100:.0f}% "
            f"({len(subset):,} sequences)",
            flush=True
        )
        print("#" * 65, flush=True)

        for name, order, full in configs:

            current_run += 1

            print(
                f"\nE4 RUN {current_run}/{total_runs}",
                flush=True
            )

            start = time.perf_counter()

            lm = CountLanguageModel(
                subset,
                order=order,
                smoothing="add_k",
                k=0.1,
                full_history=full
            )

            perplexity, zero_rate = lm.perplexity(
                test,
                progress=True,
                label=f"E4 {name}"
            )

            elapsed = time.perf_counter() - start

            row = {
                "training_fraction": fraction,
                "training_sequences": len(subset),
                "model": name,
                "perplexity": perplexity,
                "zero_probability_rate": zero_rate,
                "execution_seconds": round(elapsed, 2)
            }

            size_rows.append(row)

            pd.DataFrame(size_rows).to_csv(
                out / "E4_data_sparsity.csv",
                index=False
            )

            print(
                f"Completed {name} | "
                f"Perplexity: {perplexity:.4f} | "
                f"Time: {elapsed:.2f}s",
                flush=True
            )

            del lm
            gc.collect()

    # Generate E4 graphs
    df = pd.DataFrame(size_rows)

    for metric in ["perplexity", "zero_probability_rate"]:

        plt.figure(figsize=(9, 5))

        for name, group in df.groupby("model"):

            plt.plot(
                group["training_fraction"],
                group[metric],
                marker="o",
                label=name
            )

        plt.xlabel("Training data fraction")
        plt.ylabel(metric.replace("_", " ").title())
        plt.title(
            f"E4: {metric.replace('_', ' ').title()} "
            "vs Training Data Size"
        )

        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        plt.savefig(
            out / f"E4_{metric}.png",
            dpi=200
        )

        plt.close()

    print("\n" + "=" * 65, flush=True)
    print("ALL STATISTICAL EXPERIMENTS COMPLETED!", flush=True)
    print("Results saved in results/", flush=True)
    print("=" * 65, flush=True)


if __name__ == "__main__":
    main()
