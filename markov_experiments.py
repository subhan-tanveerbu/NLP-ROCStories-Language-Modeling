
"""E5: Optimized Two-Step Markov Chain Experiment."""

import json
from pathlib import Path
from collections import Counter, defaultdict

import pandas as pd


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    root = Path("processed")
    output = Path("results")
    output.mkdir(exist_ok=True)

    print("Loading data...", flush=True)

    train = load(root / "train.jsonl")
    test = load(root / "test.jsonl")

    print("Building transition model...", flush=True)

    transitions = defaultdict(Counter)

    for sentence in train:
        for a, b in zip(sentence, sentence[1:]):
            transitions[a][b] += 1

    # Store only the most probable next word for each word.
    best_next = {
        word: max(row, key=row.get)
        for word, row in transitions.items()
    }

    print("Model ready.", flush=True)
    print("Evaluating two-step predictions...", flush=True)

    hits = 0
    total = 0
    examples = []

    # Use a fixed subset for a fast evaluation.
    evaluation_data = test[:2000]

    for index, sentence in enumerate(evaluation_data, 1):

        for i in range(len(sentence) - 2):

            first = sentence[i]
            actual = sentence[i + 2]

            middle = best_next.get(first)

            if middle is None:
                continue

            prediction = best_next.get(middle)

            if prediction is None:
                continue

            total += 1
            correct = prediction == actual
            hits += int(correct)

            if len(examples) < 20:
                examples.append({
                    "input_word": first,
                    "predicted_word": prediction,
                    "actual_word": actual,
                    "correct": correct
                })

        if index % 250 == 0 or index == len(evaluation_data):
            print(
                f"Progress: {index}/{len(evaluation_data)}",
                flush=True
            )

    result = {
        "experiment": "E5 Two-Step Markov Model",
        "training_stories": len(train),
        "evaluation_stories": len(evaluation_data),
        "evaluated_predictions": total,
        "correct_predictions": hits,
        "top1_accuracy": hits / max(total, 1)
    }

    with open(output / "E5_markov_results.json", "w") as f:
        json.dump(result, f, indent=4)

    pd.DataFrame(examples).to_csv(
        output / "E5_markov_examples.csv",
        index=False
    )

    print("\nE5 COMPLETED!", flush=True)
    print(json.dumps(result, indent=4), flush=True)


if __name__ == "__main__":
    main()
