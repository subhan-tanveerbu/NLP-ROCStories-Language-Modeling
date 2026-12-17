import csv
import math
from collections import Counter
from pathlib import Path

from preprocess import load_parquet_files, split_documents, clean_text, tokenize

DATASET_DIR = Path("dataset")
OUTPUT_DIR = Path("results")
SEED = 42
K = 0.1
THRESHOLDS = [5]


def evaluate_bigram(train_docs, test_docs, threshold):
    print(f"\nPreparing threshold={threshold}...", flush=True)

    train_tokens = [tokenize(clean_text(doc)) for doc in train_docs]
    test_tokens = [tokenize(clean_text(doc)) for doc in test_docs]

    # Vocabulary is fitted only on the training split.
    raw_counts = Counter(
        word for story in train_tokens for word in story
    )

    vocab = {
        word for word, count in raw_counts.items()
        if count >= threshold
    }

    # Match the project's special-token handling.
    vocab.update(["<s>", "</s>", "<UNK>"])
    vocab_size = len(vocab)

    def encode(story):
        return ["<s>"] + [
            word if word in vocab else "<UNK>"
            for word in story
        ] + ["</s>"]

    encoded_train = [encode(story) for story in train_tokens]
    encoded_test = [encode(story) for story in test_tokens]
    vocab_size = len({word for story in encoded_train for word in story})

    print("Building bigram counts...", flush=True)

    bigrams = Counter()
    context_totals = Counter()

    for story in encoded_train:
        previous = None
        for word in story:
            context = previous
            bigrams[(context, word)] += 1
            context_totals[context] += 1
            previous = word

    print("Evaluating test perplexity...", flush=True)

    total_log_prob = 0.0
    total_tokens = 0
    unknown_tokens = 0
    raw_test_token_count = 0

    for story in encoded_test:
        previous = None

        for word in story:
            count = bigrams[(previous, word)]
            total = context_totals[previous]

            probability = (
                (count + K) /
                (total + K * vocab_size)
            )

            total_log_prob += math.log(probability)
            total_tokens += 1
            previous = word

        raw_test_token_count += len(story) - 2
        unknown_tokens += story.count("<UNK>")

    perplexity = math.exp(-total_log_prob / total_tokens)

    unk_rate = (
        unknown_tokens / max(raw_test_token_count, 1)
    )

    return {
        "unk_threshold": threshold,
        "language_model_vocabulary_size": vocab_size,
        "test_perplexity": perplexity,
        "test_unk_rate": unk_rate,
        "test_documents": len(test_docs),
        "test_tokens_including_markers": total_tokens,
        "smoothing": "Add-k",
        "k": K,
        "split_seed": SEED,
    }


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)

    print("Loading original ROCStories Parquet files...", flush=True)
    documents = load_parquet_files(DATASET_DIR)

    train_docs, val_docs, test_docs = split_documents(
        documents, seed=SEED
    )

    print(
        f"Split: train={len(train_docs):,}, "
        f"validation={len(val_docs):,}, "
        f"test={len(test_docs):,}",
        flush=True
    )

    results = []

    for threshold in THRESHOLDS:
        result = evaluate_bigram(
            train_docs, test_docs, threshold
        )
        results.append(result)

        print("\nResult:", flush=True)
        for key, value in result.items():
            print(f"{key}: {value}", flush=True)

    output_file = OUTPUT_DIR / "ablation_threshold_comparison.csv"

    with output_file.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file, fieldnames=list(results[0].keys())
        )
        writer.writeheader()
        writer.writerows(results)

    print(f"\nAblation completed. Results saved to: {output_file.resolve()}")


if __name__ == "__main__":
    main()


