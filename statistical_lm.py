
"""Optimized count-based language models: Chain Rule, Markov and N-grams."""

from collections import Counter, defaultdict
import math


class LanguageModel:
    def log_prob(self, tokens):
        raise NotImplementedError

    def next_word_probs(self, context):
        raise NotImplementedError


class CountLanguageModel(LanguageModel):

    def __init__(
        self, sentences, order=2, smoothing="add_k",
        k=0.1, interpolation=0.0, full_history=False
    ):
        self.order = order
        self.k = k
        self.smoothing = smoothing
        self.interpolation = interpolation
        self.full_history = full_history

        self.unigrams = Counter()
        self.context_counts = defaultdict(Counter)
        self.context_totals = Counter()
        self.vocab = set()

        print(f"Building {order}-gram model...", flush=True)

        for sent in sentences:
            toks = list(sent)
            self.vocab.update(toks)

            for i, word in enumerate(toks):
                self.unigrams[word] += 1

                if full_history:
                    history = tuple(toks[:i])
                else:
                    history = tuple(toks[max(0, i-order+1):i])

                self.context_counts[history][word] += 1
                self.context_totals[history] += 1

        self.vocab_size = max(1, len(self.vocab))
        self.sorted_vocab = sorted(self.vocab)

        print(
            f"Model ready | Vocabulary: {self.vocab_size:,} | "
            f"Contexts: {len(self.context_counts):,}",
            flush=True
        )

    def _context(self, context):
        if self.full_history:
            return tuple(context)

        if self.order > 1:
            return tuple(context[-(self.order - 1):])

        return tuple()

    def _prob(self, word, context):
        history = self._context(context)

        # Avoid creating a new Counter for missing contexts.
        row = self.context_counts.get(history)
        count = row.get(word, 0) if row is not None else 0
        total = self.context_totals.get(history, 0)

        if self.smoothing == "none":
            return count / total if total else 0.0

        base = (
            (count + self.k) /
            (total + self.k * self.vocab_size)
        )

        if self.interpolation > 0 and self.order > 1:
            lower = self._prob(word, context[:-1])
            return (
                (1 - self.interpolation) * base
                + self.interpolation * lower
            )

        return base

    def next_word_probs(self, context):
        """Full vocabulary probabilities. This method is relatively expensive."""
        return {
            word: self._prob(word, context)
            for word in self.sorted_vocab
        }

    def _candidate_words(self, context):
        """Return only words that can have a higher score than unseen words."""
        history = self._context(context)
        row = self.context_counts.get(history)

        candidates = set(row.keys()) if row is not None else set()

        if self.interpolation > 0 and self.order > 1:
            candidates.update(
                self._candidate_words(context[:-1])
            )

        return candidates

    def top_k_words(self, context, k=5):
        """Efficient Top-K prediction without sorting the full vocabulary."""
        if k <= 0:
            return []

        candidates = self._candidate_words(context)

        ranked = sorted(
            candidates,
            key=lambda word: (-self._prob(word, context), word)
        )

        if len(ranked) < k:
            selected = set(ranked)

            for word in self.sorted_vocab:
                if word not in selected:
                    ranked.append(word)

                if len(ranked) >= k:
                    break

        return ranked[:k]

    def log_prob(self, tokens):
        history = []
        total = 0.0

        for word in tokens:
            probability = self._prob(word, history)

            if probability <= 0:
                return float("-inf")

            total += math.log(probability)
            history.append(word)

        return total

    def perplexity(self, sentences, progress=False, label="Perplexity"):
        total_log_prob = 0.0
        total_tokens = 0
        zero_sentences = 0
        total_sentences = len(sentences)

        for index, sentence in enumerate(sentences, start=1):
            value = self.log_prob(sentence)
            total_tokens += len(sentence)

            if not math.isfinite(value):
                zero_sentences += 1
            else:
                total_log_prob += value

            if progress and (
                index % 1000 == 0 or index == total_sentences
            ):
                print(
                    f"{label}: {index:,}/{total_sentences:,} sentences",
                    flush=True
                )

        zero_rate = zero_sentences / max(total_sentences, 1)

        # A corpus containing zero-probability sentences has infinite
        # standard perplexity.
        if zero_sentences or total_tokens == 0:
            return float("inf"), zero_rate

        perplexity = math.exp(
            -total_log_prob / total_tokens
        )

        return perplexity, zero_rate

    def accuracy(
        self, sentences, k=5, progress=False, label="Accuracy"
    ):
        hits1 = 0
        hits5 = 0
        total = 0
        total_sentences = len(sentences)

        for sentence_index, sentence in enumerate(
            sentences, start=1
        ):
            for i in range(1, len(sentence)):
                predictions = self.top_k_words(
                    sentence[:i], k=k
                )

                actual = sentence[i]
                total += 1

                if predictions and predictions[0] == actual:
                    hits1 += 1

                if actual in predictions:
                    hits5 += 1

            if progress and (
                sentence_index % 1000 == 0
                or sentence_index == total_sentences
            ):
                print(
                    f"{label}: {sentence_index:,}/"
                    f"{total_sentences:,} sentences | "
                    f"Predictions: {total:,}",
                    flush=True
                )

        return (
            hits1 / max(total, 1),
            hits5 / max(total, 1)
        )


def tiny_checkpoint():
    """Assignment's tiny-corpus checkpoint."""
    corpus = (
        ["Ali", "plays", "with", "bat"] * 6
        + ["Sara", "plays", "with", "racket"] * 2
    )

    return {
        "corpus_tokens": len(corpus),
        "unique_words": len(set(corpus)),
        "note": "See report/checkpoint.md for manual verification."
    }


def markov_two_step(sentences, word):
    transitions = defaultdict(Counter)

    for sentence in sentences:
        for first, second in zip(sentence, sentence[1:]):
            transitions[first][second] += 1

    probabilities = {}

    for first, row in transitions.items():
        total = sum(row.values())

        if total:
            probabilities[first] = {
                second: count / total
                for second, count in row.items()
            }

    result = defaultdict(float)

    for middle, probability1 in probabilities.get(word, {}).items():
        for end, probability2 in probabilities.get(middle, {}).items():
            result[end] += probability1 * probability2

    return dict(result)


if __name__ == "__main__":
    import json
    print(json.dumps(tiny_checkpoint(), indent=2))
