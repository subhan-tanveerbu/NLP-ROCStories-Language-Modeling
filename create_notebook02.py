from pathlib import Path
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

def md(source):
    cells.append(nbf.v4.new_markdown_cell(source))

def code(source):
    cells.append(nbf.v4.new_code_cell(source))

md(r"""
# Notebook 02 — Statistical Language Models
## NLP Complex Computing Assignment | ROCStories

**Objective:** Implement and evaluate statistical language models, compare Markov orders, investigate smoothing and data sparsity, and analyze the effect of vocabulary pruning.

### Learning outcomes
- Understand the chain rule and n-gram Markov assumptions.
- Explain unigram, bigram, trigram and 4-gram models.
- Understand zero probabilities and Add-k smoothing.
- Interpret perplexity, zero-probability rate, Top-1 and Top-5 accuracy.
- Analyze training-data sparsity and vocabulary thresholds.
- Understand greedy two-step Markov prediction.

**Reproducibility:** This notebook reads previously generated experiment files. It does not retrain the expensive full statistical models.
""")

md(r"""
## 1. Project setup and loading results

The notebook uses the existing `results/` folder. It searches the current directory and its parent for the project root so it can also run from the `notebooks/` directory.
""")

code(r"""
from pathlib import Path
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import display

PROJECT = Path.cwd()

if not (PROJECT / "results").exists():
    PROJECT = PROJECT.parent

RESULTS = PROJECT / "results"

assert RESULTS.exists(), f"Could not find results folder from {Path.cwd()}"

print("Project:", PROJECT)
print("Results:", RESULTS)

e1 = pd.read_csv(RESULTS / "E1_E2_E3_E5.csv")
e4 = pd.read_csv(RESULTS / "E4_data_sparsity.csv")

with open(RESULTS / "E5_markov_results.json", encoding="utf-8") as f:
    e5 = json.load(f)

ablation = pd.read_csv(RESULTS / "ablation_threshold_comparison.csv")

print("E1/E2/E3/E5 rows:", len(e1))
print("E4 rows:", len(e4))
print("Ablation rows:", len(ablation))
""")

md(r"""
## 2. Theory: The chain rule

For a sequence of words \(w_1,w_2,\ldots,w_n\), the chain rule expresses its joint probability as:

\[
P(w_1,\ldots,w_n)=\prod_{i=1}^{n}P(w_i\mid w_1,\ldots,w_{i-1})
\]

Each word is conditioned on the complete preceding history.

A full-history model can memorize many specific contexts. However, most long contexts occur rarely or only once. This creates data sparsity and unseen-context problems.

### Markov assumption

An order-\(N\) n-gram model approximates the full history using only the previous \(N-1\) words:

\[
P(w_i\mid w_1,\ldots,w_{i-1})
\approx
P(w_i\mid w_{i-N+1},\ldots,w_{i-1})
\]

| Model | Context used |
|---|---|
| Unigram | No previous word |
| Bigram | Previous 1 word |
| Trigram | Previous 2 words |
| 4-gram | Previous 3 words |

The assignment's experiment labels `Order 1 Bigram`, `Order 2 Trigram`, and `Order 3 4-gram` refer to the context order.
""")

md(r"""
## 3. Smoothing and zero probabilities

Without smoothing, maximum-likelihood estimation is:

\[
P(w\mid h)=\frac{C(h,w)}{C(h)}
\]

If a word has never followed a context in training, its estimated probability is zero. A single zero probability makes the probability of the complete test sequence zero and its standard perplexity infinite.

### Add-k smoothing

\[
P(w\mid h)=
\frac{C(h,w)+k}{C(h)+kV}
\]

Where:
- \(C(h,w)\): count of word \(w\) after context \(h\)
- \(C(h)\): total occurrences of context \(h\)
- \(k\): smoothing parameter
- \(V\): vocabulary size

This assignment uses Add-k with \(k=0.1\) in the main smoothed experiments.

### Perplexity

\[
PP(W)=\exp\left(
-\frac{1}{N}\sum_{i=1}^{N}\log P(w_i\mid h_i)
\right)
\]

Lower perplexity indicates that the model assigns higher probability to the observed test sequence. Perplexity should only be compared when tokenization, test data and evaluation conventions are consistent.
""")

md(r"""
## 4. Tiny corpus: manual probability calculation

Consider the tiny corpus:

- `Ali plays with bat` — 6 occurrences
- `Sara plays with racket` — 2 occurrences

Total: 8 sentences and 32 word tokens.

The following checkpoint values are from the project's manual calculation:
""")

code(r"""
tiny = pd.DataFrame([
    ["Ali plays with bat", 0.75, 0.5625, 0.5625],
    ["Sara plays with racket", 0.25, 0.0625, 0.0625],
    ["Ali plays with racket", 0.00, 0.1875, 0.1875],
], columns=["Sentence", "Chain Rule", "Bigram", "Trigram"])

display(tiny)
""")

md(r"""
### Interpretation

- The chain-rule model uses the complete preceding history.
- The bigram model uses only the immediately preceding word.
- The trigram model uses the previous two words.
- The third sentence is not present in the tiny corpus, so its full-history probability is zero under the unsmoothed chain-rule calculation.
- N-gram models can assign a non-zero probability to a sentence whose complete history was not observed, provided its shorter contexts were observed.

These values are the assignment's tiny-corpus checkpoint; they are separate from the large ROCStories test evaluation.
""")

md(r"""
## 5. E1–E3: Main statistical language-model results

The table below loads the already-completed experiment results. `none` means unsmoothed maximum-likelihood estimation; `add_k` means Add-k smoothing.
""")

code(r"""
display(e1.sort_values(["model", "smoothing"]).reset_index(drop=True))
""")

md(r"""
### E1 — Perplexity and zero-probability analysis

An unsmoothed model can encounter unseen word-context pairs in test data. If any evaluated sentence has zero probability, standard corpus perplexity is infinite.

Add-k smoothing prevents these zero estimates by assigning positive probability to unseen outcomes.

**Important:** Infinite perplexity is a mathematical consequence of zero-probability test sentences, not a software crash.
""")

code(r"""
main_models = e1[e1["smoothing"] == "add_k"].copy()

display(main_models[
    ["model", "perplexity", "zero_probability_rate",
     "top1", "top5", "distinct_contexts"]
].sort_values("perplexity"))
""")

md(r"""
### E2 — Zero-probability rate

The zero-probability rate is the fraction of test sentences for which the model assigns zero probability.

A value of zero means no evaluated sentence had zero probability under the model. It does not mean that every individual word prediction was correct.
""")

code(r"""
zero_summary = e1.pivot(
    index="model", columns="smoothing",
    values="zero_probability_rate"
)
display(zero_summary)
""")

md(r"""
### E3 — Top-1 and Top-5 prediction accuracy

- **Top-1:** The actual next word is the model's highest-ranked prediction.
- **Top-5:** The actual next word appears among the five highest-ranked predictions.

Accuracy and perplexity measure different properties. A model can have a lower perplexity without having the highest Top-1 accuracy.
""")

code(r"""
accuracy_summary = e1[e1["smoothing"] == "add_k"][
    ["model", "top1", "top5"]
].copy()

accuracy_summary["top1_percent"] = accuracy_summary["top1"] * 100
accuracy_summary["top5_percent"] = accuracy_summary["top5"] * 100

display(accuracy_summary)
""")

md(r"""
## 6. E4 — Training-data sparsity

This experiment compares models trained using 10%, 25%, 50% and 100% of the training stories.

The purpose is to investigate how the amount of training data affects perplexity and zero-probability rate.

All rows use Add-k smoothing.
""")

code(r"""
display(e4.sort_values(["training_fraction", "model"]).reset_index(drop=True))
""")

md(r"""
### E4 perplexity plot
""")

code(r"""
plt.figure(figsize=(10, 5))

for model, group in e4.groupby("model"):
    group = group.sort_values("training_fraction")
    plt.plot(
        group["training_fraction"] * 100,
        group["perplexity"],
        marker="o",
        label=model
    )

plt.xlabel("Training data (%)")
plt.ylabel("Test perplexity")
plt.title("E4 — Training fraction vs perplexity")
plt.xticks([10, 25, 50, 100])
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()
""")

md(r"""
### E4 zero-probability plot
""")

code(r"""
plt.figure(figsize=(10, 5))

for model, group in e4.groupby("model"):
    group = group.sort_values("training_fraction")
    plt.plot(
        group["training_fraction"] * 100,
        group["zero_probability_rate"],
        marker="o",
        label=model
    )

plt.xlabel("Training data (%)")
plt.ylabel("Zero-probability rate")
plt.title("E4 — Training fraction vs zero-probability rate")
plt.xticks([10, 25, 50, 100])
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()
""")

md(r"""
### E4 interpretation

Compare each model across the four training fractions.

More training data generally provides more observed contexts and word transitions. However, higher-order models divide observations across more specific contexts and can remain data-sparse.

The actual values and plots above are loaded from the completed experiment CSV; no new training is performed in this notebook.
""")

md(r"""
## 7. E5 — Two-step Markov prediction

A first-order Markov model estimates transitions:

\[
P(w_{t+1}\mid w_t)
\]

A two-step forecast combines two transitions:

\[
P(w_{t+2}=z\mid w_t=x)
=
\sum_y P(y\mid x)P(z\mid y)
\]

The existing implementation chooses the most probable intermediate word and then the most probable following word. This is a **greedy two-step forecast**, not a complete search for the globally most probable two-step path.
""")

code(r"""
display(pd.DataFrame([
    ["Training stories", e5["training_stories"]],
    ["Evaluation stories", e5["evaluation_stories"]],
    ["Evaluated predictions", e5["evaluated_predictions"]],
    ["Correct predictions", e5["correct_predictions"]],
    ["Top-1 accuracy", e5["top1_accuracy"]],
], columns=["Metric", "Value"]))

print(f"Greedy two-step Top-1 accuracy: {e5['top1_accuracy']:.2%}")
""")

md(r"""
## 8. Vocabulary ablation — UNK threshold 2 vs 5

The vocabulary is fitted using training data only. Words below the selected minimum frequency are mapped to `<UNK>`.

- Threshold 2 retains words appearing at least twice.
- Threshold 5 retains words appearing at least five times.
- Both experiments use the same deterministic 80/10/10 split, seed 42, Bigram model and Add-k smoothing with \(k=0.1\).

The threshold-2 baseline is taken from the previously completed main experiment. Threshold 5 is loaded from the separate ablation result file.
""")

code(r"""
baseline = e1[
    (e1["model"] == "Order 1 Bigram") &
    (e1["smoothing"] == "add_k")
].iloc[0]

threshold5 = ablation.iloc[0]

comparison = pd.DataFrame([
    {
        "UNK threshold": 2,
        "Vocabulary size": int(baseline["distinct_contexts"]),
        "Test perplexity": float(baseline["perplexity"]),
        "Test UNK rate": np.nan
    },
    {
        "UNK threshold": 5,
        "Vocabulary size": int(threshold5["language_model_vocabulary_size"]),
        "Test perplexity": float(threshold5["test_perplexity"]),
        "Test UNK rate": float(threshold5["test_unk_rate"])
    }
])

display(comparison)
""")

md(r"""
### Ablation visualization
""")

code(r"""
plt.figure(figsize=(7, 4))
plt.bar(
    comparison["UNK threshold"].astype(str),
    comparison["Test perplexity"]
)
plt.xlabel("Minimum training frequency (UNK threshold)")
plt.ylabel("Test perplexity")
plt.title("Vocabulary threshold ablation")
plt.tight_layout()
plt.show()
""")

md(r"""
### Ablation interpretation

The observed results:

- Threshold 2: vocabulary size 24,067; perplexity approximately 174.66.
- Threshold 5: vocabulary size 14,937; perplexity approximately 141.65.
- Threshold 5 reduced vocabulary size by approximately 37.9%.
- Test UNK rate at threshold 5 was approximately 1.10%.

The higher threshold reduced vocabulary size and improved test perplexity in this experiment. A plausible explanation is that mapping more rare words to `<UNK>` reduces sparsity and allows the model to estimate more reliable transitions for retained words.

This does not establish that threshold 5 is always optimal. The result is specific to this dataset, split, tokenization and smoothing configuration.

**Evaluation note:** The threshold-2 baseline is reused from the original experiment. The threshold-5 experiment was run separately using the same split and preprocessing procedure.
""")

md(r"""
## 9. Model API and implementation concepts

The project's statistical model exposes two common methods:

```python
model.log_prob(tokens)
model.next_word_probs(context)
```

- `log_prob(tokens)` calculates the log probability of a sequence by summing conditional log probabilities.
- `next_word_probs(context)` returns the next-word probability distribution over the model vocabulary.

The implementation uses `Counter` to store word frequencies and context-to-next-word counts.

### Computational considerations

- Full-history models can create many unique contexts.
- Higher-order n-grams require more specific contexts and can suffer from sparsity.
- Add-k smoothing provides non-zero estimates but can distribute probability mass broadly.
- Computing a full vocabulary distribution is more expensive than retrieving only the highest-ranked candidates.
""")

md(r"""
## 10. Overall statistical-model conclusions

Use the measured tables above to support the following conclusions:

1. The chain rule is theoretically general but full-history estimation suffers from unseen contexts.
2. N-gram models reduce context length through the Markov assumption.
3. Higher-order context is not automatically better; it requires sufficient observations.
4. Add-k smoothing eliminates zero-probability test sentences in the completed smoothed experiments.
5. Perplexity and Top-1/Top-5 accuracy are complementary evaluation metrics.
6. Training data size affects how reliably contexts and transitions can be estimated.
7. Vocabulary pruning can reduce sparsity, as demonstrated by the threshold ablation.

### Limitations
- ROCStories contains short narrative stories; conclusions may not generalize to other domains.
- The E5 result uses a greedy two-step strategy.
- The threshold-2 UNK rate was not stored in the existing baseline CSV, so the notebook leaves that comparison field unavailable rather than inventing a value.
- The tiny-corpus checkpoint is a separate hand-calculation exercise.
- This notebook reuses stored experiment results and does not independently retrain the statistical models.
""")

md(r"""
## 11. Viva preparation — questions and answers

**Q1. What is the chain rule in language modeling?**  
It expresses a sequence probability as the product of each word's probability conditioned on all previous words.

**Q2. What is the Markov assumption?**  
It assumes that the next word depends only on a limited number of preceding words rather than the entire history.

**Q3. Why do higher-order n-grams suffer from sparsity?**  
Longer contexts occur less frequently, so many possible context-word combinations are unseen.

**Q4. Why is smoothing needed?**  
Without smoothing, unseen word-context pairs receive zero probability and can make test perplexity infinite.

**Q5. What does perplexity measure?**  
It measures how well a probabilistic language model predicts a test sequence; lower is better under comparable evaluation conditions.

**Q6. What is the difference between Top-1 and Top-5 accuracy?**  
Top-1 checks the highest-ranked prediction; Top-5 checks whether the correct word appears among the five highest-ranked predictions.

**Q7. Why use an UNK token?**  
It maps rare or unseen words to a shared token, limiting vocabulary growth and helping address sparsity.

**Q8. Why should vocabulary be fitted only on training data?**  
To prevent information from validation or test data from influencing model construction.

**Q9. Does lower perplexity always mean higher accuracy?**  
No. They measure different aspects of prediction quality.

**Q10. What was the result of the UNK-threshold ablation?**  
Threshold 5 reduced vocabulary size and test perplexity compared with the threshold-2 baseline in this experiment.
""")

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3"
    },
    "language_info": {
        "name": "python",
        "version": "3.11"
    }
}

output = Path("notebooks") / "02_statistical_language_models.ipynb"
output.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, output)

print(f"Created: {output.resolve()}")
print(f"Total cells: {len(cells)}")
print(f"Markdown cells: {sum(c.cell_type == 'markdown' for c in cells)}")
print(f"Code cells: {sum(c.cell_type == 'code' for c in cells)}")
