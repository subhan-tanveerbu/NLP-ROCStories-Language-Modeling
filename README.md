# NLP Complex Computing Assignment — ROCStories

[![Python](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-red.svg)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/Hugging%20Face-Transformers-yellow.svg)](https://huggingface.co/docs/transformers)
[![Dataset](https://img.shields.io/badge/Dataset-ROCStories-green.svg)](https://huggingface.co/datasets/hamishivi/ROCStories)

A comparative study of statistical, neural, and transformer-based language models using the ROCStories dataset, focusing on next-word prediction, language modelling, contextual understanding, and model evaluation.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Dataset](#dataset)
3. [Project Structure](#project-structure)
4. [Technologies Used](#technologies-used)
5. [Preprocessing](#preprocessing)
6. [Implemented Models](#implemented-models)
7. [Experimental Results](#experimental-results)
8. [BERT Evaluation](#bert-evaluation)
9. [Setup and Installation](#setup-and-installation)
10. [Results and Outputs](#results-and-outputs)
11. [Reproducibility](#reproducibility)
12. [Limitations](#limitations)
13. [Team Members](#team-members)

## Project Overview

This project implements and compares three major approaches to language modelling:

- Statistical language models.
- Neural language models.
- Transformer-based masked language modelling.

The main objectives are to understand how different language modelling approaches learn word relationships, predict words, handle unseen contexts, and perform on a common story dataset.

### Project Components

- Text preprocessing and vocabulary construction.
- Chain Rule and N-gram language models.
- Add-k smoothing.
- FFNN, RNN, and LSTM architectures.
- Pretrained and fine-tuned DistilBERT.
- Perplexity and accuracy evaluation.
- Data sparsity experiments.
- Prediction analysis and error investigation.

## Dataset

**Dataset:** ROCStories  
**Source:** [Hugging Face — ROCStories](https://huggingface.co/datasets/hamishivi/ROCStories)

The project uses three Parquet dataset files.

| Split | Number of Stories | Percentage |
|---|---:|---:|
| Training | 78,528 | 80% |
| Validation | 9,816 | 10% |
| Testing | 9,817 | 10% |
| **Total** | **98,161** | **100%** |

The vocabulary is constructed using training data only to avoid test-data leakage.

*Note: Verify the original dataset card for licensing and attribution requirements before redistribution.*

## Project Structure

```text
NLP_ROCStories_Project/
│
├── dataset/
├── processed/
├── notebooks/
├── models/
├── results/
├── BERT_Results_Export/
├── neural cell/
├── report/
│
├── preprocess.py
├── statistical_lm.py
├── statistical_experiments.py
├── markov_experiments.py
├── neural_models.py
├── bert_model.py
├── evaluation.py
├── experiments.py
├── ablation_experiment.py
│
├── requirements.txt
├── reproducibility.md
└── README.md
```

## Technologies Used

| Technology | Purpose |
|---|---|
| Python 3.11 | Main programming language |
| NumPy and Pandas | Data processing |
| Scikit-learn | Evaluation utilities |
| PyTorch | Neural model implementation |
| Hugging Face Transformers | DistilBERT |
| Hugging Face Datasets | Dataset handling |
| NLTK | Text processing |
| Matplotlib | Result visualization |
| Jupyter Notebook | Experiments and analysis |

## Preprocessing

The preprocessing pipeline includes:

- Unicode normalization.
- HTML removal and URL handling.
- Lowercase conversion.
- Text cleaning and whitespace normalization.
- Word-level tokenization.
- Training-only vocabulary construction.
- Rare-word handling using `<UNK>`.
- Special tokens for padding, start, and end of sequences.

**Vocabulary size:** 24,068 entries, including special tokens.

The project also includes stemming and lemmatization comparison. Stopword removal is not applied to the main language modelling pipeline because grammatical and contextual information is important for word prediction.

## Implemented Models

### 1. Statistical Language Models

- Chain Rule language model.
- Bigram language model.
- Trigram language model.
- 4-gram language model.
- Add-k smoothing.

### 2. Neural Language Models

- Feedforward Neural Network (FFNN).
- Recurrent Neural Network (RNN).
- Long Short-Term Memory (LSTM).

### 3. Transformer-Based Model

- Pretrained DistilBERT zero-shot evaluation.
- Fine-tuned DistilBERT masked language modelling.
- Prediction comparison and error analysis.

**Evaluation distinction:** Statistical and neural models use left-to-right language modelling. BERT uses bidirectional masked-word prediction, so its results are reported separately rather than treated as directly equivalent causal next-word prediction.

## Experimental Results

### Statistical Model Results

The following results were obtained using the full training and evaluation setup for the statistical language models.

| Model | Smoothing | Perplexity | Top-1 Accuracy |
|---|---|---:|---:|
| Chain Rule | Add-k | 16,039.19 | 1.92% |
| Bigram | Add-k | 174.66 | 21.01% |
| Trigram | Add-k | 897.02 | 22.72% |
| 4-gram | Add-k | 4,405.19 | 17.44% |

The smoothed Bigram model achieved the lowest perplexity among the reported statistical models.

### Data Sparsity — Perplexity Comparison

The following plot shows how training-data availability affects statistical language model perplexity.

![Statistical Model Perplexity Comparison](results/E4_perplexity.png)

### Zero Probability Comparison

Unsmoothed N-gram models suffer from unseen contexts. Add-k smoothing reduces the zero-probability problem.

![Zero Probability Comparison](results/E4_zero_probability_rate.png)

### Neural Model Benchmark

Neural models were evaluated using a 10% subset of the dataset with one training epoch.

| Model | Parameters | Perplexity | Top-1 | Top-5 |
|---|---:|---:|---:|---:|
| FFNN | 4,678,020 | 193.87 | 19.04% | 37.39% |
| RNN | 4,669,956 | 169.58 | 19.87% | 38.30% |
| LSTM | 4,744,452 | 193.59 | 20.16% | 37.27% |

**Key observations:**

- RNN achieved the lowest perplexity.
- LSTM achieved the highest Top-1 accuracy.
- RNN achieved the highest Top-5 accuracy.
- FFNN had the shortest training time in this benchmark.

### Neural Training Loss Graphs

**FFNN**

![FFNN Training Loss](results/ffnn_benchmark10_loss.png)

**RNN**

![RNN Training Loss](results/rnn_benchmark10_loss.png)

**LSTM**

![LSTM Training Loss](results/lstm_benchmark10_loss.png)

*These plots represent the one-epoch benchmark. They should not be interpreted as multi-epoch convergence curves.*

## BERT Evaluation

DistilBERT was evaluated using a masked-word prediction task. The target word was masked, and predictions were restricted to the eligible project vocabulary.

### Zero-Shot vs Fine-Tuned DistilBERT

| Metric | Zero-Shot | Fine-Tuned |
|---|---:|---:|
| Test examples | 9,456 | 9,456 |
| Candidate vocabulary | 14,337 | 14,337 |
| Top-1 Accuracy | 35.98% | **46.46%** |
| Top-5 Accuracy | 62.61% | **71.61%** |

### Fine-Tuning Improvement

- Top-1 accuracy improved by **10.48 percentage points**.
- Top-5 accuracy improved by **9.00 percentage points**.

Fine-tuning was performed separately in Google Colab using a Tesla T4 GPU.

The BERT export folder contains predictions, evaluation metrics, fine-tuning history, model comparison, and error analysis.

## Setup and Installation

### Requirements

- Python 3.11
- Git
- Windows, Linux, or macOS

### 1. Clone the Repository

```bash
git clone https://github.com/subhan-tanveerbu/NLP-ROCStories-Language-Modeling.git
cd NLP-ROCStories-Language-Modeling
```

### 2. Create a Virtual Environment

**Windows PowerShell:**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Explore the Notebooks

Open the `notebooks/` directory using Jupyter Notebook or VS Code.

The repository contains the preprocessing, statistical language modelling, and neural language modelling notebooks, along with a BERT evaluation guide.

*Note: Running training scripts may retrain models. Existing experimental results are already available in the results directories.*

## Results and Outputs

| Directory | Contents |
|---|---|
| `dataset/` | Original Parquet dataset files |
| `processed/` | Processed stories, vocabulary, and statistics |
| `notebooks/` | Experiment notebooks |
| `models/` | Neural smoke-test histories |
| `results/` | Statistical and neural experiment results, CSVs, and graphs |
| `BERT_Results_Export/` | BERT predictions, metrics, and error analysis |
| `neural cell/` | Notebook visualization assets |
| `report/` | Report template and project checkpoint |

## Reproducibility

Experimental settings, hardware information, package versions, and execution details are documented in `reproducibility.md`.

- Local neural experiments used CPU-only PyTorch.
- BERT fine-tuning was performed separately using Google Colab with a Tesla T4 GPU.
- The neural benchmark used a 10% subset and one epoch.
- BERT evaluation used the same eligible test examples for zero-shot and fine-tuned comparison.

## Limitations

- Neural benchmark experiments used a limited 10% subset and one training epoch.
- Generated text samples may contain grammatical or contextual errors.
- BERT performs bidirectional masked-word prediction and is not directly equivalent to causal next-word prediction.
- The fine-tuned BERT checkpoint is not included in the exported project results.
- Local and cloud execution environments differed.

## Academic Use

This repository was developed for an NLP Complex Computing Assignment. The implementation and results are intended for academic learning, experimentation, and comparison of language modelling approaches.

## Team Members

- **Subhan Tanveer** — 01-136242-041
- **Nabeeha Asif** — 01-135242-031

---

**Project:** NLP Complex Computing Assignment — ROCStories  
**Repository:** [NLP-ROCStories-Language-Modeling](https://github.com/subhan-tanveerbu/NLP-ROCStories-Language-Modeling)
