# NLP Complex Computing Assignment — ROCStories

## Project Overview

This project implements and compares statistical and neural language models using the ROCStories dataset. The objective is to study language modelling, next-word prediction, model performance, and contextual understanding.

The project includes:
- Text preprocessing and vocabulary construction.
- Statistical language models.
- Feedforward Neural Network (FFNN).
- Recurrent Neural Network (RNN).
- Long Short-Term Memory (LSTM).
- BERT zero-shot and fine-tuned masked language modelling.
- Model evaluation, comparison, and error analysis.

## Dataset

Dataset: ROCStories  
Source: [Hugging Face — ROCStories](https://huggingface.co/datasets/hamishivi/ROCStories)

The project uses three Parquet files:
- `train-00000-of-00001.parquet`
- `validation-00000-of-00001.parquet`
- `test-00000-of-00001.parquet`

Total stories: 98,161.

The dataset was divided into:
- Training: 78,528 stories (80%)
- Validation: 9,816 stories (10%)
- Testing: 9,817 stories (10%)

Verify the original dataset card for licensing and attribution requirements before redistribution.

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

- Python 3.11
- NumPy and Pandas
- Scikit-learn
- PyTorch
- Hugging Face Transformers
- Hugging Face Datasets
- NLTK
- Matplotlib
- Jupyter Notebook

## Preprocessing

The preprocessing pipeline includes:
- Unicode normalization.
- HTML and URL handling.
- Lowercase conversion.
- Text cleaning and whitespace normalization.
- Word-level tokenization.
- Training-only vocabulary construction.
- Rare-word handling using an `<UNK>` token.
- Special tokens for padding, start, and end of sequences.

The vocabulary contains 24,068 entries, including special tokens.

## Implemented Models

### Statistical Models
- Chain Rule language model.
- Bigram language model.
- Trigram language model.
- 4-gram language model.
- Add-k smoothing.

### Neural Models
- FFNN.
- RNN.
- LSTM.

### BERT
- Pretrained DistilBERT zero-shot evaluation.
- Fine-tuned DistilBERT masked language modelling.
- Prediction comparison and error analysis.

**Note:** BERT performs bidirectional masked-word prediction, whereas the statistical and neural language models use left-to-right language modelling. Their evaluation protocols are therefore reported separately.

## Evaluation

The project evaluates models using:
- Perplexity.
- Top-1 accuracy.
- Top-5 accuracy.
- Zero-probability rate for statistical models.
- Training and evaluation time.
- Loss curves.
- Prediction and error analysis.

## Key Experimental Findings

- The smoothed Bigram model achieved a perplexity of approximately 174.66.
- RNN achieved the lowest perplexity among the neural benchmark models (169.58).
- LSTM achieved the highest neural Top-1 accuracy (20.16%).
- Fine-tuned DistilBERT improved Top-1 accuracy from 35.98% to 46.46%.
- Fine-tuned DistilBERT improved Top-5 accuracy from 62.61% to 71.61%.

Neural benchmark results were obtained using a 10% subset and one training epoch. BERT results were obtained separately using the Colab evaluation setup.

## Setup

Create and activate a Python 3.11 virtual environment:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Results and Outputs

The `results/` directory contains:
- Statistical experiment CSV files.
- Data-sparsity experiment results.
- Markov experiment outputs.
- Neural benchmark results.
- Neural training histories.
- Loss plots.
- Generated text samples.

The `BERT_Results_Export/` directory contains:
- Zero-shot predictions and metrics.
- Fine-tuned predictions and metrics.
- Model comparison results.
- Fine-tuning history.
- Error analysis files.

The `processed/` directory contains processed datasets, vocabulary, statistics, and preprocessing comparison files.

## Reproducibility

Experimental settings, hardware information, package versions, and execution details are documented in `reproducibility.md`.

Local neural experiments used a CPU-only PyTorch installation. BERT fine-tuning was performed separately using Google Colab with a Tesla T4 GPU.

## Limitations

- Neural benchmark experiments used a limited 10% subset and one epoch.
- Generated text samples may contain grammatical or contextual errors.
- BERT uses bidirectional masked-word prediction and is not directly equivalent to causal next-word prediction.
- The fine-tuned BERT checkpoint is not included in the exported project results.
- Hardware and execution environments differed between local experiments and Google Colab.

## Academic Use

This repository was developed for an NLP Complex Computing Assignment. The implementation and results are intended for academic learning, experimentation, and comparison of language modelling approaches.
