# Reproducibility Sheet

## 1. Project Information

- Project: NLP Language Modelling Using ROCStories
- Assignment: Complex Computing Assignment
- Random seed: 42
- Python version: 3.11.4

## 2. Dataset and Splitting

- Dataset: ROCStories
- Total stories: 98,161
- Training set: 78,528 (80%)
- Validation set: 9,816 (10%)
- Test set: 9,817 (10%)
- Data splitting: 80/10/10
- Vocabulary fitting: Training data only
- Rare-word threshold: 2
- Vocabulary size: 24,068 entries, including special tokens

## 3. Preprocessing Configuration

- Unicode normalization: NFKC
- HTML content removal
- URL handling using a URL token
- Lowercase conversion
- Whitespace normalization
- Word-level tokenization
- Special tokens: `<PAD>`, `<UNK>`, `<s>`, `</s>`
- Stopword removal: Not applied to preserve grammatical context
- Stemming and lemmatization: Compared separately

## 4. Statistical Language Models

Implemented models:
- Chain Rule
- Bigram
- Trigram
- 4-gram

Configuration:
- Implementation: Python collections.Counter
- Smoothing: Add-k
- Add-k value: 0.1
- Evaluation: Perplexity, zero-probability rate, Top-1 and Top-5 accuracy
- Data sparsity experiments: 10%, 25%, 50%, and 100% training fractions

## 5. Neural Language Models

Architectures:
- Feedforward Neural Network (FFNN)
- Recurrent Neural Network (RNN)
- Long Short-Term Memory (LSTM)

Configuration:
- Context window for FFNN: 4
- Optimizer: Adam
- Loss function: Cross Entropy
- Gradient clipping for RNN/LSTM: Maximum norm 1.0
- Dropout and early stopping: Used in neural training implementation
- Benchmark training: One epoch
- Benchmark dataset limit: 7,852 stories per split
- Neural benchmark: 10% subset

## 6. BERT Configuration

- Model: DistilBERT (distilbert/distilbert-base-uncased)
- Task: Masked language modelling
- Maximum sequence length: 128
- MLM masking probability: 0.15
- Batch size: 16
- Learning rate: 5e-5
- Weight decay: 0.01
- Gradient clipping: 1.0
- Fine-tuning epochs: 2
- Training data: Training split only
- Validation data: Used for validation
- Test data: Independent evaluation set
- Evaluation: Last-token single-WordPiece candidates

BERT uses bidirectional context and is evaluated separately from causal language models.

## 7. Hardware and Execution Environments

### Local Environment

- CPU: AMD Ryzen 5 2600 Six-Core Processor
- RAM: 15.93 GB
- GPU: NVIDIA GeForce GTX 1060 (3 GB)
- PyTorch CUDA availability: False
- PyTorch execution: CPU

### Google Colab Environment

- GPU: NVIDIA Tesla T4
- Used for BERT fine-tuning and evaluation.

## 8. Local Package Versions

| Package | Version |
|---|---|
| Python | 3.11.4 |
| NumPy | 2.4.6 |
| Pandas | 3.1.2 |
| Scikit-learn | 1.9.1 |
| PyTorch | 2.15.0 |
| Matplotlib | 3.11.2 |
| Transformers | 5.26.0 |
| Datasets | 5.2.0 |
| Accelerate | 1.16.0 |
| PyArrow | 26.0.1 |
| NLTK | 3.10.4 |

The complete local package list is saved in `results/package_versions.txt`.

## 9. Important Result Files

### Processed Data
- `processed/train.jsonl`
- `processed/validation.jsonl`
- `processed/test.jsonl`
- `processed/vocab.json`
- `processed/statistics.json`

### Statistical Results
- `results/E1_E2_E3_E5.csv`
- `results/E4_data_sparsity.csv`
- `results/E5_markov_results.json`
- `results/ablation_threshold_comparison.csv`

### Neural Results
- `results/neural_benchmark10_results.csv`
- `results/neural_smoke_results.csv`
- Neural training histories and loss plots

### BERT Results
- `BERT_Results_Export/zero_shot_results.json`
- `BERT_Results_Export/finetuned_results.json`
- `BERT_Results_Export/bert_model_comparison.csv`
- `BERT_Results_Export/bert_error_analysis.csv`

## 10. Reproducibility Notes

- Local PyTorch is CPU-only; the local GTX 1060 was not used for PyTorch training.
- BERT fine-tuning was performed separately in Google Colab.
- Neural benchmark metrics are based on a limited subset and one epoch.
- The fine-tuned BERT checkpoint is not included in the result export.
- Existing experiment outputs should be used for reporting; avoid unintentionally rerunning training scripts.
