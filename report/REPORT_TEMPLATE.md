# End-to-End NLP Language Modelling on ROCStories

**Student:** [Name]  
**Course:** Natural Language Processing  
**Dataset:** ROCStories — https://huggingface.co/datasets/hamishivi/ROCStories  
**Licence:** CC-BY-4.0 (confirm against the dataset card at submission time)

## Abstract
[Write 150–200 words after experiments. Include measured best model and scores.]

## 1. Introduction
Explain sentence probability and compare count-based and neural approaches.

## 2. Dataset
Describe source, licence, story count, sentence count, token count, vocabulary size, suitability and two risks (story-domain bias; short/simple narrative style).

## 3. Preprocessing
Include before/after examples for cleaning, normalization, segmentation, tokenization, stopword experiment, stemming/lemmatization, rare words/OOV, sentence markers, split and encoding. Add statistics and rank-frequency plot. Report 80/10/10 seed and vocabulary-fit protocol. Include the Bigram ablation table (lowercase vs case-preserving or UNK threshold 1 vs 5).

## 4. Statistical Language Models
Explain full-history Chain Rule, Markov orders 1–3, add-one/add-k smoothing, interpolation/backoff. Include hand calculations and Markov two-step forecast.

### Experiments
E1 perplexity; E2 zero-probability rate; E3 top-1/top-5; E4 10/25/50/100% data sparsity; E5 distinct context counts. Include two test examples where longer context helps and two where it does not. Answer all four assignment questions.

## 5. Neural Models
For FFNN, RNN and LSTM report architecture, parameters, training time, test perplexity, loss curves, dropout, early stopping, gradient clipping, long-range experiment and five generated samples per model.

## 6. BERT
Describe DistilBERT/BERT, zero-shot masked-last-word evaluation, filtered test count, fine-tuning settings, top-1/top-5 before and after, fair comparison, long-range test, 10 wrong predictions grouped by error type, model size/time/memory. State BERT sees right context and therefore has an advantage.

## 7. Unified Comparison
Insert the completed master results table. Discuss best model, LSTM crossover point and BERT cost-benefit.

## 8. Ethics and Limitations
Discuss narrative-domain and representation bias in ROCStories; possible bias inherited from pretrained BERT; mitigation and data privacy considerations.

## 9. Conclusion
[Use measured evidence only.]

## References
Cite ROCStories dataset card, BERT/DistilBERT model card, relevant papers and any adapted code. Disclose AI assistance according to course policy.

---
**Do not submit this template with blank fields.** Add actual outputs from your run; no experimental scores have been invented.
