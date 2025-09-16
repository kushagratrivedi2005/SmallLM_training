[![Review Assignment Due Date](https://classroom.github.com/assets/deadline-readme-button-22041afd0340ce965d47ae6ef1cefeee28c7c493a6346c4f15d667ab976d596c.svg)](https://classroom.github.com/a/C8cH05zS)


# Multilingual Small Language Model (SLM) - Final Report

**Name**: Kushagra Trivedi  
**Roll Number**: 2023101048  
**Course**: LMA  
**Type**: Mini Project - Final Evaluation  

---

## 📌 Project Overview
This project implements a complete pipeline for training a multilingual **Small Language Model (SLM)** for three languages:  
- **English** (Latin script) – from AllenAI C4 dataset  
- **Hindi** (Devanagari script) – from AI4Bharat Sangraha verified dataset  
- **Mizo** (Mizo language, Latin-based script) – from curated local corpora and research datasets  

**Completed Phases**:
1. **Tokenizer Training**: 40k vocabulary SentencePiece tokenizer
2. **Model Pretraining**: 150M parameter Qwen-3 architecture SLM
3. **Fine-tuning**: Reasoning task adaptation with logical datasets
4. **Evaluation**: Comprehensive analysis of model performance across languages

## 🎯 Final Report Structure

### Approach & Methodology
- **Tokenizer Design**: Multilingual SentencePiece with balanced vocabulary distribution
- **Model Architecture**: Qwen-3 inspired transformer with 150M parameters
- **Training Strategy**: Streaming multilingual pretraining followed by task-specific fine-tuning
- **Evaluation Framework**: Perplexity, BLEU scores, accuracy metrics, and error analysis

### Experiments Conducted
1. **Multilingual Tokenizer Training**: 40k vocabulary across English, Hindi, Mizo
2. **Model Pretraining**: 2.8B tokens processed with hybrid optimization
3. **Fine-tuning Experiments**: Reasoning tasks with logical datasets
4. **Comprehensive Evaluation**: Cross-linguistic performance analysis

---

## 📁 Project Directory Structure

```
finaleval/
├── data collection and preprocessing/
│   ├── sources.md                    # Data source documentation
│   └── report.md                     # Data preprocessing report
├── tokenizer/
│   ├── token_stats.txt              # Tokenizer analysis results
│   └── multilingual_tokenizer.model # Trained SentencePiece model
├── Model pretraining/
│   ├── lma_training_log.txt         # Training logs and metrics
│   └── model.txt                    # Model configuration details
├── fine tuning/
│   ├── finetune_train.txt           # Fine-tuning training logs
│   └── finetunedataset.txt          # Fine-tuning dataset information
├── Evaluation/
│   └── evaluation_results/
│       └── evaluation_report.txt    # Comprehensive evaluation results
└── LMA mini project.pdf             # Final report document
```

## 🔗 External Resources

### Model Checkpoints
- **Pretrained & Fine-tuned Models**: [Google Drive Link](https://drive.google.com/file/d/1k9t0zTnOPld-mIyZ8FwC_K2L8iNWb-gl/view?usp=drive_link)
  - Contains best.pt (pretrained model)
  - Contains best_model_finetuned.pt (fine-tuned model)
  - Contains checkpoint backups and training states

### Training Data
- **Preprocessed Training Corpora**: [Google Drive Link](https://drive.google.com/file/d/1F48RwECLVbSdZmsF-UbPsEXCI2G2JWTX/view?usp=drive_link)
  - English training data (output/english_train.txt)
  - Hindi training data (output/hindi_train.txt)
  - Mizo training data (output/mizo_train.txt)
  - Validation and test splits for all languages

---

## 📋 Final Evaluation Results

### Model Performance Summary
- **Pretrained Model**: 150M parameters, trained on 2.8B tokens
- **English Test Perplexity**: 89.47
- **Hindi Test Perplexity**: 26.40
- **Mizo Test Perplexity**: 74.99
- **Fine-tuned Model BLEU Score**: 0.0211 (improved from 0.0034)
- **Character Error Rate**: 1.3537 (fine-tuned) vs 8.0015 (pretrained)

### Key Findings
- Hindi shows the best perplexity performance among the three languages
- Fine-tuning significantly improved generation quality and reduced character errors
- The model demonstrates cross-lingual understanding capabilities
- Error analysis reveals common patterns in generation failures

---

## ⚙️ Configuration
- **Model**: SentencePiece (BPE)  
- **Vocabulary size**: 40,000  
- **Character coverage**: 99.95%  
- **Training ratio**: ~50% English, ~40% Hindi, ~10% Mizo  
- **Streaming**: Enabled (no large downloads, efficient training)  
- **Special tokens**: `<pad>, <unk>, <bos>, <eos>, <mask>`  

---

## 📊 Training Data Summary (Balanced)
  English: 292,556  
  Hindi:   250,000  
  Mizo:    67,282  
  **Total: 609,838**

---

## 🔎 Tokenizer Analysis

### SentencePiece Model Details

#### Rationale for Model Parameters

For this multilingual task, the SentencePiece tokenizer was trained with the following considerations:

- **Vocabulary Size (40,000 tokens):** Balanced to cover three languages (English, Hindi, Mizo) while keeping the tokenizer efficient for downstream small language model training.  
- **Model Type:** The BPE (Byte Pair Encoding) algorithm was selected for its effectiveness in handling diverse scripts and capturing subword-level information across morphologically rich languages.  
- **Character Coverage:** Set high (99.95%) to ensure rare characters from all three languages are included, preventing loss of information.  
- **Input Sentence Size:** ~600k sentences sampled from the combined dataset ensured the tokenizer generalizes well and does not overfit to one language.  

The multilingual SentencePiece model (`multilingual_tokenizer.model`) has a vocabulary of **40,000 tokens**.

---

#### Vocabulary Distribution by Language

| Category | Count | Percentage | Description |
|----------|-------|------------|-------------|
| **English** | ~24,000 | ~60% | Latin script tokens (C4 dataset) |
| **Hindi** | ~11,000 | ~27–28% | Devanagari script tokens |
| **Mizo** | ~2,800 | ~7% | Latin script tokens with Mizo-specific patterns |
| **Numbers** | ~1,000 | ~2–3% | Numeric tokens |
| **Punctuation** | ~1,200 | ~3% | Punctuation marks and symbols |
| **Control/Special** | 260 | 0.65% | Special tokens (pad/unk/bos/eos/mask + byte tokens) |
| **Other** | Remaining | ~3% | Miscellaneous and rare tokens |

*(Exact counts will vary slightly depending on tokenizer output, but ratios reflect balanced design)*

---

#### Token Examples by Category

- **English**: `▁the`, `▁to`, `▁and`, `▁of`, `▁is`  
- **Hindi**: `▁के`, `▁में`, `▁है`, `▁की`, `▁को`  
- **Mizo**: `▁chhuah`, `▁tawng`, `▁a`, `▁kan`, `▁thiam`  
- **Numbers**: `▁5`, `▁2`, `▁10`, `▁1`, `▁3`  
- **Punctuation**: `.`, `,`, `-`, `।`, `'`  

---

#### Compression Efficiency

The tokenizer's compression efficiency was tested on held-out samples from each language, measuring **characters per token**:

| Language | Compression Ratio |
|----------|-------------------|
| **English** | ~4.6 chars/token |
| **Hindi**   | ~4.0 chars/token |
| **Mizo**    | ~3.8 chars/token |

---

## 📚 Data Sources for Multilingual Language Analysis Project

### Mizo Language Resources

**Research Paper**  
Abhinaba Bala, Ashok Urlana, Rahul Mishra, Parameswari Krishnamurthy. (2024).  
*"Exploring News Summarization and Enrichment in a Highly Resource-Scarce Indian Language: A Case Study of Mizo."*  
arXiv:2405.00717 [cs.CL]  
DOI: [10.48550/arXiv.2405.00717](https://doi.org/10.48550/arXiv.2405.00717)  

**Dataset Access:**  
- Google Drive: [Mizo dataset link](https://drive.google.com/drive/folders/1-7LDUFnB-IuaCUb_eVXDCCnoz1RvXPCs)  

**Twirling Mizo News Dataset (HuggingFace):**
```python
from datasets import load_dataset

twirling_mizo_news_train = load_dataset("andrewbawitlung/twirling_mizo_news", split="train")
twirling_mizo_news_test = load_dataset("andrewbawitlung/twirling_mizo_news", split="test")
```

**Citation:**  
Bawitlung, A., Dash, S. K., Lalramhluna, R., & Gelbukh, A. (2023).  
An Approach to Mizo Language News Classification Using Machine Learning.  
In International Conference on Data Science and Network Engineering (pp. 165-180). Springer.

### Hindi Language Resources

**AI4Bharat Sangraha Dataset (Verified):**
```python
from datasets import load_dataset
dataset = load_dataset("ai4bharat/sangraha", "verified", split="hin", streaming=True)
```

### English Language Resources

**AllenAI C4 Dataset (English):**
```python
from datasets import load_dataset
dataset = load_dataset("allenai/c4", "en", split="train", streaming=True)
```

## ✅ Outcome

- Trained multilingual tokenizer: `multilingual_tokenizer.model`
- Vocabulary size: 40,000 tokens
- Balanced token coverage across English, Hindi, Mizo
- Efficient compression ratios across scripts
- Ready for integration into Qwen-3 based 100–150M SLM

## Future Work

Based on the comprehensive evaluation results, potential areas for improvement include:

- **Enhanced Fine-tuning**: Experiment with different fine-tuning strategies and learning rates
- **Cross-lingual Transfer**: Investigate knowledge transfer between languages
- **Error Pattern Analysis**: Deeper analysis of generation failure modes
- **Vocabulary Optimization**: Further optimize tokenizer vocabulary distribution
- **Task-specific Adaptation**: Explore adaptation to other reasoning tasks

---

## 📚 Data Sources Documentation

This project utilizes carefully curated multilingual datasets from verified sources. Detailed information about data collection, preprocessing, and source attribution can be found in the `finaleval/data collection and preprocessing/sources.md` file.

### Data Source Summary
- **English**: AllenAI C4 dataset (streaming)
- **Hindi**: AI4Bharat Sangraha verified dataset  
- **Mizo**: Research datasets and curated corpora from academic sources

All data preprocessing steps, filtering criteria, and quality assurance measures are documented in the evaluation folder.

---

### References & Sources

- [Qwen Technical Report (Alibaba DAMO Academy)](https://arxiv.org/abs/2409.12191)  
- [Qwen Models on HuggingFace](https://huggingface.co/Qwen)  
- [AllenAI C4 Dataset](https://huggingface.co/datasets/allenai/c4)  
- [AI4Bharat Sangraha Dataset](https://huggingface.co/datasets/ai4bharat/sangraha)  
- [Twirling Mizo News Dataset](https://huggingface.co/datasets/andrewbawitlung/twirling_mizo_news)  
- Bala, A., Urlana, A., Mishra, R., Krishnamurthy, P. (2024). *Exploring News Summarization and Enrichment in a Highly Resource-Scarce Indian Language: A Case Study of Mizo.* arXiv:2405.00717
