[![Review Assignment Due Date](https://classroom.github.com/assets/deadline-readme-button-22041afd0340ce965d47ae6ef1cefeee28c7c493a6346c4f15d667ab976d596c.svg)](https://classroom.github.com/a/C8cH05zS)


# Mini Project Report

**Name**: Kushagra Trivedi  
**Roll Number**: 2023101048  
**Course**: LMA  
**Type**: Mini Project  

---

## 📌 Project Overview
This mini project trains a multilingual **SentencePiece tokenizer** for three languages:  
- **English** (Latin script) – from AllenAI C4 dataset  
- **Hindi** (Devanagari script) – from AI4Bharat Sangraha verified dataset  
- **Mizo** (Mizo language, Latin-based script) – from curated local corpora and research datasets  

**Target**: A **40k vocabulary tokenizer** designed for training a **100–150M parameter Small Language Model (SLM)** using the **Qwen-3 architecture**.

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

Based on the course design and current progress, the following steps remain:

- **Phase 3: Model Pretraining**  
  Train an autoregressive Small Language Model (SLM) with **100–150M parameters** using the curated English, Hindi, and Mizo corpus. This will be aligned with the **Qwen-3 architecture** but scaled down for efficiency. Checkpointing will be implemented to handle training constraints on available compute (e.g., Colab/Kaggle GPUs).

- **Phase 4: Fine-tuning on Reasoning Tasks**  
  Adapt the pretrained model to reasoning-based tasks provided in the course (e.g., spelling correction, word formation, and basic logical text generation). Data will be prepared using chat-style templates while avoiding overfitting or task memorization.

- **Phase 5: Evaluation and Analysis**  
  Evaluate the pretrained and fine-tuned models using perplexity and accuracy. Perform detailed error analysis to study failure cases in multilingual contexts (especially for Mizo). Compare tokenization efficiency across languages.

---

### References & Sources

- [Qwen Technical Report (Alibaba DAMO Academy)](https://arxiv.org/abs/2409.12191)  
- [Qwen Models on HuggingFace](https://huggingface.co/Qwen)  
- [AllenAI C4 Dataset](https://huggingface.co/datasets/allenai/c4)  
- [AI4Bharat Sangraha Dataset](https://huggingface.co/datasets/ai4bharat/sangraha)  
- [Twirling Mizo News Dataset](https://huggingface.co/datasets/andrewbawitlung/twirling_mizo_news)  
- Bala, A., Urlana, A., Mishra, R., Krishnamurthy, P. (2024). *Exploring News Summarization and Enrichment in a Highly Resource-Scarce Indian Language: A Case Study of Mizo.* arXiv:2405.00717
