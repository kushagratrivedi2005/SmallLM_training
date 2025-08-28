# Data Sources for Multilingual Language Analysis Project

## Mizo Language Resources

### Research Paper:
Abhinaba Bala, Ashok Urlana, Rahul Mishra, Parameswari Krishnamurthy. (2024). "Exploring News Summarization and Enrichment in a Highly Resource-Scarce Indian Language: A Case Study of Mizo."
arXiv:2405.00717 [cs.CL]
DOI: https://doi.org/10.48550/arXiv.2405.00717

### Dataset Access:
- Google Drive: https://drive.google.com/drive/folders/1-7LDUFnB-IuaCUb_eVXDCCnoz1RvXPCs

### Twirling Mizo News Dataset:
```python
from datasets import load_dataset

twirling_mizo_news_train = load_dataset("andrewbawitlung/twirling_mizo_news", split="train")
twirling_mizo_news_test = load_dataset("andrewbawitlung/twirling_mizo_news", split="test")
```

### Citation:
Bawitlung, A., Dash, S. K., Lalramhluna, R., & Gelbukh, A. (2023). An Approach to Mizo Language News Classification Using Machine Learning. In International Conference on Data Science and Network Engineering (pp. 165-180). Springer.

## Hindi Language Resources

### AI4Bharat Sangraha Dataset:
```python
dataset = load_dataset("ai4bharat/sangraha", "verified", split="hin", streaming=True)
```

## English Language Resources

### AllenAI C4 Dataset:
```python
# Stream English data from AllenAI C4
print(f"📚 Loading {limit:,} English texts...")
dataset = load_dataset("allenai/c4", "en", split="train", streaming=True)
```