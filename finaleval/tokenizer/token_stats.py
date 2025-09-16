import sentencepiece as spm
from collections import Counter
import numpy as np
import matplotlib.pyplot as plt
import os
import time
import random

# ---------------- CONFIG ----------------
MODEL_FILE = "multilingual_tokenizer.model"
VOCAB_FILE = "multilingual_tokenizer.vocab"
CORPUS_FILES = {
    "English": "/Users/hellgamerhell/Downloads/Mini Project LMA/kushagra/output/english_train.txt",
    "Hindi": "/Users/hellgamerhell/Downloads/Mini Project LMA/kushagra/output/hindi_train.txt",
    "Mizo": "/Users/hellgamerhell/Downloads/Mini Project LMA/kushagra/output/mizo_train.txt"
}
# Analysis limits to prevent hanging
MAX_LINES_PER_LANG = 100000  # Limit analysis to first N lines
PROGRESS_INTERVAL = 5000     # Show progress every N lines
# ----------------------------------------

def analyze_corpus(sp, corpus_file, lang_name, sample_words=10000):
    """Stream a large corpus file line by line and compute stats."""
    token_counts = Counter()
    total_tokens = 0
    unk_count = 0
    line_count = 0
    word_lengths = []
    
    # Get file size for progress reporting
    file_size = os.path.getsize(corpus_file)
    start_time = time.time()
    
    print(f"\nAnalyzing {lang_name} corpus ({file_size/1024/1024:.1f} MB)...")

    with open(corpus_file, "r", encoding="utf-8") as f:
        # Sample ~5% of lines for large files to speed up analysis
        sampling_rate = 0.05 if file_size > 100*1024*1024 else 1.0
        
        for line in f:
            line_count += 1
            
            # Progress reporting
            if line_count % PROGRESS_INTERVAL == 0:
                elapsed = time.time() - start_time
                print(f"  Processing {lang_name}: {line_count:,} lines, {elapsed:.1f} sec elapsed")
            
            # Stop after processing max lines
            if line_count > MAX_LINES_PER_LANG:
                print(f"  Reached {MAX_LINES_PER_LANG:,} line limit for {lang_name}")
                break
                
            # Skip some lines for very large files
            if sampling_rate < 1.0 and random.random() > sampling_rate:
                continue
                
            line = line.strip()
            if not line:
                continue

            tokens = sp.encode(line, out_type=str)
            token_counts.update(tokens)
            total_tokens += len(tokens)
            unk_count += tokens.count("<unk>")

            # Sample word-level segmentation stats (limited sample size)
            if len(word_lengths) < sample_words and line_count % 100 == 0:
                # Take only a few words from each sampled line
                for word in line.split()[:5]:  
                    word_lengths.append(len(sp.encode(word, out_type=str)))
                    if len(word_lengths) >= sample_words:
                        break

    # Calculate final stats
    stats = {
        "lang": lang_name,
        "lines": line_count,
        "total_tokens": total_tokens,
        "unique_tokens": len(token_counts),
        "unk_count": unk_count,
        "oov_rate": (unk_count / total_tokens) if total_tokens > 0 else 0,
        "avg_tokens_per_word": np.mean(word_lengths) if word_lengths else 0,
        "top_tokens": token_counts.most_common(10)
    }
    return stats, token_counts


def main():
    print("Loading SentencePiece model...")
    sp = spm.SentencePieceProcessor()
    sp.load(MODEL_FILE)

    # Vocabulary stats
    vocab_size = sp.get_piece_size()
    print("="*70)
    print("📌 Vocabulary Statistics")
    print("Vocabulary size:", vocab_size)

    with open(VOCAB_FILE, "r", encoding="utf-8") as f:
        vocab_lines = [next(f).strip() for _ in range(10)]
    print("First 10 vocab entries:", vocab_lines)
    print("="*70)

    # Language-wise analysis
    all_token_counts = Counter()
    for lang, file in CORPUS_FILES.items():
        if not os.path.exists(file):
            print(f"Warning: File not found - {file}")
            continue
            
        try:
            stats, token_counts = analyze_corpus(sp, file, lang)
            all_token_counts.update(token_counts)

            print(f"\n📌 {lang} Corpus Stats")
            print("-" * 50)
            print("Total lines processed:", stats["lines"])
            print("Total tokens:", stats["total_tokens"])
            print("Unique tokens in corpus:", stats["unique_tokens"])
            print("OOV count:", stats["unk_count"])
            print("OOV rate: {:.4f}".format(stats["oov_rate"]))
            print("Avg tokens per word (sampled): {:.2f}".format(stats["avg_tokens_per_word"]))
            print("Top 10 tokens:")
            for tok, cnt in stats["top_tokens"]:
                print(f"   {tok:15s} {cnt}")
        except Exception as e:
            print(f"Error processing {lang} corpus: {e}")

    # Combined token distribution (top-100)
    counts = [c for _, c in all_token_counts.most_common(100)]
    if counts:
        plt.figure(figsize=(8,4))
        plt.plot(counts)
        plt.title("Top-100 Token Frequency Distribution (All Languages)")
        plt.xlabel("Token Rank")
        plt.ylabel("Frequency")
        plt.tight_layout()
        plt.savefig("token_distribution.png")
        print("\nToken distribution plot saved to 'token_distribution.png'")
        plt.show()


if __name__ == "__main__":
    main()