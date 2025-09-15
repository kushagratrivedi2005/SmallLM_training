import os
from datasets import load_dataset
import tiktoken

# Output directories
os.makedirs("data/english", exist_ok=True)
os.makedirs("data/hindi", exist_ok=True)

# Tokenizer (use GPT-2 tokenizer for approximation, works for Hindi too)
enc = tiktoken.get_encoding("gpt2")

# Target token counts
ENGLISH_TOKENS_TARGET = 1_500_000_000   # 1.5B
HINDI_TOKENS_TARGET   = 1_200_000_000   # 1.2B

def stream_and_save_english():
    print(f"📚 Streaming English texts from allenai/c4 until {ENGLISH_TOKENS_TARGET:,} tokens...")
    dataset = load_dataset("allenai/c4", "en", split="train", streaming=True)
    
    token_count = 0
    file_index = 0
    fout = open(f"data/english/english_{file_index}.txt", "w", encoding="utf-8")

    for i, example in enumerate(dataset):
        text = example.get("text", "").strip()
        if not (20 < len(text) < 10000):
            continue
        
        tokens = enc.encode(text)
        token_count += len(tokens)

        fout.write(text.replace("\n", " ") + "\n")

        if token_count >= (file_index + 1) * 100_000_000:  # rotate files every ~100M tokens
            fout.close()
            file_index += 1
            fout = open(f"data/english/english_{file_index}.txt", "w", encoding="utf-8")

        if token_count >= ENGLISH_TOKENS_TARGET:
            break

        if i % 10_000 == 0 and i > 0:
            print(f"  Processed {i:,} examples... Collected {token_count:,} tokens.")

    fout.close()
    print(f"✅ Finished English: {token_count:,} tokens")


def stream_and_save_hindi():
    print(f"📚 Streaming Hindi texts from ai4bharat/sangraha until {HINDI_TOKENS_TARGET:,} tokens...")
    dataset = load_dataset("ai4bharat/sangraha", "verified", split="hin", streaming=True)
    
    token_count = 0
    file_index = 0
    fout = open(f"data/hindi/hindi_{file_index}.txt", "w", encoding="utf-8")

    for i, example in enumerate(dataset):
        text = example.get("text", "").strip()
        if not (15 < len(text) < 10000):
            continue
        
        tokens = enc.encode(text)
        token_count += len(tokens)

        fout.write(text.replace("\n", " ") + "\n")

        if token_count >= (file_index + 1) * 100_000_000:  # rotate files every ~100M tokens
            fout.close()
            file_index += 1
            fout = open(f"data/hindi/hindi_{file_index}.txt", "w", encoding="utf-8")

        if token_count >= HINDI_TOKENS_TARGET:
            break

        if i % 5000 == 0 and i > 0:
            print(f"  Processed {i:,} examples... Collected {token_count:,} tokens.")

    fout.close()
    print(f"✅ Finished Hindi: {token_count:,} tokens")


if __name__ == "__main__":
    stream_and_save_english()
    stream_and_save_hindi()
