import random
import json
import re
from datasets import load_dataset

# Configuration
OUTPUT_FILE = "unscramble_dataset_hindi.jsonl"
NUM_SAMPLES = 5000

def split_into_sentences(text):
    # Hindi sentence splitter using punctuation
    sentences = re.split(r'(?<=[।!?])\s+', text)
    return [s.strip() for s in sentences if len(s.strip().split()) > 2]

def scramble_sentence(sentence):
    words = sentence.split()
    scrambled = words[:]
    random.shuffle(scrambled)
    return " ".join(scrambled)

def main():
    # ✅ Stream the dataset instead of downloading whole thing
    dataset = load_dataset("ai4bharat/sangraha", data_dir="verified/hin", split="train", streaming=True)

    count = 0
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for ex in dataset:
            text = ex.get("text", "").strip()
            if not text:
                continue

            for s in split_into_sentences(text):
                scrambled = scramble_sentence(s)
                item = {
                    "category": "Sentence Structure & Syntax",
                    "prompt": f'Unscramble this sentence: "{scrambled}"',
                    "response": s
                }

                # Write to file immediately
                f.write(json.dumps(item, indent=2, ensure_ascii=False))
                f.write("\n\n")

                count += 1
                if count >= NUM_SAMPLES:
                    print(f"✅ Reached {count} samples, stopping.")
                    return

if __name__ == "__main__":
    main()
