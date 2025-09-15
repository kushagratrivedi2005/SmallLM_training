import random
import json
import re
from datasets import load_dataset

# Configuration
OUTPUT_FILE = "unscramble_dataset.jsonl"
NUM_SAMPLES = 5000

def split_into_sentences(text):
    # Basic sentence splitter using regex
    sentences = re.split(r'(?<=[.!?])\s+', text)
    return [s.strip() for s in sentences if len(s.strip().split()) > 2]

def scramble_sentence(sentence):
    words = sentence.split()
    scrambled = words[:]
    random.shuffle(scrambled)
    return " ".join(scrambled)

def main():
    dataset = load_dataset("HuggingFaceFW/fineweb", 
                           name="CC-MAIN-2024-10", 
                           split="train", 
                           streaming=True)

    samples = []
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
            samples.append(item)
            if len(samples) >= NUM_SAMPLES:
                break
        if len(samples) >= NUM_SAMPLES:
            break

    # Save in JSON Lines with pretty formatting
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for item in samples:
            f.write("{\n")
            f.write(f'  "category": "{item["category"]}",\n')
            f.write(f'  "prompt": "{item["prompt"]}",\n')
            f.write(f'  "response": "{item["response"]}"\n')
            f.write("}\n\n")

    print(f"✅ Generated {len(samples)} samples and saved to {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
