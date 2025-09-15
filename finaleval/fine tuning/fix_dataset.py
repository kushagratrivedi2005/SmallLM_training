import re

INPUT_FILE = "unscramble_dataset.jsonl"
OUTPUT_FILE = "unscramble_dataset_fixed.jsonl"

def fix_prompts(text: str) -> str:
    # First: escape the opening quote after "sentence: "
    text = re.sub(
        r'("prompt":\s*"Unscramble this sentence: )"',
        r'\1\"',
        text
    )
    # Second: escape the final quote before the comma
    text = re.sub(
        r'"",(\s*)',
        r'\"",\1',
        text
    )
    return text

def main():
    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        data = f.read()

    fixed_data = fix_prompts(data)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        f.write(fixed_data)

    print(f"✅ Fixed prompts written to {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
