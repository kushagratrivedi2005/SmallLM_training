import os
import sys

# --- Configuration ---
# The directory where your language files are located.
# This should be relative to where you run the script.
DATA_DIR = "output"

# The languages and data splits to process.
LANGUAGES = ["english", "hindi", "mizo"]
SPLITS = ["train", "val", "test"]
# -------------------

def count_tokens_in_file(filepath):
    """
    Opens a file and counts the total number of whitespace-separated tokens.
    
    Args:
        filepath (str): The full path to the text file.
        
    Returns:
        int: The total number of tokens in the file, or 0 if the file is not found.
    """
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            token_count = 0
            for line in f:
                # .split() without arguments splits on any whitespace and handles multiple spaces
                tokens = line.split()
                token_count += len(tokens)
        return token_count
    except FileNotFoundError:
        print(f"⚠️  Warning: File not found at '{filepath}'. Skipping.", file=sys.stderr)
        return 0
    except Exception as e:
        print(f"❌ Error processing file '{filepath}': {e}", file=sys.stderr)
        return 0

def main():
    """
    Main function to iterate through languages and splits, count tokens,
    and print a summary report.
    """
    print("📊 Starting token count analysis...")
    print(f"   Looking in directory: '{DATA_DIR}/'")
    print("-" * 40)

    # A dictionary to store all the results
    # e.g., {'english': {'train': 100, 'val': 20, 'test': 20, 'total': 140}}
    results = {}

    # Iterate over each language
    for lang in LANGUAGES:
        results[lang] = {}
        lang_total = 0
        
        # Iterate over each split (train, val, test)
        for split in SPLITS:
            # Construct the filename, e.g., "english_train.txt"
            filename = f"{lang}_{split}.txt"
            # Construct the full path, e.g., "output/english_train.txt"
            filepath = os.path.join(DATA_DIR, filename)
            
            # Count the tokens and store the result
            count = count_tokens_in_file(filepath)
            results[lang][split] = count
            lang_total += count
            
        results[lang]['total'] = lang_total

    # --- Print the final report ---
    print("\n✅ Analysis Complete. Here is the summary:\n")
    
    grand_total = 0
    for lang, counts in results.items():
        print(f"Language: {lang.capitalize()}")
        print("--------------------")
        # Using f-string formatting to align output and add commas for readability
        print(f"  Train : {counts.get('train', 0):>10,}")
        print(f"  Val   : {counts.get('val', 0):>10,}")
        print(f"  Test  : {counts.get('test', 0):>10,}")
        print("--------------------")
        print(f"  Total : {counts.get('total', 0):>10,}\n")
        grand_total += counts.get('total', 0)
        
    print("====================")
    print(f"Grand Total (All Languages): {grand_total:,}")
    print("====================")


if __name__ == "__main__":
    main()