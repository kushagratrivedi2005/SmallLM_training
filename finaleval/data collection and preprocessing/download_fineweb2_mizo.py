import os
from datasets import load_dataset
from pathlib import Path
import re

def download_all_fineweb2_mizo():
    """Download all Mizo data from FinWeb-2 and create a corpus file"""
    print("🌐 Downloading all FinWeb-2 Mizo (lus_Latn) data...")
    
    # Create output directory if it doesn't exist
    output_dir = Path("./fineweb2_mizo")
    output_dir.mkdir(exist_ok=True)
    
    # Load the Mizo subset (lus_Latn = Mizo in Latin script)
    print("  📥 Loading dataset...")
    ds = load_dataset("HuggingFaceFW/fineweb-2", name="lus_Latn", split="train")
    
    # Extract text data
    mizo_texts = ds["text"]
    print(f"  ✅ Loaded {len(mizo_texts):,} texts from FinWeb-2 Mizo dataset")
    
    # Filter out very short texts (less than 10 characters)
    filtered_texts = [text for text in mizo_texts if len(text.strip()) > 10]
    print(f"  🔍 Filtered to {len(filtered_texts):,} texts (removing very short content)")
    
    # Count words and tokens
    total_words = sum(len(text.split()) for text in filtered_texts)
    tokens = []
    for text in filtered_texts:
        tokens.extend(re.findall(r'\b\w+\b', text))
    total_tokens = len(tokens)
    
    # Calculate average words per text
    avg_words = total_words / len(filtered_texts) if filtered_texts else 0
    
    # Print statistics
    print("\n📊 Corpus statistics:")
    print(f"  📝 Total texts: {len(filtered_texts):,}")
    print(f"  🔤 Total words: {total_words:,}")
    print(f"  🔣 Total tokens: {total_tokens:,}")
    print(f"  📏 Average words per text: {avg_words:.2f}")
    
    # Save all texts to a single file
    output_file = output_dir / "fineweb2_mizo_corpus.txt"
    with open(output_file, "w", encoding="utf-8") as f:
        for text in filtered_texts:
            f.write(text + "\n")
    
    # Also save to the main corpus file in the parent directory
    main_corpus_file = Path("./mizo_corpus.txt")
    with open(main_corpus_file, "w", encoding="utf-8") as f:
        for text in filtered_texts:
            f.write(text + "\n")
    
    print(f"\n🎉 Saved {len(filtered_texts):,} texts to:")
    print(f"  - {output_file}")
    print(f"  - {main_corpus_file}")
    
    return filtered_texts

if __name__ == "__main__":
    download_all_fineweb2_mizo()