import os
import glob
import random

def stream_and_split(folder, prefix, oversample=1):
    """
    Stream text data from .txt files in a folder and split into train/val/test.
    Oversample lines with replacement if oversample > 1.
    """
    os.makedirs("output", exist_ok=True)

    # Open output files
    train_path = f"output/{prefix}_train.txt"
    val_path   = f"output/{prefix}_val.txt"
    test_path  = f"output/{prefix}_test.txt"

    with open(train_path, "w", encoding="utf-8") as train_f, \
         open(val_path, "w", encoding="utf-8") as val_f, \
         open(test_path, "w", encoding="utf-8") as test_f:

        rng = random.Random(42)

        # Iterate over all .txt files in the folder
        for file_path in glob.glob(os.path.join(folder, "*.txt")):
            print(f"📂 Reading {file_path} ...")
            with open(file_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue

                    # Oversample with replacement
                    repeat = oversample if oversample > 1 else 1
                    for _ in range(repeat):
                        r = rng.random()
                        if r < 0.8:
                            train_f.write(line + "\n")
                        elif r < 0.9:
                            val_f.write(line + "\n")
                        else:
                            test_f.write(line + "\n")

    print(f"✅ Finished {prefix} → {train_path}, {val_path}, {test_path}")

if __name__ == "__main__":
    # Process each language
    stream_and_split("data/english", "english", oversample=1)
    stream_and_split("data/hindi", "hindi", oversample=1)
    stream_and_split("data/mizo", "mizo", oversample=4)

    print("🎉 All splits completed. Files saved in 'output/' folder.")
