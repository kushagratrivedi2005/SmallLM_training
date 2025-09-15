import requests
import json
import time
import os
import random
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# ---------------- CONFIG ----------------
OUTPUT_DIR = "causal_reasoning_dataset"  # Same output directory as generate_logical_dataset.py
OUTPUT_FILE = "reasoning_dataset.json"  # Same as in generate_logical_dataset.py
TOTAL_SAMPLES = 3000  # Reduced from original for testing
BATCH_SIZE = 10   # Reduced from original
TRAIN_RATIO, VAL_RATIO, TEST_RATIO = 0.8, 0.1, 0.1
MAX_RETRIES = 5
# ----------------------------------------

# Array of API keys for cycling through when rate limited
API_KEYS = ["sk_w80pgp4a_XGyBzFTINH61CJEDESQayGqc","sk_obpsncch_eY6MVQifrIWAf7wcAno5X4Na","sk_0qilztwc_Ea9ToT8eh1g9vG1dLYIL7bMv"]
# SARVAM_API_KEY = os.getenv("SARVAM_API_KEY")
# if SARVAM_API_KEY:
#     API_KEYS.append(SARVAM_API_KEY)
# else:
#     raise ValueError("No API key found. Please set the SARVAM_API_KEY environment variable.")

# Global variable to track current API key index
current_key_index = 0

API_URL = "https://api.sarvam.ai/v1/chat/completions"

# Instructions for the model - matching the logical reasoning dataset format
SYSTEM_INSTRUCTION = (
    "You are a data generator for fine-tuning a reasoning model. "
    "Your task is to generate unique samples of logical and causal reasoning questions and answers. "
    "Follow these guidelines strictly: "
    "1. The reasoning must involve causal, logical, or deductive reasoning. "
    "2. Include both positive and negative cases. Some conclusions should be logically valid, others invalid (fallacies). "
    "3. Use simple everyday situations, math logic, cause-effect, and general knowledge. "
    "4. Keep prompts short (1–3 sentences) and responses concise (a single sentence or phrase). "
    "5. The category must always be 'Logical and Causal Reasoning'."
    "6. Ensure your output is in valid JSON format with no additional text."
)

# Few seeds to guide generation - same as in generate_logical_dataset.py
SEED_EXAMPLES = [
    {
        "category": "Logical and Causal Reasoning",
        "prompt": "If it is raining, then the ground is wet. It is currently raining. Is the ground wet?",
        "response": "Yes, the ground is wet."
    },
    {
        "category": "Logical and Causal Reasoning",
        "prompt": "If it is raining, then the ground is wet. The ground is wet. Is it definitely raining?",
        "response": "No, not necessarily. The ground could be wet for another reason."
    }
]

def get_current_api_key():
    """Get the current API key."""
    return API_KEYS[current_key_index]

def switch_to_next_api_key():
    """Switch to the next API key in the array (cyclic)."""
    global current_key_index
    current_key_index = (current_key_index + 1) % len(API_KEYS)
    print(f"Switched to API key index {current_key_index}")

def get_headers():
    """Get headers with current API key."""
    return {
        "api-subscription-key": get_current_api_key(),
        "Content-Type": "application/json",
    }

def create_user_query(batch_size):
    """Creates a prompt for generating logical reasoning samples."""
    return f"""
Generate {batch_size} diverse logical reasoning samples for the task:
Logical and Causal Reasoning.

Requirements:
- Half positive cases: correct deductions, valid syllogisms, causal chains.
- Half negative cases: invalid reasoning, ambiguous causality, logical fallacies, conclusions that do not follow.
- Output as a JSON list, each object with keys "category", "prompt", and "response".

Example of valid reasoning:
{{
  "category": "Logical and Causal Reasoning",
  "prompt": "If it is raining, then the ground is wet. It is currently raining. Is the ground wet?",
  "response": "Yes, the ground is wet."
}}

Example of invalid reasoning:
{{
  "category": "Logical and Causal Reasoning",
  "prompt": "If it is snowing, then it is cold. It is cold today. Does that mean it is snowing?",
  "response": "No, being cold does not imply it is snowing."
}}

Ensure your response is ONLY valid JSON with no markdown formatting or explanations.
"""

def generate_batch():
    """Generate one batch of samples with retry/backoff."""
    for attempt in range(MAX_RETRIES):
        try:
            # Prepare the payload for Sarvam API
            payload = {
                "model": "sarvam-m",
                "messages": [
                    {"role": "system", "content": SYSTEM_INSTRUCTION},
                    {"role": "user", "content": create_user_query(BATCH_SIZE)},
                ],
                "temperature": 0.8,
                "max_tokens": 1200,
            }

            response = requests.post(API_URL, headers=get_headers(), json=payload)
            
            if response.status_code == 429:
                print(f"Rate limit exceeded for API key index {current_key_index}.")
                wait = 2 ** attempt
                print(f"Waiting {wait} seconds before retrying...")
                time.sleep(wait)
                continue
                
            response.raise_for_status()
            result = response.json()

            # Extract text from Sarvam response
            if result.get("choices"):
                json_string = result["choices"][0]["message"]["content"].strip()
                print(f"Raw model output: {json_string[:200]}...")
                
                # Clean up the response to extract valid JSON
                if "```json" in json_string:
                    json_start = json_string.find("```json") + 7
                    json_end = json_string.find("```", json_start)
                    if json_end != -1:
                        json_string = json_string[json_start:json_end].strip()
                elif json_string.startswith("```") and json_string.endswith("```"):
                    json_string = json_string[3:-3].strip()
                
                # Find JSON array boundaries if mixed with other text
                start_idx = json_string.find('[')
                end_idx = json_string.rfind(']')
                if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
                    json_string = json_string[start_idx:end_idx+1]

                try:
                    data = json.loads(json_string)
                    if not isinstance(data, list):
                        print("Model output is not a JSON array. Retrying...")
                        time.sleep(5)
                        continue
                        
                    # Validate the structure of each example
                    valid = []
                    for ex in data:
                        if (isinstance(ex, dict) and 
                            "category" in ex and 
                            "prompt" in ex and 
                            "response" in ex):
                            valid.append(ex)
                    
                    return valid
                except json.JSONDecodeError as e:
                    print(f"JSON decode error: {e}. Raw output: {json_string[:500]}...")
                    time.sleep(5)
                    continue
            else:
                print("API response was not in the expected format. Retrying...")
                time.sleep(5)
                continue

        except requests.exceptions.RequestException as e:
            print(f"An error occurred: {e}")
            wait = 2 ** attempt
            print(f"Waiting {wait} seconds before retrying...")
            time.sleep(wait)
            continue
    
    return []

def generate_dataset(n_samples):
    """Generate the complete dataset with the specified number of samples."""
    samples = []
    
    # Check if the dataset file already exists
    output_path = os.path.join(OUTPUT_DIR, OUTPUT_FILE)
    print(f"Will save dataset to: {os.path.abspath(output_path)}")
    
    # Create output directory if it doesn't exist
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        print(f"Created output directory: {os.path.abspath(OUTPUT_DIR)}")
    
    if os.path.exists(output_path):
        try:
            with open(output_path, 'r', encoding='utf-8') as f:
                samples = json.load(f)
            print(f"Loaded {len(samples)} existing samples from {output_path}")
        except json.JSONDecodeError:
            print(f"Could not parse existing file {output_path}. Starting with empty dataset.")
    
    while len(samples) < n_samples:
        batch = generate_batch()
        if not batch:
            print("Failed to generate a valid batch. Retrying...")
            continue
        
        samples.extend(batch)
        print(f"Generated {len(samples)}/{n_samples} samples")
        
        # Save progress after each batch
        try:
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(samples, f, ensure_ascii=False, indent=2)
            print(f"✓ Progress saved to {output_path}")
            
            # Check file was actually written
            if os.path.exists(output_path):
                file_size = os.path.getsize(output_path)
                print(f"File size: {file_size} bytes")
            else:
                print("Warning: File was not created!")
        except Exception as e:
            print(f"Error saving progress: {e}")
        
        time.sleep(3)  # avoid quota spike
    
    return samples[:n_samples]

def split_and_save(samples):
    """Split the dataset into train/val/test sets and save them."""
    random.shuffle(samples)
    n = len(samples)
    train_end = int(n * TRAIN_RATIO)
    val_end = train_end + int(n * VAL_RATIO)
    splits = {
        "train": samples[:train_end],
        "val": samples[train_end:val_end],
        "test": samples[val_end:]
    }
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    for split, data in splits.items():
        with open(os.path.join(OUTPUT_DIR, f"{split}.json"), "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"✅ Saved dataset in {OUTPUT_DIR}/ (train/val/test)")

if __name__ == "__main__":
    print(f"Starting dataset generation. Target: {TOTAL_SAMPLES} samples")
    
    # Check directory exists and create if needed
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        print(f"Created output directory: {OUTPUT_DIR}")
    
    output_path = os.path.join(OUTPUT_DIR, OUTPUT_FILE)
    print(f"Will save complete dataset to: {os.path.abspath(output_path)}")
    
    dataset = generate_dataset(TOTAL_SAMPLES)
    dataset.extend(SEED_EXAMPLES)  # seed examples at the end
    
    # Save final dataset
    try:
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(dataset, f, ensure_ascii=False, indent=2)
        print(f"Final dataset of {len(dataset)} samples saved to {output_path}")
        
        # Verify the file was created
        if os.path.exists(output_path):
            file_size = os.path.getsize(output_path)
            print(f"Final file size: {file_size} bytes")
        else:
            print("Warning: Final file was not created!")
    except Exception as e:
        print(f"Error saving final dataset: {e}")
    
    split_and_save(dataset)
    print("Dataset generation complete!")