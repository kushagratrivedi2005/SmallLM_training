import os
import json
import time
import getpass
import random
import google.generativeai as genai
from google.api_core import exceptions
from tqdm import tqdm

# --- Configuration ---
TARGET_COUNT = 5000
BATCH_SIZE = 10
OUTPUT_FILE = "reasoning_dataset.json"

# --- NEW: Model Pool for automatic fallback ---
# The script will try these models in order. If one hits a quota, it moves to the next.
# gemini-1.5-pro is a good fallback for gemini-1.5-flash.
MODEL_POOL = ["gemini-1.5-flash", "gemini-1.5-pro", "gemini-2.5-pro"]

# --- NEW: Exponential Backoff settings for when all models are rate-limited ---
INITIAL_RETRY_DELAY = 10  # seconds
MAX_RETRY_DELAY = 900  # 15 minutes
BACKOFF_FACTOR = 2

def get_api_key():
    """Gets the Gemini API key from environment variables or user input."""
    api_key = os.getenv("GEMINI_API_KEY")
    if api_key:
        print("Found API key in environment variable.")
        return api_key
    else:
        print("API key not found in environment variables.")
        try:
            return getpass.getpass("Please enter your Gemini API key: ")
        except Exception as e:
            print(f"Could not read API key: {e}")
            return None

def create_generation_prompt(batch_size):
    """Creates the detailed prompt for the Gemini model."""
    # This function remains the same as before.
    return f"""
You are a data generator for fine-tuning a reasoning model.
Your task is to generate {batch_size} unique samples of logical and causal reasoning questions and answers.

Follow these guidelines strictly:
1.  The reasoning must involve causal, logical, or deductive reasoning.
2.  Include both positive and negative cases. Some conclusions should be logically valid, others invalid (fallacies).
3.  Use simple everyday situations, math logic, cause-effect, and general knowledge.
4.  Keep prompts short (1–3 sentences) and responses concise (a single sentence or phrase).
5.  The category must always be "Logical and Causal Reasoning".

Example valid reasoning:
- Prompt: "If it is raining, then the ground is wet. It is currently raining. Is the ground wet?"
- Response: "Yes, the ground is wet."

Example invalid reasoning (fallacy):
- Prompt: "If it is snowing, then it is cold. It is cold today. Does that mean it is snowing?"
- Response: "No, being cold does not imply it is snowing."

Provide your response as a valid JSON array of objects. Each object must have "category", "prompt", and "response" keys.
Do not include any other text, explanations, or markdown formatting like ```json ... ```. Your entire output must be a single, valid JSON array.
"""

def save_to_file(data, filename):
    """Saves the given data to a JSON file."""
    try:
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2)
    except Exception as e:
        print(f"\nWarning: Could not save progress to file: {e}")

def main():
    """Main function to generate the dataset with robust error handling."""
    api_key = get_api_key()
    if not api_key:
        print("Exiting: No API key provided.")
        return

    genai.configure(api_key=api_key)
    print(f"Gemini API configured. Using model pool: {MODEL_POOL}")

    all_samples = []
    if os.path.exists(OUTPUT_FILE):
        try:
            with open(OUTPUT_FILE, 'r', encoding='utf-8') as f:
                all_samples = json.load(f)
            print(f"Resuming. Found {len(all_samples)} existing samples in {OUTPUT_FILE}.")
        except (json.JSONDecodeError, FileNotFoundError):
            print(f"Warning: Could not read {OUTPUT_FILE}. Starting a new dataset.")
            all_samples = []

    prompt_template = create_generation_prompt(BATCH_SIZE)
    
    current_model_index = 0
    long_wait_attempt = 0

    with tqdm(total=TARGET_COUNT, desc="Generating Samples", initial=len(all_samples)) as pbar:
        while len(all_samples) < TARGET_COUNT:
            model_name = MODEL_POOL[current_model_index]
            model = genai.GenerativeModel(model_name)

            try:
                # Generate content
                response = model.generate_content(prompt_template)
                cleaned_text = response.text.strip().replace("```json", "").replace("```", "").strip()
                new_samples = json.loads(cleaned_text)

                if isinstance(new_samples, list) and len(new_samples) > 0:
                    all_samples.extend(new_samples)
                    save_to_file(all_samples, OUTPUT_FILE)
                    pbar.set_description(f"Generating Samples ({model_name})")
                    pbar.update(len(new_samples))
                    long_wait_attempt = 0 # Reset long wait on success
                    time.sleep(1) # Be polite to the API
                else:
                    print("\nWarning: Model returned empty or invalid data. Retrying with a small delay.")
                    time.sleep(5)

            except exceptions.ResourceExhausted as e:
                print(f"\nQuota exceeded for model '{model_name}'. Details: {e.message}")
                current_model_index += 1 # Try the next model

                if current_model_index >= len(MODEL_POOL):
                    # All models have been tried and are exhausted. Start exponential backoff.
                    current_model_index = 0 # Reset to try the first model again after the wait
                    
                    delay = min(MAX_RETRY_DELAY, INITIAL_RETRY_DELAY * (BACKOFF_FACTOR ** long_wait_attempt))
                    jitter = random.uniform(0, 5) # Add jitter to avoid synchronized retries
                    total_delay = delay + jitter
                    
                    print(f"\nAll models in the pool have hit their quota. Waiting for {total_delay:.2f} seconds before retrying...")
                    time.sleep(total_delay)
                    long_wait_attempt += 1
                else:
                    print(f"Switching to next model: '{MODEL_POOL[current_model_index]}'")
                    time.sleep(1) # Small delay before switching

            except json.JSONDecodeError:
                print(f"\nWarning: Failed to decode JSON from model '{model_name}'. Retrying...")
                time.sleep(5)
            except Exception as e:
                print(f"\nAn unexpected error occurred: {e}. Retrying after a delay...")
                time.sleep(15)

    # Final cleanup and save
    final_dataset = all_samples[:TARGET_COUNT]
    save_to_file(final_dataset, OUTPUT_FILE)
    print(f"\nGeneration complete. Saved {len(final_dataset)} samples to {OUTPUT_FILE}")

if __name__ == "__main__":
    main()