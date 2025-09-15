import torch
import sentencepiece as spm
from pathlib import Path
import math

# -----------------------------
# 1. Import your model classes
# -----------------------------
from lma import ModelConfig, MinimalLLM   # adjust if your file is named differently

# -----------------------------
# 2. Setup tokenizer
# -----------------------------
tokenizer_path = Path(r"C:\Users\divya\Desktop\slm model\multilingual_tokenizer.model")
sp = spm.SentencePieceProcessor(model_file=str(tokenizer_path))

# -----------------------------
# 3. Load model from checkpoint
# -----------------------------
checkpoint_path = "checkpoints/best.pt"
device = "cpu"   # force CPU

# Build config
config = ModelConfig(vocab_size=sp.get_piece_size())
model = MinimalLLM(config, use_gc=False)

checkpoint = torch.load(checkpoint_path, map_location=device)

# if checkpoint has a "model" key, extract only the weights
state_dict = checkpoint["model"] if "model" in checkpoint else checkpoint
model.load_state_dict(state_dict, strict=False)

model.to(device).eval()

# -----------------------------
# 4. Generation function
# -----------------------------
@torch.no_grad()
def query_llm(prompt, max_new_tokens=100, temperature=1.0, top_k=50):
    input_ids = sp.encode(prompt, out_type=int)
    input_tensor = torch.tensor([input_ids], device=device)

    generated = input_ids[:]

    for _ in range(max_new_tokens):
        logits = model(input_tensor)  # [batch, seq, vocab]
        logits = logits[:, -1, :] / temperature

        # Top-k sampling
        if top_k > 0:
            values, indices = torch.topk(logits, k=top_k)
            probs = torch.softmax(values, dim=-1)
            next_token = indices[0, torch.multinomial(probs, 1)]
        else:
            probs = torch.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, 1)

        token_id = next_token.item()
        generated.append(token_id)

        input_tensor = torch.tensor([generated], device=device)

        # Stop at EOS if defined
        if sp.eos_id() > 0 and token_id == sp.eos_id():
            break

    return sp.decode(generated)

# -----------------------------
# 5. Example usage
# -----------------------------
if __name__ == "__main__":
    prompt = "Once upon a time"
    response = query_llm(prompt, max_new_tokens=100, temperature=0.8, top_k=40)
    print("Model response:\n", response)
