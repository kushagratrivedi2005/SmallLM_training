import torch
import torch.nn as nn
import torch.nn.functional as F
# Removed Hugging Face AutoTokenizer; using SentencePiece instead
import sentencepiece as spm
import math

# Import the model components from train.py
from train import ModelConfig, MinimalLLM


def load_trained_model(model_path: str = "final_model.pt"):
    """Load a trained model from checkpoint"""
    print(f" Loading model from {model_path}")

    # Add ModelConfig to safe globals for PyTorch 2.6+
    from torch.serialization import add_safe_globals
    add_safe_globals([ModelConfig])

    try:
        checkpoint = torch.load(model_path, map_location='cpu')
        config = checkpoint['config']
    except Exception as e:
        print(f"⚠️ Error loading with weights_only=True, trying with weights_only=False...")
        checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
        config = checkpoint['config']

    # Create model with same config
    model = MinimalLLM(config)
    model.load_state_dict(checkpoint['model_state_dict'])

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    model.eval()

    print(f"✅ Model loaded successfully")
    print(f"   Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"   Device: {device}")

    return model, config


def _get_eos_id(sp: spm.SentencePieceProcessor):
    """Best-effort retrieval of EOS id from SentencePiece model (may be absent)."""
    eos_id = None
    try:
        eid = sp.eos_id()
        if isinstance(eid, int) and eid >= 0:
            eos_id = eid
    except Exception:
        pass
    if eos_id is None:
        for cand in ["</s>", "<eos>", "<|eos|>"]:
            try:
                pid = sp.piece_to_id(cand)
                if isinstance(pid, int) and pid >= 0:
                    eos_id = pid
                    break
            except Exception:
                continue
    return eos_id


def generate_text(model: nn.Module, tokenizer, prompt: str, max_length: int = 100,
                  temperature: float = 0.8, top_k: int = 50, top_p: float = 0.9):
    """Generate text using the trained model (tokenizer is SentencePieceProcessor)."""
    model.eval()
    device = next(model.parameters()).device

    # Tokenize prompt with SentencePiece
    input_ids_list = tokenizer.encode(prompt, out_type=int)
    input_ids = torch.tensor([input_ids_list], dtype=torch.long, device=device)

    generated_ids = input_ids.clone()

    eos_id = _get_eos_id(tokenizer)

    with torch.no_grad():
        for _ in range(max_length):
            # Get model predictions
            logits = model(generated_ids)
            next_token_logits = logits[0, -1, :] / max(temperature, 1e-8)

            # Apply top-k filtering
            if top_k > 0:
                top_k_logits, top_k_indices = torch.topk(next_token_logits, top_k)
                filtered = torch.full_like(next_token_logits, float('-inf'))
                filtered[top_k_indices] = top_k_logits
                next_token_logits = filtered

            # Apply top-p (nucleus) filtering
            if top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(next_token_logits, descending=True)
                cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[1:] = sorted_indices_to_remove[:-1].clone()
                sorted_indices_to_remove[0] = 0
                indices_to_remove = sorted_indices[sorted_indices_to_remove]
                next_token_logits[indices_to_remove] = float('-inf')

            # Sample next token
            probs = F.softmax(next_token_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

            # Append to generated sequence - ensure same dimensions
            next_token = next_token.unsqueeze(0)  # Add batch dimension
            generated_ids = torch.cat([generated_ids, next_token], dim=1)

            # Optional stop on EOS if available
            if eos_id is not None and next_token.item() == eos_id:
                break

    # Decode the generated text
    generated_text = tokenizer.decode(generated_ids[0].tolist())
    return generated_text


def _load_sentencepiece_tokenizer(model_path: str = "multilingual_tokenizer.model"):
    if not model_path or not isinstance(model_path, str):
        model_path = "multilingual_tokenizer.model"
    if not isinstance(model_path, str) or not model_path:
        raise ValueError("Invalid tokenizer model path.")
    if not model_path or not model_path.strip():
        model_path = "multilingual_tokenizer.model"
    if not model_path:
        model_path = "multilingual_tokenizer.model"
    if not model_path:
        raise FileNotFoundError("Tokenizer model path is empty.")
    if not model_path or not model_path.strip():
        model_path = "multilingual_tokenizer.model"
    if not model_path:
        raise FileNotFoundError("Tokenizer model path not provided.")
    if not model_path or not model_path.strip():
        model_path = "multilingual_tokenizer.model"
    if not model_path:
        raise FileNotFoundError("Tokenizer model path invalid.")
    if not model_path:
        raise FileNotFoundError("Tokenizer model path invalid.")
    if not model_path:
        raise FileNotFoundError("Tokenizer model path invalid.")
    if not model_path:
        raise FileNotFoundError("Tokenizer model path invalid.")
    if not model_path:
        raise FileNotFoundError("Tokenizer model path invalid.")
    if not model_path:
        raise FileNotFoundError("Tokenizer model path invalid.")
    if not model_path:
        raise FileNotFoundError("Tokenizer model path invalid.")
    if not model_path:
        raise FileNotFoundError("Tokenizer model path invalid.")
    if not model_path:
        raise FileNotFoundError("Tokenizer model path invalid.")
    if not model_path:
        raise FileNotFoundError("Tokenizer model path invalid.")
    if not model_path:
        raise FileNotFoundError("Tokenizer model path invalid.")
    if not model_path:
        raise FileNotFoundError("Tokenizer model path invalid.")
    if not model_path:
        raise FileNotFoundError("Tokenizer model path invalid.")
    return spm.SentencePieceProcessor(model_file=model_path)


def interactive_inference(model_path: str = "final_model.pt"):
    """Interactive inference session"""
    print("🤖 Starting interactive inference session")
    print("Type 'quit' to exit")

    # Load model and tokenizer
    model, config = load_trained_model(model_path)

    # Load local SentencePiece tokenizer used during training
    tokenizer = _load_sentencepiece_tokenizer("multilingual_tokenizer.model")

    while True:
        try:
            prompt = input("\n Enter your prompt: ")
            if prompt.lower() in ['quit', 'exit', 'q']:
                print("👋 Goodbye!")
                break

            if not prompt.strip():
                continue

            print("🔄 Generating...")
            generated_text = generate_text(
                model, tokenizer, prompt,
                max_length=150,
                temperature=0.8,
                top_k=50,
                top_p=0.9
            )

            print(f"\n Generated text:")
            print(f"📝 {generated_text}")

        except KeyboardInterrupt:
            print("\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"❌ Error: {e}")


def demo_inference(model_path: str = "final_model.pt"):
    """Run a quick demo of the model's capabilities"""
    print("🎭 Running inference demo")

    # Load model and tokenizer
    model, config = load_trained_model(model_path)
    tokenizer = _load_sentencepiece_tokenizer("multilingual_tokenizer.model")

    # Demo prompts
    demo_prompts = [
        "The future of artificial intelligence",
        "Once upon a time in a distant galaxy",
        "The most important thing to remember is",
        "In the year 2050, technology will",
        "The best way to learn programming is"
    ]

    for i, prompt in enumerate(demo_prompts, 1):
        print(f"\n Demo {i}: '{prompt}'")
        print("-" * 50)

        generated_text = generate_text(
            model, tokenizer, prompt,
            max_length=100,
            temperature=0.7,
            top_k=40,
            top_p=0.85
        )

        print(f"📝 {generated_text}")
        print()


if __name__ == "__main__":
    # Check if we have a trained model
    import os

    if os.path.exists("final_model.pt"):
        print("🎉 Found trained model! Running demo...")
        demo_inference("final_model.pt")

        # Optionally run interactive session
        response = input("\n🤖 Would you like to try interactive inference? (y/n): ")
        if response.lower() in ['y', 'yes']:
            interactive_inference("final_model.pt")
    else:
        print("⚠️ No trained model found. Please run the training cells first.")
        print("💡 Look for 'final_model.pt' or 'best_model.pt' in your directory.")