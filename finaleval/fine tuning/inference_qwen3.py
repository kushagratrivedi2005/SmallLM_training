import torch
from sentencepiece import SentencePieceProcessor

# ---- Import model + config classes from existing files ----
from multilingual_qwen3_training import MultilingualConfig
from minimal_qwen3_pretraining import Qwen3Model, Config


def convert_checkpoint_keys(checkpoint):
    """Convert keys from one format to another for compatibility"""
    if "model" not in checkpoint and "model_state_dict" not in checkpoint:
        print("⚠️ No 'model' or 'model_state_dict' key in checkpoint, trying to use as-is")
        return checkpoint
    
    # Figure out which key contains the model state
    model_key = "model" if "model" in checkpoint else "model_state_dict"
    old_state_dict = checkpoint[model_key]
    
    # Create a new state dict with the converted keys
    new_state_dict = {}
    
    # Define key mapping patterns
    key_mapping = {
        r'blocks.(\d+).attn.q_proj.weight': r'blocks.\1.attention.q_proj.weight',
        r'blocks.(\d+).attn.k_proj.weight': r'blocks.\1.attention.k_proj.weight',
        r'blocks.(\d+).attn.v_proj.weight': r'blocks.\1.attention.v_proj.weight',
        r'blocks.(\d+).attn.w_o.weight': r'blocks.\1.attention.o_proj.weight',
        r'blocks.(\d+).attn.q_norm.weight': r'blocks.\1.attention.q_norm.weight',
        r'blocks.(\d+).attn.k_norm.weight': r'blocks.\1.attention.k_norm.weight',
        r'blocks.(\d+).ffn.w1.weight': r'blocks.\1.feed_forward.gate_proj.weight',
        r'blocks.(\d+).ffn.w2.weight': r'blocks.\1.feed_forward.up_proj.weight',
        r'blocks.(\d+).ffn.w3.weight': r'blocks.\1.feed_forward.down_proj.weight',
        r'blocks.(\d+).norm1.weight': r'blocks.\1.norm1.weight',
        r'blocks.(\d+).norm2.weight': r'blocks.\1.norm2.weight',
    }
    
    import re
    # Process each key in the old state dict
    converted_keys = 0
    for old_key, value in old_state_dict.items():
        new_key = old_key
        for pattern, replacement in key_mapping.items():
            if re.match(pattern, old_key):
                new_key = re.sub(pattern, replacement, old_key)
                converted_keys += 1
                break
        
        # Only include keys that are for the appropriate number of layers
        if "blocks." in new_key:
            block_match = re.match(r'blocks.(\d+)', new_key)
            if block_match:
                block_idx = int(block_match.group(1))
                # Get the number of layers from the config if available
                if hasattr(checkpoint.get("config", {}), "n_layers"):
                    n_layers = checkpoint["config"].n_layers
                    if block_idx >= n_layers:
                        continue
        
        new_state_dict[new_key] = value
    
    print(f"✅ Converted {converted_keys} keys for model compatibility")
    
    # Replace the original state dict with the converted one
    checkpoint[model_key] = new_state_dict
    return checkpoint


def load_model(checkpoint_path, tokenizer_path):
    # Load tokenizer
    sp = SentencePieceProcessor()
    sp.load(tokenizer_path)

    # First load the checkpoint to extract its configuration
    try:
        print(f"📂 Loading checkpoint from {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        
        # Extract configuration from the checkpoint
        ckpt_config = extract_model_config_from_checkpoint(checkpoint)
        if ckpt_config is not None:
            config = ckpt_config
            print("✅ Using configuration from checkpoint")
            print(f"🔧 Model dimensions: d_model={config.d_model}, n_layers={config.n_layers}, n_heads={config.n_heads}, n_kv_heads={config.n_kv_heads}, d_ff={config.d_ff}")
        else:
            # Use default config
            config = MultilingualConfig()
        
        # Convert checkpoint keys
        checkpoint = convert_checkpoint_keys(checkpoint)
        
        # Create model config from extracted config
        model_config = Config(
            vocab_size=config.vocab_size,
            n_layers=config.n_layers,
            d_model=config.d_model,
            n_heads=config.n_heads,
            n_kv_heads=config.n_kv_heads,
            d_ff=config.d_ff,
            max_seq_len=config.max_seq_len,
            dropout=config.dropout,
            rms_norm_eps=config.rms_norm_eps
        )
        
        model = Qwen3Model(model_config)
        
        # Try to load with different key names
        if "model" in checkpoint:
            model.load_state_dict(checkpoint["model"], strict=False)
        elif "model_state_dict" in checkpoint:
            model.load_state_dict(checkpoint["model_state_dict"], strict=False)
        else:
            # If the checkpoint itself is a state dict
            model.load_state_dict(checkpoint, strict=False)
            
        print(f"✅ Loaded checkpoint from {checkpoint_path}")
    except Exception as e:
        print(f"❌ Error loading checkpoint: {e}")
        print("⚠️ Using randomly initialized weights")
        
        # Use default config
        config = MultilingualConfig()
        model_config = Config(
            vocab_size=config.vocab_size,
            n_layers=config.n_layers,
            d_model=config.d_model,
            n_heads=config.n_heads,
            n_kv_heads=config.n_kv_heads,
            d_ff=config.d_ff,
            max_seq_len=config.max_seq_len,
            dropout=config.dropout,
            rms_norm_eps=config.rms_norm_eps
        )
        model = Qwen3Model(model_config)

    model = model.cuda()
    model.eval()
    return model, sp


def generate(model, tokenizer, prompt, max_len=100):
    device = next(model.parameters()).device

    tokens = [tokenizer.bos_id()] + tokenizer.encode(prompt, out_type=int)
    input_ids = torch.tensor(tokens, dtype=torch.long).unsqueeze(0).to(device)

    with torch.no_grad():
        for _ in range(max_len):
            logits = model(input_ids)
            next_token = torch.argmax(logits[:, -1, :], dim=-1)
            next_token_id = next_token.item()
            input_ids = torch.cat([input_ids, next_token.unsqueeze(0)], dim=1)

            if next_token_id == tokenizer.eos_id():
                break

    out_tokens = input_ids[0].tolist()
    return tokenizer.decode(out_tokens)


def extract_model_config_from_checkpoint(checkpoint):
    """Extract model configuration from checkpoint"""
    if "config" not in checkpoint:
        print("⚠️ No config in checkpoint, using default configuration")
        return None
    
    # Analyze the model weights to determine dimensions
    state_dict = checkpoint["model"] if "model" in checkpoint else checkpoint.get("model_state_dict", {})
    
    # Check if we have kv_heads information in the checkpoint
    config_in_ckpt = checkpoint.get("config", {})
    
    # Extract key dimensions from the state dict
    d_model = None
    if "token_embedding.weight" in state_dict:
        d_model = state_dict["token_embedding.weight"].shape[1]
    
    n_kv_heads = None
    d_ff = None
    
    # Try to find KV heads count from a key projection weight
    for key in state_dict:
        if "blocks.0.attn.k_proj.weight" in key or "blocks.0.attention.k_proj.weight" in key:
            # Shape is [kv_dim, d_model]
            kv_dim = state_dict[key].shape[0]
            n_kv_heads = kv_dim // (d_model // 12)  # Estimate based on standard head size
        
        if "blocks.0.ffn.w1.weight" in key or "blocks.0.feed_forward.gate_proj.weight" in key:
            # Shape is [d_ff, d_model]
            d_ff = state_dict[key].shape[0]
    
    print(f"📐 Extracted model dimensions: d_model={d_model}, n_kv_heads={n_kv_heads}, d_ff={d_ff}")
    
    # Create a new config with the correct dimensions
    config = MultilingualConfig()
    
    # Update the config with the checkpoint dimensions if found
    if d_model is not None:
        config.d_model = d_model
    if n_kv_heads is not None:
        config.n_kv_heads = n_kv_heads
    if d_ff is not None:
        config.d_ff = d_ff
    
    return config


if __name__ == "__main__":
    # ---- Paths ----
    checkpoint_path = "checkpoints/finetune_step1000.pt"  # update to your latest/best
    tokenizer_path = "multilingual_tokenizer.model"

    # ---- Load model ----
    model, sp = load_model(checkpoint_path, tokenizer_path)

    # ---- Chat loop ----
    print("💬 Qwen3 Inference (type 'exit' to quit)")
    while True:
        prompt = input("User: ")
        if prompt.lower().strip() == "exit":
            break

        full_prompt = f"User: {prompt}\nAssistant:"
        response = generate(model, sp, full_prompt, max_len=128)
        print(response)
