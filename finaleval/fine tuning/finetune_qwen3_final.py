import os
import json
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.cuda.amp import GradScaler, autocast
from sentencepiece import SentencePieceProcessor
from tqdm import tqdm, trange

# ---- Import model + config classes from existing files ----
from multilingual_qwen3_training import MultilingualConfig
from minimal_qwen3_pretraining import Qwen3Model, Config


# -------------------
# Dataset
# -------------------
class ReasoningDataset(Dataset):
    def __init__(self, path, tokenizer, max_len=512):
        with open(path, "r", encoding="utf-8") as f:
            self.data = json.load(f)
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        prompt, response = item["prompt"], item["response"]

        # Encode prompt + response as one sequence
        text = f"User: {prompt}\nAssistant: {response}"
        tokens = self.tokenizer.encode(text, out_type=int)
        tokens = tokens[: self.max_len - 1]  # truncate if too long
        tokens = [self.tokenizer.bos_id()] + tokens + [self.tokenizer.eos_id()]

        # Shift for labels
        input_ids = torch.tensor(tokens[:-1], dtype=torch.long)
        labels = torch.tensor(tokens[1:], dtype=torch.long)

        return input_ids, labels


def collate_fn(batch):
    # Pad sequences in batch
    input_ids, labels = zip(*batch)
    max_len = max(len(x) for x in input_ids)

    pad_id = 0
    input_ids_padded = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
    labels_padded = torch.full((len(batch), max_len), -100, dtype=torch.long)

    for i, (inp, lbl) in enumerate(zip(input_ids, labels)):
        input_ids_padded[i, : len(inp)] = inp
        labels_padded[i, : len(lbl)] = lbl

    return input_ids_padded, labels_padded


# -------------------
# Evaluation / Inference
# -------------------
def generate(model, tokenizer, prompt, max_len=100):
    model.eval()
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
    text = tokenizer.decode(out_tokens)
    return text


# -------------------
# Checkpoint Conversion
# -------------------
def convert_checkpoint_keys(checkpoint):
    """Convert keys from one format to another for compatibility"""
    if "model" not in checkpoint:
        print("⚠️ No 'model' key in checkpoint, cannot convert")
        return checkpoint
    
    # Create a new state dict with the converted keys
    new_state_dict = {}
    old_state_dict = checkpoint["model"]
    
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
        # (skip blocks with indices higher than the model's n_layers)
        if "blocks." in new_key:
            block_match = re.match(r'blocks.(\d+)', new_key)
            if block_match:
                block_idx = int(block_match.group(1))
                # Get the number of layers from the config
                if hasattr(checkpoint.get("config", {}), "n_layers"):
                    n_layers = checkpoint["config"].n_layers
                    if block_idx >= n_layers:
                        continue
        
        new_state_dict[new_key] = value
    
    print(f"✅ Converted {converted_keys} keys for model compatibility")
    
    # Replace the original state dict with the converted one
    checkpoint["model"] = new_state_dict
    return checkpoint

def extract_model_config_from_checkpoint(checkpoint):
    """Extract model configuration from checkpoint"""
    if "config" not in checkpoint:
        print("⚠️ No config in checkpoint, using default configuration")
        return None
    
    # Analyze the model weights to determine dimensions
    state_dict = checkpoint["model"]
    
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
    
    # Keep n_heads at the original value since we don't have a direct way to determine it
    # It's usually a multiple of n_kv_heads
    
    return config


# -------------------
# Training Loop
# -------------------
def train():
    # ---- Load tokenizer ----
    sp = SentencePieceProcessor()
    sp.load("multilingual_tokenizer.model")

    # ---- Load config ----
    config = MultilingualConfig()

    # ---- Load checkpoint ----
    ckpt_path = None
    if os.path.exists(os.path.join("checkpoints", "latest.pt")):
        ckpt_path = os.path.join("checkpoints", "latest.pt")
    elif os.path.exists(os.path.join("checkpoints", "best_model_finetuned.pt")):
        ckpt_path = os.path.join("checkpoints", "best_model_finetuned.pt")
    elif os.path.exists(os.path.join("checkpoints", "best.pt")):
        ckpt_path = os.path.join("checkpoints", "best.pt")

    if ckpt_path:
        try:
            checkpoint = torch.load(ckpt_path, map_location="cpu")
            print(f"📋 Loaded checkpoint from {ckpt_path}")

            ckpt_config = extract_model_config_from_checkpoint(checkpoint)
            if ckpt_config is not None:
                config = ckpt_config
                print("✅ Using configuration from checkpoint")
                print(f"🔧 Model dimensions: d_model={config.d_model}, n_layers={config.n_layers}, "
                    f"n_heads={config.n_heads}, n_kv_heads={config.n_kv_heads}, d_ff={config.d_ff}")

            checkpoint = convert_checkpoint_keys(checkpoint)

            # Build model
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

            model.load_state_dict(checkpoint["model"], strict=False)

            step = checkpoint.get("step", 0)
            best_loss = checkpoint.get("loss", float("inf"))
            print(f"✅ Loaded checkpoint at step {step} with loss {best_loss:.4f}")
        except Exception as e:
            print(f"❌ Error loading checkpoint: {e}")
            print("⚠️ Continuing with randomly initialized weights")
            checkpoint = {}
            step, best_loss = 0, float("inf")
            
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
    else:
        print("⚠️ No checkpoint found, starting fresh")
        checkpoint = {}
        step, best_loss = 0, float("inf")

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
    model.train()

    # ---- Dataset ----
    dataset = ReasoningDataset("fine_tuned_data/merged_dataset.json", sp, max_len=config.max_seq_len)
    dataloader = DataLoader(dataset, batch_size=config.batch_size,
                            shuffle=True, collate_fn=collate_fn)

    # ---- Optimizer + Scaler ----
    optimizer = AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    scaler = GradScaler(enabled=config.use_amp)

    # ---- Resume optimizer if available ----
    if "optimizer_states" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_states"][0])
        print("✅ Optimizer state restored")
    if "scaler_state" in checkpoint:
        scaler.load_state_dict(checkpoint["scaler_state"])
        print("✅ Scaler state restored")

    # ---- Training ----
    loss_fn = nn.CrossEntropyLoss(ignore_index=-100)
    
    print("Starting training...")
    for epoch in trange(3, desc="Epochs"):  # trange for epoch progress
        epoch_loss = 0.0
        num_batches = len(dataloader)
        
        # Use tqdm for the batch loop to show progress bar
        with tqdm(dataloader, desc=f"Epoch {epoch+1}", leave=True) as pbar:
            for batch in pbar:
                step += 1
                input_ids, labels = [x.cuda() for x in batch]

                with autocast(enabled=config.use_amp):
                    logits = model(input_ids)
                    shift_logits = logits[:, :-1, :].contiguous()
                    shift_labels = labels[:, 1:].contiguous()
                    loss = loss_fn(shift_logits.view(-1, shift_logits.size(-1)),
                                   shift_labels.view(-1))

                scaler.scale(loss).backward()
                
                current_loss = loss.item()
                epoch_loss += current_loss

                if step % config.gradient_accumulation_steps == 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)

                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad()

                # Update progress bar with loss and ETA
                pbar.set_postfix({"loss": f"{current_loss:.4f}", "best": f"{best_loss:.4f}"})
                
                # Save regular checkpoint at intervals
                if step % config.checkpoint_every_steps == 0:
                    # Save numbered checkpoint
                    save_path = os.path.join(config.checkpoint_dir, f"finetune_step{step}.pt")
                    os.makedirs(config.checkpoint_dir, exist_ok=True)
                    torch.save({
                        'model': model.state_dict(),
                        'optimizer_states': [optimizer.state_dict()],
                        'scaler_state': scaler.state_dict(),
                        'step': step,
                        'loss': current_loss,
                        'config': config
                    }, save_path)
                    print(f"\n💾 Saved checkpoint: {save_path}")
                    
                    # Always save latest.pt
                    latest_path = os.path.join(config.checkpoint_dir, "latest.pt")
                    torch.save({
                        'model': model.state_dict(),
                        'optimizer_states': [optimizer.state_dict()],
                        'scaler_state': scaler.state_dict(),
                        'step': step,
                        'loss': current_loss,
                        'config': config
                    }, latest_path)
                    print(f"💾 Saved latest checkpoint: {latest_path}")
                
                # Save the best model if we have a new best loss
                if current_loss < best_loss:
                    best_loss = current_loss
                    best_path = os.path.join(config.checkpoint_dir, "best_model_finetuned.pt")
                    os.makedirs(config.checkpoint_dir, exist_ok=True)
                    torch.save({
                        'model': model.state_dict(),
                        'optimizer_states': [optimizer.state_dict()],
                        'scaler_state': scaler.state_dict(),
                        'step': step,
                        'loss': best_loss,
                        'config': config
                    }, best_path)
                    print(f"\n🏆 New best model saved with loss: {best_loss:.4f}")
            
            # Calculate and display average epoch loss at the end of each epoch
            avg_epoch_loss = epoch_loss / num_batches
            print(f"\nEpoch {epoch+1} completed. Average loss: {avg_epoch_loss:.4f}")

        # Run evaluation at end of epoch
        test_prompt = "If it is raining, then the ground is wet. It is currently raining. Is the ground wet?"
        print("\n🔎 Evaluation example:")
        print("Prompt:", test_prompt)
        print("Generated:", generate(model, sp, f"User: {test_prompt}\nAssistant:"))
        
    print(f"Training complete! Best model saved with loss: {best_loss:.4f}")


if __name__ == "__main__":
    train()
