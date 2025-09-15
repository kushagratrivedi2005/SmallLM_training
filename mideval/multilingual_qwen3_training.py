#!/usr/bin/env python3
"""
Minimal Qwen3 with Multilingual Data Streaming
Features: Space-efficient checkpoints, C4+Sangraha streaming, token counting, resume training
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, IterableDataset
from torch.cuda.amp import autocast, GradScaler
import math
import time
import json
import os
from dataclasses import dataclass
from typing import Optional, List, Iterator
import sentencepiece as spm
from tqdm import tqdm
from datasets import load_dataset

from minimal_qwen3_pretraining import (
    repeat_kv, zeropower_via_newtonschulz5, Muon, Rotary, 
    Qwen3Attention, SwiGLU, TransformerBlock, Qwen3Model, Config
)

@dataclass
class MultilingualConfig:
    # Model architecture (150M params)
    d_model: int = 768
    n_heads: int = 12
    n_layers: int = 12
    d_ff: int = 3072
    n_kv_heads: int = 6  # GQA
    
    # Training (hybrid approach: steps for mechanics, tokens for progress)
    batch_size: int = 12
    max_tokens: int = 2_600_000_000  # Total tokens to process (2.6B)
    max_steps: int = 200_000          # Maximum training steps (safety limit)
    gradient_accumulation_steps: int = 8
    learning_rate: float = 6e-5
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    
    # Data token distribution
    english_ratio: float = 0.52      # 52% English
    hindi_ratio: float = 0.45        # 45% Hindi  
    mizo_ratio: float = 0.03      # 3% Mizo (4x oversampled)
    mizo_oversample: int = 4      # 4x oversampling
    
    # Checkpointing (step-based for consistency, overwrites to save space)
    checkpoint_every_steps: int = 1000  # Checkpoint every 1000 steps
    checkpoint_dir: str = "checkpoints"
    
    # Data
    max_seq_len: int = 512
    vocab_size: int = 40000
    
    # Technical
    use_amp: bool = True
    dropout: float = 0.1
    rms_norm_eps: float = 1e-6
    
    def __post_init__(self):
        self.d_k = self.d_model // self.n_heads
        assert self.d_model % self.n_heads == 0
        assert self.n_heads % self.n_kv_heads == 0
        self.n_kv_groups = self.n_heads // self.n_kv_heads
        
        # Calculate exact token counts based on ratios
        self.english_tokens = int(self.max_tokens * self.english_ratio)
        self.hindi_tokens = int(self.max_tokens * self.hindi_ratio)
        self.mizo_tokens = int(self.max_tokens * self.mizo_ratio)
        
        print(f"📊 Token distribution:")
        print(f"   English: {self.english_tokens:,} ({self.english_ratio:.1%})")
        print(f"   Hindi: {self.hindi_tokens:,} ({self.hindi_ratio:.1%})")
        print(f"   Mizo: {self.mizo_tokens:,} ({self.mizo_ratio:.1%}, {self.mizo_oversample}x oversampled)")
        print(f"   Total: {self.max_tokens:,} tokens")

class StreamingMultilingualDataset(IterableDataset):
    def __init__(self, tokenizer_path: str, config: MultilingualConfig, resume_tokens: int = 0):
        print(f"🔤 Loading tokenizer from {tokenizer_path}")
        self.tokenizer = spm.SentencePieceProcessor(model_file=tokenizer_path)
        self.config = config
        self.resume_tokens = resume_tokens
        self.tokens_processed = 0
        
        print(f"📊 Target tokens - English: {config.english_tokens:,}, Hindi: {config.hindi_tokens:,}, Mizo: {config.mizo_tokens:,}")
        print(f"🔄 Mizo oversampling: {config.mizo_oversample}x")
        print(f"🎯 Total target: {config.max_tokens:,} tokens")
        if resume_tokens > 0:
            print(f"⏭️ Resuming from {resume_tokens:,} tokens")
    
    def _stream_english_data(self) -> Iterator[List[int]]:
        """Stream English data from local files"""
        english_processed = 0
        target = self.config.english_tokens
        
        english_files = [
            "output/english_train.txt",
        ]
        
        # Load all english data first
        english_sentences = []
        for file_path in english_files:
            if os.path.exists(file_path):
                print(f"   Loading English: {file_path}")
                with open(file_path, 'r', encoding='utf-8') as f:
                    for line in f:
                        if line.strip():
                            tokens = self.tokenizer.encode(line.strip())
                            if tokens:
                                english_sentences.append(tokens)
                                english_processed += len(tokens)
                                if english_processed >= target:
                                    break
        
        print(f"📚 English sentences loaded: {len(english_sentences):,}")
        
        # Yield english sentences
        for tokens in english_sentences:
            yield tokens
    
    def _stream_hindi_data(self) -> Iterator[List[int]]:
        """Stream Hindi data from local files"""
        hindi_processed = 0
        target = self.config.hindi_tokens
        
        hindi_files = [
            "output/hindi_train.txt",
        ]
        
        # Load all hindi data first
        hindi_sentences = []
        for file_path in hindi_files:
            if os.path.exists(file_path):
                print(f"   Loading Hindi: {file_path}")
                with open(file_path, 'r', encoding='utf-8') as f:
                    for line in f:
                        if line.strip():
                            tokens = self.tokenizer.encode(line.strip())
                            if tokens:
                                hindi_sentences.append(tokens)
                                hindi_processed += len(tokens)
                                if hindi_processed >= target:
                                    break
        
        print(f"📚 Hindi sentences loaded: {len(hindi_sentences):,}")
        
        # Yield hindi sentences
        for tokens in hindi_sentences:
            yield tokens
    
    def _stream_mizo_data(self) -> Iterator[List[int]]:
        """Stream Mizo data with oversampling"""
        mizo_files = [
            "output/mizo_train.txt",
        ]
        
        # Load all mizo data first
        mizo_sentences = []
        for file_path in mizo_files:
            if os.path.exists(file_path):
                print(f"   Loading Mizo: {file_path}")
                with open(file_path, 'r', encoding='utf-8') as f:
                    for line in f:
                        if line.strip():
                            tokens = self.tokenizer.encode(line.strip())
                            if tokens:
                                mizo_sentences.append(tokens)
        
        print(f"📚 Mizo sentences: {len(mizo_sentences):,} (will oversample {self.config.mizo_oversample}x)")
        
        # Yield sentences repeatedly with oversampling
        import random
        random.shuffle(mizo_sentences)  # Shuffle for better mixing
        
        sentences_yielded = 0
        target_yields = len(mizo_sentences) * self.config.mizo_oversample
        
        while sentences_yielded < target_yields:
            for tokens in mizo_sentences:
                if sentences_yielded >= target_yields:
                    break
                yield tokens
                sentences_yielded += 1
            
            # Reshuffle for next round
            if sentences_yielded < target_yields:
                random.shuffle(mizo_sentences)
    
    def __iter__(self):
        """Stream all data sources simultaneously with proper mixing"""
        import random
        
        # Create iterators for each language
        english_iter = self._stream_english_data()
        hindi_iter = self._stream_hindi_data()
        mizo_iter = self._stream_mizo_data()
        
        # Calculate mixing probabilities based on target token ratios
        total_tokens = self.config.english_tokens + self.config.hindi_tokens + self.config.mizo_tokens
        eng_prob = self.config.english_tokens / total_tokens
        hin_prob = self.config.hindi_tokens / total_tokens  
        san_prob = self.config.mizo_tokens / total_tokens
        
        print(f"🌍 Multilingual mixing ratios: EN={eng_prob:.1%}, HI={hin_prob:.1%}, MZ={san_prob:.1%}")
        
        all_tokens = []
        # Note that we're using "mz" for Mizo language code 
        tokens_by_lang = {'en': 0, 'hi': 0, 'mz': 0}
        
        # Preload some tokens from each language
        try:
            eng_batch = next(english_iter)
            hin_batch = next(hindi_iter) 
            mz_batch = next(mizo_iter)
        except StopIteration:
            print("⚠️ One or more data sources exhausted early")
            return
        
        while (tokens_by_lang['en'] < self.config.english_tokens or 
               tokens_by_lang['hi'] < self.config.hindi_tokens or 
               tokens_by_lang['mz'] < self.config.mizo_tokens):
            
            # Decide which language to sample from based on current ratios vs target
            current_total = sum(tokens_by_lang.values())
            if current_total == 0:
                # First batch - use random selection
                lang_choice = random.choices(['en', 'hi', 'mz'], 
                                           weights=[eng_prob, hin_prob, san_prob])[0]
            else:
                # Adjust probabilities based on current vs target ratios
                current_en_ratio = tokens_by_lang['en'] / current_total if current_total > 0 else 0
                current_hi_ratio = tokens_by_lang['hi'] / current_total if current_total > 0 else 0
                current_mz_ratio = tokens_by_lang['mz'] / current_total if current_total > 0 else 0
                
                # Boost probability for languages that are behind their target
                adj_eng_prob = max(0.1, eng_prob + (eng_prob - current_en_ratio))
                adj_hin_prob = max(0.1, hin_prob + (hin_prob - current_hi_ratio))
                adj_mz_prob = max(0.1, san_prob + (san_prob - current_mz_ratio))
                
                # Normalize
                total_adj = adj_eng_prob + adj_hin_prob + adj_mz_prob
                adj_eng_prob /= total_adj
                adj_hin_prob /= total_adj
                adj_mz_prob /= total_adj
                
                lang_choice = random.choices(['en', 'hi', 'mz'], 
                                           weights=[adj_eng_prob, adj_hin_prob, adj_mz_prob])[0]
            
            # Get tokens from chosen language
            try:
                if lang_choice == 'en' and tokens_by_lang['en'] < self.config.english_tokens:
                    tokens = eng_batch
                    tokens_by_lang['en'] += len(tokens)
                    eng_batch = next(english_iter)
                elif lang_choice == 'hi' and tokens_by_lang['hi'] < self.config.hindi_tokens:
                    tokens = hin_batch
                    tokens_by_lang['hi'] += len(tokens)
                    hin_batch = next(hindi_iter)
                elif lang_choice == 'mz' and tokens_by_lang['mz'] < self.config.mizo_tokens:
                    tokens = mz_batch
                    tokens_by_lang['mz'] += len(tokens)
                    mz_batch = next(mizo_iter)
                else:
                    # Skip if this language has reached its target
                    continue
                    
            except StopIteration:
                # If a language is exhausted, continue with others
                if lang_choice == 'en':
                    tokens_by_lang['en'] = self.config.english_tokens  # Mark as complete
                elif lang_choice == 'hi':
                    tokens_by_lang['hi'] = self.config.hindi_tokens
                elif lang_choice == 'mz':
                    tokens_by_lang['mz'] = self.config.mizo_tokens
                continue
            
            all_tokens.extend(tokens)
            self.tokens_processed = sum(tokens_by_lang.values())
            
            # Yield sequences when we have enough tokens
            while len(all_tokens) >= self.config.max_seq_len + 1:
                x = all_tokens[:self.config.max_seq_len]
                y = all_tokens[1:self.config.max_seq_len + 1]
                all_tokens = all_tokens[self.config.max_seq_len:]
                yield torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.long)
        
        print(f"✅ Multilingual training complete: EN={tokens_by_lang['en']:,}, HI={tokens_by_lang['hi']:,}, MZ={tokens_by_lang['mz']:,}")

def save_checkpoint(model, optimizers, scaler, step, tokens_processed, loss, config):
    """Save training checkpoint (overwrites previous checkpoint to save space)"""
    os.makedirs(config.checkpoint_dir, exist_ok=True)
    
    # Use fixed checkpoint names instead of step-specific ones
    current_checkpoint = f"{config.checkpoint_dir}/checkpoint_latest.pt"
    backup_checkpoint = f"{config.checkpoint_dir}/checkpoint_backup.pt"
    
    # If current checkpoint exists, move it to backup before saving new one
    if os.path.exists(current_checkpoint):
        if os.path.exists(backup_checkpoint):
            os.remove(backup_checkpoint)  # Remove old backup
        os.rename(current_checkpoint, backup_checkpoint)  # Current -> backup
    
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'optimizer_states': [opt.state_dict() for opt in optimizers],
        'scaler_state': scaler.state_dict() if scaler else None,
        'step': step,
        'tokens_processed': tokens_processed,
        'loss': loss,
        'config': config
    }
    
    torch.save(checkpoint, current_checkpoint)
    print(f"💾 Checkpoint saved: {current_checkpoint} (step {step}, {tokens_processed:,} tokens)")
    
    # Save latest checkpoint info
    with open(f"{config.checkpoint_dir}/latest.json", 'w') as f:
        json.dump({'latest_checkpoint': current_checkpoint, 'step': step, 'tokens_processed': tokens_processed}, f)

def load_checkpoint(checkpoint_path, model, optimizers, scaler):
    """Load training checkpoint"""
    print(f"📂 Loading checkpoint: {checkpoint_path}")
    # Fix for PyTorch 2.6+ - allow loading custom classes safely
    torch.serialization.add_safe_globals([MultilingualConfig])
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    
    for i, optimizer in enumerate(optimizers):
        if i < len(checkpoint['optimizer_states']):
            optimizer.load_state_dict(checkpoint['optimizer_states'][i])
    
    if scaler and checkpoint.get('scaler_state'):
        scaler.load_state_dict(checkpoint['scaler_state'])
    
    return checkpoint['step'], checkpoint['tokens_processed'], checkpoint.get('loss', float('inf'))

def find_latest_checkpoint(checkpoint_dir):
    """Find the latest checkpoint file"""
    latest_json = f"{checkpoint_dir}/latest.json"
    if os.path.exists(latest_json):
        with open(latest_json, 'r') as f:
            data = json.load(f)
            return data['latest_checkpoint']
    
    # Fallback: look for standard checkpoint files
    latest_checkpoint = f"{checkpoint_dir}/checkpoint_latest.pt"
    if os.path.exists(latest_checkpoint):
        return latest_checkpoint
        
    return None

def setup_optimizers(model: nn.Module, config: MultilingualConfig):
    """Setup hybrid optimization"""
    muon_params = []
    adamw_params = []
    
    for name, param in model.named_parameters():
        if (param.ndim == 2 and 'token_embedding' not in name and 
            'norm' not in name and param.requires_grad):
            muon_params.append(param)
        else:
            adamw_params.append(param)
    
    muon_optimizer = Muon(muon_params, lr=config.learning_rate)
    adamw_optimizer = torch.optim.AdamW(adamw_params, lr=config.learning_rate * 0.1, 
                                       weight_decay=config.weight_decay)
    
    return [muon_optimizer, adamw_optimizer]

def train_multilingual_qwen3(config: MultilingualConfig, resume_from: str = None):
    """Train Qwen3 with streaming multilingual data"""
    print(f"🌍 Starting Multilingual Qwen3 training (150M params)")
    print(f"🔧 Config: {config.d_model}d, {config.n_layers}L, {config.n_heads}H, GQA={config.n_kv_heads}")
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"💻 Device: {device}")
    
    # Create model config from multilingual config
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
    
    # Initialize model
    torch.manual_seed(42)
    model = Qwen3Model(model_config).to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"🏗️ Model: {total_params:,} parameters")
    
    # Setup optimizers
    optimizers = setup_optimizers(model, config)
    scaler = GradScaler() if config.use_amp else None
    
    # Resume from checkpoint if specified
    start_step = 0
    resume_tokens = 0
    best_loss = float('inf')
    
    if resume_from:
        try:
            # Handle special "latest" keyword to automatically find the latest checkpoint
            if resume_from == "latest":
                resume_from = find_latest_checkpoint(config.checkpoint_dir)
                if not resume_from:
                    print("⚠️ No checkpoint found for 'latest' - starting from scratch")
                else:
                    print(f"🔍 Found latest checkpoint: {resume_from}")
            
            if resume_from:
                start_step, resume_tokens, best_loss = load_checkpoint(resume_from, model, optimizers, scaler)
                print(f"✅ Resumed from step {start_step}, tokens: {resume_tokens:,}")
        except Exception as e:
            print(f"❌ Failed to load checkpoint: {e}")
    
    # Setup streaming dataset
    tokenizer_path = "multilingual_tokenizer.model"
    dataset = StreamingMultilingualDataset(tokenizer_path, config, resume_tokens)
    dataloader = DataLoader(dataset, batch_size=config.batch_size, num_workers=2)
    
    # Training loop (HYBRID: steps for mechanics, tokens for progress)
    model.train()
    step = start_step
    start_time = time.time()
    tokens_processed = resume_tokens
    
    # Progress bar based on tokens (meaningful progress tracking)
    pbar = tqdm(total=config.max_tokens, initial=resume_tokens, desc="Training", unit="tokens")
    
    for x, y in dataloader:
        # Stop conditions: either max tokens reached OR max steps reached
        if tokens_processed >= config.max_tokens or step >= config.max_steps:
            break
        
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        batch_tokens = x.numel()
        tokens_processed += batch_tokens
        
        # Forward pass
        if config.use_amp:
            with autocast():
                logits = model(x)
                loss = F.cross_entropy(logits.view(-1, config.vocab_size), y.view(-1))
                loss = loss / config.gradient_accumulation_steps
            scaler.scale(loss).backward()
        else:
            logits = model(x)
            loss = F.cross_entropy(logits.view(-1, config.vocab_size), y.view(-1))
            loss = loss / config.gradient_accumulation_steps
            loss.backward()
        
        # Optimizer step
        if (step + 1) % config.gradient_accumulation_steps == 0:
            if config.use_amp:
                for optimizer in optimizers:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
                for optimizer in optimizers:
                    scaler.step(optimizer)
                    optimizer.zero_grad()
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
                for optimizer in optimizers:
                    optimizer.step()
                    optimizer.zero_grad()
        
        # Logging at each step
        with torch.no_grad():
            acc = (logits.argmax(dim=-1) == y).float().mean()
            ppl = math.exp(min(loss.item() * config.gradient_accumulation_steps, 20))
            current_loss = loss.item() * config.gradient_accumulation_steps
            progress = tokens_processed / config.max_tokens * 100
            
            pbar.set_postfix({
                'loss': f'{current_loss:.4f}',
                'acc': f'{acc:.3f}',
                'ppl': f'{ppl:.1f}',
                'step': f'{step}',
                'progress': f'{progress:.1f}%',
                'tokens': f'{tokens_processed//1000000}M/{config.max_tokens//1000000}M'
            })
            
            if current_loss < best_loss:
                best_loss = current_loss
        
        # Checkpoint saving (step-based for consistent timing)
        if step % config.checkpoint_every_steps == 0 and step > start_step:
            print(f"\nSaving checkpoint at step {step}, {tokens_processed:,} tokens processed")
            save_checkpoint(model, optimizers, scaler, step, tokens_processed, 
                          loss.item() * config.gradient_accumulation_steps, config)
        
        step += 1
        # Update progress bar with token count
        pbar.update(batch_tokens)
    
    pbar.close()
    
    # Save final checkpoint
    save_checkpoint(model, optimizers, scaler, step, tokens_processed, best_loss, config)
    
    total_time = time.time() - start_time
    print(f"✅ Training completed in {total_time/60:.1f} minutes")
    print(f"🔢 Total steps: {step:,}")
    print(f"🔤 Total tokens processed: {tokens_processed:,}")
    print(f"🏆 Best loss: {best_loss:.4f}")
    
    return model

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Train Multilingual Qwen3 (Hybrid: Steps for mechanics, Tokens for progress)')
    parser.add_argument('--max-tokens', type=int, default=2_600_000_000, help='Total tokens to process (default: 2.6B)')
    parser.add_argument('--max-steps', type=int, default=200_000, help='Maximum training steps (default: 200K)')
    parser.add_argument('--checkpoint-every-steps', type=int, default=5000, help='Save checkpoint every N steps')
    parser.add_argument('--english-ratio', type=float, default=0.52, help='English token ratio (default: 0.52)')
    parser.add_argument('--hindi-ratio', type=float, default=0.45, help='Hindi token ratio (default: 0.45)')
    parser.add_argument('--mizo-ratio', type=float, default=0.03, help='Mizo token ratio (default: 0.03)')
    parser.add_argument('--mizo-oversample', type=int, default=4, help='Mizo oversampling factor')
    parser.add_argument('--resume-from', type=str, help='Resume from checkpoint path or "latest" for latest checkpoint')
    parser.add_argument('--test-mode', action='store_true', help='Use reduced tokens for testing')
    
    args = parser.parse_args()
    
    # Check system
    print(f"🔍 PyTorch version: {torch.__version__}")
    if torch.cuda.is_available():
        print(f"🚀 GPU: {torch.cuda.get_device_name()}")
        print(f"💾 VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    
    # Configuration for 150M parameter model
    config = MultilingualConfig(
        # 150M parameter model
        d_model=768,
        n_heads=12, 
        n_layers=12,
        n_kv_heads=6,  # GQA
        d_ff=3072,
        
        # Training (hybrid approach)
        batch_size=12,
        max_tokens=args.max_tokens if not args.test_mode else 1_000_000,  # 1M for testing
        max_steps=args.max_steps,
        learning_rate=6e-5,
        gradient_accumulation_steps=8,

        # Data distribution ratios
        english_ratio=args.english_ratio,
        hindi_ratio=args.hindi_ratio,
        mizo_ratio=args.mizo_ratio,
        mizo_oversample=args.mizo_oversample,
        
        # Checkpointing (step-based for consistency)
        checkpoint_every_steps=args.checkpoint_every_steps,
        checkpoint_dir="checkpoints"
    )
    
    if args.test_mode:
        print("🧪 Test mode: Using reduced token count (1M total)")
    
    print(f"🎯 Training on {config.max_tokens:,} tokens total")
    print(f"📊 Distribution: EN={config.english_ratio:.1%}, HI={config.hindi_ratio:.1%}, Mizo={config.mizo_ratio:.1%} ({config.mizo_oversample}x)")
    print(f"⚡ Hybrid approach: Steps for training mechanics, tokens for progress tracking")
    
    # Train model
    model = train_multilingual_qwen3(config, resume_from=args.resume_from)
    print("🎉 Multilingual Qwen3 training complete!")
