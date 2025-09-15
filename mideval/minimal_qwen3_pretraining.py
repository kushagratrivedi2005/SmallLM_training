#!/usr/bin/env python3
"""
Minimal Qwen3 Pre-training Script
Optimized for fast training with Grouped Query Attention
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import autocast, GradScaler
import math
import time
from dataclasses import dataclass
from typing import Optional, List
from transformers import AutoTokenizer
from datasets import load_dataset
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# Configuration
# ============================================================================

@dataclass
class Config:
    # Model architecture
    d_model: int = 384
    n_heads: int = 8
    n_layers: int = 6
    d_ff: int = 1536
    n_kv_heads: int = 4  # GQA: fewer KV heads than query heads
    
    # Training 
    batch_size: int = 24
    max_steps: int = 2000
    gradient_accumulation_steps: int = 4
    learning_rate: float = 1e-4
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    
    # Data
    max_seq_len: int = 512
    num_documents: int = 2000
    max_tokens: int = 500000
    
    # Technical
    use_amp: bool = True
    dropout: float = 0.1
    rms_norm_eps: float = 1e-6
    vocab_size: Optional[int] = None
    
    def __post_init__(self):
        self.d_k = self.d_model // self.n_heads
        assert self.d_model % self.n_heads == 0
        assert self.n_heads % self.n_kv_heads == 0
        self.n_kv_groups = self.n_heads // self.n_kv_heads

# ============================================================================
# Core Components
# ============================================================================

def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Repeat key/value heads for Grouped Query Attention"""
    batch, num_kv_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_kv_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_kv_heads * n_rep, slen, head_dim)

@torch.compile
def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Newton-Schulz iteration for Muon optimizer"""
    assert G.ndim >= 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
    
    if G.size(-2) > G.size(-1):
        X = X.mT
    
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * A @ A
        X = a * X + B @ X
    
    if G.size(-2) > G.size(-1):
        X = X.mT
    
    return X

class Muon(torch.optim.Optimizer):
    """Muon optimizer with Newton-Schulz orthogonalization"""
    def __init__(self, params, lr=0.02, momentum=0.95, nesterov=True, ns_steps=5):
        defaults = dict(lr=lr, momentum=momentum, nesterov=nesterov, ns_steps=ns_steps)
        super().__init__(params, defaults)
    
    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                
                g = p.grad
                state = self.state[p]
                
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(g)
                
                buf = state["momentum_buffer"]
                buf.lerp_(g, 1 - group["momentum"])
                g = g.lerp_(buf, group["momentum"]) if group["nesterov"] else buf
                g = zeropower_via_newtonschulz5(g, steps=group["ns_steps"])
                p.add_(g.view_as(p), alpha=-group["lr"] * max(1, p.size(-2) / p.size(-1))**0.5)

class Rotary(nn.Module):
    """Rotary Position Embeddings"""
    def __init__(self, dim: int, max_seq_len: int):
        super().__init__()
        angular_freq = (1 / 10000) ** torch.linspace(0, 1, steps=dim//4, dtype=torch.float32)
        angular_freq = torch.cat([angular_freq, angular_freq.new_zeros(dim//4)])
        t = torch.arange(max_seq_len, dtype=torch.float32)
        theta = torch.einsum("i,j -> ij", t, angular_freq)
        self.register_buffer('cos', theta.cos(), persistent=False)
        self.register_buffer('sin', theta.sin(), persistent=False)
    
    def forward(self, x):
        cos = self.cos[None, :x.size(-3), None, :]
        sin = self.sin[None, :x.size(-3), None, :]
        x1, x2 = x.to(dtype=torch.float32).chunk(2, dim=-1)
        y1 = x1 * cos + x2 * sin
        y2 = x1 * (-sin) + x2 * cos
        return torch.cat((y1, y2), -1).type_as(x)

class Qwen3Attention(nn.Module):
    """Qwen3 Attention with Grouped Query Attention"""
    def __init__(self, config: Config):
        super().__init__()
        self.d_model = config.d_model
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.n_kv_groups = config.n_kv_groups
        self.d_k = config.d_k
        
        # Projections
        self.q_proj = nn.Linear(self.d_model, self.n_heads * self.d_k, bias=False)
        self.k_proj = nn.Linear(self.d_model, self.n_kv_heads * self.d_k, bias=False)
        self.v_proj = nn.Linear(self.d_model, self.n_kv_heads * self.d_k, bias=False)
        self.o_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        
        # QK Normalization
        self.q_norm = nn.RMSNorm(self.d_k, eps=config.rms_norm_eps)
        self.k_norm = nn.RMSNorm(self.d_k, eps=config.rms_norm_eps)
        
        self.rotary = Rotary(self.d_k, config.max_seq_len)
        self.dropout = config.dropout
    
    def forward(self, x):
        batch_size, seq_len = x.size(0), x.size(1)
        
        # Project Q, K, V
        q = self.q_proj(x).view(batch_size, seq_len, self.n_heads, self.d_k)
        k = self.k_proj(x).view(batch_size, seq_len, self.n_kv_heads, self.d_k)
        v = self.v_proj(x).view(batch_size, seq_len, self.n_kv_heads, self.d_k)
        
        # QK Norm
        q = self.q_norm(q)
        k = self.k_norm(k)
        
        # Apply RoPE
        q = self.rotary(q.permute(0, 2, 1, 3)).permute(0, 2, 1, 3)
        k = self.rotary(k.permute(0, 2, 1, 3)).permute(0, 2, 1, 3)
        
        # Transpose to (batch, n_heads, seq_len, d_k)
        Q = q.transpose(1, 2)
        K = k.transpose(1, 2)  
        V = v.transpose(1, 2)
        
        # Grouped Query Attention
        K = repeat_kv(K, self.n_kv_groups)
        V = repeat_kv(V, self.n_kv_groups)
        
        # Attention
        attn_output = F.scaled_dot_product_attention(
            Q, K, V, is_causal=True, dropout_p=self.dropout if self.training else 0.0
        )
        
        # Reshape and project
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.view(batch_size, seq_len, self.d_model)
        return self.o_proj(attn_output)

class SwiGLU(nn.Module):
    """SwiGLU Feed Forward Network"""
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)
    
    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

class TransformerBlock(nn.Module):
    """Transformer block with pre-norm"""
    def __init__(self, config: Config):
        super().__init__()
        self.attention = Qwen3Attention(config)
        self.feed_forward = SwiGLU(config.d_model, config.d_ff)
        self.norm1 = nn.RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.norm2 = nn.RMSNorm(config.d_model, eps=config.rms_norm_eps)
    
    def forward(self, x):
        x = x + self.attention(self.norm1(x))
        x = x + self.feed_forward(self.norm2(x))
        return x

class Qwen3Model(nn.Module):
    """Minimal Qwen3 Language Model"""
    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layers)])
        self.norm = nn.RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        
        # Tie weights
        self.lm_head.weight = self.token_embedding.weight
        
        # Initialize weights
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
    
    def forward(self, x):
        x = self.token_embedding(x) * math.sqrt(self.config.d_model)
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        return self.lm_head(x)

# ============================================================================
# Data Loading
# ============================================================================

class TextDataset(Dataset):
    def __init__(self, tokens: List[int], seq_len: int):
        self.tokens = tokens
        self.seq_len = seq_len
    
    def __len__(self):
        return max(0, len(self.tokens) - self.seq_len)
    
    def __getitem__(self, idx):
        x = torch.tensor(self.tokens[idx:idx + self.seq_len], dtype=torch.long)
        y = torch.tensor(self.tokens[idx + 1:idx + self.seq_len + 1], dtype=torch.long)
        return x, y

def load_data(config: Config):
    """Load and tokenize data"""
    print("📚 Loading tokenizer and data...")
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM-135M")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    config.vocab_size = tokenizer.vocab_size
    
    # Load dataset
    dataset = load_dataset("HuggingFaceTB/smollm-corpus", "cosmopedia-v2", 
                          split="train", streaming=True)
    
    # Process texts
    texts = []
    for i, item in enumerate(dataset):
        if i >= config.num_documents:
            break
        texts.append(item["text"][:2000])  # Truncate for speed
    
    # Tokenize
    print("🔤 Tokenizing...")
    all_tokens = []
    for text in tqdm(texts, desc="Tokenizing"):
        tokens = tokenizer.encode(text, add_special_tokens=False)
        all_tokens.extend(tokens)
    
    tokens = all_tokens[:config.max_tokens]
    print(f"✅ Using {len(tokens):,} tokens")
    
    return tokenizer, tokens

# ============================================================================
# Training
# ============================================================================

def setup_optimizers(model: nn.Module, config: Config):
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

def train_model(config: Config):
    """Main training function"""
    print(f"🚀 Starting Qwen3 training")
    print(f"🔧 Config: {config.d_model}d, {config.n_layers}L, {config.n_heads}H, GQA={config.n_kv_heads}")
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"💻 Device: {device}")
    
    # Load data
    tokenizer, tokens = load_data(config)
    dataset = TextDataset(tokens, config.max_seq_len)
    
    # Split data
    val_size = len(dataset) // 10
    train_size = len(dataset) - val_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size], 
        generator=torch.Generator().manual_seed(42)
    )
    
    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, 
                             shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=config.batch_size, 
                           shuffle=False, num_workers=2, pin_memory=True)
    
    print(f"📊 Data: {len(train_dataset)} train, {len(val_dataset)} val samples")
    
    # Initialize model
    torch.manual_seed(42)
    model = Qwen3Model(config).to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"🏗️ Model: {total_params:,} parameters")
    
    # Setup optimizers
    optimizers = setup_optimizers(model, config)
    scaler = GradScaler() if config.use_amp else None
    
    # Training loop
    model.train()
    step = 0
    start_time = time.time()
    pbar = tqdm(total=config.max_steps, desc="Training")
    
    while step < config.max_steps:
        for x, y in train_loader:
            if step >= config.max_steps:
                break
            
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            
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
            
            # Logging
            if step % 50 == 0:
                with torch.no_grad():
                    acc = (logits.argmax(dim=-1) == y).float().mean()
                    ppl = math.exp(min(loss.item() * config.gradient_accumulation_steps, 20))
                    pbar.set_postfix({
                        'loss': f'{loss.item() * config.gradient_accumulation_steps:.4f}',
                        'acc': f'{acc:.3f}',
                        'ppl': f'{ppl:.1f}'
                    })
            
            step += 1
            if step % 10 == 0:
                pbar.update(10)
    
    pbar.close()
    
    # Save model
    torch.save({
        'model_state_dict': model.state_dict(),
        'config': config,
        'step': step
    }, 'qwen3_model.pt')
    
    total_time = time.time() - start_time
    print(f"✅ Training completed in {total_time/60:.1f} minutes")
    print(f"💾 Model saved to 'qwen3_model.pt'")
    
    return model

# ============================================================================
# Main
# ============================================================================

if __name__ == "__main__":
    # Check system
    print(f"🔍 PyTorch version: {torch.__version__}")
    if torch.cuda.is_available():
        print(f"🚀 GPU: {torch.cuda.get_device_name()}")
        print(f"💾 VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    
    # Configuration - easily adjustable parameters
    config = Config(
        # Model size
        d_model=384,
        n_heads=8, 
        n_layers=6,
        n_kv_heads=4,  # GQA: 4 KV heads for 8 query heads
        
        # Training
        batch_size=24,
        max_steps=2000,
        learning_rate=1e-4,
        
        # Data
        max_seq_len=512,
        num_documents=2000,
        max_tokens=500000
    )
    
    # Train model
    model = train_model(config)
    print("🎉 Done!")
