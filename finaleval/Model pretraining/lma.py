"""Sangraha Trilingual Small Language Model Training Script

This is the consolidated executable version of the `slm_train.ipynb` notebook.

Features:
  * Streaming multilingual (hindi / english / mizo) packed dataset (line-based)
  * Qwen-style architecture: RoPE, GQA, RMSNorm, SwiGLU, weight tying
  * Gradient accumulation, AMP (torch.amp.autocast), optional gradient checkpointing
  * Warmup + cosine LR schedule
  * Resume from last checkpoint (`checkpoints/last.pt`)
  * Best checkpoint saving on val improvement (`checkpoints/best.pt`)
  * Periodic step checkpoints (`checkpoints/step_XXXX.pt`)
  * Benchmark helper
  * Text generation utility (top-k sampling)
  * Optional Muon+AdamW hybrid optimizer (disabled by default)

Usage examples (PowerShell):
  python train.py --target-tokens 3000000000 --global-batch 16
  python train.py --benchmark-only
  python train.py --generate --prompt "English: The quick brown fox" --max-new 60
  python train.py --resume  # forces resume if checkpoint exists

Tip: Lower --global-batch if you hit CUDA OOM.
"""

from __future__ import annotations
import os, math, time, json, random, itertools, argparse, sys
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Dict, List, Iterator, Optional

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import IterableDataset
from torch.utils.checkpoint import checkpoint
import sentencepiece as spm

# ---------------------- Utilities & Configuration ---------------------- #
def _safe_cuda_probe():
	"""Safely query CUDA status at import time.

	If CUDA is misconfigured (common when driver/toolkit mismatch or an env var
	like CUDA_VISIBLE_DEVICES was changed mid-session) we fall back to CPU instead
	of throwing an exception that aborts the script before argument parsing.
	"""
	try:
		if not torch.cuda.is_available():
			print('CUDA not available -> using CPU')
			return 'cpu'
		try:
			count = torch.cuda.device_count()
			cur = torch.cuda.current_device() if count > 0 else 'n/a'
			name = torch.cuda.get_device_name(cur) if count > 0 else 'n/a'
			print(f'CUDA available: devices={count} current={cur} name={name}')
			return 'cuda'
		except Exception as inner:
			print(f'CUDA initialization error ({inner!r}) -> falling back to CPU')
			return 'cpu'
	except Exception as e:
		print(f'CUDA probe failed ({e!r}) -> using CPU')
		return 'cpu'

_PROBED_DEVICE = _safe_cuda_probe()

def set_seed(seed: int = 42):
	random.seed(seed)
	torch.manual_seed(seed)
	if torch.cuda.is_available():
		torch.cuda.manual_seed_all(seed)

@dataclass
class TrainConfig:
	data_dir: Path = Path('output')
	tokenizer_path: Path = Path('multilingual_tokenizer.model')  # Changed from tokenizer_dir
	langs: List[str] = None  # set in __post_init__
	seq_len: int = 2048
	global_batch: int = 32
	micro_batch: int = 8
	lr: float = 3e-4
	warmup_steps: int = 2000
	target_tokens: int = 3_000_000_000  # ~3B
	eval_interval: int = 0              # computed
	ckpt_interval: int = 0              # computed
	print_interval: int = 50
	print_throughput_interval: int = 20
	weight_decay: float = 0.1
	grad_clip: float = 1.0
	sampling_mode: str = 'proportional'     # or 'proportional'
	sampling_window: int = 1000         # controls ratio stability window
	use_gradient_checkpointing: bool = True
	use_torch_compile: bool = False
	use_hybrid: bool = False            # Muon+AdamW (off by default)
	muon_lr_scale: float = 1.0          # relative scale if enabling hybrid
	dataset_debug: bool = False         # suppress PackedDataset internal prints unless True
	best_metric: str = 'val_loss'       # 'val_loss' or 'train_ma'
	train_ma_window: int = 100          # window for moving average training loss if used
	device: str = _PROBED_DEVICE
	# internal / derived
	acc_steps: int = 0
	tokens_per_step: int = 0
	max_steps: int = 0

	def __post_init__(self):
		if self.langs is None:
			self.langs = ['hindi','english','mizo']
		self.acc_steps = max(1, self.global_batch // self.micro_batch)
		self.tokens_per_step = self.global_batch * self.seq_len
		self.max_steps = math.ceil(self.target_tokens / self.tokens_per_step)
		# dynamic cadence
		self.eval_interval = max(200, self.max_steps // 1000)
		self.ckpt_interval = max(2000, self.max_steps // 50)
		if self.warmup_steps > self.max_steps // 20:
			self.warmup_steps = max(1, self.max_steps // 20)

# ---------------------- SentencePiece Tokenizer Wrapper ---------------------- #
class SentencePieceTokenizer:
	"""Wrapper for SentencePiece tokenizer to match expected interface."""
	
	def __init__(self, model_path: str):
		self.sp = spm.SentencePieceProcessor()
		self.sp.load(model_path)
		
		# Define special token IDs - adjust these based on your tokenizer
		self.pad_token_id = self.sp.pad_id() if self.sp.pad_id() != -1 else 0
		self.unk_token_id = self.sp.unk_id() if self.sp.unk_id() != -1 else 1
		self.bos_token_id = self.sp.bos_id() if self.sp.bos_id() != -1 else 2
		self.eos_token_id = self.sp.eos_id() if self.sp.eos_id() != -1 else 3
		
		# For compatibility with the existing code
		self.vocab_size = self.sp.vocab_size()
	
	def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
		"""Encode text to token IDs."""
		if isinstance(text, str):
			return self.sp.encode(text, out_type=int)
		else:
			# Handle batch encoding
			return [self.sp.encode(t, out_type=int) for t in text]
	
	def decode(self, token_ids: List[int], skip_special_tokens: bool = True) -> str:
		"""Decode token IDs back to text."""
		if isinstance(token_ids, torch.Tensor):
			token_ids = token_ids.tolist()
		return self.sp.decode(token_ids)
	
	def __call__(self, text, add_special_tokens: bool = True, return_tensors: str = None):
		"""Match the interface expected by the existing code."""
		if isinstance(text, str):
			encoded = self.encode(text, add_special_tokens)
			if return_tensors == 'pt':
				return {'input_ids': torch.tensor([encoded])}
			return {'input_ids': [encoded]}
		else:
			# Batch processing
			encoded_batch = [self.encode(t, add_special_tokens) for t in text]
			if return_tensors == 'pt':
				return {'input_ids': [torch.tensor(enc) for enc in encoded_batch]}
			return {'input_ids': encoded_batch}

# ---------------------- Dataset ---------------------- #

def iter_lines(lang: str, split: str, data_dir: Path) -> Iterator[str]:
	path = data_dir / f'{lang}_{split}.txt'
	if not path.exists():
		return
	with open(path, 'r', encoding='utf-8') as f:
		for line in f:
			line=line.strip()
			if line:
				yield line

def compute_lang_weights(langs: List[str], mode: str, proportions: Dict[str,float]) -> Dict[str,float]:
	if mode == 'proportional':
		return proportions
	return {l:1.0 for l in langs}  # balanced uniform


class PackedDataset(IterableDataset):
	"""Weighted random language sampling with ratio stability (debug instrumented).

	Extensive print statements added for debugging: schedule construction, language
	selection, batching, token packing, and yield events. Output is throttled to
	avoid unbounded console spam once a maximum number of debug lines is reached.
	"""
	def __init__(self, langs: List[str], split: str, tokenizer, seq_len: int,
				 lang_weights: Dict[str,float], data_dir: Path, sampling_window: int = 1000,
				 debug: bool = False):
		self.langs = langs
		self.split = split
		self.tokenizer = tokenizer
		self.seq_len = seq_len
		self.sampling_window = sampling_window
		self.debug = debug
		self._debug_count = 0
		self._debug_limit = 800  # hard cap on lines
		def dbg(msg):
			if self.debug and self._debug_count < self._debug_limit:
				print(f"[PackedDataset {self.split}] {msg}")
				self._debug_count += 1
		self._dbg = dbg
		tot = sum(lang_weights.values())
		self.weights = {l: lang_weights[l]/tot for l in lang_weights}
		self._dbg(f"Init langs={langs} seq_len={seq_len} sampling_window={sampling_window}")
		self._dbg(f"Weights: {self.weights}")
		# Sampling is with replacement: we keep all lines resident and randomly pick
		# each time; if a language has few lines they will be re-used more often but
		# still respect target proportions via the schedule. This satisfies the
		# requirement that we can "reuse a sample" indefinitely without exhaustion.
		# Preload lines per language
		self.lines = {}
		for l in langs:
			file_path = data_dir / f'{l}_{split}.txt'
			if file_path.exists():
				with open(file_path, 'r', encoding='utf-8') as f:
					self.lines[l] = [ln.strip() for ln in f if ln.strip()]
				self._dbg(f"Loaded {len(self.lines[l])} lines for {l}")
			else:
				self._dbg(f"File missing {file_path}, inserting placeholder line for {l}")
			if not self.lines.get(l):
				self.lines[l] = [f"<{l}_EMPTY>"]
		# Counters for realized ratio monitoring
		self.pick_counts = {l:0 for l in langs}
		self.total_picks = 0
		self._build_schedule()

	def _build_schedule(self):
		counts = {}
		base_total = 0
		for l,w in self.weights.items():
			c = max(1, int(round(w * self.sampling_window)))
			counts[l] = c
			base_total += c
		diff = self.sampling_window - base_total
		if diff != 0:
			ordered = sorted(self.weights.items(), key=lambda x:x[1], reverse=True)
			idx=0
			while diff != 0 and ordered:
				lang = ordered[idx % len(ordered)][0]
				old = counts[lang]
				counts[lang] += 1 if diff>0 else -1 if counts[lang] > 1 else 0
				if counts[lang] != old:
					diff += -1 if diff>0 else 1
				idx+=1
		schedule = []
		for l,c in counts.items():
			schedule.extend([l]*c)
		random.shuffle(schedule)
		self.schedule = schedule
		self._sched_idx = 0
		self._dbg(f"Built schedule len={len(schedule)} counts={counts} first20={schedule[:20]}")

	def _pick_lang(self):
		if self._sched_idx >= len(self.schedule):
			self._dbg("Schedule exhausted -> rebuilding")
			self._build_schedule()
		l = self.schedule[self._sched_idx]
		self._sched_idx += 1
		if self._sched_idx % 25 == 0:  # throttle language pick prints
			self._dbg(f"Pick idx={self._sched_idx} lang={l}")
		return l

	def __iter__(self):
		text_buf = []
		pack_batch = 64
		while True:
			l = self._pick_lang()
			line = random.choice(self.lines[l])
			# Update realized pick ratios and occasionally report (lightweight)
			self.pick_counts[l] += 1; self.total_picks += 1
			if self.debug and self.total_picks % 1000 == 0:
				realized = {k: self.pick_counts[k]/self.total_picks for k in self.pick_counts}
				self._dbg(f"Realized ratios (last {self.total_picks} picks): { {k: round(v,4) for k,v in realized.items()} }")
			if len(text_buf) < 3:  # a few early examples
				self._dbg(f"Append line lang={l} sample='{line[:40]}{'...' if len(line)>40 else ''}' buf={len(text_buf)+1}")
			text_buf.append(line)
			if len(text_buf) >= pack_batch:
				self._dbg(f"Tokenizing batch of {len(text_buf)} raw lines")
				# Modified for SentencePiece tokenizer
				batches = [self.tokenizer.encode(text, add_special_tokens=False) for text in text_buf]
				flat = list(itertools.chain.from_iterable(batches))
				self._dbg(f"Flat token count={len(flat)} (target per seq={self.seq_len+1})")
				text_buf.clear()
				yielded=0
				while len(flat) >= self.seq_len + 1:
					window = flat[:self.seq_len+1]
					flat = flat[self.seq_len+1:]
					x = torch.tensor(window[:-1], dtype=torch.long)
					y = torch.tensor(window[1:], dtype=torch.long)
					yielded+=1
					if yielded <= 3:
						self._dbg(f"Yield seq len={x.numel()} remaining_tokens={len(flat)}")
					yield x, y
				if flat:
					self._dbg(f"Leftover {len(flat)} tokens -> decoding back to buffer")
					text_buf.append(self.tokenizer.decode(flat))


# ---------------------- Model ---------------------- #

def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
	batch, num_kv, slen, head_dim = hidden_states.shape
	if n_rep == 1:
		return hidden_states
	hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_kv, n_rep, slen, head_dim)
	return hidden_states.reshape(batch, num_kv * n_rep, slen, head_dim)

@dataclass
class ModelConfig:
	vocab_size: int
	d_model: int = 768
	n_layers: int = 16
	n_heads: int = 12
	n_kv_heads: int = 4
	d_k: int = 64
	d_ff: int = 2048
	dropout: float = 0.0
	max_seq_len: int = 2048
	rms_norm_eps: float = 1e-6
	attention_bias: bool = False
	n_kv_groups: int = 0
	def __post_init__(self):
		if self.n_kv_groups == 0:
			self.n_kv_groups = self.n_heads // self.n_kv_heads

class Rotary(nn.Module):
	def __init__(self, dim: int, max_seq_len: int):
		super().__init__()
		inv_freq = 1.0 / (10000 ** (torch.arange(0, dim, 2).float() / dim))
		t = torch.arange(max_seq_len, dtype=torch.float)
		freqs = torch.einsum('i,j->ij', t, inv_freq)
		emb = torch.cat((freqs, freqs), dim=-1)
		self.register_buffer('cos_cache', emb.cos()[None, None, :, :], persistent=False)
		self.register_buffer('sin_cache', emb.sin()[None, None, :, :], persistent=False)
	def forward(self, x):
		T = x.size(2)
		cos = self.cos_cache[:, :, :T, :].to(x.device)
		sin = self.sin_cache[:, :, :T, :].to(x.device)
		x1, x2 = x[..., ::2], x[..., 1::2]
		x_rot = torch.stack((-x2, x1), dim=-1).reshape_as(x)
		return (x * cos) + (x_rot * sin)

class Qwen3Attention(nn.Module):
	def __init__(self, config: ModelConfig):
		super().__init__()
		self.d_model = config.d_model
		self.n_heads = config.n_heads
		self.n_kv_heads = config.n_kv_heads
		self.n_kv_groups = config.n_kv_groups
		self.d_k = config.d_k
		self.q_proj = nn.Linear(self.d_model, self.n_heads * self.d_k, bias=config.attention_bias)
		self.k_proj = nn.Linear(self.d_model, self.n_kv_heads * self.d_k, bias=config.attention_bias)
		self.v_proj = nn.Linear(self.d_model, self.n_kv_heads * self.d_k, bias=config.attention_bias)
		self.w_o = nn.Linear(self.d_model, self.d_model, bias=False)
		self.q_norm = nn.RMSNorm(self.d_k, eps=config.rms_norm_eps)
		self.k_norm = nn.RMSNorm(self.d_k, eps=config.rms_norm_eps)
		self.rotary = Rotary(self.d_k, config.max_seq_len)
		self.dropout = config.dropout
	def forward(self, x):
		B,T,C = x.shape
		q = self.q_proj(x).view(B,T,self.n_heads,self.d_k)
		k = self.k_proj(x).view(B,T,self.n_kv_heads,self.d_k)
		v = self.v_proj(x).view(B,T,self.n_kv_heads,self.d_k)
		q = self.q_norm(q); k = self.k_norm(k)
		q = self.rotary(q.permute(0,2,1,3)).permute(0,2,1,3)
		k = self.rotary(k.permute(0,2,1,3)).permute(0,2,1,3)
		Q = q.transpose(1,2); K = k.transpose(1,2); V = v.transpose(1,2)
		K = repeat_kv(K, self.n_kv_groups); V = repeat_kv(V, self.n_kv_groups)
		attn = F.scaled_dot_product_attention(Q, K, V, is_causal=True, dropout_p=self.dropout if self.training else 0.0)
		out = attn.transpose(1,2).contiguous().view(B,T,C)
		return self.w_o(out)

class SwiGLUFeedForward(nn.Module):
	def __init__(self, d_model: int, d_ff: int, dropout: float):
		super().__init__()
		self.w1 = nn.Linear(d_model, d_ff, bias=False)
		self.w2 = nn.Linear(d_model, d_ff, bias=False)
		self.w3 = nn.Linear(d_ff, d_model, bias=False)
		self.dropout = nn.Dropout(dropout)
	def forward(self, x):
		return self.dropout(self.w3(F.silu(self.w1(x)) * self.w2(x)))

class TransformerBlock(nn.Module):
	def __init__(self, config: ModelConfig, use_gc: bool):
		super().__init__()
		self.norm1 = nn.RMSNorm(config.d_model, eps=config.rms_norm_eps)
		self.attn = Qwen3Attention(config)
		self.norm2 = nn.RMSNorm(config.d_model, eps=config.rms_norm_eps)
		self.ffn = SwiGLUFeedForward(config.d_model, config.d_ff, config.dropout)
		self.use_gc = use_gc
	def forward(self, x):
		def attn_forward(inp): return self.attn(self.norm1(inp))
		if self.use_gc and self.training:
			x = x + checkpoint(attn_forward, x, use_reentrant=False)
		else:
			x = x + self.attn(self.norm1(x))
		def ffn_forward(inp): return self.ffn(self.norm2(inp))
		if self.use_gc and self.training:
			x = x + checkpoint(ffn_forward, x, use_reentrant=False)
		else:
			x = x + self.ffn(self.norm2(x))
		return x

class MinimalLLM(nn.Module):
	def __init__(self, config: ModelConfig, use_gc: bool):
		super().__init__()
		self.config = config
		self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
		self.position_dropout = nn.Dropout(config.dropout)
		self.blocks = nn.ModuleList([TransformerBlock(config, use_gc) for _ in range(config.n_layers)])
		self.norm = nn.RMSNorm(config.d_model, eps=config.rms_norm_eps)
		self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
		self.lm_head.weight = self.token_embedding.weight
		self.apply(self._init_weights)
	def _init_weights(self, module):
		if isinstance(module, nn.Linear):
			nn.init.normal_(module.weight, mean=0.0, std=0.02)
			if module.bias is not None:
				nn.init.zeros_(module.bias)
		elif isinstance(module, nn.Embedding):
			nn.init.normal_(module.weight, mean=0.0, std=0.02)
	def forward(self, x):
		b,t = x.shape
		assert t <= self.config.max_seq_len
		x = self.token_embedding(x) * math.sqrt(self.config.d_model)
		x = self.position_dropout(x)
		for blk in self.blocks:
			x = blk(x)
		x = self.norm(x)
		return self.lm_head(x)


# ---------------------- Muon (optional) ---------------------- #

class Muon(torch.optim.Optimizer):
	def __init__(self, params, lr=1e-3, momentum=0.95, weight_decay=0.0, eps=1e-8):
		defaults = dict(lr=lr, momentum=momentum, weight_decay=weight_decay, eps=eps)
		super().__init__(params, defaults)
	@torch.no_grad()
	def step(self, closure=None):
		loss = None
		if closure is not None:
			with torch.enable_grad():
				loss = closure()
		for group in self.param_groups:
			lr = group['lr']; mom = group['momentum']; wd = group['weight_decay']; eps = group['eps']
			for p in group['params']:
				if p.grad is None: continue
				g = p.grad
				if wd != 0: g = g.add(p, alpha=wd)
				state = self.state[p]
				if 'v' not in state:
					state['v'] = torch.zeros_like(p)
				v = state['v']
				v.mul_(mom).add_(g)
				p.add_(v, alpha=-lr/(g.norm()+eps))
		return loss

def setup_hybrid_optim(model: nn.Module, base_lr: float, weight_decay: float, scale: float = 1.0):
	muon_params=[]; adamw_params=[]
	for name,p in model.named_parameters():
		if p.requires_grad and p.ndim==2 and 'embedding' not in name and 'norm' not in name:
			muon_params.append(p)
		else:
			adamw_params.append(p)
	muon_opt = Muon(muon_params, lr=base_lr*scale, momentum=0.95)
	adamw_opt = torch.optim.AdamW(adamw_params, lr=base_lr*0.1, weight_decay=weight_decay, betas=(0.9,0.95))
	return [muon_opt, adamw_opt]


# ---------------------- Evaluation & Generation ---------------------- #

@torch.no_grad()
def evaluate(model: nn.Module, config: TrainConfig, tokenizer, lang_weights, batches=10):
	model.eval()
	ds = PackedDataset(config.langs, 'val', tokenizer, config.seq_len, lang_weights, config.data_dir, sampling_window=config.sampling_window, debug=config.dataset_debug)
	it = iter(ds)
	losses=[]
	amp_ctx = torch.amp.autocast(device_type='cuda', enabled=(config.device=='cuda'))
	with amp_ctx:
		for _ in range(batches):
			x,y = next(it); x=x.to(config.device); y=y.to(config.device)
			logits = model(x.unsqueeze(0))
			loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1), ignore_index=tokenizer.pad_token_id)
			losses.append(loss.item())
	model.train()
	return sum(losses)/len(losses)

@torch.no_grad()
def generate(model: nn.Module, tokenizer, prompt: str, seq_len: int, max_new_tokens=60, temperature=0.8, top_k=50, device='cpu'):
	model.eval()
	ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long).to(device)
	if ids.size(1) > seq_len:
		ids = ids[:, -seq_len:]
	for _ in range(max_new_tokens):
		idx_cond = ids[:, -seq_len:]
		logits = model(idx_cond)
		logits = logits[:, -1, :] / max(1e-6, temperature)
		if top_k:
			v,ix = torch.topk(logits, top_k)
			mask = torch.full_like(logits, -float('inf'))
			mask.scatter_(1, ix, v)
			logits = mask
		probs = F.softmax(logits, dim=-1)
		next_id = torch.multinomial(probs, 1)
		ids = torch.cat([ids, next_id], dim=1)
	out = tokenizer.decode(ids[0].tolist())
	model.train()
	return out


# ---------------------- Benchmark ---------------------- #

def benchmark(model: nn.Module, config: TrainConfig, tokenizer):
	model.eval()
	bench_batch = 1
	inputs = torch.randint(0, tokenizer.vocab_size, (bench_batch, config.seq_len), device=config.device)
	lat=[]
	use_cuda = (config.device=='cuda')
	amp_ctx = torch.amp.autocast(device_type='cuda', enabled=use_cuda)
	with amp_ctx:
		for _ in range(2):
			_ = model(inputs)
		if use_cuda: torch.cuda.synchronize()
		start=time.time()
		TEST_STEPS=8
		for _ in range(TEST_STEPS):
			_ = model(inputs)
			if use_cuda: torch.cuda.synchronize()
			now=time.time(); lat.append(now-start); start=now
	mean_step = sum(lat)/len(lat)
	median_step = sorted(lat)[len(lat)//2]
	seq_tokens = config.seq_len * bench_batch
	fwd_tok_s = seq_tokens / mean_step
	print(f"Benchmark: mean_fwd_step {mean_step:.3f}s median {median_step:.3f}s tokens/step={seq_tokens} -> {fwd_tok_s:,.0f} tok/s (forward)")
	est_full = config.max_steps * mean_step * 2.0 / 3600
	print(f"Rough full-train time (2x forward for backward): ~{est_full:.2f} h")
	model.train()


# ---------------------- Training Loop ---------------------- #

def lr_schedule(step: int, cfg: TrainConfig):
	if step < cfg.warmup_steps:
		return cfg.lr * (step+1)/max(1,cfg.warmup_steps)
	progress = (step - cfg.warmup_steps) / max(1, (cfg.max_steps - cfg.warmup_steps))
	progress = min(1.0, progress)
	return 0.1*cfg.lr + 0.9*cfg.lr*0.5*(1+math.cos(math.pi*progress))

def save_ckpt(path: Path, model, model_cfg: ModelConfig, step: int, tokens: int, best_val: float, optimizer, scaler, extra: Optional[dict]=None):
	payload = {
		'model': model.state_dict(),
		'config': asdict(model_cfg),
		'step': step,
		'tokens': tokens,
		'best_val': best_val,
		'optim': optimizer.state_dict() if optimizer else None,
		'scaler': scaler.state_dict() if scaler else None,
	}
	if extra: payload.update(extra)
	torch.save(payload, path)

def prune_checkpoints(ckpt_dir: Path, keep: set[str] = { 'best.pt', 'last.pt'} ):
	"""Delete all checkpoint files in ckpt_dir except those explicitly listed.

	This enforces the invariant requested: at any time only keep the best model
	(best.pt) and the latest training state (last.pt). Any historical
	step_XXXX.pt snapshots are removed to save disk space.
	"""
	for f in ckpt_dir.glob('*.pt'):
		if f.name not in keep:
			try:
				f.unlink()
			except Exception as e:
				print(f"Warning: failed to delete old checkpoint {f}: {e}")

def rotate_last_checkpoint(ckpt_dir: Path):
	"""Maintain a rolling window of (second_last.pt, last.pt).

	When saving a new last.pt we first move the existing last.pt (if any)
	to second_last.pt. This ensures at any point we keep exactly:
	  * best.pt        (best performing per chosen metric)
	  * last.pt        (most recent checkpoint)
	  * second_last.pt (the checkpoint immediately preceding last.pt)
	"""
	last = ckpt_dir / 'last.pt'
	second = ckpt_dir / 'second_last.pt'
	if last.exists():
		try:
			if second.exists():
				second.unlink()  # ensure Windows can rename
			last.rename(second)
		except Exception as e:
			print(f"Warning: could not rotate last checkpoint -> {e}")

def load_resume(path: Path, model, optimizer, scaler, device):
	ckpt = torch.load(path, map_location=device)
	missing, unexpected = model.load_state_dict(ckpt['model'], strict=False)
	if optimizer and ckpt.get('optim'): optimizer.load_state_dict(ckpt['optim'])
	if scaler and ckpt.get('scaler'): scaler.load_state_dict(ckpt['scaler'])
	return ckpt, missing, unexpected

def train(config: TrainConfig, args, tokenizer):
	# Hardcoded language sampling proportions per user request
	lang_token_proportions = {'mizo': 0.2, 'hindi': 0.3, 'english': 0.5}
	missing = [l for l in config.langs if l not in lang_token_proportions]
	if missing:
		raise ValueError(f"Unsupported language(s) in config.langs: {missing}. Supported: ['mizo','hindi','english']")
	proportions = {l: lang_token_proportions[l] for l in config.langs}
	lang_weights = compute_lang_weights(config.langs, config.sampling_mode, proportions)

	model_cfg = ModelConfig(vocab_size=tokenizer.vocab_size, max_seq_len=config.seq_len)
	model = MinimalLLM(model_cfg, use_gc=config.use_gradient_checkpointing).to(config.device)
	if config.use_torch_compile:
		try:
			model = torch.compile(model, mode='max-autotune')
			print('Compiled model with torch.compile')
		except Exception as e:
			print('torch.compile failed:', e)
	print(f'Model params: {sum(p.numel() for p in model.parameters())/1e6:.2f}M')

	# Optimizer(s)
	if config.use_hybrid:
		optimizers = setup_hybrid_optim(model, config.lr, config.weight_decay, config.muon_lr_scale)
		optimizer = None  # we manage list
	else:
		optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay, betas=(0.9,0.95))
		optimizers = [optimizer]

	# Use new torch.amp GradScaler API; previous code incorrectly passed 'cuda' as init_scale (string)
	scaler = torch.amp.GradScaler(enabled=(config.device=='cuda'))

	ckpt_dir = Path('checkpoints'); ckpt_dir.mkdir(exist_ok=True)
	resume_path = ckpt_dir/'last.pt'
	second_last_path = ckpt_dir/'second_last.pt'
	best_path = ckpt_dir/'best.pt'
	step=0; token_count=0; best_val=float('inf'); accum=0
	best_train_ma=float('inf')
	train_loss_window=[]

	if (args.resume or args.auto_resume):
		resume_chain = [res for res in [resume_path, second_last_path, best_path] if res.exists()]
		if resume_chain:
			chosen = resume_chain[0]
			ckpt, missing, unexpected = load_resume(chosen, model, optimizer if not config.use_hybrid else None, scaler, config.device)
			step = ckpt.get('step',0)
			token_count = ckpt.get('tokens', step*config.tokens_per_step)
			best_val = ckpt.get('best_val', best_val)
			print(f"Resumed from {chosen.name}: step={step} tokens={token_count:,} best_val={best_val:.4f} missing={len(missing)} unexpected={len(unexpected)}")
		else:
			print('No resume checkpoint found (last / second_last / best). Starting fresh.')
	else:
		print('Start fresh training run.')

	train_iter = iter(PackedDataset(config.langs,'train', tokenizer, config.seq_len, lang_weights, config.data_dir, sampling_window=config.sampling_window, debug=config.dataset_debug))

	_step_times=[]; _SMA=50; _start_wall=time.time()
	def format_eta(done):
		if not _step_times: return 'ETA --'
		avg = sum(_step_times)/len(_step_times)
		remain = config.max_steps - done
		secs = remain * avg
		if secs < 60: return f'ETA {secs:.1f}s'
		if secs < 3600: return f'ETA {secs/60:.1f}m'
		return f'ETA {secs/3600:.2f}h'

	print(f'Target tokens ~{config.target_tokens:,} | steps {config.max_steps} | tokens/step {config.tokens_per_step:,}')
	print(f'EVAL_INTERVAL={config.eval_interval} CKPT_INTERVAL={config.ckpt_interval}')

	while step < config.max_steps:
		iter_start=time.time()
		# LR update
		lr = lr_schedule(step, config)
		if not config.use_hybrid:
			for pg in optimizer.param_groups: pg['lr'] = lr
		else:
			for opt in optimizers:
				for pg in opt.param_groups: pg['lr'] = lr if opt is optimizers[0] else lr*0.1

		x,y = next(train_iter); x=x.to(config.device); y=y.to(config.device)
		amp_ctx = torch.amp.autocast(device_type='cuda', enabled=(config.device=='cuda'))
		with amp_ctx:
			logits = model(x.unsqueeze(0))
			loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1), ignore_index=tokenizer.pad_token_id)
			loss = loss / config.acc_steps
		scaler.scale(loss).backward(); accum+=1

		if accum == config.acc_steps:
			if config.grad_clip is not None:
				for opt in optimizers:
					scaler.unscale_(opt)
				torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
			for opt in optimizers:
				scaler.step(opt)
				opt.zero_grad(set_to_none=True)
			scaler.update(); accum=0; step+=1
			token_count = step * config.tokens_per_step
			dt = time.time()-iter_start
			_step_times.append(dt)
			if len(_step_times)>_SMA: _step_times.pop(0)
			# update moving average window (store unscaled loss)
			train_loss_window.append(loss.item()*config.acc_steps)
			if len(train_loss_window) > config.train_ma_window:
				train_loss_window.pop(0)
			train_ma = sum(train_loss_window)/len(train_loss_window)
			if step % config.print_interval == 0 or step == 1:
				wall = time.time()-_start_wall
				tps = token_count / max(1e-6, wall)
				print(f'step {step}/{config.max_steps} | tokens {token_count:,} | loss {loss.item()*config.acc_steps:.4f} | train_ma {train_ma:.4f} | lr {lr:.2e} | dt {dt:.2f}s | throughput {tps:,.0f} tok/s {format_eta(step)}')
			if config.best_metric == 'val_loss':
				if step % config.eval_interval == 0 or step == 1:
					val_loss = evaluate(model, config, tokenizer, lang_weights)
					ppl = math.exp(min(val_loss,50))
					print(f'[eval] step {step} val_loss {val_loss:.4f} ppl {ppl:.2f} {format_eta(step)}')
					if val_loss < best_val:
						best_val = val_loss
						save_ckpt(ckpt_dir/'best.pt', model, model_cfg, step, token_count, best_val, optimizers[0] if not config.use_hybrid else None, scaler, extra={'metric':'val_loss'})
						print('  saved new best (val_loss)')
						prune_checkpoints(ckpt_dir, keep={'best.pt','last.pt','second_last.pt'})
			else:  # train_ma best metric
				if train_ma < best_train_ma:
					best_train_ma = train_ma
					save_ckpt(ckpt_dir/'best.pt', model, model_cfg, step, token_count, best_train_ma, optimizers[0] if not config.use_hybrid else None, scaler, extra={'metric':'train_ma'})
					if step % config.print_interval == 0 or step == 1:
						print('  saved new best (train_ma)')
					prune_checkpoints(ckpt_dir, keep={'best.pt','last.pt','second_last.pt'})
			if step % config.print_throughput_interval == 0:
				# Rotate previous last -> second_last before writing the new last
				rotate_last_checkpoint(ckpt_dir)
				save_ckpt(ckpt_dir/'last.pt', model, model_cfg, step, token_count, best_val, optimizers[0] if not config.use_hybrid else None, scaler)
				# Keep best, last, second_last only
				prune_checkpoints(ckpt_dir, keep={'best.pt','last.pt','second_last.pt'})

	print(f'Training complete. Final step={step} tokens={token_count:,}')


# ---------------------- Main / CLI ---------------------- #

def parse_args():
	p = argparse.ArgumentParser(description='Train Sangraha Trilingual SLM')
	p.add_argument('--target-tokens', type=int, default=3_000_000_000)
	p.add_argument('--seq-len', type=int, default=2048)
	p.add_argument('--global-batch', type=int, default=32)
	p.add_argument('--micro-batch', type=int, default=8)
	p.add_argument('--lr', type=float, default=3e-4)
	p.add_argument('--warmup-steps', type=int, default=2000)
	# Default was 'balanced' (uniform) which caused equal sampling unless user explicitly
	# passed --sampling-mode proportional. Switching default to 'proportional' so the
	# intended fixed ratios (or inferred ratios) apply out-of-the-box.
	p.add_argument('--sampling-mode', choices=['balanced','proportional'], default='proportional')
	p.add_argument('--sampling-window', type=int, default=1000, help='Window length controlling ratio stability for language sampling')
	p.add_argument('--no-gc', action='store_true', help='Disable gradient checkpointing')
	p.add_argument('--torch-compile', action='store_true')
	p.add_argument('--hybrid', action='store_true', help='Use Muon+AdamW hybrid optimizer')
	p.add_argument('--muon-lr-scale', type=float, default=1.0)
	p.add_argument('--resume', action='store_true', help='Force resume if last.pt exists')
	p.add_argument('--no-auto-resume', action='store_true', help='Disable implicit resume when last.pt present')
	p.add_argument('--benchmark-only', action='store_true')
	p.add_argument('--generate', action='store_true', help='Just load best.pt and generate')
	p.add_argument('--prompt', type=str, default='English: The quick brown fox')
	p.add_argument('--max-new', type=int, default=60)
	p.add_argument('--temperature', type=float, default=0.8)
	p.add_argument('--top-k', type=int, default=50)
	p.add_argument('--dataset-debug', action='store_true', help='Enable verbose dataset packing/debug prints')
	p.add_argument('--best-metric', choices=['val_loss','train_ma'], default='val_loss', help='Criterion for saving best checkpoint')
	p.add_argument('--train-ma-window', type=int, default=100, help='Window size for moving average training loss if best-metric=train_ma')
	p.add_argument(
    '--tokenizer-path',
    type=str,
    default='multilingual_tokenizer.model',
    help='Path to SentencePiece tokenizer model'
)
	# New CLI options for directory and language names
	p.add_argument('--data-dir', type=str, default='output', help='Directory containing <lang>_<split>.txt files')
	p.add_argument('--langs', type=str, default='hindi,english,mizo', help='Comma-separated languages matching filenames (e.g., hindi,english,mizo)')
	return p.parse_args()

def load_tokenizer(tokenizer_path: Path):
	print(f'Loading SentencePiece tokenizer from {tokenizer_path}...')
	if not tokenizer_path.exists():
		raise FileNotFoundError(f"Tokenizer file not found: {tokenizer_path}")
	
	tok = SentencePieceTokenizer(str(tokenizer_path))
	print(f'Vocab size: {tok.vocab_size}')
	print(f'Special tokens: PAD={tok.pad_token_id}, UNK={tok.unk_token_id}, BOS={tok.bos_token_id}, EOS={tok.eos_token_id}')
	return tok

def main():
	args = parse_args()
	set_seed(42)
	
	# Parse langs from CLI and set data dir
	cli_langs = [s.strip() for s in args.langs.split(',')] if getattr(args, 'langs', None) else None
	
	config = TrainConfig(
		data_dir=Path(args.data_dir),
		tokenizer_path=Path(args.tokenizer_path),
		langs=cli_langs,
		seq_len=args.seq_len,
		global_batch=args.global_batch,
		micro_batch=args.micro_batch,
		lr=args.lr,
		warmup_steps=args.warmup_steps,
		target_tokens=args.target_tokens,
		sampling_mode=args.sampling_mode,
		sampling_window=args.sampling_window,
		use_gradient_checkpointing=not args.no_gc,
		use_torch_compile=args.torch_compile,
		use_hybrid=args.hybrid,
		muon_lr_scale=args.muon_lr_scale,
		dataset_debug=args.dataset_debug,
		best_metric=args.best_metric,
		train_ma_window=args.train_ma_window,
	)
	args.auto_resume = not args.no_auto_resume

	tokenizer = load_tokenizer(config.tokenizer_path)

	# Build a temporary model for benchmark or generation load path
	if args.benchmark_only:
		model_cfg = ModelConfig(vocab_size=tokenizer.vocab_size, max_seq_len=config.seq_len)
		model = MinimalLLM(model_cfg, use_gc=config.use_gradient_checkpointing).to(config.device)
		benchmark(model, config, tokenizer)
		return

	if args.generate:
		ckpt_path = Path('checkpoints/best.pt')
		if not ckpt_path.exists():
			print('No best.pt found. Train first.')
			return
		model_cfg = ModelConfig(vocab_size=tokenizer.vocab_size, max_seq_len=config.seq_len)
		model = MinimalLLM(model_cfg, use_gc=False).to(config.device)
		ckpt = torch.load(ckpt_path, map_location=config.device)
		model.load_state_dict(ckpt['model'], strict=False)
		print(f"Loaded best checkpoint: step={ckpt.get('step')} tokens={ckpt.get('tokens')} best_val={ckpt.get('best_val')}")
		out = generate(model, tokenizer, args.prompt, config.seq_len, args.max_new, args.temperature, args.top_k, config.device)
		print('\nPROMPT:', args.prompt)
		print('---\n'+out)
		return

	# Train
	train(config, args, tokenizer)

if __name__ == '__main__':
	main()