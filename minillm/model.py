"""Llama-style dense decoder-only Transformer with explicit causal attention."""

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .cache import KVCache


@dataclass(frozen=True)
class Config:
    vocab_size: int = 4096
    d_model: int = 256
    n_heads: int = 8
    n_layers: int = 4
    ffn_dim: int = 768
    max_seq_len: int = 2048
    rope_base: float = 10000.0
    eps: float = 1e-5

    def __post_init__(self):
        if (
            min(
                self.vocab_size,
                self.d_model,
                self.n_heads,
                self.n_layers,
                self.ffn_dim,
                self.max_seq_len,
            )
            <= 0
        ):
            raise ValueError("Dimensions must be positive")
        if self.d_model % self.n_heads or self.head_dim % 2:
            raise ValueError("d_model must divide into even-sized heads")
        if self.rope_base <= 0 or self.eps <= 0:
            raise ValueError("rope_base and eps must be positive")

    @property
    def head_dim(self):
        return self.d_model // self.n_heads


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        z = x.float()
        z = z * torch.rsqrt(z.square().mean(dim=-1, keepdim=True) + self.eps)
        return z.to(x.dtype) * self.weight


def rope_tables(config: Config) -> tuple[Tensor, Tensor]:
    inverse_freq = config.rope_base ** (
        -torch.arange(0, config.head_dim, 2, dtype=torch.float32) / config.head_dim
    )
    angles = (
        torch.arange(config.max_seq_len, dtype=torch.float32)[:, None] * inverse_freq
    )
    return angles.cos(), angles.sin()


def apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    # Pair adjacent coordinates; cos/sin broadcast over batch and attention heads.
    cos = cos.to(x.dtype)[None, None, :, :]
    sin = sin.to(x.dtype)[None, None, :, :]
    even, odd = x[..., 0::2], x[..., 1::2]
    return torch.stack(
        (even * cos - odd * sin, even * sin + odd * cos), dim=-1
    ).flatten(-2)


class Attention(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.heads, self.head_dim = cfg.n_heads, cfg.head_dim
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.out = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def forward(
        self, x: Tensor, cos: Tensor, sin: Tensor, start_pos: int, cache: KVCache | None
    ) -> Tensor:
        b, t, d = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q, k, v = [
            a.reshape(b, t, self.heads, self.head_dim).transpose(1, 2)
            for a in (q, k, v)
        ]
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if cache is not None:
            k, v = cache.append(k, v, start_pos)
        # (B,H,Q,D) @ (B,H,D,K) -> (B,H,Q,K).
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if t > 1:
            qi = torch.arange(start_pos, start_pos + t, device=x.device)
            ki = torch.arange(k.size(2), device=x.device)
            scores = scores.masked_fill(ki[None, :] > qi[:, None], float("-inf"))
        # One-token decode attends only to valid past/present positions.
        weights = torch.softmax(scores.float(), dim=-1).to(q.dtype)
        y = (weights @ v).transpose(1, 2).reshape(b, t, d)
        return self.out(y)


class SwiGLU(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.gate = nn.Linear(cfg.d_model, cfg.ffn_dim, bias=False)
        self.up = nn.Linear(cfg.d_model, cfg.ffn_dim, bias=False)
        self.down = nn.Linear(cfg.ffn_dim, cfg.d_model, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class Block(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model, cfg.eps)
        self.attn = Attention(cfg)
        self.ffn_norm = RMSNorm(cfg.d_model, cfg.eps)
        self.ffn = SwiGLU(cfg)

    def forward(self, x, cos, sin, start_pos, cache):
        x = x + self.attn(self.attn_norm(x), cos, sin, start_pos, cache)
        return x + self.ffn(self.ffn_norm(x))


class Transformer(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.embedding = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.norm = RMSNorm(cfg.d_model, cfg.eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        cos, sin = rope_tables(cfg)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def new_cache(
        self, strategy: str, max_length: int | None = None
    ) -> list[KVCache] | None:
        if strategy == "none":
            return None
        limit = self.cfg.max_seq_len if max_length is None else max_length
        if not 0 < limit <= self.cfg.max_seq_len:
            raise ValueError("Cache limit exceeds model context")
        return [KVCache(strategy, limit) for _ in self.blocks]

    def forward(
        self,
        ids: Tensor,
        cache: list[KVCache] | None = None,
        start_pos: int = 0,
        last_only: bool = False,
    ) -> Tensor:
        if ids.ndim != 2 or min(ids.shape) == 0:
            raise ValueError("ids must have shape (B,T) with positive dimensions")
        if start_pos < 0 or start_pos + ids.size(1) > self.cfg.max_seq_len:
            raise ValueError("Invalid sequence positions")
        if cache is None and start_pos != 0:
            raise ValueError("No-cache computation requires the whole prefix")
        if cache is not None:
            if len(cache) != len(self.blocks):
                raise ValueError("Expected one cache per layer")
            if any(
                c.length != start_pos or start_pos + ids.size(1) > c.max_length
                for c in cache
            ):
                raise ValueError("Inconsistent cache position or capacity")
        x = self.embedding(ids)
        end = start_pos + ids.size(1)
        for i, block in enumerate(self.blocks):
            x = block(
                x,
                self.cos[start_pos:end],
                self.sin[start_pos:end],
                start_pos,
                None if cache is None else cache[i],
            )
        if last_only:
            x = x[:, -1:, :]
        return self.lm_head(self.norm(x))
