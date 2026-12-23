"""Layer-local KV buffers. All tensors have shape (B, H, T, D)."""

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class CacheStats:
    length: int
    capacity: int
    allocated_bytes: int
    reallocations: int
    historical_copy_bytes: int


class KVCache:
    """A single layer's cache. Updates are inference-only."""

    def __init__(self, strategy: str, max_length: int, initial_capacity: int = 16):
        if strategy not in {"dynamic", "static", "growing"}:
            raise ValueError(f"Unknown strategy: {strategy}")
        if max_length <= 0 or initial_capacity <= 0:
            raise ValueError("Capacities must be positive")
        self.strategy = strategy
        self.max_length = max_length
        self.initial_capacity = initial_capacity
        self.reset()

    def reset(self) -> None:
        self.key: Tensor | None = None
        self.value: Tensor | None = None
        self.length = self.capacity = self.reallocations = 0
        self.historical_copy_bytes = 0

    def append(self, k: Tensor, v: Tensor, start_pos: int) -> tuple[Tensor, Tensor]:
        if k.ndim != 4 or k.shape != v.shape or min(k.shape) == 0:
            raise ValueError("Expected matching nonempty (B,H,T,D) tensors")
        if k.device != v.device or k.dtype != v.dtype:
            raise ValueError("KV dtype/device mismatch")
        if start_pos != self.length:
            raise ValueError("start_pos must equal the current cache length")
        if self.key is not None:
            old = self.key
            if (
                k.shape[:2] != old.shape[:2]
                or k.shape[3] != old.shape[3]
                or k.device != old.device
                or k.dtype != old.dtype
            ):
                raise ValueError("New KV is incompatible with cache storage")
        total = self.length + k.size(2)
        if total > self.max_length:
            raise ValueError("KV capacity limit exceeded")

        # Required historical data copied when allocating a larger KV buffer.
        # This is logical payload volume, not measured DRAM traffic.
        old_bytes = (
            2 * k.size(0) * k.size(1) * self.length * k.size(3) * k.element_size()
        )
        if self.strategy == "dynamic":
            if self.key is None:
                # Clone to own storage, including when input is already contiguous.
                self.key = k.clone(memory_format=torch.contiguous_format)
                self.value = v.clone(memory_format=torch.contiguous_format)
            else:
                self.key = torch.cat((self.key, k), dim=2)
                self.value = torch.cat((self.value, v), dim=2)
                self.historical_copy_bytes += old_bytes
            self.capacity = total
            self.reallocations += 1
        else:
            if self.key is None or total > self.capacity:
                if self.strategy == "static":
                    capacity = self.max_length
                else:
                    capacity = min(
                        self.max_length, max(self.capacity, self.initial_capacity)
                    )
                    while capacity < total:
                        capacity = min(self.max_length, capacity * 2)
                shape = (k.size(0), k.size(1), capacity, k.size(3))
                new_k, new_v = k.new_empty(shape), v.new_empty(shape)
                if self.key is not None:
                    new_k[:, :, : self.length].copy_(self.key[:, :, : self.length])
                    new_v[:, :, : self.length].copy_(self.value[:, :, : self.length])
                    self.historical_copy_bytes += old_bytes
                self.key, self.value = new_k, new_v
                self.capacity = capacity
                self.reallocations += 1
            self.key[:, :, self.length : total].copy_(k)
            self.value[:, :, self.length : total].copy_(v)
        self.length = total
        return self.key[:, :, :total], self.value[:, :, :total]

    def stats(self) -> CacheStats:
        allocated = (
            0
            if self.key is None
            else (
                self.key.numel() * self.key.element_size()
                + self.value.numel() * self.value.element_size()
            )
        )
        return CacheStats(
            self.length,
            self.capacity,
            allocated,
            self.reallocations,
            self.historical_copy_bytes,
        )
