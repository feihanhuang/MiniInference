"""Autoregressive greedy generation over token IDs (untrained demonstration)."""

import argparse

import torch

from .model import Config, Transformer
from .runtime import select_device


@torch.inference_mode()
def generate(model, prompt, steps, strategy):
    if steps < 0 or prompt.size(1) + steps > model.cfg.max_seq_len:
        raise ValueError("Invalid generation length")
    if steps == 0:
        return prompt
    cache = model.new_cache(strategy)
    ids = prompt
    logits = model(ids, cache, last_only=True)
    for i in range(steps):
        token = logits[:, -1].argmax(dim=-1, keepdim=True)
        ids = torch.cat((ids, token), dim=1)
        if i + 1 < steps:
            if cache is None:
                logits = model(ids, last_only=True)
            else:
                logits = model(token, cache, start_pos=ids.size(1) - 1, last_only=True)
    return ids


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    p.add_argument(
        "--strategy",
        choices=["none", "dynamic", "static", "growing"],
        default="dynamic",
    )
    p.add_argument("--prompt", type=int, nargs="+", default=[1, 14, 53])
    p.add_argument("--steps", type=int, default=8)
    args = p.parse_args()
    torch.manual_seed(42)
    model = Transformer(Config()).to(select_device(args.device)).eval()
    ids = torch.tensor([args.prompt], device=model.embedding.weight.device)
    print("Untrained model; output is token IDs, not meaningful text.")
    print(generate(model, ids, args.steps, args.strategy).tolist())


if __name__ == "__main__":
    main()
