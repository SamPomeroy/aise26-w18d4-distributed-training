#!/usr/bin/env python3
"""
W18D4 - Scale-Ready Training Loop (DDP + Gradient Accumulation Evidence)

Toy example: MLP trained on synthetic data.
Runs:
- single-process (default)
- DDP via torchrun

Writes: metrics.csv with step, loss, effective_batch_size, world_size, accum_steps
"""

import os
import csv
import time
import math
import random
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.distributed as dist
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.data.distributed import DistributedSampler


# -----------------------------
# Config
# -----------------------------
@dataclass
class Config:
    seed: int = 42
    device: str = "cpu"  # keep CPU for local reproducibility
    steps: int = 60
    batch_size: int = 32              # per-process micro-batch
    accum_steps: int = 4              # gradient accumulation steps
    lr: float = 1e-3
    input_dim: int = 128
    hidden_dim: int = 256
    num_classes: int = 10
    log_every: int = 1
    metrics_path: str = "metrics.csv"


# -----------------------------
# DDP helpers
# -----------------------------
def ddp_enabled() -> bool:
    # torchrun sets these
    return "RANK" in os.environ and "WORLD_SIZE" in os.environ


def get_world_info():
    if ddp_enabled():
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        return rank, world_size, local_rank
    return 0, 1, 0


def setup_ddp():
    """
    DDP-ready structure:
    - init process group
    - ensure each process has its own RNG stream (seed offset)
    """
    if not ddp_enabled():
        return

    # gloo works on CPU
    dist.init_process_group(backend="gloo")


def cleanup_ddp():
    if ddp_enabled() and dist.is_initialized():
        dist.destroy_process_group()


def is_main_process() -> bool:
    rank, _, _ = get_world_info()
    return rank == 0


def seed_everything(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# -----------------------------
# Model + data
# -----------------------------
class ToyMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, num_classes: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x):
        return self.net(x)


def make_synthetic_loader(cfg: Config, rank: int, world_size: int):
    """
    Synthetic classification: random features, random labels.
    Purpose is the training loop structure, not accuracy.
    """
    n = 4096
    x = torch.randn(n, cfg.input_dim)
    y = torch.randint(0, cfg.num_classes, (n,))

    ds = TensorDataset(x, y)

    if world_size > 1:
        sampler = DistributedSampler(ds, num_replicas=world_size, rank=rank, shuffle=True, seed=cfg.seed)
        return DataLoader(ds, batch_size=cfg.batch_size, sampler=sampler, drop_last=True), sampler

    return DataLoader(ds, batch_size=cfg.batch_size, shuffle=True, drop_last=True), None


# -----------------------------
# Metrics logging (rank 0 only)
# -----------------------------
def init_metrics_file(path: str):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step", "loss", "effective_batch_size", "world_size", "accum_steps", "timestamp"])


def append_metrics(path: str, row: dict):
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            row["step"],
            f"{row['loss']:.6f}",
            row["effective_batch_size"],
            row["world_size"],
            row["accum_steps"],
            row["timestamp"],
        ])


# -----------------------------
# Train loop (accumulation + DDP-safe)
# -----------------------------
def train(cfg: Config):
    setup_ddp()
    rank, world_size, _ = get_world_info()

    # seed: offset by rank so each process doesn't sample identically
    seed_everything(cfg.seed + rank)

    device = torch.device(cfg.device)

    loader, sampler = make_synthetic_loader(cfg, rank, world_size)
    model = ToyMLP(cfg.input_dim, cfg.hidden_dim, cfg.num_classes).to(device)

    if world_size > 1:
        # Wrap model for DDP
        model = nn.parallel.DistributedDataParallel(model)

    optim = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
    loss_fn = nn.CrossEntropyLoss()

    # evidence: effective batch size
    effective_batch_size = cfg.batch_size * cfg.accum_steps * world_size

    if is_main_process():
        init_metrics_file(cfg.metrics_path)

    model.train()
    optim.zero_grad(set_to_none=True)

    # Simple step-based loop
    data_iter = iter(loader)
    for step in range(1, cfg.steps + 1):
        if sampler is not None and hasattr(sampler, "set_epoch"):
            # helps reshuffle each epoch; approximate by step grouping
            sampler.set_epoch(step)

        try:
            xb, yb = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            xb, yb = next(data_iter)

        xb = xb.to(device)
        yb = yb.to(device)

        logits = model(xb)
        loss = loss_fn(logits, yb)

        # IMPORTANT: scale loss when doing grad accumulation
        loss = loss / cfg.accum_steps
        loss.backward()

        # optimizer step every accum_steps
        if step % cfg.accum_steps == 0:
            # optional: gradient clipping (safe default)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optim.step()
            optim.zero_grad(set_to_none=True)

        # logging: gather loss to rank 0 for a single number
        loss_item = loss.detach()

        if world_size > 1:
            dist.all_reduce(loss_item, op=dist.ReduceOp.SUM)
            loss_item = loss_item / world_size

        if is_main_process() and (step % cfg.log_every == 0):
            append_metrics(cfg.metrics_path, {
                "step": step,
                "loss": float(loss_item) * cfg.accum_steps,  # unscale for readability
                "effective_batch_size": effective_batch_size,
                "world_size": world_size,
                "accum_steps": cfg.accum_steps,
                "timestamp": int(time.time())
            })
            print(f"[step {step:03d}] loss={float(loss_item)*cfg.accum_steps:.4f} "
                  f"ebs={effective_batch_size} world={world_size} accum={cfg.accum_steps}")

    cleanup_ddp()


if __name__ == "__main__":
    cfg = Config(
        seed=int(os.environ.get("SEED", "42")),
        steps=int(os.environ.get("STEPS", "60")),
        batch_size=int(os.environ.get("BATCH_SIZE", "32")),
        accum_steps=int(os.environ.get("ACCUM_STEPS", "4")),
        lr=float(os.environ.get("LR", "1e-3")),
        device=os.environ.get("DEVICE", "cpu"),
    )
    train(cfg)
