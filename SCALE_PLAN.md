# Scale Plan

## Current setup
This is a small, toy model that fits comfortably on a single device. Parameters, activation, and optimizer state are nowhere near memory limits..

## Why DDP works here
Distributed Data Parallel is the right tool at this stage because the full model fits on one device and data parallelism is simple and reliable.

## When I would switch to FSDP
If model parameters or optimizer state no longer fit on one device,
FSDP would shard parameters and optimizer state across ranks.

## When to consider TP / PP
Tensor or pipeline parallelism would be required for very wide layers
or very deep models (e.g., large transformers).

## Metrics to monitor
- Memory usage per rank
- Step time and communication overhead
- Loss stability across ranks
