# Reproduction

## Single process run
python src/train.py

## DDP run (2 processes)
torchrun --standalone --nproc_per_node=2 src/train.py

## Notes
Runs locally using the gloo backend
Gradient accumulation is enabeled (accum_steps = 4)
Effective batch size scales with world size as expected
