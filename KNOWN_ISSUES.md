# Known Issues

## Gradient sync overhead
DDP syncs gradients on every backward pass by default. When you add gradient
accumulation on top of that, you end up doing more communication than you
actually need.

It still works, but it’s inefficient and easy to overlook.

**Mitigation:** use `no_sync()` during accumulation steps and only sync on the
final backward pass. This is one of those things that’s obvious in hindsight.

---

## Deadlocks from mismatched control flow
If different ranks take different execution paths, training can just… stop.
No error, no warning, just everyone waiting forever.

This usually happens when conditionals or early exits aren’t handled
consistently across processes.

**Mitigation:** keep control flow identical across all ranks and be very
careful around conditionals. When in doubt, assume the hang is your fault.

---

## BatchNorm weirdness in distributed runs
BatchNorm computes stats per process, which means different ranks can end up
with slightly different views of the world.

This doesn’t always break training, but it can lead to confusing behavior and
hard-to-explain results.

**Mitigation:** switch to `SyncBatchNorm` or replace BatchNorm with LayerNorm
if consistency across ranks actually matters.
