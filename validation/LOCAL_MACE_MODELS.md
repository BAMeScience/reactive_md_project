# Local MACE models (Phase 8.1)

Use a trusted serialized single-head Torch MACE model, compatible with the
installed Torch-to-JAX converter. Replace `--mace-source` and `--mace-variant`
with `--mace-model-file /path/to/model.model`. Keep the desired `--use-mace-md`
and/or `--use-mace-mc` flags and the existing graph and reaction settings.
The model is loaded on CPU and converted using the existing float32 Torch
conversion policy; the native JAX MD path is unchanged. Multi-head models and
state dictionaries are intentionally unsupported. Never deserialize untrusted
models. The loader checks required elements and obtains the cutoff from the
converted model configuration. Conversion errors are propagated, not hidden.

Local model identity includes file content SHA-256, model configuration and
weights, dependency versions and converted parameters. Both hybrid and full
MACE checkpointed local-model runs bind model identity to checkpoint metadata.
Identical file bytes at a different path are permitted; changed file contents
require a new simulation. Existing foundation loading and checkpoint metadata
are unchanged (legacy hybrid checkpoints do not fingerprint foundation weights).

Before production, compare energy and forces on identical periodic geometries
between the original Torch model and converted JAX model, then compare local
small-0b2 against the foundation-loaded small-0b2. Include both dense and sparse
if used, and representative reactant/product configurations. Check same-model
restart and rejection of changed model contents for both hybrid and full MACE.
The regression tests use mocked conversion; they do not establish numerical
agreement for actual model files. Record model hashes, versions and errors.
