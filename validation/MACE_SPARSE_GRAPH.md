# Package B2: sparse MACE graphs

The LiPF6 application accepts `--mace-graph-format sparse` for MACE-MD,
MACE-MC, or both. Dense remains the default. Do not change graph format on
restart: checkpoint identity and metadata reject this explicitly, even in
hybrid MACE-MC mode. Start independent validation runs in separate directories.
No cutoff, weights, thermostat, reaction probabilities or relaxation duration
are changed. Existing dense checkpoint metadata is preserved.

## Benchmark evidence

Raw reports: `mace_graph_benchmark/dense.json` and `sparse.json`.
A100 80 GB PCIe, 5264 atoms, MP small-0b2, capacity multiplier 1.25,
JAX/JAXLIB 0.10.1, JAX-MD 0.2.29, MACE-JAX 0.2.0. Both reports use
identical starting positions, species and cell. Directed edge, model edge and
periodic shift hashes agree. This is one static configuration, not a
trajectory validation.

| Metric | Dense | Sparse |
| --- | ---: | ---: |
| Valid edges | 326482 | 326482 |
| Allocated slots | 510608 | 408102 |
| Median energy seconds | 0.085664 | 0.074663 |
| Median force seconds | 0.183615 | 0.149304 |
| Force temporary bytes | 23138004560 | 18982925640 |
| Energy temporary bytes | 10206863120 | 8196399648 |

Energy absolute difference 1.09e-11 eV; maximum force component difference
1.11e-14 eV/A. Compiler temporary allocations are not allocator peak usage.

## Overflow handling

The target is approximately 10% larger than the overflowing list. JAX-MD
sparse allocation expresses extra_capacity in per-atom units (multiplied by
N when allocating edge slots). Convert the target increment and subsequent
shortfall with ceiling division by N. Check actual allocated capacity and
overflow before refreshing forces or replaying an integration chunk. Restore
all accepted state, including Langevin RNG. Dense behavior is unchanged.
The sparse target is capped at the number of possible directed non-self edges.

## Geometry precision limitation

Both reports show float32 positions, shifts and unit_shifts at the MACE
featurizer boundary, despite float64 input/output, node_attrs and cell.
Sparse does not introduce this behavior. The full model is not certified
end-to-end float64. No featurizer cast is modified by this patch. A genuine
float64 geometry implementation must be tested independently, including
periodic boundaries, force finite differences and MC energy differences.
Inspect the installed source with:

```bash
python -c 'import inspect; from jax_md._nn.mace.featurizer import mace_featurizer; print(inspect.getsource(mace_featurizer))'
```

## HPC validation gates

1. Run full CPU regression suite with standard and X64 precision.
2. Run fresh dense and sparse simulations with identical seeds and parameters,
   separate outputs, including accepted and rejected MC trial relaxations.
3. Validate sparse-only split restart against uninterrupted sparse runs;
   reject format switches, preserving the source checkpoint and outputs.
4. Collect profiling and allocator diagnostics for at least 10,000 steps,
   including trials; compare throughput, memory peaks and overflow behavior.
5. Compare energies and forces on representative reacted and unreacted frames;
   assess trajectory/statistical consistency rather than requiring bitwise
   equality across formats. Keep dense default until these gates pass.
