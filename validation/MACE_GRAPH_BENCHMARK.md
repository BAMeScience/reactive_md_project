# Experimental sparse MACE graph benchmark

This benchmark-only experiment uses JAX-MD's native directed Sparse neighbor
list instead of Dense. No production CLI, checkpoint, integration or overflow
policy is changed. The existing adapter defaults to Dense. Do not use the
experimental format for production integration until sparse overflow/restart
behavior and trajectory equivalence are tested.

Run each kernel benchmark in a separate process on the same idle GPU, with the
same data, settings, model, geometry, cutoff skin and X64 enabled. Generate a
new legacy reference: older reports do not contain graph fingerprints.

```bash
BENCH_DIR=$(mktemp -d ./benchmark_mace_graph.XXXXXX)
COMMON=(--data "$HOME/react_LiPF6/init_test/mixture_classical_after_300K_NPT.data"
        --settings "$HOME/react_LiPF6/init_test/mixture.in.settings"
        --source mp --variant small-0b2 --capacity-multiplier 1.25)
JAX_ENABLE_X64=True JAX_PLATFORMS=cuda python -u -m validation.benchmark_mace_kernels \
    "${COMMON[@]}" --mode legacy --output "$BENCH_DIR/dense.json"
JAX_ENABLE_X64=True JAX_PLATFORMS=cuda python -u -m validation.benchmark_mace_kernels \
    "${COMMON[@]}" --mode sparse --compare-to "$BENCH_DIR/dense.json" \
    --output "$BENCH_DIR/sparse.json"
```

The reports include allocated slots, valid directed edges (including skin
neighbors), padding, occupancy, maximum degree, canonical directed edge
fingerprints, actual model edge and periodic-shift fingerprints, feature
array dtypes, energy and force timing and compiler memory estimates. Sparse
capacity may differ, but the directed edge multiset and actual model graph
must agree. Comparisons also enforce the existing model, geometry, environment,
energy and force checks. The graph-shift fingerprint deliberately requires exact
agreement; a failure must be investigated before relaxing it. Padded edges
are excluded from model graph fingerprints by the self-edge convention of the
standard minimum-image MACE featurizer. This benchmark is not for multi-image
neighbor lists.

Optionally repeat sparse with `--capacity-multiplier 1.1` (provide this after
COMMON, and use a different output file). This is a static-geometry experiment,
not proof of safe dynamic capacity. Repeat both formats at representative
trusted checkpoint geometries using the existing `--checkpoint` option.

The upstream featurizer may explicitly cast geometry to float32; inspect the
reported feature dtypes. X64 enabled and float64 outputs alone do not establish
end-to-end float64 arithmetic. This experiment does not change existing casts.
Compiler temporary memory is not actual peak allocator memory. A static force
benchmark does not establish integrated MD throughput. If sparse is promising,
validate dynamic neighbor updates, overflow replay, checkpoint identity and
short trajectory equivalence before enabling it in production.
