# Explicit product proposals for full MACE-MD/MC

The previous Metropolis route could fall back to unchanged reactant geometry
when the classical probe could not be placed. Classical topology changes do
not alter a topology-independent MACE energy at fixed coordinates. Favorable
whole-system relaxation energies could therefore mark intact PF6 as reacted.

The `lipf6-mace-geometry-v1` policy applies only to LiPF6 Metropolis with both
MACE-MD and MACE-MC. Classical, hybrid and rate routes are unchanged.

1. Keep the existing candidate ranking and sigma gate.
2. Verify the starting candidate is in the appropriate structural basin.
3. For forward proposals, try the P-to-Li ray and then the original P-to-F
   ray. Place the selected F at least 3.0 Angstrom from P and the selected Li
   1.8 Angstrom beyond F; preserve Li on the first ray when feasible. Reject
   a move exceeding 3.0 Angstrom per moved atom or a contact below 1.2
   Angstrom involving a moved atom. No other atoms are moved at proposal time.
   Reverse proposals use the original equilibrium P-F radius with the same
   clash/displacement screening.
4. Construct the trial classical bookkeeping state. The existing Langevin
   implementation allocates a fresh MACE neighbor list from the trial
   geometry, checks allocation overflow, and evaluates forces on that list.
   Edges are spatial neighbors, not chemical bonds; do not delete P-F edges.
5. After relaxation, require all five retained P-F distances in [1.2, 2.2]
   Angstrom, the departing P-F distance > 2.5 Angstrom, and the selected
   Li-F distance in [1.2, 2.5) Angstrom. Reverse proposals require all six
   original P-F bonds in [1.2, 2.2] Angstrom. Reject absent products before
   evaluating the final MC energy or making the Metropolis draw.
6. On acceptance, the existing NVT synchronization allocates a new MACE
   neighbor list and refreshes forces at accepted coordinates. Rejection
   leaves the original positions, velocities, topology and MD list intact;
   random draws consumed by the attempted proposal are not rolled back.

These cutoffs are heuristic trial parameters, not fitted equilibrium MACE
bond lengths or validated transition-state coordinates. A structural check
at acceptance does not guarantee persistence during subsequent MD. The
geometry move, relaxation and filtering are an exploratory reactive proposal,
not a demonstrated detailed-balance-preserving equilibrium MC kernel.
The energy difference still includes whole-system relaxation, and is not an
isolated chemical reaction energy.

## Validation and compatibility

Run `JAX_ENABLE_X64=True JAX_PLATFORMS=cpu python -m pytest -q --strict-markers`.
The added tests cover explicit placement, PBC, screening, reverse geometry,
product validation, and rejection without committing topology or coordinates.
Actual MACE GPU product stability requires a new production/pilot trajectory.
Use the existing full-MACE SLURM command and new output paths; start from
initial inputs, not an old full-MACE checkpoint. The proposal policy is now
included in the checkpoint backend fingerprint. Earlier full-MACE checkpoints
are intentionally incompatible. New checkpoints retain the usual restart
semantics. Other simulation modes retain their prior backend identity.

The stdout `MACE proposal:` diagnostics report probe and relaxed P-F/Li-F
pairs and rejection reasons (including `mace_product_probe_failed` and
`mace_relaxed_product_absent`). CSV schemas are unchanged; candidate/event
geometry fields still describe the pre-proposal candidate. Accepted events
now pass the structural test at relaxation end, but products may still
recombine later. Compare accepted events with the geometry-based trajectory
analysis; no additional diagnostics files are generated.

## Optional common physically motivated proposal

Use `--common-lj-geometry` with LiPF6 Metropolis simulations (classical,
hybrid, or full MACE). Without the flag the existing policies are unchanged.
Use the flag for all three simulations in a controlled comparison.

The P-F minimum separation is the original product-side Lorentz-mixed LJ
minimum, 2^(1/6) * (sigma_P + sigma_F)/2 = approximately 3.632820 A.
For Li-F the target is the isolated, unscreened LJ plus attractive Coulomb
pair minimum, using Lorentz-Berthelot mixing and 332.06371 kcal A/(mol e^2).
With the LiF template this is approximately 1.800298 A. The pair model is
only a geometry heuristic, not the complete classical or MACE energy.
If Li can be kept fixed with the minimum P-F separation satisfied, the
probe can place F farther from P. Otherwise the proposal can move both F
and Li. Existing clash, displacement and basin checks remain unchanged;
these are heuristic criteria, not fitted equilibrium distances. A failed
probe is rejected rather than keeping the reactant coordinates.

The common flag uses the same pre- and post-relaxation structural checks
for all three Metropolis modes. For full MACE, `--relaxation-time-ps 0.0`
continues to skip trial relaxation and evaluate the proposed configuration
directly. For classical and hybrid modes positive relaxation is required.
Rate mode does not support this flag. The checkpoint metadata identifies the
common proposal policy and relaxation settings; begin a new run rather
than enabling it on an old checkpoint.

Neither this proposal nor the optional relaxation establishes detailed
balance. Spontaneous recombination after acceptance is not automatically
reflected in reaction bookkeeping; compare geometric trajectory counts.
