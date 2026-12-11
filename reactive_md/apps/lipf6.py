# reactive_md/main.py
from __future__ import annotations

import argparse
import gzip
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp
from jax_md import space

from ..extract_params_oplsaa import parse_lammps_data
from ..config import SimConfig
from ..reactions.templates_pf5 import make_pf5_template, make_lif_template
from ..reactions.lipf6 import LiPF6Reaction, discover_pf6_and_li
from ..forcefield import build_forcefield
from ..reaction import (
    SystemState,
    maybe_react_one_event,
    maybe_react_rate_events,
)
from ..reactions.lipf6_driver import run_md_nvt_with_reactions
from ..lammps_io import write_lammps_dump_frame
from ..md_units import md_unit_factors


def _open_text_output(path: str, *, restart: bool = False,
                      checkpoint_enabled: bool = False):
    """Open output without erasing data on restart.

    The observer restores saved offsets by seeking and truncating. gzip streams
    do not support that rollback, so checkpointed runs use plain text outputs.
    """
    if path.endswith(".gz"):
        if checkpoint_enabled:
            raise ValueError(
                "Checkpoint/restart requires uncompressed output files; "
                f"remove .gz from {path!r}"
            )
        return gzip.open(path, "wt")
    if restart:
        # r+ never truncates; the observer validates and rolls back this file.
        return open(path, "r+", encoding="utf-8", newline="")
    return open(path, "w+" if checkpoint_enabled else "w",
                encoding="utf-8", newline="")


def main(cfg: SimConfig, *, reaction_step_factory=None,
         checkpoint_path: str | None = None,
         checkpoint_every_steps: int | None = None,
         restart_path: str | None = None):
    """Run LiPF6 MD; cfg.steps is the total target step on restart."""
    if cfg.mace_model_file is not None:
        if not (cfg.use_mace_mc or cfg.use_mace_md):
            raise ValueError("Local MACE model requires a MACE backend")
        if cfg.mace_source != "mp" or cfg.mace_variant is not None:
            raise ValueError("Local MACE model cannot be combined with a foundation selection")
        if not Path(cfg.mace_model_file).expanduser().is_file():
            raise FileNotFoundError(cfg.mace_model_file)
    if cfg.reaction_mode not in ("metropolis", "rate"):
        raise ValueError(f"Unsupported reaction mode: {cfg.reaction_mode!r}")
    if cfg.common_lj_geometry and cfg.reaction_mode != "metropolis":
        raise ValueError("Common LJ geometry requires metropolis mode")
    if cfg.reaction_mode == "rate" and cfg.use_mace_mc:
        raise ValueError("MACE-MC is only supported in metropolis mode")
    if cfg.reaction_mode == "metropolis" and cfg.use_mace_md and not cfg.use_mace_mc:
        raise ValueError("Metropolis with MACE-MD requires MACE-MC")
    if not np.isfinite(cfg.relaxation_time_ps) or cfg.relaxation_time_ps < 0.0:
        raise ValueError("relaxation_time_ps must be nonnegative and finite")
    if cfg.relaxation_time_ps == 0.0 and not (
        cfg.reaction_mode == "metropolis" and cfg.use_mace_md and cfg.use_mace_mc
    ):
        raise ValueError("Zero trial relaxation requires full MACE MD/MC in metropolis mode")
    if cfg.mace_graph_format not in ("dense", "sparse"):
        raise ValueError("Unsupported MACE graph format")
    if cfg.mace_graph_format != "dense" and not (cfg.use_mace_mc or cfg.use_mace_md):
        raise ValueError("Sparse graph requires a MACE backend")
    if cfg.mace_equivariance_backend not in ("jax", "openeq", "cueq"):
        raise ValueError("Unsupported MACE equivariance backend")
    accelerated = cfg.mace_equivariance_backend != "jax"
    if (accelerated or cfg.mace_conv_fusion) and not (cfg.use_mace_mc or cfg.use_mace_md):
        raise ValueError("MACE equivariance acceleration requires a MACE backend")
    if cfg.mace_conv_fusion and not accelerated:
        raise ValueError("MACE convolution fusion requires openeq or cueq")
    if cfg.mace_energy_only and not (cfg.use_mace_mc or cfg.use_mace_md):
        raise ValueError("mace_energy_only requires a MACE backend")
    if restart_path is not None and checkpoint_path is None:
        checkpoint_path = restart_path
    checkpoint_enabled = checkpoint_path is not None or restart_path is not None
    if checkpoint_every_steps is not None and checkpoint_path is None:
        raise ValueError("checkpoint_every_steps requires a checkpoint file")
    if restart_path is not None and not Path(restart_path).is_file():
        raise FileNotFoundError(f"Restart checkpoint not found: {restart_path}")
    if checkpoint_enabled:
        for output in (cfg.dump_file, cfg.event_log_file, cfg.candidate_log_file):
            if output is not None and str(output).endswith(".gz"):
                raise ValueError(
                    "Checkpoint/restart requires uncompressed outputs; "
                    f"remove .gz from {output!r}"
                )
    (
        positions,
        bonds,
        angles,
        torsions,
        impropers,
        nonbonded,
        molecule_id,
        box,
        masses,
        atom_types,
    ) = parse_lammps_data(cfg.data_file, cfg.settings_file)

    charges, sigmas, epsilons, pair_indices, is_14_mask = nonbonded

    float_dtype = np.float64 if jax.config.jax_enable_x64 else np.float32
    positions = np.asarray(positions, dtype=float_dtype)
    mass_factor, kb_md = md_unit_factors(cfg.md_unit_system)
    masses = np.asarray(masses, dtype=float_dtype) * mass_factor
    atom_types = np.asarray(atom_types, dtype=np.int32)
    molecule_id = np.asarray(molecule_id, dtype=np.int32)
    box = np.asarray(box, dtype=float_dtype)

    atom_ids = np.arange(1, positions.shape[0] + 1, dtype=np.int32)

    print(
        f"Loaded: n_atoms={positions.shape[0]}, "
        f"bonds={bonds[0].shape[0]}, "
        f"angles={angles[0].shape[0]}"
    )

    pf6_atoms, li_atoms = discover_pf6_and_li(
        atom_types,
        molecule_id,
        p_type=cfg.p_type,
        f_type=cfg.f_type,
        li_type=cfg.li_type,
    )

    print(f"Discovered PF6 units: {pf6_atoms.shape[0]}")
    print(f"Discovered Li atoms:  {li_atoms.shape[0]}")
    print(
        "Reaction coordinate: "
        f"sigma = d(P-F) - d(Li-F); "
        f"sigma_mid={cfg.sigma_mid:.3f} Å, "
        f"sigma_width={cfg.sigma_width:.3f} Å"
    )

    print(f"Reaction mode: {cfg.reaction_mode}")
    if cfg.reaction_mode == "rate":
        print(
            f"Rate parameters: "
            f"k={cfg.reaction_rate_ps} ps^-1, "
            f"nominal_dt_reactive={cfg.check_every * cfg.dt:.4f} ps, "
            f"max_reactions_per_check={cfg.max_reactions_per_check}"
        )

    if cfg.dump_file is not None:
        dump_every = cfg.dump_every if cfg.dump_every is not None else cfg.check_every
        print(f"Writing LAMMPS dump trajectory to: {cfg.dump_file}")
        print(f"Trajectory write interval: every {dump_every} steps")
        if cfg.dump_file.endswith(".gz"):
            print("Trajectory compression: gzip")

    if cfg.event_log_file is not None:
        print(f"Writing reaction event log to: {cfg.event_log_file}")
        if cfg.event_log_file.endswith(".gz"):
            print("Event log compression: gzip")

    if cfg.candidate_log_file is not None:
        print(f"Writing sigma candidate log to: {cfg.candidate_log_file}")
        print(f"Candidate log top N per check: {cfg.candidate_log_top_n}")
        if cfg.candidate_log_file.endswith(".gz"):
            print("Candidate log compression: gzip")

    if pf6_atoms.shape[0] > 0:
        print("First PF6 block indices:", pf6_atoms[0])
        print("First PF6 block types:", atom_types[pf6_atoms[0]])

    if li_atoms.shape[0] > 0:
        print("First Li index:", li_atoms[0], "type:", atom_types[li_atoms[0]])

    _disp_periodic, shift_fn = space.periodic(box)

    ff = build_forcefield(
        R=jnp.array(positions),
        box=box,
        bond_idx=np.array(bonds[0], dtype=np.int32),
        k_b=np.array(bonds[1], dtype=float_dtype),
        r0=np.array(bonds[2], dtype=float_dtype),
        angle_idx=np.array(angles[0], dtype=np.int32),
        k_theta=np.array(angles[1], dtype=float_dtype),
        theta0=np.array(angles[2], dtype=float_dtype),
        torsions=(
            np.array(torsions[0], dtype=np.int32),
            np.array(torsions[1], dtype=float_dtype),
            np.array(torsions[2], dtype=np.int32),
            np.array(torsions[3], dtype=float_dtype),
        ),
        impropers=(
            np.array(impropers[0], dtype=np.int32),
            np.array(impropers[1], dtype=float_dtype),
            np.array(impropers[2], dtype=np.int32),
            np.array(impropers[3], dtype=float_dtype),
        ),
        charges=np.array(charges, dtype=float_dtype),
        sigmas=np.array(sigmas, dtype=float_dtype),
        epsilons=np.array(epsilons, dtype=float_dtype),
        molecule_id=molecule_id,
        r_cut=cfg.r_cut,
        dr_threshold=cfg.dr_threshold,
    )

    sys = SystemState(
        bonds=(
            jnp.array(bonds[0], dtype=int),
            jnp.array(bonds[1]),
            jnp.array(bonds[2]),
        ),
        angles=(
            jnp.array(angles[0], dtype=int),
            jnp.array(angles[1]),
            jnp.array(angles[2]),
        ),
        torsions=(
            jnp.array(torsions[0], dtype=int),
            jnp.array(torsions[1]),
            jnp.array(torsions[2]),
            jnp.array(torsions[3]),
        ),
        impropers=(
            jnp.array(impropers[0], dtype=int),
            jnp.array(impropers[1]),
            jnp.array(impropers[2]),
            jnp.array(impropers[3]),
        ),
        charges=jnp.array(charges),
        sigmas=jnp.array(sigmas),
        epsilons=jnp.array(epsilons),
        molecule_id=jnp.array(molecule_id, dtype=int),
        pf6_reacted=jnp.zeros((pf6_atoms.shape[0],), dtype=jnp.bool_),
        pf6_leave_f=jnp.full((pf6_atoms.shape[0],), -1, dtype=jnp.int32),
        pf6_li_partner=jnp.full((pf6_atoms.shape[0],), -1, dtype=jnp.int32),
    )

    pf5 = make_pf5_template()
    lif = make_lif_template()

    reaction = LiPF6Reaction(
       pf6_atoms=pf6_atoms,
       li_atoms=li_atoms,
       atom_types=atom_types,
       pf5=pf5,
       lif=lif,
       p_type=cfg.p_type,
       f_type=cfg.f_type,
       li_type=cfg.li_type,
    )  

    reaction.set_reference_state(sys)
    if cfg.common_lj_geometry:
        from ..reactions.mace_lipf6_geometry import COMMON_LJ_ID, lj_targets
        pf, lif_target = lj_targets(reaction)
        print(f"Reaction geometry policy: {COMMON_LJ_ID}; P-F minimum={pf:.6f} Å; Li-F target={lif_target:.6f} Å")

    mc_energy_evaluator = None
    md_energy_fn = None
    md_neighbor_fn = None
    md_backend_id = None
    mc_backend_id = None
    relaxation_kernel_cache = None
    # Classical Metropolis is the default when MACE-MC is disabled.
    beta = 1.0 / (cfg.kb_real * cfg.temperature_k)
   
    if cfg.use_mace_mc or cfg.use_mace_md:
        from ..mace_setup import build_mace_model
        from ..mace_energy import build_mace_energy_system
        from ..mace_mc_energy import MaceJaxEnergyEvaluator

        type_to_Z = {
            1: 6,   # C
            2: 8,   # O
            3: 8,   # O
            4: 6,   # C
            5: 1,   # H
            6: 15,  # P
            7: 9,   # F
            8: 3,   # Li
        }

        z_atomic = np.array([type_to_Z[int(t)] for t in atom_types], dtype=np.int32)

        print("Unique atom types:", np.unique(atom_types))
        print("Unique atomic numbers:", np.unique(z_atomic))
        local_model = cfg.mace_model_file is not None
        if local_model:
            print(f"Loading local MACE model: {cfg.mace_model_file}")
        else:
            print(f"Loading MACE model: source={cfg.mace_source}, variant={cfg.mace_variant}")
        model_result = build_mace_model(
            source=cfg.mace_source,
            variant=cfg.mace_variant,
            **({"model_file": cfg.mace_model_file,
                "required_atomic_numbers": np.unique(z_atomic)} if local_model else {}),
            **({"equivariance_backend": cfg.mace_equivariance_backend,
                "conv_fusion": cfg.mace_conv_fusion} if accelerated else {}),
            **({"return_backend_id": True} if local_model or (checkpoint_enabled and (cfg.use_mace_md or accelerated)) else {}),
        )
        jax_model, jax_model_config, _torch_config = model_result[:3]
        if local_model:
            print(f"Local MACE model identity: {model_result[3]}")
        if (local_model or accelerated) and checkpoint_enabled and cfg.use_mace_mc and not cfg.use_mace_md:
            from ..mace_identity import fingerprint
            mc_backend_id = fingerprint(model_result[3], z_atomic,
                                        cfg.mace_dr_threshold, cfg.mace_capacity_multiplier,
                                        cfg.mace_graph_format, cfg.mace_energy_only,
                                        cfg.sigma_mid, cfg.sigma_width, cfg.allow_reverse_mc,
                                        cfg.relaxation_time_ps, cfg.relaxation_dt_ps,
                                        cfg.relaxation_tau_ps, cfg.common_lj_geometry)
        if checkpoint_enabled and cfg.use_mace_md:
            from ..mace_identity import fingerprint
            md_backend_id = fingerprint(
                model_result[3], z_atomic, cfg.mace_dr_threshold,
                cfg.mace_capacity_multiplier, cfg.md_unit_system,
                cfg.reaction_mode, cfg.use_mace_mc,
                cfg.sigma_mid, cfg.sigma_width, cfg.reaction_rate_ps,
                cfg.activation_energy_eV, cfg.prefactor_ps,
                cfg.max_reactions_per_check, cfg.reverse_rate_ps,
                cfg.allow_reverse_mc, cfg.relaxation_dt_ps,
                cfg.relaxation_time_ps, cfg.relaxation_tau_ps,
                cfg.r_cut, cfg.dr_threshold, cfg.p_type, cfg.f_type, cfg.li_type,
            )
            if cfg.reaction_mode == "metropolis" and cfg.use_mace_mc:
                from ..reactions.mace_lipf6_geometry import PROPOSAL_ID
                md_backend_id = fingerprint(md_backend_id, PROPOSAL_ID)
            if cfg.mace_energy_only:
                md_backend_id = fingerprint(md_backend_id, "mace-energy-only-v1")
            if cfg.mace_graph_format != "dense":
                md_backend_id = fingerprint(md_backend_id, "mace-graph-v1", cfg.mace_graph_format)

        (
            _mace_disp_fn,
            _mace_shift_fn,
            mace_neighbor_fn,
            mace_make_energy_fn,
        ) = build_mace_energy_system(
            jax_model=jax_model,
            jax_model_config=jax_model_config,
            z_atomic=z_atomic,
            box0=box,
            ensemble="nve",
            dr_threshold=cfg.mace_dr_threshold,
            capacity_multiplier=cfg.mace_capacity_multiplier,
            **({"energy_only": True} if cfg.mace_energy_only else {}),
            **({"graph_format": cfg.mace_graph_format} if cfg.mace_graph_format != "dense" else {}),
        )
        if accelerated:
            print(f"MACE equivariance backend: {cfg.mace_equivariance_backend}, "
                  f"convolution fusion: {cfg.mace_conv_fusion}")
        print(f"MACE graph format: {cfg.mace_graph_format}")
        if cfg.mace_energy_only:
            print("MACE energy-only adapter: experimental (validated model required)")

        if cfg.use_mace_md:
           if cfg.md_unit_system == "real":
              energy_factor = 23.0605489  # eV -> kcal/mol
           elif cfg.md_unit_system == "metal":
              energy_factor = 1.0          # eV -> eV
           else:
              raise ValueError(
                 f"Unsupported MD unit system: {cfg.md_unit_system}"
              )

           def md_energy_fn(R, neighbor):
               energy_eV = mace_make_energy_fn(neighbor)(
                 R, box=box
               )
               return energy_factor * energy_eV

           md_neighbor_fn = mace_neighbor_fn
           from ..relaxation import LangevinKernelCache
           relaxation_kernel_cache = LangevinKernelCache()

           print("MD forces: MACE-JAX")

        if cfg.use_mace_mc:
           mc_energy_evaluator = MaceJaxEnergyEvaluator(
             neighbor_fn=mace_neighbor_fn,
             make_energy_fn=mace_make_energy_fn,
             box0=box,
           )

           print("Metropolis energy: MACE-JAX")
           if cfg.use_mace_md:
               from ..reactions.mace_lipf6_geometry import PROPOSAL_ID
               if not cfg.common_lj_geometry:
                   print(f"MACE reaction geometry policy: {PROPOSAL_ID[0]}")
               if cfg.relaxation_time_ps == 0.0:
                   print("MACE trial relaxation: disabled (direct geometry MC; experimental)")
           beta = 1.0 / (8.617333262e-5 * cfg.temperature_k)
        else:
           print("Metropolis energy: classical force field")
           beta = 1.0 / (cfg.kb_real * cfg.temperature_k)

    def reaction_step_fn(key, R, ff_in, sys_in, velocities, *, interval_ps):
        if cfg.reaction_mode == "rate":
            return maybe_react_rate_events(
                key,
                R,
                box,
                shift_fn=shift_fn,
                ff=ff_in,
                sys=sys_in,
                reaction=reaction,
                reaction_rate_ps=cfg.reaction_rate_ps,
                activation_energy_eV=cfg.activation_energy_eV,
                temperature_k=cfg.temperature_k,
                prefactor_ps=cfg.prefactor_ps,
                reactive_interval_ps=interval_ps,
                max_reactions_per_check=cfg.max_reactions_per_check,
                candidate_log_top_n=cfg.candidate_log_top_n,
                sigma_mid=cfg.sigma_mid,
                sigma_width=cfg.sigma_width,
                velocities=velocities, masses=masses, kb_real=kb_md,
                relaxation_dt_ps=cfg.relaxation_dt_ps,
                relaxation_time_ps=cfg.relaxation_time_ps,
                relaxation_tau_ps=cfg.relaxation_tau_ps,
                reverse_rate_ps=cfg.reverse_rate_ps,
                md_energy_fn=md_energy_fn,
                md_neighbor_fn=md_neighbor_fn,
                relaxation_kernel_cache=relaxation_kernel_cache,
            )

        return maybe_react_one_event(
            key,
            R,
            box,
            shift_fn=shift_fn,
            ff=ff_in,
            sys=sys_in,
            reaction=reaction,
            beta=beta,
            sigma_mid=cfg.sigma_mid,
            sigma_width=cfg.sigma_width,
            mc_energy_evaluator=mc_energy_evaluator,
            md_energy_fn=md_energy_fn,
            md_neighbor_fn=md_neighbor_fn,
            relaxation_kernel_cache=relaxation_kernel_cache,
            candidate_log_top_n=cfg.candidate_log_top_n,
            velocities=velocities, masses=masses,
            temperature_k=cfg.temperature_k, kb_real=kb_md,
            relaxation_dt_ps=cfg.relaxation_dt_ps,
            relaxation_time_ps=cfg.relaxation_time_ps,
            relaxation_tau_ps=cfg.relaxation_tau_ps,
            allow_reverse=cfg.allow_reverse_mc,
            common_lj_geometry=cfg.common_lj_geometry,
        )

    if reaction_step_factory is not None:
        reaction_step_fn = reaction_step_factory(
            reaction=reaction, box=box, shift_fn=shift_fn,
            masses=masses, cfg=cfg, initial_system=sys,
        )

    key = jax.random.PRNGKey(cfg.prng_seed)

    with ExitStack() as stack:
        dump_file = None
        event_file = None
        candidate_file = None

        if cfg.dump_file is not None:
            dump_file = stack.enter_context(_open_text_output(
                cfg.dump_file, restart=restart_path is not None,
                checkpoint_enabled=checkpoint_enabled,
            ))

        if cfg.event_log_file is not None:
            event_file = stack.enter_context(_open_text_output(
                cfg.event_log_file, restart=restart_path is not None,
                checkpoint_enabled=checkpoint_enabled,
            ))

        if cfg.candidate_log_file is not None:
            candidate_file = stack.enter_context(_open_text_output(
                cfg.candidate_log_file, restart=restart_path is not None,
                checkpoint_enabled=checkpoint_enabled,
            ))

        _result = run_md_nvt_with_reactions(
            key,
            cfg=cfg,
            init_positions=jnp.array(positions),
            masses=masses,
            shift_fn=shift_fn,
            ff=ff,
            sys=sys,
            reaction_step_fn=reaction_step_fn,
            box=box,
            atom_ids=atom_ids,
            atom_types=atom_types,
            dump_file=dump_file,
            dump_writer=write_lammps_dump_frame if dump_file is not None else None,
            event_file=event_file,
            candidate_file=candidate_file,
            passes_velocities=True,
            passes_interval_ps=reaction_step_factory is None,
            checkpoint_path=checkpoint_path,
            checkpoint_every_steps=checkpoint_every_steps,
            restart_path=restart_path,
            md_energy_fn=md_energy_fn,
            md_neighbor_fn=md_neighbor_fn,
            **({"md_backend_id": md_backend_id} if md_backend_id is not None else {}),
            **({"mc_backend_id": mc_backend_id} if mc_backend_id is not None else {}),
        )

    return _result


def cli(argv=None):
    default_cfg = SimConfig()

    parser = argparse.ArgumentParser(description="Reactive OPLS-AA MD using JAX-MD")

    parser.add_argument("--data", required=True, help="LAMMPS data file")
    parser.add_argument("--settings", required=True, help="LAMMPS settings file")

    parser.add_argument("--steps", type=int, default=None,
                        help="Total target MD steps, including steps before a restart")
    parser.add_argument("--check-every", type=int, default=None)
    parser.add_argument("--checkpoint-file", default=None,
                        help="Path to save an atomic MD checkpoint")
    parser.add_argument("--checkpoint-every", type=int, default=None,
                        help="Save every N MD steps (a multiple of --check-every)")
    parser.add_argument("--restart-from", default=None,
                        help="Resume from this checkpoint; outputs must be the original files")

    parser.add_argument("--sigma-mid", type=float, default=default_cfg.sigma_mid)
    parser.add_argument("--sigma-width", type=float, default=default_cfg.sigma_width)

    parser.add_argument(
        "--reaction-mode",
        choices=["metropolis", "rate"],
        default=default_cfg.reaction_mode,
    )
    parser.add_argument(
        "--reaction-rate-ps",
        type=float,
        default=default_cfg.reaction_rate_ps,
    )
    parser.add_argument(
        "--activation-energy-eV",
        type=float,
        default=default_cfg.activation_energy_eV,
    )

    parser.add_argument(
        "--prefactor-ps",
        type=float,
        default=default_cfg.prefactor_ps,
    )

    parser.add_argument("--reverse-rate-ps", type=float, default=0.0,
                        help="Optional reverse recombination rate (ps^-1); default off")
    parser.add_argument("--allow-reverse-mc", action="store_true",
                        help="Enable exploratory reverse Metropolis proposals")
    parser.add_argument("--relaxation-dt-ps", type=float, default=default_cfg.relaxation_dt_ps)
    parser.add_argument("--common-lj-geometry", action="store_true",
                        help="Use common product-side LJ geometry and structural checks for all MC modes")
    parser.add_argument("--relaxation-time-ps", type=float, default=default_cfg.relaxation_time_ps)
    parser.add_argument("--relaxation-tau-ps", type=float, default=default_cfg.relaxation_tau_ps)

    parser.add_argument(
        "--max-reactions-per-check",
        type=int,
        default=default_cfg.max_reactions_per_check,
    )

    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--md-unit-system", choices=("real", "metal"),default="real", help="Unit system for the MD force field (default: real).",)
    parser.add_argument("--tau-T", type=float, default=0.1, help="Nose-Hoover thermostat coupling time in ps (default: 0.1).",)

    parser.add_argument(
        "--dump-file",
        default=None,
        help="LAMMPS dump trajectory output file. Use .gz for gzip compression.",
    )
    parser.add_argument(
        "--dump-every",
        type=int,
        default=None,
        help="Write trajectory every N MD steps. Defaults to check_every.",
    )
    parser.add_argument(
        "--event-log-file",
        default=None,
        help="CSV event log for accepted topology-changing reactions. Use .gz for gzip.",
    )

    parser.add_argument(
        "--candidate-log-file",
        default=None,
        help="CSV sigma candidate log. Use .gz for gzip.",
    )
    parser.add_argument(
        "--candidate-log-top-n",
        type=int,
        default=default_cfg.candidate_log_top_n,
        help="Number of top sigma candidate records to log per check.",
    )

    parser.add_argument(
        "--use-mace-mc",
        action="store_true",
        help="Use MACE-JAX energies for Metropolis acceptance only.",
    )
    parser.add_argument(
        "--use-mace-md",
        action="store_true",
        help="Use MACE-JAX forces for NVT MD integration.",
    )
    parser.add_argument("--mace-graph-format", choices=("dense", "sparse"),
                        default=default_cfg.mace_graph_format,
                        help="MACE graph representation (sparse is opt-in)")
    parser.add_argument("--mace-equivariance-backend", choices=("jax", "openeq", "cueq"),
                        default=default_cfg.mace_equivariance_backend,
                        help="Optional channel-wise tensor product backend (default: jax)")
    parser.add_argument("--mace-conv-fusion", action="store_true",
                        help="Fuse tensor products and aggregation with openeq or cueq")
    parser.add_argument("--mace-energy-only", action="store_true",
                        help="Experimental: disable internal model force calculation; benchmark first")
    parser.add_argument("--mace-source", default=None)
    parser.add_argument("--mace-variant", default=None)
    parser.add_argument("--mace-model-file", help="Trusted local single-head MACE Torch model (.model)")
    parser.add_argument(
        "--mace-dr-threshold",
        type=float,
        default=default_cfg.mace_dr_threshold,
    )
    parser.add_argument(
        "--mace-capacity-multiplier",
        type=float,
        default=default_cfg.mace_capacity_multiplier,
    )

    args = parser.parse_args(argv)
    if (args.mace_equivariance_backend != "jax" or args.mace_conv_fusion) and not (
        args.use_mace_mc or args.use_mace_md
    ):
        parser.error("MACE equivariance acceleration requires --use-mace-mc or --use-mace-md")
    if args.mace_conv_fusion and args.mace_equivariance_backend == "jax":
        parser.error("--mace-conv-fusion requires openeq or cueq")
    if args.mace_model_file is not None:
        if args.mace_source is not None or args.mace_variant is not None:
            parser.error("--mace-model-file cannot be combined with --mace-source or --mace-variant")
        if not (args.use_mace_mc or args.use_mace_md):
            parser.error("--mace-model-file requires --use-mace-mc or --use-mace-md")

    cfg = SimConfig(
        data_file=str(Path(args.data).expanduser().resolve()),
        settings_file=str(Path(args.settings).expanduser().resolve()),
        steps=args.steps if args.steps is not None else default_cfg.steps,
        check_every=args.check_every if args.check_every is not None else default_cfg.check_every,
        sigma_mid=args.sigma_mid,
        sigma_width=args.sigma_width,
        reaction_mode=args.reaction_mode,
        reaction_rate_ps=args.reaction_rate_ps,
        activation_energy_eV=args.activation_energy_eV,
        prefactor_ps=args.prefactor_ps,
        max_reactions_per_check=args.max_reactions_per_check,
        reverse_rate_ps=args.reverse_rate_ps,
        allow_reverse_mc=args.allow_reverse_mc,
        relaxation_dt_ps=args.relaxation_dt_ps,
        relaxation_time_ps=args.relaxation_time_ps,
        relaxation_tau_ps=args.relaxation_tau_ps,
        temperature_k=args.temperature if args.temperature is not None else default_cfg.temperature_k,
        prng_seed=args.seed if args.seed is not None else default_cfg.prng_seed,
        md_unit_system=args.md_unit_system,
        tau_T=args.tau_T,
        dump_file=(
            str(Path(args.dump_file).expanduser().resolve())
            if args.dump_file is not None
            else None
        ),
        dump_every=args.dump_every,
        event_log_file=(
            str(Path(args.event_log_file).expanduser().resolve())
            if args.event_log_file is not None
            else None
        ),
        candidate_log_file=(
            str(Path(args.candidate_log_file).expanduser().resolve())
            if args.candidate_log_file is not None
            else None
        ),
        candidate_log_top_n=args.candidate_log_top_n,
        use_mace_mc=args.use_mace_mc,
        use_mace_md=args.use_mace_md,
        mace_source=args.mace_source if args.mace_source is not None else default_cfg.mace_source,
        mace_model_file=str(Path(args.mace_model_file).expanduser().resolve()) if args.mace_model_file is not None else None,
        mace_variant=args.mace_variant,
        mace_dr_threshold=args.mace_dr_threshold,
        mace_capacity_multiplier=args.mace_capacity_multiplier,
        mace_energy_only=args.mace_energy_only,
        mace_graph_format=args.mace_graph_format,
        mace_equivariance_backend=args.mace_equivariance_backend,
        mace_conv_fusion=args.mace_conv_fusion,
        common_lj_geometry=args.common_lj_geometry,
    )

    main(
        cfg,
        checkpoint_path=(
            str(Path(args.checkpoint_file).expanduser().resolve())
            if args.checkpoint_file is not None else None
        ),
        checkpoint_every_steps=args.checkpoint_every,
        restart_path=(
            str(Path(args.restart_from).expanduser().resolve())
            if args.restart_from is not None else None
        ),
    )


if __name__ == "__main__":
    cli()


