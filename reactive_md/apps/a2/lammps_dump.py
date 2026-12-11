"""LAMMPS-style dump writer for the reactive A2 benchmark.

Writes one frame per call. Particle IDs and types remain constant.
The driver writes synchronized per-frame bond connectivity separately.
"""
from __future__ import annotations

import numpy as np


def write_lammps_dump_frame(
    *, file, step, box, atom_ids, atom_types, masses,
    wrapped_positions, unwrapped_positions,
):
    box = np.asarray(box, dtype=np.float64).reshape(3)
    ids = np.asarray(atom_ids, dtype=np.int64).reshape(-1)
    types = np.asarray(atom_types, dtype=np.int64).reshape(-1)
    masses = np.asarray(masses, dtype=np.float64).reshape(-1)
    wrapped = np.asarray(wrapped_positions, dtype=np.float64)
    unwrapped = np.asarray(unwrapped_positions, dtype=np.float64)
    n = len(ids)
    if wrapped.shape != (n, 3) or unwrapped.shape != (n, 3):
        raise ValueError("Coordinate arrays must have shape (n_atoms, 3)")
    if len(types) != n or len(masses) != n:
        raise ValueError("IDs, types and masses must have matching lengths")
    if len(np.unique(ids)) != n or np.any(ids <= 0):
        raise ValueError("Atom IDs must be unique and positive")
    if not np.isfinite(box).all() or np.any(box <= 0):
        raise ValueError("Box lengths must be finite and positive")
    if not np.isfinite(wrapped).all() or not np.isfinite(unwrapped).all():
        raise ValueError("Coordinates must be finite")
    wrapped = np.mod(wrapped, box)
    file.write(f"ITEM: TIMESTEP\n{int(step)}\n")
    file.write(f"ITEM: NUMBER OF ATOMS\n{n}\n")
    file.write("ITEM: BOX BOUNDS pp pp pp\n")
    for length in box:
        file.write(f"0.0000000000 {length:.10f}\n")
    file.write("ITEM: ATOMS id type mass x y z xu yu zu\n")
    for k in range(n):
        x, y, z = wrapped[k]
        xu, yu, zu = unwrapped[k]
        file.write(
            f"{ids[k]} {types[k]} {masses[k]:.8g} "
            f"{x:.8f} {y:.8f} {z:.8f} "
            f"{xu:.8f} {yu:.8f} {zu:.8f}\n"
        )
