"""Online partial RDFs for the 64 A + 64 B reactive A + A <-> A2 model.

All RDFs are normalized using the *instantaneous number of eligible pairs*
for each sampled frame, then summed across frames. This is essential when
association/dissociation changes the populations of the species.

Samples are taken after the reactive check and any accepted-event relaxation.
Only ordinary-MD time (step * dt) determines the post-equilibration window.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np


SITE_PAIRS = (
    "A_A_all", "A_B_all", "B_B", "A_A_inter",
    "A_free_A_free", "A_free_A_bonded", "A_free_B",
    "A_bonded_A_bonded_all", "A_bonded_A_bonded_inter", "A_bonded_B",
)
COM_PAIRS = ("A2COM_A2COM", "A2COM_A_free", "A2COM_B")
ALL_PAIRS = SITE_PAIRS + COM_PAIRS
WINDOWS = ("all", "post_equilibration")


class ReactiveA2RDF:
    def __init__(
        self, *, box, n_a: int = 64, n_atoms: int = 128,
        bin_width: float = 0.1, r_max: float = 14.0,
        equilibration_ps: float = 5000.0, sample_every_checks: int = 1,
    ):
        self.box = np.asarray(box, dtype=np.float64).reshape(-1)
        if self.box.shape != (3,) or np.any(self.box <= 0):
            raise ValueError("Expected positive orthorhombic box lengths (3,).")
        if not 0 < n_a < n_atoms:
            raise ValueError("Expected 0 < n_a < n_atoms.")
        if not 0 < r_max < float(np.min(self.box)) / 2:
            raise ValueError("r_max must be below half the shortest box length.")
        if bin_width <= 0 or equilibration_ps < 0 or sample_every_checks < 1:
            raise ValueError("Invalid RDF sampling parameters.")
        self.n_a, self.n_atoms = int(n_a), int(n_atoms)
        self.equilibration_ps = float(equilibration_ps)
        self.sample_every_checks = int(sample_every_checks)
        self.edges = np.arange(0.0, r_max, bin_width, dtype=np.float64)
        self.edges = np.append(self.edges, r_max)
        self.shell_volumes = (4 * np.pi / 3) * (self.edges[1:]**3 - self.edges[:-1]**3)
        self.volume = float(np.prod(self.box))
        self.i, self.j = np.triu_indices(self.n_atoms, 1)
        self.checks_seen = 0
        self.frames = {w: 0 for w in WINDOWS}
        self.counts = {w: {k: np.zeros(len(self.edges) - 1, dtype=np.int64)
                           for k in ALL_PAIRS} for w in WINDOWS}
        self.pair_exposures = {w: {k: 0 for k in ALL_PAIRS} for w in WINDOWS}
        self.bond_counts = {w: np.zeros(len(self.edges) - 1, dtype=np.int64)
                            for w in WINDOWS}
        self.bond_exposures = {w: 0 for w in WINDOWS}
        self.population_rows = []

    def _minimum_image(self, delta):
        return delta - self.box * np.rint(delta / self.box)

    def observe(self, *, step, md_time_ps, positions, system):
        if int(step) == 0:
            return
        self.checks_seen += 1
        if self.checks_seen % self.sample_every_checks:
            return
        pos = np.asarray(positions, dtype=np.float64)
        if pos.shape != (self.n_atoms, 3):
            raise ValueError(f"Expected positions {(self.n_atoms, 3)}, got {pos.shape}.")
        bonds = np.asarray(system.bonds[0], dtype=np.int64).reshape(-1, 2)
        if bonds.size and (np.any(bonds < 0) or np.any(bonds >= self.n_a)):
            raise ValueError("This RDF observer requires A-A bonds only.")
        if bonds.size and np.unique(bonds).size != bonds.size:
            raise ValueError("A atom participates in more than one A2 bond.")
        bonded = np.zeros(self.n_atoms, dtype=bool)
        if bonds.size:
            bonded[bonds.ravel()] = True
        a = np.arange(self.n_atoms) < self.n_a
        b = ~a
        free = a & ~bonded
        pair_bond = np.zeros((self.n_atoms, self.n_atoms), dtype=bool)
        if bonds.size:
            pair_bond[bonds[:, 0], bonds[:, 1]] = True
            pair_bond[bonds[:, 1], bonds[:, 0]] = True
        intramolecular = pair_bond[self.i, self.j]
        i, j = self.i, self.j
        aa = a[i] & a[j]
        ab = (a[i] & b[j]) | (b[i] & a[j])
        bb = b[i] & b[j]
        ff = free[i] & free[j]
        fb = (free[i] & bonded[j]) | (bonded[i] & free[j])
        fB = (free[i] & b[j]) | (b[i] & free[j])
        bonded_bonded = bonded[i] & bonded[j]
        bonded_B = (bonded[i] & b[j]) | (b[i] & bonded[j])
        masks = {
            "A_A_all": aa, "A_B_all": ab, "B_B": bb,
            "A_A_inter": aa & ~intramolecular,
            "A_free_A_free": ff, "A_free_A_bonded": fb,
            "A_free_B": fB,
            "A_bonded_A_bonded_all": bonded_bonded,
            "A_bonded_A_bonded_inter": bonded_bonded & ~intramolecular,
            "A_bonded_B": bonded_B,
        }
        distances = np.linalg.norm(self._minimum_image(pos[i] - pos[j]), axis=1)
        # Periodic molecular centers must be constructed from minimum-image
        # bond vectors; averaging wrapped coordinates directly is incorrect.
        if len(bonds):
            d = self._minimum_image(pos[bonds[:, 1]] - pos[bonds[:, 0]])
            centers = (pos[bonds[:, 0]] + 0.5 * d) % self.box
            bond_lengths = np.linalg.norm(d, axis=1)
        else:
            centers = np.empty((0, 3), dtype=np.float64)
            bond_lengths = np.empty(0, dtype=np.float64)

        def cross_distances(x, y):
            if not len(x) or not len(y):
                return np.empty(0, dtype=np.float64), 0
            delta = self._minimum_image(x[:, None, :] - y[None, :, :])
            return np.linalg.norm(delta, axis=-1).ravel(), len(x) * len(y)

        com_data = {}
        if len(centers) >= 2:
            ci, cj = np.triu_indices(len(centers), 1)
            com_data["A2COM_A2COM"] = (
                np.linalg.norm(self._minimum_image(centers[ci] - centers[cj]), axis=1),
                len(ci),
            )
        else:
            com_data["A2COM_A2COM"] = (np.empty(0), 0)
        com_data["A2COM_A_free"] = cross_distances(centers, pos[free])
        com_data["A2COM_B"] = cross_distances(centers, pos[b])

        windows = ["all"]
        if float(md_time_ps) >= self.equilibration_ps:
            windows.append("post_equilibration")
        for window in windows:
            self.frames[window] += 1
            for name, mask in masks.items():
                self.counts[window][name] += np.histogram(distances[mask], bins=self.edges)[0]
                self.pair_exposures[window][name] += int(np.count_nonzero(mask))
            for name, (ds, npairs) in com_data.items():
                self.counts[window][name] += np.histogram(ds, bins=self.edges)[0]
                self.pair_exposures[window][name] += npairs
            self.bond_counts[window] += np.histogram(bond_lengths, bins=self.edges)[0]
            self.bond_exposures[window] += len(bonds)
        self.population_rows.append((int(step), float(md_time_ps), len(bonds),
                                     int(free.sum()), int(bonded.sum()), int(b.sum())))

    def write(self, output_dir):
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        centers = (self.edges[1:] + self.edges[:-1]) / 2
        rdf_path = output_dir / "a2_rdfs.csv"
        with rdf_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(("window", "pair", "r_angstrom", "g_r", "count",
                             "ideal_count", "eligible_pair_frames", "n_frames"))
            for window in WINDOWS:
                for name in ALL_PAIRS:
                    exposure = self.pair_exposures[window][name]
                    ideal = exposure / self.volume * self.shell_volumes
                    counts = self.counts[window][name]
                    for r, observed, expected in zip(centers, counts, ideal):
                        g = observed / expected if expected > 0 else float("nan")
                        writer.writerow((window, name, f"{r:.6f}", f"{g:.8g}",
                                         int(observed), f"{expected:.8g}",
                                         exposure, self.frames[window]))
        bond_path = output_dir / "a2_bond_lengths.csv"
        with bond_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(("window", "r_angstrom", "probability_density_per_angstrom",
                             "count", "total_bonds_sampled"))
            for window in WINDOWS:
                exposure = self.bond_exposures[window]
                for r, width, count in zip(centers, np.diff(self.edges), self.bond_counts[window]):
                    density = count / (exposure * width) if exposure else float("nan")
                    writer.writerow((window, f"{r:.6f}", f"{density:.8g}",
                                     int(count), exposure))
        population_path = output_dir / "a2_rdf_frames.csv"
        with population_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(("step", "md_time_ps", "n_a2", "n_a_free", "n_a_bonded", "n_b"))
            writer.writerows(self.population_rows)
        return rdf_path, bond_path, population_path
