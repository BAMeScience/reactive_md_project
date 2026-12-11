
"""Regression tests for packaged A2 trajectory and RDF output."""

import csv
import io
from types import SimpleNamespace

import numpy as np
import pytest

from reactive_md.apps.a2.lammps_dump import write_lammps_dump_frame
from reactive_md.apps.a2.rdf import ReactiveA2RDF


def test_output_module_imports():
    assert callable(write_lammps_dump_frame)
    assert callable(ReactiveA2RDF)


def test_lammps_dump_frame():
    output = io.StringIO()

    write_lammps_dump_frame(
        file=output,
        step=100,
        box=[10.0, 10.0, 10.0],
        atom_ids=[1, 2],
        atom_types=[1, 2],
        masses=[12.0, 16.0],
        wrapped_positions=[
            [10.5, 2.0, 3.0],
            [-0.5, 4.0, 5.0],
        ],
        unwrapped_positions=[
            [20.5, 2.0, 3.0],
            [-10.5, 4.0, 5.0],
        ],
    )

    lines = output.getvalue().splitlines()

    assert lines[:5] == [
        "ITEM: TIMESTEP",
        "100",
        "ITEM: NUMBER OF ATOMS",
        "2",
        "ITEM: BOX BOUNDS pp pp pp",
    ]

    for line in lines[5:8]:
        np.testing.assert_allclose(
            [float(x) for x in line.split()],
            [0.0, 10.0],
        )

    assert lines[8] == "ITEM: ATOMS id type mass x y z xu yu zu"
    assert len(lines) == 11

    atoms = np.array([
        [float(x) for x in line.split()]
        for line in lines[9:]
    ])

    np.testing.assert_allclose(
        atoms,
        [
            [1, 1, 12, 0.5, 2, 3, 20.5, 2, 3],
            [2, 2, 16, 9.5, 4, 5, -10.5, 4, 5],
        ],
    )


@pytest.fixture
def rdf_system():
    positions = np.array([
        [0.25, 0.0, 0.0],
        [9.75, 0.0, 0.0],
        [2.25, 0.0, 0.0],
        [4.25, 0.0, 0.0],
    ])

    system = SimpleNamespace(
        bonds=(np.array([[0, 1]], dtype=np.int32),)
    )

    rdf = ReactiveA2RDF(
        box=[10.0, 10.0, 10.0],
        n_a=3,
        n_atoms=4,
        bin_width=1.0,
        r_max=4.0,
        equilibration_ps=2.0,
        sample_every_checks=1,
    )

    return rdf, positions, system


def test_rdf_observation(rdf_system):
    rdf, positions, system = rdf_system

    # Initial configuration must not be sampled.
    rdf.observe(
        step=0,
        md_time_ps=0.0,
        positions=positions,
        system=system,
    )
    assert rdf.frames["all"] == 0

    # Sample before equilibration.
    rdf.observe(
        step=100,
        md_time_ps=1.0,
        positions=positions,
        system=system,
    )

    assert rdf.frames["all"] == 1
    assert rdf.frames["post_equilibration"] == 0

    exposures = rdf.pair_exposures["all"]

    assert exposures["A_A_all"] == 3
    assert exposures["A_A_inter"] == 2
    assert exposures["A_free_A_bonded"] == 2
    assert exposures["A_free_A_free"] == 0
    assert exposures["A_bonded_A_bonded_all"] == 1
    assert exposures["A_bonded_A_bonded_inter"] == 0
    assert exposures["A2COM_A_free"] == 1

    # The bonded atoms straddle the periodic boundary.
    # Their minimum-image bond length is 0.5 A.
    np.testing.assert_array_equal(
        rdf.bond_counts["all"],
        [1, 0, 0, 0],
    )

    # The intramolecular pair is excluded from A_A_inter.
    assert rdf.counts["all"]["A_A_all"][0] == 1
    assert rdf.counts["all"]["A_A_inter"][0] == 0

    # The periodic molecular center is x=0, not x=5.
    # Its distance to the free A atom is 2.25 A.
    np.testing.assert_array_equal(
        rdf.counts["all"]["A2COM_A_free"],
        [0, 0, 1, 0],
    )

    # Dissociate A2 and sample again after equilibration.
    system.bonds = (np.empty((0, 2), dtype=np.int32),)

    rdf.observe(
        step=200,
        md_time_ps=2.0,
        positions=positions,
        system=system,
    )

    assert rdf.frames["all"] == 2
    assert rdf.frames["post_equilibration"] == 1

    # Eligible-pair exposures must reflect changing populations.
    assert rdf.pair_exposures["all"]["A_A_all"] == 6
    assert rdf.pair_exposures["all"]["A_A_inter"] == 5
    assert rdf.pair_exposures["all"]["A_free_A_free"] == 3
    assert rdf.pair_exposures["all"]["A2COM_A_free"] == 1
    assert rdf.bond_exposures["all"] == 1
    assert rdf.bond_exposures["post_equilibration"] == 0


def test_rdf_output(tmp_path, rdf_system):
    rdf, positions, system = rdf_system

    rdf.observe(
        step=100,
        md_time_ps=1.0,
        positions=positions,
        system=system,
    )

    rdf_path, bond_path, population_path = rdf.write(tmp_path)

    assert rdf_path.name == "a2_rdfs.csv"
    assert bond_path.name == "a2_bond_lengths.csv"
    assert population_path.name == "a2_rdf_frames.csv"

    for path in (rdf_path, bond_path, population_path):
        assert path.is_file()
        assert path.stat().st_size > 0

    with rdf_path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))

    row = next(
        row for row in rows
        if row["window"] == "all"
        and row["pair"] == "A_A_all"
        and float(row["r_angstrom"]) == 0.5
    )

    # Three eligible A-A pairs in a volume of 1000 A^3.
    expected_ideal = 3.0 / 1000.0 * (4.0 * np.pi / 3.0)

    assert int(row["count"]) == 1
    assert int(row["eligible_pair_frames"]) == 3
    assert int(row["n_frames"]) == 1

    assert float(row["ideal_count"]) == pytest.approx(
        expected_ideal, rel=1e-7
    )
    assert float(row["g_r"]) == pytest.approx(
        1.0 / expected_ideal, rel=1e-7
    )

    with bond_path.open(newline="") as stream:
        bond_rows = [
            row for row in csv.DictReader(stream)
            if row["window"] == "all"
        ]

    densities = [
        float(row["probability_density_per_angstrom"])
        for row in bond_rows
    ]

    # Integrated probability density for this fixture is one.
    integral = np.dot(densities, np.diff(rdf.edges))
    assert integral == pytest.approx(1.0)

    with population_path.open(newline="") as stream:
        population = list(csv.DictReader(stream))

    assert len(population) == 1
    assert int(population[0]["step"]) == 100
    assert int(population[0]["n_a2"]) == 1
    assert int(population[0]["n_a_free"]) == 1
    assert int(population[0]["n_a_bonded"]) == 2
    assert int(population[0]["n_b"]) == 1
