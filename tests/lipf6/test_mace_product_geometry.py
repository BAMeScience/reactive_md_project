"""Geometry-only contracts: no MACE model or MD integrator required."""
from types import SimpleNamespace
import jax.numpy as jnp
import numpy as np
import pytest
from reactive_md.reactions import mace_lipf6_geometry as geo
from reactive_md.reactions.lipf6 import ReactionCandidate


@pytest.fixture
def setup():
    R = jnp.array([[0.,0.,0.], [1.6,0.,0.], [-1.6,0.,0.],
                   [0.,1.6,0.], [0.,-1.6,0.], [0.,0.,-1.6],
                   [0.,0.,1.6], [0.,0.,3.5]])
    reaction = SimpleNamespace(pf6_atoms=np.arange(7)[None,:],
                               phosphorus_index=lambda c: 0)
    candidate = ReactionCandidate(0,7,6,1.9,1.6)
    return R, reaction, candidate


@pytest.mark.parametrize('periodic', [False, True])
def test_construct_product_with_li_motion(setup, periodic):
    R, reaction, cand = setup
    if periodic:
        R = (R + 18.5) % 20.
        disp = lambda a,b: (a-b+10.) % 20. - 10.
        shift = lambda a,d: (a+d) % 20.
    else:
        disp = lambda a,b: a-b
        shift = lambda a,d: a+d
    old = np.array(R)
    trial = geo.prepare_product(R, reaction, cand, disp_fn=disp, shift_fn=shift)
    assert trial is not None
    assert trial.dtype == R.dtype
    np.testing.assert_array_equal(R, old)
    np.testing.assert_array_equal(trial[:6], R[:6])
    pf, lif, other = geo.distances(trial, reaction, cand, disp)
    assert pf == pytest.approx(3., abs=3e-6)
    assert lif == pytest.approx(1.8, abs=3e-6)
    assert geo.in_basin(trial, reaction, cand, disp, product=True)
    assert not geo.in_basin(R, reaction, cand, disp, product=True)


def test_no_product_when_probe_clashes(setup):
    R, reaction, cand = setup
    R = jnp.concatenate([R, jnp.array([[0.,0.,3.05]])])
    trial = geo.prepare_product(R, reaction, cand,
                                disp_fn=lambda a,b:a-b, shift_fn=lambda a,d:a+d)
    assert trial is None


def test_product_requires_remaining_pf5_bonds(setup):
    R, reaction, cand = setup
    disp = lambda a,b:a-b
    trial = geo.prepare_product(R, reaction, cand, disp_fn=disp, shift_fn=lambda a,d:a+d)
    assert not geo.in_basin(trial.at[1].set(jnp.array([3.,0.,0.])),
                           reaction, cand, disp, product=True)
    assert not geo.in_basin(trial.at[7].set(jnp.array([0.,0.,8.])),
                           reaction, cand, disp, product=True)
    assert not geo.in_basin(trial.at[6,0].set(jnp.nan), reaction, cand, disp, product=True)
    assert geo.prepare_product(trial, reaction, cand, disp_fn=disp,
                               shift_fn=lambda a,d:a+d) is None


def test_reverse_probe_requires_product_and_restores_bond(setup):
    R, reaction, cand = setup
    disp = lambda a,b:a-b
    shift = lambda a,d:a+d
    trial = geo.prepare_product(R, reaction, cand, disp_fn=disp, shift_fn=shift)
    reverse = ReactionCandidate(0,7,6,1.8,3.,'reverse')
    reaction.prepare_reverse_probe = lambda positions, *a, **k: positions.at[6].set(R[6])
    restored = geo.prepare_product(trial, reaction, reverse, disp_fn=disp, shift_fn=shift)
    assert restored is not None
    assert geo.in_basin(restored, reaction, reverse, disp, product=False)
    assert geo.prepare_product(R, reaction, reverse, disp_fn=disp, shift_fn=shift) is None


def test_forward_can_keep_lithium_fixed(setup):
    R, reaction, cand = setup
    R = R.at[7,2].set(5.)
    disp = lambda a,b:a-b
    trial = geo.prepare_product(R, reaction, cand, disp_fn=disp, shift_fn=lambda a,d:a+d)
    assert trial is not None
    np.testing.assert_allclose(trial[7], R[7], atol=1e-6)
    assert geo.in_basin(trial, reaction, cand, disp, product=True)


def test_probe_rejects_excessive_displacement(setup):
    R, reaction, cand = setup
    R = R.at[7,2].set(10.)
    assert geo.prepare_product(R, reaction, cand, disp_fn=lambda a,b:a-b,
                               shift_fn=lambda a,d:a+d) is None


def test_common_lj_targets_and_geometry(setup):
    from reactive_md.reactions.templates_pf5 import make_pf5_template, make_lif_template
    R, reaction, cand = setup
    reaction.pf5, reaction.lif = make_pf5_template(), make_lif_template()
    pf, lif = geo.lj_targets(reaction)
    assert pf == pytest.approx(2**(1/6) * (3.740 + 2.73295)/2)
    assert lif == pytest.approx(1.80029804488)
    disp = lambda a,b: a-b
    trial = geo.prepare_product(R, reaction, cand, disp_fn=disp,
                                shift_fn=lambda a,d:a+d, targets=(pf,lif))
    assert trial is not None
    assert geo.distances(trial,reaction,cand,disp)[:2] == pytest.approx((pf,lif), abs=3e-6)
    np.testing.assert_array_equal(trial[:6], R[:6])
