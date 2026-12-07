"""Explicit Cartesian LiPF6 proposals for topology-independent MACE-MC/MD.

These are heuristic basin definitions, not fitted MACE equilibrium distances.
All distances are in Angstrom; displacement/shift implement the simulation PBC.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

# Included in the application checkpoint identity via PROPOSAL_ID.
PROPOSAL_ID = ('lipf6-mace-geometry-v1', 3.0, 1.8, 2.5, 2.2, 1.2, 3.0)
_, PF_TARGET, LIF_TARGET, BREAK, INTACT, MIN_CONTACT, MAX_MOVE = PROPOSAL_ID


def distances(R, reaction, candidate, disp_fn):
    p = reaction.phosphorus_index(candidate)
    f, li = candidate.leave_F, candidate.li_idx
    remaining = [int(i) for i in reaction.pf6_atoms[candidate.k_pf6, 1:] if i != f]
    other = jax.vmap(lambda i: disp_fn(R[i], R[p]))(jnp.asarray(remaining))
    return (float(jnp.linalg.norm(disp_fn(R[f], R[p]))),
            float(jnp.linalg.norm(disp_fn(R[f], R[li]))),
            np.asarray(jnp.linalg.norm(other, axis=1)))


def in_basin(R, reaction, candidate, disp_fn, *, product):
    pf, lif, other = distances(R, reaction, candidate, disp_fn)
    if not np.all(np.isfinite([pf, lif])) or not np.all(np.isfinite(other)):
        return False
    if not np.all((other >= MIN_CONTACT) & (other <= INTACT)):
        return False
    if product:
        return pf > BREAK and MIN_CONTACT <= lif < BREAK
    return MIN_CONTACT <= pf <= INTACT


def _safe_move(R, proposed, moved, disp_fn):
    """Reject nonfinite, excessive moves or new short contacts involving moved atoms."""
    for i in moved:
        delta = float(jnp.linalg.norm(disp_fn(proposed[i], R[i])))
        if not np.isfinite(delta) or delta > MAX_MOVE:
            return False
        d = jax.vmap(lambda r: disp_fn(r, proposed[i]))(proposed)
        norms = np.asarray(jnp.linalg.norm(d, axis=1))
        norms = np.delete(norms, i)
        if not np.all(np.isfinite(norms)) or np.any(norms < MIN_CONTACT):
            return False
    return True


COMMON_LJ_ID = 'lipf6-common-lj-v1'


def lj_targets(reaction):
    """Product-side P-F LJ minimum and isolated LiF LJ+Coulomb minimum.

    Lorentz-Berthelot mixing, real units; the latter is a proposal heuristic,
    not a condensed-phase equilibrium distance or a MACE model parameter.
    """
    p_sigma = float(reaction.pf5.pair['P'][1])
    f, li = reaction.lif.nb['F'], reaction.lif.nb['Li']
    sigma = (float(f['sigma']) + float(li['sigma'])) / 2
    epsilon = np.sqrt(float(f['eps']) * float(li['eps']))
    attraction = -332.06371 * float(f['q']) * float(li['q'])
    pf = 2**(1/6) * (p_sigma + float(f['sigma'])) / 2
    if not np.all(np.isfinite([pf, sigma, epsilon, attraction])) or min(pf, sigma, epsilon, attraction) <= 0:
        raise ValueError('Invalid product parameters for common LJ proposal')
    # r*dV/dr = 24 eps [(sigma/r)^6 - 2 (sigma/r)^12] + C/r.
    lo, hi = sigma / 1024, 2**(1/6) * sigma
    for _ in range(80):
        r = (lo + hi) / 2
        x = (sigma / r)**6
        if 24 * epsilon * (x - 2*x*x) + attraction / r > 0:
            hi = r
        else:
            lo = r
    return pf, (lo + hi) / 2


def prepare_product(R, reaction, candidate, *, disp_fn, shift_fn,
                    targets=(PF_TARGET, LIF_TARGET)):
    """Return a distinct valid trial or None; never silently retain the reactant.

    Forward: try P->Li, then original P->F direction. Place F beyond the
    P-F bond and Li on the same ray, keeping Li fixed when feasible on the
    first ray. Reverse: restore the original P-F radius. Only selected F/Li
    move, and all newly moved atoms are screened for clashes.
    """
    R = jnp.asarray(R)
    p = reaction.phosphorus_index(candidate)
    f, li = candidate.leave_F, candidate.li_idx
    reverse = candidate.direction == 'reverse'
    if not in_basin(R, reaction, candidate, disp_fn, product=reverse):
        return None
    if reverse:
        trial = reaction.prepare_reverse_probe(R, candidate, disp_fn=disp_fn, shift_fn=shift_fn)
        if (_safe_move(R, trial, (f,), disp_fn)
                and in_basin(trial, reaction, candidate, disp_fn, product=False)):
            return trial
        return None
    pf_target, lif_target = targets
    for anchor in (li, f):
        direction = disp_fn(R[anchor], R[p])
        length = float(jnp.linalg.norm(direction))
        if not np.isfinite(length) or length < 1e-8:
            continue
        direction = direction / length
        radius = max(pf_target, length - lif_target) if anchor == li else pf_target
        trial = R.at[f].set(shift_fn(R[p], radius * direction))
        trial = trial.at[li].set(shift_fn(R[p], (radius + lif_target) * direction))
        if (_safe_move(R, trial, (f, li), disp_fn)
                and in_basin(trial, reaction, candidate, disp_fn, product=True)):
            return trial
    return None
