"""Translate MACE edge-capacity targets to JAX-MD allocation units.

Dense extra_capacity is a per-atom width; Sparse extra_capacity is also
specified per atom, but JAX-MD multiplies it by the number of atoms.
"""


def is_sparse(nlist):
    return getattr(getattr(nlist, 'format', None), 'name', None) == 'Sparse'


def allocation_increment(nlist, positions, slots):
    """Convert a required number of additional slots to allocator units."""
    scale = int(positions.shape[0]) if is_sparse(nlist) else 1
    if scale < 1:
        raise ValueError('Cannot grow a neighbor list for an empty system')
    return max(1, (int(slots) + scale - 1) // scale)


def recovery_target(nlist, positions):
    """Return (extra_capacity, minimum actual slot count) for replay."""
    width = int(nlist.idx.shape[-1])
    growth = max(8, (width + 9) // 10)
    target = width + growth
    if is_sparse(nlist):
        n = int(positions.shape[0])
        # All directed non-self edges are the physical upper bound.
        target = min(target, n * (n - 1))
    return allocation_increment(nlist, positions, target - width), target


def allocation_shortfall(nlist, positions, target, overflow):
    width = int(nlist.idx.shape[-1])
    # On sparse lists an overflow can also be due to cell capacity. Increase
    # by at least one allocator unit even if the edge target is already met.
    minimum = 1 if is_sparse(nlist) else (8 if overflow else 1)
    return max(minimum, allocation_increment(nlist, positions, target - width))
