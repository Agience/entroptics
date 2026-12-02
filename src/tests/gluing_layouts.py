"""Fixed test data for the gluing read: three views of one set of rows, in known layouts.

Each layout gives, per view, the set of latent factors it sees.  View ``v`` is
``X_v = (Z[:, S_v] diag(a)) M_v + eps``: ``a = sqrt(U(1, 4))``, ``M_v`` unit-norm random feature
directions, unit noise.  What two views share is the intersection of their sets; what all three
share is the intersection of all three.

    nested    [0, 10)  [4, 16)  [6, 20)                       pairs 6, 4, 10; triple 4
    cyclic    {0-3, 3-6, 9-12} {3-6, 6-9, 12-15} {6-9, 0-3, 15-18}   pairs 3, 3, 3; triple 0
    disjoint  [0, 6)   [6, 12)  [12, 18)                      pairs 0, 0, 0; triple 0

The cyclic layout is the one a pair read cannot settle: every pair shares 3 modes, and no mode is
in all three.  ``ordered_pair`` draws two views whose rows carry serial dependence and share
nothing, the case the circular-shift null is for.
"""
import itertools

import numpy as np

DIMS = (64, 96, 128)


def _blocks(*ranges):
    return sorted({i for a, b in ranges for i in range(a, b)})


LAYOUTS = {
    "nested": [_blocks((0, 10)), _blocks((4, 16)), _blocks((6, 20))],
    "cyclic": [_blocks((0, 3), (3, 6), (9, 12)), _blocks((3, 6), (6, 9), (12, 15)),
               _blocks((6, 9), (0, 3), (15, 18))],
    "disjoint": [_blocks((0, 6)), _blocks((6, 12)), _blocks((12, 18))],
}


def _normal(rng, shape, complex_):
    z = rng.standard_normal(shape)
    return (z + 1j * rng.standard_normal(shape)) / np.sqrt(2.0) if complex_ else z


def truth(name):
    """``K`` per view, ``G`` per pair ``(v, w)``, and the triple count."""
    S = [set(s) for s in LAYOUTS[name]]
    return (tuple(len(s) for s in S),
            {(v, w): len(S[v] & S[w]) for v, w in itertools.combinations(range(3), 2)},
            len(S[0] & S[1] & S[2]))


def draw(name, seed, n, *, complex_=False):
    """The three ``(n, D_v)`` views of layout ``name``."""
    sets = LAYOUTS[name]
    rng = np.random.default_rng(seed)
    Z = _normal(rng, (n, max(max(s) for s in sets) + 1), complex_)
    out = []
    for S, D in zip(sets, DIMS):
        a = np.sqrt(rng.uniform(1.0, 4.0, size=len(S)))
        M = _normal(rng, (len(S), D), complex_)
        M /= np.linalg.norm(M, axis=1, keepdims=True)
        out.append((Z[:, S] * a) @ M + _normal(rng, (n, D), complex_))
    return out


def ordered_pair(seed, n, *, k=4, phi=0.95):
    """Two views of ``k`` independent AR(1) factors each (coefficient ``phi``, unit variance) on
    white noise; the views share nothing, and their rows are serially dependent."""
    rng = np.random.default_rng(seed)
    out = []
    for D in DIMS[:2]:
        e = rng.standard_normal((n, k)) * np.sqrt(1 - phi ** 2)
        L = np.empty((n, k))
        L[0] = rng.standard_normal(k)
        for t in range(1, n):
            L[t] = phi * L[t - 1] + e[t]
        a = np.sqrt(rng.uniform(1.0, 4.0, size=k))
        M = rng.standard_normal((k, D))
        M /= np.linalg.norm(M, axis=1, keepdims=True)
        out.append((L * a) @ M + rng.standard_normal((n, D)))
    return out
