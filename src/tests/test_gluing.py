"""The gluing read: what several views of one set of rows share, pair by pair and three at a time.

Counts are checked against the planted layouts of ``gluing_layouts``.  Levels are checked as
delivered false-alarm rates, scored by the exact binomial tail at a stated false-failure budget
(see test_complex_edge_law): the real and complex (TW2) pair edges on views that share nothing,
and the circular-shift pair null on serially dependent rows -- with the iid edge on the same rows
as the case that must fail.
"""
import numpy as np
import pytest

from conftest import binom_two_sided_p, binom_upper_p
from entroptics.experimental import Gluing, PairGlue, glue
from gluing_layouts import draw, ordered_pair, truth

N = 4096          # the planted spikes resolve in full here (B-1295); 2048 under-resolves
BUDGET = 1e-4


@pytest.mark.parametrize("name", ["nested", "cyclic", "disjoint"])
@pytest.mark.parametrize("seed", [11, 12])
def test_counts_match_the_layout(name, seed):
    g = glue(draw(name, seed, N), seed=seed)
    K, G, T = truth(name)
    assert g.K == K
    assert {p: pg.G for p, pg in g.pairs.items()} == G
    assert g.triple == {(0, 1, 2): (T, T, T)}


def test_a_complex_layout_counts_as_its_real_twin():
    g = glue(draw("nested", 11, N, complex_=True), seed=11)
    K, G, T = truth("nested")
    assert g.K == K
    assert {p: pg.G for p, pg in g.pairs.items()} == G
    assert g.triple == {(0, 1, 2): (T, T, T)}


def _pair_false_rate(frames_of, trials, **kw):
    hits = 0
    for i in range(trials):
        g = glue(frames_of(i), seed=i, **kw)
        hits += g.pairs[(0, 1)].G > 0
    return hits


@pytest.mark.parametrize("complex_", [False, True])
def test_the_pair_edge_holds_its_level(complex_):
    """Two views that share nothing: the pair count is nonzero about ``far`` of the time, on the
    TW1 edge for real views and the TW2 edge with the complex centring for complex views."""
    trials, far = 300, 0.05
    k = _pair_false_rate(lambda i: draw("disjoint", 5000 + i, 1024, complex_=complex_)[:2],
                         trials)
    assert binom_two_sided_p(k, trials, far) > BUDGET, (complex_, k, trials)


def test_the_shift_null_holds_its_level_on_ordered_rows():
    """Serially dependent rows that share nothing: the circular-shift pair null holds ``far``, and
    the iid edge on the same rows fires far above it -- the case the shift null exists for."""
    trials, far = 200, 0.05
    k = _pair_false_rate(lambda i: ordered_pair(7000 + i, 1024), trials, ordered=True)
    assert binom_two_sided_p(k, trials, far) > BUDGET, (k, trials)
    k_iid = _pair_false_rate(lambda i: ordered_pair(7000 + i, 1024), trials)
    assert binom_upper_p(k_iid, trials, far) < BUDGET, (k_iid, trials)


def test_ordered_rows_have_no_triple_read():
    g = glue(ordered_pair(1, 1024) + [draw("disjoint", 1, 1024)[2]], ordered=True)
    assert g.ordered and len(g.pairs) == 3
    with pytest.raises(ValueError, match="exchangeable"):
        g.triple


def test_two_views_read_pairs_only():
    g = glue(draw("nested", 11, N)[:2], seed=11)
    assert isinstance(g, Gluing) and isinstance(g.pairs[(0, 1)], PairGlue)
    assert g.triple == {}
    assert g.G(1, 0) == g.G(0, 1) == truth("nested")[1][(0, 1)]


def test_the_pair_read_is_symmetric():
    """Swapping two views swaps nothing in what they share."""
    X = draw("cyclic", 11, 1024)
    a, b = glue(X[:2], seed=3).pairs[(0, 1)], glue(X[1::-1], seed=3).pairs[(0, 1)]
    assert a.G == b.G and a.edge == b.edge
    np.testing.assert_allclose(a.s, b.s, rtol=1e-10)


def test_a_view_resolving_nothing_shares_nothing():
    rng = np.random.default_rng(0)
    X = draw("nested", 11, 1024)[0]
    g = glue([X, rng.standard_normal((1024, 32))])
    assert g.K[1] == 0 and g.pairs[(0, 1)].G == 0 and g.pairs[(0, 1)].edge is None


@pytest.mark.parametrize("frames, match", [
    (lambda: [np.zeros((64, 8))], "two or more"),
    (lambda: [np.zeros((64, 8)), np.zeros((63, 8))], "share their rows"),
    (lambda: [np.zeros((64, 8)), np.zeros((64, 8), complex)], "all real or all complex"),
    (lambda: [np.full((64, 8), np.nan), np.zeros((64, 8))], "non-finite"),
    (lambda: [np.zeros(64), np.zeros((64, 8))], r"\(n, D\)"),
])
def test_refusals(frames, match):
    with pytest.raises(ValueError, match=match):
        glue(frames())


def test_far_out_of_range_refuses():
    with pytest.raises(ValueError, match="far"):
        glue([np.zeros((64, 8))] * 2, far=1.0)
