"""experimental.py -- reads that are not yet part of the stable surface.

EXPERIMENTAL.  Names, signatures and returned numbers here may change in any release, and nothing
is re-exported at the top level: import it as ``from entroptics.experimental import operator_read``.

The operator read
-----------------
A record is an operator plus an exact residual.  The operator is the record's modes -- poles
``mu_k`` and powers ``P_k`` -- and the residual is what they do not account for, so the round trip
is lossless by construction.  The Fourier view is a function of the operator
(:meth:`dynamics.ModePowers.spectrum`): no bins, no leakage, and each line's width is its decay.
Any FFT belongs after the read, on the residual.

Inputs: the record and ``far``.  Nothing else.

  order K   At every zoom level (block means at ``b = 1, 2, 4, ...``) and every dyadic window depth
            ``m``, the record is cut into non-overlapping windows of ``2m`` samples, and the
            canonical correlations of each window's past ``m`` values against its next ``m`` are
            counted above the Tracy-Widom edge of the Jacobi ensemble (Johnstone 2008), exact under
            the i.i.d. null because the windows do not overlap.  The depths at one level are paid
            for together (``far_D = 1 - (1 - far)^(1/D)``); a level is read only if the one before
            it counted, so the zoom costs nothing more.  ``K`` is the largest count.
  depth d   The window span ``m b`` at the coarsest level the count still holds: the objects' own
            coherence.  It is capped so every lag used lies in the first half of the record, where
            each lag is averaged over at least as many pairs as it spans, and it is at least
            ``K + 1``, so the pencil has room for ``K`` modes.
  modes     The matrix pencil on the lags ``gamma(1 .. 2d)`` -- lags >= 1 only, because white noise
            lives at lag 0 -- truncated to ``K``; the powers are the magnitudes of the Vandermonde
            fit of the modes to the lags.

Measured against the FFT, the benchmark ``research/benchmarks/operator_vs_fft.py`` holds the cases.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np

from . import environment as _env
from .dynamics import ModePowers
from .null_providers import _rank_of, tw1_quantile, tw_quantile

__all__ = ["operator_read", "OperatorRead", "glue", "Gluing", "PairGlue"]


def _round_off_rank(s: np.ndarray, shape) -> int:
    # the round-off rank of an SVD: numpy.linalg.matrix_rank's default tolerance
    return int((s > s.max(initial=0.0) * max(shape) * np.finfo(float).eps).sum())


def _span(X: np.ndarray) -> np.ndarray:
    """An orthonormal basis of X's column space, at its round-off rank."""
    if not X.size:
        return X
    U, s, _ = np.linalg.svd(X, full_matrices=False)
    return U[:, :_round_off_rank(s, X.shape)]


def _halve(X: np.ndarray) -> np.ndarray:
    """One zoom level coarser: the means of consecutive pairs."""
    h = X.shape[0] // 2
    return (X[0:2 * h:2] + X[1:2 * h:2]) / 2.0


def _deepest(T: int, F: int):
    """The deepest window ``m`` a level supports: ``N - F - m >= m + 1`` error degrees of freedom,
    with ``N = F floor(T / 2m)`` windows.  None if not even ``m = 1`` fits."""
    best = None
    for m in range(1, T // 2 + 1):
        if F * (T // (2 * m)) - F - m >= m + 1:
            best = m
    return best


def _edge(p: int, me: int, nh: int, q: float, *, complex_: bool = False) -> float:
    """Johnstone (2008): the largest root of ``(A + B)^-1 B``, ``A ~ W_p(me)``, ``B ~ W_p(nh)``, has
    logit ``~ mu + sigma TW1``; this is its ``q`` quantile on the root's own scale.

    ``complex_`` takes the complex Wishart's own adjustment, as ``null_providers.johnstone`` does
    for the screen edge (Chiani 2014 eq. 33-34: offsets ``-1/2`` real, ``0`` complex), and ``q``
    is then a TW2 quantile.  Its delivered level is measured in ``tests/test_gluing.py``."""
    a = 0.0 if complex_ else 0.5
    s = me + nh - 2 * a
    g = 2 * np.arcsin(np.sqrt((min(p, nh) - a) / s))
    ph = 2 * np.arcsin(np.sqrt((max(p, nh) - a) / s))
    mu = 2 * np.log(np.tan((ph + g) / 2))
    sig = (16.0 / s ** 2 / (np.sin(ph + g) ** 2 * np.sin(ph) * np.sin(g))) ** (1 / 3)
    return float(1 / (1 + np.exp(-(mu + sig * q))))


def _count(Y: np.ndarray, m: int, q: float) -> int:
    """How many canonical correlations of each window's past ``m`` against its next ``m`` stand
    above the edge.  A window with a missing sample is left out; each channel's windows are centred
    on their own mean (one degree of freedom per channel)."""
    T, F = Y.shape
    G = T // (2 * m)
    Wn = Y[:G * 2 * m].reshape(G, 2 * m, F).transpose(2, 0, 1)            # (F, G, 2m)
    ok = np.all(np.isfinite(Wn), axis=2)
    past, fut = [], []
    for f in range(F):
        w = Wn[f][ok[f]]
        if w.shape[0]:
            w = w - w.mean(axis=0)
            past.append(w[:, :m])
            fut.append(w[:, m:])
    if not past:
        return 0
    Xp, Xf = np.concatenate(past), np.concatenate(fut)
    me = Xp.shape[0] - len(past) - m
    if me < m + 1:
        return 0
    Up, Uf = _span(Xp), _span(Xf)
    if not (Up.shape[1] and Uf.shape[1]):
        return 0
    rho2 = np.linalg.svd(Up.T @ Uf, compute_uv=False) ** 2
    return int(np.sum(rho2 > _edge(m, me, m, q)))


def _levels(X: np.ndarray, far: float) -> tuple:
    """Per zoom level ``b``: ``(b, m, K)``, the largest count over the dyadic depths and its depth,
    for every level from the finest until one counts nothing."""
    Y, b, out = X, 1, []
    while True:
        m_max = _deepest(Y.shape[0], Y.shape[1])
        if m_max is None or m_max < 2:
            break
        depths = [2 ** i for i in range(1, int(np.log2(m_max)) + 1)]
        q = tw1_quantile(1 - (1 - far) ** (1.0 / len(depths)))
        ks = [_count(Y, m, q) for m in depths]
        K = max(ks)
        if K == 0:
            break
        out.append((b, depths[int(np.argmax(ks))], K))
        Y, b = _halve(Y), b * 2
    return tuple(out)


def _lags(X: np.ndarray, n: int) -> np.ndarray:
    """``gamma(1 .. n)``, pooled over channels, each the mean over the pairs both measured."""
    out = np.empty(n)
    for k in range(1, n + 1):
        p = X[k:] * X[:-k]
        ok = np.isfinite(p)
        out[k - 1] = float(np.sum(np.where(ok, p, 0.0))) / max(int(ok.sum()), 1)
    return out


def _signals(mu: np.ndarray, T: int) -> np.ndarray:
    """The record-length signals the modes span: a constant, then ``Re mu^t`` for each pole with
    ``Im mu >= 0`` and ``Im mu^t`` for each with ``Im mu > 0``.

    The poles are read from the lags of a stationary record, and a stationary autocovariance admits
    no growing mode: a pole the pencil places outside the unit circle is estimation error, so its
    signal is taken at the nearest admissible pole, on the circle (a persistent line)."""
    t = np.arange(T)
    cols = [np.ones(T)]
    for u in mu[np.imag(mu) >= 0]:
        r = abs(u)
        if r == 0.0:
            cols.append((t == 0).astype(float))
            continue
        env = np.exp(t * min(np.log(r), 0.0))
        ph = np.angle(u) * t
        cols.append(env * np.cos(ph))
        if np.imag(u) > 0:
            cols.append(env * np.sin(ph))
    return np.stack(cols, axis=1)


@dataclass(frozen=True)
class OperatorRead:
    """The operator read of a record (EXPERIMENTAL).  ``modes`` holds every pole -- both members
    of a conjugate pair -- largest power first, so ``modes.spectrum(f)`` is the Fourier view and
    ``C(tau) ~ Re sum_k P_k mu_k^tau`` the decay the lags carry."""
    modes:  ModePowers
    K:      int                      # the order counted above the edge
    depth:  int                      # d: the lag window the pencil read
    levels: tuple = field(default=())  # (block, depth, count) at each zoom level that counted

    @property
    def frequency(self) -> np.ndarray:
        """Each mode's frequency, cycles per step (``beta / 2 pi``), in ``modes`` order."""
        return np.asarray(self.modes.beta) / (2 * np.pi)

    def spectrum(self, f) -> np.ndarray:
        """The Fourier view at frequencies ``f``: :meth:`dynamics.ModePowers.spectrum`."""
        return self.modes.spectrum(f)

    def split(self, W, mask=None):
        """``(resolved, residual)`` of a record ``W`` ``(T,)`` or ``(T, F)``: each channel projected
        orthogonally, over its measured samples, onto a constant and the modes' own signals, and
        what that leaves.  ``resolved + residual == W`` wherever ``W`` was measured; both are NaN
        where it was not."""
        W = np.asarray(_env.to_numpy(W), float)
        one = W.ndim == 1
        X = W[:, None] if one else W
        if mask is not None:
            X = np.where(np.asarray(_env.to_numpy(mask), bool).reshape(X.shape), np.nan, X)
        S = _signals(np.asarray(self.modes.mu, complex), X.shape[0])
        resolved = np.full(X.shape, np.nan)
        for f in range(X.shape[1]):
            o = np.isfinite(X[:, f])
            if o.any():
                c = np.linalg.lstsq(S[o], X[o, f], rcond=None)[0]
                resolved[o, f] = S[o] @ c
        residual = X - resolved
        return (resolved[:, 0], residual[:, 0]) if one else (resolved, residual)


def operator_read(W, *, far: float = 0.05) -> OperatorRead:
    """The operator read (EXPERIMENTAL): the record's modes, their order ``K`` counted against the
    Tracy-Widom edge at level ``far``, and the lag depth ``d`` its own coherence sets.  See the
    module notes for the read and :class:`OperatorRead` for what it returns.

    ``W``: a real record ``(T,)`` or ``(T, F)``, channels as independent views of one process; a
    missing sample is NaN (it leaves its window out of the count and its pairs out of the lags).
    A record in which nothing counts returns ``K = 0`` and no modes."""
    far = float(far)
    if not 0.0 < far < 1.0:
        raise ValueError(f"far must be in (0, 1); got {far!r}")
    A = np.asarray(_env.to_numpy(W))
    if np.iscomplexobj(A):
        raise ValueError("operator_read reads real records; split a complex one into its parts")
    A = A.astype(float)
    if A.ndim == 1:
        A = A[:, None]
    if A.ndim != 2:
        raise ValueError(f"W must be (T,) or (T, F); got shape {A.shape}")
    live = np.isfinite(A).any(axis=0)
    X = A[:, live]
    X = X - np.nanmean(X, axis=0) if X.shape[1] else X
    T = int(X.shape[0])
    empty = ModePowers(np.zeros(0, complex), np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0))
    lv = _levels(X, far) if X.shape[1] else ()
    if not lv:
        return OperatorRead(modes=empty, K=0, depth=0, levels=())
    K = max(k for _, _, k in lv)
    b, m, _ = max(lv)                                     # the coarsest level that still counted
    d = max(K + 1, min(m * b, (T - 2) // 4))
    g = _lags(X, 2 * d + 1)
    idx = np.arange(d)[:, None] + np.arange(d)[None, :]
    U, s, Vh = np.linalg.svd(g[idx])
    Kp = min(K, int(np.sum(s > 0)))
    mu = np.linalg.eigvals((U[:, :Kp].T @ g[idx + 1] @ Vh[:Kp].T) / s[None, :Kp])
    V = mu[None, :] ** np.arange(1, 2 * d + 2)[:, None]
    c = np.linalg.lstsq(V, g.astype(complex), rcond=None)[0]
    P = np.abs(c)
    o = np.argsort(-P, kind="stable")
    mu, P = mu[o], P[o]
    tot = float(P.sum())
    with np.errstate(divide="ignore"):
        alpha = -np.log(np.abs(mu))
    modes = ModePowers(mu=mu, alpha=alpha, beta=np.angle(mu), power=P,
                       share=P / tot if tot > 0 else P * 0.0)
    return OperatorRead(modes=modes, K=int(K), depth=int(d), levels=lv)


# ── gluing: what several views of one set of rows share ─────────────────────────────────────────

_DRAWS = 199      # surrogate draws per sampled null; the exact Monte Carlo rank needs >= 1/far - 1


@dataclass(frozen=True)
class PairGlue:
    """What two views share (EXPERIMENTAL): ``G`` canonical correlations of their resolved bases
    stand above ``edge`` (a threshold on ``s**2``; ``None`` when either view resolves nothing)."""
    G:    int
    s:    np.ndarray                 # every canonical correlation, descending
    edge: float | None


@dataclass(frozen=True)
class Gluing:
    """The gluing read of several views of the same rows (EXPERIMENTAL).

    ``K[v]`` is view ``v``'s resolved count, ``pairs[(v, w)]`` (``v < w``) what two views share.
    ``triple[(a, b, c)]`` holds, for each third view ``u`` in ``(a, b, c)`` order, how many of the
    modes the other two share are also in ``u``.  Rows on an ordered axis have no triple read:
    its null assumes exchangeable rows, so ``triple`` raises there."""
    K:       tuple
    pairs:   dict
    ordered: bool
    _triple: dict | None = field(default=None, repr=False)

    def G(self, v: int, w: int) -> int:
        """The shared count of views ``v`` and ``w``, in either order."""
        return self.pairs[(min(v, w), max(v, w))].G

    @property
    def triple(self) -> dict:
        if self.ordered:
            raise ValueError("the triple read's null is a parametric surrogate with exchangeable "
                             "rows; rows on an ordered axis have no triple read")
        return self._triple


def _resolve(X: np.ndarray, far: float, null, seed: int):
    """``K``, the resolved basis ``Q`` (``(n, K)``, orthonormal), and the view's measured spiked
    structure: noise level, debiased spike strengths ``theta``, feature directions ``V``, and the
    squared overlap ``c`` of each sample score with its population score."""
    from .batch import resolved_batch
    r = resolved_batch(X[None], fold=False, far=far, null=null, seed=seed, device="cpu")
    K = int(np.asarray(r.K_signal)[0])
    Xc = X - X.mean(0)
    U, S, Vh = np.linalg.svd(Xc, full_matrices=False)
    n1, D = Xc.shape[0] - 1, Xc.shape[1]
    if K >= min(n1, D):
        raise ValueError(f"a view resolves {K} modes of its {D} features on {n1 + 1} rows; the "
                         f"noise level needs a remainder")
    sigma2 = float(np.sum(S[K:] ** 2) / ((n1 - K) * (D - K)))
    gam = D / n1
    lam = S[:K] ** 2 / (n1 * sigma2)
    disc = np.maximum((lam - 1 - gam) ** 2 - 4 * gam, 0.0)
    theta = np.maximum(((lam - 1 - gam) + np.sqrt(disc)) / 2, np.sqrt(gam))
    c = np.clip((1 - gam / theta ** 2) / (1 + 1 / theta), 0.0, 1.0)
    return K, U[:, :K], dict(sigma=np.sqrt(sigma2), theta=theta, V=Vh[:K], c=c, D=D)


def _basis(X: np.ndarray, K: int) -> np.ndarray:
    """The ``K`` leading left singular vectors of the centred ``X``, from its feature Gram."""
    Xc = X - X.mean(0)
    w, V = np.linalg.eigh(Xc.conj().T @ Xc)
    V = V[:, ::-1][:, :K]
    return Xc @ V / np.sqrt(w[::-1][:K])


def _cca(Qa: np.ndarray, Qb: np.ndarray):
    """Canonical correlations of two orthonormal bases, with each side's canonical directions in
    its own coordinates."""
    Ua, s, Vh = np.linalg.svd(Qa.conj().T @ Qb, full_matrices=False)
    return np.clip(s, 0.0, 1.0), Ua, Vh.conj().T


def _glue_pairs(reads, n, far, cx, rng=None, ordered=False, G=None):
    """Per pair ``v < w``: ``(PairGlue, A_v, A_w)`` -- each side's glued directions in its own
    coordinates.  ``G`` fixes the counts (a surrogate keeps the measured structure)."""
    q = tw_quantile(far, complex_=cx)
    out = {}
    for v, w in itertools.combinations(range(len(reads)), 2):
        (Kv, Qv), (Kw, Qw) = reads[v], reads[w]
        s, Av, Aw = _cca(Qv, Qw)
        if Kv == 0 or Kw == 0:
            e = None
        elif ordered:
            # the shift null: w's rows rolled against v's keep both sides' serial structure
            e = _rank_of([_cca(Qv, np.roll(Qw, int(k), axis=0))[0][0] ** 2
                             for k in rng.integers(1, n, size=_DRAWS)], far)
        else:
            p, h = min(Kv, Kw), max(Kv, Kw)
            if n - 1 - h < p + 1:
                raise ValueError(f"views {v} and {w} resolve {Kv} and {Kw} modes on {n} rows; the "
                                 f"Jacobi edge needs n - 1 - max(K) > min(K)")
            e = _edge(p, n - 1 - h, h, q, complex_=cx)
        g = (0 if e is None else int(np.sum(s ** 2 > e))) if G is None else G[(v, w)]
        out[(v, w)] = (PairGlue(G=g, s=s, edge=e), Av[:, :g], Aw[:, :g])
    return out


def _dirs(glue, v, w):
    """View ``v``'s glued directions toward ``w``, its count and the shared correlations."""
    pg, Aa, Ab = glue[(min(v, w), max(v, w))]
    return (Aa if v < w else Ab), pg.G, pg.s[:pg.G]


def _triple_s(reads, glue):
    """Per third view ``u``: squared canonical correlations of the other two's glued variates
    (the second view's side) against ``u``'s resolved basis."""
    out = []
    for u in range(3):
        v, w = [i for i in range(3) if i != u]
        A, g, _ = _dirs(glue, w, v)
        out.append(np.zeros(0) if g == 0 or reads[u][0] == 0
                   else _cca(reads[w][1] @ A, reads[u][1])[0] ** 2)
    return out


def _forced(K, glue) -> int:
    """The triple overlap the pair counts force: ``G_vw + G_vu`` beyond ``K_v`` cannot be pair-only."""
    best = 0
    for v in range(3):
        w, u = [i for i in range(3) if i != v]
        best = max(best, _dirs(glue, v, w)[1] + _dirs(glue, v, u)[1] - K[v])
    return best


def _normal(rng, shape, cx):
    z = rng.standard_normal(shape)
    return (z + 1j * rng.standard_normal(shape)) / np.sqrt(2.0) if cx else z


def _surrogate(fits, glue, m, n, rng, cx):
    """Feature-level views with each view's measured spiked structure and the measured pair
    structure, with exactly ``m`` triple modes; returns the surrogate ``(K, Q)`` reads.

    View ``v``'s latent axes, in its ``Q`` coordinates, are its glued directions with each partner
    (the first ``m`` shared by all three) and the orthogonal rest.  A shared axis carries one
    factor seen by both views at latent correlation ``r = s / sqrt(c_v c_w)``: the measured
    canonical correlation corrected by each side's score overlap along that axis.  The data are
    ``X_v = L_v R_v^T diag(sigma sqrt(theta)) V_v + sigma eps_v``, so each view's own noise enters
    its scores through its feature directions as it does in the real data."""
    K = [f["V"].shape[0] for f in fits]
    R, cdir, slot = [], [], {}
    for v in range(3):
        w, u = [j for j in range(3) if j != v]
        (Aw, gw, _), (Au, gu, _) = _dirs(glue, v, w), _dirs(glue, v, u)
        D = np.column_stack([Aw[:, :m], Aw[:, m:], Au[:, m:]])
        if D.shape[1] > K[v]:
            raise ValueError(f"a surrogate with {m} triple modes does not fit K={K}")
        Qr, Rr = np.linalg.qr(np.column_stack([D, np.eye(K[v])]))
        d = np.diag(Rr)[:K[v]]
        ad = np.abs(d)
        Rv = Qr[:, :K[v]] * np.where(ad == 0, 1.0, d / np.where(ad == 0, 1.0, ad))
        R.append(Rv)
        cdir.append((np.abs(Rv) ** 2).T @ fits[v]["c"])
        for i in range(gw):
            slot[(v, w, i)] = i
        for i in range(gu):
            slot[(v, u, i)] = i if i < m else gw + (i - m)

    def rcorr(v, w, i):
        s = _dirs(glue, v, w)[2][i]
        den = cdir[v][slot[(v, w, i)]] * cdir[w][slot[(w, v, i)]]
        return 1.0 if den <= 0 else min(s / np.sqrt(den), 1.0)

    L = [_normal(rng, (n, K[v]), cx) for v in range(3)]
    for i in range(m):
        f = _normal(rng, n, cx)
        r = {frozenset(p): rcorr(*p, i) for p in itertools.combinations(range(3), 2)}
        for v in range(3):
            w, u = [j for j in range(3) if j != v]
            a = min(np.sqrt(r[frozenset((v, w))] * r[frozenset((v, u))]
                            / max(r[frozenset((w, u))], 1e-12)), 1.0)
            L[v][:, i] = a * f + np.sqrt(1 - a * a) * L[v][:, i]
    for v, w in itertools.combinations(range(3), 2):
        for i in range(m, _dirs(glue, v, w)[1]):
            f, r = _normal(rng, n, cx), rcorr(v, w, i)
            for x, y in ((v, w), (w, v)):
                j = slot[(x, y, i)]
                L[x][:, j] = np.sqrt(r) * f + np.sqrt(1 - r) * L[x][:, j]
    reads = []
    for v in range(3):
        fv = fits[v]
        X = ((L[v] @ R[v].T) * (fv["sigma"] * np.sqrt(fv["theta"]))) @ fv["V"]
        X = X + fv["sigma"] * _normal(rng, (n, fv["D"]), cx)
        reads.append((K[v], _basis(X, K[v])))
    return reads


def _triple(reads, fits, glue, n, far, rng, cx) -> tuple:
    """Per third view, the triple count by the parametric null: from the forced overlap ``m``,
    the ``(m+1)``-th ``s**2`` of the real read is tested against the exact Monte Carlo floor of
    the same statistic over surrogates with ``m`` triple modes; ``m`` grows while it clears."""
    K = [k for k, _ in reads]
    G = {p: pg.G for p, (pg, _, _) in glue.items()}
    real = _triple_s(reads, glue)
    m0, cap, cache = _forced(K, glue), min(G.values()), {}

    def null(m):
        if m not in cache:
            cache[m] = [_triple_s(sr, _glue_pairs(sr, n, far, cx, G=G))
                        for sr in (_surrogate(fits, glue, m, n, rng, cx) for _ in range(_DRAWS))]
        return cache[m]

    out = []
    for u in range(3):
        m = m0
        while m < min(cap, len(real[u])) and real[u][m] > _rank_of(
                [d[u][m] for d in null(m)], far):
            m += 1
        out.append(m)
    return tuple(out)


def glue(frames, *, far: float = 0.05, seed: int = 0, ordered: bool = False) -> Gluing:
    """The gluing read (EXPERIMENTAL): what several views of the same rows share, pair by pair and
    three at a time.  See :class:`Gluing` for what it returns.

    ``frames``: two or more ``(n, D_v)`` arrays on the same ``n`` rows -- each view its own
    features, its own basis and its own ``D_v``; all real or all complex.  Each view's resolved
    count ``K_v`` is its own read against the floor, and its resolved basis ``Q_v`` is its ``K_v``
    leading left singular vectors on the rows.  Canonical correlations do not change under an
    invertible map inside either view, so each view's own frame drops out.

    Pair: the canonical correlations of ``Q_v`` against ``Q_w``, counted above the Jacobi-ensemble
    Tracy-Widom edge (Johnstone 2008) at ``far``; a complex view takes TW2 and the complex
    centring.  Triple, for each set of three views and each third view ``u``: the squared canonical
    correlations of the other two's glued variates against ``Q_u``.  Those carry ``O(1/sqrt n)``
    weight from modes shared by one pair only, so the null is parametric: surrogate views with each
    view's measured noise level, debiased spikes and feature directions and the measured pair
    structure, holding a given number of triple modes.  The count starts at the overlap the pair
    counts force and grows while the next correlation clears the exact Monte Carlo floor at ``far``.

    ``ordered``: the rows lie on an ordered axis with serial dependence (time, a scan), so they are
    not exchangeable.  ``K_v`` is then read against the ``circular_shift`` floor, the pair count
    against a circular shift of one view's rows against the other's, and there is no triple read.
    Both shifts hold while the correlation length is short against ``n``."""
    from .null_providers import circular_shift, floor_from_null_sampler, mp
    far = float(far)
    if not 0.0 < far < 1.0:
        raise ValueError(f"far must be in (0, 1); got {far!r}")
    if len(frames) < 2:
        raise ValueError(f"gluing needs two or more views; got {len(frames)}")
    Xs = [np.asarray(_env.to_numpy(X)) for X in frames]
    if any(X.ndim != 2 for X in Xs):
        raise ValueError(f"every view must be (n, D); got shapes {[X.shape for X in Xs]}")
    n = int(Xs[0].shape[0])
    if any(X.shape[0] != n for X in Xs):
        raise ValueError(f"the views must share their rows; got row counts {[X.shape[0] for X in Xs]}")
    kinds = {bool(np.iscomplexobj(X)) for X in Xs}
    if len(kinds) > 1:
        raise ValueError("the views must be all real or all complex")
    cx = kinds.pop()
    Xs = [X.astype(complex if cx else float) for X in Xs]
    if not all(np.all(np.isfinite(X)) for X in Xs):
        raise ValueError("gluing reads complete views; a view has a non-finite value")
    null = floor_from_null_sampler(circular_shift) if ordered else mp
    fit = [_resolve(X, far, null, seed + v) for v, X in enumerate(Xs)]
    reads = [(k, Q) for k, Q, _ in fit]
    rng = np.random.default_rng(seed)
    glued = _glue_pairs(reads, n, far, cx, rng=rng, ordered=ordered)
    triple = None
    if not ordered:
        triple = {}
        for sub in itertools.combinations(range(len(Xs)), 3):
            g3 = {(i, j): glued[(sub[i], sub[j])] for i, j in itertools.combinations(range(3), 2)}
            triple[sub] = _triple([reads[v] for v in sub], [fit[v][2] for v in sub], g3, n, far,
                                  rng, cx)
    return Gluing(K=tuple(k for k, _ in reads), pairs={p: pg for p, (pg, _, _) in glued.items()},
                  ordered=bool(ordered), _triple=triple)
