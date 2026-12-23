"""The moving-sofa problem, computed. A hallway of width 1 turns a right-angled corner; which rigid shape of the largest
area can be slid and turned round it? Work in the sofa's own frame: the sofa holds still and the hallway turns round
it through 90 degrees, its inner corner following a path x(t) for t from 0 to 90 degrees. Whatever a wall touches is
cut away; what is left is the biggest sofa for that path (Kallus and Romik's "rotation path" formulation):

    S(x) = L_horiz  ∩  ⋂_t ( x(t) + R_t(L) )  ∩  ( x(90°) + R_90°(L_vert) ),
    L = {u <= 1, v <= 1, not (u < 0 and v < 0)}, L_horiz = {u <= 1, 0 <= v <= 1}, L_vert = {0 <= u <= 1, v <= 1}.

The path is piecewise linear through n checkpoints; the walls are checked at r sub-angles per interval and the sofa
must also stay above the corner's own path. The area is a sum over vertical slices of (lowest outer wall - highest
inner-corner tent or corner-path chord), with its exact gradient, so L-BFGS-B can bend the path to keep as much sofa
as possible. Checks: the square (pure translation) has area 1, the half-disc (a pure rotation about the corner) pi/2,
Hammersley's 'telephone' pi/2 + 2/pi; the optimiser, started from Hammersley's path plus 0.1% noise, climbs to
Gerver's sofa (1992), area 2.21953166887..., whose 18-piece outline is built here from Romik's closed form (2018).

    python sofasim.py run <n> <workdir>        one optimiser run (n checkpoints), saves <workdir>/opt_<n>.npz
    python sofasim.py <out.npz>                everything (runs the optimiser runs that are missing)"""

import json
import math
import os
import sys
import time

import numba as nb
import numpy as np
from scipy.optimize import minimize

R_SUB = 4                         # wall checks per path interval
M_OPT = 100_000                   # vertical slices for the area
M_FINE = 1_000_000                # slices for the kit's 7-decimal Hammersley figures (slice error ~1e-9)
NOISE, SEED = 1e-3, 2             # the optimiser's start: Hammersley's path + 0.1% Gaussian noise, rng seed 2
HAM_EXACT = math.pi / 2 + 2 / math.pi
GERVER = 2.21953166887197         # Gerver's constant (Romik 2018: 2.21953166887197...)
NTH = 4


# ---------------------------------------------------------------- the carving


@nb.njit(cache=True)
def _fine(P, n, r):
    """The corner at the m + 1 = n r + 1 fine angles (linear between checkpoints) and each wall's line constants."""
    m = n * r
    X = np.empty(m + 1)
    Y = np.empty(m + 1)
    tn = np.zeros(m + 1)
    ct = np.zeros(m + 1)
    av = np.zeros(m + 1)
    bu = np.zeros(m + 1)
    kk = np.empty(m + 1, np.int64)
    ww = np.empty(m + 1)
    for j in range(m + 1):
        tau = 0.5 * np.pi * j / m
        c = np.cos(tau)
        s = np.sin(tau)
        k = j // r
        f = (j - k * r) / r
        if k >= n:
            k = n - 1
            f = 1.0
        kk[j] = k
        ww[j] = f
        X[j] = (1 - f) * P[k, 0] + f * P[k + 1, 0]
        Y[j] = (1 - f) * P[k, 1] + f * P[k + 1, 1]
        if 0 < j < m:
            tn[j] = s / c
            ct[j] = c / s
            av[j] = (1.0 - s * X[j] + c * Y[j]) / c          # v-wall (outer wall of the first arm): y <= av + tn px
            bu[j] = (1.0 + c * X[j] + s * Y[j]) / s          # u-wall (outer wall of the second arm): y <= bu - ct px
    return X, Y, tn, ct, av, bu, kk, ww


@nb.njit(cache=True)
def _slice(px, m, X, Y, tn, ct, av, bu, yn):
    """Top and bottom of the carved sofa on the vertical line x = px, and which constraint sets each."""
    hi = 1.0
    hij = -1
    hit = 0
    if 1.0 + yn < hi:
        hi = 1.0 + yn
        hit = 3
    lo = 0.0
    loj = -1
    lot = 0
    lof = 0.0
    if yn > lo:
        lo = yn
        lot = 3
    for j in range(1, m):
        v = av[j] + tn[j] * px
        if v < hi:
            hi = v
            hij = j
            hit = 1
        u = bu[j] - ct[j] * px
        if u < hi:
            hi = u
            hij = j
            hit = 2
        dx = px - X[j]
        if dx < 0:
            g = Y[j] + tn[j] * dx
            tt = 1
        else:
            g = Y[j] - ct[j] * dx
            tt = 2
        if g > lo:
            lo = g
            loj = j
            lot = tt
    for j in range(m):                                     # the corner's own path (chords between fine angles)
        x0 = X[j]
        x1 = X[j + 1]
        if (x0 - px) * (x1 - px) <= 0.0 and x0 != x1:
            f = (px - x0) / (x1 - x0)
            g = Y[j] + f * (Y[j + 1] - Y[j])
            if g > lo:
                lo = g
                loj = j
                lot = 4
                lof = f
    return hi, hij, hit, lo, loj, lot, lof


@nb.njit(cache=True)
def _accum(G, Ge, Gx, th, s, M, dxs, px, L, hit, hij, lot, loj, lof, X, Y, tn, ct):
    """One slice's share of the gradient (shared by both kernels, so they agree by construction)."""
    # the slices sit at x_a + (s + 1/2) (1 - x_a) / M, so they move with x_a = x_n - 1: d/dx_n of this slice's term
    # is L'(px) (1 - (s + 1/2) / M) dxs - L / M, with L' from the active constraints
    dh = 0.0
    if hit == 1:
        dh = tn[hij]
    elif hit == 2:
        dh = -ct[hij]
    dl = 0.0
    if lot == 1:
        dl = tn[loj]
    elif lot == 2:
        dl = -ct[loj]
    elif lot == 4:
        dl = (Y[loj + 1] - Y[loj]) / (X[loj + 1] - X[loj])
    Gx[th] += (dh - dl) * (1.0 - (s + 0.5) / M) * dxs - L / M
    if hit == 1:
        G[th, hij, 0] -= tn[hij] * dxs
        G[th, hij, 1] += dxs
    elif hit == 2:
        G[th, hij, 0] += ct[hij] * dxs
        G[th, hij, 1] += dxs
    elif hit == 3:
        Ge[th] += dxs
    if lot == 1:
        G[th, loj, 0] += tn[loj] * dxs
        G[th, loj, 1] -= dxs
    elif lot == 2:
        G[th, loj, 0] -= ct[loj] * dxs
        G[th, loj, 1] -= dxs
    elif lot == 3:
        Ge[th] -= dxs
    elif lot == 4:
        j = loj
        dX = X[j + 1] - X[j]
        dY = Y[j + 1] - Y[j]
        G[th, j, 1] -= (1 - lof) * dxs
        G[th, j + 1, 1] -= lof * dxs
        G[th, j, 0] -= dY * (px - X[j + 1]) / (dX * dX) * dxs
        G[th, j + 1, 0] -= dY * (-(px - X[j])) / (dX * dX) * dxs


@nb.njit(cache=True)
def _finish(Ap, G, Ge, Gx, kk, ww, n, m):
    A = 0.0
    for th in range(NTH):
        A += Ap[th]
    gf = np.zeros((m + 1, 2))
    for th in range(NTH):
        for j in range(m + 1):
            gf[j, 0] += G[th, j, 0]
            gf[j, 1] += G[th, j, 1]
    g = np.zeros((n + 1, 2))
    for j in range(m + 1):
        k = kk[j]
        f = ww[j]
        g[k, 0] += (1 - f) * gf[j, 0]
        g[k, 1] += (1 - f) * gf[j, 1]
        g[k + 1, 0] += f * gf[j, 0]
        g[k + 1, 1] += f * gf[j, 1]
    g[n, 1] += Ge.sum()
    g[n, 0] += Gx.sum()
    return A, g


@nb.njit(parallel=True, cache=True)
def area_grad_brute(P, n, r, M):
    """Carved area for the corner path P (checkpoints P[0..n] at t_k = k/n * 90 deg, P[0] = 0) and its exact
    gradient with respect to P (midpoint rule over M slices of x in [x_n - 1, 1]). Brute force: every slice checks
    every wall, O(n r M). Kept as the reference for the fast kernel below."""
    m = n * r
    X, Y, tn, ct, av, bu, kk, ww = _fine(P, n, r)
    yn = P[n, 1]
    xa = P[n, 0] - 1.0
    dxs = (1.0 - xa) / M
    chunk = (M + NTH - 1) // NTH
    Ap = np.zeros(NTH)
    G = np.zeros((NTH, m + 1, 2))
    Ge = np.zeros(NTH)
    Gx = np.zeros(NTH)
    for th in nb.prange(NTH):
        for s in range(th * chunk, min(M, (th + 1) * chunk)):
            px = xa + (s + 0.5) * dxs
            hi, hij, hit, lo, loj, lot, lof = _slice(px, m, X, Y, tn, ct, av, bu, yn)
            L = hi - lo
            if L > 0:
                Ap[th] += L * dxs
                _accum(G, Ge, Gx, th, s, M, dxs, px, L, hit, hij, lot, loj, lof, X, Y, tn, ct)
    return _finish(Ap, G, Ge, Gx, kk, ww, n, m)


# ---- the same carving in O((n r + M) log M): every constraint is a straight line in x (a wall, half of a tent, a
# chord of the corner's path), so the top of the sofa is the lower envelope of the wall lines and the bottom the upper
# envelope of the tent halves and chords over their own x-ranges. Li Chao trees over the slice index give both.
# Line kinds: 0: y = 1, 1: y = 1 + y_n, 2: v-wall j, 3: u-wall j | 4: tent j left of its apex, 5: right of it,
# 6: chord j (between fine angles j and j + 1), 7: y = 0, 8: y = y_n.


@nb.njit(cache=True)
def _lv(kind, j, px, X, Y, tn, ct, av, bu, yn):
    if kind == 0:
        return 1.0
    if kind == 1:
        return 1.0 + yn
    if kind == 2:
        return av[j] + tn[j] * px
    if kind == 3:
        return bu[j] - ct[j] * px
    if kind == 4:
        return Y[j] + tn[j] * (px - X[j])
    if kind == 5:
        return Y[j] - ct[j] * (px - X[j])
    if kind == 6:
        f = (px - X[j]) / (X[j + 1] - X[j])
        return Y[j] + f * (Y[j + 1] - Y[j])
    if kind == 7:
        return 0.0
    return yn


@nb.njit(cache=True)
def _lc_insert(tree, node, l, r, lid, sgn, kinds, js, xa, dxs, X, Y, tn, ct, av, bu, yn):
    """Li Chao insertion of line lid into the subtree at node (slices l..r); keeps the smaller sgn * value."""
    while True:
        cur = tree[node]
        if cur < 0:
            tree[node] = lid
            return
        mid = (l + r) // 2
        pm = xa + (mid + 0.5) * dxs
        vn = sgn * _lv(kinds[lid], js[lid], pm, X, Y, tn, ct, av, bu, yn)
        vc = sgn * _lv(kinds[cur], js[cur], pm, X, Y, tn, ct, av, bu, yn)
        if vn < vc:                                     # keep the better line here, carry the other down
            tree[node] = lid
            lid = cur
        cur = tree[node]
        if l == r:
            return
        pl = xa + (l + 0.5) * dxs
        if sgn * _lv(kinds[lid], js[lid], pl, X, Y, tn, ct, av, bu, yn) < \
                sgn * _lv(kinds[cur], js[cur], pl, X, Y, tn, ct, av, bu, yn):
            node = 2 * node
            r = mid
            continue
        pr = xa + (r + 0.5) * dxs
        if sgn * _lv(kinds[lid], js[lid], pr, X, Y, tn, ct, av, bu, yn) < \
                sgn * _lv(kinds[cur], js[cur], pr, X, Y, tn, ct, av, bu, yn):
            node = 2 * node + 1
            l = mid + 1
            continue
        return


@nb.njit(cache=True)
def _lc_insert_range(tree, ql, qr, M, lid, sgn, kinds, js, xa, dxs, X, Y, tn, ct, av, bu, yn, stn, stl, stu):
    if ql > qr:
        return
    sp = 1
    stn[0] = 1
    stl[0] = 0
    stu[0] = M - 1
    while sp > 0:
        sp -= 1
        node = stn[sp]
        l = stl[sp]
        r = stu[sp]
        if qr < l or r < ql:
            continue
        if ql <= l and r <= qr:
            _lc_insert(tree, node, l, r, lid, sgn, kinds, js, xa, dxs, X, Y, tn, ct, av, bu, yn)
            continue
        mid = (l + r) // 2
        stn[sp] = 2 * node
        stl[sp] = l
        stu[sp] = mid
        stn[sp + 1] = 2 * node + 1
        stl[sp + 1] = mid + 1
        stu[sp + 1] = r
        sp += 2


@nb.njit(cache=True)
def _lc_query(tree, s, M, sgn, kinds, js, px, X, Y, tn, ct, av, bu, yn):
    node = 1
    l = 0
    r = M - 1
    best = np.inf
    bid = -1
    while True:
        cur = tree[node]
        if cur >= 0:
            v = sgn * _lv(kinds[cur], js[cur], px, X, Y, tn, ct, av, bu, yn)
            if v < best:
                best = v
                bid = cur
        if l == r:
            return sgn * best, bid
        mid = (l + r) // 2
        if s <= mid:
            node = 2 * node
            r = mid
        else:
            node = 2 * node + 1
            l = mid + 1


@nb.njit(cache=True)
def _first_at_least(x, xa, dxs, M):
    """The first slice index s with px_s >= x (M if none), with px_s computed exactly as the kernels do."""
    s = int(np.ceil((x - xa) / dxs - 0.5))
    if s < 0:
        s = 0
    if s > M:
        s = M
    while s > 0 and xa + (s - 1 + 0.5) * dxs >= x:
        s -= 1
    while s < M and xa + (s + 0.5) * dxs < x:
        s += 1
    return s


@nb.njit(cache=True)
def _first_above(x, xa, dxs, M):
    """The first slice index s with px_s > x (M if none)."""
    s = int(np.floor((x - xa) / dxs - 0.5))
    if s < 0:
        s = 0
    if s > M:
        s = M
    while s > 0 and xa + (s - 1 + 0.5) * dxs > x:
        s -= 1
    while s < M and xa + (s + 0.5) * dxs <= x:
        s += 1
    return s


@nb.njit(cache=True)
def _envelopes(P, n, r, M):
    """Build both Li Chao trees for path P; returns them with everything needed to query a slice."""
    m = n * r
    X, Y, tn, ct, av, bu, kk, ww = _fine(P, n, r)
    yn = P[n, 1]
    xa = P[n, 0] - 1.0
    dxs = (1.0 - xa) / M
    nl = 4 + 4 * (m - 1) + m
    kinds = np.empty(nl, np.int64)
    js = np.zeros(nl, np.int64)
    th = np.full(4 * M + 8, -1, np.int64)
    tl = np.full(4 * M + 8, -1, np.int64)
    stn = np.empty(256, np.int64)
    stl = np.empty(256, np.int64)
    stu = np.empty(256, np.int64)
    k = 0
    for kind in (0, 1):
        kinds[k] = kind
        _lc_insert(th, 1, 0, M - 1, k, 1.0, kinds, js, xa, dxs, X, Y, tn, ct, av, bu, yn)
        k += 1
    for j in range(1, m):
        for kind in (2, 3):
            kinds[k] = kind
            js[k] = j
            _lc_insert(th, 1, 0, M - 1, k, 1.0, kinds, js, xa, dxs, X, Y, tn, ct, av, bu, yn)
            k += 1
    for kind in (7, 8):
        kinds[k] = kind
        _lc_insert(tl, 1, 0, M - 1, k, -1.0, kinds, js, xa, dxs, X, Y, tn, ct, av, bu, yn)
        k += 1
    for j in range(1, m):
        sb = _first_at_least(X[j], xa, dxs, M)          # tent j: left line where px < X_j, right line elsewhere
        kinds[k] = 4
        js[k] = j
        _lc_insert_range(tl, 0, sb - 1, M, k, -1.0, kinds, js, xa, dxs, X, Y, tn, ct, av, bu, yn, stn, stl, stu)
        k += 1
        kinds[k] = 5
        js[k] = j
        _lc_insert_range(tl, sb, M - 1, M, k, -1.0, kinds, js, xa, dxs, X, Y, tn, ct, av, bu, yn, stn, stl, stu)
        k += 1
    for j in range(m):
        if X[j] == X[j + 1]:
            continue
        x0 = min(X[j], X[j + 1])
        x1 = max(X[j], X[j + 1])
        kinds[k] = 6
        js[k] = j
        _lc_insert_range(tl, _first_at_least(x0, xa, dxs, M), _first_above(x1, xa, dxs, M) - 1, M, k, -1.0,
                         kinds, js, xa, dxs, X, Y, tn, ct, av, bu, yn, stn, stl, stu)
        k += 1
    return th, tl, kinds, js, X, Y, tn, ct, av, bu, kk, ww, yn, xa, dxs


_HIT = np.array([0, 3, 1, 2, -1, -1, -1, -1, -1], np.int64)     # line kind -> the brute force's code for the top
_LOT = np.array([-1, -1, -1, -1, 1, 2, 4, 0, 3], np.int64)      # ... and for the bottom


@nb.njit(parallel=True, cache=True)
def area_grad(P, n, r, M):
    """Carved area for the corner path P (checkpoints P[0..n] at t_k = k/n * 90 deg, P[0] = 0) and its exact
    gradient with respect to P: the same function as area_grad_brute, via the envelopes."""
    m = n * r
    th_, tl, kinds, js, X, Y, tn, ct, av, bu, kk, ww, yn, xa, dxs = _envelopes(P, n, r, M)
    chunk = (M + NTH - 1) // NTH
    Ap = np.zeros(NTH)
    G = np.zeros((NTH, m + 1, 2))
    Ge = np.zeros(NTH)
    Gx = np.zeros(NTH)
    for t in nb.prange(NTH):
        for s in range(t * chunk, min(M, (t + 1) * chunk)):
            px = xa + (s + 0.5) * dxs
            hi, ih = _lc_query(th_, s, M, 1.0, kinds, js, px, X, Y, tn, ct, av, bu, yn)
            lo, il = _lc_query(tl, s, M, -1.0, kinds, js, px, X, Y, tn, ct, av, bu, yn)
            L = hi - lo
            if L > 0:
                Ap[t] += L * dxs
                lof = 0.0
                if kinds[il] == 6:
                    j = js[il]
                    lof = (px - X[j]) / (X[j + 1] - X[j])
                _accum(G, Ge, Gx, t, s, M, dxs, px, L, _HIT[kinds[ih]], js[ih], _LOT[kinds[il]], js[il], lof,
                       X, Y, tn, ct)
    return _finish(Ap, G, Ge, Gx, kk, ww, n, m)


@nb.njit(parallel=True, cache=True)
def profile_fast(P, n, r, M):
    """The carved sofa as M vertical slices (x, bottom, top), via the envelopes."""
    th_, tl, kinds, js, X, Y, tn, ct, av, bu, kk, ww, yn, xa, dxs = _envelopes(P, n, r, M)
    xs = np.empty(M)
    los = np.empty(M)
    his = np.empty(M)
    for s in nb.prange(M):
        px = xa + (s + 0.5) * dxs
        xs[s] = px
        his[s] = _lc_query(th_, s, M, 1.0, kinds, js, px, X, Y, tn, ct, av, bu, yn)[0]
        los[s] = _lc_query(tl, s, M, -1.0, kinds, js, px, X, Y, tn, ct, av, bu, yn)[0]
    return xs, los, his


@nb.njit(parallel=True, cache=True)
def profile(P, n, r, M):
    """The carved sofa as M vertical slices: x, bottom, top (bottom >= top where nothing is left)."""
    m = n * r
    X, Y, tn, ct, av, bu, kk, ww = _fine(P, n, r)
    xn = P[n, 0]
    yn = P[n, 1]
    xa = xn - 1.0
    dxs = (1.0 - xa) / M
    xs = np.empty(M)
    los = np.empty(M)
    his = np.empty(M)
    for s in nb.prange(M):
        px = xa + (s + 0.5) * dxs
        hi, hij, hit, lo, loj, lot, lof = _slice(px, m, X, Y, tn, ct, av, bu, yn)
        xs[s] = px
        los[s] = lo
        his[s] = hi
    return xs, los, his


@nb.njit(cache=True)
def carve_steps(P, n, r, M):
    """The area left after the walls at fine angles 1..J (and the corner's path up to fine angle J), for J = 0..n r:
    the hallway turning round the slab one wall position at a time, exactly the shapes the scene draws (its
    carve_cols with the same J). Same slices as area_grad, so the last value is the full carving's area."""
    m = n * r
    X, Y, tn, ct, av, bu, kk, ww = _fine(P, n, r)
    yn = P[n, 1]
    xa = P[n, 0] - 1.0
    dxs = (1.0 - xa) / M
    px = np.empty(M)
    hi = np.empty(M)
    lo = np.empty(M)
    for s in range(M):
        px[s] = xa + (s + 0.5) * dxs
        hi[s] = min(1.0, 1.0 + yn)
        lo[s] = max(0.0, yn)
    out = np.empty(m + 1)
    for J in range(m + 1):
        if J >= 1:
            if J <= m - 1:                                  # the walls at fine angle J
                for s in range(M):
                    v = av[J] + tn[J] * px[s]
                    if v < hi[s]:
                        hi[s] = v
                    u = bu[J] - ct[J] * px[s]
                    if u < hi[s]:
                        hi[s] = u
                    dx = px[s] - X[J]
                    g = Y[J] + tn[J] * dx if dx < 0 else Y[J] - ct[J] * dx
                    if g > lo[s]:
                        lo[s] = g
            j = J - 1                                       # the corner's path from fine angle J - 1 to J
            x0 = X[j]
            x1 = X[j + 1]
            if x0 != x1:
                for s in range(M):
                    if (x0 - px[s]) * (x1 - px[s]) <= 0.0:
                        g = Y[j] + (px[s] - x0) / (x1 - x0) * (Y[j + 1] - Y[j])
                        if g > lo[s]:
                            lo[s] = g
        a = 0.0
        for s in range(M):
            L = hi[s] - lo[s]
            if L > 0:
                a += L
        out[J] = a * dxs
    return out


def ham(n):
    """Hammersley's path: the corner runs round a circle of radius 2/pi centred at (-2/pi, 0) in the sofa frame."""
    rr = 2 / np.pi
    ts = np.linspace(0, np.pi / 2, n + 1)
    return np.stack([-rr + rr * np.cos(2 * ts), rr * np.sin(2 * ts)], 1)


def pivot(n):
    """The half-disc: a pure rotation about the corner (the corner never moves in the sofa frame)."""
    return np.zeros((n + 1, 2))


def start_path(n):
    P = ham(n)
    P[1:] += NOISE * np.random.default_rng(SEED).standard_normal((n, 2))
    return P


# ---------------------------------------------------------------- the optimiser


def optimise(n, work, r=R_SUB, M=M_OPT, max_rounds=60, min_gain=1e-12):
    """L-BFGS-B on the corner path from Hammersley's path + 0.1% noise. The area is only piecewise smooth (it has
    kinks where the touching wall changes), so L-BFGS-B sometimes stalls; it is then restarted from where it stopped,
    until a fresh restart gains less than min_gain. Every iterate's path and area are kept."""
    P1 = start_path(n)
    paths, areas, rounds = [P1.copy()], [area_grad(P1, n, r, M)[0]], []
    t0 = time.time()
    log = open(f"{work}/opt_{n}.log", "w")

    def fun(z):
        Q = np.zeros((n + 1, 2))
        Q[1:] = z.reshape(n, 2)
        A, g = area_grad(Q, n, r, M)
        return -A, -g[1:].ravel()

    def cb(intermediate_result):
        Q = np.zeros((n + 1, 2))
        Q[1:] = intermediate_result.x.reshape(n, 2)
        paths.append(Q)
        areas.append(-float(intermediate_result.fun))
        k = len(areas) - 1
        if k % 25 == 0 or k < 10:
            print(f"n={n} it {k}: {areas[-1]:.10f}  ({time.time() - t0:.0f}s)", file=log, flush=True)
        if k % 500 == 0:
            np.savez(f"{work}/opt_{n}_partial.npz", paths=np.array(paths), areas=np.array(areas))

    nit = nfev = 0
    for rnd in range(max_rounds):
        a0, k0 = areas[-1], len(areas) - 1
        res = minimize(fun, paths[-1][1:].ravel(), jac=True, method="L-BFGS-B", callback=cb,
                       options=dict(maxiter=20000, maxfun=40000, ftol=0.0, gtol=1e-12, maxls=50))
        nit += res.nit
        nfev += res.nfev
        rounds.append((k0, len(areas) - 1, areas[-1] - a0))
        print(f"n={n} round {rnd}: iterates {k0} -> {len(areas) - 1}, {a0:.10f} -> {areas[-1]:.10f} "
              f"({res.message}, {time.time() - t0:.0f}s)", file=log, flush=True)
        if areas[-1] - a0 < min_gain:
            break
    dt = time.time() - t0
    print(f"n={n}: {areas[0]:.10f} -> {areas[-1]:.10f} in {len(areas) - 1} iterations ({len(rounds)} rounds), "
          f"{nfev} evaluations, {dt:.0f}s", file=log, flush=True)
    np.savez_compressed(f"{work}/opt_{n}.npz", paths=np.array(paths), areas=np.array(areas), rounds=np.array(rounds),
                        nit=nit, nfev=nfev, seconds=dt, r=r, M=M)
    log.close()
    return np.array(paths), np.array(areas)


# ---------------------------------------------------------------- Gerver's sofa, from Romik's closed form

# Romik (2018), Table 1: Gerver's rotation path is x_j(t) = R_t v_j(t) + kappa_j on five phases split at phi, theta,
# pi/2 - theta, pi/2 - phi, with v_j from the general solutions (SOL1)-(SOL5) of the six ODEs.
G_PHI, G_THETA = 0.039177364790083641, 0.681301509382724894
G_KAPPA = np.array([[-0.210322422072688751, 0.25], [-0.919179292771593322, 0.472406619750805465],
                    [-0.613763229430251668, 0.889626479003221860], [-0.308347166088910014, 0.472406619750805465],
                    [-1.017204036787814585, 0.25]])
G_A = (1.210322422072688751, -0.25)
G_B = (-0.527624598026784624, 0.920258385160637622)
G_C = (0.626045522848465867, -0.944750803946430751)
G_D = (1.313022761424232933, -0.525382670414554437)
G_E = (1.210322422072688751, 0.25)
SOFA_PX, WORLD_PX = 256.0, 300.0          # render scales (px per unit) in the sofa's frame and the hallway's frame


def gerver_phase(t):
    t = np.asarray(t, float)
    return np.select([t < G_PHI, t < G_THETA, t <= np.pi / 2 - G_THETA, t <= np.pi / 2 - G_PHI], [1, 2, 3, 4], 5)


def _gv(ph, t):
    c, s = np.cos(t), np.sin(t)
    if ph == 1:
        a1, a2 = G_A
        v, dv = (a1 * c + a2 * s - 1, -a2 * c + a1 * s - 0.5), (-a1 * s + a2 * c, a2 * s + a1 * c)
    elif ph == 2:
        b1, b2 = G_B
        v, dv = (-t * t / 4 + b1 * t + b2, t / 2 - b1 - 1), (-t / 2 + b1, 0.5 + 0 * t)
    elif ph == 3:
        c1, c2 = G_C
        v, dv = (c1 - t, c2 + t), (-1 + 0 * t, 1 + 0 * t)
    elif ph == 4:
        d1, d2 = G_D
        v, dv = (-t / 2 + d1 - 1, -t * t / 4 + d1 * t + d2), (-0.5 + 0 * t, -t / 2 + d1)
    else:
        e1, e2 = G_E
        v, dv = (e1 * c + e2 * s - 0.5, -e2 * c + e1 * s - 1), (-e1 * s + e2 * c, e2 * s + e1 * c)
    return np.stack(v, -1), np.stack(dv, -1)


def gerver_x(t, ph=None):
    """Gerver's rotation path x(t) and x'(t) (t in radians; ph forces one phase's formula, for checking joins)."""
    t = np.atleast_1d(np.asarray(t, float))
    phs = gerver_phase(t) if ph is None else np.full(t.shape, ph)
    x = np.empty(t.shape + (2,))
    dx = np.empty_like(x)
    for p in range(1, 6):
        k = phs == p
        if k.any():
            v, dv = _gv(p, t[k])
            c, s = np.cos(t[k]), np.sin(t[k])
            x[k, 0] = c * v[:, 0] - s * v[:, 1] + G_KAPPA[p - 1, 0]
            x[k, 1] = s * v[:, 0] + c * v[:, 1] + G_KAPPA[p - 1, 1]
            w0, w1 = -v[:, 1] + dv[:, 0], v[:, 0] + dv[:, 1]           # x' = R_t (J v + v')
            dx[k, 0] = c * w0 - s * w1
            dx[k, 1] = s * w0 + c * w1
    return x, dx


def gerver_contacts(t, ph=None):
    """Romik's Theorem 1: the contact points A, C (outer walls) and B, D (inner walls) from x and x'."""
    t = np.atleast_1d(np.asarray(t, float))
    x, dx = gerver_x(t, ph)
    mu = np.stack([np.cos(t), np.sin(t)], -1)
    nu = np.stack([-np.sin(t), np.cos(t)], -1)
    xm = np.sum(dx * mu, -1)[:, None]
    xv = np.sum(dx * nu, -1)[:, None]
    return dict(x=x, A=x + xm * nu + mu, B=x + xm * nu, C=x - xv * mu + nu, D=x - xv * mu)


def gerver_outline(N=4000):
    """Gerver's sofa as its 18 boundary pieces (3 straight segments, 15 curves), counterclockwise from the bottom-left
    corner: bottom, the notch (D, the corner path x, B), bottom, the right shoulder (A), top, the left shoulder (C)."""
    h, P, T = np.pi / 2, G_PHI, G_THETA

    def cv(name, ph, t0, t1):
        return gerver_contacts(np.linspace(t0, t1, N), ph)[name]

    def pt(name, ph, t):
        return gerver_contacts([t], ph)[name][0]

    def line(p, q):
        u = np.linspace(0, 1, N)[:, None]
        return p[None] * (1 - u) + q[None] * u

    pieces = [("bottom left", line(pt("C", 5, h), pt("D", 1, 0.0))),
              ("D, phase 1", cv("D", 1, 0, P)), ("D, phase 2", cv("D", 2, P, T)),
              ("x, phase 4", cv("x", 4, h - P, h - T)), ("x, phase 3", cv("x", 3, h - T, T)),
              ("x, phase 2", cv("x", 2, T, P)),
              ("B, phase 4", cv("B", 4, h - T, h - P)), ("B, phase 5", cv("B", 5, h - P, h)),
              ("bottom right", line(pt("B", 5, h), pt("A", 1, 0.0))),
              ("A, phase 2", cv("A", 2, P, T)), ("A, phase 3", cv("A", 3, T, h - T)),
              ("A, phase 4", cv("A", 4, h - T, h - P)), ("A, phase 5", cv("A", 5, h - P, h)),
              ("top", line(pt("A", 5, h), pt("C", 1, 0.0))),
              ("C, phase 1", cv("C", 1, 0, P)), ("C, phase 2", cv("C", 2, P, T)),
              ("C, phase 3", cv("C", 3, T, h - T)), ("C, phase 4", cv("C", 4, h - T, h - P))]
    joins = [float(np.abs(pieces[i][1][-1] - pieces[(i + 1) % 18][1][0]).max()) for i in range(18)]
    poly = np.concatenate([p[1][:-1] for p in pieces])
    area = 0.5 * float(np.sum(poly[:, 0] * np.roll(poly[:, 1], -1) - np.roll(poly[:, 0], -1) * poly[:, 1]))
    return pieces, poly, area, joins


# ---------------------------------------------------------------- shapes as outlines


def profile_outline(xs, lo, hi):
    """Closed outline of an x-monotone shape given by slices: the top left to right, then the bottom back."""
    ok = hi > lo
    i0, i1 = int(np.argmax(ok)), len(ok) - int(np.argmax(ok[::-1]))
    assert ok[i0:i1].all(), "the carved shape should be one piece"
    x, b, t = xs[i0:i1], lo[i0:i1], hi[i0:i1]
    return np.concatenate([np.stack([x, t], 1), np.stack([x[::-1], b[::-1]], 1)])


def resample(poly, step):
    """Points every `step` along a closed polyline."""
    p = np.vstack([poly, poly[:1]])
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    s = np.arange(0, d[-1], step)
    return np.stack([np.interp(s, d, p[:, 0]), np.interp(s, d, p[:, 1])], 1)


def hausdorff(a, b, step=2e-4):
    from scipy.spatial import cKDTree
    pa, pb = resample(a, step), resample(b, step)
    return max(cKDTree(pb).query(pa)[0].max(), cKDTree(pa).query(pb)[0].max())


def shape_facts(xs, lo, hi):
    """Where the sofa starts and ends, its width, the notch's height and position, and how far it is from
    left-right symmetric about its own middle."""
    ok = hi > lo
    dx = xs[1] - xs[0]
    x0, x1 = xs[ok].min() - dx / 2, xs[ok].max() + dx / 2
    mid = (x0 + x1) / 2
    lo_m = np.interp(2 * mid - xs, xs, lo)
    hi_m = np.interp(2 * mid - xs, xs, hi)
    inner = ok & (np.abs(xs - mid) < (x1 - x0) / 2 - 0.02)
    return dict(left=float(x0), right=float(x1), width=float(x1 - x0), notch=float(lo[ok].max()),
                notch_x=float(xs[ok][np.argmax(lo[ok])]),
                asym=float(max(np.abs(lo - lo_m)[inner].max(), np.abs(hi - hi_m)[inner].max())))


# ---------------------------------------------------------------- everything


def main(out):
    work = os.path.dirname(os.path.abspath(out))
    t0 = time.time()
    # the square: pure translation, so the sofa is the overlap of the two arms, L_horiz ∩ L_vert = [0, 1]^2
    xs = (np.arange(-2 * M_OPT, M_OPT) + 0.5) / M_OPT                 # slices of width 1/M over [-2, 1]
    a_sq = float(np.sum(np.where((xs >= 0) & (xs <= 1), 1.0, 0.0))) / M_OPT
    assert abs(a_sq - 1) < 1e-12, a_sq
    # the half-disc: a pure rotation about the corner
    a_half = {n: area_grad(pivot(n), n, R_SUB, M_OPT)[0] for n in (160, 320)}
    assert all(abs(a - math.pi / 2) < 1e-5 for a in a_half.values()), a_half
    # Hammersley's telephone: the corner runs round a circle of radius 2/pi
    a_ham = {n: area_grad(ham(n), n, R_SUB, M_OPT)[0] for n in (40, 80, 160, 320)}
    err = {n: HAM_EXACT - a for n, a in a_ham.items()}
    assert all(0 < e < 2e-4 for e in err.values()) and abs(err[160] - 1.0849e-5) < 2e-7, err
    assert 3.5 < err[160] / err[320] < 4.6, err           # the error falls like 1 / checkpoints^2
    # the same carvings at 1,000,000 slices, for the kit's 7-decimal figures: the 100,000-slice sums carry a slice
    # error of about 6e-8, so the ladder of errors is quoted from these
    a_ham_f = {n: area_grad(ham(n), n, R_SUB, M_FINE)[0] for n in (40, 80, 160, 320)}
    err_f = {n: HAM_EXACT - a for n, a in a_ham_f.items()}
    assert all(abs(a_ham_f[n] - a_ham[n]) < 2e-7 for n in a_ham), (a_ham_f, a_ham)
    assert all(3.95 < err_f[n] / err_f[2 * n] < 4.05 for n in (40, 80, 160)), err_f
    # Hammersley's construction as the scene builds it: the half-disc (pi/2), plus a 4/pi x 1 block, minus a half-disc
    # of radius 2/pi (area 2/pi)
    ham_block, ham_bite = (4 / math.pi) * 1.0, 0.5 * math.pi * (2 / math.pi) ** 2
    assert abs(math.pi / 2 + ham_block - ham_bite - HAM_EXACT) < 1e-15 and abs(ham_bite - 2 / math.pi) < 1e-15
    assert abs(a_ham_f[320] - HAM_EXACT) < 3e-6 and f"{math.pi / 2 + ham_block:.4f}" == "2.8440"
    print("square", a_sq, "half-disc", a_half, "Hammersley", a_ham, "at 1e6 slices", a_ham_f, flush=True)

    # Gerver's sofa from Romik's constants
    x0 = gerver_x(0.0)[0][0]
    assert np.abs(x0).max() < 1e-15
    for tb, (p, q) in [(G_PHI, (1, 2)), (G_THETA, (2, 3)), (np.pi / 2 - G_THETA, (3, 4)), (np.pi / 2 - G_PHI, (4, 5))]:
        (xa, da), (xb, db) = gerver_x(tb, p), gerver_x(tb, q)
        assert np.abs(xa - xb).max() < 1e-14 and np.abs(da - db).max() < 1e-14, tb      # C^1 joins
    tt = np.linspace(0, np.pi / 2, 101)
    d1, d2 = gerver_x(tt)[1], gerver_x(np.pi / 2 - tt)[1]
    assert np.abs(d2 - d1 * [1, -1]).max() < 1e-13                                       # left-right symmetry
    assert np.abs(gerver_contacts(0.0)["A"][0] - [1, 0]).max() < 1e-15                    # A(0) = (1, 0)
    assert np.abs(gerver_x(G_PHI, 1)[0][0] - gerver_contacts(np.pi / 2 - G_THETA, 4)["B"][0]).max() < 1e-14   # (43)
    pieces, g_poly, g_area, joins = gerver_outline(40000)
    _, _, g_area2, _ = gerver_outline(20000)
    assert len(pieces) == 18 and sum(p[0] in ("bottom left", "bottom right", "top") for p in pieces) == 3
    assert max(joins) < 1e-12, joins
    assert abs(g_area - g_area2) < 2e-10, (g_area, g_area2)        # the shoelace error falls like 1 / N^2
    g_area = g_area + (g_area - g_area2) / 3                           # so extrapolate (Richardson)
    assert abs(g_area - 2.2195317) < 1e-7 and abs(g_area - GERVER) < 1e-12, g_area
    g_carve = {}
    for n in (2000, 4000):                               # second method: carve the hallway along Gerver's path
        Pg = gerver_x(np.linspace(0, np.pi / 2, n + 1))[0]
        Pg[0] = 0
        g_carve[n] = area_grad(Pg, n, 1, 400_000)[0]
    g_rich = g_carve[4000] + (g_carve[4000] - g_carve[2000]) / 3
    assert abs(g_rich - g_area) < 2e-9, (g_carve, g_rich, g_area)
    xg_n = float(gerver_x(np.pi / 2)[0][0, 0])
    g_top = gerver_contacts(np.pi / 4)["x"][0]
    print(f"Gerver: outline area {g_area:.13f}, carving {g_carve}, Richardson {g_rich:.12f}", flush=True)

    # the optimiser runs
    runs = {}
    for n in (160, 320):
        f = f"{work}/opt_{n}.npz"
        if not os.path.exists(f):
            optimise(n, work)
        d = np.load(f)
        ar = d["areas"]
        keep = [0]                                       # the iterates that kept more sofa than all before them
        for i in range(1, len(ar)):
            if ar[i] > ar[keep[-1]]:
                keep.append(i)
        runs[n] = dict(paths=d["paths"][keep], areas=ar[keep], raw_iterations=len(ar) - 1, rounds=d["rounds"],
                       nfev=int(d["nfev"]), seconds=float(d["seconds"]))
        assert ar[keep[-1]] == ar.max()
    a160, a320 = float(runs[160]["areas"][-1]), float(runs[320]["areas"][-1])
    print(f"optimiser: 160 -> {a160:.10f}, 320 -> {a320:.10f}, Gerver {g_area:.10f}", flush=True)
    # the optimiser does not prove anything: it stalls a hair below Gerver's area (the objective has kinks), and
    # more checkpoints get closer
    assert a160 < a320 < g_area and g_area - a320 < 1e-5 and f"{a320:.4f}" == f"{g_area:.4f}", (a160, a320)
    for n in (160, 320):
        ar = runs[n]["areas"]
        assert np.all(np.diff(ar) > 0), n                                 # every accepted step keeps more sofa
        P_end = runs[n]["paths"][-1]
        assert abs(area_grad(P_end, n, R_SUB, M_OPT)[0] - ar[-1]) < 1e-12
        assert abs(area_grad_brute(P_end, n, R_SUB, M_OPT)[0] - ar[-1]) < 1e-12        # the brute-force kernel
        assert np.allclose(runs[n]["paths"][0], start_path(n))
    ar320 = runs[320]["areas"]
    k_first = int(np.argmax(ar320 > HAM_EXACT))
    assert ar320[k_first] > HAM_EXACT and ar320[k_first - 1] <= HAM_EXACT

    # outlines and shape facts
    P320 = runs[320]["paths"][-1]
    xs3, lo3, hi3 = profile_fast(P320, 320, R_SUB, 40000)
    c_poly = profile_outline(xs3, lo3, hi3)
    xsh, loh, hih = profile_fast(ham(160), 160, R_SUB, 40000)
    h_poly = profile_outline(xsh, loh, hih)
    xsd, lod, hid = profile_fast(pivot(160), 160, R_SUB, 40000)
    d_poly = profile_outline(xsd, lod, hid)
    f320 = shape_facts(xs3, lo3, hi3)
    fham = shape_facts(xsh, loh, hih)
    Pg = gerver_x(np.linspace(0, np.pi / 2, 4001))[0]
    Pg[0] = 0
    xsg, log_, hig = profile_fast(Pg, 4000, 1, 40000)
    fger = shape_facts(xsg, log_, hig)
    assert abs(fham["width"] - (2 + 4 / math.pi)) < 1e-3 and abs(fham["notch"] - 2 / math.pi) < 1e-3, fham
    assert abs(fger["width"] - (2 - xg_n)) < 1e-3 and abs(fger["notch"] - g_top[1]) < 1e-4, (fger, g_top)
    assert abs(f320["width"] - fger["width"]) < 2e-3 and abs(f320["notch"] - fger["notch"]) < 2e-3, (f320, fger)
    # Where a sofa starts along the hallway does not matter, and the computer's sits a little further from the
    # corner than Gerver's drawing: slide Gerver's outline along the hallway to the best match, then measure the
    # largest gap between the two outlines (second method for the slide: the two right ends)
    from scipy.optimize import minimize_scalar
    dev0 = hausdorff(c_poly, g_poly)
    res = minimize_scalar(lambda dx: hausdorff(c_poly, g_poly + [dx, 0.0]), bounds=(-0.08, 0.04), method="bounded",
                          options=dict(xatol=1e-6))
    g_shift, dev = float(res.x), float(res.fun)
    dev_px = dev * SOFA_PX
    assert dev_px < 1.5 and abs(g_shift) < 0.05 and dev < dev0, (dev_px, g_shift, dev0)
    assert abs(g_shift - (f320["right"] - fger["right"])) < 2e-3 and abs(g_shift - (f320["left"] - fger["left"])) < 2e-3
    print("shape facts: computer", f320, "Hammersley", fham, "Gerver", fger,
          f"slide {g_shift:.6f}, max gap {dev:.6f} = {dev_px:.2f} px (unslid {dev0 * SOFA_PX:.2f} px)", flush=True)
    # the same 320 checkpoints laid on Gerver's own turn: the computer stops a hair below it
    Pg320 = gerver_x(np.linspace(0, np.pi / 2, 321))[0]
    Pg320[0] = 0
    g_disc = {320: area_grad(Pg320, 320, R_SUB, M_OPT)[0]}
    Pg160 = gerver_x(np.linspace(0, np.pi / 2, 161))[0]
    Pg160[0] = 0
    g_disc[160] = area_grad(Pg160, 160, R_SUB, M_OPT)[0]
    assert a160 < g_disc[160] < g_disc[320] < g_area and a320 < g_disc[320], (g_disc, a160, a320)
    rich = a320 + (a320 - a160) / 3                       # the brief's check: Richardson on the two runs
    assert abs(rich - 2.2195317) < 1e-5, rich
    print(f"Gerver's turn at 160/320 checkpoints: {g_disc}; Richardson of the runs {rich:.10f}", flush=True)

    # why the turn must be checked all the way round: let the optimiser check only 30 angles (no sub-angles), then
    # re-check the turn it found at 1,920 angles
    f30 = f"{work}/opt_30.npz"
    if not os.path.exists(f30):
        optimise(30, work, r=1)
    d30 = np.load(f30)
    a30 = float(d30["areas"].max())
    P30 = d30["paths"][int(np.argmax(d30["areas"]))]
    assert abs(area_grad(P30, 30, 1, M_OPT)[0] - a30) < 1e-12
    a30_fine = {30 * r: area_grad(P30, 30, r, M_OPT)[0] for r in (4, 16, 64)}
    assert a30 > g_area > a30_fine[1920] and a30_fine[120] > a30_fine[480] > a30_fine[1920], (a30, a30_fine)
    print(f"30 checked angles: {a30:.6f}; the same turn re-checked: {a30_fine}", flush=True)

    # the carving: 640 wall positions of Hammersley's turn (160 checkpoints x 4)
    m = 160 * R_SUB
    Ph = ham(160)
    j = np.arange(m + 1)
    k = np.minimum(j // R_SUB, 159)
    f = (j - k * R_SUB) / R_SUB
    walls = np.stack([(1 - f) * Ph[k, 0] + f * Ph[k + 1, 0], (1 - f) * Ph[k, 1] + f * Ph[k + 1, 1],
                      0.5 * np.pi * j / m], 1)
    # ... and the area left after each of them (the HUD counts it down during the carving): from the slab
    # [x_n - 1, 1] x [0, 1], area 2 + 4/pi, to the telephone
    carve = carve_steps(Ph, 160, R_SUB, M_OPT)
    slab = 2 + 4 / math.pi
    assert abs(carve[0] - slab) < 1e-9 and abs(carve[-1] - a_ham[160]) < 1e-12, (carve[0], carve[-1], a_ham[160])
    assert np.all(np.diff(carve) <= 0.0) and len(carve) == m + 1
    assert f"{carve[0]:.4f}" == "3.2732" and f"{carve[-1]:.4f}" == "2.2074"

    pct = lambda a: 100 * (a / a_half[320] - 1)             # noqa: E731
    years = dict(moser=1966, hammersley=1968, gerver=1992, baek=2024)
    facts = dict(
        square=a_sq, half_disc=a_half[320], half_disc_160=a_half[160], pi_2=math.pi / 2,
        hammersley=a_ham[320], hammersley_160=a_ham[160], hammersley_40=a_ham[40], hammersley_80=a_ham[80],
        hammersley_exact=HAM_EXACT, hammersley_err={str(n): e for n, e in err.items()},
        hammersley_fine={str(n): a for n, a in a_ham_f.items()}, hammersley_err_fine={str(n): e for n, e in err_f.items()},
        slices_fine=M_FINE, ham_block=ham_block, ham_bite=ham_bite, ham_built=math.pi / 2 + ham_block,
        carve_slab=float(carve[0]), carve_end=float(carve[-1]),
        computer_160=a160, computer=a320, computer_gap=g_area - a320,
        gerver=g_area, gerver_carved={str(n): v for n, v in g_carve.items()}, gerver_richardson=g_rich,
        gerver_pieces=len(pieces), gerver_curved=15, gerver_straight=3, gerver_end_x=xg_n,
        gerver_dev=dev, gerver_dev_px=dev_px, gerver_shift=g_shift, gerver_dev_unslid_px=dev0 * SOFA_PX,
        gerver_turn_160=g_disc[160], gerver_turn_320=g_disc[320], richardson_runs=rich,
        sofa_px=SOFA_PX, world_px=WORLD_PX,
        pct_hammersley=pct(a_ham[320]), pct_computer=pct(a320), pct_gerver=100 * (g_area / (math.pi / 2) - 1),
        gain_over_hammersley=a320 - HAM_EXACT, gain_pct_over_hammersley=100 * (a320 / HAM_EXACT - 1),
        shape_computer=f320, shape_hammersley=fham, shape_gerver=fger,
        opt={str(n): dict(start=float(runs[n]["areas"][0]), end=float(runs[n]["areas"][-1]),
                          iterations=int(len(runs[n]["areas"]) - 1), raw_iterations=int(runs[n]["raw_iterations"]),
                          rounds=int(len(runs[n]["rounds"])),
                          evaluations=int(runs[n]["nfev"]), seconds=float(runs[n]["seconds"]),
                          first_above_hammersley=int(np.argmax(runs[n]["areas"] > HAM_EXACT)))
             for n in (160, 320)},
        k_first=k_first, noise=NOISE, seed=SEED, slices=M_OPT, sub_angles=R_SUB, wall_lines=m,
        years=years, years_open=years["baek"] - years["moser"], baek_pages=119, kallus_romik=2.37,
        hammersley_upper=2 * math.sqrt(2), hallway_width=1.0,
        coarse30=a30, coarse30_rechecked={str(k): v for k, v in a30_fine.items()},
    )
    assert facts["years_open"] == 58
    assert f"{a_sq:.4f}" == "1.0000" and f"{a_half[320]:.4f}" == "1.5708" and f"{a_ham[320]:.4f}" == "2.2074"
    assert f"{a320:.4f}" == "2.2195" and f"{g_area:.5f}" == "2.21953"
    np.savez_compressed(out, iter_paths=runs[320]["paths"], iter_areas=ar320, rounds=runs[320]["rounds"],
                        path160=runs[160]["paths"][-1], areas160=runs[160]["areas"], walls=walls, carve_areas=carve,
                        gerver_poly=g_poly[::20], gerver_shift=g_shift, gerver_breaks=np.cumsum([len(p[1]) - 1 for p in pieces]) // 20,
                        computer_poly=c_poly[::10], hammersley_poly=h_poly[::10], half_poly=d_poly[::10],
                        gerver_path_t=np.linspace(0, np.pi / 2, 2001), gerver_path=gerver_x(np.linspace(0, np.pi / 2, 2001))[0])
    with open(out.replace(".npz", ".json"), "w") as fh:
        json.dump(facts, fh, indent=1)
    print(json.dumps({k: v for k, v in facts.items() if k not in ("opt",)}, indent=1))
    print(json.dumps(facts["opt"], indent=1))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        optimise(int(sys.argv[2]), sys.argv[3])
    else:
        main(sys.argv[1])
