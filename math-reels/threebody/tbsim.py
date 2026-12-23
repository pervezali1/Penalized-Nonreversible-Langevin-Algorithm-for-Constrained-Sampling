"""Burrau's three-body problem, computed. Three point masses 3, 4 and 5 (G = 1, Newtonian, 2-D, no radii, no
collisions) start at rest at (1, 3), (-2, -1) and (1, -1): a 3-4-5 triangle with each mass opposite the side of its
own length (Burrau, 1913). The integrator is the logarithmic-Hamiltonian leapfrog (Mikkola & Tanikawa 1999, Preto &
Tremaine 1999: algorithmic regularisation, so near-collisions cost steps but never break the run) composed to 6th
order with Yoshida's coefficients (solution A, 1990), at a fixed fictitious step h.

Escape test, checked every 32 steps: a sun is thrown out when it is more than 10 units from the centre of mass of the
other two, more than 5 times their separation away, moving away from them, and its energy relative to them is
positive.

(1) The hero universe and the nudged one (sun 3 at (1.0001, 3)) at h = 0.01 to t = 80, every step stored: close passes
(pair-distance minima below 0.1), the first escape, the final pair's orbit, the separation between the two runs. A
second, independent integrator (scipy DOP853, adaptive Runge-Kutta in physical time) re-runs both as a cross-check.
(2) The fate map: sun 3's start over a 540 x 450 grid (x from -7.5 to 6.5, y from 4.83 down, square cells), suns 4
and 5 fixed, everything at rest, t_max = 300; every universe run twice, at h = 0.1 (pass A) and h = 0.05 (pass B).
Called: both passes throw out the same sun and both conserve energy to |dE/E| < 1e-4. Can't call: both throw out a
sun but not the same one, or either run fails the energy gate. Still dancing: either run has no escape by t = 300.
(3) How much of that split is the map's coarse steps: a random sample of 2,400 of the universes rerun at steps 10
times finer (0.01 and 0.005), same escape test, gate and classes.

    python tbsim.py <out.npz>              everything (reuses <work>/pass_A.npz, pass_B.npz, fine_sample.npz)
    python tbsim.py pass <work> A|B        one map pass (about 10 / 20 minutes on 4 free cores)
    python tbsim.py fine <work>            the fine-step sample (about 5 minutes on 4 free cores)
    python tbsim.py test <work>            the 108 x 90 test window, both passes"""

import json
import math
import os
import sys
import time

import numba as nb
import numpy as np

SEQ6 = np.array([0.784513610477560, 0.235573213359357, -1.17767998417887, 1.31518632068391,
                 -1.17767998417887, 0.235573213359357, 0.784513610477560])
# the same composition with its middle coefficient computed from the others (1 - 2 (w1 + w2 + w3)) instead of the
# printed 15 digits: the two differ by about 4e-15, a check on how far an outcome rests on the last digits
SEQ6_F = SEQ6.copy()
SEQ6_F[3] = 1.0 - 2.0 * (SEQ6[0] + SEQ6[1] + SEQ6[2])
_W4 = 1 / (2 - 2 ** (1 / 3))
SEQ4 = np.array([_W4, 1 - 2 * _W4, _W4])          # the 4th-order triple jump (the cross-check)
MASS = (3.0, 4.0, 5.0)
START = ((1.0, 3.0), (-2.0, -1.0), (1.0, -1.0))
NUDGE = 1e-4
NX, NY = 540, 450
X_LO, X_HI, Y_TOP = -7.5, 6.5, 4.83
DXY = (X_HI - X_LO) / (NX - 1)                    # square cells: rows step down by the same amount
T_MAX = 300.0
H_A, H_B, H_HERO = 0.1, 0.05, 0.01
E_GATE = 1e-4
CHECK = 32
R_ESC, K_ESC = 10.0, 5.0
T_HERO = 80.0
CLOSE = 0.1
QUICK = 30.0
FINE_N, FINE_SEED, H_FINE = 2400, 777, (0.01, 0.005)


def grid():
    xs = X_LO + DXY * np.arange(NX)
    ys = Y_TOP - DXY * np.arange(NY)
    return xs, ys


# ------------------------------------------------------------------ the map kernel (one universe, outcome only)

@nb.njit(cache=True, fastmath=False)
def fate(x3, y3, h, tmax, seq):
    """Run one universe (sun 3 starting at (x3, y3), suns 4 and 5 at their fixed starts, all at rest) until a sun
    meets the escape test or t >= tmax. Returns (who, t, steps, |dE/E|), who = 0, 1, 2 for suns 3, 4, 5 or -1."""
    m0 = 3.0
    m1 = 4.0
    m2 = 5.0
    q0x = x3
    q0y = y3
    q1x = -2.0
    q1y = -1.0
    q2x = 1.0
    q2y = -1.0
    v0x = 0.0
    v0y = 0.0
    v1x = 0.0
    v1y = 0.0
    v2x = 0.0
    v2y = 0.0
    r01 = np.sqrt((q0x - q1x) ** 2 + (q0y - q1y) ** 2)
    r02 = np.sqrt((q0x - q2x) ** 2 + (q0y - q2y) ** 2)
    r12 = np.sqrt((q1x - q2x) ** 2 + (q1y - q2y) ** 2)
    B = m0 * m1 / r01 + m0 * m2 / r02 + m1 * m2 / r12          # -E0 (everything starts at rest)
    t = 0.0
    nst = 0
    ns = seq.shape[0]
    while t < tmax:
        for s in range(ns):
            hh = h * seq[s]
            T = 0.5 * (m0 * (v0x * v0x + v0y * v0y) + m1 * (v1x * v1x + v1y * v1y) + m2 * (v2x * v2x + v2y * v2y))
            dt = 0.5 * hh / (T + B)
            q0x += dt * v0x
            q0y += dt * v0y
            q1x += dt * v1x
            q1y += dt * v1y
            q2x += dt * v2x
            q2y += dt * v2y
            t += dt
            dx01 = q0x - q1x
            dy01 = q0y - q1y
            r01s = dx01 * dx01 + dy01 * dy01
            r01 = np.sqrt(r01s)
            dx02 = q0x - q2x
            dy02 = q0y - q2y
            r02s = dx02 * dx02 + dy02 * dy02
            r02 = np.sqrt(r02s)
            dx12 = q1x - q2x
            dy12 = q1y - q2y
            r12s = dx12 * dx12 + dy12 * dy12
            r12 = np.sqrt(r12s)
            U = m0 * m1 / r01 + m0 * m2 / r02 + m1 * m2 / r12
            dtk = hh / U
            f01 = dtk / (r01s * r01)
            f02 = dtk / (r02s * r02)
            f12 = dtk / (r12s * r12)
            v0x -= (m1 * f01 * dx01 + m2 * f02 * dx02)
            v0y -= (m1 * f01 * dy01 + m2 * f02 * dy02)
            v1x += (m0 * f01 * dx01 - m2 * f12 * dx12)
            v1y += (m0 * f01 * dy01 - m2 * f12 * dy12)
            v2x += (m0 * f02 * dx02 + m1 * f12 * dx12)
            v2y += (m0 * f02 * dy02 + m1 * f12 * dy12)
            T = 0.5 * (m0 * (v0x * v0x + v0y * v0y) + m1 * (v1x * v1x + v1y * v1y) + m2 * (v2x * v2x + v2y * v2y))
            dt = 0.5 * hh / (T + B)
            q0x += dt * v0x
            q0y += dt * v0y
            q1x += dt * v1x
            q1y += dt * v1y
            q2x += dt * v2x
            q2y += dt * v2y
            t += dt
        nst += 1
        if (nst & 31) == 0:
            for i in range(3):
                if i == 0:
                    mi, mj, mk = m0, m1, m2
                    qix, qiy, qjx, qjy, qkx, qky = q0x, q0y, q1x, q1y, q2x, q2y
                    vix, viy, vjx, vjy, vkx, vky = v0x, v0y, v1x, v1y, v2x, v2y
                elif i == 1:
                    mi, mj, mk = m1, m0, m2
                    qix, qiy, qjx, qjy, qkx, qky = q1x, q1y, q0x, q0y, q2x, q2y
                    vix, viy, vjx, vjy, vkx, vky = v1x, v1y, v0x, v0y, v2x, v2y
                else:
                    mi, mj, mk = m2, m0, m1
                    qix, qiy, qjx, qjy, qkx, qky = q2x, q2y, q0x, q0y, q1x, q1y
                    vix, viy, vjx, vjy, vkx, vky = v2x, v2y, v0x, v0y, v1x, v1y
                M = mj + mk
                cx = (mj * qjx + mk * qkx) / M
                cy = (mj * qjy + mk * qky) / M
                cvx = (mj * vjx + mk * vkx) / M
                cvy = (mj * vjy + mk * vky) / M
                rx = qix - cx
                ry = qiy - cy
                vx = vix - cvx
                vy = viy - cvy
                r = np.sqrt(rx * rx + ry * ry)
                d = np.sqrt((qjx - qkx) ** 2 + (qjy - qky) ** 2)
                if r > 10.0 and r > 5.0 * d and rx * vx + ry * vy > 0.0:
                    mu = mi * M / (mi + M)
                    e = 0.5 * mu * (vx * vx + vy * vy) - mi * M / r
                    if e > 0.0:
                        T = 0.5 * (m0 * (v0x * v0x + v0y * v0y) + m1 * (v1x * v1x + v1y * v1y)
                                   + m2 * (v2x * v2x + v2y * v2y))
                        U = (m0 * m1 / np.sqrt((q0x - q1x) ** 2 + (q0y - q1y) ** 2)
                             + m0 * m2 / np.sqrt((q0x - q2x) ** 2 + (q0y - q2y) ** 2)
                             + m1 * m2 / np.sqrt((q1x - q2x) ** 2 + (q1y - q2y) ** 2))
                        return i, t, nst, abs((T - U + B) / B)
    T = 0.5 * (m0 * (v0x * v0x + v0y * v0y) + m1 * (v1x * v1x + v1y * v1y) + m2 * (v2x * v2x + v2y * v2y))
    U = (m0 * m1 / np.sqrt((q0x - q1x) ** 2 + (q0y - q1y) ** 2) + m0 * m2 / np.sqrt((q0x - q2x) ** 2 + (q0y - q2y) ** 2)
         + m1 * m2 / np.sqrt((q1x - q2x) ** 2 + (q1y - q2y) ** 2))
    return -1, t, nst, abs((T - U + B) / B)


@nb.njit(parallel=True, cache=True)
def fate_map(xs, ys, h, tmax, seq):
    ny, nx = ys.shape[0], xs.shape[0]
    who = np.empty((ny, nx), np.int8)
    tt = np.empty((ny, nx))
    st = np.empty((ny, nx), np.int64)
    de = np.empty((ny, nx))
    for k in nb.prange(ny * nx):
        iy = k // nx
        ix = k % nx
        w, t, n, e = fate(xs[ix], ys[iy], h, tmax, seq)
        who[iy, ix] = w
        tt[iy, ix] = t
        st[iy, ix] = n
        de[iy, ix] = e
    return who, tt, st, de


def run_pass(work, name):
    h = {"A": H_A, "B": H_B}[name]
    xs, ys = grid()
    fate(1.0, 3.0, h, 1.0, SEQ6)                    # compile
    nb.set_parallel_chunksize(8)                    # dynamic scheduling: universes differ in cost a hundredfold
    t0 = time.time()
    rows = []
    # in bands of rows, so a long run shows progress and a killed one loses little
    band = 30
    for r0 in range(0, NY, band):
        part = f"{work}/pass_{name}_rows{r0:03d}.npz"
        if os.path.exists(part):
            rows.append(dict(np.load(part)))
            continue
        who, tt, st, de = fate_map(xs, ys[r0:r0 + band], h, T_MAX, SEQ6)
        np.savez(part, who=who, tt=tt, st=st, de=de)
        rows.append(dict(who=who, tt=tt, st=st, de=de))
        print(f"pass {name}: rows {r0}-{r0 + band - 1} done, {time.time() - t0:.0f}s", flush=True)
    out = {k: np.concatenate([r[k] for r in rows], 0) for k in ("who", "tt", "st", "de")}
    np.savez(f"{work}/pass_{name}.npz", xs=xs, ys=ys, h=h, tmax=T_MAX, **out)
    for r0 in range(0, NY, band):
        os.remove(f"{work}/pass_{name}_rows{r0:03d}.npz")
    w = out["who"]
    print(f"pass {name} (h = {h}) done in {time.time() - t0:.0f}s: sun 3 {np.mean(w == 0):.3%}, sun 4 "
          f"{np.mean(w == 1):.3%}, sun 5 {np.mean(w == 2):.3%}, none {np.mean(w < 0):.3%}", flush=True)


@nb.njit(parallel=True, cache=True)
def fate_points(px, py, h, tmax, seq):
    """fate() for a list of starting points (sun 3 at (px[k], py[k]))."""
    n = px.shape[0]
    who = np.empty(n, np.int8)
    tt = np.empty(n)
    st = np.empty(n, np.int64)
    de = np.empty(n)
    for k in nb.prange(n):
        w, t, s, e = fate(px[k], py[k], h, tmax, seq)
        who[k] = w
        tt[k] = t
        st[k] = s
        de[k] = e
    return who, tt, st, de


def fine_indices():
    rng = np.random.default_rng(FINE_SEED)
    return np.sort(rng.choice(NX * NY, FINE_N, replace=False))


def run_fine(work):
    """A random sample of FINE_N map universes rerun at the steps H_FINE (10 times finer than the map's), with the same
    escape test, the same t_max and the same energy gate. Cached in <work>/fine_sample.npz."""
    fp = f"{work}/fine_sample.npz"
    if os.path.exists(fp):
        d = dict(np.load(fp))
        assert np.array_equal(d["idx"], fine_indices()) and tuple(d["h"]) == H_FINE
        return d
    idx = fine_indices()
    xs, ys = grid()
    iy, ix = np.divmod(idx, NX)
    px, py = xs[ix].copy(), ys[iy].copy()
    fate(1.0, 3.0, 0.1, 1.0, SEQ6)
    nb.set_parallel_chunksize(2)
    out = dict(idx=idx, h=np.array(H_FINE))
    for k, h in enumerate(H_FINE):
        t0 = time.time()
        w, t, s, e = fate_points(px, py, h, T_MAX, SEQ6)
        out.update({f"w{k}": w, f"t{k}": t, f"s{k}": s, f"d{k}": e})
        print(f"fine sample, h = {h}: {FINE_N} universes in {time.time() - t0:.0f}s", flush=True)
    np.savez(fp, **out)
    return out


def run_test(work):
    """The 108 x 90 test of the production window, both passes."""
    xs = np.linspace(X_LO, X_HI, 108)
    ys = np.linspace(Y_TOP, -6.83, 90)
    fate(1.0, 3.0, 0.1, 1.0, SEQ6)
    nb.set_parallel_chunksize(8)
    res = {}
    for name, h in (("A", H_A), ("B", H_B)):
        t0 = time.time()
        who, tt, st, de = fate_map(xs, ys, h, T_MAX, SEQ6)
        dt = time.time() - t0
        res[name] = (who, tt, st, de)
        print(f"test pass {name}: {dt:.1f}s, {dt * 4 / who.size * 1000:.2f} ms per universe per core", flush=True)
    np.savez(f"{work}/test108.npz", xs=xs, ys=ys, wA=res["A"][0], tA=res["A"][1], dA=res["A"][3],
             wB=res["B"][0], tB=res["B"][1], dB=res["B"][3])
    c = classify(res["A"][0], res["A"][1], res["A"][3], res["B"][0], res["B"][1], res["B"][3])
    n = c.size
    print("  test classes: " + ", ".join(f"{lab} {np.sum(c == k) / n:.1%}" for k, lab in enumerate(CLASS_NAMES)))


# ------------------------------------------------------------------ the hero kernel (every step stored)

@nb.njit(cache=True, fastmath=False)
def trace(x3, y3, h, tmax, seq, nmax):
    """The same integrator, storing (t, q, v) after every composed step, and recording the first step at which the
    escape test (checked every 32 steps, as in fate) is met; the run continues to tmax regardless."""
    m = np.array([3.0, 4.0, 5.0])
    q = np.array([[x3, y3], [-2.0, -1.0], [1.0, -1.0]])
    v = np.zeros((3, 2))
    B = 0.0
    for i in range(3):
        for j in range(i + 1, 3):
            B += m[i] * m[j] / np.sqrt((q[i, 0] - q[j, 0]) ** 2 + (q[i, 1] - q[j, 1]) ** 2)
    out = np.empty((nmax, 13))
    out[0, 0] = 0.0
    for i in range(3):
        out[0, 1 + 2 * i] = q[i, 0]
        out[0, 2 + 2 * i] = q[i, 1]
        out[0, 7 + 2 * i] = 0.0
        out[0, 8 + 2 * i] = 0.0
    t = 0.0
    k = 1
    esc_who, esc_k = -1, -1
    a = np.zeros((3, 2))
    while t < tmax and k < nmax:
        for s in range(seq.shape[0]):
            hh = h * seq[s]
            T = 0.0
            for i in range(3):
                T += 0.5 * m[i] * (v[i, 0] ** 2 + v[i, 1] ** 2)
            dt = 0.5 * hh / (T + B)
            for i in range(3):
                q[i, 0] += dt * v[i, 0]
                q[i, 1] += dt * v[i, 1]
            t += dt
            U = 0.0
            a[:, :] = 0.0
            for i in range(3):
                for j in range(i + 1, 3):
                    dx = q[i, 0] - q[j, 0]
                    dy = q[i, 1] - q[j, 1]
                    r2 = dx * dx + dy * dy
                    r = np.sqrt(r2)
                    U += m[i] * m[j] / r
                    f = 1.0 / (r2 * r)
                    a[i, 0] -= m[j] * dx * f
                    a[i, 1] -= m[j] * dy * f
                    a[j, 0] += m[i] * dx * f
                    a[j, 1] += m[i] * dy * f
            for i in range(3):
                v[i, 0] += (hh / U) * a[i, 0]
                v[i, 1] += (hh / U) * a[i, 1]
            T = 0.0
            for i in range(3):
                T += 0.5 * m[i] * (v[i, 0] ** 2 + v[i, 1] ** 2)
            dt = 0.5 * hh / (T + B)
            for i in range(3):
                q[i, 0] += dt * v[i, 0]
                q[i, 1] += dt * v[i, 1]
            t += dt
        out[k, 0] = t
        for i in range(3):
            out[k, 1 + 2 * i] = q[i, 0]
            out[k, 2 + 2 * i] = q[i, 1]
            out[k, 7 + 2 * i] = v[i, 0]
            out[k, 8 + 2 * i] = v[i, 1]
        if esc_who < 0 and (k & 31) == 0:
            w = escape_test(q, v, m)
            if w >= 0:
                esc_who, esc_k = w, k
        k += 1
    return out[:k], esc_who, esc_k


@nb.njit(cache=True)
def escape_test(q, v, m):
    """The escape test of fate(), for arrays (same order: sun 3, then 4, then 5)."""
    for i in range(3):
        j, kk = (1, 2) if i == 0 else ((0, 2) if i == 1 else (0, 1))
        M = m[j] + m[kk]
        cx = (m[j] * q[j, 0] + m[kk] * q[kk, 0]) / M
        cy = (m[j] * q[j, 1] + m[kk] * q[kk, 1]) / M
        cvx = (m[j] * v[j, 0] + m[kk] * v[kk, 0]) / M
        cvy = (m[j] * v[j, 1] + m[kk] * v[kk, 1]) / M
        rx = q[i, 0] - cx
        ry = q[i, 1] - cy
        vx = v[i, 0] - cvx
        vy = v[i, 1] - cvy
        r = np.sqrt(rx * rx + ry * ry)
        d = np.sqrt((q[j, 0] - q[kk, 0]) ** 2 + (q[j, 1] - q[kk, 1]) ** 2)
        if r > R_ESC and r > K_ESC * d and rx * vx + ry * vy > 0.0:
            mu = m[i] * M / (m[i] + M)
            if 0.5 * mu * (vx * vx + vy * vy) - m[i] * M / r > 0.0:
                return i
    return -1


PAIRS = ((0, 1), (0, 2), (1, 2))


def energy(tr):
    m = np.array(MASS)
    q = tr[:, 1:7].reshape(-1, 3, 2)
    v = tr[:, 7:13].reshape(-1, 3, 2)
    T = 0.5 * np.sum(m[None, :] * np.sum(v ** 2, axis=2), axis=1)
    U = sum(m[i] * m[j] / np.linalg.norm(q[:, i] - q[:, j], axis=1) for i, j in PAIRS)
    return T - U


def close_passes(tt, q):
    """Every pair-distance minimum below CLOSE: one per excursion below CLOSE (asserted to have a single minimum),
    refined by a parabola through the three samples around the lowest one."""
    ev = []
    for p, (i, j) in enumerate(PAIRS):
        r = np.linalg.norm(q[:, i] - q[:, j], axis=1)
        below = r < CLOSE
        edges = np.flatnonzero(np.diff(below.astype(np.int8)))
        starts = list(edges[below[edges + 1]] + 1)
        ends = list(edges[~below[edges + 1]] + 1)
        if below[0]:
            starts = [0] + starts
        if below[-1]:
            ends = ends + [len(r)]
        assert len(starts) == len(ends)
        for s0, s1 in zip(starts, ends):
            seg = r[s0:s1]
            k = s0 + int(np.argmin(seg))
            inner = seg[1:-1]
            n_min = int(np.sum((inner < seg[:-2]) & (inner < seg[2:])))
            assert n_min <= 1, (p, s0, n_min)
            if k == 0 or k == len(r) - 1:
                continue                                          # a run cut by the ends of the trace
            # refine in time with the parabola through (t, r^2) at k-1, k, k+1
            x = tt[k - 1:k + 2]
            y = r[k - 1:k + 2] ** 2
            c = np.polyfit(x - x[1], y, 2)
            tm = x[1] - c[1] / (2 * c[0]) if c[0] > 0 else x[1]
            dm = math.sqrt(max(np.polyval(c, tm - x[1]), 0.0)) if c[0] > 0 else r[k]
            ev.append((float(tm), p, float(min(dm, r[k])), float(r[k]), int(k)))
    ev.sort()
    return ev


def kepler(q, v, i, j):
    """Osculating orbit of suns i and j: semi-major axis, eccentricity, period."""
    m = np.array(MASS)
    mu = m[i] + m[j]
    r = q[j] - q[i]
    w = v[j] - v[i]
    rn = float(np.hypot(*r))
    eps = 0.5 * float(w @ w) - mu / rn
    a = -mu / (2 * eps)
    hz = float(r[0] * w[1] - r[1] * w[0])
    e = math.sqrt(max(0.0, 1 + 2 * eps * hz * hz / (mu * mu)))
    return a, e, 2 * math.pi * math.sqrt(a ** 3 / mu)


def hero_run(x3, label):
    """One universe at h = 0.01 to t = 80 with every step stored, and the facts drawn from it."""
    t0 = time.time()
    tr, who, k_esc = trace(x3, START[0][1], H_HERO, T_HERO, SEQ6, 2_000_000)
    assert tr[-1, 0] >= T_HERO and len(tr) < 2_000_000
    tt = tr[:, 0]
    q = tr[:, 1:7].reshape(-1, 3, 2)
    v = tr[:, 7:13].reshape(-1, 3, 2)
    E = energy(tr)
    de = float(np.max(np.abs(E - E[0]) / abs(E[0])))
    ev = close_passes(tt, q)
    m = np.array(MASS)
    j, kk = [p for p in range(3) if p != who]
    a, e, P = kepler(q[-1], v[-1], j, kk)
    # the pair's osculating eccentricity at every step from the ejection to the end (the escaper still pulls a little)
    e_after = [kepler(q[s], v[s], j, kk)[1] for s in range(k_esc, len(tr))]
    # the escaper relative to the pair's centre of mass, at the end of the trace
    M = m[j] + m[kk]
    c = (m[j] * q[-1, j] + m[kk] * q[-1, kk]) / M
    cv = (m[j] * v[-1, j] + m[kk] * v[-1, kk]) / M
    rr = q[-1, who] - c
    vv = v[-1, who] - cv
    mu = m[who] * M / (m[who] + M)
    eps = 0.5 * mu * float(vv @ vv) - m[who] * M / float(np.hypot(*rr))
    r_com = np.linalg.norm(q[:, who], axis=1)                     # distance from the centre of mass of all three
    last3 = float(tt[np.flatnonzero(r_com < 3.0)[-1]])
    res = dict(x3=x3, h=H_HERO, t_end=float(tt[-1]), steps=int(len(tr) - 1), energy_err=de,
               escape=dict(who=int(who), sun=int(MASS[who]), t=float(tt[k_esc]), step=int(k_esc)),
               close=[dict(t=t_, pair=[int(MASS[PAIRS[p][0]]), int(MASS[PAIRS[p][1]])], d=d_, d_sample=ds, k=k_)
                      for t_, p, d_, ds, k_ in ev],
               pair=dict(suns=[int(MASS[j]), int(MASS[kk])], a=a, e=e, P=P, at=float(tt[-1]),
                         e_after_min=float(min(e_after)), e_after_max=float(max(e_after))),
               escaper=dict(dist=float(np.hypot(*rr)), speed=float(np.hypot(*vv)), v_inf=math.sqrt(2 * eps / mu),
                            energy=eps),
               last_within_3=last3)
    print(f"{label}: {len(tr):,} steps in {time.time() - t0:.1f}s, |dE/E| max {de:.1e}, sun {res['escape']['sun']} out "
          f"at t = {res['escape']['t']:.4f}, {len(ev)} close passes, pair a {a:.4f} e {e:.5f} P {P:.4f}", flush=True)
    return tr, res


def thin(tr, ds=0.01, dt=0.05, keep=()):
    """Keep a step whenever any sun has moved more than ds since the last kept step, or dt has passed, plus the
    steps in keep (the close-pass minima), the first and the last."""
    q = tr[:, 1:7]
    keep_set = set(int(k) for k in keep)
    idx = [0]
    last = 0
    for k in range(1, len(tr)):
        if (k in keep_set or tr[k, 0] - tr[last, 0] > dt
                or np.max(np.abs(q[k] - q[last])) > ds or k == len(tr) - 1):
            idx.append(k)
            last = k
    return np.array(idx)


def separation(trA, trB, tg):
    """The largest distance between corresponding suns of two runs, on the time grid tg."""
    qa = np.stack([np.interp(tg, trA[:, 0], trA[:, c]) for c in range(1, 7)], 1).reshape(-1, 3, 2)
    qb = np.stack([np.interp(tg, trB[:, 0], trB[:, c]) for c in range(1, 7)], 1).reshape(-1, 3, 2)
    return np.max(np.linalg.norm(qa - qb, axis=2), axis=1)


# ------------------------------------------------------------------ an independent check: DOP853 in physical time

_M = np.array(MASS)


@nb.njit(cache=True)
def _rhs(t, y):
    """Newton's equations for y = (positions, velocities), physical time."""
    out = np.empty(12)
    out[:6] = y[6:]
    acc = np.zeros(6)
    for i in range(3):
        for j in range(i + 1, 3):
            dx = y[2 * i] - y[2 * j]
            dy = y[2 * i + 1] - y[2 * j + 1]
            r2 = dx * dx + dy * dy
            f = 1.0 / (r2 * np.sqrt(r2))
            acc[2 * i] -= _M[j] * dx * f
            acc[2 * i + 1] -= _M[j] * dy * f
            acc[2 * j] += _M[i] * dx * f
            acc[2 * j + 1] += _M[i] * dy * f
    out[6:] = acc
    return out


def dop853_check(x3, t_end):
    """Integrate the same universe with scipy's adaptive DOP853 (8th order Runge-Kutta, physical time, rtol 1e-13)
    and report the close passes (pair minima found as roots of r.v), the first time the escape test is met (checked
    on a 0.005 grid of the dense output) and the final pair's orbit."""
    from scipy.integrate import solve_ivp
    m = np.array(MASS)
    rhs = _rhs

    def ev_factory(i, j):
        def ev(t, y):
            dx, dy = y[2 * i] - y[2 * j], y[2 * i + 1] - y[2 * j + 1]
            return dx * (y[6 + 2 * i] - y[6 + 2 * j]) + dy * (y[7 + 2 * i] - y[7 + 2 * j])
        ev.direction = 1.0
        return ev

    y0 = np.zeros(12)
    y0[:6] = [x3, START[0][1], *START[1], *START[2]]
    t0 = time.time()
    sol = solve_ivp(rhs, (0.0, t_end), y0, method="DOP853", rtol=1e-13, atol=1e-13, dense_output=True,
                    events=[ev_factory(i, j) for i, j in PAIRS])
    assert sol.status == 0, sol.message
    close = []
    for p, (i, j) in enumerate(PAIRS):
        for te, ye in zip(sol.t_events[p], sol.y_events[p]):
            d = math.hypot(ye[2 * i] - ye[2 * j], ye[2 * i + 1] - ye[2 * j + 1])
            if d < CLOSE:
                close.append((float(te), p, d))
    close.sort()
    tg = np.arange(0.0, t_end, 0.005)
    Y = sol.sol(tg)
    who, t_esc = -1, None
    for k in range(len(tg)):
        w = escape_test(Y[:6, k].reshape(3, 2).copy(), Y[6:, k].reshape(3, 2).copy(), m)
        if w >= 0:
            who, t_esc = w, float(tg[k])
            break
    qf = sol.y[:6, -1].reshape(3, 2)
    vf = sol.y[6:, -1].reshape(3, 2)
    jj, kk = [p for p in range(3) if p != who]
    a, e, P = kepler(qf, vf, jj, kk)
    T = 0.5 * np.sum(m * np.sum(vf ** 2, axis=1))
    U = sum(m[i] * m[j] / np.hypot(*(qf[i] - qf[j])) for i, j in PAIRS)
    U0 = sum(m[i] * m[j] / np.hypot(*(y0[2 * i:2 * i + 2] - y0[2 * j:2 * j + 2])) for i, j in PAIRS)
    print(f"DOP853 x3 = {x3}: {sol.t.size:,} steps, {time.time() - t0:.0f}s, {len(close)} close passes, sun "
          f"{MASS[who] if who >= 0 else '-'} out at {t_esc}, pair e {e:.5f}, |dE/E| {abs((T - U + U0) / U0):.1e}",
          flush=True)
    return dict(close=close, who=who, t_esc=t_esc, a=a, e=e, P=P, steps=int(sol.t.size),
                energy_err=float(abs((T - U + U0) / U0)), sol=sol)


# ------------------------------------------------------------------ classification

CLASS_NAMES = ("sun 3 out", "sun 4 out", "sun 5 out", "can't call", "still dancing")


def classify(wA, tA, dA, wB, tB, dB):
    """0, 1, 2: both runs throw out sun 3, 4, 5 and both pass the energy gate; 3: can't call; 4: still dancing."""
    c = np.full(wA.shape, 3, np.int8)
    both = (wA >= 0) & (wB >= 0)
    ok = both & (wA == wB) & (dA < E_GATE) & (dB < E_GATE)
    c[ok] = wA[ok]
    c[~both] = 4
    return c


def tenths(counts):
    """Percentages to 0.1 that sum to exactly 100.0: ordinary rounding, checked; if it misses, the largest-remainder
    rule (each value then moves by at most 0.1 from its ordinary rounding)."""
    n = sum(counts)
    units = [1000 * c / n for c in counts]
    plain = [int(math.floor(u + 0.5)) for u in units]
    if sum(plain) == 1000:
        return [p / 10 for p in plain], False
    base = [int(math.floor(u)) for u in units]
    order = sorted(range(len(units)), key=lambda k: -(units[k] - base[k]))
    for k in order[:1000 - sum(base)]:
        base[k] += 1
    assert sum(base) == 1000 and all(abs(b - p) <= 1 for b, p in zip(base, plain))
    return [b / 10 for b in base], True


def main(out, dev=False):
    work = os.path.dirname(os.path.abspath(out))
    t_start = time.time()
    facts = dict(model="Newtonian point masses in 2-D, G = 1, no radii, no collisions", masses=list(MASS),
                 start=[list(p) for p in START], nudge=NUDGE, close_below=CLOSE, hero_t_end=T_HERO,
                 integrator="logarithmic-Hamiltonian leapfrog, Yoshida 6th-order composition, fixed fictitious step",
                 escape_test=dict(every_steps=CHECK, r_min=R_ESC, k_sep=K_ESC, moving_away=True, positive_energy=True))

    # ---- (1) the hero and the nudged universe, every step stored
    trH, rH = hero_run(START[0][0], "hero")
    trN, rN = hero_run(START[0][0] + NUDGE, "nudged")
    E = energy(trH[[0, -1]])
    rH["energy_err_end"] = float(abs((E[1] - E[0]) / E[0]))
    E = energy(trN[[0, -1]])
    rN["energy_err_end"] = float(abs((E[1] - E[0]) / E[0]))
    cl = rH["close"]
    best = min(cl, key=lambda c: c["d"])
    rH["n_close"] = len(cl)
    rH["n_close_below_001"] = sum(c["d"] < 0.01 for c in cl)
    rH["n_close_before_escape"] = sum(c["t"] <= rH["escape"]["t"] for c in cl)
    rH["closest"] = best
    tg = np.arange(0.0, T_HERO, 0.001)
    sep = separation(trH, trN, tg)
    split = {str(th): float(tg[np.argmax(sep > th)]) for th in (0.001, 0.01, 0.05, 0.1, 0.5)}
    # the values the reel was planned around (an earlier run of the same method), reproduced here
    assert rH["escape"]["sun"] == 3 and f"{rH['escape']['t']:.2f}" == "62.45"
    assert rH["n_close"] == 40 and rH["n_close_below_001"] == 28
    assert best["pair"] == [4, 5] and f"{best['d']:.6f}" == "0.000414" and f"{best['t']:.2f}" == "15.83"
    assert f"{rH['last_within_3']:.2f}" == "60.36"
    p = rH["pair"]
    assert p["suns"] == [4, 5] and (f"{p['a']:.3f}", f"{p['e']:.4f}", f"{p['P']:.3f}") == ("0.552", "0.9887", "0.860")
    # the kit: "it stays between 0.9886 and 0.9887 from the ejection to t = 80"
    assert 0.9886 <= p["e_after_min"] <= p["e"] <= p["e_after_max"] < 0.9887 + 5e-5, (p["e_after_min"], p["e_after_max"])
    assert (f"{p['e_after_min']:.4f}", f"{p['e_after_max']:.4f}") == ("0.9886", "0.9887")
    assert f"{rH['escaper']['speed']:.2f}" == "2.27" and rH["energy_err_end"] < 1e-11
    assert rN["escape"]["sun"] == 4 and f"{rN['escape']['t']:.2f}" == "56.36"
    assert f"{split['0.001']:.1f}" == "8.8" and f"{split['0.05']:.1f}" == "40.2"

    # ---- the same two universes at other step sizes (the map's two, and half the hero's)
    steps = {}
    for name, x3 in (("hero", START[0][0]), ("nudged", START[0][0] + NUDGE)):
        steps[name] = {}
        for h in (0.1, 0.05, 0.02, 0.01, 0.005):
            w, t, n, de = fate(x3, START[0][1], h, T_MAX, SEQ6)
            steps[name][str(h)] = dict(sun=int(MASS[w]) if w >= 0 else None, t=float(t), steps=int(n), energy_err=float(de))
    assert all(v["sun"] == 3 for v in steps["hero"].values()) and all(v["sun"] == 4 for v in steps["nudged"].values())
    # fate (scalar) and trace (arrays) are two codings of the same method: their rounding differs, so they meet the
    # escape test at the same step with times a few 1e-5 apart (chaos amplifies the last bits)
    for name, rr in (("hero", rH), ("nudged", rN)):
        assert steps[name]["0.01"]["steps"] == rr["escape"]["step"]
        assert abs(steps[name]["0.01"]["t"] - rr["escape"]["t"]) < 1e-3
    assert f"{steps['hero']['0.1']['t']:.2f}" == "62.62" and f"{steps['hero']['0.05']['t']:.2f}" == "62.45"
    assert f"{steps['nudged']['0.02']['t']:.2f}" == "56.36"

    # ---- smaller and larger nudges (h = 0.01, checked at 0.005)
    sweep = []
    for k in range(1, 13):
        for sgn in (1, -1):
            row = dict(nudge=sgn * 10.0 ** -k)
            for h in (0.01, 0.005):
                w, t, n, de = fate(START[0][0] + sgn * 10.0 ** -k, START[0][1], h, T_MAX, SEQ6)
                row[str(h)] = dict(sun=int(MASS[w]) if w >= 0 else None, t=float(t))
            sweep.append(row)
    tiny = [r for r in sweep if abs(r["nudge"]) <= 1e-7]
    assert all(r[h]["sun"] == 3 and 61.0 < r[h]["t"] < 64.0 for r in tiny for h in ("0.01", "0.005"))
    # from 1e-6 to 0.01 every nudge changes the outcome: another sun, sun 3 at a time more than 1 away from the
    # original's, or the two steps disagree (one of them may still be dancing at t = 300)
    t_h = rH["escape"]["t"]
    mid = [r for r in sweep if 1e-6 <= abs(r["nudge"]) <= 1e-2]
    assert len(mid) == 10
    for r in mid:
        s1, s2 = r["0.01"]["sun"], r["0.005"]["sun"]
        assert s1 != s2 or s1 != 3 or min(abs(r[h]["t"] - t_h) for h in ("0.01", "0.005")) > 1.0, r
    # the three starts of the story with the middle Yoshida coefficient computed instead of printed: the story run
    # and the +0.0001 twin keep their outcomes; -0.0001 rests on the last digits
    coef = {}
    for name, x3 in (("hero", START[0][0]), ("nudged", START[0][0] + NUDGE), ("minus", START[0][0] - NUDGE)):
        coef[name] = {}
        for h in (0.01, 0.005):
            w, t, n, de = fate(x3, START[0][1], h, T_MAX, SEQ6_F)
            coef[name][str(h)] = dict(sun=int(MASS[w]) if w >= 0 else None, t=float(t), energy_err=float(de))
    for h in ("0.01", "0.005"):
        assert coef["hero"][h]["sun"] == 3 and abs(coef["hero"][h]["t"] - steps["hero"][h]["t"]) < 1e-2
        assert coef["nudged"][h]["sun"] == 4 and abs(coef["nudged"][h]["t"] - steps["nudged"][h]["t"]) < 1e-2
    minus = next(r for r in sweep if r["nudge"] == -NUDGE)
    assert minus["0.01"]["sun"] != minus["0.005"]["sun"]                      # the two steps disagree ...
    assert any(coef["minus"][h]["sun"] != minus[h]["sun"] for h in ("0.01", "0.005"))   # ... and so do the digits
    assert all(v["t"] > 120.0 for v in list(coef["minus"].values()) + [minus["0.01"], minus["0.005"]])

    # ---- second methods. (a) DOP853, adaptive Runge-Kutta in physical time (no regularisation): its energy error
    # stays near 1e-9 through the near-collisions, so it is a check on the close passes before the ejection and on
    # who is thrown out, not on the final pair's fourth digit. (b) The same regularised leapfrog composed to 4th
    # order instead of 6th (Yoshida's triple jump) at h = 0.002: a check on everything, the final pair included.
    chk = {}
    for name, x3, rr in (("hero", START[0][0], rH), ("nudged", START[0][0] + NUDGE, rN)):
        d = dop853_check(x3, T_HERO)
        d.pop("sol")
        t_cut = rr["escape"]["t"] - 8.0
        ours = [(c["t"], c["d"]) for c in rr["close"] if c["t"] < t_cut]
        theirs = [(c[0], c[2]) for c in d["close"] if c[0] < t_cut]
        d["t_cut"] = t_cut
        d["n_close_before_cut"] = len(theirs)
        assert len(theirs) == len(ours), (name, len(theirs), len(ours))
        d["max_dt_close"] = max(abs(a[0] - b[0]) for a, b in zip(ours, theirs))
        d["max_rel_dd_close"] = max(abs(a[1] - b[1]) / a[1] for a, b in zip(ours, theirs))
        d["close"] = [list(c) for c in d["close"]]
        tr4, w4, k4 = trace(x3, START[0][1], 0.002, T_HERO, SEQ4, 4_000_000)
        q4 = tr4[:, 1:7].reshape(-1, 3, 2)
        v4 = tr4[:, 7:13].reshape(-1, 3, 2)
        ev4 = close_passes(tr4[:, 0], q4)
        jj, kk = [s for s in range(3) if s != w4]
        a4, e4, P4 = kepler(q4[-1], v4[-1], jj, kk)
        d["comp4"] = dict(h=0.002, sun=int(MASS[w4]), t_esc=float(tr4[k4, 0]), a=a4, e=e4, P=P4, n_close=len(ev4),
                          n_below_001=sum(c[2] < 0.01 for c in ev4),
                          n_before_escape=sum(c[0] <= tr4[k4, 0] for c in ev4),
                          closest=min(ev4, key=lambda c: c[2])[2])
        del tr4, q4, v4
        chk[name] = d
    hb = min(chk["hero"]["close"], key=lambda c: c[2])
    assert abs(hb[0] - best["t"]) < 1e-4 and abs(hb[2] / best["d"] - 1) < 1e-4        # 0.000414 at t = 15.83
    assert chk["hero"]["who"] == 0 and abs(chk["hero"]["t_esc"] - rH["escape"]["t"]) < 0.1
    assert chk["nudged"]["who"] == 1 and abs(chk["nudged"]["t_esc"] - rN["escape"]["t"]) < 0.1
    assert chk["hero"]["max_dt_close"] < 1e-3 and chk["nudged"]["max_dt_close"] < 1e-3
    c4 = chk["hero"]["comp4"]
    assert c4["sun"] == 3 and abs(c4["t_esc"] - rH["escape"]["t"]) < 0.01
    assert (c4["n_close"], c4["n_below_001"], c4["n_before_escape"]) == (40, 28, rH["n_close_before_escape"]) == \
        (rH["n_close"], rH["n_close_below_001"], 20)
    assert f"{c4['e']:.3f}" == f"{p['e']:.3f}" == "0.989" and abs(c4["a"] - p["a"]) < 1e-3
    assert chk["nudged"]["comp4"]["sun"] == 4 and abs(chk["nudged"]["comp4"]["t_esc"] - rN["escape"]["t"]) < 0.01

    # ---- (2) the map: two passes, classified
    xs, ys = grid()
    if dev:                                         # scene development only: the 108 x 90 test, blown up 5 x
        d = np.load(f"{work}/test108.npz")

        def up(a):
            return np.repeat(np.repeat(a, 5, 0), 5, 1)
        A = dict(who=up(d["wA"]), tt=up(d["tA"]), de=up(d["dA"]), st=np.zeros((NY, NX)))
        B = dict(who=up(d["wB"]), tt=up(d["tB"]), de=up(d["dB"]), st=np.zeros((NY, NX)))
    else:
        passes = {}
        for name in ("A", "B"):
            fp = f"{work}/pass_{name}.npz"
            if not os.path.exists(fp):
                run_pass(work, name)
            passes[name] = np.load(fp)
        A, B = passes["A"], passes["B"]
        assert np.array_equal(A["xs"], xs) and np.array_equal(B["ys"], ys)
        assert float(A["h"]) == H_A and float(B["h"]) == H_B and float(A["tmax"]) == T_MAX
    wA, tA, dA = A["who"], A["tt"], A["de"]
    wB, tB, dB = B["who"], B["tt"], B["de"]
    # the parallel passes are deterministic: re-run a sample of universes one at a time
    rng = np.random.default_rng(78)
    sample = rng.choice(NX * NY, 0 if dev else 200, replace=False)
    for k in sample:
        iy, ix = divmod(int(k), NX)
        for h, w_, t_ in ((H_A, wA, tA), (H_B, wB, tB)):
            w, t, n, de = fate(xs[ix], ys[iy], h, T_MAX, SEQ6)
            assert w == w_[iy, ix] and t == t_[iy, ix], (iy, ix, h)
    cls = classify(wA, tA, dA, wB, tB, dB)
    N = NX * NY
    counts = [int(np.sum(cls == k)) for k in range(5)]
    assert sum(counts) == N == 243_000
    # a second count of the same classes, written out longhand
    both = (wA >= 0) & (wB >= 0)
    gate = (dA < E_GATE) & (dB < E_GATE)
    assert counts[4] == int(np.sum(~both))
    assert counts[3] == int(np.sum(both & ((wA != wB) | ~gate)))
    for s in range(3):
        assert counts[s] == int(np.sum((wA == s) & (wB == s) & gate))
    pct, adjusted = tenths(counts)
    assert abs(sum(pct) - 100.0) < 1e-9
    called = sum(counts[:3])
    # quick and slow ejections: both runs throw a sun out, pass A before / after t = 30
    quick = both & (tA < QUICK)
    slow = both & (tA >= QUICK)
    agree = dict(
        quick_t=QUICK, quick_n=int(quick.sum()), slow_n=int(slow.sum()),
        quick_same_n=int(np.sum(wA[quick] == wB[quick])), slow_same_n=int(np.sum(wA[slow] == wB[slow])),
        quick_same_sun=float(np.mean(wA[quick] == wB[quick])), slow_same_sun=float(np.mean(wA[slow] == wB[slow])),
        quick_called=float(np.mean(cls[quick] < 3)), slow_called=float(np.mean(cls[slow] < 3)))
    assert agree["quick_n"] + agree["slow_n"] == int(both.sum()) == N - counts[4]
    # whole percentages, rounded half up in integers: the screen shows these
    pct_int = [(200 * c + N) // (2 * N) for c in counts]
    called_int = (200 * sum(counts[:3]) + N) // (2 * N)
    assert sum(pct_int) == 100 and called_int == sum(pct_int[:3])
    agree_int = [(200 * agree[k + "_same_n"] + agree[k + "_n"]) // (2 * agree[k + "_n"]) for k in ("quick", "slow")]
    for k, v in zip(("quick", "slow"), agree_int):
        assert abs(v - 100 * agree[k + "_same_sun"]) <= 0.5
    # the hero's start: the cell it falls in, and the 5 x 5 block around it
    ci = int(round((START[0][0] - X_LO) / DXY))
    cj = int(round((Y_TOP - START[0][1]) / DXY))
    assert abs(xs[ci] - START[0][0]) <= DXY / 2 and abs(ys[cj] - START[0][1]) <= DXY / 2
    blk = cls[cj - 2:cj + 3, ci - 2:ci + 3]
    blk_counts = [int(np.sum(blk == k)) for k in range(5)]
    assert dev or sum(1 for c in blk_counts if c > 0) >= 2               # the start sits where outcomes mix
    gate_fail = both & ~gate
    m_facts = dict(
        nx=NX, ny=NY, universes=N, x_lo=X_LO, x_hi=X_HI, y_top=Y_TOP, y_bottom=float(ys[-1]), cell=DXY,
        t_max=T_MAX, h_A=H_A, h_B=H_B, e_gate=E_GATE, classes=list(CLASS_NAMES), counts=counts, pct=pct,
        pct_adjusted=adjusted, pct_exact=[100 * c / N for c in counts], called=called,
        called_pct_exact=100 * called / N, called_pct=round(sum(pct[:3]), 1),
        pct_int=pct_int, called_pct_int=called_int, agree_int=agree_int,
        same_sun_ungated=int(np.sum(both & (wA == wB))), gate_only=int(np.sum(both & (wA == wB) & ~gate)),
        agree=agree, gate_fail=int(gate_fail.sum()), disagree=int(np.sum(both & (wA != wB))),
        only_one_resolved=int(np.sum((wA >= 0) != (wB >= 0))), none_resolved=int(np.sum((wA < 0) & (wB < 0))),
        start_cell=dict(col=ci, row=cj, x=float(xs[ci]), y=float(ys[cj]), cls=int(cls[cj, ci]),
                        passA=dict(sun=int(MASS[wA[cj, ci]]) if wA[cj, ci] >= 0 else None, t=float(tA[cj, ci])),
                        passB=dict(sun=int(MASS[wB[cj, ci]]) if wB[cj, ci] >= 0 else None, t=float(tB[cj, ci]))),
        block5=blk_counts,
        passA=dict(steps_mean=float(A["st"].mean()), energy_err_max=float(dA[wA >= 0].max())),
        passB=dict(steps_mean=float(B["st"].mean()), energy_err_max=float(dB[wB >= 0].max())),
    )
    # ---- the map's coarse steps: a random sample rerun at steps 10 times finer, same test, gate and classes
    if not dev:
        fs = run_fine(work)
        idx = fs["idx"]
        iy, ix = np.divmod(idx, NX)
        n = len(idx)
        assert n == FINE_N and len(np.unique(idx)) == n
        for k in range(8):                                    # the sample's starts are the map's own grid points
            w, t, s_, e = fate(xs[ix[k]], ys[iy[k]], H_FINE[0], T_MAX, SEQ6)
            assert w == fs["w0"][k] and t == fs["t0"][k]
        c_fine = classify(fs["w0"], fs["t0"], fs["d0"], fs["w1"], fs["t1"], fs["d1"])
        c_map = cls[iy, ix]

        def groups(c):
            return [int(np.sum(c < 3)), int(np.sum(c == 3)), int(np.sum(c == 4))]
        g_fine, g_map, g_all = groups(c_fine), groups(c_map), [called, counts[3], counts[4]]
        assert sum(g_fine) == sum(g_map) == n
        # the sample is a fair one: at the map's steps it matches the whole map within 3 standard errors
        for gm, ga in zip(g_map, g_all):
            p = ga / N
            assert abs(gm / n - p) < 3 * math.sqrt(p * (1 - p) / n), (gm, ga)
        # finer steps call more and leave fewer can't-call universes; the difference is far outside chance (paired
        # counts: can't call at the map's steps but not at the fine ones, against the other way round)
        cc_out = int(np.sum((c_map == 3) & (c_fine != 3)))
        cc_in = int(np.sum((c_map != 3) & (c_fine == 3)))
        assert cc_out - cc_in > 3 * math.sqrt(cc_out + cc_in) and g_fine[0] > g_map[0]
        assert g_fine[1] >= 0.03 * n                          # ... but the can't-call static does not vanish
        col = c_map < 3
        fine_facts = dict(
            n=n, seed=FINE_SEED, h=list(H_FINE), groups_fine=g_fine, groups_map=g_map,
            pct_fine=[100 * g / n for g in g_fine], pct_map=[100 * g / n for g in g_map],
            se_fine=[100 * math.sqrt(g / n * (1 - g / n) / n) for g in g_fine],
            counts_fine=[int(np.sum(c_fine == k)) for k in range(5)],
            cant_map=int(np.sum(c_map == 3)), cant_to_called=int(np.sum((c_map == 3) & (c_fine < 3))),
            cant_out=cc_out, cant_in=cc_in,
            coloured_map=int(col.sum()), coloured_same=int(np.sum(col & (c_fine == c_map))),
            coloured_other=int(np.sum(col & (c_fine < 3) & (c_fine != c_map))),
            coloured_white=int(np.sum(col & (c_fine == 3))), coloured_navy=int(np.sum(col & (c_fine == 4))),
            gate_fail_fine=int(np.sum((fs["w0"] >= 0) & (fs["w1"] >= 0) & ((fs["d0"] >= E_GATE) | (fs["d1"] >= E_GATE)))),
            pct_int_fine=[(200 * g + n) // (2 * n) for g in g_fine],
            pct_int_map=[(200 * g + n) // (2 * n) for g in g_map],
            # the kit's percentages: tenths, rounded half up in integers
            pct1_fine=[(2000 * g + n) // (2 * n) / 10 for g in g_fine],
            pct1_map=[(2000 * g + n) // (2 * n) / 10 for g in g_map])
        assert fine_facts["coloured_same"] + fine_facts["coloured_other"] + fine_facts["coloured_white"] + \
            fine_facts["coloured_navy"] == fine_facts["coloured_map"]
        for k in ("pct1_fine", "pct1_map"):
            assert round(10 * sum(fine_facts[k])) == 1000, fine_facts[k]
            assert all(abs(p - 100 * g / n) <= 0.05 + 1e-12 for p, g in
                       zip(fine_facts[k], g_fine if k == "pct1_fine" else g_map))
        print("fine sample:", json.dumps({k: v for k, v in fine_facts.items() if not k.startswith("se")}), flush=True)
    else:
        fine_facts = None
    # ---- (3) for the scene: thinned traces (the close-pass minima kept) and the map arrays
    kH = thin(trH, keep=[c["k"] for c in rH["close"]])
    kN = thin(trN, keep=[c["k"] for c in rN["close"]])
    for r in (rH, rN):
        for c in r["close"]:
            c.pop("k")
    np.savez_compressed(
        out, hero=trH[kH], nudged=trN[kN], cls=cls, tA=tA.astype(np.float32), tB=tB.astype(np.float32),
        dA=dA.astype(np.float32), dB=dB.astype(np.float32), wA=wA, wB=wB, xs=xs, ys=ys,
        sep_t=tg[::10], sep=sep[::10].astype(np.float32))
    coef["delta_w0"] = float(SEQ6_F[3] - SEQ6[3])
    assert 3e-15 < abs(coef["delta_w0"]) < 5e-15                             # "about 4 x 10^-15"
    facts.update(hero=rH, nudged=rN, split=split, steps=steps, sweep=sweep, coef_variant=coef, dop853=chk, map=m_facts,
                 fine_sample=fine_facts, seconds=round(time.time() - t_start, 1), dev=dev)
    with open(out.replace(".npz", ".json"), "w") as fh:
        json.dump(facts, fh, indent=1, default=float)
    print(json.dumps(dict(counts=counts, pct=pct, adjusted=adjusted, agree=agree, block5=blk_counts,
                          start_cell=m_facts["start_cell"], split=split), indent=1, default=float))
    print(f"done in {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    if sys.argv[1] == "pass":
        run_pass(os.path.abspath(sys.argv[2]), sys.argv[3])
    elif sys.argv[1] == "fine":
        run_fine(os.path.abspath(sys.argv[2]))
    elif sys.argv[1] == "test":
        run_test(os.path.abspath(sys.argv[2]))
    elif sys.argv[1] == "dev":
        main(os.path.join(os.path.abspath(sys.argv[2]), "tb_dev.npz"), dev=True)
    else:
        main(os.path.abspath(sys.argv[1]))
