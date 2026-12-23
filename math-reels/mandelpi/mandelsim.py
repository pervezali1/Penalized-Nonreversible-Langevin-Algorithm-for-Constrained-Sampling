"""pi in the Mandelbrot set, computed. Pick c, start at z0 = 0 and repeat z -> z^2 + c. N(c) is the first n with
|z_n| > 2: that is the counting convention used throughout (other conventions shift N by 1).

  * The neck: c = -3/4 + i*gap. N * gap -> pi (Boll 1991; a proof was posted by Brockmoeller, Scherz and Srkalovic
    in 2025, arXiv 2505.07138).
  * The dent: c = 1/4 + gap. N * sqrt(gap) -> pi (Boll 1991; proved by Klebanoff, Fractals 2001).

Every count is computed in double-double arithmetic (two float64s per number, about 106 bits; Dekker's two-sum and
two-product, no fused multiply-add) and re-checked by an independent run in 240-bit integer fixed point (Python
integers). The neck counts are also checked against OEIS A097486, and the small counts against plain float64. Plain
float64 on the same loop gets the deep counts badly wrong; that is computed too (two implementations, and the first
10^6 steps compared bit for bit with Python floats).

Also computed: the orbits drawn in the reel (every point for gaps 1, 0.1, 0.01; log-density histograms of the deeper
orbits accumulated inside the double-double loop, in a z-plane window around z = -1/2), the dent orbits on the real
line and their tan collapse, and escape-time keyframes of the set (smooth iteration count and distance estimate per
pixel).

Outputs: <work>/mandel.json (every fact on screen), <work>/mandel.npz (orbits, pictures, tan samples),
<work>/key_XX.npy (keyframes).
    python mandelsim.py <work>                      everything (launches the 240-bit checks that are missing)
    python mandelsim.py exact <neck|dent> <k> <dir>  one 240-bit check
    python mandelsim.py extras <work>               only float_extras (the kit's float facts), into mandel.json
"""
import json
import math
import os
import subprocess
import sys
import time
from fractions import Fraction

import numba as nb
import numpy as np

# ---------------------------------------------------------------------------------------------
# 240-bit integer fixed point: the independent check of every escape count.
# Every product is floored to 2^-240, so one step adds an error below about 2^-238 per coordinate.
# ---------------------------------------------------------------------------------------------
P = 240
FOUR = 4 << (2 * P)


def fx(fr):
    """Fraction -> 240-bit fixed point (floored)."""
    return (fr.numerator << P) // fr.denominator


def esc_exact(cr, ci, maxit):
    """Returns (N, |z_N|^2 - 4, 4 - |z_{N-1}|^2) with the two margins as floats."""
    zr = 0
    zi = 0
    n = 0
    prev = 0
    while n < maxit:
        r2 = zr * zr
        i2 = zi * zi
        s = r2 + i2
        if s > FOUR:
            return n, (s - FOUR) / (1 << (2 * P)), (FOUR - prev) / (1 << (2 * P))
        prev = s
        zi = ((zr * zi) >> (P - 1)) + ci
        zr = ((r2 - i2) >> P) + cr
        n += 1
    return -1, 0.0, 0.0


def exact_point(kind, k):
    """c of a neck run (c = -3/4 + i 10^-k) or a dent run (c = 1/4 + 10^-k), as exact fractions."""
    gap = Fraction(1, 10 ** k)
    if kind == "neck":
        return Fraction(-3, 4), gap
    return Fraction(1, 4) + gap, Fraction(0)


def run_exact(kind, k, outdir):
    os.makedirs(outdir, exist_ok=True)
    mark = os.path.join(outdir, "%s_%d.running" % (kind, k))
    open(mark, "w").close()
    cr, ci = exact_point(kind, k)
    t = time.time()
    n, m_out, m_in = esc_exact(fx(cr), fx(ci), 10 ** 11)
    res = dict(kind=kind, k=k, n=n, margin_escape=m_out, margin_before=m_in,
               bits=P, seconds=round(time.time() - t, 1))
    tmp = os.path.join(outdir, "%s_%d.json.tmp" % (kind, k))
    with open(tmp, "w") as fh:
        json.dump(res, fh)
    os.replace(tmp, os.path.join(outdir, "%s_%d.json" % (kind, k)))
    if os.path.exists(mark):
        os.remove(mark)
    print(res, flush=True)
    return res


# ---------------------------------------------------------------------------------------------
# The plan: which gaps, and what the concept stage found (the sim must reproduce these).
# ---------------------------------------------------------------------------------------------
NECK_K = list(range(10))                       # gap 10^-k, k = 0..9
DENT_K = list(range(0, 19, 2))                 # gap 10^-k, k = 0, 2, ..., 18
NECK_EXPECT = [3, 33, 315, 3143, 31417, 314160, 3141593, 31415927, 314159266, 3141592655]
DENT_EXPECT = [2, 30, 312, 3140, 31414, 314157, 3141591, 31415925, 314159263, 3141592652]
OEIS_A097486 = [3, 33, 315, 3143, 31417, 314160, 3141593, 31415927, 314159266]     # a(0)..a(8), oeis.org/A097486
F64_NECK8, F64_DENT12 = 7853981629, 3141625    # plain float64 on the same loop (the concept stage's values)
PI_DIGITS = "3.14159265358979323846264338327950288"
# the orbit pictures (z-plane): a window centred on z = -1/2, where the neck orbits slow down
ZW_C, ZW_H, ZW_N = -0.5, 0.14, 1024            # centre, half-width, pixels
HIST_K = (3, 4, 5, 6, 7, 8, 9)                  # log-density pictures for these gaps (gaps 0.1, 0.01 are drawn live)
SNAP_K = 9                                      # the 10^-9 picture is also kept at stages of its build-up:


def snap_steps(n):
    """Step counts at which the 10^-9 picture is kept: log-spaced on the way in (the orbit creeps along the real
    axis), through the bottleneck, and on the way out (it leaves along the imaginary axis in its last ~10^6 steps)."""
    head = [30, 100, 300, 1000, 10 ** 4, 10 ** 5, 10 ** 6, 10 ** 7, 10 ** 8, 10 ** 9]
    tail = [n - 10 ** 6, n - 10 ** 5, n - 10 ** 4, n - 1000, n - 300, n - 100, n - 30, n]
    out = head + tail
    assert all(a < b for a, b in zip(out[:-1], out[1:]))
    return out


STRIP = (-0.1, 2.1, 2200)                       # the dent strip: the real line from -0.1 to 2.1, 2,200 bins
TAN_K = (2, 4, 6, 8)                            # the dent orbits drawn in the tan picture
# escape-time keyframes: square, KN x KN pixels
KN = 2048
S_FULL = 390.0                                  # screen pixels per unit at the full view (the scene's FULL)


def keyframe_plan():
    """(name, centre re, centre im, half-width, max iterations). A keyframe made for screen scale s covers 700 screen
    pixels around its centre at that scale, with 1.46 samples per screen pixel (2.9 at twice the zoom)."""
    keys = [("wide", -0.25, 0.0, 2.75, 3000)]
    for j in range(5):                          # deeper than x16 the neck is a hairline seam between two bodies
        keys.append(("neck%d" % j, -0.75, 0.0, 700.0 / (S_FULL * 2 ** j), (3000, 4000, 5000, 6000, 8000)[j]))
    for j in range(1, 5):
        keys.append(("dent%d" % j, 0.25, 0.0, 700.0 / (S_FULL * 2 ** j), (4000, 4000, 5000, 6000)[j - 1]))
    return keys


# ---------------------------------------------------------------------------------------------
# double-double arithmetic (Dekker / Knuth; no fused multiply-add)
# ---------------------------------------------------------------------------------------------
@nb.njit(inline="always")
def two_sum(a, b):
    s = a + b
    bb = s - a
    e = (a - (s - bb)) + (b - bb)
    return s, e


@nb.njit(inline="always")
def quick_two_sum(a, b):
    s = a + b
    e = b - (s - a)
    return s, e


@nb.njit(inline="always")
def split(a):
    t = 134217729.0 * a
    hi = t - (t - a)
    return hi, a - hi


@nb.njit(inline="always")
def two_prod(a, b):
    p = a * b
    ah, al = split(a)
    bh, bl = split(b)
    e = ((ah * bh - p) + ah * bl + al * bh) + al * bl
    return p, e


@nb.njit(inline="always")
def dd_add(ah, al, bh, bl):
    s, e = two_sum(ah, bh)
    t, f = two_sum(al, bl)
    e += t
    s, e = quick_two_sum(s, e)
    e += f
    return quick_two_sum(s, e)


@nb.njit(inline="always")
def dd_mul(ah, al, bh, bl):
    p, e = two_prod(ah, bh)
    e += ah * bl + al * bh
    return quick_two_sum(p, e)


@nb.njit(cache=True)
def esc_dd(crh, crl, cih, cil, maxit):
    """Double-double escape count: the first n with |z_n|^2 > 4, z0 = 0."""
    zrh = 0.0
    zrl = 0.0
    zih = 0.0
    zil = 0.0
    n = 0
    while n < maxit:
        r2h, r2l = dd_mul(zrh, zrl, zrh, zrl)
        i2h, i2l = dd_mul(zih, zil, zih, zil)
        mh, ml = dd_add(r2h, r2l, i2h, i2l)
        if mh + ml > 4.0:
            return n
        pih, pil = dd_mul(zrh, zrl, zih, zil)
        nih, nil = dd_add(2.0 * pih, 2.0 * pil, cih, cil)
        dh, dl = dd_add(r2h, r2l, -i2h, -i2l)
        nrh, nrl = dd_add(dh, dl, crh, crl)
        zrh, zrl, zih, zil = nrh, nrl, nih, nil
        n += 1
    return -1


@nb.njit(cache=True)
def orbit_dd(crh, crl, cih, cil, maxit, keep):
    """The same loop; returns N and the points z_0..z_{keep-1} (hi parts), z_N included when keep > N."""
    zr = np.zeros(keep)
    zi = np.zeros(keep)
    zrh = 0.0
    zrl = 0.0
    zih = 0.0
    zil = 0.0
    n = 0
    while n < maxit:
        if n < keep:
            zr[n] = zrh
            zi[n] = zih
        r2h, r2l = dd_mul(zrh, zrl, zrh, zrl)
        i2h, i2l = dd_mul(zih, zil, zih, zil)
        mh, ml = dd_add(r2h, r2l, i2h, i2l)
        if mh + ml > 4.0:
            return n, zr, zi
        pih, pil = dd_mul(zrh, zrl, zih, zil)
        nih, nil = dd_add(2.0 * pih, 2.0 * pil, cih, cil)
        dh, dl = dd_add(r2h, r2l, -i2h, -i2l)
        nrh, nrl = dd_add(dh, dl, crh, crl)
        zrh, zrl, zih, zil = nrh, nrl, nih, nil
        n += 1
    return -1, zr, zi


@nb.njit(cache=True)
def hist_dd(crh, crl, cih, cil, maxit, x0, y1, inv, wn, snaps):
    """The same loop; counts z_1..z_N in a wn x wn pixel window (left edge x0, top edge y1, inv pixels per unit) and
    keeps a copy of the counts as they stand after each step count in snaps (sorted)."""
    hist = np.zeros((wn, wn), np.uint32)
    out = np.zeros((len(snaps), wn, wn), np.uint32)
    zrh = 0.0
    zrl = 0.0
    zih = 0.0
    zil = 0.0
    n = 0
    js = 0
    while n < maxit:
        while js < len(snaps) and snaps[js] == n:
            out[js] = hist
            js += 1
        r2h, r2l = dd_mul(zrh, zrl, zrh, zrl)
        i2h, i2l = dd_mul(zih, zil, zih, zil)
        mh, ml = dd_add(r2h, r2l, i2h, i2l)
        if mh + ml > 4.0:
            while js < len(snaps):
                out[js] = hist
                js += 1
            return n, out
        pih, pil = dd_mul(zrh, zrl, zih, zil)
        nih, nil = dd_add(2.0 * pih, 2.0 * pil, cih, cil)
        dh, dl = dd_add(r2h, r2l, -i2h, -i2l)
        nrh, nrl = dd_add(dh, dl, crh, crl)
        zrh, zrl, zih, zil = nrh, nrl, nih, nil
        n += 1
        px = int(math.floor((zrh - x0) * inv))
        py = int(math.floor((y1 - zih) * inv))
        if 0 <= px < wn and 0 <= py < wn:
            hist[py, px] += 1
    return -1, out


@nb.njit(cache=True)
def dent_dd(ch, cl, maxit, s0, s1, nbins, keep):
    """The dent orbit on the real line, double-double: N, a histogram of z_1..z_N over [s0, s1) in nbins bins, how
    many of z_1..z_N lie within 0.001 of 1/2, and the points z_0..z_{keep-1}."""
    h = np.zeros(nbins, np.int64)
    pts = np.zeros(keep)
    zh = 0.0
    zl = 0.0
    n = 0
    near = 0
    inv = nbins / (s1 - s0)
    while n < maxit:
        if n < keep:
            pts[n] = zh
        sh, sl = dd_mul(zh, zl, zh, zl)
        if sh + sl > 4.0:
            return n, h, near, pts
        zh, zl = dd_add(sh, sl, ch, cl)
        n += 1
        b = int(math.floor((zh - s0) * inv))
        if 0 <= b < nbins:
            h[b] += 1
        if abs(zh - 0.5) < 0.001:
            near += 1
    return -1, h, near, pts


@nb.njit(cache=True)
def esc_f64(cr, ci, maxit):
    """Plain float64, the same loop."""
    zr = 0.0
    zi = 0.0
    n = 0
    while n < maxit:
        r2 = zr * zr
        i2 = zi * zi
        if r2 + i2 > 4.0:
            return n
        zi = 2.0 * zr * zi + ci
        zr = r2 - i2 + cr
        n += 1
    return -1


@nb.njit(cache=True)
def state_f64(cr, ci, steps):
    """Plain float64 z after `steps` steps (for the bit-for-bit comparison with Python floats)."""
    zr = 0.0
    zi = 0.0
    for _ in range(steps):
        r2 = zr * zr
        i2 = zi * zi
        zi = 2.0 * zr * zi + ci
        zr = r2 - i2 + cr
    return zr, zi


@nb.njit(cache=True)
def esc_f64_alt(cr, ci, maxit):
    """Plain float64, the same step written another way: x^2 - y^2 as (x + y)(x - y). Algebraically identical, but
    it rounds differently."""
    zr = 0.0
    zi = 0.0
    n = 0
    while n < maxit:
        r2 = zr * zr
        i2 = zi * zi
        if r2 + i2 > 4.0:
            return n
        zi_new = 2.0 * zr * zi + ci
        zr = (zr + zi) * (zr - zi) + cr
        zi = zi_new
        n += 1
    return -1


@nb.njit(cache=True)
def state_f64_alt(cr, ci, steps):
    """esc_f64_alt's z after `steps` steps (for the bit-for-bit comparison with Python floats)."""
    zr = 0.0
    zi = 0.0
    for _ in range(steps):
        zi_new = 2.0 * zr * zi + ci
        zr = (zr + zi) * (zr - zi) + cr
        zi = zi_new
    return zr, zi


@nb.njit(cache=True)
def esc_c128(c, maxit):
    """Plain float64 again, written with complex numbers: z = z*z + c (a second implementation)."""
    z = 0j
    n = 0
    while n < maxit:
        if z.real * z.real + z.imag * z.imag > 4.0:
            return n
        z = z * z + c
        n += 1
    return -1


@nb.njit(parallel=True, cache=True)
def escape_field(cx, cy, half, kn, maxit):
    """Smooth escape count nu (bailout |z| = 1000; -1 inside or not escaped) and the distance estimate
    |z| ln|z| / |dz/dc| (in units of c) on a kn x kn grid over [cx-half, cx+half] x [cy-half, cy+half]."""
    nu = np.empty((kn, kn), np.float32)
    de = np.empty((kn, kn), np.float32)
    step = 2.0 * half / kn
    for i in nb.prange(kn):
        y = cy + half - (i + 0.5) * step
        for j in range(kn):
            x = cx - half + (j + 0.5) * step
            q = (x - 0.25) ** 2 + y * y
            if q * (q + (x - 0.25)) <= 0.25 * y * y or (x + 1.0) ** 2 + y * y <= 0.0625:
                nu[i, j] = -1.0
                de[i, j] = 0.0
                continue
            zr = 0.0
            zi = 0.0
            dr = 0.0
            di = 0.0
            n = 0
            r2 = 0.0
            while n < maxit:
                r2 = zr * zr + zi * zi
                if r2 > 1e6:
                    break
                ndr = 2.0 * (zr * dr - zi * di) + 1.0
                di = 2.0 * (zr * di + zi * dr)
                dr = ndr
                zt = zr * zr - zi * zi + x
                zi = 2.0 * zr * zi + y
                zr = zt
                n += 1
            if n >= maxit:
                nu[i, j] = -1.0
                de[i, j] = 0.0
            else:
                lz = 0.5 * math.log(r2)
                nu[i, j] = n + 1.0 - math.log(lz) / math.log(2.0)
                dd = math.sqrt(dr * dr + di * di)
                de[i, j] = math.sqrt(r2) * lz / dd if dd > 0 else 1.0
    return nu, de


# ---------------------------------------------------------------------------------------------
# exact decimal strings
# ---------------------------------------------------------------------------------------------
def to_dd(fr):
    hi = float(fr)
    lo = float(fr - Fraction(hi))
    assert abs(Fraction(hi) + Fraction(lo) - fr) <= abs(fr) * Fraction(1, 2 ** 104)
    return hi, lo


def gap_dec(k):
    """10^-k as an exact decimal string: '1', '0.1', '0.01', ..."""
    return "1" if k == 0 else "0." + "0" * (k - 1) + "1"


def times_gap_str(n, k):
    """n * 10^-k as an exact decimal string (integer arithmetic)."""
    s = str(n)
    if k == 0:
        return s
    s = s.rjust(k + 1, "0")
    return s[:-k] + "." + s[-k:]


def times_sqrt_gap_str(n, k):
    """n * sqrt(10^-k) = n * 10^-(k/2) for even k, exact."""
    assert k % 2 == 0
    return times_gap_str(n, k // 2)


def pi_match(s):
    """How many leading characters of the decimal string s agree with pi, and how many of those are decimals."""
    m = 0
    while m < len(s) and s[m] == PI_DIGITS[m]:
        m += 1
    return m, max(0, m - 2)


def main(work):
    from mpmath import mp, mpf

    mp.dps = 60
    assert mp.nstr(mp.pi, 36, strip_zeros=False) == PI_DIGITS
    t00 = time.time()

    # ------------------------------------------------------------- the 240-bit checks (in parallel processes)
    exdir = os.path.join(work, "exact")
    os.makedirs(exdir, exist_ok=True)
    procs = []
    for kind, ks in (("neck", NECK_K), ("dent", DENT_K)):
        for k in ks:
            base = os.path.join(exdir, "%s_%d" % (kind, k))
            if not any(os.path.exists(base + ext) for ext in (".json", ".json.tmp", ".running")):
                procs.append(subprocess.Popen([sys.executable, os.path.abspath(__file__), "exact", kind, str(k), exdir],
                                              stdout=subprocess.DEVNULL))
    print(f"240-bit checks: {len(procs)} launched now (the rest are done or already running)", flush=True)

    # ------------------------------------------------------------- double-double counts, orbits, pictures
    facts = dict(convention="z0 = 0; N = the first n with |z_n| > 2", pi=PI_DIGITS[:20])
    arrays = {}
    zx0, zy1, zinv = ZW_C - ZW_H, ZW_H, ZW_N / (2 * ZW_H)
    neck = []
    for k, expect in zip(NECK_K, NECK_EXPECT):
        t = time.time()
        crh, crl = to_dd(Fraction(-3, 4))
        cih, cil = to_dd(Fraction(1, 10 ** k))
        maxit = 10 ** (k + 2)
        n = esc_dd(crh, crl, cih, cil, maxit) if k <= 7 else None
        if k <= 5:                                           # every point (the scene draws gaps 1, 0.1, 0.01)
            n1, zr, zi = orbit_dd(crh, crl, cih, cil, maxit, expect + 1)
            assert n1 == n == expect, (k, n1, n)
            if k <= 2:
                arrays[f"neck_orbit_{k}"] = np.stack([zr[:n1 + 1], zi[:n1 + 1]])
        if k in HIST_K:                                      # the log-density picture of the orbit in the z-window
            snaps = np.array(snap_steps(expect) if k == SNAP_K else [expect], np.int64)
            n2, hs = hist_dd(crh, crl, cih, cil, maxit, zx0, zy1, zinv, ZW_N, snaps)
            assert n2 == expect and (n is None or n2 == n), (k, n2, n)
            if k == SNAP_K:
                arrays["neck_hist_snaps"] = hs
                arrays["neck_hist_snap_steps"] = snaps
                # the counts only grow, and the picture is complete at the last stage
                assert all((hs[j + 1] >= hs[j]).all() for j in range(len(snaps) - 1))
            arrays[f"neck_hist_{k}"] = hs[-1]
            assert int(hs[-1].sum()) <= expect
            n = n2
        assert n == expect, (k, n, expect)
        neck.append(dict(k=k, gap=gap_dec(k), n=int(n), times_gap=times_gap_str(n, k),
                         seconds=round(time.time() - t, 1)))
        print("neck", neck[-1], flush=True)
    dent = []
    for k, expect in zip(DENT_K, DENT_EXPECT):
        t = time.time()
        ch, cl = to_dd(Fraction(1, 4) + Fraction(1, 10 ** k))
        keep = expect + 1 if k <= 8 else 1
        n, h, near, pts = dent_dd(ch, cl, 10 ** (k // 2 + 3), STRIP[0], STRIP[1], STRIP[2], keep)
        assert n == expect, (k, n, expect)
        arrays[f"dent_strip_{k}"] = h
        if k <= 8:
            arrays[f"dent_orbit_{k}"] = pts[:n + 1]
        dent.append(dict(k=k, gap=gap_dec(k), n=int(n), times_sqrt_gap=times_sqrt_gap_str(n, k), near_half=int(near),
                         near_half_share=near / n, seconds=round(time.time() - t, 1)))
        print("dent", dent[-1], flush=True)

    # the whole lists, against the concept stage's numbers and OEIS A097486
    assert [d["n"] for d in neck] == NECK_EXPECT
    assert [d["n"] for d in dent] == DENT_EXPECT
    assert [d["n"] for d in neck[:9]] == OEIS_A097486
    assert [d["times_gap"] for d in neck] == ["3", "3.3", "3.15", "3.143", "3.1417", "3.14160", "3.141593",
                                              "3.1415927", "3.14159266", "3.141592655"]
    assert [d["times_sqrt_gap"] for d in dent] == ["2", "3.0", "3.12", "3.140", "3.1414", "3.14157", "3.141591",
                                                   "3.1415925", "3.14159263", "3.141592652"]
    for rows, key in ((neck, "times_gap"), (dent, "times_sqrt_gap")):
        for d in rows:
            d["pi_chars"], d["pi_decimals"] = pi_match(d[key])
            ds = str(d["n"])
            d["pi_digits_steps"] = pi_match(ds[0] + "." + ds[1:])[0] - 1 if len(ds) > 1 else int(ds == "3")
    assert [d["pi_decimals"] for d in neck] == [0, 0, 1, 2, 3, 3, 5, 6, 7, 8]
    assert [d["pi_decimals"] for d in dent] == [0, 0, 1, 2, 3, 4, 5, 6, 7, 8]
    # the neck 10^-9 product agrees with pi to 8 decimals and not in the 9th; so does the dent 10^-18 product
    assert neck[9]["times_gap"][:10] == PI_DIGITS[:10] and neck[9]["times_gap"][10] != PI_DIGITS[10]
    assert dent[9]["times_sqrt_gap"][:10] == PI_DIGITS[:10] and dent[9]["times_sqrt_gap"][10] != PI_DIGITS[10]
    # the error shrinks every decade from gap 0.1 on (mpmath)
    errs = [abs(mpf(d["times_gap"]) - mp.pi) for d in neck]
    assert all(errs[i + 1] < errs[i] for i in range(1, 9)), errs

    # ------------------------------------------------------------- small counts in plain floats (fine at these sizes)
    for d in neck[:6]:
        assert esc_f64(-0.75, 10.0 ** -d["k"], 10 ** 9) == d["n"], d
        assert esc_c128(complex(-0.75, 10.0 ** -d["k"]), 10 ** 9) == d["n"], d
    for d in dent[:5]:
        assert esc_f64(0.25 + 10.0 ** -d["k"], 0.0, 10 ** 9) == d["n"], d

    # ------------------------------------------------------------- plain float64 at the deep gaps (the honesty chip)
    zr, zi = 0.0, 0.0                                        # numba's float64 is IEEE double: 10^6 steps bit for bit
    for _ in range(10 ** 6):
        zr, zi = zr * zr - zi * zi + (-0.75), 2.0 * zr * zi + 1e-8
    assert state_f64(-0.75, 1e-8, 10 ** 6) == (zr, zi)
    t = time.time()
    f_neck8 = esc_f64(-0.75, 1e-8, 10 ** 11)
    f_neck8_c = esc_c128(complex(-0.75, 1e-8), 10 ** 11)
    f_dent12 = esc_f64(0.25 + 1e-12, 0.0, 10 ** 10)
    f_dent12_c = esc_c128(complex(0.25 + 1e-12, 0.0), 10 ** 10)
    print("float64:", f_neck8, f_neck8_c, f_dent12, f_dent12_c, f"{time.time() - t:.0f}s", flush=True)
    assert f_neck8 == F64_NECK8 and f_neck8_c == F64_NECK8, (f_neck8, f_neck8_c)
    assert f_dent12 == F64_DENT12 and f_dent12_c == F64_DENT12, (f_dent12, f_dent12_c)
    assert neck[8]["n"] == 314159266 and dent[6]["n"] == 3141591
    facts["float64"] = dict(neck_k=8, neck_n=int(f_neck8), neck_right=neck[8]["n"], dent_k=12, dent_n=int(f_dent12),
                            dent_right=dent[6]["n"])
    float_extras(facts, neck[8]["n"])

    # ------------------------------------------------------------- the tan collapse (dent orbits on the real line)
    tan = {}
    for k in TAN_K:
        o = arrays[f"dent_orbit_{k}"]
        s = math.sqrt(10.0 ** (-k))
        w = o - 0.5
        j = int(np.flatnonzero((w[:-1] < 0) & (w[1:] >= 0))[0])
        n0 = j + (-w[j]) / (w[j + 1] - w[j])                # where the orbit crosses 1/2 (interpolated)
        steps = np.arange(len(o))
        model = s * np.tan(s * (steps - n0))
        inner = np.abs(w) < 10 * s
        arrays[f"tan_x_{k}"] = s * (steps - n0)
        arrays[f"tan_y_{k}"] = w / s
        tan[str(k)] = dict(n=len(o) - 1, last_below=j, n0=float(n0), x_first=float(s * (0 - n0)),
                           x_last=float(s * (len(o) - 1 - n0)), span=float(s * (len(o) - 1)),
                           dev_inner=float(np.max(np.abs(w[inner] - model[inner])) / s))
        print("tan", k, tan[str(k)], flush=True)
    d8 = dent[4]
    assert d8["k"] == 8 and d8["n"] == 31414 and d8["near_half"] == 29422, d8
    assert tan["8"]["last_below"] in (15696, 15697), tan["8"]
    # every orbit's rescaled time spans nearly pi (N sqrt(gap)): the heuristic of the tan picture
    assert all(abs(tan[str(k)]["span"] - math.pi) < 0.25 for k in TAN_K), tan
    facts["tan"] = tan

    # ------------------------------------------------------------- escape-time keyframes
    keys = []
    for i, (name, kx, ky, half, mi) in enumerate(keyframe_plan()):
        path = os.path.join(work, f"key_{i:02d}.npy")
        t = time.time()
        if not os.path.exists(path):
            nu, de = escape_field(kx, ky, half, KN, mi)
            np.save(path, np.stack([nu, de]).astype(np.float32))
        keys.append(dict(name=name, cx=kx, cy=ky, half=half, maxit=mi, file=os.path.basename(path)))
        print("key", keys[-1], f"{time.time() - t:.0f}s", flush=True)
    facts["keys"] = keys
    facts["kn"] = KN

    # ------------------------------------------------------------- wait for the 240-bit checks, then compare
    for p in procs:
        p.wait()
    while True:
        missing = [(kind, k) for kind, ks in (("neck", NECK_K), ("dent", DENT_K)) for k in ks
                   if not os.path.exists(os.path.join(exdir, "%s_%d.json" % (kind, k)))]
        if not missing:
            break
        print("waiting for 240-bit checks:", missing, flush=True)
        time.sleep(30)
    for kind, rows in (("neck", neck), ("dent", dent)):
        for d in rows:
            with open(os.path.join(exdir, "%s_%d.json" % (kind, d["k"]))) as fh:
                e = json.load(fh)
            assert e["n"] == d["n"] and e["bits"] == P, (kind, d, e)
            # the escape test is nowhere near borderline: |z|^2 jumps well past 4, and the step before is well below
            assert e["margin_escape"] > 1e-3 and e["margin_before"] > 1e-3, e
            d["exact_n"] = e["n"]
            d["exact_margins"] = [e["margin_escape"], e["margin_before"]]
    facts["neck"] = neck
    facts["dent"] = dent
    facts["window"] = dict(centre=ZW_C, half=ZW_H, n=ZW_N, hist_k=list(HIST_K), snap_k=SNAP_K,
                           snap_steps=[int(x) for x in arrays["neck_hist_snap_steps"]])
    facts["strip"] = dict(lo=STRIP[0], hi=STRIP[1], bins=STRIP[2])
    np.savez_compressed(os.path.join(work, "mandel.npz"), **arrays)
    with open(os.path.join(work, "mandel.json"), "w") as fh:
        json.dump(facts, fh, indent=1)
    print(json.dumps({k: v for k, v in facts.items() if k not in ("keys",)}, indent=1))
    print(f"done in {time.time() - t00:.0f}s", flush=True)


ALT_MAXIT = 10 ** 11                            # how far the rewritten float loop is followed


def float_extras(facts, neck_n8):
    """Two more facts about the plain-float failures, for the posting kit.
    (1) The wrong count depends on how the step is written: the textbook loop (x^2 - y^2 + a, 2xy + b) gives
        facts['float64']['neck_n']; writing x^2 - y^2 as (x + y)(x - y) gives another answer (-1: no escape within
        ALT_MAXIT steps).
    (2) Where the error comes from. At the neck, 10^-8 is stored almost exactly and the right count survives the stored
        c (double-double from the stored c), so the steps go wrong. At the dent, 1/4 + 10^-12 is not a double: the
        nearest one is 1/4 + 18014 * 2^-54, and that point really takes the float count (240-bit fixed point and
        double-double agree), so there the error comes from storing c."""
    fl = facts["float64"]
    zr, zi = 0.0, 0.0                                        # 10^5 steps bit for bit against Python floats (no FMA)
    for _ in range(10 ** 5):
        zr, zi = (zr + zi) * (zr - zi) + (-0.75), 2.0 * zr * zi + 1e-8
    assert state_f64_alt(-0.75, 1e-8, 10 ** 5) == (zr, zi)
    t = time.time()
    n_alt = esc_f64_alt(-0.75, 1e-8, ALT_MAXIT)
    print("float64, x^2 - y^2 as (x+y)(x-y):", n_alt, f"{time.time() - t:.0f}s", flush=True)
    assert n_alt != fl["neck_n"] and n_alt != neck_n8, n_alt
    fl["neck_alt_n"] = int(n_alt)
    fl["neck_alt_maxit"] = ALT_MAXIT
    g8 = Fraction(1e-8)
    assert abs(g8 / Fraction(1, 10 ** 8) - 1) < Fraction(1, 2 ** 53)       # 2.1e-17 relative: half an ulp at most
    n8 = esc_dd(-0.75, 0.0, 1e-8, 0.0, 10 ** 10)
    assert n8 == neck_n8, n8
    fl["neck_stored_c_dd_n"] = int(n8)
    c12 = 0.25 + 1e-12
    gap12 = Fraction(c12) - Fraction(1, 4)
    assert gap12 == Fraction(18014, 2 ** 54), gap12
    n_ex, m_out, m_in = esc_exact(fx(Fraction(c12)), 0, 10 ** 8)   # c12 is dyadic: exact in fixed point
    n_dd = esc_dd(c12, 0.0, 0.0, 0.0, 10 ** 9)
    assert n_ex == n_dd == fl["dent_n"] and m_out > 1e-3 and m_in > 1e-3, (n_ex, n_dd, m_out, m_in)
    fl["dent_stored_gap_e12"] = f"{float(gap12) * 1e12:.5f}"
    assert fl["dent_stored_gap_e12"] == "0.99998"
    fl["dent_stored_c_exact_n"] = int(n_ex)
    fl["dent_stored_c_dd_n"] = int(n_dd)
    print("float64 extras:", {k: v for k, v in fl.items()}, flush=True)


def extras(work):
    """Add float_extras to an existing mandel.json (the rest of the sim is unchanged)."""
    path = os.path.join(work, "mandel.json")
    with open(path) as fh:
        facts = json.load(fh)
    neck8 = next(d["n"] for d in facts["neck"] if d["k"] == 8)
    assert neck8 == facts["float64"]["neck_right"] == 314159266
    float_extras(facts, neck8)
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(facts, fh, indent=1)
    os.replace(tmp, path)


if __name__ == "__main__":
    if len(sys.argv) >= 5 and sys.argv[1] == "exact":
        run_exact(sys.argv[2], int(sys.argv[3]), sys.argv[4])
    elif len(sys.argv) >= 3 and sys.argv[1] == "extras":
        extras(os.path.abspath(sys.argv[2]))
    else:
        main(os.path.abspath(sys.argv[1]))
