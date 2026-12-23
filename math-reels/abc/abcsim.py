"""The abc conjecture, computed. Take a + b = c with a < b and no shared factor, and multiply the DIFFERENT primes in
a, b and c: that is rad(abc), the "prime product". Almost always rad(abc) > c. A "hit" (an abc triple) is a sum with
rad(abc) < c, and its tilt (the "quality") is q = ln c / ln rad(abc). The abc conjecture (Masser, Oesterle, 1985) says
that for every tilt above 1, only finitely many sums beat it.

This finds EVERY sum with c < 10^8 and rad(abc) < T c by an exhaustive pruned search: if x is the member of {a, b}
with the smaller radical, rad(x)^2 <= rad(a) rad(b) < T c / rad(c), so scanning the numbers x with
rad(x)^2 rad(c) < T c, for each c, misses nothing. T = 1 gives the hits; T = 100 gives every sum within a factor of
100 of its prime product (the chart's band y > -2, drawn as "dust"). It also counts the sums it covers (sum of
phi(c) / 2 over 3 <= c < 10^8, from a totient sieve, with the Dirichlet-hyperbola recursion for the totient summatory
function as a second method), cross-checks the hits by brute force over every pair for c < 10^6 and by a less-pruned
search for c < 10^7, re-verifies every hit by trial division, and checks them against the published counts.

Outputs: <out>.npz (hits, the sums below 100, dust points, the HUD's exact prefix sums) and <out>.json (every number
shown on screen, with asserts).
    python abcsim.py <out.npz>"""

import json
import math
import sys
import time

import numba as nb
import numpy as np

N = 10 ** 8                                   # every sum a + b = c with c < N
T_DUST = 100                                  # the dust: every sum with rad(abc) < 100 c (y > -2 on the chart)
NB = 10 ** 6                                  # brute force over every pair for c < NB
NE = 10 ** 7                                  # the less-pruned second search for c < NE
NX = 20_000                                   # every coprime sum with c <= NX, enumerated directly (dust check)
SEED = 75
WX0, WX1, WY0, WY1 = 0.0, 8.6, -2.0, 3.4      # the chart window: x = log10 rad(abc), y = log10(c / rad(abc))
# hits with c < 10^k (ABC@Home / de Smit tables; Palenstijn's thesis lists 3,499 and 8,987)
PUBLISHED = {1: 1, 2: 6, 3: 31, 4: 120, 5: 418, 6: 1268, 7: 3499, 8: 8987}
# c < 1000 by quality: q > 1, 1.05, 1.1, 1.2, 1.3, 1.4 (the published table's row)
PUBLISHED_Q3 = (31, 17, 14, 8, 3, 1)
BEAM_TILTS = (1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6)


# ------------------------------------------------------------------ sieves


@nb.njit(cache=True)
def rad_sieve(n):
    """rad[m] = product of the distinct primes dividing m, for m < n (rad[0] unused)."""
    r = np.ones(n, np.uint32)
    for p in range(2, n):
        if r[p] == 1:                         # no smaller prime divides p: p is prime
            for m in range(p, n, p):
                r[m] *= np.uint32(p)
    return r


@nb.njit(cache=True)
def phi_prefix(n, grid, probes):
    """Totient sieve phi[m] for m < n, then S(C) = sum of phi(c) / 2 over 3 <= c <= C at every C in grid (sorted).
    Returns (S at the grid, S(n - 1), phi at the probe values)."""
    phi = np.arange(n, dtype=np.int32)
    for p in range(2, n):
        if phi[p] == p:
            for m in range(p, n, p):
                phi[m] -= phi[m] // p
    out = np.zeros(grid.shape[0], np.int64)
    s = np.int64(0)
    k = 0
    while k < grid.shape[0] and grid[k] < 3:
        k += 1
    for c in range(3, n):
        s += phi[c] // 2                       # phi(c) is even for c >= 3
        while k < grid.shape[0] and grid[k] == c:
            out[k] = s
            k += 1
    spot = np.zeros(probes.shape[0], np.int64)
    for i in range(probes.shape[0]):
        spot[i] = phi[probes[i]]
    return out, s, spot


@nb.njit(cache=True)
def gcd(a, b):
    while b:
        a, b = b, a % b
    return a


# ------------------------------------------------------------------ the search


@nb.njit(parallel=True, cache=True)
def near(n, T, r, cand, candrad, out_x, out_c, counts):
    """Every coprime x + y = c < n with rad(x) rad(y) rad(c) < T c. For each c, scan the candidates x (sorted by
    radical) while rad(x)^2 rad(c) < T c, and keep the pair when x is the member with the smaller radical (so each pair
    is counted once) and gcd(x, c) = 1. c is skipped when 2 rad(c) >= T c: one of x, y is at least 2. Records x, c."""
    nch = counts.shape[0]
    cap = out_x.shape[1]
    for ch in nb.prange(nch):
        k = 0
        for c in range(3 + ch, n, nch):
            rc = np.int64(r[c])
            lim = T * c
            if 2 * rc >= lim:
                continue
            for i in range(cand.shape[0]):
                rx = candrad[i]
                if rx * rx * rc >= lim:
                    break
                x = cand[i]
                if x >= c:
                    continue
                y = c - x
                ry = np.int64(r[y])
                if ry < rx or (ry == rx and y < x):
                    continue
                if rx * ry * rc < lim and gcd(x, c) == 1:
                    if k < cap:
                        out_x[ch, k] = x
                        out_c[ch, k] = c
                    k += 1
        counts[ch] = k


@nb.njit(parallel=True, cache=True)
def search_weak(n, r, cand, candrad, out_a, out_c, counts):
    """Second method, less pruned: for each c, scan EVERY x with rad(x) < c / rad(c) (no square), and count the pair from
    its smaller member a = x < c / 2."""
    nch = counts.shape[0]
    for ch in nb.prange(nch):
        k = 0
        for c in range(3 + ch, n, nch):
            rc = np.int64(r[c])
            K = c // rc
            if K <= 2:
                continue
            for i in range(cand.shape[0]):
                rx = candrad[i]
                if rx >= K:
                    break
                x = cand[i]
                if 2 * x >= c:
                    continue
                y = c - x
                if rx * np.int64(r[y]) * rc < c and gcd(x, c) == 1:
                    out_a[ch, k] = x
                    out_c[ch, k] = c
                    k += 1
        counts[ch] = k


@nb.njit(parallel=True, cache=True)
def brute(n, r, out_a, out_c, counts):
    """Every pair a < b with a + b = c < n. The only shortcuts are exact: skip c when 2 rad(c) >= c (then
    rad(abc) >= 2 rad(c) >= c, since one of a, b is at least 2), and skip a when rad(a) rad(c) >= c."""
    nch = counts.shape[0]
    for ch in nb.prange(nch):
        k = 0
        for c in range(3 + ch, n, nch):
            rc = np.int64(r[c])
            if 2 * rc >= c:
                continue
            for a in range(1, (c + 1) // 2):
                ra = np.int64(r[a])
                if ra * rc >= c:
                    continue
                b = c - a
                if ra * np.int64(r[b]) * rc < c and gcd(a, b) == 1:
                    out_a[ch, k] = a
                    out_c[ch, k] = c
                    k += 1
        counts[ch] = k


@nb.njit(cache=True)
def every_sum(cmax, r, T):
    """Direct enumeration of every coprime sum a < b, a + b = c <= cmax: (number of sums, number with rad < T c)."""
    total = 0
    k = 0
    for c in range(3, cmax + 1):
        rc = np.int64(r[c])
        for a in range(1, (c + 1) // 2):
            if gcd(a, c) != 1:
                continue
            total += 1
            if np.int64(r[a]) * np.int64(r[c - a]) * rc < T * c:
                k += 1
    return total, k


def candidates(r, T):
    lim = math.isqrt(T * N // 2) + 2           # rad(x)^2 < T c / rad(c) <= T N / 2
    idx = np.flatnonzero(r[1:] <= lim) + 1
    order = np.lexsort((idx, r[idx]))
    cand = idx[order].astype(np.int64)
    return cand, r[cand].astype(np.int64), lim


def collect(out_x, out_c, counts):
    X = np.concatenate([out_x[i, :counts[i]] for i in range(len(counts))])
    C = np.concatenate([out_c[i, :counts[i]] for i in range(len(counts))])
    A = np.minimum(X, C - X)
    o = np.lexsort((A, C))
    return A[o], C[o]


def run_near(r, T, cap):
    """Run the search; the kernel keeps counting past the buffer, so if a chunk overflowed, rerun with room for it."""
    cand, candrad, lim = candidates(r, T)
    nch = 64
    while True:
        ox, oc, cnt = np.zeros((nch, cap), np.int32), np.zeros((nch, cap), np.int32), np.zeros(nch, np.int64)
        near(N, T, r, cand, candrad, ox, oc, cnt)
        if cnt.max() <= cap:
            break
        cap = int(cnt.max())
        print(f"  buffer too small, rerunning with {cap:,} per chunk", flush=True)
    A, C = collect(ox.astype(np.int64), oc.astype(np.int64), cnt)
    return A, C, len(cand), lim


# ------------------------------------------------------------------ independent exact arithmetic


def primes_upto(n):
    s = np.ones(n + 1, bool)
    s[:2] = False
    for p in range(2, math.isqrt(n) + 1):
        if s[p]:
            s[p * p::p] = False
    return np.flatnonzero(s)


PR = primes_upto(10 ** 4 + 10)


def rad_trial(v):
    """Exact radicals of an int64 array (values < 10^8) by trial division, independent of the sieve."""
    v = np.asarray(v, np.int64)
    rem = v.copy()
    out = np.ones_like(v)
    for p in PR:
        m = rem % p == 0
        if not m.any():
            continue
        out[m] *= p
        while m.any():
            rem[m] //= p
            m = rem % p == 0
    big = rem > 1                              # at most one prime factor above 10^4 for values below 10^8
    out[big] *= rem[big]
    return out


def factor(n):
    """[(p, e)] for a Python int, by trial division."""
    f, p = [], 2
    while p * p <= n:
        e = 0
        while n % p == 0:
            n //= p
            e += 1
        if e:
            f.append((p, e))
        p += 1
    if n > 1:
        f.append((n, 1))
    return f


def rad_int(n):
    return math.prod(p for p, _ in factor(n))


def phi_int(n):
    out = n
    for p, _ in factor(n):
        out -= out // p
    return out


def Phi(n):
    """Sum of phi(k) for k <= n by the hyperbola recursion Phi(n) = n(n+1)/2 - sum_{d>=2} Phi(n // d), memoised, with a
    small sieve below n^(2/3). Independent of the big totient sieve."""
    L = int(n ** (2 / 3)) + 1
    ph = np.arange(L + 1, dtype=np.int64)
    for p in range(2, L + 1):
        if ph[p] == p:
            ph[p::p] -= ph[p::p] // p
    pre = np.cumsum(ph)                        # pre[k] = sum of phi(j), j <= k (ph[0] = 0)
    memo = {}

    def F(m):
        if m <= L:
            return int(pre[m])
        if m in memo:
            return memo[m]
        res = m * (m + 1) // 2
        d = 2
        while d <= m:
            q = m // d
            d2 = m // q
            res -= (d2 - d + 1) * F(q)
            d = d2 + 1
        memo[m] = res
        return res

    return F(n)


def tilt_of(a, b, c):
    return math.log(c) / math.log(rad_int(a * b * c))


# ------------------------------------------------------------------ main


def main(out):
    t0 = time.time()
    facts = {}
    # ---- radicals
    r = rad_sieve(N)
    print(f"radical sieve to {N:,} in {time.time() - t0:.1f}s", flush=True)
    rng = np.random.default_rng(SEED)
    probe = np.concatenate([np.arange(1, 2000), rng.integers(1, N, 20000),
                            [N - 1, 6436341, 6436343, 48234375, 48234496]])
    assert np.array_equal(r[probe].astype(np.int64), rad_trial(probe)), "radical sieve disagrees with trial division"

    # ---- the hits: the pruned search with T = 1 (all c < 10^8)
    t1 = time.time()
    A, C, ncand, lim = run_near(r, 1, 4000)
    B = C - A
    print(f"search (candidates rad <= {lim}: {ncand:,}) in {time.time() - t1:.1f}s: {len(C):,} hits", flush=True)
    RA, RB, RC = (r[v].astype(np.int64) for v in (A, B, C))
    R = RA * RB * RC
    Q = np.log(C.astype(np.float64)) / np.log(R.astype(np.float64))
    X = np.log10(R.astype(np.float64))
    Y = np.log10(C.astype(np.float64)) - X

    # ---- soundness: every hit, re-verified by trial division and exact gcds
    Rt = rad_trial(A) * rad_trial(B) * rad_trial(C)
    assert np.array_equal(Rt, R)
    assert all(math.gcd(int(a), int(b)) == 1 for a, b in zip(A, B))
    assert np.all(A < B) and np.all(A + B == C) and np.all(R < C) and np.all(C < N)
    assert len(set(zip(A.tolist(), C.tolist()))) == len(C)

    # ---- completeness 1: brute force over every pair for c < 10^6
    t1 = time.time()
    nch = 64
    ba, bc, bcnt = np.zeros((nch, 1000), np.int64), np.zeros((nch, 1000), np.int64), np.zeros(nch, np.int64)
    brute(NB, r, ba, bc, bcnt)
    BA, BC = collect(ba, bc, bcnt)
    m6 = C < NB
    assert np.array_equal(BA, A[m6]) and np.array_equal(BC, C[m6]), "pruned search disagrees with brute force"
    print(f"brute force over every pair, c < {NB:,}: {len(BC):,} hits, identical ({time.time() - t1:.1f}s)", flush=True)

    # ---- completeness 2: a less-pruned search for c < 10^7 (rad(a) < c / rad(c), counted from the smaller member)
    t1 = time.time()
    idx = np.arange(1, NE, dtype=np.int64)
    order = np.lexsort((idx, r[1:NE]))
    cand_w = idx[order]
    candrad_w = r[cand_w].astype(np.int64)
    wa, wc, wcnt = np.zeros((nch, 2000), np.int64), np.zeros((nch, 2000), np.int64), np.zeros(nch, np.int64)
    search_weak(NE, r, cand_w, candrad_w, wa, wc, wcnt)
    assert wcnt.max() < 2000
    WA, WC = collect(wa, wc, wcnt)
    m7 = C < NE
    assert np.array_equal(WA, A[m7]) and np.array_equal(WC, C[m7]), "pruned search disagrees with the weak search"
    print(f"less-pruned search, c < {NE:,}: {len(WC):,} hits, identical ({time.time() - t1:.1f}s)", flush=True)
    del cand_w, candrad_w, idx, order

    # ---- the published table
    decades = {k: int(np.sum(C < 10 ** k)) for k in range(1, 9)}
    assert decades == PUBLISHED, decades
    m3 = C < 1000
    q3 = tuple(int(np.sum(Q[m3] > th)) for th in (1.0, 1.05, 1.1, 1.2, 1.3, 1.4))
    assert q3 == PUBLISHED_Q3, q3

    # ---- beam counts and the record ladder
    tilts_sorted = np.sort(Q)
    above = {f"{t:.1f}": int(len(Q) - np.searchsorted(tilts_sorted, t, side="right")) for t in BEAM_TILTS}
    assert above == {"1.0": 8987, "1.1": 1801, "1.2": 384, "1.3": 98, "1.4": 25, "1.5": 4, "1.6": 2}, above
    top2 = np.argsort(-Q)[:2]
    rec_i, ch_i = int(top2[0]), int(top2[1])
    assert (int(A[rec_i]), int(C[rec_i])) == (2, 6436343) and (int(A[ch_i]), int(C[ch_i])) == (121, 48234496)
    q_rec, q_ch = float(Q[rec_i]), float(Q[ch_i])
    for tb in (1.626, 1.627, 1.628):                    # the beam's parking range: only the record stays above
        assert int(np.sum(Q > tb)) == 1
    ladder = []
    best = 0.0
    for i in range(len(C)):
        if Q[i] > best:
            best = float(Q[i])
            ladder.append(dict(i=i, a=int(A[i]), b=int(B[i]), c=int(C[i]), tilt=best))
    assert [(d["a"], d["b"], d["c"]) for d in ladder] == [(1, 8, 9), (1, 80, 81), (3, 125, 128), (1, 2400, 2401),
                                                          (1, 4374, 4375), (2, 6436341, 6436343)], ladder
    assert [f"{d['tilt']:.4f}" for d in ladder] == ["1.2263", "1.2920", "1.4266", "1.4557", "1.5679", "1.6299"]
    facts.update(hits=int(len(C)), decades={str(k): v for k, v in decades.items()}, q_row_1000=list(q3),
                 above=above, ladder=ladder, max_q=q_rec, second_q=q_ch, rec_index=rec_i, ch_index=ch_i)
    print("decades", decades, "beam", above, flush=True)

    # ---- the record and the challenger, with Python integers
    assert 3 ** 10 * 109 == 6436341 and 23 ** 5 == 6436343 and 2 + 6436341 == 6436343
    assert rad_int(2 * 6436341 * 6436343) == 2 * 3 * 109 * 23 == 15042
    assert 11 ** 2 + 3 ** 2 * 5 ** 6 * 7 ** 3 == 121 + 48234375 == 48234496 == 2 ** 21 * 23
    assert rad_int(121 * 48234375 * 48234496) == 11 * 3 * 5 * 7 * 2 * 23 == 53130
    assert abs(tilt_of(2, 6436341, 6436343) - q_rec) < 1e-12 and abs(tilt_of(121, 48234375, 48234496) - q_ch) < 1e-12
    assert f"{q_rec:.6f}" == "1.629912" and f"{q_ch:.6f}" == "1.625991"
    ratio = 6436343 / 15042
    assert f"{ratio:.2f}" == "427.89" and round(ratio) == 428
    assert f"{math.log10(15042):.3f}" == "4.177" and f"{math.log10(ratio):.3f}" == "2.631"
    assert abs(X[rec_i] - math.log10(15042)) < 1e-12 and abs(Y[rec_i] - math.log10(ratio)) < 1e-12
    # the runner-up's chart point: higher than the record (c beats its prime product by more) but on a lower ray
    assert f"{math.log10(53130):.3f}" == "4.725" and f"{math.log10(48234496 / 53130):.3f}" == "2.958"
    assert abs(X[ch_i] - math.log10(53130)) < 1e-12 and abs(Y[ch_i] - math.log10(48234496 / 53130)) < 1e-12
    assert Y[ch_i] > Y[rec_i] and Y[ch_i] / X[ch_i] < Y[rec_i] / X[rec_i]
    facts["record"] = dict(a=2, b=6436341, c=6436343, b_factors=factor(6436341), c_factors=factor(6436343),
                           rad=15042, rad_primes=[2, 3, 109, 23], ratio=ratio, ratio_round=round(ratio), tilt=q_rec,
                           x=float(X[rec_i]), y=float(Y[rec_i]), discoverer="Reyssat", year=1987)
    facts["challenger"] = dict(a=121, b=48234375, c=48234496, a_factors=factor(121), b_factors=factor(48234375),
                               c_factors=factor(48234496), rad=53130, tilt=q_ch, x=float(X[ch_i]), y=float(Y[ch_i]),
                               discoverer="de Weger")
    # stars higher on the chart (larger y) than the record, and among the stars found before it
    facts["higher_than_record_by_y"] = int(np.sum(Y > Y[rec_i]))
    facts["higher_than_record_before_it"] = int(np.sum(Y[:rec_i] > Y[rec_i]))

    # ---- the worked examples (exact integers)
    ex = {}
    for (a, b) in ((4, 9), (1, 8)):
        c = a + b
        assert math.gcd(a, b) == 1
        ra = rad_int(a * b * c)
        ex[f"{a}+{b}"] = dict(a=a, b=b, c=c, fa=factor(a), fb=factor(b), fc=factor(c), rad=ra,
                              primes=sorted({p for n in (a, b, c) for p, _ in factor(n)}),
                              tilt=math.log(c) / math.log(ra), x=math.log10(ra), y=math.log10(c / ra), hit=ra < c)
    assert ex["4+9"]["rad"] == 78 and not ex["4+9"]["hit"] and ex["4+9"]["primes"] == [2, 3, 13]
    assert ex["4+9"]["fa"] == [(2, 2)] and ex["4+9"]["fb"] == [(3, 2)] and ex["4+9"]["fc"] == [(13, 1)]
    assert ex["1+8"]["rad"] == 6 and ex["1+8"]["hit"] and ex["1+8"]["primes"] == [2, 3]
    assert ex["1+8"]["fa"] == [] and ex["1+8"]["fb"] == [(2, 3)] and ex["1+8"]["fc"] == [(3, 2)]
    assert f"{ex['1+8']['tilt']:.4f}" == "1.2263"
    assert f"{ex['4+9']['x']:.3f}" == "1.892" and f"{ex['4+9']['y']:.3f}" == "-0.778"
    assert f"{ex['1+8']['x']:.3f}" == "0.778" and f"{ex['1+8']['y']:.3f}" == "0.176"
    facts["examples"] = ex

    # ---- below 100: every coprime sum, by brute force with exact radicals (trial division)
    small = [(a, c - a, c) for c in range(3, 100) for a in range(1, (c + 1) // 2) if math.gcd(a, c - a) == 1]
    s_hits = [(a, b, c) for a, b, c in small if rad_int(a * b * c) < c]
    assert len(small) == 1501
    assert s_hits == [(1, 8, 9), (5, 27, 32), (1, 48, 49), (1, 63, 64), (1, 80, 81), (32, 49, 81)], s_hits
    assert [(int(a), int(b), int(c)) for a, b, c in zip(A[C < 100], B[C < 100], C[C < 100])] == s_hits
    best100 = max(s_hits, key=lambda h: tilt_of(*h))
    assert best100 == (1, 80, 81) and f"{tilt_of(*best100):.4f}" == "1.2920"
    sm = np.array(small, np.int64)
    sm_rad = np.array([rad_int(a * b * c) for a, b, c in small], np.int64)
    facts["below100"] = dict(sums=len(small), hits=[list(h) for h in s_hits], best=list(best100),
                             best_tilt=tilt_of(*best100))

    # ---- the dust: every sum with rad(abc) < 100 c, by the same search with T = 100
    t1 = time.time()
    DA, DC, ncand, lim = run_near(r, T_DUST, 300000)
    DR = r[DA].astype(np.int64) * r[DC - DA].astype(np.int64) * r[DC].astype(np.int64)
    assert np.all(DR < T_DUST * DC)
    hit = DR < DC
    assert np.array_equal(DA[hit], A) and np.array_equal(DC[hit], C), "T = 100 run disagrees with the hits"
    # second method for the dust: direct enumeration of every coprime sum with c <= 20,000
    total_x, near_x = every_sum(NX, r, T_DUST)
    assert near_x == int(np.sum(DC <= NX)), (near_x, int(np.sum(DC <= NX)))
    dA, dC, dR = DA[~hit], DC[~hit], DR[~hit]
    dx = np.log10(dR.astype(np.float64))
    dy = np.log10(dC.astype(np.float64)) - dx
    win = (dx >= WX0) & (dx < WX1) & (dy >= WY0)
    print(f"dust (candidates rad <= {lim}: {ncand:,}) in {time.time() - t1:.1f}s: {len(dC):,} ordinary sums within "
          f"x100 of their prime product, {int(win.sum()):,} in the window; c <= {NX:,}: {near_x:,} of {total_x:,} "
          f"(direct enumeration agrees)", flush=True)
    facts["dust"] = dict(T=T_DUST, sums=int(len(dC)), in_window=int(win.sum()), check_cmax=NX,
                         check_all_sums=int(total_x), check_near=int(near_x))
    dxw, dyw, dcw = dx[win].astype(np.float32), dy[win].astype(np.float32), dC[win].astype(np.int64)
    del DA, DC, DR, dA, dC, dR, dx, dy

    # ---- sums covered: phi sieve, exact prefix sums on a grid of c values that the scene snaps to
    grid = np.unique(np.concatenate([
        np.arange(3, 20001), np.round(np.exp(np.linspace(math.log(20000), math.log(N - 1), 400000))),
        C, [10 ** k - 1 for k in range(1, 9)]]).astype(np.int64))
    grid = grid[(grid >= 3) & (grid <= N - 1)]
    assert grid[-1] == N - 1
    t1 = time.time()
    probes = np.array([12, 13, 97, 1000, 65536, 9999991, 48234496, N - 1], np.int64)
    S, S_all, spot = phi_prefix(N, grid, probes)
    print(f"totient sieve + prefix sums in {time.time() - t1:.1f}s", flush=True)
    for v, p in zip(spot, probes):
        assert int(v) == phi_int(int(p)), (p, v)
    S_all = int(S_all)
    assert S_all == int(S[-1])
    assert S_all == 1_519_817_738_182_953, S_all
    s99 = int(S[np.searchsorted(grid, 99)])
    assert s99 == 1501 == len(small)
    s7 = int(S[np.searchsorted(grid, 10 ** 7 - 1)])
    assert s7 == 15_198_176_213_620, s7
    assert int(S[np.searchsorted(grid, NX)]) == total_x                  # the direct enumeration's count
    # second method: the totient summatory function by the hyperbola recursion
    t1 = time.time()
    P8, P7 = Phi(N), Phi(10 ** 7)
    assert (P8 - phi_int(N) - 2) % 2 == 0 and (P8 - phi_int(N) - 2) // 2 == S_all
    assert (P7 - phi_int(10 ** 7) - 2) // 2 == s7
    upto = (P8 - 2) // 2                       # the c <= 10^8 count, NOT used on screen
    assert upto - S_all == phi_int(N) // 2 == 20_000_000
    print(f"Phi recursion agrees ({time.time() - t1:.1f}s): Phi(10^8) = {P8:,}", flush=True)
    facts.update(sums_covered=S_all, sums_covered_c_lt_1e7=s7, sums_covered_c_le_1e8_not_used=upto, Phi_1e8=P8)

    # ---- below-100 sums' chart points (for the rain)
    sx = np.log10(sm_rad.astype(np.float64))
    sy = np.log10(sm[:, 2].astype(np.float64)) - sx
    facts["window"] = [WX0, WX1, WY0, WY1]
    facts["n_max"] = N
    np.savez_compressed(out, A=A, B=B, C=C, R=R, Q=Q, X=X, Y=Y, grid=grid, S=S, dust_x=dxw, dust_y=dyw, dust_c=dcw,
                        small=sm, small_rad=sm_rad, small_x=sx, small_y=sy)
    with open(out.replace(".npz", ".json"), "w") as fh:
        json.dump(facts, fh, indent=1)
    print(json.dumps({k: v for k, v in facts.items() if k not in ("ladder", "examples")}))
    print("ladder:", [(d["a"], d["b"], d["c"], round(d["tilt"], 6)) for d in ladder])
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main(sys.argv[1])
