"""Robin's criterion, computed. Add up the divisors of n (sigma(n)) and score it:

    score(n) = sigma(n) / (n ln ln n).

Guy Robin (1984): the Riemann Hypothesis is true exactly when score(n) < e^gamma = 1.78107... for every n > 5040.
This computes the score of every whole number from 3 to 10^8 (a divisor-sum sieve), lists the ones that reach the
line, and then follows the "champions" (the colossally abundant numbers, which carry the highest scores) out to
numbers with two million digits, using exact prime factorisations: sigma(n)/n = prod over p^a || n of
(1 - p^-(a+1)) / (1 - 1/p).

Outputs: <out>.npz (a 2-D histogram of every score, by log10 n, for drawing the cloud; per-column highs; the
champions) and <out>.json (the facts).
    python robsim.py <out.npz>"""

import heapq
import json
import math
import sys
import time

import numba as nb
import numpy as np

N = 10 ** 8
EG = math.exp(0.57721566490153286)
# the cloud: score histogram over x = log10 n and y = score
X0, X1, XB = math.log10(3), 8.0, 1800
Y0, Y1, YB = 0.0, 2.7, 1100
MAX_DIGITS = 2_000_000


@nb.njit(cache=True)
def sigma_sieve(n):
    s = np.ones(n + 1, np.int64)
    s[0] = 0
    for d in range(2, n + 1):
        for m in range(d, n + 1, d):
            s[m] += d
    return s


@nb.njit(cache=True)
def histogram(s, x0, x1, xb, y0, y1, yb):
    hist = np.zeros((xb, yb), np.int32)
    hi = np.full(xb, -1.0)
    first = np.zeros(xb, np.int64)               # smallest n in each column
    for n in range(3, s.shape[0]):
        r = s[n] / (n * math.log(math.log(n)))
        xi = int((math.log10(n) - x0) / (x1 - x0) * xb)
        if xi >= xb:
            xi = xb - 1
        yi = int((r - y0) / (y1 - y0) * yb)
        if 0 <= yi < yb:
            hist[xi, yi] += 1
        if first[xi] == 0:
            first[xi] = n
        if r > hi[xi]:
            hi[xi] = r
    return hist, hi, first


def primes_upto(n):
    s = np.ones(n + 1, bool)
    s[:2] = False
    for p in range(2, int(n ** 0.5) + 1):
        if s[p]:
            s[p * p::p] = False
    return np.flatnonzero(s)


def champions():
    """Colossally abundant numbers in order: raise prime powers in decreasing order of
    e(p, k) = log(sigma(p^k) / sigma(p^(k-1))) / log p - 1. Each prefix product is the next champion."""
    P = primes_upto(30_000_000)

    def lf(p, k):                                # log of the gain in sigma(n)/n when p's exponent goes k-1 -> k
        return math.log1p(-p ** -(k + 1.0)) - math.log1p(-p ** -float(k))

    def e_val(p, k):
        return lf(p, k) / math.log(p)

    heap = [(-e_val(2, 1), 2, 1)]
    nxt = 1
    logn = logsr = 0.0
    exact_n, exact_s = 1, 1                      # exact integers while they are small enough to check
    exps = {}
    rows = []
    while True:
        while nxt < len(P) and e_val(int(P[nxt]), 1) >= -heap[0][0]:
            q = int(P[nxt])
            heapq.heappush(heap, (-e_val(q, 1), q, 1))
            nxt += 1
        _, p, k = heapq.heappop(heap)
        heapq.heappush(heap, (-e_val(p, k + 1), p, k + 1))
        logsr += lf(p, k)
        logn += math.log(p)
        exps[p] = k
        if exact_n is not None:
            exact_n *= p
            exact_s = exact_s // ((p ** k - 1) // (p - 1)) * ((p ** (k + 1) - 1) // (p - 1))
            if exact_n > 10 ** 30:
                exact_n = None
        digits = logn / math.log(10)
        if logn > 1.0:
            r = math.exp(logsr) / math.log(logn)
            rows.append((digits, r, exact_n or 0, exact_s if exact_n else 0))
        if digits > MAX_DIGITS + 1 or nxt >= len(P) - 1:
            break
    assert nxt < len(P) - 1, "not enough primes"
    return rows


def sigma_small(n):
    s = 1
    m = n
    p = 2
    while p * p <= m:
        if m % p == 0:
            e = 1
            while m % p == 0:
                m //= p
                e *= p
            s *= (e * p - 1) // (p - 1)
        p += 1
    if m > 1:
        s *= m + 1
    return s


def main(out):
    t0 = time.time()
    s = sigma_sieve(N)
    print(f"sigma sieve to {N:,} in {time.time() - t0:.0f}s", flush=True)
    for n in (12, 5040, 10080, 99999989, 73513440):
        assert s[n] == sigma_small(n), n
    n = np.arange(3, N + 1, dtype=np.float64)
    r = s[3:] / (n * np.log(np.log(n)))
    del n
    above = np.flatnonzero(r >= EG) + 3
    after = r[5041 - 3:]
    k = int(np.argmax(after))
    near = int(np.sum(after > 1.75))
    hist, hi, first = histogram(s, X0, X1, XB, Y0, Y1, YB)
    viol = [dict(n=int(v), sigma=int(s[v]), score=float(r[v - 3])) for v in above]
    rows = champions()
    ch = np.array([(d, sc) for d, sc, _, _ in rows])
    # check the champions' scores against exact integers where they are small
    for d, sc, en, es in rows[:40]:
        if en and en <= N:
            assert s[en] == es and abs(r[en - 3] - sc) < 1e-12, (en, s[en], es)
    small_champs = [int(en) for d, sc, en, es in rows if en and en <= 10 ** 12]
    marks = {}
    for dig in (10, 100, 1000, 10_000, 100_000, 1_000_000):
        i = int(np.searchsorted(ch[:, 0], dig) - 1)
        marks[str(dig)] = dict(digits=float(ch[i, 0]), score=float(ch[i, 1]), gap=EG - float(ch[i, 1]))
    worst_after = float(np.max(ch[ch[:, 0] > math.log10(5041), 1]))
    facts = dict(
        n_max=N, checked=N - 2, e_gamma=EG, crossers=viol, crossers_count=len(viol), last_crosser=int(above[-1]),
        best_after_5040=dict(n=int(k + 5041), score=float(after[k]), gap=EG - float(after[k])),
        above_1_75_after_5040=near,
        sigma12=int(s[12]), score12=float(r[12 - 3]),
        champions=len(ch), champion_max_digits=float(ch[-1, 0]), champion_last_score=float(ch[-1, 1]),
        champion_last_gap=EG - float(ch[-1, 1]), champion_best_after_5040=worst_after,
        small_champions=small_champs[:20], marks=marks,
    )
    # every champion past 5040 stays below the line (the computation, not an assumption)
    assert worst_after < EG
    np.savez_compressed(out, hist=hist, hi=hi, first=first, champs=ch, viol=np.array([v["n"] for v in viol]),
                        viol_score=np.array([v["score"] for v in viol]), xr=np.array([X0, X1, Y0, Y1]))
    with open(out.replace(".npz", ".json"), "w") as fh:
        json.dump(facts, fh, indent=1)
    print(json.dumps({k: v for k, v in facts.items() if k != "crossers"}, indent=1))
    print("crossers:", [(v["n"], round(v["score"], 4)) for v in viol])
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main(sys.argv[1])
