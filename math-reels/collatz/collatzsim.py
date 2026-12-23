"""The Collatz problem, computed. Take a whole number; if it is even, halve it; if it is odd, triple it and add 1;
repeat. Every start ever tested reaches 1, and nobody has an accepted proof that every start does.

This runs every start from 1 to 10,000 with exact (Python) integers, checks every trajectory against a second
implementation (numba, 64-bit integers, with a table of earlier results), and builds the tree of all their paths: each
number visited is a node, joined to the number it steps to. Its traffic (how many of the 10,000 trajectories pass
through each node) is counted twice: by walking every trajectory, and by summing subtree counts in reverse
breadth-first order. The layout is a turtle walk out of 1 (each node turns the heading of the number it steps to by a
fixed angle, one for even numbers and one for odd numbers, unit length per step), rotated so that its main axis is
vertical. The angles are a drawing choice, not mathematics.

A second scan runs every start below 10^9 (numba, parallel) for the record holders of the longest trip, checked
against the published list (OEIS A006877).

Outputs: <out>.npz (the tree: values, positions, depths, parents, traffic) and <out>.json (every fact on screen).
    python collatzsim.py <out.npz>
    python collatzsim.py steps 27 97 871      # replies to comments: exact steps and highest point for any n"""

import json
import math
import sys
import time
from collections import deque

import numba as nb
import numpy as np

N = 10_000
ANG_EVEN, ANG_ODD = 0.12, -0.22                   # layout choice: the turn at even and at odd numbers (radians)
POW = 71                                          # every start below 2^71 has been checked (Barina, 2025)
RECORDS_LIMIT = 10 ** 9
TABLE = 10 ** 7
# OEIS A006877: starts that take more steps than every smaller start (the published list, up to 10^9)
A006877 = [1, 2, 3, 6, 7, 9, 18, 25, 27, 54, 73, 97, 129, 171, 231, 313, 327, 649, 703, 871, 1161, 2223, 2463,
           2919, 3711, 6171, 10971, 13255, 17647, 23529, 26623, 34239, 35655, 52527, 77031, 106239, 142587, 156159,
           216367, 230631, 410011, 511935, 626331, 837799, 1117065, 1501353, 1723519, 2298025, 3064033, 3542887,
           3732423, 5649499, 6649279, 8400511, 11200681, 14934241, 15733191, 31466382, 36791535, 63728127,
           127456254, 169941673, 226588897, 268549803, 537099606, 670617279]
# OEIS A006884 / A006885: starts that climb higher than every smaller start, and how high (below 10^4)
A006884 = [1, 2, 3, 7, 15, 27, 255, 447, 639, 703, 1819, 4255, 4591, 9663]
A006885 = [1, 2, 16, 52, 160, 9232, 13120, 39364, 41524, 250504, 1276936, 6810136, 8153620, 27114424]


# ------------------------------------------------------------ exact helpers (Python integers, any size)

def collatz_step(n):
    return n // 2 if n % 2 == 0 else 3 * n + 1


def trajectory(n):
    """[n, ..., 1], exact."""
    n = int(n)
    if n < 1:
        raise ValueError("start must be a positive whole number")
    out = [n]
    while n != 1:
        n = collatz_step(n)
        out.append(n)
    return out


def collatz_steps(n):
    """Exact for any positive whole number n: (steps to reach 1, highest value reached, the step where it is first
    reached, odd steps). Use it for replies to 'I tried 97...'."""
    n = int(n)
    if n < 1:
        raise ValueError("start must be a positive whole number")
    steps, peak, at, odd = 0, n, 0, 0
    while n != 1:
        if n % 2:
            n = 3 * n + 1
            odd += 1
        else:
            n //= 2
        steps += 1
        if n > peak:
            peak, at = n, steps
    return steps, peak, at, odd


# ------------------------------------------------------------ second method (numba, int64, table of earlier results)

@nb.njit(cache=True)
def steps_table(n_max):
    """steps[n] and peak[n] for n <= n_max: iterate until the value drops below the start, then add the table."""
    st = np.zeros(n_max + 1, np.int32)
    pk = np.zeros(n_max + 1, np.int64)
    pk[1] = 1
    for n in range(2, n_max + 1):
        m = n
        c = 0
        p = n
        while m >= n:
            if m & 1:
                m = 3 * m + 1
                if m > p:
                    p = m
            else:
                m >>= 1
            c += 1
        st[n] = c + st[m]
        pk[n] = max(p, pk[m])
    return st, pk


LIM64 = (2 ** 63 - 2) // 3                       # 3m + 1 stays inside a signed 64-bit integer for m <= this


@nb.njit(cache=True)
def steps_via_table(n, st_tab):
    """Steps for one start: iterate until the value is inside the table, then add the table. -1 on overflow."""
    T = st_tab.shape[0] - 1
    m = n
    cnt = 0
    while m > T:
        if m & 1:
            if m > LIM64:
                return -1
            m = 3 * m + 1
        else:
            m >>= 1
        cnt += 1
    return cnt + st_tab[m]


@nb.njit(parallel=True, cache=True)
def records_scan(lo, hi, st_tab, nchunks):
    """Every start in [lo, hi): the local step-count records of each chunk (in order), the total number of steps,
    and an overflow flag."""
    cap = 128
    rec_n = np.zeros((nchunks, cap), np.int64)
    rec_s = np.zeros((nchunks, cap), np.int64)
    rec_c = np.zeros(nchunks, np.int64)
    tot = np.zeros(nchunks, np.int64)
    over = np.zeros(nchunks, np.int64)
    size = (hi - lo + nchunks - 1) // nchunks
    for c in nb.prange(nchunks):
        a = lo + c * size
        b = min(hi, a + size)
        best = -1
        for n in range(a, b):
            s = steps_via_table(n, st_tab)
            if s < 0:
                over[c] = 1
                continue
            tot[c] += s
            if s > best:
                best = s
                k = rec_c[c]
                if k < cap:
                    rec_n[c, k] = n
                    rec_s[c, k] = s
                rec_c[c] = k + 1
    return rec_n, rec_s, rec_c, tot, over


def records_below(limit):
    t0 = time.time()
    st, _ = steps_table(TABLE)
    st16 = st.astype(np.int16)
    assert int(st.max()) < 32767
    # the table method against exact integers, on a seeded sample of starts and on the published record holders
    rng = np.random.default_rng(1937)
    sample = [int(v) for v in rng.integers(TABLE, limit, 3000)] + A006877[-12:]
    for n in sample:
        assert steps_via_table(n, st16) == collatz_steps(n)[0], n
    rec_n, rec_s, rec_c, tot, over = records_scan(1, limit, st16, 400)
    assert not over.any(), "64-bit overflow in the 10^9 scan"
    assert rec_c.max() < 128
    recs, best = [], -1
    for c in range(rec_n.shape[0]):
        for k in range(int(rec_c[c])):
            if rec_s[c, k] > best:
                best = int(rec_s[c, k])
                recs.append((int(rec_n[c, k]), best))
    total = int(tot.sum())
    print(f"records below {limit:,}: {len(recs)} record holders, last {recs[-1]} in {time.time() - t0:.0f}s",
          flush=True)
    return recs, total


# ------------------------------------------------------------ the tree of 1..N

def build(n_max):
    succ = {}                                     # every number visited (except 1) -> the number it steps to
    steps = np.zeros(n_max + 1, np.int64)
    peak = np.zeros(n_max + 1, np.int64)
    peak_at = np.zeros(n_max + 1, np.int64)
    odd_steps = 0
    walk_traffic = {}                             # method 1: walk every trajectory and count the visits
    for n in range(1, n_max + 1):
        tr = trajectory(n)
        steps[n] = len(tr) - 1
        peak[n] = max(tr)
        peak_at[n] = tr.index(peak[n])
        for a, b in zip(tr[:-1], tr[1:]):
            succ[a] = b
            odd_steps += a % 2
        for v in tr:
            walk_traffic[v] = walk_traffic.get(v, 0) + 1
    children = {}
    for a, b in succ.items():
        children.setdefault(b, []).append(a)
    for v in children:
        children[v].sort()
    # breadth-first from 1: the order, depths and the turtle layout
    order, depth, parent_of = [1], {1: 0}, {1: None}
    q = deque([1])
    while q:
        p = q.popleft()
        for c in children.get(p, []):
            depth[c] = depth[p] + 1
            parent_of[c] = p
            order.append(c)
            q.append(c)
    idx = {v: i for i, v in enumerate(order)}
    nn = len(order)
    vals = np.array(order, np.int64)
    dep = np.array([depth[v] for v in order], np.int32)
    par = np.array([-1] + [idx[parent_of[v]] for v in order[1:]], np.int32)
    # method 2: subtree counts summed in reverse breadth-first order
    traffic = np.array([1 if v <= n_max else 0 for v in order], np.int64)
    for i in range(nn - 1, 0, -1):
        traffic[par[i]] += traffic[i]
    for i, v in enumerate(order):
        assert traffic[i] == walk_traffic[v], v
    # the layout: a turtle walk out of 1
    head = np.zeros(nn)
    pos = np.zeros((nn, 2))
    for i in range(1, nn):
        h = head[par[i]] + (ANG_EVEN if vals[i] % 2 == 0 else ANG_ODD)
        head[i] = h
        pos[i] = pos[par[i]] + (math.cos(h), math.sin(h))
    Q = pos - pos.mean(0)
    _, v = np.linalg.eigh(Q.T @ Q)
    ax = v[:, -1]
    rot = math.pi / 2 - math.atan2(ax[1], ax[0])
    R = np.array([[math.cos(rot), -math.sin(rot)], [math.sin(rot), math.cos(rot)]])
    P = pos @ R.T
    if P[:, 1].mean() < 0:                        # a half turn (not a mirror): the tree grows up out of 1
        P = -P
        rot += math.pi
    P -= P[0]
    return dict(succ=succ, steps=steps, peak=peak, peak_at=peak_at, odd_steps=odd_steps, order=order, idx=idx,
                vals=vals, dep=dep, par=par, traffic=traffic, pos=P, head=head + rot, children=children)


def main(out):
    t0 = time.time()
    T = build(N)
    steps, peak, peak_at, idx = T["steps"], T["peak"], T["peak_at"], T["idx"]
    vals, dep, par, traffic = T["vals"], T["dep"], T["par"], T["traffic"]
    nn = len(vals)
    print(f"tree of 1..{N:,}: {nn:,} numbers in {time.time() - t0:.1f}s", flush=True)

    # second method for every trajectory: numba int64 with a table of earlier results
    st2, pk2 = steps_table(N)
    assert np.array_equal(st2[1:], steps[1:]) and np.array_equal(pk2[1:], peak[1:])
    # depth in the tree (breadth-first from 1) is the number of steps, for every number visited
    for i, v in enumerate(vals):
        assert dep[i] == collatz_steps(int(v))[0]
    # a tree: every number but 1 has exactly one successor, so 21,664 numbers make 21,663 segments
    assert len(T["succ"]) == nn - 1 and par[0] == -1 and (par[1:] >= 0).all()
    total_steps = int(steps[1:].sum())
    assert total_steps == int(dep[[idx[n] for n in range(1, N + 1)]].sum())
    # every start reaches 1, and 1 carries all of them
    assert traffic[0] == N
    # the published record lists, below 10^4
    rec, best = [], -1
    for n in range(1, N + 1):
        if steps[n] > best:
            best = int(steps[n])
            rec.append(n)
    assert rec == [a for a in A006877 if a <= N], rec
    prec, hi = [], 0
    for n in range(1, N + 1):
        if peak[n] > hi:
            hi = int(peak[n])
            prec.append((n, hi))
    assert [a for a, _ in prec] == A006884 and [b for _, b in prec] == A006885, prec

    # the worked examples
    six = trajectory(6)
    assert six == [6, 3, 10, 5, 16, 8, 4, 2, 1]
    t27 = trajectory(27)
    s27, p27, a27, _ = collatz_steps(27)
    assert (s27, p27, a27) == (111, 9232, 77) and len(t27) == 112 and t27[a27] == 9232
    # the highest point of all, and who reaches it
    top = int(np.argmax(peak[1:]) + 1)
    top_steps, top_peak, top_at, _ = collatz_steps(top)
    assert top == 9663 and top_peak == 27114424 == int(vals.max())
    assert int(peak_at[27]) == a27 and int(peak_at[top]) == top_at       # the tree build agrees on the peak steps
    # arrivals: the cumulative stopping-time histogram
    hist = np.bincount(steps[1:], minlength=int(steps.max()) + 1)
    cum = np.cumsum(hist)
    assert cum[-1] == N and int(steps.max()) == int(dep.max())
    marks = {k: int(cum[k]) for k in (25, 50, 75, 100, 150, 200, 250, int(steps.max()))}
    median = float(np.median(steps[1:]))
    kmax = int(np.argmax(hist))
    # the last ones home: still falling after step 240
    last = sorted(((int(steps[n]), n) for n in range(1, N + 1) if steps[n] > 240), key=lambda t: (t[0], t[1]))
    assert last == [(241, 9887), (241, 9897), (243, 6591), (246, 8959), (251, 7963), (256, 6943), (259, 9257),
                    (261, 6171)], last
    # the scene brings them on when STILL FALLING first reads 8: after step 238 (7,422 and 7,423 land at 238, and
    # nobody lands at 239 or 240, so it is the same 8); the numba table (second method) gives the same list
    assert sorted((int(steps[n]), n) for n in range(1, N + 1) if steps[n] > 238) == last
    assert sorted(n for n in range(1, N + 1) if steps[n] == 238) == [7422, 7423]
    assert sorted((int(st2[n]), n) for n in range(1, N + 1) if st2[n] > 238) == last
    # traffic through the trunk, through 5 and through 32
    tr = {v: int(traffic[idx[v]]) for v in (1, 2, 4, 8, 16, 5, 32, 10, 3, 6)}
    via5 = sum(1 for n in range(1, N + 1) if 5 in trajectory(n))
    via16 = sum(1 for n in range(1, N + 1) if 16 in trajectory(n))
    assert via5 == tr[5] and via16 == tr[16] and tr[16] == tr[5] + tr[32] + 1
    not16 = sorted(n for n in range(1, N + 1) if 16 not in trajectory(n))
    assert not16 == [1, 2, 4, 8]
    odd_frac = T["odd_steps"] / total_steps
    # 2^71, exactly
    p71 = 2 ** POW
    assert str(p71) == "2361183241434822606848" and p71 == int("1" + "0" * POW, 2)
    # drift: every trajectory loses log2(n) bits over its steps
    bits = math.lgamma(N + 1) / math.log(2)
    assert abs(bits - sum(math.log2(n) for n in range(1, N + 1))) < 1e-6
    drift = -bits / total_steps
    drift_h = (math.log2(3) - 2) / 3

    # the 10^9 scan (records of the longest trip), against the published list
    recs, tot9 = records_below(RECORDS_LIMIT)
    assert [n for n, _ in recs] == A006877, [n for n, _ in recs][len(A006877) - 3:]
    rec9 = recs[-1]
    assert rec9 == (670617279, 986) and collatz_steps(670617279)[0] == 986
    for n, s in recs:                             # every record holder, again with exact integers
        assert collatz_steps(n)[0] == s, n

    facts = dict(
        n_max=N, total_steps=total_steps, odd_steps=T["odd_steps"], odd_frac=odd_frac,
        nodes=nn, segments=nn - 1, max_depth=int(dep.max()), max_steps=int(steps.max()),
        six=six, six_steps=len(six) - 1, six_peak=max(six),
        t27=[int(v) for v in t27], t27_steps=s27, t27_peak=p27, t27_peak_step=a27,
        top=dict(start=top, peak=top_peak, peak_step=top_at, steps=top_steps),
        nodes_above_n=int((vals > N).sum()),
        arrivals=marks, median=median, max_arrivals=dict(step=kmax, count=int(hist[kmax])),
        last8=[dict(n=n, steps=s) for s, n in last], still_falling_after_240=len(last),
        still_falling_after_238=int((steps[1:] > 238).sum()), land_at_238=[7422, 7423],
        traffic=tr, via5=via5, via16=via16, not_via16=not16, pct_via5=100 * via5 / N,
        pow71=str(p71), pow=POW,
        drift_bits_per_step=drift, drift_heuristic=drift_h,
        records_1e9=dict(limit=RECORDS_LIMIT, start=rec9[0], steps=rec9[1], holders=len(recs),
                         total_steps=tot9),
        a006877_checked=len(recs), angles=dict(even=ANG_EVEN, odd=ANG_ODD),
    )
    assert facts["still_falling_after_240"] == facts["still_falling_after_238"] == 8 and last[-1] == (261, 6171)
    assert marks == {25: 540, 50: 3059, 75: 5141, 100: 6252, 150: 9000, 200: 9953, 250: 9996, 261: 10000}, marks
    assert (total_steps, facts["odd_steps"], nn) == (849666, 282022, 21664)
    assert (tr[16], tr[5], tr[32], kmax, int(hist[kmax]), median) == (9996, 9400, 595, 52, 190, 73.0)
    np.savez_compressed(out, vals=vals, depth=dep, parent=par, traffic=traffic, pos=T["pos"], head=T["head"],
                        steps=steps, peak=peak, hist=hist, start_idx=np.array([idx[n] for n in range(1, N + 1)]))
    with open(out.replace(".npz", ".json"), "w") as fh:
        json.dump(facts, fh, indent=1)
    show = {k: v for k, v in facts.items() if k not in ("t27",)}
    print(json.dumps(show, indent=1))
    print(f"done in {time.time() - t0:.0f}s")


def replies(args):
    for a in args:
        s, p, at, odd = collatz_steps(int(a))
        print(f"{int(a):,}: {s:,} steps to reach 1 ({odd:,} of them 3n+1), highest point {p:,} at step {at:,}")


if __name__ == "__main__":
    if sys.argv[1] == "steps":
        replies(sys.argv[2:])
    else:
        main(sys.argv[1])
