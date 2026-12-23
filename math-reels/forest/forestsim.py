"""One extra tree burns the forest: site percolation on a 540 x 540 square grid, computed.

Plant trees on the squares in a fixed random order: order = np.random.default_rng(seed).permutation(540 * 540), square
index = row * 540 + col, and a forest with n trees is the first n squares of the order. Light every tree in the top
row; the fire spreads to the 4 touching trees (up, down, left, right), one step per layer of a breadth-first search.

* The hero (seed 75): its tipping count n* (the fewest trees for which the fire reaches the bottom row) by union-find
  with virtual top and bottom nodes, cross-checked by a binary search with the fire itself and by an incremental fire.
  Fire 1 burns the forest with n* - 1 trees, fire 2 the forest with n* trees: every tree's burn step, the BFS parents,
  the shortest burn path, and flood fills of the clusters around the tipping tree.
* The rules demo: a 24 x 24 grid with trees where default_rng(75).random((24, 24)) < 0.5.
* The mosaic: tipping counts of seeds 1 to 1,000 (union-find, cross-checked by an incremental fire and by two BFS
  fires per forest), and each forest's burn map averaged down to TILE x TILE pixels at 81 dial levels (57.00% to
  61.00% trees in steps of 0.05%) and at its own n*.
* The mean tipping density over seeds 1 to 4,000.

Outputs: <out>.npz (arrays) and <out>.json (every number shown on screen).
    python forestsim.py <out.npz>"""

import json
import math
import sys
import time
from collections import deque

import numba as nb
import numpy as np

L = 540
N = L * L
HERO_SEED = 75
MOSAIC = 1000                                     # seeds 1..1000
MEAN_SEEDS = 4000                                 # seeds 1..4000
TILE = 22                                         # mosaic tile size in pixels (540 squares -> 22 px)
LEVEL_P = np.round(np.arange(5700, 6101, 5) / 100, 2)        # dial levels in percent: 57.00, 57.05, ..., 61.00
CHECK_P = (57.0, 57.5, 58.0, 58.5, 59.0, 59.27, 59.3, 59.5, 60.0, 60.5, 61.0)
PC_LIT = 0.59274605079210                         # Jacobsen 2015 (J. Phys. A 48, 454003), quoted in the caption only
DEMO = 24


def count_at(p_percent):
    """Tree count for a density in percent: round(p * N)."""
    return int(round(p_percent / 100 * N))


# ---------------------------------------------------------------------------------------------- kernels

@nb.njit(cache=True)
def burn(occ, L):
    """Fire from every tree in row 0, spreading to the 4 neighbours. step[s] = BFS layer at which square s burns
    (-1: never), par[s] = the square it caught from (-1 for the top row). Returns (step, par, reach, first_bottom)."""
    n = L * L
    step = np.full(n, -1, np.int32)
    par = np.full(n, -1, np.int32)
    q = np.empty(n, np.int32)
    h = 0
    t = 0
    for x in range(L):
        if occ[x]:
            step[x] = 0
            q[t] = x
            t += 1
    reach = -1
    first = -1
    while h < t:
        s = q[h]
        h += 1
        y = s // L
        x = s - y * L
        if y == L - 1 and reach < 0:
            reach = step[s]
            first = s
        for d in range(4):
            if d == 0:
                if y == 0:
                    continue
                u = s - L
            elif d == 1:
                if y == L - 1:
                    continue
                u = s + L
            elif d == 2:
                if x == 0:
                    continue
                u = s - 1
            else:
                if x == L - 1:
                    continue
                u = s + 1
            if occ[u] and step[u] < 0:
                step[u] = step[s] + 1
                par[u] = s
                q[t] = u
                t += 1
    return step, par, reach, first


@nb.njit(cache=True)
def crosses(order, n, L):
    """Does fire from the top row reach the bottom row in the forest made of the first n squares of the order?"""
    occ = np.zeros(L * L, np.bool_)
    for k in range(n):
        occ[order[k]] = True
    step, par, reach, first = burn(occ, L)
    return reach >= 0


@nb.njit(cache=True)
def find(par, a):
    r = a
    while par[r] != r:
        r = par[r]
    while par[a] != r:
        nx = par[a]
        par[a] = r
        a = nx
    return r


@nb.njit(cache=True)
def tipping_uf(order, L):
    """Tipping count by union-find: add trees in order, join each to its tree neighbours, rows 0 and L-1 to virtual
    top and bottom nodes; the first count at which top and bottom share a root."""
    n = L * L
    par = np.arange(n + 2)
    occ = np.zeros(n, np.bool_)
    TOP = n
    BOT = n + 1
    for k in range(n):
        s = order[k]
        occ[s] = True
        y = s // L
        x = s - y * L
        if y == 0:
            a = find(par, s)
            b = find(par, TOP)
            if a != b:
                par[b] = a
        if y == L - 1:
            a = find(par, s)
            b = find(par, BOT)
            if a != b:
                par[b] = a
        for d in range(4):
            ny = y + (1 if d == 0 else (-1 if d == 1 else 0))
            nx = x + (1 if d == 2 else (-1 if d == 3 else 0))
            if 0 <= ny < L and 0 <= nx < L:
                u = ny * L + nx
                if occ[u]:
                    a = find(par, s)
                    b = find(par, u)
                    if a != b:
                        par[b] = a
        if find(par, TOP) == find(par, BOT):
            return k + 1
    return n


@nb.njit(cache=True)
def area_weights(L, T):
    """Exact area weights (like INTER_AREA) for averaging L cells down to T pixels along one axis: cell i puts
    w0[i] of itself into pixel j0[i] and 1 - w0[i] into pixel j0[i] + 1."""
    s = L / T
    j0 = np.empty(L, np.int64)
    w0 = np.empty(L, np.float64)
    for i in range(L):
        a = i / s
        b = (i + 1) / s
        j = int(math.floor(a + 1e-12))
        j0[i] = j
        if b <= j + 1 + 1e-12 or j == T - 1:
            w0[i] = 1.0
        else:
            w0[i] = (j + 1 - a) / (b - a)
    return j0, w0


@nb.njit(cache=True)
def _splat(img, c, L, T, j0, w0):
    y = c // L
    x = c - y * L
    jy, jx = j0[y], j0[x]
    wy, wx = w0[y], w0[x]
    img[jy, jx] += wy * wx
    if wx < 1.0:
        img[jy, jx + 1] += wy * (1 - wx)
    if wy < 1.0:
        img[jy + 1, jx] += (1 - wy) * wx
        if wx < 1.0:
            img[jy + 1, jx + 1] += (1 - wy) * (1 - wx)


@nb.njit(cache=True)
def incremental_fire(order, counts, L, T, j0, w0):
    """Plant the trees one by one; keep the burned set (every tree connected to the top row) up to date with a flood
    fill from each new tree that touches the fire. Returns the tipping count (the first count at which a bottom-row
    tree burns) and, at each count in `counts` (ascending), the burned and tree fractions averaged to T x T pixels."""
    n = L * L
    occ = np.zeros(n, np.bool_)
    burned = np.zeros(n, np.bool_)
    stack = np.empty(n, np.int32)
    bimg = np.zeros((T, T))
    timg = np.zeros((T, T))
    out_b = np.zeros((counts.shape[0], T, T))
    out_t = np.zeros((counts.shape[0], T, T))
    out_nb = np.zeros(counts.shape[0], np.int64)
    nstar = -1
    nburn = 0
    li = 0
    kmax = counts[-1]
    for k in range(kmax + 1):
        while li < counts.shape[0] and counts[li] == k:
            out_b[li] = bimg
            out_t[li] = timg
            out_nb[li] = nburn
            li += 1
        if k == kmax:
            break
        c = order[k]
        occ[c] = True
        _splat(timg, c, L, T, j0, w0)
        y = c // L
        x = c - y * L
        lit = y == 0
        if not lit:
            if y > 0 and burned[c - L]:
                lit = True
            elif y < L - 1 and burned[c + L]:
                lit = True
            elif x > 0 and burned[c - 1]:
                lit = True
            elif x < L - 1 and burned[c + 1]:
                lit = True
        if lit:
            burned[c] = True
            nburn += 1
            _splat(bimg, c, L, T, j0, w0)
            if c // L == L - 1 and nstar < 0:
                nstar = k + 1
            sp = 0
            stack[sp] = c
            sp += 1
            while sp > 0:
                sp -= 1
                s = stack[sp]
                sy = s // L
                sx = s - sy * L
                for d in range(4):
                    if d == 0:
                        if sy == 0:
                            continue
                        u = s - L
                    elif d == 1:
                        if sy == L - 1:
                            continue
                        u = s + L
                    elif d == 2:
                        if sx == 0:
                            continue
                        u = s - 1
                    else:
                        if sx == L - 1:
                            continue
                        u = s + 1
                    if occ[u] and not burned[u]:
                        burned[u] = True
                        nburn += 1
                        _splat(bimg, u, L, T, j0, w0)
                        if u // L == L - 1 and nstar < 0:
                            nstar = k + 1
                        stack[sp] = u
                        sp += 1
    s2 = (L / T) ** 2
    return nstar, out_b / s2, out_t / s2, out_nb


@nb.njit(parallel=True, cache=True)
def tipping_many(orders, L):
    out = np.zeros(orders.shape[0], np.int64)
    for r in nb.prange(orders.shape[0]):
        out[r] = tipping_uf(orders[r], L)
    return out


@nb.njit(cache=True)
def flood(occ, L, start):
    """The cluster of trees 4-connected to `start`: a mask, its size, and whether it touches the top / bottom row."""
    n = L * L
    seen = np.zeros(n, np.bool_)
    stack = np.empty(n, np.int32)
    sp = 0
    stack[sp] = start
    sp += 1
    seen[start] = True
    size = 0
    top = False
    bot = False
    while sp > 0:
        sp -= 1
        s = stack[sp]
        size += 1
        y = s // L
        x = s - y * L
        if y == 0:
            top = True
        if y == L - 1:
            bot = True
        for d in range(4):
            ny = y + (1 if d == 0 else (-1 if d == 1 else 0))
            nx = x + (1 if d == 2 else (-1 if d == 3 else 0))
            if 0 <= ny < L and 0 <= nx < L:
                u = ny * L + nx
                if occ[u] and not seen[u]:
                    seen[u] = True
                    stack[sp] = u
                    sp += 1
    return seen, size, top, bot


def burn_py(tree):
    """Reference fire in plain Python (deque BFS) for the small demo grid: burn steps, -1 where nothing burns."""
    h, w = tree.shape
    t = -np.ones((h, w), int)
    q = deque()
    for x in range(w):
        if tree[0, x]:
            t[0, x] = 0
            q.append((0, x))
    while q:
        y, x = q.popleft()
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w and tree[ny, nx] and t[ny, nx] < 0:
                t[ny, nx] = t[y, x] + 1
                q.append((ny, nx))
    return t


def order_of(seed):
    return np.random.default_rng(seed).permutation(N).astype(np.int32)


# ---------------------------------------------------------------------------------------------- main

def main(out):
    t0 = time.time()
    nb.set_num_threads(min(3, nb.config.NUMBA_NUM_THREADS))
    j0, w0 = area_weights(L, TILE)
    acc = np.zeros(TILE)
    for i in range(L):                                         # every pixel receives exactly L / TILE cells
        acc[j0[i]] += w0[i]
        if w0[i] < 1:
            acc[j0[i] + 1] += 1 - w0[i]
    assert np.allclose(acc, L / TILE)
    levels = np.array([count_at(p) for p in LEVEL_P], np.int64)
    assert len(levels) == 81 and levels[0] == count_at(57.0) and levels[-1] == count_at(61.0)

    # ------------------------------------------------ the hero forest
    order = order_of(HERO_SEED)
    nstar = int(tipping_uf(order, L))
    lo, hi = 0, N                                              # binary search with the fire itself (crossing is
    while hi - lo > 1:                                         # monotone in n: trees are only ever added)
        mid = (lo + hi) // 2
        if crosses(order, mid, L):
            hi = mid
        else:
            lo = mid
    assert hi == nstar, (hi, nstar)
    # third method: the incremental fire (trees planted one at a time), which also counts the burned trees of the
    # forests with n* - 1 and n* trees (checked against the BFS fires below)
    inc_n, _, _, inc_nb = incremental_fire(order, np.array([nstar - 1, nstar], np.int64), L, TILE, j0, w0)
    assert inc_n == nstar, (inc_n, nstar)
    tip = int(order[nstar - 1])
    tr, tc = divmod(tip, L)
    occ1 = np.zeros(N, np.bool_)
    occ1[order[:nstar - 1]] = True                            # forest 1: n* - 1 trees
    occ2 = occ1.copy()
    occ2[tip] = True                                          # forest 2: n* trees
    assert not occ1[tip] and occ1.sum() == nstar - 1 and occ2.sum() == nstar
    step1, par1, reach1, _ = burn(occ1, L)
    step2, par2, reach2, first2 = burn(occ2, L)
    b1, b2 = int((step1 >= 0).sum()), int((step2 >= 0).sum())
    assert inc_nb.tolist() == [b1, b2], (inc_nb.tolist(), b1, b2)    # fire 1 and fire 2 burned counts, second method
    last1, last2 = int(step1.max()), int(step2.max())
    assert reach1 == -1 and reach2 >= 0
    assert (step1[N - L:] < 0).all() and (step2[N - L:] >= 0).any()
    # fire 2 repeats fire 1 exactly wherever fire 1 burned
    m1 = step1 >= 0
    assert (step2[m1] == step1[m1]).all()
    # the clusters around the tipping tree, in forest 1
    nbr = {"up": (tr - 1, tc), "down": (tr + 1, tc), "left": (tr, tc - 1), "right": (tr, tc + 1)}
    clus = {}
    for name, (yy, xx) in nbr.items():
        u = yy * L + xx
        if 0 <= yy < L and 0 <= xx < L and occ1[u]:
            mask, size, top, bot = flood(occ1, L, u)
            clus[name] = dict(size=int(size), top=bool(top), bottom=bool(bot), burned_in_fire1=bool(step1[u] >= 0),
                              first=int(np.flatnonzero(mask)[0]), mask=mask)
    print("neighbours of the tipping tree:", {k: {kk: vv for kk, vv in v.items() if kk != "mask"} for k, v in clus.items()})
    up, down, right, left = clus["up"], clus["down"], clus["right"], clus["left"]
    assert up["top"] and up["burned_in_fire1"] and not up["bottom"]
    assert down["first"] == right["first"] and down["bottom"] and not down["top"] and not down["burned_in_fire1"]
    assert not left["top"] and not left["bottom"] and left["first"] not in (up["first"], down["first"])
    assert b1 + 1 + down["size"] + left["size"] == b2
    # the burned patch next to the tree is one of fire 1's top-connected clusters; check it with fire 1's steps
    assert (step1[up["mask"]] >= 0).all() and (step1[down["mask"]] < 0).all() and (step1[left["mask"]] < 0).all()
    # fire 2 burns exactly forest 1's fire plus the tree, the bottom cluster and the small cluster
    m2 = m1.copy()
    m2[tip] = True
    m2 |= down["mask"] | left["mask"]
    assert (m2 == (step2 >= 0)).all()
    catch = int(step2[tip])
    assert catch == int(step1[tip - L]) + 1                  # it catches from the burned patch above it
    # the shortest burn path: BFS parents from the first bottom-row tree reached
    path = [first2]
    while par2[path[-1]] >= 0:
        path.append(int(par2[path[-1]]))
    path = np.array(path[::-1], np.int32)
    assert len(path) == reach2 + 1 and path[0] < L and path[-1] >= N - L
    assert (step2[path] == np.arange(len(path))).all()
    dy = np.abs(np.diff(path // L))
    dx = np.abs(np.diff(path % L))
    assert ((dy + dx) == 1).all()
    assert tip in set(path.tolist())                          # every top-to-bottom route goes through the new tree
    lab = np.zeros(N, np.uint8)
    lab[up["mask"]] = 1
    lab[down["mask"]] = 2
    lab[left["mask"]] = 3
    cnt1 = np.bincount(step1[m1], minlength=last1 + 1)
    cnt2 = np.bincount(step2[step2 >= 0], minlength=last2 + 1)
    assert cnt1.sum() == b1 and cnt2.sum() == b2 and cnt1[-1] > 0 and cnt2[-1] > 0
    print(f"hero n*={nstar:,} tree row {tr} col {tc}; fire 1 {b1:,} burned, last step {last1}; fire 2 {b2:,} burned, "
          f"bottom at step {reach2}, last step {last2}; catch step {catch}; path {len(path)}", flush=True)

    # ------------------------------------------------ the rules demo
    tree = np.random.default_rng(HERO_SEED).random((DEMO, DEMO)) < 0.5
    dt = burn_py(tree)
    dstep, _, dreach, _ = burn(tree.ravel(), DEMO)
    assert (dstep.reshape(DEMO, DEMO) == dt).all()             # numba fire == plain-Python fire
    demo = dict(cells=DEMO * DEMO, trees=int(tree.sum()), burned=int((dt >= 0).sum()),
                deepest_row=int(np.nonzero(dt >= 0)[0].max()), last_step=int(dt.max()), reached_bottom=bool(dreach >= 0),
                top_row_trees=int(tree[0].sum()))
    print("demo:", demo, flush=True)

    # ------------------------------------------------ 4,000 forests: tipping counts by union-find
    ns4 = np.zeros(MEAN_SEEDS, np.int64)
    B = 200
    for b0 in range(0, MEAN_SEEDS, B):
        orders = np.stack([order_of(s) for s in range(b0 + 1, b0 + B + 1)])
        ns4[b0:b0 + B] = tipping_many(orders, L)
        if b0 % 1000 == 0:
            print(f"  union-find tipping counts: {b0 + B} forests, {time.time() - t0:.0f}s", flush=True)
    ns = ns4[:MOSAIC].copy()
    assert ns[HERO_SEED - 1] == nstar

    # ------------------------------------------------ the mosaic: incremental fire (tipping cross-check + tile images)
    nlev = len(levels) + 1                                     # 81 dial levels and the forest's own n*
    tiles_b = np.zeros((MOSAIC, nlev, TILE, TILE), np.uint8)
    tiles_t = np.zeros((MOSAIC, nlev, TILE, TILE), np.uint8)
    keys = np.zeros((MOSAIC, nlev), np.int64)                  # the tree count of each image
    kb = np.zeros((MOSAIC, nlev), np.int64)                    # burned trees in each image
    ns_inc = np.zeros(MOSAIC, np.int64)
    bfs_checked = 0
    for i in range(MOSAIC):
        o = order_of(i + 1)
        cs = np.sort(np.append(levels, ns[i]))
        n_inc, ib, it, inb = incremental_fire(o, cs, L, TILE, j0, w0)
        ns_inc[i] = n_inc
        keys[i] = cs
        kb[i] = inb
        tiles_b[i] = np.clip(np.round(ib * 255), 0, 255).astype(np.uint8)
        tiles_t[i] = np.clip(np.round(it * 255), 0, 255).astype(np.uint8)
        # second method for every forest: a BFS fire just below and at its tipping count
        assert not crosses(o, int(ns[i]) - 1, L) and crosses(o, int(ns[i]), L), i + 1
        bfs_checked += 1
        if i % 50 == 0:                                        # spot checks: images against a fresh BFS burn map
            k = int(np.searchsorted(cs, ns[i]))
            occ = np.zeros(N, np.bool_)
            occ[o[:ns[i]]] = True
            st, _, _, _ = burn(occ, L)
            bm = (st >= 0).reshape(L, L).astype(np.float64)
            tm = occ.reshape(L, L).astype(np.float64)
            import cv2
            assert int(bm.sum()) == inb[k]
            assert np.abs(cv2.resize(bm, (TILE, TILE), interpolation=cv2.INTER_AREA) - ib[k]).max() < 1e-6
            assert np.abs(cv2.resize(tm, (TILE, TILE), interpolation=cv2.INTER_AREA) - it[k]).max() < 1e-6
        if i % 200 == 0:
            print(f"  mosaic forest {i + 1}: n*={ns[i]:,}, {time.time() - t0:.0f}s", flush=True)
    assert (ns_inc == ns).all() and bfs_checked == MOSAIC
    # the hero tile at its own n* burns exactly fire 2's trees
    k75 = int(np.searchsorted(keys[HERO_SEED - 1], nstar))
    assert keys[HERO_SEED - 1, k75] == nstar and kb[HERO_SEED - 1, k75] == b2

    # ------------------------------------------------ mosaic facts
    dens = ns / N
    counts = {f"{p:.2f}": int(np.sum(ns <= count_at(p))) for p in CHECK_P}
    e_i, l_i = int(np.argmin(ns)), int(np.argmax(ns))
    assert (ns == ns[e_i]).sum() == 1 and (ns == ns[l_i]).sum() == 1
    hero_rank = int(np.sum(ns <= nstar))                       # forests tipped by the time ours does (ours included)
    lo_none = math.floor(dens.min() * 1000) / 10                # "under lo_none%: none"
    hi_all = math.ceil(dens.max() * 1000) / 10                  # "over hi_all%: all"
    assert np.sum(ns < lo_none / 100 * N) == 0 and np.sum(ns <= hi_all / 100 * N) == MOSAIC
    d4 = ns4 / N
    mean4, se4 = float(d4.mean()), float(d4.std(ddof=1) / math.sqrt(MEAN_SEEDS))
    med = float(np.median(dens))
    # the on-screen "about 59.3%" is backed by both the median and the mean, to one decimal
    assert round(med * 100, 1) == 59.3 and round(mean4 * 100, 1) == 59.3 and round(float(dens.mean()) * 100, 1) == 59.3
    assert counts["59.30"] >= MOSAIC // 2 > np.sum(ns <= count_at(59.2))
    facts = dict(
        L=L, squares=N, hero_seed=HERO_SEED,
        nstar=nstar, tip_row=tr, tip_col=tc, tip_density=nstar / N,
        fire1=dict(trees=nstar - 1, burned=b1, share=b1 / (nstar - 1), last_step=last1, reached_bottom=False,
                   deepest_row=int(np.nonzero(m1)[0].max() // L)),
        fire2=dict(trees=nstar, burned=b2, share=b2 / nstar, bottom_step=int(reach2), last_step=last2,
                   unburned=nstar - b2),
        ratio=b2 / b1,
        lens=dict(up_cluster=up["size"], down_right_cluster=down["size"], left_cluster=left["size"],
                  catch_step=catch, up_burn_step=int(step1[tip - L])),
        path_trees=int(len(path)),
        demo=demo,
        mosaic=dict(seeds=[1, MOSAIC], counts_at=counts,
                    earliest=dict(seed=e_i + 1, nstar=int(ns[e_i]), density=float(dens[e_i])),
                    latest=dict(seed=l_i + 1, nstar=int(ns[l_i]), density=float(dens[l_i])),
                    hero_rank=hero_rank, median=med, mean=float(dens.mean()),
                    none_below=lo_none, all_above=hi_all,
                    count_at_hero_rounded=int(np.sum(ns <= count_at(round(nstar / N * 100, 2))))),
        mean4000=dict(mean=mean4, se=se4, sd=float(d4.std(ddof=1)), median=float(np.median(d4)),
                      z_vs_literature=(mean4 - PC_LIT) / se4),
        literature_pc=PC_LIT,
        levels_percent=[float(p) for p in LEVEL_P],
    )
    np.savez_compressed(out, occ2=occ2.astype(np.uint8), step1=step1, step2=step2, path=path, lab=lab, tip=tip,
                        cnt1=cnt1, cnt2=cnt2, demo_tree=tree.astype(np.uint8), demo_step=dt.astype(np.int32),
                        ns=ns, ns4000=ns4, levels=levels, keys=keys, kb=kb, tiles_b=tiles_b, tiles_t=tiles_t)
    with open(out.replace(".npz", ".json"), "w") as fh:
        json.dump(facts, fh, indent=1)
    print(json.dumps({k: v for k, v in facts.items() if k != "levels_percent"}, indent=1))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main(sys.argv[1])
