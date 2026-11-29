"""The edge of learning, computed: train one tiny neural network at millions of step-size pairs and map which ones learn.

Setup (the single-training-point condition of Sohl-Dickstein, "The boundary of neural network trainability is
fractal", 2024): one hidden layer of 16 tanh units in the mean-field parameterisation,

    z = x W1 / 4,   h = tanh(sqrt(2) z),   out = h . W2 / 16,   loss L = (out - y)^2,

272 weights (W1 is 16 x 16, W2 has 16), one training example (x in R^16, y in R), all drawn from a standard normal with
numpy seed 1. Full-batch gradient descent for 500 steps, the input layer with step size eta1 and the output layer with
step size eta2:  W1 <- W1 - eta1 dL/dW1,  W2 <- W2 - eta2 dL/dW2.

Each run is scored as in the paper: v_t = L_t / L_0 (capped at 10^6); it "learned" if the mean of the last 20 v_t is
below 1, and its score is -sum v_t; otherwise it "blew up" and its score is sum 1 / v_t. The sign is the verdict; the size
says how close to the edge it was.

Speed-up (exact algebra, not an approximation): with one training example every update to W1 is a multiple of x
(dL/dW1 = x (outer) dL/dz / 4), so the 16 numbers c = x W1 carry everything the network needs, and
c <- c - eta1 |x|^2 dL/dz / 4. The full 272-weight version is kept for the two demonstration runs and checked against
the fast one.

Outputs (in <workdir>): edge.json (facts), demo.npz (the two demonstration runs), key_XX.npy (the zoom keyframes,
float32 scores, row 0 = largest eta2).
    python esim.py <workdir>"""

import json
import math
import os
import sys
import time

import numba as nb
import numpy as np

WIDTH = 16
SEED = 1
STEPS = 500
MAXV = 1e6
HALF0 = 4.5              # half-width of the first view, in decades (log10 of the step size)
VIEW0 = (1.5, 1.5)       # centre of the first view: eta1 = eta2 = 10^1.5; the first view spans 10^-3 .. 10^6
# Where to zoom: found by following the edge inwards from the first view, one halving at a time, each time
# re-centring on the stretch of edge with the most edge around it, until it winds into a spiral (a choice of where to
# look; every pixel on screen is still its own training run).
TARGET = (1.5193386934697628, 1.2134634666144848)
N_KEY = 15               # keyframes 0..14, keyframe k spans HALF0 / 2^k either side of the zoom target
KEY_N = 2160             # keyframe resolution (twice the 1080-pixel map on screen)


def setup():
    rng = np.random.default_rng(SEED)
    W1 = rng.standard_normal((WIDTH, WIDTH))
    W2 = rng.standard_normal(WIDTH)
    x = rng.standard_normal(WIDTH)
    y = float(rng.standard_normal())
    return W1, W2, x, y


@nb.njit(cache=True, error_model="numpy")
def train_fast(c0, V0, xx, y, eta1, eta2, steps):
    """c0 = x W1 (16 numbers), V0 = W2, xx = |x|^2. Returns the paper's score."""
    w = c0.shape[0]
    c = c0.copy()
    V = V0.copy()
    h = np.empty(w)
    r2 = math.sqrt(2.0)
    sw = math.sqrt(w)
    v0 = 0.0
    acc_c = 0.0
    acc_d = 0.0
    last = np.zeros(20)
    for t in range(steps):
        o = 0.0
        for j in range(w):
            h[j] = math.tanh(r2 * c[j] / sw)
            o += h[j] * V[j]
        e = o / w - y
        L = e * e
        if t == 0:
            v0 = L
        v = L / v0
        if not (v < MAXV):                      # blew up (or overflowed): it sits at the cap for the remaining steps
            rem = steps - t
            acc_c += MAXV * rem
            acc_d += rem / MAXV
            for k in range(20):
                last[k] = MAXV
            break
        acc_c += v
        acc_d += 1.0 / max(v, 1e-300)
        last[t % 20] = v
        g = 2.0 * e / w
        for j in range(w):
            gz = g * V[j] * (1.0 - h[j] * h[j]) * r2 / sw
            V[j] -= eta2 * g * h[j]
            c[j] -= eta1 * xx * gz
    m = 0.0
    for k in range(20):
        m += last[k]
    if m / 20.0 < 1.0:
        return -acc_c
    return acc_d


@nb.njit(cache=True, error_model="numpy")
def train_trace(c0, V0, xx, y, eta1, eta2, steps):
    """train_fast, step for step (the same arithmetic), recording every loss, the output weights, and q, the running
    sum of eta1 * dL/dz / 4 (so W1 at step t is W1_0 - outer(x, q_t)). Stops at the step where the loss blows up."""
    w = c0.shape[0]
    c = c0.copy()
    V = V0.copy()
    q = np.zeros(w)
    h = np.empty(w)
    r2 = math.sqrt(2.0)
    sw = math.sqrt(w)
    losses = np.empty(steps)
    outs = np.empty(steps)
    Vh = np.empty((steps + 1, w))
    qh = np.empty((steps + 1, w))
    Vh[0] = V
    qh[0] = q
    v0 = 0.0
    n = 0
    for t in range(steps):
        o = 0.0
        for j in range(w):
            h[j] = math.tanh(r2 * c[j] / sw)
            o += h[j] * V[j]
        e = o / w - y
        L = e * e
        losses[t] = L
        outs[t] = o / w
        n = t + 1
        if t == 0:
            v0 = L
        if not (L / v0 < MAXV):
            break
        g = 2.0 * e / w
        for j in range(w):
            gz = g * V[j] * (1.0 - h[j] * h[j]) * r2 / sw
            V[j] -= eta2 * g * h[j]
            c[j] -= eta1 * xx * gz
            q[j] += eta1 * gz
        Vh[t + 1] = V
        qh[t + 1] = q
    return losses[:n], outs[:n], Vh[:min(n + 1, steps + 1)], qh[:min(n + 1, steps + 1)]


@nb.njit(parallel=True, cache=True)
def lr_map(c0, V0, xx, y, cx, cy, half, n, steps):
    """Scores on an n x n grid of (log10 eta1, log10 eta2) centred on (cx, cy); row 0 is the top (largest eta2)."""
    out = np.empty((n, n), np.float32)
    for p in nb.prange(n * n):
        i = p // n
        j = p % n
        l1 = cx - half + 2.0 * half * (j + 0.5) / n
        l2 = cy + half - 2.0 * half * (i + 0.5) / n
        out[i, j] = train_fast(c0, V0, xx, y, 10.0 ** l1, 10.0 ** l2, steps)
    return out


def train_full(W1, W2, x, y, eta1, eta2, steps=STEPS):
    """All 272 weights, step by step (for the two demonstration runs). Returns losses, W1s, W2s (None past a blow-up)."""
    A, V = W1.copy(), W2.copy()
    losses, A_hist, V_hist = [], [A.copy()], [V.copy()]
    for _ in range(steps):
        z = x @ A / 4.0
        h = np.tanh(math.sqrt(2.0) * z)
        e = h @ V / 16.0 - y
        L = e * e
        losses.append(L)
        if not (L / losses[0] < MAXV):
            break
        g = 2.0 * e / 16.0
        gV = g * h
        gz = g * V * (1.0 - h * h) * math.sqrt(2.0)
        gA = np.outer(x, gz) / 4.0
        A = A - eta1 * gA
        V = V - eta2 * gV
        A_hist.append(A.copy())
        V_hist.append(V.copy())
    return np.array(losses), np.array(A_hist), np.array(V_hist)


def edges(o):
    s = o > 0
    e = np.zeros(o.shape, bool)
    e[:-1] |= s[:-1] != s[1:]
    e[:, :-1] |= s[:, :-1] != s[:, 1:]
    return e


def box_dimension(o):
    """Box-counting dimension of the edge in one image: slope of log(boxes touching the edge) vs log(1 / box size)."""
    e = edges(o)
    n = e.shape[0]
    sizes, counts = [], []
    for s in (4, 8, 16, 32, 64, 128, 256):
        m = n // s * s
        b = e[:m, :m].reshape(m // s, s, m // s, s).any(axis=(1, 3))
        sizes.append(s)
        counts.append(int(b.sum()))
    sl = np.polyfit(np.log(1.0 / np.array(sizes)), np.log(np.array(counts)), 1)[0]
    return float(sl), counts


def solid(o, i, j, r):
    """True if every pixel within r of (i, j) has the same verdict as (i, j)."""
    blk = o[max(0, i - r):i + r + 1, max(0, j - r):j + r + 1]
    return bool(np.all((blk > 0) == (o[i, j] > 0)))


def main(work):
    os.makedirs(work, exist_ok=True)
    t0 = time.time()
    W1, W2, x, y = setup()
    c0, xx = x @ W1, float(x @ x)
    # the fast trainer against the 272-weight one: the same losses step by step (to rounding), at 200 step-size pairs
    rng = np.random.default_rng(7)
    worst, agree = 0.0, 0
    for _ in range(200):
        l1, l2 = rng.uniform(-3, 6, 2)
        lf = train_full(W1, W2, x, y, 10 ** l1, 10 ** l2)[0]
        lt = train_trace(c0, W2, xx, y, 10 ** l1, 10 ** l2, STEPS)[0]
        n = min(len(lf), len(lt), 8)
        worst = max(worst, float(np.max(np.abs(lf[:n] - lt[:n]) / np.maximum(np.abs(lf[:n]), 1e-300))))
        v = np.minimum(lf / lf[0], MAXV)
        agree += (len(lf) == STEPS and v[-20:].mean() < 1) == (train_fast(c0, W2, xx, y, 10 ** l1, 10 ** l2, STEPS) < 0)
    print(f"fast vs full trainer: largest relative loss difference over 8 steps {worst:.2e}; "
          f"{agree}/200 verdicts agree after 500 steps", flush=True)
    assert worst < 1e-6
    cx, cy = TARGET
    dims, blew = [], []
    for k in range(N_KEY):
        p = f"{work}/key_{k:02d}.npy"
        half = HALF0 / 2 ** k
        if os.path.exists(p):
            o = np.load(p)
        else:
            ox, oy = (VIEW0 if k == 0 else (cx, cy))
            o = lr_map(c0, W2, xx, y, ox, oy, half, KEY_N, STEPS)
            np.save(p, o)
        d, _ = box_dimension(o)
        dims.append(d)
        blew.append(float((o > 0).mean()))
        print(f"keyframe {k:2d}: half {half:.3g} decades, blew up {blew[-1]:.3f}, edge dimension {d:.3f}  "
              f"({time.time() - t0:.0f}s)", flush=True)
    # the two demonstration AIs: same eta2, eta1 a hair apart, on opposite sides of the edge, inside keyframe 14's view
    k = 14
    o = np.load(f"{work}/key_{k:02d}.npy")
    half = HALF0 / 2 ** k
    ci = KEY_N // 2                                  # keyframe 14 is centred on the target
    learned = o < 0
    k7 = np.ones((7, 7), bool)
    from scipy.ndimage import binary_erosion
    solid_l = binary_erosion(learned, k7)            # the pixel and everything within 3 pixels learned
    solid_b = binary_erosion(~learned, k7)           # ... or all blew up
    best = None
    for di in range(-300, 301, 3):
        i = ci + di
        jl = np.flatnonzero(solid_l[i, ci - 700:ci + 701]) + ci - 700
        jb = np.flatnonzero(solid_b[i, ci - 700:ci + 701]) + ci - 700
        if len(jl) == 0 or len(jb) == 0:
            continue
        sep = np.abs(jl[:, None] - jb[None, :])
        ok = (sep >= 380) & (sep <= 640)
        if not ok.any():
            continue
        mid = np.abs((jl[:, None] + jb[None, :]) / 2 - ci)
        cost = np.where(ok, abs(di) + mid, np.inf)
        p, q = np.unravel_index(np.argmin(cost), cost.shape)
        if best is None or cost[p, q] < best[0]:
            best = (float(cost[p, q]), i, int(jl[p]), int(jb[q]))
    _, i, ja, jb = best
    l2 = cy + half - 2 * half * (i + 0.5) / KEY_N
    la = cx - half + 2 * half * (ja + 0.5) / KEY_N
    lb = cx - half + 2 * half * (jb + 0.5) / KEY_N
    runs = {}
    for name, l1 in (("A", la), ("B", lb)):
        losses, outs, V_hist, q_hist = train_trace(c0, W2, xx, y, 10 ** l1, 10 ** l2, STEPS)
        fast = train_fast(c0, W2, xx, y, 10 ** l1, 10 ** l2, STEPS)
        A_hist = W1[None] - x[None, :, None] * q_hist[:, None, :]          # W1 at every step
        assert np.allclose(np.einsum("i,tij->tj", x, A_hist)[0], c0)
        v = np.minimum(losses / losses[0], MAXV)
        learned = len(losses) == STEPS and v[-20:].mean() < 1
        assert learned == (fast < 0) == (name == "A"), (name, learned, fast)
        full = train_full(W1, W2, x, y, 10 ** l1, 10 ** l2)[0]
        runs[name] = dict(l1=l1, losses=losses, outs=outs, A=A_hist, V=V_hist, score=fast, full_steps=len(full))
    A, B = runs["A"], runs["B"]
    np.savez(f"{work}/demo.npz", lossA=A["losses"], lossB=B["losses"], outA=A["outs"], outB=B["outs"],
             W1A=A["A"], W2A=A["V"], W1B=B["A"], W2B=B["V"], x=x, y=y)
    keyed = KEY_N * KEY_N * N_KEY
    facts = dict(
        width=WIDTH, weights=WIDTH * WIDTH + WIDTH, seed=SEED, steps=STEPS, y=y, x_norm2=xx,
        first_loss=float(A["losses"][0]),
        view0_centre=VIEW0, half0=HALF0, key_n=KEY_N, n_key=N_KEY, target=[cx, cy],
        runs_in_keyframes=keyed,
        blew_up_share=blew, edge_dimension=dims, edge_dimension_median=float(np.median(dims[1:])),
        demo_eta2=10 ** l2, demo_log_eta2=l2,
        demo_A=dict(log_eta1=la, eta1=10 ** la, final_loss=float(A["losses"][-1]), min_loss=float(A["losses"].min()),
                    final_ratio=float(A["losses"][-1] / A["losses"][0]), score=float(A["score"]),
                    full_trainer_steps=A["full_steps"]),
        demo_B=dict(log_eta1=lb, eta1=10 ** lb, blew_up_step=int(len(B["losses"]) - 1),
                    last_loss=float(B["losses"][-1]), score=float(B["score"]), full_trainer_steps=B["full_steps"]),
        demo_ratio=10 ** (lb - la), demo_pixels=[int(i), int(ja), int(jb)],
    )
    with open(f"{work}/edge.json", "w") as fh:
        json.dump(facts, fh, indent=1)
    print(json.dumps({k: v for k, v in facts.items() if k not in ("blew_up_share", "edge_dimension")}, indent=1))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main(sys.argv[1])
