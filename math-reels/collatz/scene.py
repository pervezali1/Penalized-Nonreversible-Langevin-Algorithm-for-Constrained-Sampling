"""Collatz: pick any number; even, halve it; odd, triple it and add 1; repeat. It falls to 1, and nobody can prove
it always will. The rule on 6, then 27's climb to 9,232 and fall, then every start up to 10,000 as one tree (each
number joined to the number it steps to, grown ring by ring out of 1, widths and brightness by how many of the 10,000
paths pass through), the highest flight (9,663 climbs to 27,114,424), then all 10,000 released at once in lockstep:
the river through 5 and 16, and the last eight home, 6,171 last after 261 steps. Then the catches: every start below
2^71 has been checked by computer; in July 2026 a 'disproof' passed a proof checker through a bug in the checker;
there is still no accepted proof. The first 2.4 s continue the end of the loop.
    frame(f) -> uint8 1080x1920 RGB"""

import json
import math
import os
import sys

import cv2
import numba as nb
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from textkit import (H, W, cells_width, dither, ease_out_back, ease_out_cubic, font, layer,  # noqa: E402
                     linear_to_srgb, over, rgb, show_cells, show_tracked, smooth, srgb_to_linear,
                     surf_rgba, tracked_width)

FPS, N_FRAMES = 60, 1800
DUR = N_FRAMES / FPS
WIPE = (2.4, 2.9)
CYAN, MAGENTA, AMBER, WHITE = "#2EE6FF", "#FF3D7F", "#FFC94D", "#F5F7FF"
SLATE = "#7C88B5"
CX = 470
MAX_TEXT_W = 820
CATCH2_STORY = True             # the July 2026 story (independent sources agree); False shows the fallback card
# the root, and the camera: pixels per unit step of the layout, with 1 pinned at (RX, RY)
RX, RY = 455.0, 1540.0
TOP_Y = 620.0                   # the whole tree fits between RY and here (the top 0.2% of tips may poke out)
X_L, X_R = 40.0, 1010.0         # ... and between these
TILT = math.radians(-20.0)      # the camera's roll for the whole tree (a framing choice: the tree leans like a plume)
S_RULE, S_27, S_ZOOM = 92.0, 8.6, 34.0
# the timeline (seconds)
RULE = (3.05, 5.25)             # 6 -> 1, one step at a time
Z1 = (5.55, 6.25)               # zoom out for 27
UP27 = (6.15, 7.65)             # 27: steps 0 -> 77 (9,232)
DN27 = (8.05, 8.95)             # 27: steps 77 -> 111
GROW = (9.9, 11.9)              # rings 0 -> 261 (the camera pulls back with the growing tree)
Z2 = (9.75, GROW[1])            # 27's labels and HUD give way to the tree
FLIGHT = (12.35, 13.55)         # the 9,663 flight, tip to root
REL0, GO = 14.4, 14.65          # the release: sparks appear on their numbers, then fall one step per frame
DECEL = (226.0, 238.0)          # ... slowing down over these steps
R_END = 12.0                    # ... to this many steps per second for the finale
Z3 = (16.6, 17.4)               # zoom in on the root
Z4 = (21.35, 22.15)             # zoom back out
MASK_RAMP = (0.35, 0.5)         # the text area is kept clear from this long before Z3 to this long after Z4
RAIN0 = 21.4                    # the perpetual rain starts (40 sparks per second, one step every 2 frames)
RAIN_RATE, RAIN_SPS, RAIN_SEED = 40, 30.0, 75
CATCH1 = 21.45                  # the first catch: every number below 2^71 has been checked
CATCH2 = 23.85                  # the second: the July 2026 'disproof' (or the fallback card)
CATCH3 = 27.0                   # the third: no accepted proof; the HUD returns to the end state
TICK = (21.6, 23.0)             # the 2^k ticker rolls up to k = 71
DIM = (21.5, 26.9)              # the coral dims to 60% under the catches
GLITCH = round(CATCH2 + 0.05, 6)   # 6 frames of RGB split on the ticker, from this frame (GLITCH * FPS) on
GLITCH_F = int(round(GLITCH * FPS))
LAST_N = 8
LAST_TAG = (None, 21.5)         # '6,171: last home' holds until here (it appears when 6,171 lands), then fades


def fmt(n):
    return f"{int(n):,}"


def mix(c0, c1, u):
    return tuple(a + (b - a) * u for a, b in zip(rgb(c0), rgb(c1)))


def parity_col(v):
    """The colour code the rule beat teaches: even numbers cyan (halve), odd numbers magenta (3n + 1)."""
    return CYAN if int(v) % 2 == 0 else MAGENTA


# ------------------------------------------------------------ the release clock (steps as a function of time)

def _release_table():
    ks = np.linspace(0, 262, 26201)
    u = np.clip((ks - DECEL[0]) / (DECEL[1] - DECEL[0]), 0, 1)
    r = 60.0 + (R_END - 60.0) * u * u * (3 - 2 * u)
    dt = np.diff(ks) / (0.5 * (r[1:] + r[:-1]))
    return ks, GO + np.concatenate([[0.0], np.cumsum(dt)])


_KS, _KT = _release_table()


def release_step(te):
    """Fractional release step at effective time te (exactly one step per frame up to step 226)."""
    if te <= GO:
        return 0.0
    if te >= _KT[-1]:
        return float(_KS[-1])
    return float(np.interp(te, _KT, _KS))


def release_time(k):
    return float(np.interp(k, _KS, _KT))


def log_lerp(a, b, u):
    return math.exp(math.log(a) + (math.log(b) - math.log(a)) * u)


# ------------------------------------------------------------ timing shared with the soundtrack

def prog6(te):
    """How far along 6's path the drawing head is (0 at 6, 8 at 1); its integer part is the step shown."""
    p = 8 * min(max((te - RULE[0]) / (RULE[1] - RULE[0]), 0.0), 1.0)
    k = int(p)
    return k + smooth(p - k) if k < 8 else 8.0


def prog27(te, pk, n):
    """How far along 27's path the head is: up to the peak (step pk) over UP27, the rest (to step n) over DN27."""
    if te < DN27[0]:
        return pk * smooth01((te - UP27[0]) / (UP27[1] - UP27[0]))
    return pk + (n - pk) * smooth01((te - DN27[0]) / (DN27[1] - DN27[0]))


def ring_at(te, max_depth):
    """The ring (steps out from 1) the growing tree has reached: an integer at every frame."""
    u = min(max((te - GROW[0]) / (GROW[1] - GROW[0]), 0.0), 1.0)
    return int(math.floor(max_depth * (u * u * (3 - 2 * u)) + 1e-9))


def ticker_k(te, pw):
    """The exponent shown by the 2^k ticker."""
    v = min(max((te - TICK[0]) / (TICK[1] - TICK[0]), 0.0), 1.0)
    return max(1, int(math.floor(1 + (pw - 1) * (1 - (1 - v) ** 2.2) + 1e-9)))


def rain_schedule(leaves):
    """Launch times and tips of the perpetual rain: 40 a second from RAIN0, defined up to te = DUR + WIPE[1]."""
    rng = np.random.default_rng(RAIN_SEED)
    n = int((DUR + WIPE[1] - RAIN0) * RAIN_RATE) + 1
    t = RAIN0 + np.arange(n) / RAIN_RATE
    tips = leaves[rng.integers(0, len(leaves), n)]
    return t, tips


@nb.njit(cache=True)
def splat(img, xs, ys, ws, cr, cg, cb, sig):
    """Additive Gaussian sprites into a linear-light (H, W, 3) image."""
    h, w = img.shape[0], img.shape[1]
    rad = int(3.0 * sig) + 1
    inv = 1.0 / (2.0 * sig * sig)
    for i in range(xs.shape[0]):
        x, y = xs[i], ys[i]
        if x < -rad or y < -rad or x >= w + rad or y >= h + rad or ws[i] <= 0:
            continue
        ix, iy = int(x), int(y)
        for yy in range(iy - rad, iy + rad + 2):
            if yy < 0 or yy >= h:
                continue
            dy = yy - y
            for xx in range(ix - rad, ix + rad + 2):
                if xx < 0 or xx >= w:
                    continue
                dx = xx - x
                g = math.exp(-(dx * dx + dy * dy) * inv) * ws[i]
                if g < 1e-4:
                    continue
                img[yy, xx, 0] += g * cr[i]
                img[yy, xx, 1] += g * cg[i]
                img[yy, xx, 2] += g * cb[i]


class Scene:
    S_FULL = 4.18

    def __init__(self, data_path):
        d = np.load(data_path)
        with open(data_path.replace(".npz", ".json")) as fh:
            self.meta = m = json.load(fh)
        self.vals = d["vals"]
        self.P = d["pos"]
        self.par = d["parent"]
        self.dep = d["depth"]
        self.tr = d["traffic"]
        self.start = d["start_idx"]
        self.steps = d["steps"][1:]
        self.idx = {int(v): i for i, v in enumerate(self.vals)}
        nn = len(self.vals)
        assert nn == m["nodes"] and int(self.dep.max()) == m["max_depth"]
        self.cam = (1.0, 1.0, 0.0)
        # the scale that fits the whole (rolled) tree in the frame (the outermost 0.2% of tips may poke out)
        self.by_depth = np.argsort(self.dep, kind="stable")
        Scene.S_FULL = self.fit_scale(nn, TILT)
        self._growth_camera(m["max_depth"])
        # per-segment look (segment i joins node i to its parent): traffic sets width, brightness, whiteness
        f = np.log(self.tr + 1.0) / math.log(m["n_max"] + 1.0)
        even = (self.vals % 2 == 0)
        base = np.where(even[:, None], np.array(rgb(CYAN)), np.array(rgb(MAGENTA)))
        wm = (f ** 4)[:, None]
        self.seg_col = base * (1 - wm) + wm
        self.seg_a = np.clip(0.30 + 0.70 * f, 0, 1)
        self.seg_w = 0.6 + 6.0 * f ** 3
        self.order = np.argsort(self.tr, kind="stable")
        self.order = self.order[self.order != 0]
        # cumulative facts by ring (depth): numbers in the tree, and the highest of them
        self.ring_count = np.cumsum(np.bincount(self.dep, minlength=m["max_depth"] + 1))
        hi = np.zeros(m["max_depth"] + 1, np.int64)
        np.maximum.at(hi, self.dep, self.vals)
        self.ring_high = np.maximum.accumulate(hi)
        assert self.ring_count[-1] == m["nodes"] and self.ring_high[-1] == m["top"]["peak"]
        # arrivals: how many of the 10,000 have reached 1 after k steps (the cumulative stopping-time histogram)
        self.cum = np.cumsum(np.bincount(self.steps, minlength=m["max_steps"] + 1))
        for k, v in m["arrivals"].items():
            assert self.cum[int(k)] == v
        # every start's path, as node indices, one per step (then parked at 1)
        K = m["max_steps"] + 2
        path = np.zeros((len(self.start), K), np.int32)
        cur = self.start.astype(np.int64).copy()
        for k in range(K):
            path[:, k] = cur
            cur = np.where(self.par[cur] >= 0, self.par[cur], 0)
        self.path = path
        # the worked examples and highlights, as node chains from the start to 1
        self.p6 = [self.idx[v] for v in m["six"]]
        self.p27 = [self.idx[v] for v in m["t27"]]
        self.t27 = m["t27"]
        top = m["top"]["start"]
        self.pflight = list(self.path[top - 1, :m["top"]["steps"] + 1])
        self.last8 = [(e["n"], e["steps"]) for e in m["last8"]]
        assert len(self.last8) == LAST_N and int(np.sum(self.steps > 238)) == LAST_N
        # the labelled list, against the step counts themselves: the 8 still falling after step 238, in landing order
        assert sorted((int(self.steps[i]), int(i) + 1) for i in np.flatnonzero(self.steps > 238)) == \
            [(st, n) for n, st in self.last8] and m["still_falling_after_238"] == LAST_N
        # the rain
        child = np.zeros(nn, bool)
        child[self.par[self.par >= 0]] = True
        leaves = np.flatnonzero(~child)
        self.rain_t, self.rain_tip = rain_schedule(leaves)
        rp = np.zeros((len(self.rain_tip), K), np.int32)
        cur = self.rain_tip.astype(np.int64).copy()
        for k in range(K):
            rp[:, k] = cur
            cur = np.where(self.par[cur] >= 0, self.par[cur], 0)
        self.rain_path = rp
        self.rain_d = self.dep[self.rain_tip]
        self.bg = self._background()
        yy = np.arange(H, dtype=np.float32)
        self.top_mask = np.array([smooth01((y - 600.0) / 170.0) for y in yy], np.float32)[:, None, None]
        self._ccache = {}
        self.cues = self._cues()

    # ------------------------------------------------------------ the camera

    def fit_scale(self, n, th):
        """Pixels per layout unit that fit the n nodes nearest 1 (by depth), rolled by th, in the frame."""
        ii = self.by_depth[:n]
        c, sn = math.cos(th), math.sin(th)
        qx = self.P[ii, 0] * c - self.P[ii, 1] * sn
        qy = self.P[ii, 0] * sn + self.P[ii, 1] * c
        ey = float(np.percentile(qy, 99.8))
        x0, x1 = (float(v) for v in np.percentile(qx, [0.2, 99.8]))
        s = (RY - TOP_Y) / max(ey, 1e-3)
        if x1 > 0:
            s = min(s, (X_R - RX) / x1)
        if x0 < 0:
            s = min(s, (RX - X_L) / -x0)
        return s

    def _growth_camera(self, max_depth):
        """While the tree grows: hold 27's framing until the tree reaches the edge of the frame, then pull back with
        it, rolling to TILT. A table in time, smoothed, ending exactly on (S_FULL, TILT)."""
        cnt = np.cumsum(np.bincount(self.dep, minlength=max_depth + 1))
        t0, t1 = GROW[0] - 0.6, GROW[1] + 0.9
        tt = np.arange(t0, t1 + 1e-9, 1 / 120)
        th = np.array([TILT * smooth01((x - GROW[0]) / (GROW[1] - GROW[0])) for x in tt])
        ls = np.empty(len(tt))
        for j, x in enumerate(tt):
            u = smooth01((x - GROW[0]) / (GROW[1] - GROW[0]))
            rc = max_depth * u
            r0 = min(int(rc), max_depth)
            r1 = min(r0 + 1, max_depth)
            a = math.log(self.fit_scale(int(cnt[r0]), th[j]))
            b = math.log(self.fit_scale(int(cnt[r1]), th[j]))
            ls[j] = min(math.log(S_27), a + (b - a) * (rc - r0))
        sig = 0.12 * 120
        k = np.arange(-int(4 * sig), int(4 * sig) + 1)
        ker = np.exp(-0.5 * (k / sig) ** 2)
        ker /= ker.sum()
        pad = len(k) // 2
        ls = np.convolve(np.concatenate([np.full(pad, ls[0]), ls, np.full(pad, ls[-1])]), ker, mode="valid")
        assert abs(ls[0] - math.log(S_27)) < 1e-9 and abs(ls[-1] - math.log(Scene.S_FULL)) < 1e-9
        ls[0], ls[-1] = math.log(S_27), math.log(Scene.S_FULL)
        self.gc_t, self.gc_ls, self.gc_th = tt, ls, th

    def camera(self, te):
        """(pixels per layout unit, roll) at effective time te. The root stays pinned at (RX, RY)."""
        sf = Scene.S_FULL
        if te < WIPE[1] - 0.01:
            return sf, TILT
        if te < Z1[0]:
            return S_RULE, 0.0
        if te < Z1[1]:
            return log_lerp(S_RULE, S_27, smooth((te - Z1[0]) / (Z1[1] - Z1[0]))), 0.0
        if te < self.gc_t[0]:
            return S_27, 0.0
        if te < self.gc_t[-1]:
            return float(np.exp(np.interp(te, self.gc_t, self.gc_ls))), float(np.interp(te, self.gc_t, self.gc_th))
        for (t0, t1), a, b in ((Z3, sf, S_ZOOM), (Z4, S_ZOOM, sf)):
            if te < t0:
                return a, TILT
            if te < t1:
                return log_lerp(a, b, smooth((te - t0) / (t1 - t0))), TILT
        return sf, TILT

    def set_cam(self, cam):
        s, th = cam
        self.cam = (s, math.cos(th), math.sin(th))

    def proj(self, px, py):
        s, c, sn = self.cam
        return RX + s * (px * c - py * sn), RY - s * (px * sn + py * c)

    # ------------------------------------------------------------ text

    def _cues(self):
        m = self.meta
        hook = [("Pick ANY number. It falls to 1.", "black", 62, WHITE, 304, 1),
                ("Nobody can prove it always will.", "black", 56, AMBER, 388, 1)]
        six = ", ".join(str(v) for v in m["six"][1:])
        top = m["top"]
        not16 = len(m["not_via16"])
        pct5 = round(m["pct_via5"])
        if CATCH2_STORY:
            c2 = [("July 2026: a ‘disproof’ passed", "black", 56, WHITE, 312, 1),
                  ("the proof checker via a bug.", "dbold", 54, MAGENTA, 400, 1)]
        else:
            c2 = [("No accepted proof.", "black", 72, WHITE, 312, 1),
                  ("Open since 1937.", "dbold", 54, AMBER, 400, 1)]
        return [
            (0.0, 2.35, hook, 0, 6, "none"),
            (2.6, 5.75, [("Even: halve it. Odd: triple it, add 1.", "black", 54, WHITE, 312, 1),
                         (f"Start at {m['six'][0]}: {six}.", "dbold", 48, CYAN, 400, 1)], 8, 6, "pop"),
            (5.9, 7.85, [(f"Now try {m['t27'][0]}.", "black", 76, WHITE, 312, 1),
                         (f"It shoots up to {fmt(m['t27_peak'])}…", "dbold", 54, AMBER, 400, 1)], 8, 6, "pop"),
            (7.95, 9.8, [("…and still falls to 1.", "black", 72, WHITE, 312, 1),
                         (f"{m['t27_steps']} steps.", "dbold", 56, CYAN, 400, 1)], 6, 6, "chaos"),
            (9.9, 12.05, [(f"Now every number up to {fmt(m['n_max'])}.", "black", 60, WHITE, 312, 1),
                          ("Their paths form ONE tree.", "dbold", 54, CYAN, 400, 1)], 8, 6, "pop"),
            (12.2, 14.25, [(f"The highest flight: {fmt(top['start'])}", "black", 64, WHITE, 312, 1),
                           (f"climbs to {fmt(top['peak'])} first.", "dbold", 54, AMBER, 400, 1)], 8, 6, "pop"),
            (14.4, 16.4, [(f"Release all {fmt(m['n_max'])} at once,", "black", 64, WHITE, 312, 1),
                          ("one step at a time.", "dbold", 56, CYAN, 400, 1)], 8, 6, "pop"),
            (16.5, 18.75, [(f"All but {not16} pass through 16.", "black", 64, WHITE, 312, 1),
                           (f"{pct5}% come in through 5.", "dbold", 56, CYAN, 400, 1)], 8, 6, "pop"),
            (round(release_time(238), 2), 21.25,
             [(f"Down to the last {LAST_N}.", "black", 70, WHITE, 312, 1),
              ("Which one gets home last?", "dbold", 54, MAGENTA, 400, 1)], 6, 6, "chaos"),
            (CATCH1, CATCH2 - 0.15, [("Checked by computer: every number", "black", 58, WHITE, 312, 1),
                                     (f"below 2^{{{m['pow']}}}.", "black", 64, AMBER, 404, 1)], 8, 6, "pop"),
            (CATCH2, CATCH3 - 0.15, c2, 6, 6, "chaos"),
            (CATCH3, 29.35, [("No accepted proof since 1937.", "black", 60, WHITE, 312, 1),
                             ("Pick a number. Can you break it?", "dbold", 52, AMBER, 400, 1)], 8, 6, "pop"),
            (29.45, DUR + 0.2, hook, 12, 0, "fade"),
        ]

    def _background(self):
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        r = np.sqrt((xx - 540) ** 2 + (yy - 1100) ** 2)
        c0 = np.array(srgb_to_linear(rgb("#101528")), np.float32)
        c1 = np.array(srgb_to_linear(rgb("#05060C")), np.float32)
        u = np.clip(r / 1100, 0, 1)[..., None]
        return (c0 * (1 - u) + c1 * u).astype(np.float32)          # linear light

    # ------------------------------------------------------------ geometry

    def xy(self, i, s=None):
        x, y = self.proj(self.P[i, 0], self.P[i, 1])
        return float(x), float(y)

    def along(self, n0, n1, fr):
        """Screen points a fraction fr of the way from nodes n0 to nodes n1 (arrays)."""
        px = self.P[n0, 0] + (self.P[n1, 0] - self.P[n0, 0]) * fr
        py = self.P[n0, 1] + (self.P[n1, 1] - self.P[n0, 1]) * fr
        return self.proj(px, py)

    # ------------------------------------------------------------ the coral

    def _coral_surface(self, ring=None, front=0.0):
        """Every segment (or those out to depth `ring`), thinnest first so the trunk is drawn on top, over black."""
        surf, ctx = layer()
        ctx.set_source_rgb(0, 0, 0)
        ctx.paint()
        s = self.cam[0]
        wk = (s / Scene.S_FULL) ** 0.45
        par, dep = self.par, self.dep
        xs, ys = self.proj(self.P[:, 0], self.P[:, 1])
        for i in self.order:
            d = dep[i]
            if ring is not None and d > ring:
                continue
            p = par[i]
            x0, y0, x1, y1 = xs[p], ys[p], xs[i], ys[i]
            if (x0 < -20 and x1 < -20) or (x0 > W + 20 and x1 > W + 20) or (y0 < -20 and y1 < -20) or \
                    (y0 > H + 20 and y1 > H + 20):
                continue
            c = self.seg_col[i]
            a = self.seg_a[i]
            if ring is not None and front > 0 and d > ring - 6:
                a = min(1.0, a + front * (1 - (ring - d) / 6))
            ctx.set_source_rgba(c[0], c[1], c[2], a)
            ctx.set_line_width(self.seg_w[i] * wk)
            ctx.move_to(x0, y0)
            ctx.line_to(x1, y1)
            ctx.stroke()
        return surf

    def _coral_img(self, ring=None, front=0.0):
        """The coral in display (sRGB) values with its glow, to be added over the background."""
        buf, _ = surf_rgba(self._coral_surface(ring, front))
        buf = buf.astype(np.float32)
        small = cv2.resize(buf, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
        gl = cv2.GaussianBlur(small, (0, 0), 1.5) + 0.4 * cv2.GaussianBlur(small, (0, 0), 5.0)
        return buf + 0.8 * cv2.resize(gl, (W, H), interpolation=cv2.INTER_LINEAR)

    def coral(self, te):
        """The coral image at te (with the current camera), or None when it is not on screen."""
        if te < GROW[0]:
            return None
        if te < GROW[1] + 0.05:
            u = (te - GROW[0]) / (GROW[1] - GROW[0])
            return self._coral_img(self.ring_of(te), front=0.5 * (1 - smooth((u - 0.85) / 0.15)))
        key = (round(self.cam[0], 9), round(self.cam[2], 9))
        if key in self._ccache:
            return self._ccache[key]
        img = self._coral_img()
        if abs(self.cam[0] - Scene.S_FULL) < 1e-9 or abs(self.cam[0] - S_ZOOM) < 1e-9:
            self._ccache[key] = img
        return img

    def ring_of(self, te):
        return ring_at(te, self.meta["max_depth"])

    # ------------------------------------------------------------ state

    def state(self, t):
        if t < WIPE[1]:
            a = 1.0 if t < WIPE[0] else 1 - smooth((t - WIPE[0]) / (WIPE[1] - WIPE[0] - 0.05))
            return t + DUR, a
        return t, 1.0

    # ------------------------------------------------------------ frame

    def frame(self, f):
        f %= N_FRAMES
        t = f / FPS
        te, a = self.state(t)
        lin = self.bg.copy()
        g_surf, g = layer()
        h_surf, hud = layer()
        self.set_cam(self.camera(te))
        s = self.cam[0]
        if RULE[0] - 0.2 <= te < Z2[1]:
            self._twigs(g, hud, te, s)
        if FLIGHT[0] - 0.1 <= te < REL0 + 0.3:
            self._flight(g, hud, te, s)
        sp = np.zeros((H, W, 3), np.float32)
        if REL0 <= te < Z4[1]:
            self._release(sp, g, hud, te, s)
        if GO <= te < LAST_TAG[1] + 0.3:
            self._last8(g, hud, te, s, release_step(te))
        if te >= RAIN0:
            self._rain(sp, te, s, a)
        self._root(g, hud, te, a)
        z = self.mask_strength(te)
        mask = None
        if z > 0:                                            # around the zooms: keep the text area above the tree clear
            mask = (1 - z * (1 - self.top_mask)).astype(np.float32)
            sp *= mask
        g_rgb, g_a = surf_rgba(g_surf)
        emis = srgb_to_linear(g_rgb / np.maximum(g_a, 1e-4)[..., None]).astype(np.float32) * g_a[..., None]
        emis += np.minimum(sp, 0.8)
        small = cv2.resize(emis, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
        glow = cv2.resize(0.45 * cv2.GaussianBlur(small, (0, 0), 2.5) + 0.3 * cv2.GaussianBlur(small, (0, 0), 8),
                          (W, H), interpolation=cv2.INTER_LINEAR)
        e = 1 - np.exp(-1.4 * (emis + glow))
        img = linear_to_srgb(1 - (1 - lin) * (1 - e)).astype(np.float32)
        cor = self.coral(te)
        if cor is not None:
            img += cor * (self.coral_gain(te, a) if mask is None else self.coral_gain(te, a) * mask)
            np.clip(img, 0, 1, out=img)
        self._hud(hud, te, a)
        trgb, ta = surf_rgba(h_surf)
        sm = cv2.resize(ta, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
        sh = cv2.resize(cv2.GaussianBlur(sm, (0, 0), 5), (W, H), interpolation=cv2.INTER_LINEAR)
        img *= (1 - np.clip(0.8 * sh, 0, 0.8))[..., None]          # a soft dark backing behind every label
        over(img, trgb, ta)
        jg = int(round(te * FPS)) - GLITCH_F                # frame-indexed, so float rounding cannot shift it
        if 0 <= jg < 6 and CATCH2_STORY:
            self._glitch(img, jg)
        self._headlines(img, f, t)
        return dither(img, f)

    def mask_strength(self, te):
        """How firmly the headline and HUD area is kept clear of the tree and the sparks: fully from just before the
        zoom in on the root until just after the zoom back out, so nothing crosses the text while the camera moves."""
        r0, r1 = MASK_RAMP
        if te < Z3[0] - r0 or te >= Z4[1] + r1:
            return 0.0
        if te < Z3[0]:
            return smooth((te - (Z3[0] - r0)) / r0)
        if te < Z4[1]:
            return 1.0
        return 1 - smooth((te - Z4[1]) / r1)

    def coral_gain(self, te, a):
        """Brightness of the coral: it fades in as it starts to grow, dims under the release and the catches."""
        b = a
        if te < GROW[0] + 0.2:
            b *= smooth((te - GROW[0]) / 0.2)
        rel = smooth((te - (REL0 - 0.2)) / 0.4) * (1 - smooth((te - Z4[0]) / 0.6))
        dim = smooth((te - DIM[0]) / 0.6) * (1 - smooth((te - DIM[1]) / 0.6))
        return b * (1 - max(0.45 * rel, 0.4 * dim))

    # ------------------------------------------------------------ the root

    def _root(self, g, hud, te, a):
        """1, always glowing; it flashes as sparks arrive."""
        boost = 0.0
        if GO <= te < Z4[1]:
            k = release_step(te)
            k0 = release_step(te - 6 / FPS)
            n = self.cum[min(int(k), len(self.cum) - 1)] - self.cum[min(int(k0), len(self.cum) - 1)]
            boost += min(1.0, n / 60.0)
        if te >= RAIN0:
            arr = self.rain_t + self.rain_d / RAIN_SPS
            boost += 0.35 * float(np.sum((arr <= te) & (arr > te - 0.12)))
        boost = min(boost, 1.6)
        r = 7.0 + 5.0 * boost
        for rr, al in ((r * 2.6, 0.10 + 0.08 * boost), (r * 1.5, 0.30 + 0.2 * boost), (r, 1.0)):
            g.set_source_rgba(1, 1, 1, min(1.0, al))
            g.new_sub_path()
            g.arc(RX, RY, rr, 0, 2 * math.pi)
            g.fill()
        font(hud, "black", 38)
        hud.set_source_rgba(*rgb(WHITE), 0.95)
        hud.move_to(RX + 30, RY + 15)
        hud.show_text("1")

    # ------------------------------------------------------------ the worked examples: 6 and 27

    def _twig(self, g, chain, prog, s, width, alpha, head=True):
        """Draw a node chain from its start to `prog` steps along, coloured by the parity of each step."""
        n = len(chain) - 1
        prog = min(max(prog, 0.0), n)
        k = int(prog)
        pts = [self.xy(chain[j], s) for j in range(k + 1)]
        if k < n:
            x0, y0 = self.xy(chain[k], s)
            x1, y1 = self.xy(chain[k + 1], s)
            fr = prog - k
            pts.append((x0 + (x1 - x0) * fr, y0 + (y1 - y0) * fr))
        g.set_line_width(width)
        for j in range(len(pts) - 1):
            v = int(self.vals[chain[j]])
            g.set_source_rgba(*rgb(CYAN if v % 2 == 0 else MAGENTA), alpha)
            g.move_to(*pts[j])
            g.line_to(*pts[j + 1])
            g.stroke()
        if head and prog < n:
            hx, hy = pts[-1]
            g.set_source_rgba(1, 1, 1, alpha)
            g.new_sub_path()
            g.arc(hx, hy, width * 0.9 + 2, 0, 2 * math.pi)
            g.fill()
        return pts[-1]

    def _twigs(self, g, hud, te, s):
        fade = 1 - smooth((te - (GROW[0] + 0.5)) / 0.9)
        if fade <= 0:
            return
        # 6, one step at a time
        a6 = smooth((te - (RULE[0] - 0.2)) / 0.25) * fade
        p6 = prog6(te)
        width = min(10.0, max(2.6, 0.1 * s))
        self._twig(g, self.p6, p6, s, width, a6, head=te < RULE[1] + 0.05)
        lab_a = a6 * (1 - smooth((te - Z1[0]) / 0.35))
        if lab_a > 0:
            for j, ni in enumerate(self.p6[:-1]):
                if p6 < j - 1e-6:
                    continue
                pop = ease_out_back(min(1.0, (p6 - j) / 0.6 + 0.02)) if p6 < j + 0.6 else 1.0
                x, y = self.xy(ni, s)
                v = int(self.vals[ni])
                font(hud, "black", 44)
                lab = str(v)
                hud.save()
                hud.translate(x - 30, y + 15)
                hud.scale(max(0.2, pop), max(0.2, pop))
                hud.set_source_rgba(*rgb(WHITE), lab_a)
                hud.move_to(-hud.text_extents(lab).x_advance, 0)
                hud.show_text(lab)
                hud.restore()
                # the operation, beside the segment it makes
                if p6 >= j + 0.15:
                    x1, y1 = self.xy(self.p6[j + 1], s)
                    op = "÷ 2" if v % 2 == 0 else "× 3 + 1"
                    font(hud, "bold", 32)
                    hud.set_source_rgba(*rgb(CYAN if v % 2 == 0 else MAGENTA),
                                        lab_a * smooth((p6 - j - 0.15) / 0.3))
                    hud.move_to(max(x, x1) + 30, (y + y1) / 2 + 10)
                    hud.show_text(op)
        # 27: up to 9,232, then down to 1
        if te >= UP27[0] - 0.2:
            a27 = smooth((te - (UP27[0] - 0.2)) / 0.2) * fade
            n27 = len(self.p27) - 1
            pk = self.meta["t27_peak_step"]
            prog = prog27(te, pk, n27)
            w27 = min(5.0, max(2.0, 0.58 * s))
            hx, hy = self._twig(g, self.p27, prog, s, w27, a27, head=prog < n27)
            k = int(prog)
            la = a27 * (1 - smooth((te - Z2[0]) / 0.4))
            if la > 0:
                # where 27 starts, and the peak once reached
                x, y = self.xy(self.p27[0], s)
                font(hud, "black", 40)
                hud.set_source_rgba(*rgb(WHITE), la)
                hud.move_to(x - 16 - hud.text_extents("27").x_advance, y + 14)
                hud.show_text("27")
                if k >= pk:
                    x, y = self.xy(self.p27[pk], s)
                    fl = 1 - smooth((te - UP27[1]) / 0.5)
                    g.set_source_rgba(*rgb(AMBER), a27 * (0.5 + 0.5 * fl))
                    g.new_sub_path()
                    g.arc(x, y, 6 + 16 * fl, 0, 2 * math.pi)
                    g.set_line_width(3)
                    g.stroke()
                    font(hud, "black", 38)
                    lab = fmt(self.t27[pk])
                    hud.set_source_rgba(*rgb(AMBER), la)
                    hud.move_to(x - 30 - hud.text_extents(lab).x_advance, y + 14)     # clear of the ring at its widest
                    hud.show_text(lab)
                self._altimeter(g, hud, te, min(k, n27), la)

    def _altimeter(self, g, hud, te, k, a):
        """The value of 27's path at this step, on a log scale beside the twig."""
        if a <= 0:
            return
        x, y_lo, y_hi = 790.0, 1480.0, 760.0
        def yv(v):
            return y_lo - (y_lo - y_hi) * math.log10(v) / 4.0
        hud.set_source_rgba(1, 1, 1, 0.25 * a)
        hud.set_line_width(2)
        hud.move_to(x, y_lo)
        hud.line_to(x, y_hi)
        hud.stroke()
        font(hud, "bold", 22)
        for e in range(5):
            y = yv(10 ** e)
            hud.set_source_rgba(1, 1, 1, 0.3 * a)
            hud.move_to(x - 8, y)
            hud.line_to(x + 8, y)
            hud.stroke()
            hud.set_source_rgba(1, 1, 1, 0.5 * a)
            hud.move_to(x + 16, y + 8)
            hud.show_text(fmt(10 ** e))
        font(hud, "bold", 22)
        hud.set_source_rgba(1, 1, 1, 0.55 * a)
        lab = "VALUE"
        show_tracked(hud, lab, x - tracked_width(hud, lab, 0.12 * 22) / 2, y_hi - 30, 0.12 * 22)
        # the trail of values so far, and the current one
        vals = self.t27[:k + 1]
        g.set_line_width(3)
        g.set_source_rgba(*rgb(AMBER), 0.45 * a)
        g.move_to(x, yv(vals[0]))
        for v in vals[1:]:
            g.line_to(x, yv(v))
        hi = max(vals)
        g.stroke()
        v = vals[-1]
        y = yv(v)
        g.set_source_rgba(*rgb(AMBER if v == hi and k > 0 else WHITE), a)
        g.new_sub_path()
        g.arc(x, y, 8, 0, 2 * math.pi)
        g.fill()
        font(hud, "black", 34)
        lab = fmt(v)
        hud.set_source_rgba(*rgb(AMBER if v == hi and k > 0 else WHITE), a)
        hud.move_to(x - 20 - hud.text_extents(lab).x_advance, y + 12)
        hud.show_text(lab)
        if hi > v:
            yh = yv(hi)
            hud.set_source_rgba(*rgb(AMBER), 0.8 * a)
            hud.set_line_width(2)
            hud.move_to(x - 12, yh)
            hud.line_to(x + 12, yh)
            hud.stroke()

    # ------------------------------------------------------------ the highest flight

    def _flight(self, g, hud, te, s):
        a = smooth((te - (FLIGHT[0] - 0.1)) / 0.2) * (1 - smooth((te - (REL0 - 0.1)) / 0.4))
        if a <= 0:
            return
        chain = self.pflight
        n = len(chain) - 1
        u = smooth01((te - FLIGHT[0]) / (FLIGHT[1] - FLIGHT[0]))
        prog = n * u
        k = int(prog)
        pts = [self.xy(chain[j], s) for j in range(k + 1)]
        if k < n:
            x0, y0 = self.xy(chain[k], s)
            x1, y1 = self.xy(chain[k + 1], s)
            pts.append((x0 + (x1 - x0) * (prog - k), y0 + (y1 - y0) * (prog - k)))
        g.set_source_rgba(*rgb(AMBER), 0.95 * a)
        g.set_line_width(3.2)
        g.move_to(*pts[0])
        for p in pts[1:]:
            g.line_to(*p)
        g.stroke()
        if k < n:
            g.set_source_rgba(1, 1, 1, a)
            g.new_sub_path()
            g.arc(pts[-1][0], pts[-1][1], 6, 0, 2 * math.pi)
            g.fill()
        top = self.meta["top"]
        xs, ys = self.xy(chain[0], s)
        font(hud, "black", 36)
        lab = fmt(top["start"])
        hud.set_source_rgba(*rgb(WHITE), a)
        hud.move_to(xs + 16, ys - 14)
        hud.show_text(lab)
        g.set_source_rgba(1, 1, 1, a)
        g.new_sub_path()
        g.arc(xs, ys, 6, 0, 2 * math.pi)
        g.fill()
        if prog >= top["peak_step"]:
            xp, yp = self.xy(chain[top["peak_step"]], s)
            pa = a * smooth((prog - top["peak_step"]) / 6)
            fl = 1 - smooth((prog - top["peak_step"]) / 40)
            g.set_source_rgba(*rgb(AMBER), pa)
            g.set_line_width(3)
            g.new_sub_path()
            g.arc(xp, yp, 9 + 14 * fl, 0, 2 * math.pi)
            g.stroke()
            font(hud, "black", 36)
            lab = fmt(top["peak"])
            hud.set_source_rgba(*rgb(AMBER), pa)
            hud.move_to(xp + 30, yp + 13)                    # clear of the ring at its widest (radius 23)
            hud.show_text(lab)

    # ------------------------------------------------------------ the release: all 10,000 at once

    def _release(self, sp, g, hud, te, s):
        a = smooth((te - REL0) / 0.25)
        k = release_step(te)
        K = self.path.shape[1] - 1
        alive = self.steps > k                               # still falling
        if te >= Z4[0]:
            a *= 1 - smooth((te - Z4[0]) / 0.3)
        if a <= 0 or not alive.any():
            return
        ii = np.flatnonzero(alive)
        rate = (release_step(te) - release_step(te - 1 / FPS))
        xs_all, ys_all, ws_all = [], [], []
        for j in range(6):                                   # the spark and a 5-frame tail
            kj = release_step(te - j / FPS) if j else k
            k0 = int(kj)
            fr = kj - k0
            n0 = self.path[ii, min(k0, K)]
            n1 = self.path[ii, min(k0 + 1, K)]
            x, y = self.along(n0, n1, fr)
            xs_all.append(x)
            ys_all.append(y)
            ws_all.append(np.full(len(ii), (1.0 if j == 0 else 0.55 * (1 - j / 6)) * a))
            if rate < 0.02:
                break
        xs = np.concatenate(xs_all)
        ys = np.concatenate(ys_all)
        ws = np.concatenate(ws_all) * (0.55 if s < 10 else 0.9)
        n = len(xs)
        warm = np.linspace(0, 1, n) * 0
        cr = np.full(n, 0.75) + warm
        cg = np.full(n, 0.95)
        cb = np.full(n, 1.0)
        splat(sp, xs, ys, ws, cr, cg, cb, 1.25 if s < 10 else 2.2)
        self._trunk_labels(hud, te, s)

    def _trunk_labels(self, hud, te, s):
        a = smooth((te - (Z3[1] - 0.2)) / 0.4) * (1 - smooth((te - 18.45) / 0.3))
        if a <= 0:
            return
        tr = self.meta["traffic"]
        font(hud, "black", 30)
        for v in (16, 8, 4, 2):
            x, y = self.xy(self.idx[v], s)
            hud.set_source_rgba(*rgb(WHITE), 0.9 * a)
            hud.move_to(x + 22, y + 11)
            hud.show_text(str(v))
        x5, y5 = self.xy(self.idx[5], s)
        x32, y32 = self.xy(self.idx[32], s)
        font(hud, "black", 30)
        hud.set_source_rgba(*rgb(parity_col(5)), a)          # the rule's colours: odd magenta, even cyan
        hud.move_to(x5 + 22, y5 - 2)
        hud.show_text(f"5   {fmt(tr['5'])} paths")
        lab = f"32   {fmt(tr['32'])} paths"
        hud.set_source_rgba(*rgb(parity_col(32)), a)
        hud.move_to(x32 - 22 - hud.text_extents(lab).x_advance, y32 + 4)
        hud.show_text(lab)

    def _last8(self, g, hud, te, s, k):
        """Radar rings on the last 8 still falling; each closes as its spark lands."""
        if k < 238 - 1e-9 or te >= LAST_TAG[1] + 0.3:
            return
        a = smooth((k - 238) / 0.8) * (1 - smooth((te - Z4[0]) / 0.35))
        K = self.path.shape[1] - 1
        groups = {}
        for n, st in self.last8:
            groups.setdefault(st, []).append(n)
        for st, ns in sorted(groups.items()):
            i = ns[0] - 1
            if k >= st + 0.999:
                land = release_time(st)
                u = (te - land) / 0.35
                if u >= 1:
                    continue
                g.set_source_rgba(*rgb(MAGENTA), a * (1 - u))
                g.set_line_width(3)
                g.new_sub_path()
                g.arc(RX, RY, 14 + 40 * u, 0, 2 * math.pi)
                g.stroke()
                continue
            k0 = int(k)
            fr = k - k0
            n0 = self.path[i, min(k0, K)]
            n1 = self.path[i, min(k0 + 1, K)]
            x, y = (float(v) for v in self.along(n0, n1, fr))
            pul = 1 + 0.18 * math.sin(2 * math.pi * 2.0 * te)
            left = st - k
            rr = (12 + min(16.0, left * 1.2)) * pul
            g.set_source_rgba(*rgb(MAGENTA), a)
            g.set_line_width(3)
            g.new_sub_path()
            g.arc(x, y, rr, 0, 2 * math.pi)
            g.stroke()
            g.set_source_rgba(1, 1, 1, a)                    # the spark itself
            g.new_sub_path()
            g.arc(x, y, 5.0, 0, 2 * math.pi)
            g.fill()
            lab = ", ".join(fmt(n) for n in ns)
            font(hud, "black", 30)
            hud.set_source_rgba(*rgb(WHITE), a * smooth((math.hypot(x - RX, y - RY) - 36) / 30))
            hud.move_to(x + rr + 12, y + 11)
            hud.show_text(lab)
        # the last one home
        st_last = self.last8[-1][1]
        if k >= st_last:
            land = release_time(st_last)
            u = smooth((te - land) / 0.3) * (1 - smooth((te - LAST_TAG[1]) / 0.3))
            if u > 0:
                n_last = self.last8[-1][0]
                font(hud, "black", 40)
                lab = f"{fmt(n_last)}: last home,"
                lab2 = f"{st_last} steps"
                hud.set_source_rgba(*rgb(MAGENTA), u)
                hud.move_to(RX - 30 - hud.text_extents(lab).x_advance, RY - 70)
                hud.show_text(lab)
                font(hud, "dbold", 36)
                hud.set_source_rgba(*rgb(WHITE), u)
                hud.move_to(RX - 30 - hud.text_extents(lab2).x_advance, RY - 24)
                hud.show_text(lab2)

    # ------------------------------------------------------------ the rain

    def _rain(self, sp, te, s, a):
        a_r = smooth((te - RAIN0) / 0.5) * a
        if a_r <= 0:
            return
        K = self.rain_path.shape[1] - 1
        xs_all, ys_all, ws_all = [], [], []
        for j in range(5):
            tj = te - 2 * j / FPS
            kk = (tj - self.rain_t) * RAIN_SPS
            live = (kk >= 0) & (kk < self.rain_d)
            ii = np.flatnonzero(live)
            if len(ii) == 0:
                continue
            k0 = np.floor(kk[ii]).astype(np.int64)
            fr = kk[ii] - k0
            n0 = self.rain_path[ii, np.minimum(k0, K)]
            n1 = self.rain_path[ii, np.minimum(k0 + 1, K)]
            x, y = self.along(n0, n1, fr)
            xs_all.append(x)
            ys_all.append(y)
            fade_in = np.clip(kk[ii] / 3.0, 0, 1)
            ws_all.append((1.0 if j == 0 else 0.6 * (1 - j / 5)) * a_r * 1.3 * fade_in)
        if not xs_all:
            return
        xs = np.concatenate(xs_all)
        ys = np.concatenate(ys_all)
        ws = np.concatenate(ws_all)
        n = len(xs)
        splat(sp, xs, ys, ws, np.full(n, 0.8), np.full(n, 0.95), np.full(n, 1.0), 1.7 if s < 10 else 2.4)

    # ------------------------------------------------------------ the HUD

    def _cols(self, ctx, items, u, size=62):
        """Three counters: left, centre, right. items: (label, value, colour)."""
        big = {str(c): round(size * 0.645) for c in range(10)}
        big.update({",": round(size * 0.275)})
        xs = (70, 470, 910)
        for j, (lab, val, col) in enumerate(items):
            font(ctx, "bold", 22)
            ctx.set_source_rgba(1, 1, 1, 0.55 * u)
            lw = tracked_width(ctx, lab, 0.14 * 22)
            lx = xs[j] if j == 0 else (xs[j] - lw / 2 if j == 1 else xs[j] - lw)
            show_tracked(ctx, lab, lx, 470, 0.14 * 22)
            font(ctx, "dbold", size)
            ctx.set_source_rgba(*rgb(col), u)
            vw = cells_width(ctx, val, big)
            vx = xs[j] if j == 0 else (xs[j] - vw / 2 if j == 1 else xs[j] - vw)
            show_cells(ctx, val, vx, 543, big)

    def _hud(self, ctx, te, a):
        m = self.meta
        end = [("NUMBERS", fmt(m["n_max"]), WHITE), ("TOTAL STEPS", fmt(m["total_steps"]), CYAN),
               ("REACHED 1", fmt(int(self.cum[-1])), WHITE)]
        if te >= DUR:                                        # the end state (the loop's first 2.9 s): it leaves
            self._cols(ctx, end, a * (1 - smooth((te - DUR - WIPE[0]) / 0.2)))   # before the rule card arrives
            return
        if te < 5.95:                                        # 6
            u = smooth((te - 2.9) / 0.35) * (1 - smooth((te - 5.55) / 0.25))
            k = int(prog6(te))
            hi = max(m["six"][:k + 1])
            self._cols(ctx, [("START", "6", WHITE), ("STEPS", str(k), CYAN), ("HIGHEST", fmt(hi), AMBER)], u)
            return
        if te < Z2[0] + 0.3:                                 # 27
            u = smooth((te - 5.95) / 0.3) * (1 - smooth((te - Z2[0]) / 0.3))
            pk = m["t27_peak_step"]
            n27 = m["t27_steps"]
            k = int(prog27(te, pk, n27))
            hi = max(self.t27[:k + 1])
            self._cols(ctx, [("START", "27", WHITE), ("STEPS", str(k), CYAN), ("HIGHEST", fmt(hi), AMBER)], u)
            return
        if te < REL0:                                        # the tree grows, then the highest flight
            u = smooth((te - (Z2[0] + 0.3)) / 0.3) * (1 - smooth((te - (REL0 - 0.25)) / 0.25))
            ring = self.ring_of(te)
            self._cols(ctx, [("NUMBERS VISITED", fmt(self.ring_count[ring]), WHITE),
                             ("RINGS", str(ring), CYAN), ("HIGHEST", fmt(self.ring_high[ring]), AMBER)], u, 54)
            return
        if te < CATCH1:                                      # the release
            u = smooth((te - REL0) / 0.3) * (1 - smooth((te - (CATCH1 - 0.3)) / 0.3))
            k = int(release_step(te) + 1e-9)
            k = min(k, len(self.cum) - 1)
            arrived = int(self.cum[k])
            self._cols(ctx, [("STEP", str(k), WHITE), ("ARRIVED", fmt(arrived), CYAN),
                             ("STILL FALLING", fmt(m["n_max"] - arrived), MAGENTA)], u)
            return
        if te < CATCH3:                                      # the 2^k ticker (fully gone by CATCH3)
            u = smooth((te - CATCH1) / 0.3) * (1 - smooth((te - (CATCH3 - 0.3)) / 0.3))
            self._ticker(ctx, te, u)
            return
        u = smooth((te - CATCH3) / 0.3)
        self._cols(ctx, end, u)

    def _ticker(self, ctx, te, u):
        """Powers of 2 rolling up to 2^71: every value shown is exact (the exponent skips some values where it rolls
        fastest)."""
        pw = self.meta["pow"]
        k = ticker_k(te, pw)
        val = 2 ** k
        if k == pw:
            assert str(val) == self.meta["pow71"]
        font(ctx, "bold", 22)
        ctx.set_source_rgba(1, 1, 1, 0.55 * u)
        show_tracked(ctx, "EVERY NUMBER BELOW", 70, 470, 0.14 * 22)
        ctx.set_source_rgba(*rgb(AMBER), u)
        rich_show(ctx, f"2^{{{k}}}", "black", 40, 910 - rich_width(ctx, f"2^{{{k}}}", "black", 40), 478)
        big = {str(c): 32 for c in range(10)}
        big.update({",": 13})
        font(ctx, "dbold", 50)
        s = fmt(val)
        ctx.set_source_rgba(*rgb(WHITE if k < pw else AMBER), u)
        show_cells(ctx, s, 910 - cells_width(ctx, s, big), 545, big)

    def _glitch(self, img, j):
        """A 6-frame RGB split over the ticker band."""
        rng = np.random.default_rng(900 + j)
        band = slice(430, 575)
        amp = [14, 22, 9, 18, 6, 3][j]
        for c, sgn in ((0, 1), (2, -1)):
            img[band, :, c] = np.roll(img[band, :, c], sgn * amp, axis=1)
        for _ in range(3):
            y0 = int(rng.integers(430, 560))
            h = int(rng.integers(6, 18))
            img[y0:y0 + h] = np.roll(img[y0:y0 + h], int(rng.integers(-30, 30)), axis=1)

    # ------------------------------------------------------------ headlines

    def _headlines(self, img, f, t):
        for (t_in, t_out, lines, n_in, n_out, style) in self.cues:
            if not (t_in - 1e-6 <= t < t_out + n_out / FPS):
                continue
            k_in = (t - t_in) * FPS
            k_out = (t - t_out) * FPS
            alpha = 1.0
            if n_in and k_in < n_in:
                alpha = k_in / n_in if style == "fade" else ease_out_cubic(k_in / n_in)
            if k_out >= 0 and n_out:
                alpha = min(alpha, 1 - k_out / n_out)
            if alpha <= 0:
                continue
            sc, dy = 1.0, 0.0
            if style == "pop" and k_in < n_in:
                u = ease_out_cubic(k_in / n_in)
                sc, dy = 0.92 + 0.08 * u, 18 * (1 - u)
            if style == "chaos" and k_in < n_in:
                sc = 1.30 - 0.30 * ease_out_back(k_in / n_in)
            surf, ctx = layer()
            tops, bots = [], []
            for (s, kind, size, colr, base, la) in lines:
                w = rich_width(ctx, s, kind, size)
                fs = min(1.0, MAX_TEXT_W / w)
                cy = base - size * 0.36
                ctx.save()
                ctx.translate(CX, cy + dy)
                ctx.scale(sc * fs, sc * fs)
                ctx.translate(-CX, -cy)
                ctx.set_source_rgba(*rgb(colr), la)
                rich_show(ctx, s, kind, size, CX - w / 2, base)
                ctx.restore()
                tops.append(base - size)
                bots.append(base + size * 0.3)
            y0, y1 = max(0, int(min(tops) - 60)), min(H, int(max(bots) + 60))
            trgb, ta = surf_rgba(surf)
            band = slice(y0, y1)
            a_band = ta[band]
            if style == "chaos":
                gl = cv2.GaussianBlur(a_band, (0, 0), 14) * 0.8 * alpha
                img[band] += gl[..., None] * np.array(rgb(CYAN), np.float32)
            sh = np.roll(cv2.GaussianBlur(a_band, (0, 0), 10) * 0.65 * alpha, 3, axis=0)
            img[band] *= (1 - sh)[..., None]
            img[band] *= (1 - a_band * alpha)[..., None]
            img[band] += trgb[band] * alpha
        np.clip(img, 0, 1, out=img)


def smooth01(u):
    """Smoothstep on [0, 1], clamped (used for positions along a path, never for a displayed number)."""
    u = min(max(u, 0.0), 1.0)
    return u * u * (3 - 2 * u)


def _segments(s):
    """Split text into runs: plain, and superscripts written as ^{...}."""
    out, i = [], 0
    while i < len(s):
        j = s.find("^{", i)
        if j < 0:
            out.append((s[i:], False))
            break
        if j > i:
            out.append((s[i:j], False))
        k = s.index("}", j)
        out.append((s[j + 2:k], True))
        i = k + 1
    return out


def rich_width(ctx, s, kind, size):
    w = 0.0
    for seg, sup_ in _segments(s):
        font(ctx, kind, size * (0.62 if sup_ else 1.0))
        w += ctx.text_extents(seg).x_advance + (size * 0.04 if sup_ else 0)
    return w


def rich_show(ctx, s, kind, size, x, base):
    for seg, sup_ in _segments(s):
        font(ctx, kind, size * (0.62 if sup_ else 1.0))
        ctx.move_to(x + (size * 0.02 if sup_ else 0), base - (size * 0.40 if sup_ else 0))
        ctx.show_text(seg)
        x += ctx.text_extents(seg).x_advance + (size * 0.04 if sup_ else 0)
