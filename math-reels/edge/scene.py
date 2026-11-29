"""The edge of learning: two tiny neural networks trained by gradient descent with step sizes 0.0X% apart (one learns,
one blows up), then the map of every pair of step sizes (one training run per pixel), then a zoom into the edge between
"learned" and "blew up", which never smooths out. The first 2.4 s continue the end of the loop.
    frame(f) -> uint8 1080x1920 RGB"""

import json
import math
import os
import sys

import cv2
import numpy as np
from scipy.interpolate import CubicHermiteSpline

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
BLUE, RED = "#3D8BFF", "#FF4A3D"                   # learned, blew up
SLATE = "#7C88B5"
CX = 470
MAX_TEXT_W = 820
# the map
MX, MY, MS = 60, 650, 960
SS = 2 * MS                                        # supersampled map size
# timeline
DEMO = (2.9, 10.7)
TRAIN = (3.5, 9.6)                                 # steps 0 -> 500
MAPT = (10.7, 14.4)
REVEAL = (11.0, 12.9)
ZOOM0 = 14.4
Z_MID_T, Z_MID, Z_MID_S = 25.6, 12.0, 0.55         # the zoom passes level 12 at 25.6 s
Z_END, Z_END_S = 13.6, 0.16                        # level at the end of the loop, and its speed (levels per second)
# the demo
CARD_X, CARD_Y, CARD_W, CARD_H = (70, 560), 650, 450, 250
CH_X0, CH_X1, CH_Y0, CH_Y1 = 90, 990, 1010, 1540
Y_HALF = 3.4                                       # the answer chart spans the right answer +- this


def fmt(n):
    return f"{int(n):,}"


def mix(c0, c1, u):
    return tuple(a + (b - a) * u for a, b in zip(rgb(c0), rgb(c1)))


_ZS = CubicHermiteSpline([ZOOM0, Z_MID_T, DUR], [0.0, Z_MID, Z_END], [0.0, Z_MID_S, Z_END_S])


def zoom_level(te):
    if te <= ZOOM0:
        return 0.0
    if te <= DUR:
        return float(_ZS(te))
    return Z_END + Z_END_S * (te - DUR)


def step_of(te):
    """Gradient-descent step shown at effective time te (slow at first, then fast)."""
    u = min(max((te - TRAIN[0]) / (TRAIN[1] - TRAIN[0]), 0.0), 1.0)
    a = 3.6
    return 500.0 * (math.exp(a * u) - 1) / (math.exp(a) - 1)


def colorize(o):
    """Scores -> sRGB uint8. Learned (score < 0): blue, brighter the longer it took to learn; blew up: red to amber,
    brighter the longer it held on. Both sides light up next to the edge, where training struggles."""
    out = np.zeros(o.shape + (3,), np.float32)
    for mask, val, cols, knee in ((o < 0, -o, ("#102A6E", BLUE, "#A8D8FF"), 0.8),
                                  (o > 0, o, ("#7A1222", RED, "#FF7452"), 0.8)):
        s = np.log10(np.maximum(val[mask], 1.0))              # learned: sum of loss ratios; blew up: ~ steps it lasted
        u = np.clip(s / 2.7, 0, 1) ** 0.5
        c0, c1, c2 = (np.array(srgb_to_linear(rgb(c)), np.float32) for c in cols)
        uu = u[:, None]
        out[mask] = np.where(uu < knee, c0 + (c1 - c0) * (uu / knee), c1 + (c2 - c1) * ((uu - knee) / (1 - knee)))
    return (linear_to_srgb(out) * 255 + 0.5).astype(np.uint8)


class Scene:
    def __init__(self, work):
        with open(f"{work}/edge.json") as fh:
            self.meta = m = json.load(fh)
        d = np.load(f"{work}/demo.npz")
        self.lossA, self.lossB, self.outA, self.outB = d["lossA"], d["lossB"], d["outA"], d["outB"]
        self.yt = float(d["y"])
        self.L0 = float(self.lossA[0])
        self.kB = int(m["demo_B"]["blew_up_step"])
        self.N = m["key_n"]
        self.half0 = m["half0"]
        self.v0 = np.array(m["view0_centre"], float)
        self.tgt = np.array(m["target"], float)
        self.n_key = min(m["n_key"], int(math.floor(Z_END + Z_END_S * (WIPE[1] + 0.1) + 0.5)) + 1)
        self.keys = [colorize(np.load(f"{work}/key_{k:02d}.npy")) for k in range(self.n_key)]
        self.la, self.lb, self.l2 = m["demo_A"]["log_eta1"], m["demo_B"]["log_eta1"], m["demo_log_eta2"]
        self.pct = 100 * abs(10 ** (self.la - self.lb) - 1)
        close = np.abs(self.outA - self.yt) < 1e-4                  # A has settled from this step on
        self.kA = int(len(close) - np.argmin(close[::-1])) if not close.all() else 0
        self.total = self.count(Z_END)
        self.bg = self._background()
        self.cues = self._cues()

    # ------------------------------------------------------------ text

    def _cues(self):
        m = self.meta
        hook = [(f"I trained {fmt(self.total)} tiny AIs.", "black", 62, WHITE, 300, 1),
                ("Blue: it learned. Red: it blew up.", "dbold", 50, CYAN, 392, 1)]
        pct = f"{self.pct:.2g}"
        return [
            (0.0, 2.35, hook, 0, 6, "none"),
            (2.6, 5.0, [("Here are two of them.", "black", 72, WHITE, 312, 1),
                        (f"Same start. Same job: answer {self.yt:.2f}.".replace("-", "−"), "dbold", 48, WHITE, 400, 0.95)], 8, 6, "pop"),
            (5.2, 7.6, [("Each step: w → w − η∇L", "black", 70, WHITE, 312, 1),
                         (f"∇L: {m['weights']} slopes, one per weight.", "dbold", 50, CYAN, 400, 1)], 8, 6, "pop"),
            (8.8, 10.55, [("A learned. B blew up.", "black", 78, WHITE, 312, 1),
                          (f"Their step sizes differ by {pct}%.", "dbold", 50, AMBER, 400, 1)], 6, 6, "chaos"),
            (10.75, 12.95, [("Now: one AI per pixel,", "black", 70, WHITE, 312, 1),
                            ("each with its own step sizes.", "dbold", 50, WHITE, 400, 0.95)], 8, 6, "pop"),
            (13.1, 15.3, [("A and B are both here,", "black", 70, WHITE, 312, 1),
                          ("right on the edge.", "dbold", 52, CYAN, 400, 1)], 8, 6, "pop"),
            (15.5, 18.2, [("Zoom into the edge.", "black", 76, WHITE, 312, 1),
                          ("Does it ever smooth out?", "dbold", 52, CYAN, 400, 1)], 8, 6, "pop"),
            (18.4, 21.2, [("Every pixel: 500 steps", "black", 66, WHITE, 312, 1),
                          ("of gradient descent.", "black", 66, WHITE, 392, 1)], 8, 6, "pop"),
            (21.4, 24.2, [("Never.", "black", 96, AMBER, 312, 1),
                          ("Learned and blew up, wound together.", "dbold", 48, WHITE, 400, 0.95)], 6, 6, "chaos"),
            (25.0, 27.3, [("A and B: right next to each other,", "black", 56, WHITE, 312, 1),
                          ("on opposite sides.", "dbold", 52, AMBER, 400, 1)], 8, 6, "pop"),
            (27.5, 29.35, [("The edge of learning", "black", 76, WHITE, 312, 1),
                          ("is a fractal.", "black", 76, CYAN, 396, 1)], 8, 6, "pop"),
            (29.45, DUR + 0.2, hook, 12, 0, "fade"),
        ]

    def _background(self):
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        r = np.sqrt((xx - 540) ** 2 + (yy - 1100) ** 2)
        c0 = np.array(srgb_to_linear(rgb("#101528")), np.float32)
        c1 = np.array(srgb_to_linear(rgb("#05060C")), np.float32)
        u = np.clip(r / 1100, 0, 1)[..., None]
        return linear_to_srgb((c0 * (1 - u) + c1 * u)).astype(np.float32)

    # ------------------------------------------------------------ the zoom

    def count(self, z):
        """AIs trained for what's been shown at zoom level z: keyframe j joins halfway through the level before it."""
        n = 1 + sum(1 for j in range(1, self.n_key) if z >= j - 0.5)
        return n * self.N * self.N

    def view(self, z):
        h = self.half0 * 2.0 ** -z
        c = self.tgt + (self.v0 - self.tgt) * 2.0 ** -z           # a pure zoom about the target
        return c, h

    def _key_geom(self, k):
        return (self.v0 if k == 0 else self.tgt), self.half0 * 2.0 ** -k

    def map_image(self, z):
        """sRGB float32 MS x MS image of the map at zoom level z (composited from up to three keyframes)."""
        c, h = self.view(z)
        k = int(math.floor(z + 1e-9))
        f = z - k
        out = np.zeros((SS, SS, 3), np.float32)
        layers = [(k - 1, 1.0), (k, 1.0), (k + 1, smooth((f - 0.5) / 0.45))]
        for j, alpha in layers:
            if j < 0 or j >= self.n_key or alpha <= 0:
                continue
            ck, hk = self._key_geom(j)
            a = h * self.N / (SS * hk)
            bj = (c[0] - h - ck[0] + hk) * self.N / (2 * hk) + 0.5 * a - 0.5
            bi = (ck[1] + hk - c[1] - h) * self.N / (2 * hk) + 0.5 * a - 0.5
            # screen pixels this keyframe covers
            u0 = max(0, int(math.ceil((0 - bj) / a)))
            u1 = min(SS, int(math.floor((self.N - 1 - bj) / a)) + 1)
            v0 = max(0, int(math.ceil((0 - bi) / a)))
            v1 = min(SS, int(math.floor((self.N - 1 - bi) / a)) + 1)
            if u1 <= u0 or v1 <= v0:
                continue
            M = np.array([[a, 0, bj + a * u0], [0, a, bi + a * v0]], np.float64)
            src = self.keys[j]
            if a > 1.4:                                           # strong downsampling: prefilter
                src = cv2.GaussianBlur(src, (0, 0), 0.45 * a)
            patch = cv2.warpAffine(src, M, (u1 - u0, v1 - v0), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                   borderMode=cv2.BORDER_REPLICATE).astype(np.float32) / 255
            if alpha >= 1:
                out[v0:v1, u0:u1] = patch
            else:
                out[v0:v1, u0:u1] += (patch - out[v0:v1, u0:u1]) * alpha
        return cv2.resize(out, (MS, MS), interpolation=cv2.INTER_AREA)

    def to_screen(self, z, lx, ly):
        c, h = self.view(z)
        return MX + (lx - (c[0] - h)) / (2 * h) * MS, MY + ((c[1] + h) - ly) / (2 * h) * MS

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
        img = self.bg.copy()
        h_surf, hud = layer()
        g_surf, g = layer()
        if DEMO[0] - 0.2 <= te < DEMO[1] + 0.3:
            a_d = smooth((te - DEMO[0]) / 0.35) * (1 - smooth((te - DEMO[1]) / 0.3))
            self._demo(img, g, hud, te, a_d)
        if te >= MAPT[0]:
            a_m = smooth((te - MAPT[0]) / 0.3) * a
            self._map(img, hud, te, a_m)
        g_rgb, g_a = surf_rgba(g_surf)
        if g_a.max() > 0:
            emis = srgb_to_linear(g_rgb / np.maximum(g_a, 1e-4)[..., None]).astype(np.float32) * g_a[..., None]
            small = cv2.resize(emis, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
            glow = cv2.resize(0.45 * cv2.GaussianBlur(small, (0, 0), 2.5) + 0.3 * cv2.GaussianBlur(small, (0, 0), 8),
                              (W, H), interpolation=cv2.INTER_LINEAR)
            e = 1 - np.exp(-1.4 * (emis + glow))
            lin = srgb_to_linear(img).astype(np.float32)
            img = linear_to_srgb(1 - (1 - lin) * (1 - e)).astype(np.float32)
        self._hud(hud, te, a)
        trgb, ta = surf_rgba(h_surf)
        over(img, trgb, ta)
        self._headlines(img, f, t)
        return dither(img, f)

    # ------------------------------------------------------------ stage 1: two AIs

    def _card(self, hud, g, x0, name, col, l1, o, s, a):
        """A card per AI: its step sizes, its current answer, the right answer, and the verdict."""
        y0, w, h = CARD_Y, CARD_W, CARD_H
        hud.set_source_rgba(*rgb(col), 0.07 * a)
        rr = 18
        hud.new_sub_path()
        hud.arc(x0 + w - rr, y0 + rr, rr, -math.pi / 2, 0)
        hud.arc(x0 + w - rr, y0 + h - rr, rr, 0, math.pi / 2)
        hud.arc(x0 + rr, y0 + h - rr, rr, math.pi / 2, math.pi)
        hud.arc(x0 + rr, y0 + rr, rr, math.pi, 3 * math.pi / 2)
        hud.close_path()
        hud.fill_preserve()
        hud.set_source_rgba(*rgb(col), 0.55 * a)
        hud.set_line_width(2.5)
        hud.stroke()
        font(hud, "black", 64)
        hud.set_source_rgba(*rgb(col), a)
        hud.move_to(x0 + 26, y0 + 72)
        hud.show_text(name)
        font(hud, "bold", 22)
        hud.set_source_rgba(1, 1, 1, 0.75 * a)
        for k, txt in enumerate((f"η₁ = {10 ** l1:.6f}", f"η₂ = {10 ** self.l2:.6f}")):
            hud.move_to(x0 + w - 24 - hud.text_extents(txt).x_advance, y0 + 40 + 30 * k)
            hud.show_text(txt)
        font(hud, "bold", 18)
        hud.set_source_rgba(1, 1, 1, 0.5 * a)
        show_tracked(hud, "ITS ANSWER", x0 + 26, y0 + 122, 0.12 * 18)
        blown = name == "B" and s >= self.kB
        done = name == "A" and s >= self.kA
        if blown:
            u = ease_out_back(min(1.0, (s - self.kB) / 10))
            font(hud, "black", 52)
            hud.set_source_rgba(*rgb(RED), a)
            hud.save()
            hud.translate(x0 + 26, y0 + 186)
            hud.scale(max(0.3, u), max(0.3, u))
            hud.move_to(0, 0)
            hud.show_text("BLEW UP")
            hud.restore()
            font(hud, "bold", 20)
            hud.set_source_rgba(*rgb(RED), 0.85 * a * min(1.0, u))
            hud.move_to(x0 + 26, y0 + 226)
            hud.show_text(f"at step {self.kB}")
        else:
            font(hud, "dbold", 58)
            hud.set_source_rgba(*rgb(BLUE if done else WHITE), a)
            hud.move_to(x0 + 26, y0 + 186)
            hud.show_text(f"{o:.4f}".replace("-", "−"))
            font(hud, "bold", 20)
            hud.set_source_rgba(1, 1, 1, 0.55 * a)
            hud.move_to(x0 + 26, y0 + 226)
            hud.show_text(f"right answer: {self.yt:.4f}".replace("-", "−"))
        if done:
            font(hud, "black", 30)
            lab = "LEARNED ✓"
            hud.set_source_rgba(*rgb(BLUE), a)
            show_tracked(hud, lab, x0 + w - 24 - tracked_width(hud, lab, 0.06 * 30), y0 + 184, 0.06 * 30)

    def _demo(self, img, g, hud, te, a):
        if a <= 0:
            return
        s = step_of(te)
        k = int(s)
        for idx, (name, outs, l1, col) in enumerate((("A", self.outA, self.la, BLUE), ("B", self.outB, self.lb, RED))):
            o = float(outs[min(k, len(outs) - 1)])
            self._card(hud, g, CARD_X[idx], name, col, l1, o, s, a)
        # the answers, step by step (log-scaled steps), against the right answer
        lo, hi = self.yt - Y_HALF, self.yt + Y_HALF
        def px(step):
            return CH_X0 + (CH_X1 - CH_X0) * math.log10(1 + step) / math.log10(501)
        def py(v):
            return CH_Y1 - (CH_Y1 - CH_Y0) * (v - lo) / (hi - lo)
        font(hud, "bold", 19)
        hud.set_source_rgba(1, 1, 1, 0.55 * a)
        show_tracked(hud, "ITS ANSWER AT EACH STEP", CH_X0, CH_Y0 - 26, 0.06 * 19)
        for st in (0, 1, 10, 100, 500):
            xx = px(st)
            hud.set_source_rgba(1, 1, 1, 0.08 * a)
            hud.set_line_width(1.5)
            hud.move_to(xx, CH_Y0)
            hud.line_to(xx, CH_Y1)
            hud.stroke()
            lab = "STEP 0" if st == 0 else str(st)
            hud.set_source_rgba(1, 1, 1, 0.5 * a)
            w = tracked_width(hud, lab, 0.06 * 19)
            show_tracked(hud, lab, min(max(xx - w / 2, CH_X0), CH_X1 - w), CH_Y1 + 32, 0.06 * 19)
        yt = py(self.yt)
        hud.set_source_rgba(1, 1, 1, 0.55 * a)
        hud.set_line_width(2)
        hud.set_dash([10, 8])
        hud.move_to(CH_X0, yt)
        hud.line_to(CH_X1, yt)
        hud.stroke()
        hud.set_dash([])
        font(hud, "bold", 18)
        lab = "RIGHT ANSWER"
        show_tracked(hud, lab, CH_X1 - tracked_width(hud, lab, 0.1 * 18), yt - 12, 0.1 * 18)
        for name, outs, col in (("B", self.outB, RED), ("A", self.outA, BLUE)):
            n = min(len(outs), k + 1)
            if n < 1:
                continue
            g.save()
            g.rectangle(CH_X0 - 12, CH_Y0 - 14, CH_X1 - CH_X0 + 24, CH_Y1 - CH_Y0 + 28)
            g.clip()
            g.set_source_rgba(*rgb(col), a * (0.6 if name == "B" else 1.0))
            g.set_line_width(2.6 if name == "B" else 3.0)
            pts = [(px(i), py(min(max(float(outs[i]), lo - 0.3), hi + 0.3))) for i in range(n)]
            if k < len(outs) - 1 and n >= 1:                       # glide to the next step
                fr = s - k
                x1, y1 = px(k + fr), py(min(max(float(outs[k] + (outs[k + 1] - outs[k]) * fr), lo - 0.3), hi + 0.3))
                pts.append((x1, y1))
            g.move_to(*pts[0])
            for p in pts[1:]:
                g.line_to(*p)
            g.stroke()
            g.restore()
            hx, hy = pts[-1]
            if name == "B" and s >= self.kB:
                u = min(1.0, (s - self.kB) / 6)
                g.set_source_rgba(*rgb(AMBER), a * (1 - 0.6 * u))
                g.arc(px(self.kB), min(max(hy, CH_Y0 - 10), CH_Y1 + 10), 10 + 30 * u, 0, 2 * math.pi)
                g.set_line_width(4)
                g.stroke()
            else:
                g.set_source_rgba(*rgb(col), a)
                g.arc(hx, min(max(hy, CH_Y0 - 10), CH_Y1 + 10), 7, 0, 2 * math.pi)
                g.fill()

    # ------------------------------------------------------------ stages 2 and 3: the map

    def _map(self, img, hud, te, a):
        if a <= 0:
            return
        z = zoom_level(te)
        mp = self.map_image(z)
        if te < REVEAL[1] + 0.05:                                   # the scan: rows appear top to bottom
            r = smooth((te - REVEAL[0]) / (REVEAL[1] - REVEAL[0]))
            rows = int(round(r * MS))
            mp[rows:] = 0
            if 0 < rows < MS:
                band = np.exp(-((np.arange(MS) - rows) / 6.0) ** 2)[:, None, None]
                mp = np.clip(mp + band * 0.6, 0, 1)
            reg = img[MY:MY + MS, MX:MX + MS]
            reg += (mp - reg) * a * (np.arange(MS)[:, None, None] < rows + 6)
        else:
            reg = img[MY:MY + MS, MX:MX + MS]
            reg += (mp - reg) * a
        # frame
        hud.set_source_rgba(1, 1, 1, 0.25 * a)
        hud.set_line_width(2)
        hud.rectangle(MX - 1, MY - 1, MS + 2, MS + 2)
        hud.stroke()
        # axes (while the map is the whole range)
        a_ax = a * smooth((te - REVEAL[0]) / 0.4) * (1 - smooth((te - (ZOOM0 + 0.3)) / 0.6))
        if a_ax > 0:
            font(hud, "bold", 21)
            c, h = self.view(z)
            for lab, x, y in ((f"10{sup(round(c[0] - h))}", MX, MY + MS + 30), (f"10{sup(round(c[0] + h))}", MX + MS, MY + MS + 30)):
                hud.set_source_rgba(1, 1, 1, 0.7 * a_ax)
                ww = hud.text_extents(lab).x_advance
                hud.move_to(min(max(x - ww / 2, MX), MX + MS - ww), y)
                hud.show_text(lab)
            s1 = "STEP SIZE η₁ (LAYER 1) →"
            ww = tracked_width(hud, s1, 0.06 * 21)
            show_tracked(hud, s1, MX + MS / 2 - ww / 2, MY + MS + 30, 0.06 * 21)
            hud.save()
            hud.translate(MX + 30, MY + MS - 16)
            hud.rotate(-math.pi / 2)
            s2 = "STEP SIZE η₂ (LAYER 2) →"
            hud.set_source_rgba(0, 0, 0, 0.55 * a_ax)
            ww = tracked_width(hud, s2, 0.06 * 21)
            hud.rectangle(-8, -24, ww + 16, 34)
            hud.fill()
            hud.set_source_rgba(1, 1, 1, 0.8 * a_ax)
            show_tracked(hud, s2, 0, 0, 0.06 * 21)
            hud.restore()
        # A and B
        a_ab = a * smooth((te - 13.1) / 0.4)
        if a_ab > 0:
            pa = self.to_screen(z, self.la, self.l2)
            pb = self.to_screen(z, self.lb, self.l2)
            sep = abs(pb[0] - pa[0])
            pulse = 1 + 0.12 * math.sin(2 * math.pi * 1.2 * te)
            if sep < 34:
                self._ring(hud, (pa[0] + pb[0]) / 2, pa[1], 22 * pulse, WHITE, "A, B", a_ab)
            else:
                u = smooth((sep - 34) / 30)
                self._ring(hud, pa[0], pa[1], 18, BLUE, "A", a_ab * u, left=pa[0] < pb[0])
                self._ring(hud, pb[0], pb[1], 18, RED, "B", a_ab * u, left=pb[0] < pa[0])

    def _ring(self, ctx, x, y, r, col, lab, a, left=False):
        if not (MX - 40 < x < MX + MS + 40 and MY - 40 < y < MY + MS + 40):
            return
        for lw, c, al in ((7, (0, 0, 0), 0.6), (3.5, rgb(col), 1.0)):
            ctx.set_source_rgba(*c, al * a)
            ctx.set_line_width(lw)
            ctx.new_sub_path()
            ctx.arc(x, y, r, 0, 2 * math.pi)
            ctx.stroke()
        font(ctx, "black", 34)
        w = ctx.text_extents(lab).x_advance
        tx = x - r - 12 - w if left else x + r + 12
        ctx.set_source_rgba(0, 0, 0, 0.6 * a)
        ctx.rectangle(tx - 8, y - 30, w + 16, 42)
        ctx.fill()
        ctx.set_source_rgba(*rgb(col), a)
        ctx.move_to(tx, y + 2)
        ctx.show_text(lab)

    # ------------------------------------------------------------ the HUD

    def _hud(self, ctx, te, a):
        big = {str(c): 50 for c in range(10)}
        big.update({",": 22, ".": 22, "×": 50})
        font(ctx, "bold", 24)
        if te < MAPT[0]:
            u = smooth((te - DEMO[0]) / 0.35)
            k = int(step_of(te))
            ctx.set_source_rgba(1, 1, 1, 0.55 * u)
            show_tracked(ctx, "GRADIENT DESCENT STEP", 70, 470, 0.14 * 24)
            lab = "WEIGHTS PER AI"
            show_tracked(ctx, lab, 910 - tracked_width(ctx, lab, 0.14 * 24), 470, 0.14 * 24)
            font(ctx, "dbold", 76)
            ctx.set_source_rgba(*rgb(WHITE), u)
            show_cells(ctx, fmt(k), 70, 545, big)
            v = fmt(self.meta["weights"])
            show_cells(ctx, v, 910 - cells_width(ctx, v, big), 545, big)
            return
        u = smooth((te - MAPT[0]) / 0.3)
        z = zoom_level(te)
        if te < REVEAL[1]:
            r = smooth((te - REVEAL[0]) / (REVEAL[1] - REVEAL[0]))
            n = int(round(r * self.N)) * self.N
        else:
            n = self.count(z)
        ctx.set_source_rgba(1, 1, 1, 0.55 * u)
        show_tracked(ctx, "ZOOM", 70, 470, 0.14 * 24)
        lab = "AIs TRAINED"
        show_tracked(ctx, lab, 910 - tracked_width(ctx, lab, 0.14 * 24), 470, 0.14 * 24)
        font(ctx, "dbold", 76)
        ctx.set_source_rgba(*rgb(WHITE), u)
        zs = "×" + fmt(round(2 ** z))
        show_cells(ctx, zs, 70, 545, big)
        v = fmt(n)
        ctx.set_source_rgba(*rgb(CYAN), u)
        show_cells(ctx, v, 910 - cells_width(ctx, v, big), 545, big)
        font(ctx, "bold", 22)
        ctx.set_source_rgba(*rgb(BLUE), 0.95 * u)
        show_tracked(ctx, "■ LEARNED", 70, 592, 0.08 * 22)
        ctx.set_source_rgba(*rgb(RED), 0.95 * u)
        lab = "■ BLEW UP"
        show_tracked(ctx, lab, 910 - tracked_width(ctx, lab, 0.08 * 22), 592, 0.08 * 22)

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


SUP = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def sup(n):
    return str(int(n)).translate(SUP)


def _segments(s):
    """Split text into runs for Inter and for the one glyph it lacks (the nabla), drawn in DejaVu Sans."""
    out, cur = [], ""
    for ch in s:
        if ch == "∇":
            if cur:
                out.append((cur, False))
            out.append((ch, True))
            cur = ""
        else:
            cur += ch
    if cur:
        out.append((cur, False))
    return out


def _font_for(ctx, kind, size, alt):
    if alt:
        import cairo
        ctx.select_font_face("DejaVu Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
        ctx.set_font_size(size * 0.92)
    else:
        font(ctx, kind, size)


def rich_width(ctx, s, kind, size):
    w = 0.0
    for seg, alt in _segments(s):
        _font_for(ctx, kind, size, alt)
        w += ctx.text_extents(seg).x_advance
    return w


def rich_show(ctx, s, kind, size, x, base):
    for seg, alt in _segments(s):
        _font_for(ctx, kind, size, alt)
        ctx.move_to(x, base)
        ctx.show_text(seg)
        x += ctx.text_extents(seg).x_advance
