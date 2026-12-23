"""The moving-sofa problem: what is the biggest sofa that can be slid and turned round a corner in a hallway 1 wide?
A square (area 1) slides round; a half-disc pivots on the corner (pi/2); Hammersley's telephone (1968) splits the
half-disc, fills the gap and bites out a hole (pi/2 + 2/pi). Then the flip: hold the sofa still, turn the hallway
round it, and cut away whatever a wall touches. A computer bends the turn to keep as much sofa as it can (L-BFGS-B on
the corner's path, every iterate re-carved on screen) and stops at 2.2195, right on Gerver's sofa (1992), whose
18-piece outline is built from Romik's closed form. The first 2.4 s continue the end of the loop.
    frame(f) -> uint8 1080x1920 RGB"""

import json
import math
import os
import sys

import cairo
import cv2
import numba as nb
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from sofasim import R_SUB, SOFA_PX, WORLD_PX, _fine, gerver_x, ham  # noqa: E402
from textkit import (H, W, cells_width, dither, ease_out_back, ease_out_cubic, font, layer,  # noqa: E402
                     linear_to_srgb, over, rgb, show_cells, show_tracked, smooth, srgb_to_linear,
                     surf_rgba, tracked_width)

FPS, N_FRAMES = 60, 1800
DUR = N_FRAMES / FPS
WIPE = (2.4, 2.9)
CYAN, MAGENTA, AMBER, WHITE, SLATE = "#2EE6FF", "#FF3D7F", "#FFC94D", "#F5F7FF", "#7C88B5"
CX = 470
MAX_TEXT_W = 820
HUD_X = (70, 392, 910)
HUD_CELLS = {**{str(c): 42 for c in range(10)}, ".": 17, "%": 50, "+": 40, "-": 30}
CAM_WORLD = (611.0, 1266.0, WORLD_PX)            # inner corner on screen and px per unit, hallway frame
CAM_SOFA = (660.0, 880.0, SOFA_PX)               # sofa frame: the sofa (x from about -2.25 to 1, y 0..1) centred
BIG = 9.0
EVERY = 4                                         # one wall copy in 4 of Hammersley's 640 (8 of 1,280)
LINE_W = (0.34, 0.38)                             # their weights (outer, inner)
WALL_LEN = 3.0                                    # how much of each wall the carving lines show
WALL_X = (-2.28, 1.0, 0.12)                       # ... only over the slab's x-range (sofa units), fading outside it
H90 = math.pi / 2

# ---------------------------------------------------------------- timeline (effective time te, seconds)
SQ_IN, SQ_UP = (2.9, 4.05), (4.3, 5.25)                      # the square slides in, then up
HD_IN, HD_TURN, HD_UP = (5.3, 6.05), (6.15, 7.15), (7.25, 7.95)   # the half-disc slides in, pivots, slides up
HM_CAM = (7.85, 8.45)                                        # camera to the sofa view
HM_IN = (8.0, 8.3)                                           # a half-disc appears at the corner
HM_SPLIT, HM_BLOCK, HM_BITE = (8.35, 8.95), (8.95, 9.3), (9.3, 9.7)
HM_TURN = (9.85, 11.45)                                      # the telephone turns along its exact path
HM_CAM2 = (9.85, 10.5)
HM_OUT = (11.45, 11.7)                                       # fade out in the vertical arm
CV_IN = (11.7, 12.0)                                         # the slab of material fades in (sofa frame)
CV_TURN = (12.05, 14.15)                                     # the hallway turns round it, carving
OPT = (14.8, 17.3)                                           # the optimiser's iterates
GV_DROP = (19.75, 20.35)                                     # Gerver's outline drops and snaps on
DRIFT = (23.4, 25.85)                                        # a slow push in on the resting sofa
FIN_CAM = (25.85, 26.6)                                      # camera back to the hallway view
FIN_HALL = (25.85, 26.3)                                     # the hallway fades in round the resting sofa
TURN_T0, TURN_T1 = 26.35, 27.35                              # the final turn eases in, then runs at a steady rate
OMEGA = (math.pi / 4) / ((TURN_T1 - TURN_T0) / 2 + DUR - TURN_T1)   # so that it is at 45 degrees at t = 30.0
HUD_ROLL = 0.35
SPLIT_JOIN = 0.3                                             # the half-disc's glow eases from one piece to two
GLINT = (22.95, 25.4)                                        # a glint runs once round Gerver's 18 pieces (Baek beat)
CHIP = (150, 1340, 820, 64)                                  # chip: text left, values right edge, first baseline, row step
BAND = (560, 1640)                                           # rows the sofa-frame layers can touch


def lerp(a, b, u):
    return a + (b - a) * u


def fmt4(a):
    return f"{a:.4f}"


def fmt_pct(p):
    return f"+{p:.1f}%" if p >= 0 else f"-{-p:.1f}%"


def rot(pts, ang):
    c, s = math.cos(ang), math.sin(ang)
    return np.stack([c * pts[:, 0] - s * pts[:, 1], s * pts[:, 0] + c * pts[:, 1]], 1)


def to_world(pts, tau, c):
    """Sofa coordinates -> hallway coordinates for the pose (tau, c): q = R_-tau (p - c)."""
    return rot(pts - np.asarray(c), -tau)


def to_sofa(pts, tau, c):
    """Hallway coordinates -> sofa coordinates: p = c + R_tau q."""
    return rot(pts, tau) + np.asarray(c)


def cam_xy(pts, cam):
    ox, oy, s = cam
    return np.stack([ox + s * pts[:, 0], oy + s * pts[:, 1]], 1)


def cam_mix(a, b, u):
    u = smooth(u)
    return tuple(lerp(p, q, u) for p, q in zip(a, b))


def final_tau(te):
    """The last turn, a function of absolute time: eases in from rest at TURN_T0, then steady; 45 deg at te = 30."""
    if te <= TURN_T0:
        return 0.0
    if te <= TURN_T1:
        return OMEGA * (te - TURN_T0) ** 2 / (2 * (TURN_T1 - TURN_T0))
    return OMEGA * ((TURN_T1 - TURN_T0) / 2 + te - TURN_T1)


def build_stage(te):
    """Hammersley's build at rest at the corner, each part as a fraction of its final size: how far the halves have
    parted (to 4/pi), how high the block has risen from the outer wall (to 1), the bite's radius (to 2/pi)."""
    sp = smooth((te - HM_SPLIT[0]) / (HM_SPLIT[1] - HM_SPLIT[0]))
    blk = smooth((te - HM_BLOCK[0]) / (HM_BLOCK[1] - HM_BLOCK[0]))
    bite = smooth((te - HM_BITE[0]) / (HM_BITE[1] - HM_BITE[0]))
    return sp, blk, bite


def smooth_arr(u):
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3 - 2 * u)


def wall_window(cam):
    """Column weights for the carving lines: 1 over the slab's x-range, fading to 0 just outside it (beyond the slab
    the walls cut nothing, and their fans would run off the screen)."""
    ox, _, s = cam
    x = (np.arange(W) + 0.5 - ox) / s
    x0, x1, r = WALL_X
    return (smooth_arr((x - (x0 - r)) / r) * smooth_arr(((x1 + r) - x) / r)).astype(np.float32)


# ---------------------------------------------------------------- rasterising


@nb.njit(cache=True)
def wu_lines(buf, segs, w):
    """Anti-aliased 1 px lines (Xiaolin Wu), added into a float buffer so that dense regions glow. Each line fades
    linearly from full weight at its first point to nothing at its second."""
    h, wd = buf.shape
    for i in range(segs.shape[0]):
        x0, y0, x1, y1 = segs[i, 0], segs[i, 1], segs[i, 2], segs[i, 3]
        steep = abs(y1 - y0) > abs(x1 - x0)
        if steep:
            x0, y0, x1, y1 = y0, x0, y1, x1
        xs0 = x0
        if x0 > x1:
            x0, x1, y0, y1 = x1, x0, y1, y0
        dx = x1 - x0
        if dx < 1e-9:
            continue
        gr = (y1 - y0) / dx
        k = w * math.sqrt(1 + gr * gr)
        xa = max(x0, -2.0)
        xb = min(x1, float((h if steep else wd) + 1))
        if xb <= xa:
            continue
        xs = int(math.floor(xa))
        xe = int(math.floor(xb))
        for x in range(xs, xe + 1):
            y = y0 + gr * (x - x0)
            yi = int(math.floor(y))
            fr = y - yi
            kw = k * max(0.0, 1.0 - abs(x - xs0) / dx)
            if steep:
                if 0 <= x < h:
                    if 0 <= yi < wd:
                        buf[x, yi] += kw * (1 - fr)
                    if 0 <= yi + 1 < wd:
                        buf[x, yi + 1] += kw * fr
            else:
                if 0 <= x < wd:
                    if 0 <= yi < h:
                        buf[yi, x] += kw * (1 - fr)
                    if 0 <= yi + 1 < h:
                        buf[yi + 1, x] += kw * fr


@nb.njit(cache=True)
def carve_cols(P, n, r, xs, J):
    """The sofa left by the walls at fine angles 1..J (and the corner's path up to J) on the vertical lines xs:
    (bottom, top); empty where top <= bottom. With J = n r this is the full carving of sofasim.profile."""
    m = n * r
    X, Y, tn, ct, av, bu, kk, ww = _fine(P, n, r)
    yn = P[n, 1]
    xa = P[n, 0] - 1.0
    lo = np.empty(xs.shape[0])
    hi = np.empty(xs.shape[0])
    jw = min(J, m - 1)
    jc = min(J, m)
    for i in range(xs.shape[0]):
        px = xs[i]
        h_ = min(1.0, 1.0 + yn)
        l_ = max(0.0, yn)
        if px < xa or px > 1.0:
            lo[i] = 0.0
            hi[i] = 0.0
            continue
        for j in range(1, jw + 1):
            v = av[j] + tn[j] * px
            if v < h_:
                h_ = v
            u = bu[j] - ct[j] * px
            if u < h_:
                h_ = u
            dx = px - X[j]
            g = Y[j] + tn[j] * dx if dx < 0 else Y[j] - ct[j] * dx
            if g > l_:
                l_ = g
        for j in range(jc):
            x0 = X[j]
            x1 = X[j + 1]
            if (x0 - px) * (x1 - px) <= 0.0 and x0 != x1:
                g = Y[j] + (px - x0) / (x1 - x0) * (Y[j + 1] - Y[j])
                if g > l_:
                    l_ = g
        lo[i] = l_
        hi[i] = h_
    return lo, hi


def fine_points(P, n, r):
    m = n * r
    j = np.arange(m + 1)
    k = np.minimum(j // r, n - 1)
    f = (j - k * r) / r
    return np.stack([(1 - f) * P[k, 0] + f * P[k + 1, 0], (1 - f) * P[k, 1] + f * P[k + 1, 1], H90 * j / m], 1)


def wall_segments(pts, cam, length=WALL_LEN):
    """Screen segments of the hallway's four walls for each corner position (x, y, tau) in the sofa frame: the two
    outer walls run from the outer corner, the two inner walls from the inner corner, each `length` long."""
    x, y, t = pts[:, 0], pts[:, 1], pts[:, 2]
    c, s = np.cos(t), np.sin(t)
    mu = np.stack([c, s], 1)
    nu = np.stack([-s, c], 1)
    p = np.stack([x, y], 1)
    out_c = p + mu + nu
    so = np.concatenate([np.concatenate([out_c, out_c - length * d], 1) for d in (mu, nu)])
    si = np.concatenate([np.concatenate([p, p - length * d], 1) for d in (mu, nu)])
    ox, oy, sc = cam
    tr = np.array([sc, sc, sc, sc])
    off = np.array([ox, oy, ox, oy])
    return so * tr + off, si * tr + off


def column_coverage(lo_s, hi_s, y0, y1):
    """Per-pixel vertical coverage of the interval [lo_s, hi_s] (screen y, one per column) for rows y0..y1-1."""
    yy = np.arange(y0, y1, dtype=np.float32)[:, None]
    top = np.clip(np.minimum(yy + 1, hi_s[None]) - np.maximum(yy, lo_s[None]), 0, 1)
    return top.astype(np.float32)


class Scene:
    def __init__(self, data_path):
        d = np.load(data_path)
        with open(data_path.replace(".npz", ".json")) as fh:
            self.meta = m = json.load(fh)
        self.iter_paths = d["iter_paths"]
        self.iter_areas = d["iter_areas"]
        self.walls = d["walls"]                                     # Hammersley's 640 wall positions (x, y, tau)
        self.carve_areas = d["carve_areas"]                         # ... and the area left after each of them
        self.n_opt = self.iter_paths.shape[1] - 1
        self.k_first = m["k_first"]
        self.half = m["half_disc"]
        # outlines (sofa coordinates): top part first or split index for colouring
        self.poly_sq = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
        self.poly_half = d["half_poly"]
        self.poly_ham = d["hammersley_poly"]
        self.poly_ger = d["gerver_poly"]
        self.ger_shift = float(d["gerver_shift"])                    # slid along the hallway onto the computer's
        br = d["gerver_breaks"]
        self.ger_split = int(br[8])                                  # pieces 1-9 bottom (magenta), 10-18 top
        self.ger_breaks = br
        self.ham_n = 160
        self.P_ham = ham(self.ham_n)
        self.bg = self._background()
        yy = np.arange(H, dtype=np.float32)
        self.top_mask = np.clip((yy - 640.0) / 120.0, 0, 1) ** 2 * (3 - 2 * np.clip((yy - 640.0) / 120.0, 0, 1))
        self.top_mask = self.top_mask.astype(np.float32)[:, None]
        # pixel columns of the sofa view and the telephone's carving there (for the amber gain)
        self.cols = np.arange(W, dtype=np.float64)
        ox, oy, s = CAM_SOFA
        self.col_x = (self.cols + 0.5 - ox) / s
        self.tel_lo, self.tel_hi = carve_cols(self.P_ham, self.ham_n, R_SUB, self.col_x, self.ham_n * R_SUB)
        self.win_sofa = wall_window(CAM_SOFA)
        # Gerver's outline by arc length (for the glint that runs round its 18 pieces)
        seg = np.hypot(*np.diff(np.vstack([self.poly_ger, self.poly_ger[:1]]), axis=0).T)
        self.ger_s = np.r_[0.0, np.cumsum(seg)]
        self._opt_schedule()
        self._build_schedule()
        self._carve_schedule()
        self.cues = self._cues()
        self._check_cues()

    # ------------------------------------------------------------ data-derived schedules

    def _opt_schedule(self):
        """Which optimiser iterate each frame of OPT shows (from the first one above Hammersley's area to the last),
        and the exact HUD strings for it."""
        a = self.iter_areas
        k0, k1 = self.k_first, len(a) - 1
        a0, a1 = a[k0], a[k1]
        self.opt_k = {}
        for f in range(int(round(OPT[0] * FPS)), N_FRAMES):
            te = f / FPS
            u = min(1.0, max(0.0, (te - OPT[0]) / (OPT[1] - OPT[0])))
            target = a0 + (a1 - a0) * (1 - (1 - u) ** 1.6)
            k = int(np.searchsorted(a, target - 1e-15))
            self.opt_k[f] = min(max(k, k0), k1)
        ks = [self.opt_k[f] for f in sorted(self.opt_k)]
        assert all(q >= p for p, q in zip(ks, ks[1:])) and ks[0] == k0 and ks[-1] == k1
        assert a[k0] > self.meta["hammersley_exact"] >= a[k0 - 1]
        assert fmt4(a[k1]) == fmt4(self.meta["computer"]) == "2.2195"
        self.opt_str = {f: (fmt4(a[k]), fmt_pct(100 * (a[k] / self.half - 1))) for f, k in self.opt_k.items()}

    def opt_iter(self, f, te):
        if te < OPT[0]:
            return self.k_first
        return self.opt_k.get(f, len(self.iter_areas) - 1)

    def build_area(self, blk, bite):
        """Area of Hammersley's sofa as built so far: the half-disc, plus the block risen to height blk (4/pi wide),
        minus the bite of radius (2/pi) bite (a half-disc, area (2/pi) bite^2), from the sim's pi/2, 4/pi and 2/pi."""
        m = self.meta
        return m["pi_2"] + m["ham_block"] * blk - m["ham_bite"] * bite * bite

    def _build_schedule(self):
        """The AREA the HUD counts while the telephone is built (from the split at 8.35 s to 9.7 s; the label has
        rolled to HAMMERSLEY before the block starts to rise at 8.95 s): in every frame exactly the area of the shape
        drawn in that frame (checked against the formula and the drawn mask's pixels in _check_cues)."""
        f0, f1 = int(math.ceil(HM_SPLIT[0] * FPS - 1e-9)), int(round(HM_TURN[0] * FPS))
        self.build_str = {f: fmt4(self.build_area(*build_stage(f / FPS)[1:])) for f in range(f0, f1 + 1)}

    def carve_J(self, te):
        """How many of Hammersley's 640 wall positions the turning hallway has passed at te."""
        m = self.ham_n * R_SUB
        u = (te - CV_TURN[0]) / (CV_TURN[1] - CV_TURN[0])
        return int(math.floor(m * min(max(u, 0.0), 1.0) + 1e-9))

    def _carve_schedule(self):
        """The AREA and VS HALF-DISC the HUD counts down during the carving: in every frame exactly the area left by
        the walls drawn in that frame (the sim's area after each wall position)."""
        ca = self.carve_areas
        assert len(ca) == self.ham_n * R_SUB + 1
        self.carve_str = {}
        for f in range(int(round(CV_IN[0] * FPS)), int(round(OPT[0] * FPS))):
            J = self.carve_J(f / FPS)
            self.carve_str[f] = (fmt4(ca[J]), fmt_pct(100 * (ca[J] / self.half - 1)))

    # ------------------------------------------------------------ text

    def _cues(self):
        m = self.meta
        yrs = m["years"]
        hook = [("Biggest sofa round a corner?", "black", 68, WHITE, 312, 1),
                (f"Mathematicians spent {m['years_open']} years on it.", "dbold", 48, AMBER, 398, 1)]
        return [
            (0.0, 2.35, hook, 0, 6, "none"),
            (2.9, 5.2, [(f"Hallway {m['hallway_width']:.0f} wide. No lifting.", "black", 66, WHITE, 312, 1),
                         (f"A square slides round: area {m['square']:.0f}.", "dbold", 50, CYAN, 400, 1)], 8, 6, "pop"),
            (5.3, 7.75, [("A half-disc pivots on the corner:", "black", 60, WHITE, 312, 1),
                         (f"area π/2 = {fmt4(m['half_disc'])}.", "dbold", 52, CYAN, 400, 1)], 8, 6, "pop"),
            (7.9, 11.55, [(f"Hammersley, {yrs['hammersley']}: split it,", "black", 62, WHITE, 312, 1),
                          ("add a block, bite out a hole.", "dbold", 52, CYAN, 400, 1)], 8, 6, "pop"),
            (11.7, 14.6, [("Hold the sofa, turn the hallway:", "black", 60, WHITE, 312, 1),
                          ("whatever a wall touches is cut away.", "dbold", 48, CYAN, 400, 1)], 8, 6, "pop"),
            (14.75, 17.25, [("Now a computer bends the turn", "black", 60, WHITE, 312, 1),
                            ("to keep as much sofa as it can.", "dbold", 50, AMBER, 400, 1)], 8, 6, "pop"),
            (17.4, 20.2, [(f"It stops at {fmt4(m['computer'])}.", "black", 76, WHITE, 312, 1),
                          ("It can't find a better bend.", "dbold", 52, AMBER, 400, 1)], 6, 6, "chaos"),
            (20.35, 22.75, [(f"Gerver's sofa, {yrs['gerver']}: {m['gerver_pieces']} pieces.", "black", 60, WHITE, 312, 1),
                            ("The computer lands right on it.", "dbold", 52, CYAN, 400, 1)], 8, 6, "pop"),
            (22.85, 25.9, [(f"{yrs['baek']}: Jineon Baek posted", "black", 60, WHITE, 262, 1),
                           (f"a {m['baek_pages']}-page proof it's optimal.", "dbold", 48, WHITE, 338, 1),
                           ("Still in peer review.", "dbold", 48, AMBER, 410, 1)], 8, 6, "pop"),
            (26.0, 29.35, [(f"{m['pct_gerver']:.0f}% more sofa than a half-disc.", "black", 58, WHITE, 312, 1),
                           (f"Asked in {yrs['moser']}. A proof posted in {yrs['baek']}.", "dbold", 48, AMBER, 400, 1)],
             8, 6, "pop"),
            (29.45, DUR + 0.2, hook, 12, 0, "fade"),
        ]

    def _check_cues(self):
        """Timing rules: two-line cues at least 2.3 s, three-line at least 3.0 s, gaps of about 0.1 s or more."""
        cs = self.cues
        for (t_in, t_out, lines, _, _, _) in cs[:-1]:
            need = 3.0 if len(lines) >= 3 else 2.3
            assert t_out - t_in >= need - 1e-9, (lines[0][0], t_out - t_in)
        for a, b in zip(cs, cs[1:]):
            assert b[0] - a[1] >= 0.09, (a[2][0][0], b[2][0][0])
        m = self.meta
        assert m["years_open"] == m["years"]["baek"] - m["years"]["moser"] == 58
        assert f"{m['pct_gerver']:.0f}" == f"{m['pct_computer']:.0f}" == "41"
        assert m["hallway_width"] == 1.0 and m["square"] == 1.0 and m["gerver_pieces"] == 18 and m["baek_pages"] == 119
        assert [ln[0] for c in cs for ln in c[2]][:4] == ["Biggest sofa round a corner?",
                                                          "Mathematicians spent 58 years on it.",
                                                          "Hallway 1 wide. No lifting.", "A square slides round: area 1."]
        # every HUD state, whole
        strip = lambda cols: [(lab, val, sub) for lab, val, sub, _ in cols]          # noqa: E731
        assert strip(self._hud_cols("end", 0)) == [("SHAPE", "GERVER", "1992"), ("AREA", "2.2195", None),
                                                   ("VS HALF-DISC", "+41.3%", None)]
        assert strip(self._hud_cols("square", 0)) == [("SHAPE", "SQUARE", None), ("AREA", "1.0000", None),
                                                      (None, None, None)]
        assert strip(self._hud_cols("half", 0)) == [("SHAPE", "HALF-DISC", None), ("AREA", "1.5708", None),
                                                    (None, None, None)]
        assert strip(self._hud_cols("ham", 0)) == [("SHAPE", "HAMMERSLEY", "1968"), ("AREA", "2.2074", None),
                                                   ("VS HALF-DISC", "+40.5%", None)]
        # the build: 1.5708 (the half-disc) up to 2.8440 (plus the block) and down to 2.2074 (minus the bite)
        b0, b1 = min(self.build_str), max(self.build_str)
        assert strip(self._hud_cols("build", b0)) == [("SHAPE", "HAMMERSLEY", "1968"), ("AREA", "1.5708", None),
                                                      (None, None, None)]
        assert strip(self._hud_cols("build", b1)) == [("SHAPE", "HAMMERSLEY", "1968"), ("AREA", "2.2074", None),
                                                      (None, None, None)]
        bv = [self.build_str[f] for f in range(b0, b1 + 1)]
        k_top = int(round(HM_BLOCK[1] * FPS))
        assert bv[k_top - b0] == fmt4(m["ham_built"]) == "2.8440" and max(bv, key=float) == "2.8440"
        assert all(float(q) >= float(p) for p, q in zip(bv[:k_top - b0], bv[1:k_top - b0 + 1]))
        assert all(float(q) <= float(p) for p, q in zip(bv[k_top - b0:], bv[k_top - b0 + 1:]))
        assert bv[0] == fmt4(m["half_disc"]) and bv[-1] == fmt4(m["hammersley_exact"]) == fmt4(m["hammersley"])
        for f in range(b0, b1 + 1):                         # the whole list, against pi/2 + (4/pi) h - (2/pi) b^2
            _, blk, bite = build_stage(f / FPS)
            assert self.build_str[f] == fmt4(math.pi / 2 + 4 / math.pi * blk - 2 / math.pi * bite * bite), f
        for te in (HM_BLOCK[0] + 0.1, HM_BLOCK[1], HM_BITE[0] + 0.2, HM_BITE[1]):    # second method: the pixels
            cov = self._build_mask(te, CAM_SOFA).sum() / CAM_SOFA[2] ** 2
            a = self.build_area(*build_stage(te)[1:])
            assert abs(cov / a - 1) < 2e-3, (te, cov, a)
        # the carving: the slab's 3.2732 counted down, wall by wall, to the telephone's 2.2074
        c0, c1 = min(self.carve_str), max(self.carve_str)
        assert strip(self._hud_cols("carve", c0)) == [("SHAPE", "HAMMERSLEY", "1968"), ("AREA", "3.2732", None),
                                                      ("VS HALF-DISC", "+108.4%", None)]
        assert strip(self._hud_cols("carve", c1)) == [("SHAPE", "HAMMERSLEY", "1968"), ("AREA", "2.2074", None),
                                                      ("VS HALF-DISC", "+40.5%", None)]
        cv = [float(self.carve_str[f][0]) for f in range(c0, c1 + 1)]
        assert all(q <= p for p, q in zip(cv, cv[1:])) and self.carve_J(c1 / FPS) == self.ham_n * R_SUB
        assert self.carve_str[c0][0] == fmt4(m["carve_slab"]) and self.carve_str[c1][0] == fmt4(m["carve_end"])
        xs = np.linspace(self.P_ham[-1, 0] - 1, 1, 40001)
        xs, dx = 0.5 * (xs[1:] + xs[:-1]), xs[1] - xs[0]
        for J in (0, 80, 160, 320, 480, 640):                 # second method: the scene's own carving, 40,000 slices
            lo, hi = carve_cols(self.P_ham, self.ham_n, R_SUB, xs, J)
            assert abs(np.sum(np.clip(hi - lo, 0, None)) * dx - self.carve_areas[J]) < 2e-5, J
        f0, f1 = min(self.opt_str), max(self.opt_str)
        assert strip(self._hud_cols("opt", f0)) == [("SHAPE", "COMPUTER", "320 CHECKPOINTS"), ("AREA", "2.2075", None),
                                                    ("VS HALF-DISC", "+40.5%", None)]
        assert strip(self._hud_cols("opt", f1)) == [("SHAPE", "COMPUTER", "320 CHECKPOINTS"), ("AREA", "2.2195", None),
                                                    ("VS HALF-DISC", "+41.3%", None)]
        a = self.iter_areas
        for f, k in self.opt_k.items():                     # each frame shows exactly its step's values
            assert self.opt_str[f] == (fmt4(a[k]), fmt_pct(100 * (a[k] / self.half - 1)))
        vals = [float(self.opt_str[f][0]) for f in sorted(self.opt_str)]
        assert all(q >= p for p, q in zip(vals, vals[1:]))

    def _background(self):
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        r = np.sqrt((xx - 540) ** 2 + (yy - 1080) ** 2)
        c0 = np.array(srgb_to_linear(rgb("#101528")), np.float32)
        c1 = np.array(srgb_to_linear(rgb("#05060C")), np.float32)
        u = np.clip(r / 1100, 0, 1)[..., None]
        return (c0 * (1 - u) + c1 * u).astype(np.float32)

    # ------------------------------------------------------------ state

    def state(self, t):
        if t < WIPE[1]:
            a = 1.0 if t < WIPE[0] else 1 - smooth((t - WIPE[0]) / (WIPE[1] - WIPE[0] - 0.05))
            return t + DUR, a
        return t, 1.0

    def camera(self, te):
        if te < HM_CAM[0]:
            return CAM_WORLD
        if te < HM_CAM[1]:
            return cam_mix(CAM_WORLD, CAM_SOFA, (te - HM_CAM[0]) / (HM_CAM[1] - HM_CAM[0]))
        if te < HM_CAM2[0]:
            return CAM_SOFA
        if te < HM_CAM2[1]:
            return cam_mix(CAM_SOFA, CAM_WORLD, (te - HM_CAM2[0]) / (HM_CAM2[1] - HM_CAM2[0]))
        if te < CV_IN[0]:
            return CAM_WORLD
        if te < DRIFT[0]:
            return CAM_SOFA
        if te < FIN_CAM[0]:
            return self.drift_cam(te)
        if te < FIN_CAM[1]:
            return cam_mix(self.drift_cam(FIN_CAM[0]), CAM_WORLD, (te - FIN_CAM[0]) / (FIN_CAM[1] - FIN_CAM[0]))
        return CAM_WORLD

    @staticmethod
    def drift_cam(te):
        """A slow push in on the resting sofa while the proof's status is on screen (so that nothing sits still)."""
        z = 1 + 0.045 * smooth((te - DRIFT[0]) / (FIN_CAM[0] - DRIFT[0]))
        ox, oy, s = CAM_SOFA
        cx, cy = 497.0, 1008.0
        return (cx - (cx - ox) * z, cy - (cy - oy) * z, s * z)

    # ------------------------------------------------------------ frame

    def frame(self, f):
        f %= N_FRAMES
        t = f / FPS
        te, a = self.state(t)
        lin = self.bg.copy()
        g_surf, g = layer()
        h_surf, hud = layer()
        emis_r = np.zeros((H, W, 3), np.float32)
        cam = self.camera(te)
        self._stage(g, hud, emis_r, f, t, te, a, cam)
        g_rgb, g_a = surf_rgba(g_surf)
        emis = srgb_to_linear(g_rgb / np.maximum(g_a, 1e-4)[..., None]).astype(np.float32) * g_a[..., None]
        emis += emis_r
        emis *= self.top_mask[..., None]
        small = cv2.resize(emis, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
        glow = cv2.resize(0.45 * cv2.GaussianBlur(small, (0, 0), 2.5) + 0.3 * cv2.GaussianBlur(small, (0, 0), 8),
                          (W, H), interpolation=cv2.INTER_LINEAR)
        e = 1 - np.exp(-1.4 * (emis + glow))
        img = linear_to_srgb(1 - (1 - lin) * (1 - e)).astype(np.float32)
        self._hud(hud, f, t, te)
        trgb, ta = surf_rgba(h_surf)
        over(img, trgb, ta)
        self._headlines(img, f, t)
        return dither(img, f)

    # ------------------------------------------------------------ what is on stage

    def _stage(self, g, hud, emis_r, f, t, te, a, cam):
        # the hallway (fixed) in the hallway-frame segments
        hall_a = self._hall_alpha(te)
        if hall_a > 0:
            self._hallway(g, cam, 0.0, (0.0, 0.0), hall_a)
        if SQ_IN[0] <= te < HD_IN[0]:
            self._square(g, emis_r, te, cam)
        elif HD_IN[0] <= te < HM_IN[0]:
            self._half_disc(g, emis_r, te, cam)
        elif HM_IN[0] <= te < CV_IN[0]:
            self._hammersley(g, emis_r, te, cam)
        if CV_IN[0] <= te < OPT[0]:
            self._carving(g, emis_r, te, cam)
        if OPT[0] - 0.01 <= te < FIN_CAM[1] + 0.01:
            self._optimised(g, hud, emis_r, f, te, cam)
        if te >= FIN_CAM[0]:
            self._final(g, emis_r, te, cam, a if te >= DUR else 1.0)

    def _hall_alpha(self, te):
        if te >= DUR:
            return 1.0
        if te < CV_IN[0]:
            return 1.0 - smooth((te - HM_OUT[0]) / (HM_OUT[1] - HM_OUT[0])) if te >= HM_OUT[0] else 1.0
        if te >= FIN_HALL[0]:
            return smooth((te - FIN_HALL[0]) / (FIN_HALL[1] - FIN_HALL[0]))
        return 0.0

    # ------------------------------------------------------------ drawing helpers

    def _hallway(self, g, cam, tau, c, alpha, width=4.0, floor=True):
        """The L-shaped hallway (width 1): outer walls cyan, inner walls magenta, placed at p = c + R_tau q."""
        inner = np.array([[-BIG, 0], [0, 0], [0, -BIG]], float)
        outer = np.array([[-BIG, 1], [1, 1], [1, -BIG]], float)
        if floor:
            fl = np.array([[-BIG, 0], [0, 0], [0, -BIG], [1, -BIG], [1, 1], [-BIG, 1]], float)
            g.set_source_rgba(*rgb("#16234A"), 0.35 * alpha)
            self._path(g, cam_xy(to_sofa(fl, tau, c), cam), True)
            g.fill()
        for pts, col in ((outer, CYAN), (inner, MAGENTA)):
            q = cam_xy(to_sofa(pts, tau, c), cam)
            g.set_source_rgba(*rgb(col), alpha)
            g.set_line_width(width)
            self._path(g, q, False)
            g.stroke()
        k = cam_xy(to_sofa(np.zeros((1, 2)), tau, c), cam)[0]
        g.set_source_rgba(*rgb(MAGENTA), alpha)
        g.new_sub_path()
        g.arc(k[0], k[1], 6, 0, 2 * math.pi)
        g.fill()

    @staticmethod
    def _path(ctx, pts, close, new=True):
        if new:
            ctx.new_path()
        ctx.move_to(pts[0, 0], pts[0, 1])
        for x, y in pts[1:]:
            ctx.line_to(x, y)
        if close:
            ctx.close_path()

    def _mask_from_poly(self, pts):
        surf = cairo.ImageSurface(cairo.FORMAT_A8, W, H)
        ctx = cairo.Context(surf)
        ctx.set_antialias(cairo.ANTIALIAS_BEST)
        self._path(ctx, pts, True)
        ctx.fill()
        surf.flush()
        buf = np.ndarray((H, surf.get_stride()), np.uint8, surf.get_data())[:, :W]
        return buf.astype(np.float32) / 255

    @staticmethod
    def _heat_of(mask):
        """0 at the edge of the (binary) shape rising to 1 about 52 px inside it."""
        dist = cv2.distanceTransform((mask > 0.5).astype(np.uint8), cv2.DIST_L2, 3)
        return np.clip(dist / 52.0, 0, 1) ** 0.85

    def _glow_body(self, emis_r, mask, alpha, heat=1.0, cut=None, join=None):
        """A white-hot core fading to a cyan rim (by distance from the edge), from a coverage mask; `cut` is
        coverage drawn in another colour instead. `join` = (mask2, w) blends the core with mask2's by w, so that a
        shape splitting in two eases between the two glows instead of jumping."""
        if alpha <= 0:
            return
        u = self._heat_of(mask)
        if join is not None and join[1] > 0:
            u = (1 - join[1]) * u + join[1] * self._heat_of(join[0])
        body = mask if cut is None else np.clip(mask - cut, 0, 1)
        lum = (0.07 + 0.36 * u * heat) * alpha * body
        cyan = np.array(srgb_to_linear(rgb(CYAN)), np.float32)
        white = np.array(srgb_to_linear(rgb("#FFFFFF")), np.float32)
        emis_r += lum[..., None] * (cyan[None, None] * (1 - u[..., None]) + white[None, None] * u[..., None])

    def _outline(self, g, top, bot, alpha, width=4.0):
        for pts, col in ((top, CYAN), (bot, MAGENTA)):
            if len(pts) < 2:
                continue
            g.set_source_rgba(*rgb(col), alpha)
            g.set_line_width(width)
            self._path(g, pts, False)
            g.stroke()

    def _shape_world(self, g, emis_r, poly, split, tau, c, cam, alpha, heat=1.0, top_first=True):
        """A sofa outline (sofa coordinates) placed in the hallway by the pose (tau, c): glowing body, cyan top edge
        (carved by the outer walls), magenta bottom edge (carved by the inner corner)."""
        if alpha <= 0:
            return
        q = cam_xy(to_world(poly, tau, c), cam)
        self._glow_body(emis_r, self._mask_from_poly(q), alpha, heat)
        if top_first:
            top, bot = q[:split + 1], np.vstack([q[split:], q[:1]])
        else:
            bot, top = q[:split + 1], np.vstack([q[split:], q[:1]])
        self._outline(g, top, bot, alpha)

    # ------------------------------------------------------------ the square and the half-disc

    @staticmethod
    def square_pos(te):
        """The square's offset (it only slides: in along the floor, then up the other arm)."""
        if te < SQ_UP[0]:
            u = ease_out_cubic((te - SQ_IN[0]) / (SQ_IN[1] - SQ_IN[0]))
            return (lerp(3.4, 0.0, u), 0.0)
        u = smooth((te - SQ_UP[0]) / (SQ_UP[1] - SQ_UP[0]))
        return (0.0, lerp(0.0, 2.6, u ** 1.4))

    def clear_times(self):
        """When each named shape has finished its turn: the square once it is wholly in the second arm (offset 1),
        the half-disc and the telephone when they reach 90 degrees."""
        lo, hi = SQ_UP
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if self.square_pos(mid)[1] < 1.0 else (lo, mid)
        return dict(square=hi, half_disc=HD_TURN[1], hammersley=HM_TURN[1])

    def hud_key(self, t):
        keys = self.HUD_KEYS
        return keys[max(j for j, (tk, _) in enumerate(keys) if t >= tk)][1]

    def hud_area(self, f):
        """The AREA the HUD shows at frame f (the one rolling in during a roll), as a number."""
        f %= N_FRAMES
        return float(self._hud_cols(self.hud_key(f / FPS), f)[1][1])

    def _square(self, g, emis_r, te, cam):
        c = self.square_pos(te)
        al = smooth((te - SQ_IN[0]) / 0.25) * (1 - smooth((te - (SQ_UP[1] - 0.1)) / 0.15))
        self._shape_world(g, emis_r, self.poly_sq, 2, 0.0, c, cam, al)

    def _half_disc(self, g, emis_r, te, cam):
        if te < HD_TURN[0]:
            u = ease_out_cubic((te - HD_IN[0]) / (HD_IN[1] - HD_IN[0]))
            tau, c = 0.0, (lerp(2.4, 0.0, u), 0.0)
        elif te < HD_UP[0]:
            tau, c = H90 * smooth((te - HD_TURN[0]) / (HD_TURN[1] - HD_TURN[0])), (0.0, 0.0)
        else:
            u = smooth((te - HD_UP[0]) / (HD_UP[1] - HD_UP[0]))
            tau, c = H90, (lerp(0.0, -2.2, u ** 1.4), 0.0)
        al = smooth((te - HD_IN[0]) / 0.25) * (1 - smooth((te - (HD_UP[1] - 0.12)) / 0.12))
        n = len(self.poly_half) // 2
        self._shape_world(g, emis_r, self.poly_half, n - 1, tau, c, cam, al)

    # ------------------------------------------------------------ Hammersley

    def _ham_pose(self, te):
        u = (te - HM_TURN[0]) / (HM_TURN[1] - HM_TURN[0])
        tau = H90 * smooth(min(max(u, 0.0), 1.0))
        rr = 2 / math.pi
        return tau, (-rr + rr * math.cos(2 * tau), rr * math.sin(2 * tau))

    def _build_mask(self, te, cam, closed=False):
        """Coverage of Hammersley's sofa as built at te (sofa frame, one fill so that abutting pieces leave no seam):
        the two quarter discs, the block risen from the outer wall so far, minus the bite so far. `closed` fills the
        whole gap between the halves instead of the block."""
        rr = 2 / math.pi
        sp, blk, bite = build_stage(te)
        sep = 2 * rr * sp
        ang = np.linspace(0, H90, 90)
        right = np.vstack([[[0, 0]], np.stack([np.cos(ang), np.sin(ang)], 1)])
        left = np.vstack([np.stack([-np.sin(ang) - sep, np.cos(ang)], 1), [[-sep, 0]]])
        surf = cairo.ImageSurface(cairo.FORMAT_A8, W, H)
        ctx = cairo.Context(surf)
        ctx.set_antialias(cairo.ANTIALIAS_BEST)
        ctx.new_path()
        for pts in (right, left):
            self._path(ctx, cam_xy(pts, cam), True, new=False)
        h = 1.0 if closed else blk
        if h > 0 and sep > 0:
            self._path(ctx, cam_xy(np.array([[0, 1 - h], [-sep, 1 - h], [-sep, 1], [0, 1]], float), cam), True,
                       new=False)
        ctx.fill()
        if bite > 0:
            ctx.set_operator(cairo.OPERATOR_CLEAR)
            ox, oy, s = cam
            ctx.new_sub_path()
            ctx.arc(ox + s * (-rr), oy, s * rr * bite, 0, 2 * math.pi)
            ctx.fill()
        surf.flush()
        return np.ndarray((H, surf.get_stride()), np.uint8, surf.get_data())[:, :W].astype(np.float32) / 255

    def _hammersley(self, g, emis_r, te, cam):
        rr = 2 / math.pi
        if te < HM_TURN[0]:
            # the build, at rest at the corner: a half-disc splits, the halves part by 4/pi, a block rises from the
            # outer wall to fill the gap, and a half-disc of radius 2/pi is bitten out. The shape is always drawn
            # solid (its AREA on the HUD is exactly what is drawn); as the halves part, the glow eases from one
            # piece to two over SPLIT_JOIN instead of jumping
            al = smooth((te - HM_IN[0]) / (HM_IN[1] - HM_IN[0]))
            sp, blk, bite = build_stage(te)
            sep = 2 * rr * sp
            ang = np.linspace(0, H90, 90)
            mask = self._build_mask(te, cam)
            wj = 1 - smooth((te - HM_SPLIT[0]) / SPLIT_JOIN)
            join = (self._build_mask(te, cam, closed=True), wj) if (0 < wj < 1 and sep > 0) else None
            self._glow_body(emis_r, mask, al, join=join)
            # edges: the two quarter circles (cyan), the bottom of the block (cyan), the bite (magenta)
            ox, oy, s = cam
            g.set_line_width(3)
            g.set_source_rgba(*rgb(CYAN), al)
            self._path(g, cam_xy(np.stack([np.cos(ang), np.sin(ang)], 1), cam), False)
            g.stroke()
            self._path(g, cam_xy(np.stack([-np.sin(ang) - sep, np.cos(ang)], 1), cam), False)
            g.stroke()
            if blk > 0:
                g.set_source_rgba(*rgb(CYAN), al * min(1.0, 6 * blk))
                self._path(g, cam_xy(np.array([[-sep, 1], [0, 1]], float), cam), False)
                g.stroke()
            g.set_source_rgba(*rgb(MAGENTA), al)
            self._path(g, cam_xy(np.array([[-1 - sep, 0], [-sep, 0]], float), cam), False)
            g.stroke()
            self._path(g, cam_xy(np.array([[0, 0], [1, 0]], float), cam), False)
            g.stroke()
            if sep > 0 and bite < 1:
                for x0, x1 in ((-sep, -rr - rr * bite), (-rr + rr * bite, 0.0)):
                    if x1 > x0:
                        self._path(g, cam_xy(np.array([[x0, 0], [x1, 0]], float), cam), False)
                        g.stroke()
            if bite > 0:
                b_ang = np.linspace(0, math.pi, 120)
                arc = np.stack([-rr + rr * bite * np.cos(b_ang), rr * bite * np.sin(b_ang)], 1)
                g.set_source_rgba(*rgb(MAGENTA), al)
                self._path(g, cam_xy(arc, cam), False)
                g.stroke()
            return
        tau, c = self._ham_pose(te)
        al = 1 - smooth((te - HM_OUT[0]) / (HM_OUT[1] - HM_OUT[0]))
        n = len(self.poly_ham) // 2
        self._shape_world(g, emis_r, self.poly_ham, n - 1, tau, c, cam, al)
        # the inner corner's path, traced in the sofa as it goes round (a magenta arc inside the notch)
        if tau > 0.01:
            ts = np.linspace(0, tau, 80)
            arc = np.stack([-rr + rr * np.cos(2 * ts), rr * np.sin(2 * ts)], 1)
            g.set_source_rgba(*rgb(MAGENTA), 0.9 * al)
            g.set_line_width(2.5)
            self._path(g, cam_xy(to_world(arc, tau, c), cam), False)
            g.stroke()

    # ------------------------------------------------------------ the carving (sofa frame)

    def _carving(self, g, emis_r, te, cam):
        u = (te - CV_TURN[0]) / (CV_TURN[1] - CV_TURN[0])
        tau = H90 * min(max(u, 0.0), 1.0)
        J = self.carve_J(te)                        # the HUD's AREA is the sim's area after exactly these J walls
        al = smooth((te - CV_IN[0]) / (CV_IN[1] - CV_IN[0]))
        lo, hi = carve_cols(self.P_ham, self.ham_n, R_SUB, self.col_x, J)
        self._profile_body(g, emis_r, lo, hi, cam, al)
        # the walls already passed: faint additive lines
        if J > 0:
            pts = self.walls[EVERY:J + 1:EVERY]
            self._wall_lines(emis_r, pts, cam, al)
        # the hallway now, bright
        if u <= 1.0 + 0.4 / (CV_TURN[1] - CV_TURN[0]):
            rr = 2 / math.pi
            c = (-rr + rr * math.cos(2 * tau), rr * math.sin(2 * tau))
            ha = al * (1 - smooth((te - CV_TURN[1]) / 0.4))
            self._hallway(g, cam, tau, c, ha, width=3.5, floor=False)
            if tau > 0.005:
                ts = np.linspace(0, tau, 100)
                arc = np.stack([-rr + rr * np.cos(2 * ts), rr * np.sin(2 * ts)], 1)
                g.set_source_rgba(*rgb(MAGENTA), al)
                g.set_line_width(3)
                self._path(g, cam_xy(arc, cam), False)
                g.stroke()

    def _wall_lines(self, emis_r, pts, cam, alpha):
        """The walls at the corner positions pts as 1 px additive lines (dense fans glow), over the slab's x-range
        only; alpha scales the light linearly, so that a fade takes the dense fans down with the rest."""
        if alpha <= 0:
            return
        so, si = wall_segments(pts, cam)
        bo = np.zeros((H, W), np.float32)
        bi = np.zeros((H, W), np.float32)
        wu_lines(bo, so.astype(np.float64), 1.0)
        wu_lines(bi, si.astype(np.float64), 1.0)
        win = self.win_sofa if cam == CAM_SOFA else wall_window(cam)
        cyan = np.array(srgb_to_linear(rgb(CYAN)), np.float32)
        mag = np.array(srgb_to_linear(rgb(MAGENTA)), np.float32)
        lo_ = (1 - np.exp(-LINE_W[0] * bo)) * (alpha * win)
        li_ = (1 - np.exp(-LINE_W[1] * bi)) * (alpha * win)
        emis_r += lo_[..., None] * cyan + li_[..., None] * mag

    def _profile_body(self, g, emis_r, lo, hi, cam, alpha, heat=1.0, edge=True, cut=None):
        """A carved sofa given on the pixel columns (sofa frame, no rotation): glowing body and edges."""
        if alpha <= 0:
            return
        ox, oy, s = cam
        ok = hi > lo
        if not ok.any():
            return
        lo_s = oy + s * lo
        hi_s = oy + s * hi
        y0, y1 = BAND
        cov = column_coverage(np.where(ok, lo_s, 0), np.where(ok, hi_s, 0), y0, y1)
        mask = np.zeros((H, W), np.float32)
        mask[y0:y1] = cov
        cut_full = None
        if cut is not None:
            cut_full = np.zeros((H, W), np.float32)
            cut_full[y0:y1] = cut
        self._glow_body(emis_r, mask, alpha, heat, cut_full)
        if edge:
            idx = np.flatnonzero(ok)
            xs = self.cols[idx] + 0.5
            top = np.stack([xs, hi_s[idx]], 1)
            bot = np.stack([xs, lo_s[idx]], 1)
            # close the ends with short verticals
            top = np.vstack([[xs[0], lo_s[idx[0]]], top, [xs[-1], lo_s[idx[-1]]]])
            self._outline(g, top, bot, alpha)

    # ------------------------------------------------------------ the optimiser, Gerver, Baek (sofa frame)

    def gain_cover(self, lo, hi, cam):
        """Per-pixel coverage of the sofa (lo, hi) minus the telephone, on the rows of BAND."""
        ox, oy, s = cam
        ok = hi > lo
        lo_c = np.maximum(lo, self.tel_lo)
        hi_c = np.minimum(hi, self.tel_hi)
        both = ok & (self.tel_hi > self.tel_lo) & (hi_c > lo_c)
        y0, y1 = BAND
        cov_k = column_coverage(np.where(ok, oy + s * lo, 0), np.where(ok, oy + s * hi, 0), y0, y1)
        cov_b = column_coverage(np.where(both, oy + s * lo_c, 0), np.where(both, oy + s * hi_c, 0), y0, y1)
        return np.clip(cov_k - cov_b, 0, 1)

    def _optimised(self, g, hud, emis_r, f, te, cam):
        k = self.opt_iter(f, te)
        P = self.iter_paths[k]
        n = self.n_opt
        al = 1.0
        if te >= FIN_CAM[0]:
            al = 1 - smooth((te - FIN_CAM[0]) / 0.5)
        if al <= 0:
            return
        col_x = self.col_x if cam == CAM_SOFA else (self.cols + 0.5 - cam[0]) / cam[2]
        lo, hi = carve_cols(P, n, R_SUB, col_x, n * R_SUB)
        # walls of this iterate (one fine angle in 8: 160 of the 1,280), dimming after the optimiser stops
        wa = al * (1 - 0.45 * smooth((te - OPT[1]) / 1.2)) * (1 - smooth((te - 22.6) / 0.8))
        xf = smooth((te - OPT[0]) / 0.3)                # the carving's walls hand over to the iterate's
        if wa > 0.004:
            pts = fine_points(P, n, R_SUB)[2 * EVERY:-1:2 * EVERY]
            self._wall_lines(emis_r, pts, cam, wa * xf)
            if xf < 1:
                self._wall_lines(emis_r, self.walls[EVERY::EVERY], cam, wa * (1 - xf))
        # amber: sofa the computer has gained over the telephone (drawn instead of the white core there)
        ga = al * smooth((te - OPT[0]) / 0.4) * (1 - smooth((te - 22.6) / 0.8))
        gain = self.gain_cover(lo, hi, cam) if ga > 0 else np.zeros((BAND[1] - BAND[0], W), np.float32)
        assert ga == 0 or cam == CAM_SOFA
        heat = 1.0 + 0.12 * math.sin(2 * math.pi * (te - OPT[0]) / 2.4)      # 1.0 at the hand-off, as in the carving
        self._profile_body(g, emis_r, lo, hi, cam, al, heat=heat, cut=gain * ga)
        if ga > 0:
            pulse = 1.0 + (0.3 * (0.5 + 0.5 * math.sin(2 * math.pi * (te - OPT[1]) / 1.6)) if te > OPT[1] else 0.0)
            amber = np.array(srgb_to_linear(rgb(AMBER)), np.float32)
            y0, y1 = BAND
            # the gained slivers are only a few px wide: an amber halo a few px wider makes them read on a phone
            # (the core stays exactly the gained area)
            halo = cv2.GaussianBlur(gain, (0, 0), 3.5)
            emis_r[y0:y1] += ((gain * 1.2 + halo * 2.2) * ga * pulse)[..., None] * amber
        # the corner's path (magenta)
        fp = fine_points(P, n, R_SUB)
        g.set_source_rgba(*rgb(MAGENTA), al * (0.9 if te < OPT[1] + 0.5 else 0.6))
        g.set_line_width(2.5)
        self._path(g, cam_xy(fp[:, :2], cam), False)
        g.stroke()
        if te >= GV_DROP[0] - 0.1:
            self._gerver_overlay(g, hud, te, cam, al)

    def _gerver_overlay(self, g, hud, te, cam, al):
        u = smooth((te - GV_DROP[0]) / (GV_DROP[1] - GV_DROP[0]))
        a_in = smooth((te - GV_DROP[0]) / 0.25) * al * (1 - smooth((te - 25.4) / 0.5))
        if a_in <= 0:
            return
        dy = -90 * (1 - u)
        q = cam_xy(self.poly_ger + np.array([self.ger_shift, 0.0]), cam) + np.array([0, dy])
        flash = math.exp(-max(0.0, te - GV_DROP[1]) / 0.25) if te >= GV_DROP[1] else 0.0
        g.set_source_rgba(1, 1, 1, a_in * (0.9 + 0.1 * flash))
        g.set_line_width(3 + 3 * flash)
        g.set_dash([14, 9], -26.0 * te)                            # the dashes crawl slowly round
        self._path(g, q, True)
        g.stroke()
        g.set_dash([])
        # while the proof's status is on screen, a glint runs once round the 18 pieces (gentle motion, no numbers)
        L = self.ger_s[-1]
        v = (te - GLINT[0]) / (GLINT[1] - GLINT[0])
        env = smooth(v / 0.12) * smooth((1 - v) / 0.12) if 0 < v < 1 else 0.0
        s_g = L * smooth(v)
        sig = 0.12
        if env > 0:
            ss = (s_g + np.linspace(-3 * sig, 3 * sig, 61)) % L
            qs = np.stack([np.interp(ss, self.ger_s, np.r_[q[:, 0], q[0, 0]]),
                           np.interp(ss, self.ger_s, np.r_[q[:, 1], q[0, 1]])], 1)
            g.set_line_width(5)
            for i in range(60):
                if abs(ss[i + 1] - ss[i]) > 6 * sig:          # wrapping past the start
                    continue
                w = math.exp(-(((i + 0.5) / 60 * 6 - 3)) ** 2)
                g.set_source_rgba(1, 1, 1, a_in * env * w)
                g.move_to(*qs[i])
                g.line_to(*qs[i + 1])
                g.stroke()
        # the 18 pieces' joints (each flares as the glint passes)
        for b in self.ger_breaks:
            i = int(b) % len(q)
            p = q[i]
            d = abs(s_g - self.ger_s[i]) % L
            fl = env * math.exp(-(min(d, L - d) / 0.1) ** 2)
            g.set_source_rgba(1, 1, 1, a_in * (0.9 + 0.1 * flash))
            g.new_sub_path()
            g.arc(p[0], p[1], 4.5 + 3.5 * fl, 0, 2 * math.pi)
            g.fill()
        # the chip: the computer's area and the largest gap between the two outlines
        ca = a_in * smooth((te - GV_DROP[1] - 0.2) / 0.3)
        if ca > 0:
            for lab, val, colr, i in self.chip_rows():
                if i == 0:
                    rr_(hud, CHIP[0] - 34, CHIP[1] - 56, CHIP[2] - CHIP[0] + 68, 3 * CHIP[3] + 36, 20)
                    hud.set_source_rgba(*rgb("#0B1020"), 0.84 * ca)
                    hud.fill_preserve()
                    hud.set_source_rgba(1, 1, 1, 0.3 * ca)
                    hud.set_line_width(1.5)
                    hud.stroke()
                y = CHIP[1] + i * CHIP[3]
                font(hud, "bold", 26)
                hud.set_source_rgba(1, 1, 1, 0.62 * ca)
                show_tracked(hud, lab, CHIP[0], y, 0.12 * 26)
                font(hud, "dbold", 44)
                hud.set_source_rgba(*rgb(colr), ca)
                w = hud.text_extents(val).x_advance
                hud.move_to(CHIP[2] - w, y + 3)
                hud.show_text(val)

    def chip_rows(self):
        m = self.meta
        rows = [("COMPUTER", f"{m['computer']:.5f}", AMBER), ("GERVER", f"{m['gerver']:.5f}", WHITE),
                ("LARGEST GAP", f"{m['gerver_dev_px']:.1f} PX", WHITE)]
        assert [r[1] for r in rows] == ["2.21952", "2.21953", "0.3 PX"], rows
        return [(lab, val, colr, i) for i, (lab, val, colr) in enumerate(rows)]

    # ------------------------------------------------------------ the last turn (hallway frame)

    def _final(self, g, emis_r, te, cam, a):
        tau = final_tau(te)
        x, _ = gerver_x(tau)
        c = (float(x[0, 0]), float(x[0, 1]))
        al = smooth((te - FIN_CAM[0]) / 0.5) * a
        self._shape_world(g, emis_r, self.poly_ger, self.ger_split, tau, c, cam, al, top_first=False)

    # ------------------------------------------------------------ the HUD

    def _hud_cols(self, key, f):
        m = self.meta
        yrs = m["years"]
        if key == "square":
            return [("SHAPE", "SQUARE", None, WHITE), ("AREA", fmt4(m["square"]), None, WHITE), (None, None, None, AMBER)]
        if key == "half":
            return [("SHAPE", "HALF-DISC", None, WHITE), ("AREA", fmt4(m["half_disc"]), None, WHITE),
                    (None, None, None, AMBER)]
        if key == "ham":
            return [("SHAPE", "HAMMERSLEY", str(yrs["hammersley"]), WHITE), ("AREA", fmt4(m["hammersley"]), None, WHITE),
                    ("VS HALF-DISC", fmt_pct(m["pct_hammersley"]), None, AMBER)]
        if key == "build":
            a_s = self.build_str.get(f, self.build_str[max(self.build_str)])
            return [("SHAPE", "HAMMERSLEY", str(yrs["hammersley"]), WHITE), ("AREA", a_s, None, WHITE),
                    (None, None, None, AMBER)]
        if key == "carve":
            a_s, p_s = self.carve_str.get(f, self.carve_str[max(self.carve_str)])
            return [("SHAPE", "HAMMERSLEY", str(yrs["hammersley"]), WHITE), ("AREA", a_s, None, WHITE),
                    ("VS HALF-DISC", p_s, None, AMBER)]
        if key == "opt":
            a_s, p_s = self.opt_str.get(f, self.opt_str[max(self.opt_str)])
            return [("SHAPE", "COMPUTER", f"{self.n_opt} CHECKPOINTS", WHITE), ("AREA", a_s, None, WHITE),
                    ("VS HALF-DISC", p_s, None, AMBER)]
        return [("SHAPE", "GERVER", str(yrs["gerver"]), WHITE), ("AREA", fmt4(m["gerver"]), None, WHITE),
                ("VS HALF-DISC", fmt_pct(m["pct_gerver"]), None, AMBER)]

    # the SHAPE rolls to HAMMERSLEY as the half-disc splits (its AREA then counts the build), the slab rolls in with
    # the carving (its AREA counts down), the COMPUTER takes over at the optimiser, GERVER when his outline snaps on
    HUD_KEYS = [(0.0, "end"), (2.9, "square"), (5.3, "half"), (HM_SPLIT[0], "build"), (HM_BITE[1], "ham"),
                (CV_IN[0], "carve"), (OPT[0], "opt"), (GV_DROP[1], "end")]
    LIVE = {"build": (1,), "opt": (1, 2)}          # counters that run on in place while the HUD rolls into them

    def _hud(self, ctx, f, t, te):
        keys = self.HUD_KEYS
        i = max(j for j, (tk, _) in enumerate(keys) if t >= tk)
        assert keys[i][1] == self.hud_key(t)
        tk, key = keys[i]
        cur = self._hud_cols(key, f)
        if i > 0 and t < tk + HUD_ROLL:
            prev = self._hud_cols(keys[i - 1][1], f)
            self._hud_mix(ctx, prev, cur, (t - tk) / HUD_ROLL, self.LIVE.get(key, ()))
        else:
            self._hud_mix(ctx, cur)

    def _hud_label(self, ctx, k, lab, dy=0.0, a=1.0):
        if not lab:
            return
        font(ctx, "bold", 24)
        ctx.set_source_rgba(1, 1, 1, 0.55 * a)
        w = tracked_width(ctx, lab, 0.14 * 24)
        show_tracked(ctx, lab, HUD_X[k] - w if k == 2 else HUD_X[k], 470 + dy, 0.14 * 24)

    def _hud_value(self, ctx, k, val, colr, dy=0.0, a=1.0):
        if not val:
            return
        ctx.set_source_rgba(*rgb(colr), a)
        if k == 0:
            font(ctx, "dbold", 40)
            ctx.move_to(HUD_X[0], 538 + dy)
            ctx.show_text(val)
            return
        font(ctx, "dbold", 64)
        w = cells_width(ctx, val, HUD_CELLS)
        show_cells(ctx, val, HUD_X[k] - w if k == 2 else HUD_X[k], 542 + dy, HUD_CELLS)

    def _hud_note(self, ctx, k, sub, dy=0.0, a=1.0):
        if not sub:
            return
        font(ctx, "bold", 26)
        ctx.set_source_rgba(1, 1, 1, 0.72 * a)
        w = tracked_width(ctx, sub, 0.06 * 26)
        show_tracked(ctx, sub, HUD_X[k] - w if k == 2 else HUD_X[k], 586 + dy, 0.06 * 26)

    @staticmethod
    def _roll(ctx, y0, y1, draw_old, draw_new, e):
        """A slot-counter flip inside the band y0..y1: the old item rises out of the band as the new one rises in
        from below (never overlapping, never both gone)."""
        d = y1 - y0
        ctx.save()
        ctx.rectangle(0, y0, W, d)
        ctx.clip()
        draw_old(-d * e)
        draw_new(d * (1 - e))
        ctx.restore()

    def _hud_mix(self, ctx, A, B=None, v=0.0, live=()):
        """Draw the HUD columns A, flipping over to B by v (0..1). Whatever A and B share stays still; each changed
        label, value or note rolls up inside its own band, so the HUD never blinks or empties. The values of the
        columns in `live` are counters that carry on from A's value: they update in place instead of rolling."""
        if B is None or v <= 0 or v >= 1:
            for k, (lab, val, sub, colr) in enumerate(B if (B is not None and v >= 1) else A):
                self._hud_label(ctx, k, lab)
                self._hud_value(ctx, k, val, colr)
                self._hud_note(ctx, k, sub)
            return
        e = smooth(v)
        for k in range(3):
            (la, va, sa, ca), (lb, vb, sb, cb) = A[k], B[k]
            if la == lb:
                self._hud_label(ctx, k, la)
            else:
                self._roll(ctx, 446, 478, lambda dy: self._hud_label(ctx, k, la, dy),
                           lambda dy: self._hud_label(ctx, k, lb, dy), e)
            if k in live:
                assert la == lb and ca == cb
                self._hud_value(ctx, k, vb, cb)
            elif (va, ca) == (vb, cb):
                self._hud_value(ctx, k, va, ca)
            else:
                self._roll(ctx, 490, 558, lambda dy: self._hud_value(ctx, k, va, ca, dy),
                           lambda dy: self._hud_value(ctx, k, vb, cb, dy), e)
            if sa == sb:
                self._hud_note(ctx, k, sa)
            else:
                self._roll(ctx, 562, 594, lambda dy: self._hud_note(ctx, k, sa, dy),
                           lambda dy: self._hud_note(ctx, k, sb, dy), e)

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
                font(ctx, kind, size)
                w = ctx.text_extents(s).x_advance
                fs = min(1.0, MAX_TEXT_W / w)
                cy = base - size * 0.36
                ctx.save()
                ctx.translate(CX, cy + dy)
                ctx.scale(sc * fs, sc * fs)
                ctx.translate(-CX, -cy)
                ctx.set_source_rgba(*rgb(colr), la)
                ctx.move_to(CX - w / 2, base)
                ctx.show_text(s)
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


def rr_(ctx, x, y, w, h, r):
    """Rounded rectangle path."""
    r = min(r, w / 2, h / 2)
    ctx.new_sub_path()
    ctx.arc(x + w - r, y + r, r, -math.pi / 2, 0)
    ctx.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
    ctx.arc(x + r, y + h - r, r, math.pi / 2, math.pi)
    ctx.arc(x + r, y + r, r, math.pi, 3 * math.pi / 2)
    ctx.close_path()
