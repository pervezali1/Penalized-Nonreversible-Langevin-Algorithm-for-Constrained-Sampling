"""pi is hiding in the Mandelbrot set. Pick c, start at 0, square and add c, again and again: points of the set never
escape, the rest escape after some number of steps (the colours). Aim a tiny gap above the neck, where the big bulb
meets the heart: gap 0.1 escapes after 33 steps, gap 0.01 after 315, and gap 10^-9 after 3,141,592,655, so steps x gap
-> pi. The orbit is drawn in a lens: a z-plane window centred on z = -1/2, laid over the c-plane picture. Its hops
ping-pong across -1/2 and, for smaller gaps, its log-density tightens into a glowing cross. The dent on the other side
(c = 1/4 + gap) does it again with steps x sqrt(gap); a tan curve says why; Boll 1991, a proof for the neck posted in
2025; and plain floats get it wrong. The first 2.9 s continue the end of the loop.
    frame(f) -> uint8 1080x1920 RGB"""

import json
import math
import os
import sys
from fractions import Fraction

import cairo
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import mandelsim  # noqa: E402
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
# the camera: screen x = SX + (re - cx) * s, screen y = SY - (im - cy) * s
SX, SY = 520, 1110
PY0, PY1 = 600, 1612                               # rows of the picture (it fades out at both ends)
S_FULL = 390.0
V_FULL = (-0.72, 0.0, S_FULL)
V_OVER = (-0.10, 0.12, 205.0)
NECK_XY = (430, 1330)                              # where the neck sits on screen in the close-up
DENT_XY = (420, 1060)
S_NECK1, S_NECK2, S_NECK3 = 3000.0, 11000.0, 12400.0
S_DENT1, S_DENT2 = 3000.0, 3500.0
# ---------------------------------------------------------------- timeline (effective time te)
ROLL = 0.22                                        # an in-place HUD roll
ZOUT = (2.9, 3.55)                                 # full view -> overview (the escape circle comes in)
T_DROP = 3.15                                      # the test point c drops in
HOP_T = (3.55, 3.95, 4.35)                         # z1, z2, z3: each hop is drawn over 0.25 s ...
HOP_LAND = tuple(t + 0.22 for t in HOP_T)          # ... and counted (HUD, tick) when it lands
RULE_LAB = (3.35, 5.0)                             # 'never escapes' / 'colour = steps to escape'
ZIN1 = (5.15, 6.45)                                # overview -> the neck
ZIN2 = (6.45, 7.55)
DRIFT = (7.55, 9.3)
SLIDE1 = (5.2, 5.6)                                # the test point slides from gap 1 to gap 0.1
T_ROLL1 = 5.45                                     # the HUD (and the marker's label, mid-roll) move on to gap 0.1
G01 = (5.7, 6.15)                                  # gap 0.1: its 33 hops are drawn (and counted)
SLIDE2 = (6.5, 6.7)                                # ... then the test point slides to gap 0.01
T_ROLL2 = 6.6                                      # the HUD moves on to gap 0.01 (33 has held since 6.37)
G001 = (6.85, 7.4)                                 # gap 0.01: 315 hops
LENS_IN = (5.45, 5.72)                             # as the HUD moves on to gap 0.1
LENS_ZOOM = (7.75, 9.25)                           # the lens's z-window narrows from LENS_H0 to the sim's window
PULL = (9.3, 10.5)                                 # back to the full view; the lens settles over the heart's body
DEC = [(3, 9.45, 9.95), (4, 9.95, 10.4), (5, 10.4, 10.85), (6, 10.85, 11.3), (7, 11.3, 11.75), (8, 11.75, 12.2),
       (9, 13.6, 14.6)]                            # (k, the orbit starts, it escapes and the HUD rolls)
T9_RESET = 13.35                                   # 10^-8 has held since 12.42; the HUD and the lens move on to 10^-9
T9_CLEAR = 0.2                                     # ... and the old cross fades out first, so 10^-9 starts empty
LENS_OUT = (17.0, 17.45)
DENT_FLY = (17.15, 18.2)
PUSH = (DEC[-1][2], DENT_FLY[0])                   # a gentle push into the neck while the payoff holds
S_PUSH = 445.0
DENT_A = DENT_FLY[0] + 0.3                         # the dent's marker and its strip fade in
DENT_DEC = [(2, 17.6), (6, 18.04), (10, 18.48), (14, 18.92), (18, 19.36)]
STRIP_T = (DENT_A, 21.6)                           # gone before the tan panel comes
DENT_BACK = (22.0, 23.2)
TAN_T = (21.95, 24.2)                              # gone before the history comes
HIST_T = (24.45, 26.7)                             # with its headline; gone before the chip comes
CHIP_T = (26.95, 28.45)
HUD_CHIP = 26.85                                   # the HUD rolls to the neck at gap 10^-8 (the chip's case)
END_LENS = (28.75, 29.3)                           # once the chip has faded out (no stacked crossfade)
HUD_END = 28.62                                    # ... and back to 10^-9: the end state
# the lens: a z-plane window centred on z = -1/2
LENS_A = (728, 1125, 205.0)                        # in the neck close-up, over the heart's body
LENS_B = (713, 1110, 175.0)                        # in the full view, over the heart's body (the silhouette stays
LENS_E = LENS_B                                    # whole), with a leader from the neck
LENS_H0 = 0.36                                     # half-width of its window for the live orbits (gaps 0.1, 0.01)
HUD_CELLS1 = {**{str(c): 46 for c in range(10)}, ",": 19, ".": 19}
HUD_CELLS2 = {**{str(c): 37 for c in range(10)}, ",": 15, ".": 15}
SUP = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def sup(n):
    return str(int(n)).translate(SUP)


def gap_label(k):
    return {0: "1", 1: "0.1", 2: "0.01"}.get(k, "10" + sup(-k))


def fmt(n):
    return f"{int(n):,}"


def lin(h):
    return np.array(srgb_to_linear(rgb(h)), np.float32)


def mix(a, b, u):
    return a + (b - a) * u


# the palette of the escape-time picture (linear light), indexed by t in 0..1
PAL_T = np.array([0.0, 0.16, 0.36, 0.55, 0.74, 0.88, 1.0], np.float32)
PAL_C = np.stack([lin("#04050B"), lin("#0A1640"), lin("#1046A6"), lin("#2EE6FF"), lin("#B04DFF"), lin("#FF3D7F"),
                  lin("#FFD8EA")])
NAVY = lin("#141D4C")
RIM = lin("#FF6FA8")
# the lens palette (linear): orbit log-density -> deep blue, cyan, white
LP_T = np.array([0.0, 0.12, 0.42, 0.75, 1.0], np.float32)
LP_C = np.stack([lin("#000000"), lin("#0A3AA0"), lin("#22C8FF"), lin("#C8F8FF"), lin("#FFFFFF")])


def ramp(t, T, C):
    return np.stack([np.interp(t, T, C[:, i]).astype(np.float32) for i in range(3)], -1)


def view_anchor(ar, ai, x, y, s):
    """The view that puts c-plane point (ar, ai) at screen (x, y) with scale s."""
    return ar - (x - SX) / s, ai + (y - SY) / s, s


def anchor_on(view, ar, ai):
    cx, cy, s = view
    return SX + (ar - cx) * s, SY - (ai - cy) * s


def zoom_between(te, t0, t1, va, vb, ar, ai):
    """Zoom/pan from view va to vb about the c-plane point (ar, ai): its screen position and log(scale) ease."""
    u = smooth((te - t0) / (t1 - t0))
    xa, ya = anchor_on(va, ar, ai)
    xb, yb = anchor_on(vb, ar, ai)
    s = math.exp(mix(math.log(va[2]), math.log(vb[2]), u))
    return view_anchor(ar, ai, mix(xa, xb, u), mix(ya, yb, u), s)


def camera(te):
    neck1 = view_anchor(-0.75, 0.0, *NECK_XY, S_NECK1)
    neck2 = view_anchor(-0.75, 0.0, *NECK_XY, S_NECK2)
    neck3 = view_anchor(-0.75, 0.0, *NECK_XY, S_NECK3)
    dent1 = view_anchor(0.25, 0.0, *DENT_XY, S_DENT1)
    dent2 = view_anchor(0.25, 0.0, *DENT_XY, S_DENT2)
    push = view_anchor(-0.75, 0.0, *anchor_on(V_FULL, -0.75, 0.0), S_PUSH)   # the neck stays put on screen
    if te >= DENT_BACK[1] or te < ZOUT[0]:
        return V_FULL
    if te < ZOUT[1]:
        return zoom_between(te, *ZOUT, V_FULL, V_OVER, -0.75, 0.0)
    if te < ZIN1[0]:
        return V_OVER
    if te < ZIN1[1]:
        return zoom_between(te, *ZIN1, V_OVER, neck1, -0.75, 0.0)
    if te < ZIN2[1]:
        return zoom_between(te, *ZIN2, neck1, neck2, -0.75, 0.0)
    if te < PULL[0]:
        return zoom_between(te, *DRIFT, neck2, neck3, -0.75, 0.0)
    if te < PULL[1]:
        return zoom_between(te, *PULL, neck3, V_FULL, -0.75, 0.0)
    if te < PUSH[0]:
        return V_FULL
    if te < PUSH[1]:
        return zoom_between(te, *PUSH, V_FULL, push, -0.75, 0.0)
    if te < DENT_FLY[1]:
        return zoom_between(te, *DENT_FLY, push, dent1, 0.25, 0.0)
    if te < DENT_BACK[0]:
        return zoom_between(te, DENT_FLY[1], DENT_BACK[0], dent1, dent2, 0.25, 0.0)
    return zoom_between(te, *DENT_BACK, dent2, V_FULL, 0.25, 0.0)


def hops_shown(te, win, n):
    """How many hops of an n-hop orbit are drawn at te (its drawing window is win): an exact integer."""
    if te < win[0]:
        return 0
    if te >= win[1]:
        return n
    return min(n, int(math.floor((te - win[0]) / (win[1] - win[0]) * n + 1e-9)))


def gap_now(te):
    """log10 of the gap of the test point drawn in the close-up at te (the marker's animation only)."""
    if te < SLIDE1[0]:
        return 0.0
    if te < SLIDE2[0]:
        return -smooth((te - SLIDE1[0]) / (SLIDE1[1] - SLIDE1[0]))
    return -1.0 - smooth((te - SLIDE2[0]) / (SLIDE2[1] - SLIDE2[0]))


class Scene:
    def __init__(self, data_path):
        work = os.path.dirname(os.path.abspath(data_path))
        with open(data_path.replace(".npz", ".json")) as fh:
            self.meta = m = json.load(fh)
        d = np.load(data_path)
        self.neck = {r["k"]: r for r in m["neck"]}
        self.dent = {r["k"]: r for r in m["dent"]}
        # every list shown on screen, against the sim (which asserted them against the 240-bit runs and OEIS)
        assert [self.neck[k]["n"] for k in range(10)] == [3, 33, 315, 3143, 31417, 314160, 3141593, 31415927,
                                                          314159266, 3141592655]
        assert [self.dent[k]["n"] for k in (2, 6, 10, 14, 18)] == [30, 3140, 314157, 31415925, 3141592652]
        assert all(r["exact_n"] == r["n"] for r in m["neck"] + m["dent"])
        assert m["float64"]["neck_n"] == 7853981629 and m["float64"]["neck_right"] == 314159266
        assert [times_str(self.neck[k]["n"], k) for k in range(10)] == [
            "3", "3.3", "3.15", "3.143", "3.1417", "3.14160", "3.141593", "3.1415927", "3.14159266", "3.141592655"]
        assert [times_str(self.dent[k]["n"], k // 2) for k in (2, 6, 10, 14, 18)] == [
            "3.0", "3.140", "3.14157", "3.1415925", "3.141592652"]
        for k in range(10):
            assert self.neck[k]["times_gap"] == times_str(self.neck[k]["n"], k)
        for k in (2, 6, 10, 14, 18):
            assert self.dent[k]["times_sqrt_gap"] == times_str(self.dent[k]["n"], k // 2)
        assert self.neck[9]["pi_decimals"] == 8 and self.dent[18]["pi_decimals"] == 8
        self.orbits = {k: d[f"neck_orbit_{k}"] for k in range(3)}
        for k in range(3):
            assert self.orbits[k].shape[1] == self.neck[k]["n"] + 1
        self.zw = m["window"]
        assert self.zw["centre"] == -0.5 and self.zw["hist_k"] == [3, 4, 5, 6, 7, 8, 9]
        # the lens pictures: log of the visit counts, sum-pooled to 512 px, on one fixed scale (the 10^-9 orbit's
        # brightest pixel), so the cross brightens decade by decade
        pooled = {k: self.pool(d[f"neck_hist_{k}"]) for k in self.zw["hist_k"]}
        self.ref = math.log1p(float(pooled[9].max()))
        self.lens_img = {k: self.tone(p) for k, p in pooled.items()}
        self.snaps = [self.tone(self.pool(s)) for s in d["neck_hist_snaps"]]
        self.snap_steps = [int(x) for x in d["neck_hist_snap_steps"]]
        assert self.snap_steps == self.zw["snap_steps"] and self.snap_steps[-1] == self.neck[9]["n"]
        assert self.zw["half"] == 0.14 and self.zw["n"] == 1024 and len(self.snap_steps) == 18
        assert np.array_equal(d["neck_hist_snaps"][-1], d["neck_hist_9"])
        # the first frame whose lens is dominated by the last snapshot: the 10^-9 count lands there (see snap_count)
        _, t0, t1 = DEC[-1]
        ns = len(self.snap_steps)
        self.t_land9 = math.ceil((t0 + (ns - 0.5) / ns * (t1 - t0)) * FPS - 1e-9) / FPS
        # the dent strip and the tan picture
        self.strip = {k: d[f"dent_strip_{k}"] for k in (2, 6, 10, 14, 18)}
        self.dent_orbit2 = d["dent_orbit_2"]
        assert len(self.dent_orbit2) == self.dent[2]["n"] + 1
        self.tan = {k: (d[f"tan_x_{k}"], d[f"tan_y_{k}"]) for k in (2, 4, 6, 8)}
        # "within 0.001 of 1/2", a second way: the strip's bins are 0.001 wide, and the two bins either side of 1/2
        # hold exactly the points the sim counted as near 1/2
        st = m["strip"]
        self.strip_w = (st["hi"] - st["lo"]) / st["bins"]
        assert abs(self.strip_w - 0.001) < 1e-12
        i0 = round((0.5 - self.strip_w - st["lo"]) / self.strip_w)
        for k in (2, 6, 10, 14, 18):
            assert int(self.strip[k][i0] + self.strip[k][i0 + 1]) == self.dent[k]["near_half"]
            assert int(self.strip[k].sum()) == self.dent[k]["n"] - 1          # z_1..z_N; the escaped z_N is past 2.1
        assert self.dent[18]["n"] - self.dent[18]["near_half"] == 1999
        # the tan picture uses the dent orbits for gaps 10^-2..10^-8; each spans steps x sqrt(gap) in rescaled time
        for k in (2, 4, 6, 8):
            assert m["tan"][str(k)]["n"] == self.dent[k]["n"]
        assert [m["tan"][str(k)]["span"] for k in (2, 4, 6, 8)] == [3.0, 3.12, 3.14, 3.1414]
        # the rule, the gaps and the arithmetic named on screen
        assert m["convention"] == "z0 = 0; N = the first n with |z_n| > 2"
        assert [Fraction(self.neck[k]["gap"]) for k in range(10)] == [Fraction(1, 10 ** k) for k in range(10)]
        assert [Fraction(self.dent[k]["gap"]) for k in (2, 6, 10, 14, 18)] == [Fraction(1, 10 ** k)
                                                                             for k in (2, 6, 10, 14, 18)]
        fl = m["float64"]                                            # the chip (on screen) and the kit's float facts
        assert (fl["neck_k"], fl["neck_n"], fl["neck_right"]) == (8, 7853981629, 314159266)
        assert (fl["dent_k"], fl["dent_n"], fl["dent_right"]) == (12, 3141625, 3141591)
        assert self.dent[12]["n"] == m["float64"]["dent_right"] and self.neck[8]["n"] == m["float64"]["neck_right"]
        assert mandelsim.P == 240                                    # the independent check's fixed point
        assert 2 * (np.finfo(np.float64).nmant + 1) == 106           # double-double: two 53-bit significands
        assert np.dtype(np.float64).itemsize * 8 == 64
        # escape-time keyframes
        self.keys = []
        for kd in m["keys"]:
            nu, de = np.load(os.path.join(work, kd["file"]))
            inside = nu < 0
            L = np.log(np.maximum(nu, 1.0)).astype(np.float32)
            L[inside] = math.log(kd["maxit"])
            D = np.log(np.maximum(de, 1e-30)).astype(np.float32)
            D[inside] = -69.0
            M = inside.astype(np.float32)
            levels = [(L, D, M)]
            for _ in range(2):
                a, b, c = levels[-1]
                h = a.shape[0] // 2
                levels.append(tuple(cv2.resize(x, (h, h), interpolation=cv2.INTER_AREA) for x in (a, b, c)))
            self.keys.append(dict(cx=kd["cx"], cy=kd["cy"], half=kd["half"], n=nu.shape[0], levels=levels))
        self.keys.sort(key=lambda q: -q["half"])
        self.bg = self._background()
        yy = np.arange(H, dtype=np.float32)
        top = smooth_arr((yy - PY0) / 95.0)
        bot = 1 - smooth_arr((yy - (PY1 - 95)) / 95.0)
        self.pic_alpha = (top * bot)[PY0:PY1, None, None].astype(np.float32)
        self.top_mask = smooth_arr((yy - 618.0) / 60.0)[:, None, None].astype(np.float32)
        self.hud_keys = self._hud_keys()
        self.cues = self._cues()

    @staticmethod
    def pool(h):
        """Visit counts 1024^2 -> 512^2 (sums), softened a little."""
        p = cv2.resize(h.astype(np.float32), (512, 512), interpolation=cv2.INTER_AREA) * 4.0
        return cv2.GaussianBlur(p, (0, 0), 0.7)

    def tone(self, p):
        return ((np.log1p(p) / self.ref).clip(0, 1) ** 0.5).astype(np.float32)

    # ------------------------------------------------------------ text

    def _cues(self):
        n8, n9, d18 = self.neck[8], self.neck[9], self.dent[18]
        steps8 = amber_segments(fmt(n8["n"]), n8["pi_digits_steps"], WHITE)
        steps9 = amber_segments(fmt(n9["n"]), n9["pi_digits_steps"], WHITE)
        steps18 = amber_segments(fmt(d18["n"]), d18["pi_digits_steps"], WHITE)
        hook = [("π hides in the Mandelbrot set.", "black", 62, WHITE, 300, 1),
                ([("Count the steps: ", WHITE, False)] + steps9, "dbold", 50, WHITE, 390, 1)]
        cues = [
            (0.0, 2.35, hook, 0, 6, "none"),
            (2.6, 5.1, [("Pick a point c. Start at 0.", "black", 60, WHITE, 312, 1),
                        ("Square it, add c. Repeat.", "black", 60, CYAN, 400, 1)], 8, 6, "pop"),
            (5.2, 7.55, [("Now aim just above the neck.", "black", 60, WHITE, 312, 1),
                         (f"Gap {gap_label(1)}, then {gap_label(2)}.", "dbold", 54, CYAN, 400, 1)], 8, 6, "pop"),
            (7.65, 9.95, [(f"{self.neck[1]['n']} steps, then {self.neck[2]['n']}.", "black", 68, WHITE, 312, 1),
                          (f"Steps × gap: {self.neck[1]['times_gap']}, then {self.neck[2]['times_gap']}.", "dbold", 50,
                           CYAN, 400, 1)], 8, 6, "pop"),
            (10.05, 12.35, [("Shrink the gap 10× each time.", "black", 60, WHITE, 312, 1),
                            ([("Gold", AMBER, True), (" digits match π.", WHITE, False)], "dbold", 54, WHITE, 400, 1)],
             8, 6, "pop"),
            (12.45, 14.75, [([(f"Gap {gap_label(8)}: ", WHITE, False)] + steps8 + [(" steps.", WHITE, False)], "black",
                             60, WHITE, 312, 1),
                            (f"Gap {gap_label(9)}: count from 0 again.", "dbold", 52, CYAN, 400, 1)], 8, 6, "pop"),
            (14.85, 17.15, [(steps9 + [(" steps.", WHITE, False)], "black", 70, WHITE, 312, 1),
                            (f"Steps × gap: π to {n9['pi_decimals']} decimals.", "dbold", 50, WHITE, 400, 1)],
             6, 6, "chaos"),
            (17.25, 19.55, [("Now the dent on the other side.", "black", 58, WHITE, 312, 1),
                            ("Here it's steps × √gap.", "dbold", 54, CYAN, 400, 1)], 8, 6, "pop"),
            (19.65, 21.95, [(steps18 + [(" steps.", WHITE, False)], "black", 70, WHITE, 312, 1),
                            (f"π again, to {d18['pi_decimals']} decimals.", "dbold", 52, WHITE, 400, 1)], 8, 6, "pop"),
            (22.05, 24.35, [("Rescaled, orbits trace tan.", "black", 60, WHITE, 312, 1),
                            ("One branch of tan is π wide.", "dbold", 52, AMBER, 400, 1)], 8, 6, "pop"),
            (24.45, 26.75, [("Spotted by Dave Boll in 1991.", "black", 60, WHITE, 312, 1),
                            ("A proof for the neck was posted in 2025.", "dbold", 46, CYAN, 400, 1)], 8, 6, "pop"),
            (26.85, 29.35, [("Ordinary floats get this wrong.", "black", 60, WHITE, 312, 1),
                            ("Here: 106-bit math, checked at 240 bits.", "dbold", 46, CYAN, 400, 1)], 8, 6, "pop"),
            (29.45, DUR + 0.2, hook, 12, 0, "fade"),
        ]
        # every two-line cue is on screen for at least 2.3 s (the hook: 2.35 s at the start, and it is still up at
        # the loop point), with gaps of about 0.1 s or more between cues
        for (a, b, *_), (c, *_r) in zip(cues[:-1], cues[1:]):
            assert b - a >= 2.3 - 1e-9 and c - b >= 0.09, (a, b, c)
        # no cue states a count before the HUD has landed on it (and finished rolling)
        starts = [c[0] for c in cues]
        assert self.t_land[2] + ROLL <= starts[3] + 1e-9                    # '33 steps, then 315.'
        assert DEC[5][0] == 8 and DEC[5][2] + ROLL <= starts[5] + 1e-9     # 'Gap 10^-8: 314,159,266 steps.'
        assert self.t_land9 + ROLL <= starts[6] + 1e-9                    # '3,141,592,655 steps.'
        assert DENT_DEC[-1][0] == 18 and DENT_DEC[-1][1] + ROLL <= starts[8] + 1e-9   # '3,141,592,652 steps.'
        assert T9_RESET - (DEC[5][2] + ROLL) >= 0.8                       # 10^-8 holds, settled, for 0.8 s or more
        return cues

    def _background(self):
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        r = np.sqrt((xx - 540) ** 2 + (yy - 1080) ** 2)
        c0, c1 = lin("#101528"), lin("#05060C")
        u = np.clip(r / 1100, 0, 1)[..., None]
        return (c0 * (1 - u) + c1 * u).astype(np.float32)

    # ------------------------------------------------------------ state

    def state(self, t):
        """(te, a): the effective time (the first 2.9 s continue the end state) and the end state's fade-out."""
        if t < WIPE[1]:
            a = 1.0 if t < WIPE[0] else 1 - smooth((t - WIPE[0]) / (WIPE[1] - WIPE[0] - 0.05))
            return t + DUR, a
        return t, 1.0

    # ------------------------------------------------------------ frame

    def frame(self, f):
        f %= N_FRAMES
        t = f / FPS
        te, a = self.state(t)
        view = camera(te)
        lin_img = self.bg.copy()
        pic = self.picture(view, te)
        reg = lin_img[PY0:PY1]
        reg += (pic - reg) * self.pic_alpha
        g_surf, g = layer()
        h_surf, hud = layer()
        o_surf, ov = layer()
        extra = np.zeros((H, W, 3), np.float32)
        extra[PY0:PY1] += np.maximum(pic - 0.12, 0) * 0.35 * self.pic_alpha     # the bright rim feeds the glow
        self._rule(g, hud, te, view)
        self._neck_marks(g, hud, te, view)
        lens = self._lens(hud, te, a, view)
        self._dent(g, ov, hud, te, view)
        self._tan(ov, hud, te)
        self._history(g, hud, te, view)
        self._chip(hud, te)
        g_rgb, g_a = surf_rgba(g_surf)
        emis = srgb_to_linear(g_rgb / np.maximum(g_a, 1e-4)[..., None]).astype(np.float32) * g_a[..., None]
        emis += extra
        small = cv2.resize(emis, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
        glow = cv2.resize(0.45 * cv2.GaussianBlur(small, (0, 0), 2.5) + 0.3 * cv2.GaussianBlur(small, (0, 0), 8),
                          (W, H), interpolation=cv2.INTER_LINEAR)
        e = (1 - np.exp(-1.4 * (emis + glow))) * self.top_mask    # nothing glows into the headline and HUD area
        img = linear_to_srgb(1 - (1 - lin_img) * (1 - e)).astype(np.float32)
        if lens is not None:
            ys, xs, al, content = lens
            img[ys, xs] += (content - img[ys, xs]) * al
        orgb, oa = surf_rgba(o_surf)
        if oa.max() > 0:                                         # opaque panels, then their content's own glow
            over(img, orgb, oa)
            em = orgb * oa[..., None]
            sm = cv2.resize(em, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
            gl = cv2.resize(0.5 * cv2.GaussianBlur(sm, (0, 0), 2.0) + 0.3 * cv2.GaussianBlur(sm, (0, 0), 6.0),
                            (W, H), interpolation=cv2.INTER_LINEAR)
            img[:] = 1 - (1 - img) * (1 - np.clip(gl * self.top_mask, 0, 1))
        self._hud(hud, te)
        trgb, ta = surf_rgba(h_surf)
        sm = cv2.resize(ta, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
        sh = cv2.resize(cv2.GaussianBlur(sm, (0, 0), 5), (W, H), interpolation=cv2.INTER_LINEAR)
        img *= (1 - np.clip(0.75 * sh, 0, 0.75))[..., None]      # a soft dark backing behind every label
        over(img, trgb, ta)
        self._headlines(img, f, t)
        return dither(img, f)

    # ------------------------------------------------------------ the escape-time picture

    def picture(self, view, te):
        """Linear RGB of the set for rows PY0..PY1 at the given view: keyframes composited coarse to fine."""
        cx, cy, s = view
        hh = PY1 - PY0

        def rect(kd):
            half = kd["half"]
            return (SX + (kd["cx"] - half - cx) * s, SX + (kd["cx"] + half - cx) * s,
                    SY - (kd["cy"] + half - cy) * s, SY - (kd["cy"] - half - cy) * s)
        # the base: the finest keyframe that covers the whole picture (else the widest, edges replicated)
        base = 0
        for i, kd in enumerate(self.keys):
            x0, x1, y0, y1 = rect(kd)
            if x0 <= 0 and x1 >= W and y0 <= PY0 and y1 >= PY1:
                base = i
        Lc = Dc = Mc = None
        for i, kd in enumerate(self.keys[base:], base):
            half, n = kd["half"], kd["n"]
            a = n / (2 * half * s)                               # keyframe pixels per screen pixel
            x0, x1, y0, y1 = rect(kd)
            if i > base and (x1 < 0 or x0 > W or y1 < PY0 or y0 > PY1 or a < 0.55):
                continue                                         # off screen, or far too coarse here
            lev = 0
            while a > 1.7 and lev < 2:
                a /= 2
                lev += 1
            L, D, M = kd["levels"][lev]
            nl = L.shape[0]
            bu = (cx - SX / s - (kd["cx"] - half)) * nl / (2 * half) - 0.5
            bv = ((kd["cy"] + half) - cy - (SY - PY0) / s) * nl / (2 * half) - 0.5
            Mx = np.array([[a, 0, bu], [0, a, bv]], np.float64)
            flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
            wl = cv2.warpAffine(L, Mx, (W, hh), flags=flags, borderMode=cv2.BORDER_REPLICATE)
            wd = cv2.warpAffine(D, Mx, (W, hh), flags=flags, borderMode=cv2.BORDER_REPLICATE)
            wm = cv2.warpAffine(M, Mx, (W, hh), flags=flags, borderMode=cv2.BORDER_REPLICATE)
            if Lc is None:
                Lc, Dc, Mc = wl, wd, wm
                continue
            cov = cv2.warpAffine(np.ones((nl, nl), np.float32), Mx, (W, hh), flags=flags,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            cov = np.clip((cov - 0.02) * 1.1, 0, 1)
            Lc += (wl - Lc) * cov
            Dc += (wd - Dc) * cov
            Mc += (wm - Mc) * cov
        return self.colourize(Lc, Dc, Mc, s, te)

    def colourize(self, L, D, M, s, te):
        z = s / S_FULL
        lo = math.log(1.4) + 0.5 * math.log(z)
        hi = math.log(170.0) + 0.85 * math.log(z)
        tt = np.clip((L - lo) / (hi - lo), 0, 1)
        phase = 2.0 * te / DUR                                   # two palette cycles per loop
        band = 1.0 - 0.34 * (0.5 + 0.5 * np.cos(2 * np.pi * (2.2 * L - phase)))
        col = ramp(tt, PAL_T, PAL_C) * band[..., None]
        edge = np.exp(-np.exp(D + math.log(s)) / 0.75)          # distance estimate under ~a pixel: the rim
        col += edge[..., None] * RIM * 0.85
        return col * (1 - M[..., None]) + NAVY * M[..., None]

    # ------------------------------------------------------------ the rule (overview)

    def _rule(self, g, hud, te, view):
        if not (ZOUT[0] <= te < ZIN1[1]):
            return
        soft_top(hud, lambda: self._rule_draw(g, hud, te, view))   # nothing crosses into the HUD as the camera zooms

    def _rule_draw(self, g, hud, te, view):
        a = smooth((te - (ZOUT[0] + 0.15)) / 0.4) * (1 - smooth((te - ZIN1[0]) / 0.45))
        if a <= 0:
            return
        cx, cy, s = view

        def P(re, im):
            return SX + (re - cx) * s, SY - (im - cy) * s
        # the escape circle |z| = 2 (z-plane, drawn at the same scale over the c-plane picture)
        ox, oy = P(0.0, 0.0)
        hud.set_source_rgba(1, 1, 1, 0.4 * a)
        hud.set_line_width(2)
        hud.set_dash([9, 9])
        hud.new_sub_path()
        hud.arc(ox, oy, 2 * s, 0, 2 * math.pi)
        hud.stroke()
        hud.set_dash([])
        ang = math.radians(62)
        ul = a * smooth((te - (ZOUT[1] - 0.2)) / 0.35)          # once the zoom-out has settled
        pill_label(hud, "OUTSIDE |z| = 2: ESCAPED", ox + 2 * s * math.cos(ang) + 30, oy + 2 * s * math.sin(ang) + 44,
                   23, WHITE, 0.85 * ul, align="right")
        u = a * smooth((te - RULE_LAB[0]) / 0.35) * (1 - smooth((te - RULE_LAB[1]) / 0.3))
        if u > 0:
            bx, by = P(-0.2, -0.3)
            pill_label(hud, "NEVER", bx, by, 24, WHITE, 0.95 * u, align="center", track=0.1)
            pill_label(hud, "ESCAPES", bx, by + 34, 24, WHITE, 0.95 * u, align="center", track=0.1)
            px, py = P(-1.62, -1.0)
            pill_label(hud, "COLOUR = STEPS", px, py, 24, CYAN, 0.95 * u, track=0.1)
            pill_label(hud, "TO ESCAPE", px, py + 34, 24, CYAN, 0.95 * u, track=0.1)
        orb = self.orbits[0]
        ud = smooth((te - T_DROP) / 0.3)
        if ud <= 0:
            return
        c_re, c_im = float(orb[0, 1]), float(orb[1, 1])
        x_c, y_c = P(c_re, c_im)
        y_c -= 60 * (1 - ease_out_cubic((te - T_DROP) / 0.3))
        nx, ny = P(-0.75, 0.0)
        if te < ZIN1[0]:                                         # then the neck marks carry c and its gap on
            self._gap_line(hud, nx, ny, x_c, y_c, "GAP 1", ud)
        pts = [P(float(orb[0, i]), float(orb[1, i])) for i in range(orb.shape[1])]
        nh = sum(1 for th in HOP_T if te >= th)                  # the hops: 0 -> z1 = c -> z2 -> z3 (escaped)
        for i in range(nh):
            uh = smooth((te - HOP_T[i]) / 0.25)
            (xa, ya), (xb, yb) = pts[i], pts[i + 1]
            g.set_source_rgba(*rgb(CYAN), 0.95 * a)
            g.set_line_width(3.0)
            g.move_to(xa, ya)
            g.line_to(xa + (xb - xa) * uh, ya + (yb - ya) * uh)
            g.stroke()
        for i in range(2, nh + 1):
            if te < HOP_T[i - 1] + 0.2:
                continue
            x, y = pts[i]
            col = MAGENTA if i == 3 else CYAN
            g.set_source_rgba(*rgb(col), a)
            g.new_sub_path()
            g.arc(x, y, 8, 0, 2 * math.pi)
            g.fill()
            font(hud, "black", 30)
            hud.set_source_rgba(*rgb(col), a)
            dx, dy = {2: (-50, 12), 3: (16, 10)}[i]
            hud.move_to(x + dx, y + dy)
            hud.show_text("z" + "₂₃"[i - 2])
        x0, y0 = pts[0]                                          # z0 = 0 and the test point c on top
        g.set_source_rgba(1, 1, 1, a * ud)
        g.new_sub_path()
        g.arc(x0, y0, 7, 0, 2 * math.pi)
        g.fill()
        font(hud, "black", 30)
        hud.set_source_rgba(1, 1, 1, a * ud)
        hud.move_to(x0 + 14, y0 - 12)
        hud.show_text("0")
        if te < ZIN1[0]:
            self._test_point(g, hud, x_c, y_c, ud)

    def _gap_line(self, hud, nx, ny, px, py, lab, a):
        """The gap: a dashed amber line from the neck straight up to the test point, labelled on its left."""
        hud.set_source_rgba(*rgb(AMBER), 0.9 * a)
        hud.set_line_width(2.5)
        hud.set_dash([6, 6])
        hud.move_to(nx, ny - 14)
        hud.line_to(px, py + 10)
        hud.stroke()
        hud.set_dash([])
        pill_label(hud, lab, nx - 22, (py + ny) / 2 + 8, 23, AMBER, 0.95 * a, align="right")

    def _test_point(self, g, hud, x, y, a):
        g.set_source_rgba(1, 1, 1, a)
        g.new_sub_path()
        g.arc(x, y, 9, 0, 2 * math.pi)
        g.fill()
        font(hud, "black", 30)
        hud.set_source_rgba(1, 1, 1, a)
        hud.move_to(x + 16, y - 14)
        hud.show_text("c")

    # ------------------------------------------------------------ the neck: the test point and its gap

    def _neck_marks(self, g, hud, te, view):
        if not (ZIN1[0] <= te < PULL[1]):
            return
        soft_top(hud, lambda: self._neck_marks_draw(g, hud, te, view))

    def _neck_marks_draw(self, g, hud, te, view):
        a = 1 - smooth((te - PULL[0]) / 0.5)
        a_ring = smooth((te - (ZIN1[0] + 0.3)) / 0.3) * a        # once the rule's hops have mostly gone
        if a <= 0:
            return
        cx, cy, s = view
        gap = 10 ** gap_now(te)
        nx, ny = SX + (-0.75 - cx) * s, SY - (0.0 - cy) * s
        px, py = nx, max(SY - (gap - cy) * s, 720.0)
        hud.set_source_rgba(1, 1, 1, 0.9 * a_ring)
        hud.set_line_width(2.5)
        hud.new_sub_path()
        hud.arc(nx, ny, 13, 0, 2 * math.pi)
        hud.stroke()
        pill_label(hud, "THE NECK", nx, ny + 52, 24, WHITE, 0.95 * a_ring, align="center", track=0.1)
        if te < T_ROLL1 + ROLL / 2:                              # the label changes with the HUD, mid-roll, once
            lab = "GAP 1"                                        # the test point has (nearly) arrived
        else:
            lab = f"GAP {gap_label(1 if te < T_ROLL2 + ROLL / 2 else 2)}"
        self._gap_line(hud, nx, ny, px, py, lab, a)
        self._test_point(g, hud, px, py, a)
        la = smooth((te - LENS_IN[0]) / 0.35) * a
        if la > 0:                                               # a leader from c to the lens
            lx, ly, lr = self.lens_geom(te)
            ang = math.atan2(py - ly, px - lx)
            hud.set_source_rgba(*rgb(CYAN), 0.6 * la)
            hud.set_line_width(2)
            hud.move_to(lx + lr * math.cos(ang), ly + lr * math.sin(ang))
            hud.line_to(px - 12 * math.cos(ang), py - 12 * math.sin(ang))
            hud.stroke()

    # ------------------------------------------------------------ the lens: the orbit in the z-plane

    def lens_geom(self, te):
        if te >= END_LENS[0]:
            return LENS_E
        if te < PULL[0]:
            return LENS_A
        if te < PULL[1]:
            u = smooth((te - PULL[0]) / (PULL[1] - PULL[0]))
            return tuple(mix(p, q, u) for p, q in zip(LENS_A, LENS_B))
        if te >= PUSH[0]:                                        # it grows a little with the push into the neck
            x, y, r = LENS_B
            return x, y, r * (1 + 0.07 * smooth((te - PUSH[0]) / (PUSH[1] - PUSH[0])))
        return LENS_B

    def lens_half(self, te):
        """Half-width of the lens's z-window."""
        u = smooth((te - LENS_ZOOM[0]) / (LENS_ZOOM[1] - LENS_ZOOM[0]))
        return math.exp(mix(math.log(LENS_H0), math.log(self.zw["half"]), u))

    def lens_alpha(self, te):
        if te >= END_LENS[0]:
            return smooth((te - END_LENS[0]) / (END_LENS[1] - END_LENS[0]))
        return smooth((te - LENS_IN[0]) / (LENS_IN[1] - LENS_IN[0])) * (1 - smooth((te - LENS_OUT[0]) /
                                                                                     (LENS_OUT[1] - LENS_OUT[0])))

    def lens_picture(self, te):
        """(log-density image 512^2 or None, alpha of the live orbits) for the lens at te."""
        if te >= END_LENS[0] or te >= DEC[-1][2]:
            return self.lens_img[9], 0.0
        if te < DEC[0][1]:
            return None, 1.0
        if te >= T9_RESET:                                       # the 10^-9 orbit builds up, stage by stage
            _, t0, t1 = DEC[-1]
            assert T9_RESET + T9_CLEAR <= t0
            old = self.lens_img[8] * (1 - smooth((te - T9_RESET) / T9_CLEAR))   # gone before the count starts
            if te < t0:
                return old, 0.0
            ns = len(self.snaps)
            j = (te - t0) / (t1 - t0) * ns
            j0 = int(math.floor(j))
            fr = smooth(j - j0)
            s0 = self.snaps[j0 - 1] if j0 >= 1 else 0.0
            new = s0 + (self.snaps[min(j0, ns - 1)] - s0) * fr
            return np.maximum(new, old), 0.0
        cur = max(i for i, (_, t0, _) in enumerate(DEC) if te >= t0)
        k, t0, t1 = DEC[cur]
        u = smooth((te - t0) / (t1 - t0))
        new = self.lens_img[k]
        if cur == 0:
            return new * u, 1 - u
        old = self.lens_img[DEC[cur - 1][0]]
        return old + (new - old) * u, 0.0

    def neck_leader_alpha(self, te):
        """The full view's ring on the neck and leader to the lens (the close-up has its own leader from c)."""
        if te >= END_LENS[0]:
            return 1.0
        return smooth((te - (PULL[0] + 0.6)) / 0.4)

    def _lens(self, hud, te, a_wipe, view):
        """The lens: an opaque disc showing the z-plane window (laid over the c-plane picture after its glow), with
        its rim and label on the HUD layer. Returns the overlay (rows, cols, alpha, sRGB content) or None."""
        la = self.lens_alpha(te)
        if te >= DUR:
            la *= a_wipe
        if la <= 0:
            return None
        lx, ly, lr = self.lens_geom(te)
        breathe = te >= END_LENS[0] or DEC[-1][2] - 0.4 <= te < LENS_OUT[0]
        if breathe:
            lr *= 1 + 0.015 * math.sin(2 * math.pi * te / 2.0)  # it breathes (2 s period)
        R = int(math.ceil(lr)) + 2
        x0, y0 = int(round(lx)) - R, int(round(ly)) - R
        n = 2 * R
        yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
        rr = np.sqrt((xx + x0 + 0.5 - lx) ** 2 + (yy + y0 + 0.5 - ly) ** 2)
        disc = np.clip(lr - rr + 0.5, 0, 1)
        emis = np.zeros((n, n, 3), np.float32)
        img, live_a = self.lens_picture(te)
        if img is not None:
            # the sim's window [-1/2 - h, -1/2 + h] x [-h, h] fills the lens's square
            side = int(round(2 * lr))
            v = cv2.resize(img, (side, side), interpolation=cv2.INTER_AREA if side < 512 else cv2.INTER_LINEAR)
            if breathe:
                v = v * (0.92 + 0.08 * math.sin(2 * math.pi * te / 2.0))
            bloom = 1.0
            if self.t_land9 <= te < LENS_OUT[1]:                 # the cross blooms as the 10^-9 count lands
                bloom += 0.6 * math.exp(-(te - self.t_land9) / 0.35)
            ox, oy = int(round(lx - side / 2)) - x0, int(round(ly - side / 2)) - y0
            emis[oy:oy + side, ox:ox + side] += ramp(np.clip(v, 0, 1), LP_T, LP_C) * (1.8 * bloom)
        if live_a > 0:
            surf, ctx = layer(n, n)
            self._live_orbits(ctx, te, lx - x0, ly - y0, lr, live_a)
            rgb_, a_ = surf_rgba(surf)
            emis += srgb_to_linear(rgb_ / np.maximum(a_, 1e-4)[..., None]).astype(np.float32) * a_[..., None]
        glow = 0.6 * cv2.GaussianBlur(emis, (0, 0), 3.0) + 0.45 * cv2.GaussianBlur(emis, (0, 0), 12.0)
        dark = lin("#03050D")
        e = 1 - np.exp(-1.4 * (emis + glow))
        content = linear_to_srgb(1 - (1 - dark) * (1 - e)).astype(np.float32)
        hud.set_source_rgba(*rgb(CYAN), 0.9 * la)
        hud.set_line_width(3)
        hud.new_sub_path()
        hud.arc(lx, ly, lr, 0, 2 * math.pi)
        hud.stroke()
        ul = la * self.neck_leader_alpha(te)
        if ul > 0:                                               # the point whose orbit this is: the neck, + gap
            nx, ny = anchor_on(view, -0.75, 0.0)
            ang = math.atan2(ny - ly, nx - lx)
            hud.set_source_rgba(1, 1, 1, 0.9 * ul)
            hud.set_line_width(2.5)
            hud.new_sub_path()
            hud.arc(nx, ny, 10, 0, 2 * math.pi)
            hud.stroke()
            hud.set_source_rgba(*rgb(CYAN), 0.8 * ul)
            hud.set_line_width(2.5)
            hud.move_to(lx + lr * math.cos(ang), ly + lr * math.sin(ang))
            hud.line_to(nx - 13 * math.cos(ang), ny - 13 * math.sin(ang))
            hud.stroke()
        font(hud, "bold", 26)
        lab = f"ITS ORBIT · GAP {gap_label(self.lens_k(te))}"
        w = tracked_width(hud, lab, 0.1 * 26)
        yl = ly + lr + 44
        hud.set_source_rgba(*rgb("#03050D"), 0.85 * la)
        rr_path(hud, lx - w / 2 - 16, yl - 30, w + 32, 42, 21)
        hud.fill()
        hud.set_source_rgba(*rgb(CYAN), la)
        show_tracked(hud, lab, lx - w / 2, yl, 0.1 * 26)
        return (slice(y0, y0 + n), slice(x0, x0 + n), (la * disc)[..., None], content)

    def lens_k(self, te):
        """Which gap the lens is showing (its label)."""
        if te >= END_LENS[0] or te >= T9_RESET:
            return 9
        if te < T_ROLL2 + ROLL / 2:                              # with the HUD and the marker, mid-roll
            return 1
        k = 2
        for kk, _, t1 in DEC[:-1]:                               # with the HUD: when the orbit's count rolls in
            if te >= t1:
                k = kk
        return k

    def snap_count(self, te):
        """The steps taken by the 10^-9 orbit in the snapshot that dominates the lens at te (0 before the first):
        the lens crossfades snapshot j-1 -> j over [j, j+1) in units of the build-up, so j-1 dominates the first half."""
        _, t0, t1 = DEC[-1]
        ns = len(self.snaps)
        j = (te - t0) / (t1 - t0) * ns
        st = min(ns - 1, int(math.floor(j + 0.5)) - 1)
        return 0 if st < 0 else self.snap_steps[st]

    def _live_orbits(self, g, te, lx, ly, lr, a):
        """The orbits for gap 0.1 and 0.01, hop by hop: the points z_1..z_m and the hops between them (drawn on the
        lens's own surface, centre lx, ly)."""
        sc = lr / self.lens_half(te)
        c0 = self.zw["centre"]
        g.save()
        g.new_sub_path()
        g.arc(lx, ly, lr - 1.5, 0, 2 * math.pi)
        g.clip()
        for k, win in ((1, G01), (2, G001)):
            n = self.neck[k]["n"]
            m = hops_shown(te, win, n)
            if m <= 0:
                continue
            fade = 1.0 if k == 2 else 1 - smooth((te - G001[0]) / 0.3)
            if fade <= 0:
                continue
            o = self.orbits[k]
            xs = lx + (o[0, 1:m + 1] - c0) * sc
            ys = ly - o[1, 1:m + 1] * sc
            g.set_line_width(1.6 if k == 1 else 1.1)
            g.set_source_rgba(*rgb(CYAN), (0.55 if k == 1 else 0.38) * a * fade)
            g.move_to(xs[0], ys[0])
            for x, y in zip(xs[1:], ys[1:]):
                g.line_to(x, y)
            g.stroke()
            r = 4.0 if k == 1 else 2.6
            g.set_source_rgba(1, 1, 1, 0.9 * a * fade)
            for x, y in zip(xs, ys):
                g.new_sub_path()
                g.arc(x, y, r, 0, 2 * math.pi)
            g.fill()
            if m < n:                                            # the newest point, bright
                g.set_source_rgba(*rgb(AMBER), a * fade)
                g.new_sub_path()
                g.arc(xs[-1], ys[-1], r + 3, 0, 2 * math.pi)
                g.fill()
        g.restore()

    # ------------------------------------------------------------ the dent

    def _dent(self, g, ov, hud, te, view):
        if not (DENT_FLY[0] <= te < STRIP_T[1] + 0.3):
            return
        cx, cy, s = view
        a = smooth((te - DENT_A) / 0.35) * (1 - smooth((te - STRIP_T[1]) / 0.3))
        assert STRIP_T[1] + 0.3 <= TAN_T[0] and STRIP_T[0] + 0.15 <= DENT_DEC[0][1]   # no stacked crossfades
        if a <= 0:
            return
        dx, dy = SX + (0.25 - cx) * s, SY - (0.0 - cy) * s
        hud.set_source_rgba(1, 1, 1, 0.9 * a)
        hud.set_line_width(2.5)
        hud.new_sub_path()
        hud.arc(dx, dy, 13, 0, 2 * math.pi)
        hud.stroke()
        pill_label(hud, "THE DENT", dx - 30, dy - 40, 24, WHITE, 0.95 * a, track=0.1)
        xc = dx + 0.01 * s                                       # the test point c = 1/4 + 0.01
        g.set_source_rgba(1, 1, 1, a)
        g.new_sub_path()
        g.arc(xc, dy, 6, 0, 2 * math.pi)
        g.fill()
        pill_label(hud, "c = ¼ + GAP", dx + 26, dy + 54, 24, AMBER, a)
        ua = smooth((te - STRIP_T[0]) / 0.35) * a
        if ua <= 0:
            return
        k = 2
        for kk, tk in DENT_DEC:
            if te >= tk + ROLL / 2:
                k = kk
        # the strip: where the orbit goes on the real line (z-plane): log of the visits per 0.001-wide bin, on one
        # scale (the 10^-18 orbit's busiest bin), so the spike at 1/2 grows decade by decade
        X0, X1, YS, HS = 100, 880, 1478, 150
        lo, hi = self.meta["strip"]["lo"], self.meta["strip"]["hi"]

        def X(z):
            return X0 + (z - lo) / (hi - lo) * (X1 - X0)
        ov.set_source_rgba(*rgb("#04060F"), 0.95 * ua)
        rr_path(ov, X0 - 30, YS - HS - 72, X1 - X0 + 60, HS + 150, 20)
        ov.fill()
        h = self.strip[k].astype(np.float64)
        ref = math.log1p(float(self.strip[18].max()))
        nb = int(X1 - X0) // 2                                   # one bar per 2 px: the bins it covers, summed
        edges = np.linspace(0, len(h), nb + 1).astype(int)
        sums = np.add.reduceat(h, edges[:-1])
        hv = np.log1p(sums) / ref
        cyan, white = np.array(rgb(CYAN)), np.array(rgb(WHITE))
        for i, v in enumerate(hv):
            if v <= 0:
                continue
            v = min(1.0, float(v))
            ov.set_source_rgba(*(cyan + (white - cyan) * v * v), ua)
            ov.rectangle(X0 + 2 * i, YS - HS * v, 2.0, HS * v)
            ov.fill()
        hud.set_source_rgba(1, 1, 1, 0.45 * ua)
        hud.set_line_width(2)
        hud.move_to(X0, YS)
        hud.line_to(X1, YS)
        hud.stroke()
        font(hud, "bold", 24)
        for z, lab in ((0.0, "0"), (0.5, "½"), (1.0, "1"), (2.0, "2")):
            hud.set_source_rgba(1, 1, 1, 0.75 * ua)
            hud.move_to(X(z), YS)
            hud.line_to(X(z), YS + 8)
            hud.stroke()
            hud.move_to(X(z) - hud.text_extents(lab).x_advance / 2, YS + 38)
            hud.show_text(lab)
        font(hud, "bold", 24)
        hud.set_source_rgba(*rgb(CYAN), 0.95 * ua)
        show_tracked(hud, f"ITS ORBIT ON THE REAL LINE · GAP {self.dent_gap_label(k)}", X0, YS - HS - 34,
                     0.08 * 24)
        if k == 2:                                               # gap 0.01: its points themselves (on the strip)
            g.set_source_rgba(1, 1, 1, 0.95 * ua)
            for z in self.dent_orbit2[1:]:
                if z <= hi:
                    g.new_sub_path()
                    g.arc(X(float(z)), YS, 4.5, 0, 2 * math.pi)
            g.fill()
        un = smooth((te - (DENT_DEC[-1][1] + ROLL + 0.1)) / 0.3) * ua
        if un > 0:
            r = self.dent[18]
            out = r["n"] - r["near_half"]
            assert out == 1999, out
            font(hud, "bold", 23)
            hud.set_source_rgba(1, 1, 1, 0.95 * un)
            show_tracked(hud, f"ALL BUT {fmt(out)} OF ITS", X(0.62), YS - 104, 0.08 * 23)
            show_tracked(hud, f"{fmt(r['n'])} STEPS LAND", X(0.62), YS - 74, 0.08 * 23)
            show_tracked(hud, f"WITHIN {self.strip_w:.3f} OF ½", X(0.62), YS - 44, 0.08 * 23)

    @staticmethod
    def dent_gap_label(k):
        return "0.01" if k == 2 else "10" + sup(-k)

    # ------------------------------------------------------------ why: the tan collapse

    def _tan(self, ov, hud, te):
        if not (TAN_T[0] <= te < TAN_T[1] + 0.3):
            return
        a = smooth((te - TAN_T[0]) / 0.4) * (1 - smooth((te - TAN_T[1]) / 0.3))
        if a <= 0:
            return
        X0, X1, Y0, Y1 = 70, 910, 680, 1520
        ov.set_source_rgba(*rgb("#04060F"), 0.96 * a)
        rr_path(ov, X0, Y0, X1 - X0, Y1 - Y0, 20)
        ov.fill()
        hud.set_source_rgba(1, 1, 1, 0.18 * a)
        hud.set_line_width(2)
        rr_path(hud, X0, Y0, X1 - X0, Y1 - Y0, 20)
        hud.stroke()
        OX, OY, SXp, SYp = 490, 1100, 215.0, 48.0

        def P(x, y):
            return OX + x * SXp, OY - y * SYp
        font(hud, "bold", 26)
        hud.set_source_rgba(1, 1, 1, 0.88 * a)
        show_tracked(hud, "WHY · THE DENT'S ORBITS, RESCALED", X0 + 26, Y0 + 48, 0.08 * 26)
        hud.set_source_rgba(1, 1, 1, 0.28 * a)
        hud.move_to(P(-1.85, 0)[0], OY)
        hud.line_to(P(1.85, 0)[0], OY)
        hud.stroke()
        hud.move_to(OX, P(0, 7.4)[1])
        hud.line_to(OX, P(0, -7.4)[1])
        hud.stroke()
        hud.set_dash([7, 7])
        for xx in (-math.pi / 2, math.pi / 2):
            hud.move_to(P(xx, 0)[0], P(0, 7.4)[1])
            hud.line_to(P(xx, 0)[0], P(0, -7.4)[1])
        hud.stroke()
        hud.set_dash([])
        hud.set_source_rgba(1, 1, 1, 0.85 * a)
        font(hud, "bold", 24)
        lab = "STEPS × √GAP"
        show_tracked(hud, lab, X1 - 26 - tracked_width(hud, lab, 0.06 * 24), OY + 40, 0.06 * 24)
        show_tracked(hud, "(z − ½) ÷ √GAP", OX + 14, P(0, 7.1)[1] + 8, 0.06 * 24)
        uc = smooth((te - (TAN_T[0] + 0.15)) / 0.55) * a
        if uc > 0:
            xs = np.linspace(-math.atan(7.4), math.atan(7.4), 240)
            n_draw = max(2, int(len(xs) * min(1.0, uc / max(a, 1e-6))))
            ov.set_source_rgba(*rgb(AMBER), 0.95 * a)
            ov.set_line_width(4)
            for i, x in enumerate(xs[:n_draw]):
                px, py = P(float(x), math.tan(float(x)))
                if i == 0:
                    ov.move_to(px, py)
                else:
                    ov.line_to(px, py)
            ov.stroke()
            font(hud, "black", 34)
            hud.set_source_rgba(*rgb(AMBER), a * smooth((n_draw / len(xs) - 0.86) / 0.08))   # once drawn past it
            px, py = P(1.0, math.tan(1.0))
            hud.move_to(px + 24, py + 10)
            hud.show_text("tan")
        cols = (SLATE, "#4FA8FF", CYAN, WHITE)                  # brighter = smaller gap = closer to tan
        for i, k in enumerate((2, 4, 6, 8)):
            ui = smooth((te - (TAN_T[0] + 0.4 + 0.25 * i)) / 0.3) * a
            if ui <= 0:
                continue
            x, y = self.tan[k]
            keep = np.abs(y) <= 7.2
            x, y = x[keep], y[keep]
            sel = np.unique(np.searchsorted(x, np.linspace(x[0], x[-1], 70)).clip(0, len(x) - 1))
            ov.set_source_rgba(*rgb(cols[i]), 0.95 * ui)
            r = (7.0, 6.0, 5.0, 4.2)[i]
            for j in sel:
                px, py = P(float(x[j]), float(y[j]))
                ov.new_sub_path()
                ov.arc(px, py, r, 0, 2 * math.pi)
            ov.fill()
            yl = Y0 + 100 + 38 * i                               # the legend: the series' own dot, then its gap
            hud.set_source_rgba(*rgb(cols[i]), ui)
            hud.new_sub_path()
            hud.arc(X0 + 38, yl - 9, 8, 0, 2 * math.pi)
            hud.fill()
            font(hud, "bold", 26)
            hud.set_source_rgba(1, 1, 1, 0.9 * ui)
            show_tracked(hud, f"GAP 10{sup(-k)}", X0 + 58, yl, 0.06 * 26)
        ub = smooth((te - (TAN_T[0] + 1.25)) / 0.35) * a
        if ub > 0:
            yb = OY + 7.6 * SYp - 10
            xa, xb = P(-math.pi / 2, 0)[0], P(math.pi / 2, 0)[0]
            hud.set_source_rgba(1, 1, 1, ub)
            hud.set_line_width(3)
            hud.move_to(xa, yb - 14)
            hud.line_to(xa, yb)
            hud.line_to(xb, yb)
            hud.line_to(xb, yb - 14)
            hud.stroke()
            font(hud, "black", 46)
            hud.set_source_rgba(*rgb(AMBER), ub)
            hud.move_to(OX - hud.text_extents("π").x_advance / 2, yb + 48)
            hud.show_text("π")

    # ------------------------------------------------------------ history: both spots

    def _history(self, g, hud, te, view):
        if not (HIST_T[0] <= te < HIST_T[1] + 0.3):
            return
        a = smooth((te - HIST_T[0]) / 0.35) * (1 - smooth((te - HIST_T[1]) / 0.25))
        if a <= 0:
            return
        cx, cy, s = view
        spots = (("THE NECK · GAP 10" + sup(-9), "PROOF POSTED 2025", -0.75, 90, 770, self.neck[9]),
                 ("THE DENT · GAP 10" + sup(-18), "PROVED 2001", 0.25, 440, 1490, self.dent[18]))
        for lab, note, re, tx, ty, r in spots:
            x, y = SX + (re - cx) * s, SY - (0.0 - cy) * s
            pul = 1 + 0.12 * math.sin(2 * math.pi * te)
            g.set_source_rgba(*rgb(AMBER), a)
            g.set_line_width(3)
            g.new_sub_path()
            g.arc(x, y, 14 * pul, 0, 2 * math.pi)
            g.stroke()
            font(hud, "dbold", 42)
            wn = hud.text_extents(fmt(r["n"])).x_advance
            font(hud, "bold", 24)
            wb = max(wn + 10 + hud.text_extents("STEPS").x_advance, 330)
            hud.set_source_rgba(*rgb(AMBER), 0.6 * a)
            hud.set_line_width(2)
            if ty < y:
                hud.move_to(x - 12, y - 14)
                hud.line_to(tx + 150, ty + 64)
            else:
                hud.move_to(x - 8, y + 16)
                hud.line_to(tx + wb - 20, ty - 64)
            hud.stroke()
            hud.set_source_rgba(*rgb("#03050D"), 0.72 * a)
            rr_path(hud, tx - 18, ty - 66, wb + 36, 124, 18)
            hud.fill()
            font(hud, "bold", 23)
            hud.set_source_rgba(1, 1, 1, 0.9 * a)
            show_tracked(hud, lab, tx, ty - 38, 0.08 * 23)
            font(hud, "dbold", 42)
            x0 = tx
            for seg, colr, _ in amber_segments(fmt(r["n"]), r["pi_digits_steps"], WHITE):
                hud.set_source_rgba(*rgb(colr), a)
                hud.move_to(x0, ty + 10)
                hud.show_text(seg)
                x0 += hud.text_extents(seg).x_advance
            font(hud, "bold", 24)
            hud.set_source_rgba(1, 1, 1, 0.9 * a)
            hud.move_to(x0 + 10, ty + 10)
            hud.show_text("STEPS")
            font(hud, "bold", 22)
            hud.set_source_rgba(*rgb(CYAN), a)
            show_tracked(hud, note, tx, ty + 44, 0.08 * 22)

    # ------------------------------------------------------------ honesty: plain floats

    def _chip(self, hud, te):
        assert CHIP_T[1] + 0.3 <= END_LENS[0]                    # gone before the lens comes back over it
        if not (CHIP_T[0] <= te < CHIP_T[1] + 0.3):
            return
        a = smooth((te - CHIP_T[0]) / 0.35) * (1 - smooth((te - CHIP_T[1]) / 0.3))
        if a <= 0:
            return
        fl = self.meta["float64"]
        X0, Y0, Wc, Hc = 100, 1160, 740, 310
        hud.set_source_rgba(*rgb("#070A16"), 0.92 * a)
        rr_path(hud, X0, Y0, Wc, Hc, 22)
        hud.fill()
        hud.set_source_rgba(1, 1, 1, 0.22 * a)
        hud.set_line_width(2)
        rr_path(hud, X0, Y0, Wc, Hc, 22)
        hud.stroke()
        font(hud, "bold", 23)
        hud.set_source_rgba(1, 1, 1, 0.8 * a)
        show_tracked(hud, f"STEPS TO ESCAPE, GAP 10{sup(-fl['neck_k'])}:", X0 + 34, Y0 + 52, 0.08 * 23)
        hud.set_source_rgba(*rgb(MAGENTA), a)
        show_tracked(hud, "ORDINARY 64-BIT FLOATS", X0 + 34, Y0 + 110, 0.08 * 23)
        font(hud, "dbold", 56)
        v = fmt(fl["neck_n"])
        w = cells_width(hud, v, HUD_CELLS2)
        xv = X0 + Wc - 34 - w
        show_cells(hud, v, xv, Y0 + 162, HUD_CELLS2)
        us = smooth((te - (CHIP_T[0] + 0.45)) / 0.3)
        if us > 0:
            hud.set_line_width(5)
            hud.move_to(xv - 6, Y0 + 144)
            hud.line_to(xv - 6 + (w + 12) * us, Y0 + 144)
            hud.stroke()
        ur = smooth((te - (CHIP_T[0] + 0.7)) / 0.3) * a
        if ur > 0:
            font(hud, "bold", 23)
            hud.set_source_rgba(*rgb(CYAN), ur)
            show_tracked(hud, "106-BIT, CHECKED AT 240 BITS", X0 + 34, Y0 + 222, 0.08 * 23)
            font(hud, "dbold", 56)
            r = self.neck[fl["neck_k"]]
            assert r["n"] == fl["neck_right"]
            v = fmt(r["n"])
            xv = X0 + Wc - 34 - cells_width(hud, v, HUD_CELLS2)
            for seg, colr, _ in amber_segments(v, r["pi_digits_steps"], WHITE):
                hud.set_source_rgba(*rgb(colr), ur)
                show_cells(hud, seg, xv, Y0 + 278, HUD_CELLS2)
                xv += cells_width(hud, seg, HUD_CELLS2)

    # ------------------------------------------------------------ the HUD

    def _hud_keys(self):
        """[(t, roll seconds, state)] in time order. A state holds three items, each (label, value, amber chars):
        GAP, STEPS (SO FAR while a count runs, TO ESCAPE once it has landed) and the product. The count-ups add one
        state per frame (exact values, no roll), and the landing value rolls in together with its label; every other
        change rolls in place."""
        nk = self.neck

        def neck_state(k, n=None):
            r = nk[k]
            n = r["n"] if n is None else n
            assert 0 <= n <= r["n"], (k, n)
            landed = n == r["n"]
            return dict(gap=("GAP", gap_label(k), 0),
                        steps=("STEPS TO ESCAPE" if landed else "STEPS SO FAR", fmt(n),
                               amber_chars(fmt(n), r["pi_digits_steps"]) if landed else 0),
                        prod=("STEPS × GAP", times_str(n, k), r["pi_chars"] if landed else 0))

        def frames(win):
            return [fr / FPS for fr in range(int(math.ceil(win[0] * FPS - 1e-9)),
                                             int(math.ceil(win[1] * FPS - 1e-9)) + 3)]

        def countup(k, times, count):
            """One state per frame while the count for gap 10^-k runs (count(t): the exact steps shown at t), from
            the reset state 0 up to the landing, whose key rolls the final value in with STEPS TO ESCAPE."""
            out, seen, prev = [], [], neck_state(k, n=0)
            for tt in times:
                m = count(tt)
                seen.append(m)
                st = neck_state(k, n=m)
                landed = m == nk[k]["n"]
                if st != prev:
                    out.append((tt, ROLL if landed else 0.0, st))
                    prev = st
                if landed:
                    assert seen == sorted(seen), (k, seen)       # it only counts up
                    return out, seen
            raise AssertionError(("the count never lands", k))

        def dent_state(k):
            r = self.dent[k]
            return dict(gap=("GAP", self.dent_gap_label(k), 0),
                        steps=("STEPS TO ESCAPE", fmt(r["n"]), amber_chars(fmt(r["n"]), r["pi_digits_steps"])),
                        prod=("STEPS × √GAP", r["times_sqrt_gap"], r["pi_chars"]))
        self.t_land = {}                                         # when each count-up lands (its final roll starts)
        keys = [(-1.0, 0.0, neck_state(9))]
        keys.append((ZOUT[0], ROLL, neck_state(0, n=0)))
        for i, th in enumerate(HOP_LAND):                        # the rule: each hop is counted when it lands
            keys.append((th, 0.15, neck_state(0, n=i + 1)))
        assert HOP_LAND[-1] + 0.15 <= T_ROLL1
        for k, win, t_roll in ((1, G01, T_ROLL1), (2, G001, T_ROLL2)):
            keys.append((t_roll, ROLL, neck_state(k, n=0)))
            assert t_roll + ROLL <= win[0] + 1e-9
            ks, seen = countup(k, frames(win), lambda tt, win=win, n=nk[k]["n"]: hops_shown(tt, win, n))
            assert seen[-1] == nk[k]["n"] and 0 <= ks[-1][0] - win[1] < 1 / FPS   # lands as the last hop is drawn
            self.t_land[k] = ks[-1][0]
            keys += ks
        assert self.t_land[1] + ROLL + 0.2 <= T_ROLL2            # 33 holds, settled, before gap 0.01 rolls in
        for k, t0, t1 in DEC[:-1]:
            keys.append((t1, ROLL, neck_state(k)))
        # 10^-9: the counter starts from 0 and counts the steps of each snapshot as the lens builds the orbit up
        _, t0, t1 = DEC[-1]
        keys.append((T9_RESET, ROLL, neck_state(9, n=0)))
        assert T9_RESET + ROLL <= t0
        ks, seen = countup(9, frames((t0, t1)), self.snap_count)
        assert seen[-1] == nk[9]["n"]
        assert sorted(set(seen) - {0}) == self.snap_steps                 # every snapshot's count is shown
        assert abs(ks[-1][0] - self.t_land9) < 1e-9                       # it lands where the scene thinks it does
        self.t_land[9] = ks[-1][0]
        keys += ks
        for k, tk in DENT_DEC:
            keys.append((tk, ROLL, dent_state(k)))
        keys.append((HUD_CHIP, ROLL, neck_state(8)))
        keys.append((HUD_END, ROLL, neck_state(9)))
        keys.sort(key=lambda q: q[0])
        for (t0, d0, _), (t1, _, _) in zip(keys[:-1], keys[1:]):
            assert t0 + d0 <= t1 + 1e-9, (t0, d0, t1)            # no roll is cut short by the next change
        assert keys[-1][2] == keys[0][2]                         # the HUD ends where it starts (the loop)
        return keys

    def hud_at(self, te):
        """(A, B, v): roll from state A to B by v (B None: A is steady)."""
        ks = self.hud_keys
        i, lo, hi = 0, 0, len(ks) - 1
        while lo <= hi:
            mid = (lo + hi) // 2
            if ks[mid][0] <= te + 1e-9:
                i = mid
                lo = mid + 1
            else:
                hi = mid - 1
        t0, dur, st = ks[i]
        if dur > 0 and te < t0 + dur and i > 0:
            return ks[i - 1][2], st, (te - t0) / dur
        return st, None, 0.0

    def _hud(self, ctx, te):
        A, B, v = self.hud_at(te)
        items = (("gap", 70, "left", 1), ("steps", 910, "right", 1), ("prod", 910, "right", 2))
        e = smooth(v)
        for key, x, al, row in items:
            la, va, ca = A[key]
            if B is None:
                self._hud_label(ctx, la, x, al, row, 0.0)
                self._hud_value(ctx, va, ca, x, al, row, 0.0)
                continue
            lb, vb, cb = B[key]
            if la == lb:
                self._hud_label(ctx, la, x, al, row, 0.0)
            else:
                self._roll(ctx, *self._label_band(row), lambda dy, s=la: self._hud_label(ctx, s, x, al, row, dy),
                           lambda dy, s=lb: self._hud_label(ctx, s, x, al, row, dy), e)
            if (va, ca) == (vb, cb):
                self._hud_value(ctx, va, ca, x, al, row, 0.0)
            else:
                self._roll(ctx, *self._value_band(row),
                           lambda dy, s=va, c=ca: self._hud_value(ctx, s, c, x, al, row, dy),
                           lambda dy, s=vb, c=cb: self._hud_value(ctx, s, c, x, al, row, dy), e)

    @staticmethod
    def _label_band(row):
        return (440, 474) if row == 1 else (578, 608)

    @staticmethod
    def _value_band(row):
        return (476, 550) if row == 1 else (560, 616)

    def _hud_label(self, ctx, lab, x, al, row, dy):
        font(ctx, "bold", 22)
        ctx.set_source_rgba(1, 1, 1, 0.6)
        if row == 2:
            show_tracked(ctx, lab, 70, 600 + dy, 0.14 * 22)
            return
        w = tracked_width(ctx, lab, 0.14 * 22)
        show_tracked(ctx, lab, x - w if al == "right" else x, 466 + dy, 0.14 * 22)

    def _hud_value(self, ctx, val, n_amber, x, al, row, dy):
        size, cells, base = (70, HUD_CELLS1, 536) if row == 1 else (56, HUD_CELLS2, 604)
        font(ctx, "dbold", size)
        w = cells_width(ctx, val, cells)
        x0 = x - w if al == "right" else x
        a_part, w_part = val[:n_amber], val[n_amber:]
        if a_part:
            ctx.set_source_rgba(*rgb(AMBER), 1.0)
            show_cells(ctx, a_part, x0, base + dy, cells)
            x0 += cells_width(ctx, a_part, cells)
        ctx.set_source_rgba(*rgb(WHITE), 1.0)
        show_cells(ctx, w_part, x0, base + dy, cells)

    @staticmethod
    def _roll(ctx, y0, y1, draw_old, draw_new, e):
        """A slot-counter flip inside the band y0..y1: the old item rises out as the new one rises in from below."""
        d = y1 - y0
        ctx.save()
        ctx.rectangle(0, y0, W, d)
        ctx.clip()
        draw_old(-d * e)
        draw_new(d * (1 - e))
        ctx.restore()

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
            gsurf, gctx = layer()
            tops, bots = [], []
            has_glow = False
            for (s, kind, size, colr, base, la) in lines:
                segs = s if isinstance(s, list) else [(s, colr, False)]
                font(ctx, kind, size)
                w = sum(ctx.text_extents(seg).x_advance for seg, _, _ in segs)
                fs = min(1.0, MAX_TEXT_W / w)
                cy = base - size * 0.36
                for c in (ctx, gctx):
                    font(c, kind, size)
                    c.save()
                    c.translate(CX, cy + dy)
                    c.scale(sc * fs, sc * fs)
                    c.translate(-CX, -cy)
                x = CX - w / 2
                for seg, sc_col, glow in segs:
                    ctx.set_source_rgba(*rgb(sc_col), la)
                    ctx.move_to(x, base)
                    ctx.show_text(seg)
                    if glow:
                        has_glow = True
                        gctx.set_source_rgba(*rgb(sc_col), 1)
                        gctx.move_to(x, base)
                        gctx.show_text(seg)
                    x += ctx.text_extents(seg).x_advance
                ctx.restore()
                gctx.restore()
                tops.append(base - size)
                bots.append(base + size * 0.3)
            y0, y1 = max(0, int(min(tops) - 60)), min(H, int(max(bots) + 60))
            trgb, ta = surf_rgba(surf)
            band = slice(y0, y1)
            a_band = ta[band]
            if style == "chaos":
                gl = cv2.GaussianBlur(a_band, (0, 0), 14) * 0.8 * alpha
                img[band] += gl[..., None] * np.array(rgb(CYAN), np.float32)
            if has_glow:
                _, ga = surf_rgba(gsurf)
                gl = cv2.GaussianBlur(ga[band], (0, 0), 12) * 1.1 * alpha
                img[band] += gl[..., None] * np.array(rgb(AMBER), np.float32)
            sh = np.roll(cv2.GaussianBlur(a_band, (0, 0), 10) * 0.65 * alpha, 3, axis=0)
            img[band] *= (1 - sh)[..., None]
            img[band] *= (1 - a_band * alpha)[..., None]
            img[band] += trgb[band] * alpha
        np.clip(img, 0, 1, out=img)


# ---------------------------------------------------------------- helpers

def smooth_arr(u):
    u = np.clip(u, 0, 1)
    return u * u * (3 - 2 * u)


def times_str(n, k):
    """n * 10^-k as an exact decimal string."""
    s = str(n)
    if k == 0:
        return s
    s = s.rjust(k + 1, "0")
    return s[:-k] + "." + s[-k:]


def amber_chars(s, n_digits):
    """How many characters of the formatted number s (with commas) cover its first n_digits digits."""
    if n_digits <= 0:
        return 0
    c = 0
    for i, ch in enumerate(s):
        if ch.isdigit():
            c += 1
            if c == n_digits:
                return i + 1
    return len(s)


def amber_segments(s, n_digits, rest_col):
    """Headline segments: the digits that match pi in amber (glowing), the rest plain."""
    na = amber_chars(s, n_digits)
    out = []
    if na:
        out.append((s[:na], AMBER, True))
    if na < len(s):
        out.append((s[na:], rest_col, False))
    return out


TOP_FADE = cairo.LinearGradient(0, 630, 0, 690)   # transparent above the picture's top edge, opaque below
TOP_FADE.add_color_stop_rgba(0, 0, 0, 0, 0)
TOP_FADE.add_color_stop_rgba(1, 0, 0, 0, 1)


def soft_top(ctx, draw):
    """Run draw() into a group and paint it through TOP_FADE, so nothing it draws reaches the headline and HUD."""
    ctx.push_group()
    draw()
    pat = ctx.pop_group()
    ctx.set_source(pat)
    ctx.mask(TOP_FADE)


def pill_label(ctx, text, x, y, size, col, alpha, align="left", track=0.08, kind="bold"):
    """A tracked caps label on a dark rounded pill (x is its left edge, centre or right edge by align)."""
    font(ctx, kind, size)
    w = tracked_width(ctx, text, track * size)
    if align == "center":
        x -= w / 2
    elif align == "right":
        x -= w
    ctx.set_source_rgba(*rgb("#03050D"), 0.78 * alpha)
    rr_path(ctx, x - 12, y - size * 0.98, w + 24, size * 1.42, size * 0.7)
    ctx.fill()
    ctx.set_source_rgba(*rgb(col), alpha)
    show_tracked(ctx, text, x, y, track * size)
    return w


def rr_path(ctx, x, y, w, h, r):
    """Rounded rectangle path."""
    r = min(r, w / 2, h / 2)
    ctx.new_sub_path()
    ctx.arc(x + w - r, y + r, r, -math.pi / 2, 0)
    ctx.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
    ctx.arc(x + r, y + h - r, r, math.pi / 2, math.pi)
    ctx.arc(x + r, y + r, r, math.pi, 3 * math.pi / 2)
    ctx.close_path()
