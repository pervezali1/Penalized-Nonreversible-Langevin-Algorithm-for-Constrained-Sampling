"""One extra tree burns the forest (site percolation on a 540 x 540 grid). A toy 24 x 24 forest shows the rules. The
hero forest (174,308 trees, seed 75) is lit along its top edge and the fire dies; rewind, add ONE tree (number
174,309) and the same fire burns right through to the bottom. Then 1,000 random forests as a mosaic, a density dial
sweeping 57% -> 61%, and every forest flipping at its own tipping point: the cliff at about 59.3%. The first 2.4 s
continue the end of the loop.
    frame(f) -> uint8 1080x1920 RGB"""

import json
import math
import os
import sys

import cv2
import numpy as np
from scipy.interpolate import PchipInterpolator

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
HUD_X = (70, 392, 910)                            # the HUD's three columns (the third is right aligned)
HUD_CELLS = {**{str(c): 42 for c in range(10)}, ",": 17, ".": 17, "%": 50}
L = 540
NSQ = L * L
# the forest panel: 1.7 px per square (drawn at 2 px per square, then area-resampled)
PX, PY, PS = 81, 640, 918
SQ = PS / L
RS = 2 * L
# the toy forest of the rules
DG, DQ = 24, 37
DX0, DY0 = 540 - DG * DQ // 2, 1099 - DG * DQ // 2
# the lens on the added tree
LENS_C, LENS_R, LENS_N = (750.0, 846.0), 170.0, 11
LENS_Q = 2 * LENS_R / LENS_N
# the mosaic of 1,000 forests
MT, MG = 22, 1
MP = MT + MG
MCOLS, MROWS = 40, 25
MX0, MY0 = 81, 664
MW, MH = MCOLS * MP - MG, MROWS * MP - MG
# the density dial (57% .. 61%) and the curve of forests burned through above it
DLX0, DLX1, DLY = 110, 890, 1414
P0, P1 = 57.0, 61.0
CURVE_H = 112
# colours of the squares (sRGB)
TREE_C, BURN_C, EMBER_C = "#17586C", "#62193F", "#E0336F"
TINT_U, TINT_D = "#C2306B", "#3CCBEA"
TILE_BURN, TILE_TREE = "#E0306C", "#12485A"           # the mosaic's tiles: bright scar on dim cyan
# timeline (effective time te; te = t + DUR during the first WIPE[1] s)
DEMO_IN = (2.6, 3.1)                              # the toy forest's squares pop in, over the fading hook
DEMO_LIT = 3.65                                   # its top row lights (step 0); then one step per 4 frames
DEMO_SPF = 4
HUD_TOY = (2.6, 2.9)                              # (real time) the HUD's values swap from the end state to the toy's
PULL = (5.4, 6.0)                                 # the toy forest gives way to the big one
HUD_PULL = (5.45, 5.75)                           # the HUD's values swap from the toy forest to the big one
F1_T = (6.15, 8.55)                               # fire 1: steps 0 .. 373, easing out
REWIND = (10.95, 11.85)                           # fire 1 un-burns back into the top edge
POP_T = 11.9                                      # the added tree appears
LENS_T = (12.0, 12.4)
TINT_T = (12.15, 12.6)
F2_KEYS = ((13.35, 0.0), (14.5, 140.0), (14.85, 162.0), (15.15, 185.0), (15.55, 265.0), (16.9, 1134.0),
           (17.3, 1311.0))
PATH_T = (17.35, 17.95)                           # the shortest burn path draws top to bottom
SHRINK = (18.6, 19.55)                            # the hero shrinks into tile 75
MOS_IN = (18.85, 19.45)                           # the other 999 forests appear (flying out with the zoom)
HUD_MOS = (19.45, 19.75)                          # the HUD's values swap from the hero forest to the dial
DIAL_IN = (19.6, 20.05)                           # the dial appears at 57%; tile 75 drops to 57% too
DIAL_KEYS = ((20.95, 57.0), (21.75, 58.0), (22.7, 59.0), (23.55, 60.0), (24.15, 61.0))
DIAL_BACK = (24.25, 24.85)                        # back down from 61% to HALF_P (the cliff, half burned through)
DIAL_OURS = (26.95, 27.55)                        # then up to exactly our forest's tipping count
HALF_P = 59.3
UI_OUT = (28.0, 28.3)                             # the dial, curve and labels fade before the zoom
EXPAND = (28.3, 29.45)                            # tile 75 grows back into the hero forest
OTHERS_OUT = (28.4, 29.15)                        # ... while the other tiles fly past and fade
HUD_HERO = (29.0, 29.3)                           # the HUD's values swap back to the hero forest
END_T = EXPAND[1]                                 # the end state's lens, ring and path fade back in from here


def fmt(n):
    return f"{int(n):,}"


def lin(h):
    return np.array(srgb_to_linear(rgb(h)), np.float32)


def eff(t):
    return t + DUR if t < WIPE[1] else t


FRAME_TE = np.array([eff(f / FPS) for f in range(N_FRAMES)])
_F2 = PchipInterpolator([k[0] for k in F2_KEYS], [k[1] for k in F2_KEYS])
_DIAL = PchipInterpolator([k[0] for k in DIAL_KEYS], [k[1] for k in DIAL_KEYS])
HEAT_T = np.array([0.0, 0.06, 0.2, 0.5, 1.7], np.float32)
HEAT_C = np.stack([lin("#FFF4D6"), lin("#FFC94D"), lin("#FF4F6E"), lin("#C42A63"), lin(BURN_C)])
EMIT_C = lin("#FFB347")


def s1_float(te, last1):
    """Fire 1's step at te (-1: not lit yet). Eases out: fast at first, dying slowly."""
    if te < F1_T[0]:
        return -1.0
    u = min(1.0, (te - F1_T[0]) / (F1_T[1] - F1_T[0]))
    return last1 * (1 - (1 - u) ** 1.8)


def rew_float(te, last1):
    """The rewind: fire 1's step running backwards from its last step to -1 (nothing burned)."""
    u = min(max((te - REWIND[0]) / (REWIND[1] - REWIND[0]), 0.0), 1.0)
    return last1 - (last1 + 1) * (0.5 - 0.5 * math.cos(math.pi * u))


def s2_float(te, last2):
    if te < F2_KEYS[0][0]:
        return -1.0
    if te >= F2_KEYS[-1][0]:
        return float(last2)
    return float(_F2(te))


def dial_float(te, p_ours):
    """The dial in percent at te: 57% -> 61% (slow through the middle), back to HALF_P, then to ours."""
    if te <= DIAL_KEYS[0][0]:
        return P0
    if te < DIAL_KEYS[-1][0]:
        return float(_DIAL(te))
    if te < DIAL_BACK[0]:
        return P1
    if te < DIAL_OURS[0]:
        return P1 + (HALF_P - P1) * smooth((te - DIAL_BACK[0]) / (DIAL_BACK[1] - DIAL_BACK[0]))
    return HALF_P + (p_ours - HALF_P) * smooth((te - DIAL_OURS[0]) / (DIAL_OURS[1] - DIAL_OURS[0]))


def istep(x):
    return int(math.floor(x + 1e-6))


def heat_rgb(tau):
    return np.stack([np.interp(tau, HEAT_T, HEAT_C[:, c]) for c in range(3)], -1).astype(np.float32)


class Scene:
    def __init__(self, data_path):
        d = np.load(data_path)
        with open(data_path.replace(".npz", ".json")) as fh:
            self.meta = m = json.load(fh)
        self.tip = int(d["tip"])
        self.tr, self.tc = divmod(self.tip, L)
        self.occ2 = d["occ2"].astype(bool)
        self.occ1 = self.occ2.copy()
        self.occ1[self.tip] = False
        self.step1, self.step2 = d["step1"], d["step2"]
        rows1 = np.flatnonzero(self.step1 >= 0) // L                     # fire 1's furthest row
        self.deep1 = int(rows1.max())
        assert self.deep1 == m["fire1"]["deepest_row"] and self.deep1 < L - 1
        self.deep_col = int(np.flatnonzero(self.step1[self.deep1 * L:(self.deep1 + 1) * L] >= 0)[0])
        self.lab = d["lab"]
        self.path = d["path"]
        self.cum1, self.cum2 = np.cumsum(d["cnt1"]), np.cumsum(d["cnt2"])
        self.last1, self.last2 = m["fire1"]["last_step"], m["fire2"]["last_step"]
        self.bottom = m["fire2"]["bottom_step"]
        self.catch = m["lens"]["catch_step"]
        self.n1, self.n2 = m["fire1"]["trees"], m["fire2"]["trees"]
        assert self.cum1[-1] == m["fire1"]["burned"] and self.cum2[-1] == m["fire2"]["burned"]
        assert self.n2 == m["nstar"] == self.occ2.sum() and self.n1 == self.occ1.sum()
        assert self.step2[self.tip] == self.catch and len(self.path) == self.bottom + 1
        self.demo_tree = d["demo_tree"].astype(bool)
        self.demo_step = d["demo_step"]
        dm = m["demo"]
        assert self.demo_tree.sum() == dm["trees"] and (self.demo_step >= 0).sum() == dm["burned"]
        self.ns = d["ns"]
        self.ns_sorted = np.sort(self.ns)
        self.keys = d["keys"]
        self.tb, self.tt = d["tiles_b"], d["tiles_t"]
        assert len(self.ns) == 1000 and self.ns[m["hero_seed"] - 1] == m["nstar"]
        self.k75 = int(np.searchsorted(self.keys[m["hero_seed"] - 1], m["nstar"]))
        # the burned-square palette
        self.c_tree, self.c_burn, self.c_ember = lin(TREE_C), lin(BURN_C), lin(EMBER_C)
        self.c_tu, self.c_td = lin(TINT_U), lin(TINT_D)
        self.c_tburn, self.c_ttree = lin(TILE_BURN), lin(TILE_TREE)
        self.phase = np.random.default_rng(75).random(NSQ).astype(np.float32)
        self._schedules()
        self.path_xy = np.stack([PX + (self.path % L + 0.5) * SQ, PY + (self.path // L + 0.5) * SQ], 1)
        self.bg = self._background()
        self.cues = self._cues()

    # ------------------------------------------------------------ schedules (exact integer state per frame)

    def _schedules(self):
        m = self.meta
        te = FRAME_TE
        self.f_s1 = np.array([istep(s1_float(x, self.last1)) for x in te])
        self.f_rew = np.array([istep(rew_float(x, self.last1)) for x in te])
        self.f_s2 = np.array([min(self.last2, istep(s2_float(x, self.last2))) for x in te])
        # the time at which each step is first shown (for the heat of each square)
        order = np.argsort(te, kind="stable")
        tes, s1s, s2s, rws = te[order], self.f_s1[order], self.f_s2[order], self.f_rew[order]
        self.T1 = np.array([tes[np.argmax((s1s >= k) & (tes >= F1_T[0]))] for k in range(self.last1 + 1)])
        self.T2 = np.array([tes[np.argmax((s2s >= k) & (tes >= F2_KEYS[0][0]))] for k in range(self.last2 + 1)])
        inr = (tes >= REWIND[0]) & (tes <= REWIND[1] + 0.05)
        self.TU = np.array([tes[np.argmax(inr & (rws < k))] for k in range(self.last1 + 1)])
        assert self.f_s1.max() == self.last1 and self.f_s2.max() == self.last2 and self.f_rew.min() == -1
        # the dial: a tree count per frame on the displayed 0.01% grid, so the HUD's two-decimal percentage is exactly
        # the density whose count it shows (count = round(p * squares), the posting table's rule). At the end it lands
        # on our exact tipping count n* (59.78% rounded), where the HUD adds "TREE #174,309".
        p_ours = 100 * m["nstar"] / NSQ
        self.f_dial = np.array([int(round(round(dial_float(x, p_ours), 2) / 100 * NSQ)) for x in te])
        landing = te >= DIAL_OURS[0]
        self.f_dial[landing] = np.minimum(self.f_dial[landing], m["nstar"])
        assert self.f_dial.max() == int(round(P1 / 100 * NSQ)) and self.f_dial[-1] == m["nstar"]
        for n in set(self.f_dial.tolist()) - {m["nstar"]}:            # every shown percentage maps back to its count
            assert int(round(float(f"{100 * n / NSQ:.2f}") / 100 * NSQ)) == n, n
        assert f"{100 * m['nstar'] / NSQ:.2f}" == f"{100 * m['tip_density']:.2f}"
        self.t_land = float(te[np.flatnonzero((te >= DIAL_OURS[0]) & (te < DUR) & (self.f_dial == m["nstar"]))].min())
        self.f_through = np.searchsorted(self.ns_sorted, self.f_dial, side="right")
        # each forest flips up (burns through) when the dial's count reaches its n*, and back when it drops below
        fr = np.flatnonzero((te >= DIAL_IN[0]) & (te <= EXPAND[1] + 0.1))
        fr = fr[np.argsort(te[fr])]
        up = np.full(1000, -np.inf)
        down = np.full(1000, -np.inf)
        down[m["hero_seed"] - 1] = DIAL_IN[0]                       # ours drops from its own n* to 57% here
        prev = self.ns <= self.f_dial[fr[0]]
        self.up_te, self.down_te, self.n_up = {}, {}, np.zeros(N_FRAMES, int)
        for f in fr:
            c = self.ns <= self.f_dial[f]
            self.n_up[f] = int(np.sum(c & ~prev))
            up = np.where(c & ~prev, te[f], up)
            down = np.where(~c & prev, te[f], down)
            self.up_te[f], self.down_te[f] = up.copy(), down.copy()
            prev = c
        assert self.n_up.sum() == 1000 + int(np.sum((self.ns > round(HALF_P / 100 * NSQ)) & (self.ns <= m["nstar"])))
        # the HUD's count at the hold on HALF_P and at ours
        assert int(round(HALF_P / 100 * NSQ)) in set(self.f_dial.tolist())
        assert np.sum(self.ns <= round(HALF_P / 100 * NSQ)) == m["mosaic"]["counts_at"]["59.30"]
        # numbers that the headlines quote (all from the sim), with their checks
        c = m["mosaic"]["counts_at"]
        n58, n60 = int(round(0.58 * NSQ)), int(round(0.60 * NSQ))
        assert np.sum(self.ns <= n58) == c["58.00"] and np.sum(self.ns <= n60) == c["60.00"]
        half = next(p / 10 for p in range(570, 611) if np.sum(self.ns <= round(p / 1000 * NSQ)) >= 500)
        assert half == round(m["mosaic"]["median"] * 100, 1) == 59.3
        self.half = half
        # the dial passes 58% and 60% exactly (the HUD shows the headline's numbers on those frames)
        for p in (58.0, 60.0):
            assert int(round(p / 100 * NSQ)) in set(self.f_dial.tolist()), p

    # ------------------------------------------------------------ text

    def _cues(self):
        m = self.meta
        f1, f2, mo = m["fire1"], m["fire2"], m["mosaic"]
        c = mo["counts_at"]
        hook = [([("The fire stopped. I added ", WHITE, False), ("ONE", AMBER, True), (" tree.", WHITE, False)],
                 "black", 58, WHITE, 300, 1),
                ("Now it burns right through.", "black", 62, AMBER, 388, 1)]
        # each cue lands with what it says: "It stops" when fire 1 is out (F1_T[1]); the fire-2 totals as it
        # reaches the bottom (YES at F2 step 1,134, total burned 0.4 s later); "Half ... 59.3%" while the dial
        # sits on 59.30% (520). Cues run 2.25 to 3.3 s.
        assert F2_KEYS[-2][1] == f2["bottom_step"] and F2_KEYS[-1][1] == f2["last_step"]
        return [
            (0.0, 2.35, hook, 0, 6, "none"),
            (2.9, 5.4, [("Each square: a tree or empty, at random.", "black", 54, WHITE, 312, 1),
                        ("Fire jumps only to touching trees.", "dbold", 50, CYAN, 400, 1)], 8, 6, "pop"),
            (5.5, 8.35, [(f"A big forest: {fmt(f1['trees'])} trees.", "black", 62, WHITE, 312, 1),
                         ("Light the whole top edge.", "dbold", 52, AMBER, 400, 1)], 8, 6, "pop"),
            (F1_T[1], 10.85, [(f"It stops. Only {100 * f1['share']:.1f}% burned.", "black", 62, WHITE, 312, 1),
                              ("It never reaches the bottom.", "dbold", 52, CYAN, 400, 1)], 6, 6, "chaos"),
            (REWIND[0], 13.2, [([("Rewind. Add ", WHITE, False), ("ONE", AMBER, True), (" tree:", WHITE, False)],
                                "black", 66, WHITE, 312, 1),
                               (f"tree number {fmt(m['nstar'])}.", "dbold", 54, AMBER, 400, 1)], 8, 6, "pop"),
            (F2_KEYS[0][0], 16.65, [("Same forest. Same fire.", "black", 66, WHITE, 312, 1),
                                    ("It squeezes through that one tree.", "dbold", 50, AMBER, 400, 1)], 8, 6, "pop"),
            (F2_KEYS[-2][0] - 0.05, 19.15,
             [(f"{fmt(f2['burned'])} trees burn: {m['ratio']:.1f} times as many.", "black", 56, WHITE, 312, 1),
              (f"It reaches the bottom at step {fmt(f2['bottom_step'])}.", "dbold", 50, CYAN, 400, 1)], 6, 6, "chaos"),
            (19.3, 21.6, [(f"Not a fluke: {fmt(1000)} random forests.", "black", 58, WHITE, 312, 1),
                          ("Each one has its own tipping tree.", "dbold", 50, AMBER, 400, 1)], 8, 6, "pop"),
            (DIAL_KEYS[1][0], 24.05, [(f"At 58% trees, {c['58.00']} burn through.", "black", 60, WHITE, 312, 1),
                                      (f"At 60%: {fmt(c['60.00'])} of them.", "black", 60, MAGENTA, 398, 1)],
             8, 6, "pop"),
            (24.2, 26.8, [(f"Half of them tip by {self.half:.1f}%.", "black", 62, WHITE, 312, 1),
                          (f"Under {mo['none_below']:.1f}%: none. Over {mo['all_above']:.1f}%: all.", "dbold", 50,
                           CYAN, 400, 1)], 8, 6, "pop"),
            (27.0, 29.3, [(f"The cliff sits at about {self.half:.1f}%.", "black", 60, WHITE, 312, 1),
                          ("Nobody has a formula for that number.", "dbold", 50, AMBER, 400, 1)], 6, 6, "chaos"),
            (29.45, DUR + 0.2, hook, 12, 0, "fade"),
        ]

    def _background(self):
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        r = np.sqrt((xx - 540) ** 2 + (yy - 1080) ** 2)
        c0 = np.array(srgb_to_linear(rgb("#101528")), np.float32)
        c1 = np.array(srgb_to_linear(rgb("#05060C")), np.float32)
        u = np.clip(r / 1100, 0, 1)[..., None]
        return (c0 * (1 - u) + c1 * u).astype(np.float32)          # linear light

    # ------------------------------------------------------------ state

    def state(self, t):
        if t < WIPE[1]:
            a = 1.0 if t < WIPE[0] else 1 - smooth((t - WIPE[0]) / (WIPE[1] - WIPE[0] - 0.05))
            return t + DUR, a
        return t, 1.0

    # ------------------------------------------------------------ the hero forest, square by square

    def squares(self, f, te, mix=0.0):
        """Linear RGB, alpha and emission of every square of the hero forest at frame f (effective time te). mix
        blends the settled colours toward the mosaic's tile palette (used while the forest becomes tile 75)."""
        col = np.zeros((NSQ, 3), np.float32)
        alpha = np.zeros(NSQ, np.float32)
        emit = np.zeros(NSQ, np.float32)
        second = te >= F2_KEYS[0][0]
        occ = self.occ2 if (second or te >= POP_T) else self.occ1
        c_tree = self.c_tree + (self.c_ttree - self.c_tree) * mix
        col[occ] = c_tree
        alpha[occ] = 1.0
        w_t = smooth((te - TINT_T[0]) / (TINT_T[1] - TINT_T[0])) * (1 - smooth((te - (F2_KEYS[-1][0] + 0.1)) / 0.6))
        if w_t > 0:
            for k, c in ((1, self.c_tu), (2, self.c_td)):
                sel = self.lab == k
                col[sel] = self.c_tree + (c - self.c_tree) * w_t
        if te >= POP_T and not second:
            col[self.tip] = lin(AMBER)
        if not second:
            if te < REWIND[0]:
                s, T, st = self.f_s1[f], self.T1, self.step1
            elif te < REWIND[1] + 0.05:
                s, T, st = self.f_rew[f], self.T1, self.step1
                gone = np.flatnonzero((st > s) & (st >= 0))
                if len(gone):
                    tu = te - self.TU[st[gone]]
                    g = np.exp(-np.maximum(tu, 0) / 0.09).astype(np.float32)
                    col[gone] = col[gone] + (lin("#BFF6FF") - col[gone]) * g[:, None] * 0.8
                    emit[gone] = g * 0.5
            else:
                s, T, st = -1, self.T1, self.step1
        else:
            s, T, st = self.f_s2[f], self.T2, self.step2
        if s >= 0:
            idx = np.flatnonzero((st >= 0) & (st <= s))
            tau = (te - T[st[idx]]).astype(np.float32)
            c = heat_rgb(tau)
            settle = np.clip((tau - 1.7) / 0.6, 0, 1)
            fl = np.maximum(0, np.cos(2 * np.pi * (te / 2.0 + self.phase[idx]))) ** 10 * 0.6 * settle
            c += (self.c_ember - c) * fl[:, None]
            if mix > 0:
                c += (self.c_tburn - c) * (mix * settle)[:, None]
            col[idx] = c
            alpha[idx] = 1.0
            emit[idx] = np.clip(1 - tau / 0.35, 0, 1) ** 2
        return col, alpha, emit

    def panel_image(self, f, te, mix=0.0):
        """Premultiplied linear RGBA (RS, RS, 4) and emission (RS, RS, 3, or None) at 2 px per square."""
        col, alpha, emit = self.squares(f, te, mix)
        sq = np.concatenate([col, alpha[:, None]], 1).reshape(L, L, 4)
        rgba = np.repeat(np.repeat(sq, 2, 0), 2, 1)
        em = None
        if emit.max() > 0:
            em = np.repeat(np.repeat((emit[:, None] * EMIT_C[None, :]).reshape(L, L, 3), 2, 0), 2, 1)
        return (rgba, em), col, alpha

    def place(self, lin_img, emis, img, x, y, size, a):
        """Area-resample an RS x RS panel to size x size and composite it with its top-left at (x, y)."""
        rgba, em = img
        size = int(round(size))
        if size < 2 or a <= 0:
            return
        p = cv2.resize(rgba, (size, size), interpolation=cv2.INTER_AREA)
        x0, y0 = int(round(x)), int(round(y))
        sx0, sy0 = max(x0, 0), max(y0, 0)
        sx1, sy1 = min(x0 + size, W), min(y0 + size, H)
        if sx1 <= sx0 or sy1 <= sy0:
            return
        q = p[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0]
        reg = lin_img[sy0:sy1, sx0:sx1]
        reg *= 1 - q[..., 3:4] * a
        reg += q[..., :3] * a
        if em is not None:
            pe = cv2.resize(em, (size, size), interpolation=cv2.INTER_AREA)
            emis[sy0:sy1, sx0:sx1] += pe[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] * a

    # ------------------------------------------------------------ frame

    def frame(self, f):
        f %= N_FRAMES
        t = f / FPS
        te, a = self.state(t)
        lin_img = self.bg.copy()
        emis = np.zeros_like(lin_img)
        g_surf, g = layer()
        h_surf, hud = layer()
        if DEMO_IN[0] - 0.1 <= te < PULL[1] + 0.05:
            self._demo(g, hud, te)
        elif DEMO_IN[0] - 0.1 <= t < WIPE[1]:                       # arriving while the hook fades
            self._demo(g, hud, t)
        if PULL[0] <= te < SHRINK[1] + 0.05 or te >= EXPAND[0]:
            self._hero(lin_img, emis, g, hud, f, te, a)
        if SHRINK[0] <= te < EXPAND[1] + 0.05:
            self._mosaic(lin_img, emis, g, hud, f, te)
        g_rgb, g_a = surf_rgba(g_surf)
        ys, xs = np.nonzero(g_a > 0)
        if len(ys):
            y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
            ga = g_a[y0:y1, x0:x1]
            emis[y0:y1, x0:x1] += (srgb_to_linear(g_rgb[y0:y1, x0:x1] / np.maximum(ga, 1e-4)[..., None])
                                   * ga[..., None]).astype(np.float32)
        small = cv2.resize(emis, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
        glow = cv2.resize(0.45 * cv2.GaussianBlur(small, (0, 0), 2.5) + 0.3 * cv2.GaussianBlur(small, (0, 0), 8),
                          (W, H), interpolation=cv2.INTER_LINEAR)
        e = 1 - np.exp(-1.4 * (emis + glow))
        img = linear_to_srgb(1 - (1 - lin_img) * (1 - e)).astype(np.float32)
        self._hud(hud, f, te, a)
        trgb, ta = surf_rgba(h_surf)
        over(img, trgb, ta)
        self._headlines(img, f, t)
        return dither(img, f)

    # ------------------------------------------------------------ the toy forest (rules)

    def _demo(self, g, hud, te):
        a = smooth((te - DEMO_IN[0]) / 0.2) * (1 - smooth((te - PULL[0]) / (PULL[1] - PULL[0] - 0.1)))
        if a <= 0:
            return
        sc = 1 - 0.18 * smooth((te - PULL[0]) / (PULL[1] - PULL[0]))
        q = DQ * sc
        x0 = 540 - DG * q / 2
        y0 = 1099 - DG * q / 2
        s = math.floor((te - DEMO_LIT) * FPS / DEMO_SPF + 1e-6) if te >= DEMO_LIT else -1
        tree, st = self.demo_tree, self.demo_step
        # faint cell grid
        hud.set_source_rgba(*rgb(SLATE), 0.10 * a)
        hud.set_line_width(1)
        for i in range(DG + 1):
            hud.move_to(x0 + i * q, y0)
            hud.line_to(x0 + i * q, y0 + DG * q)
            hud.move_to(x0, y0 + i * q)
            hud.line_to(x0 + DG * q, y0 + i * q)
        hud.stroke()
        for r in range(DG):
            u = smooth((te - (DEMO_IN[0] + 0.012 * r)) / 0.16)
            if u <= 0:
                continue
            for c in range(DG):
                if not tree[r, c]:
                    continue
                b = st[r, c]
                pad = 3.5 * sc
                sz = (q - 2 * pad) * (0.5 + 0.5 * ease_out_back(u))
                cx, cy = x0 + (c + 0.5) * q, y0 + (r + 0.5) * q
                if 0 <= b <= s:
                    age = (te - (DEMO_LIT + b * DEMO_SPF / FPS))
                    hot = max(0.0, 1 - age / 0.35)
                    cc = heat_rgb(np.array([age], np.float32))[0]
                    srgb = linear_to_srgb(cc)
                    hud.set_source_rgba(*srgb, a * u)
                    rr(hud, cx - sz / 2, cy - sz / 2, sz, sz, 5 * sc)
                    hud.fill()
                    if hot > 0:
                        g.set_source_rgba(*rgb("#FFD27A"), a * hot)
                        rr(g, cx - sz / 2, cy - sz / 2, sz, sz, 5 * sc)
                        g.fill()
                else:
                    hud.set_source_rgba(*rgb("#2A8FA8"), 0.85 * a * u)
                    rr(hud, cx - sz / 2, cy - sz / 2, sz, sz, 5 * sc)
                    hud.fill()
        # the top edge lights, the bottom edge waits
        if te >= DEMO_LIT - 0.1:
            u = smooth((te - (DEMO_LIT - 0.1)) / 0.15)
            g.set_source_rgba(*rgb(AMBER), a * u * (0.4 + 0.6 * math.exp(-max(0.0, te - DEMO_LIT) / 0.5)))
            g.set_line_width(4)
            g.move_to(x0, y0 - 6)
            g.line_to(x0 + DG * q, y0 - 6)
            g.stroke()
        font(hud, "bold", 22)
        hud.set_source_rgba(1, 1, 1, 0.5 * a)
        lab = "BOTTOM EDGE"
        show_tracked(hud, lab, x0 + DG * q - tracked_width(hud, lab, 0.1 * 22), y0 + DG * q + 34, 0.1 * 22)
        hud.set_source_rgba(1, 1, 1, 0.3 * a)
        hud.set_line_width(2)
        hud.set_dash([8, 6])
        hud.move_to(x0, y0 + DG * q + 6)
        hud.line_to(x0 + DG * q, y0 + DG * q + 6)
        hud.stroke()
        hud.set_dash([])

    # ------------------------------------------------------------ the hero forest

    def _hero(self, lin_img, emis, g, hud, f, te, a):
        if te < SHRINK[0] or te >= EXPAND[1]:                       # the panel at its home position
            if te < PULL[1] + 0.3:
                u = smooth((te - (PULL[0] + 0.15)) / (PULL[1] - PULL[0]))
                a_p = a * u
                sc = 1.12 - 0.12 * u
            else:
                a_p, sc = a, 1.0
            if a_p <= 0:
                return
            img7, col, alpha = self.panel_image(f, te)
            size = PS * sc
            self.place(lin_img, emis, img7, PX + PS / 2 - size / 2, PY + PS / 2 - size / 2, size, a_p)
            if REWIND[0] <= te < REWIND[1]:
                self._tape(lin_img, emis, f, te)
            self._frame_edges(g, hud, te, a_p)
            self._overlays(g, hud, f, te, a_p, col, alpha)
            return
        # the zoom between the panel and tile 75 of the mosaic
        z = self.zoom(te)
        if z <= 2.2:
            return                                                   # the tile itself takes over (see _mosaic)
        a_h = a * smooth((z - 2.2) / 1.5)
        mix = 1 - smooth((math.log(z) - math.log(2.2)) / (math.log(PS / MT) - math.log(2.2)))
        img7, col, alpha = self.panel_image(f, te if te < EXPAND[0] else END_T + 2.0, mix)
        x, y, size = self.tile75_rect(z)
        self.place(lin_img, emis, img7, x, y, size, a_h)

    def _tape(self, lin_img, emis, f, te):
        """The rewind's tape look: horizontal bands of the panel jitter sideways (a new pattern every 3 frames), with
        a bright scan line rolling down."""
        k = math.sin(math.pi * (te - REWIND[0]) / (REWIND[1] - REWIND[0]))
        rng = np.random.default_rng(1000 + f // 3)
        reg = lin_img[PY:PY + PS, PX:PX + PS]
        ereg = emis[PY:PY + PS, PX:PX + PS]
        y = 0
        while y < PS:
            h = int(rng.integers(8, 48))
            dx = int(round(rng.normal(0, 7 * k)))
            if dx:
                reg[y:y + h] = np.roll(reg[y:y + h], dx, axis=1)
                ereg[y:y + h] = np.roll(ereg[y:y + h], dx, axis=1)
            y += h
        ys = int(((te - REWIND[0]) * 1.7 % 1.0) * PS)
        ereg[ys:ys + 3] += 0.10 * k * lin("#BFF6FF")

    def zoom(self, te):
        """Zoom factor of the mosaic (1 = native) during the shrink and the expand; tile 75 fills the panel at Z0."""
        z0 = PS / MT
        if te < EXPAND[0]:
            u = smooth((te - SHRINK[0]) / (SHRINK[1] - SHRINK[0]))
        else:
            u = 1 - smooth((te - EXPAND[0]) / (EXPAND[1] - EXPAND[0]))
        return z0 ** (1 - u)

    def zoom_centre(self):
        z0 = PS / MT
        tx, ty = self.tile_xy(self.meta["hero_seed"] - 1)
        return (z0 * tx - PX) / (z0 - 1), (z0 * ty - PY) / (z0 - 1)

    def tile_xy(self, i):
        return MX0 + (i % MCOLS) * MP, MY0 + (i // MCOLS) * MP

    def tile75_rect(self, z):
        px, py = self.zoom_centre()
        tx, ty = self.tile_xy(self.meta["hero_seed"] - 1)
        return px + z * (tx - px), py + z * (ty - py), MT * z

    def _frame_edges(self, g, hud, te, a):
        """The panel's top edge (where the fire starts) and bottom edge (where it has to reach)."""
        a_b = a * (1 - smooth((te - (SHRINK[0] - 0.3)) / 0.3)) if te < SHRINK[0] else \
            a * smooth((te - END_T) / 0.3)                              # the border leaves before the zoom, returns after
        hud.set_source_rgba(1, 1, 1, 0.16 * a_b)
        hud.set_line_width(1.5)
        hud.rectangle(PX - 1, PY - 1, PS + 2, PS + 2)
        hud.stroke()
        for t0 in (F1_T[0], F2_KEYS[0][0]):
            if t0 - 0.15 <= te < t0 + 1.6:
                u = smooth((te - (t0 - 0.15)) / 0.15) * math.exp(-max(0.0, te - t0) / 0.6)
                g.set_source_rgba(*rgb(AMBER), a * u)
                g.set_line_width(5)
                g.move_to(PX, PY - 3)
                g.line_to(PX + PS, PY - 3)
                g.stroke()
        # where fire 1 got to: its furthest row, out of the 540 it had to cross
        t0 = F1_T[1] + 0.2
        if t0 <= te < REWIND[0] + 0.3:
            u = smooth((te - t0) / 0.45)
            v = a * (1 - smooth((te - REWIND[0]) / 0.3))
            y = PY + (self.deep1 + 1) * SQ
            hud.set_source_rgba(1, 1, 1, 0.75 * v)
            hud.set_line_width(2)
            hud.set_dash([7, 6])
            hud.move_to(PX, y)
            hud.line_to(PX + PS * u, y)
            hud.stroke()
            hud.set_dash([])
            x0, y0 = PX + (self.deep_col + 0.5) * SQ, PY + (self.deep1 + 0.5) * SQ
            g.set_source_rgba(*rgb(MAGENTA), v * u)
            g.set_line_width(2.5)
            g.new_sub_path()
            g.arc(x0, y0, 9, 0, 2 * math.pi)
            g.stroke()
            lab = f"FURTHEST: ROW {self.deep1 + 1} OF {L}"
            font(hud, "bold", 26)
            w = tracked_width(hud, lab, 0.06 * 26)
            va = v * smooth((te - (t0 + 0.25)) / 0.3)
            hud.set_source_rgba(0.02, 0.03, 0.07, 0.78 * va)
            rr(hud, 100 - 14, y + 14, w + 28, 44, 10)
            hud.fill()
            hud.set_source_rgba(1, 1, 1, 0.92 * va)
            show_tracked(hud, lab, 100, y + 45, 0.06 * 26)
        tb = self.T2[self.bottom]
        if tb <= te < tb + 1.5:
            u = math.exp(-(te - tb) / 0.45)
            g.set_source_rgba(*rgb(CYAN), a * u)
            g.set_line_width(6)
            g.move_to(PX, PY + PS + 3)
            g.line_to(PX + PS, PY + PS + 3)
            g.stroke()

    def _overlays(self, g, hud, f, te, a, col, alpha):
        """Ring and lens on the added tree, the cluster labels, the shortest burn path."""
        end = te >= END_T
        a_end = a * smooth((te - END_T) / 0.3) if end else 0.0
        # the path
        if te >= PATH_T[0] and (te < SHRINK[0] or end):
            if end:
                a_p, head = a_end, 1.0
            else:
                a_p = a * (1 - smooth((te - (SHRINK[0] - 0.25)) / 0.25))
                head = smooth((te - PATH_T[0]) / (PATH_T[1] - PATH_T[0]))
            self._path(g, te, a_p, head)
        # ring and lens
        if POP_T <= te < SHRINK[0] or end:
            if end:
                a_r = a_end
            else:
                a_r = a * (1 - smooth((te - (SHRINK[0] - 0.3)) / 0.3))
            u_pop = ease_out_back(min(1.0, (te - POP_T) / 0.3)) if not end else 1.0
            tx, ty = PX + (self.tc + 0.5) * SQ, PY + (self.tr + 0.5) * SQ
            pul = 1 + 0.12 * math.sin(2 * math.pi * te / 1.5)
            if not end and te < POP_T + 0.5:                          # the pop: a burst ring
                v = (te - POP_T) / 0.5
                g.set_source_rgba(*rgb(AMBER), a_r * (1 - v))
                g.set_line_width(3)
                g.new_sub_path()
                g.arc(tx, ty, 10 + 60 * v, 0, 2 * math.pi)
                g.stroke()
            for lw, c, al in ((6, (0, 0, 0), 0.5), (3, rgb(AMBER), 1.0)):
                hud.set_source_rgba(*c, al * a_r)
                hud.set_line_width(lw)
                hud.new_sub_path()
                hud.arc(tx, ty, 13 * pul * max(0.2, u_pop), 0, 2 * math.pi)
                hud.stroke()
            a_l = a_end if end else a * smooth((te - LENS_T[0]) / (LENS_T[1] - LENS_T[0])) * (
                1 - smooth((te - (SHRINK[0] - 0.3)) / 0.3))
            if a_l > 0:
                sc = 1.0 if end else 0.6 + 0.4 * ease_out_back(min(1.0, (te - LENS_T[0]) / (LENS_T[1] - LENS_T[0])))
                self._lens(g, hud, te, a_l, sc, col, alpha, tx, ty)
        # the cluster labels
        a_lab = a * smooth((te - (TINT_T[0] + 0.15)) / 0.35) * (1 - smooth((te - (F2_KEYS[0][0] + 0.15)) / 0.35))
        if a_lab > 0 and not end:
            m = self.meta["lens"]
            self._label(hud, 100, 948, f"{fmt(m['up_cluster'])} TREES", "burned last time", MAGENTA, a_lab)
            self._label(hud, 100, 1478, f"{fmt(m['down_right_cluster'])} TREES", "all the way to the bottom",
                        CYAN, a_lab)

    def _label(self, ctx, x, y, big, small, colr, a):
        font(ctx, "black", 36)
        w1 = ctx.text_extents(big).x_advance
        font(ctx, "bold", 24)
        w2 = ctx.text_extents(small).x_advance
        w = max(w1, w2)
        ctx.set_source_rgba(0.02, 0.03, 0.07, 0.78 * a)
        rr(ctx, x - 16, y - 40, w + 32, 84, 12)
        ctx.fill()
        ctx.set_source_rgba(*rgb(colr), 0.9 * a)
        ctx.rectangle(x - 16, y - 40, 5, 84)
        ctx.fill()
        font(ctx, "black", 36)
        ctx.set_source_rgba(*rgb(colr), a)
        ctx.move_to(x, y)
        ctx.show_text(big)
        font(ctx, "bold", 24)
        ctx.set_source_rgba(1, 1, 1, 0.85 * a)
        ctx.move_to(x, y + 32)
        ctx.show_text(small)

    def _path(self, g, te, a, head):
        if a <= 0:
            return
        xy = self.path_xy
        n = len(xy)
        k = max(2, int(round(head * n)))
        g.set_source_rgba(*rgb(CYAN), 0.8 * a)
        g.set_line_width(2.4)
        g.move_to(*xy[0])
        for p in xy[1:k]:
            g.line_to(*p)
        g.stroke()
        if head < 1:                                                  # the bright head while it draws
            x, y = xy[k - 1]
            g.set_source_rgba(*rgb(WHITE), a)
            g.new_sub_path()
            g.arc(x, y, 6, 0, 2 * math.pi)
            g.fill()
            return
        ph = (te / 1.5) % 1.0                                          # the travelling pulse, top to bottom
        c = ph * (n + 160) - 80
        i0, i1 = int(max(0, c - 70)), int(min(n, c + 70))
        if i1 - i0 > 1:
            g.set_source_rgba(*rgb("#DFFBFF"), a)
            g.set_line_width(4)
            g.move_to(*xy[i0])
            for p in xy[i0 + 1:i1]:
                g.line_to(*p)
            g.stroke()

    def _lens(self, g, hud, te, a, sc, col, alpha, tx, ty):
        lx, ly = LENS_C
        R = LENS_R * sc
        q = LENS_Q * sc
        # the callout
        ang = math.atan2(ty - ly, tx - lx)
        hud.set_source_rgba(*rgb(AMBER), 0.7 * a)
        hud.set_line_width(2)
        hud.move_to(lx + R * math.cos(ang), ly + R * math.sin(ang))
        hud.line_to(tx - 16 * math.cos(ang), ty - 16 * math.sin(ang))
        hud.stroke()
        hud.save()
        hud.new_sub_path()
        hud.arc(lx, ly, R, 0, 2 * math.pi)
        hud.set_source_rgba(*rgb("#060914"), 0.96 * a)
        hud.fill_preserve()
        hud.clip()
        h = LENS_N // 2 + 1
        for dr in range(-h, h + 1):
            for dc in range(-h, h + 1):
                r, c = self.tr + dr, self.tc + dc
                if not (0 <= r < L and 0 <= c < L):
                    continue
                s = r * L + c
                x0, y0 = lx + (dc - 0.5) * q + 2, ly + (dr - 0.5) * q + 2
                if alpha[s] <= 0:
                    hud.set_source_rgba(1, 1, 1, 0.05 * a)
                    rr(hud, x0, y0, q - 4, q - 4, 4)
                    hud.fill()
                    continue
                cc = linear_to_srgb(np.clip(col[s], 0, 1))
                hud.set_source_rgba(*cc, a)
                rr(hud, x0, y0, q - 4, q - 4, 4)
                hud.fill()
        # the shortest burn path through the lens, once it has been drawn
        a_path = a * (1.0 if te >= END_T else smooth((te - (PATH_T[0] + 0.2)) / 0.3) *
                      (1 - smooth((te - (SHRINK[0] - 0.3)) / 0.3)))
        if a_path > 0:
            pr, pc = self.path // L - self.tr, self.path % L - self.tc
            near = np.flatnonzero((np.abs(pr) <= h + 1) & (np.abs(pc) <= h + 1))
            hud.set_source_rgba(*rgb(CYAN), 0.95 * a_path)
            hud.set_line_width(5)
            for k, i in enumerate(near):
                x, y = lx + pc[i] * q, ly + pr[i] * q
                if k == 0 or near[k - 1] != i - 1:
                    hud.move_to(x, y)
                else:
                    hud.line_to(x, y)
            hud.stroke()
        # the added tree: filled amber from the moment it is planted (it is the bridge), except while it catches,
        # when it shows its own burn colours under the flash; and outlined
        pul = 1 + 0.08 * math.sin(2 * math.pi * te / 1.5)
        tcatch = self.T2[self.catch]
        if not (tcatch <= te < tcatch + 0.6):
            hud.set_source_rgba(*rgb(AMBER), a)
            e = q - 4
            rr(hud, lx - e / 2, ly - e / 2, e, e, 4)
            hud.fill()
        hud.set_source_rgba(*rgb(AMBER), a)
        hud.set_line_width(3)
        e = (q + 6) * pul
        rr(hud, lx - e / 2, ly - e / 2, e, e, 6)
        hud.stroke()
        # the catch: a flash when the fire reaches it
        if tcatch <= te < tcatch + 0.6:
            v = (te - tcatch) / 0.6
            import cairo
            pat = cairo.RadialGradient(lx, ly, 0, lx, ly, R)
            pat.add_color_stop_rgba(0, 1, 0.95, 0.8, 0.9 * a * (1 - v))
            pat.add_color_stop_rgba(0.35, 1, 0.75, 0.3, 0.35 * a * (1 - v))
            pat.add_color_stop_rgba(1, 1, 0.75, 0.3, 0)
            hud.set_source(pat)
            hud.paint()
        hud.restore()
        hud.set_source_rgba(*rgb(AMBER), 0.95 * a)
        hud.set_line_width(3)
        hud.new_sub_path()
        hud.arc(lx, ly, R, 0, 2 * math.pi)
        hud.stroke()
        font(hud, "black", 26)
        lab = f"TREE #{fmt(self.meta['nstar'])}"
        w = hud.text_extents(lab).x_advance
        hud.set_source_rgba(0.02, 0.03, 0.07, 0.7 * a)
        rr(hud, lx - w / 2 - 12, ly + R + 12, w + 24, 40, 10)
        hud.fill()
        hud.set_source_rgba(*rgb(AMBER), a)
        hud.move_to(lx - w / 2, ly + R + 42)
        hud.show_text(lab)

    # ------------------------------------------------------------ the mosaic of 1,000 forests

    def mosaic_layers(self, f, te):
        """Premultiplied linear RGBA (MH, MW, 4) and emission (MH, MW, 3) of the mosaic at frame f."""
        n = self.f_dial[f]
        dial_on = te >= DIAL_IN[0]
        k = (self.keys <= n).sum(1) - 1
        i75 = self.meta["hero_seed"] - 1
        if not dial_on:
            k[i75] = self.k75                                       # ours, as it ended: its own n*
        ar = np.arange(1000)
        b = self.tb[ar, k].astype(np.float32) / 255
        t = self.tt[ar, k].astype(np.float32) / 255
        if dial_on and f in self.up_te:
            age = te - self.up_te[f]                                # seconds since each tile last burned through
            cool = te - self.down_te[f]                             # ... and since it last dropped back
        else:
            age = np.full(1000, np.inf)
            cool = np.full(1000, np.inf)
        hot = np.clip(1 - (age - 4 / FPS) / 0.5, 0, 1) * (age >= 0)
        cb = self.c_tburn[None, :] + (lin("#FF9CC0") - self.c_tburn)[None, :] * (hot ** 1.5)[:, None]
        rgbt = b[..., None] * cb[:, None, None, :] + (t - b)[..., None] * self.c_ttree
        flash = np.where((age >= 0) & (age < 4 / FPS), 1 - np.minimum(age, 1.0) * FPS / 4, 0.0).astype(np.float32)
        tiles = np.concatenate([rgbt, t[..., None]], -1)                       # (1000, 22, 22, 4)
        em = np.zeros((1000, MT, MT, 3), np.float32)
        em += (flash[:, None, None, None] * 0.9) * lin("#FFF6E8")
        glint = (np.clip(1 - cool / 0.3, 0, 1) * (cool >= 0)).astype(np.float32)
        em += (glint[:, None, None, None] * 0.35) * lin("#9FEFFF")
        out = np.zeros((MROWS, MP, MCOLS, MP, 4), np.float32)
        out[:, :MT, :, :MT] = tiles.reshape(MROWS, MCOLS, MT, MT, 4).transpose(0, 2, 1, 3, 4)
        eo = np.zeros((MROWS, MP, MCOLS, MP, 3), np.float32)
        eo[:, :MT, :, :MT] = em.reshape(MROWS, MCOLS, MT, MT, 3).transpose(0, 2, 1, 3, 4)
        return out.reshape(MROWS * MP, MCOLS * MP, 4)[:MH, :MW], eo.reshape(MROWS * MP, MCOLS * MP, 3)[:MH, :MW]

    def _mosaic(self, lin_img, emis, g, hud, f, te):
        z = self.zoom(te) if (te < SHRINK[1] or te >= EXPAND[0]) else 1.0
        i75 = self.meta["hero_seed"] - 1
        rgba, em = self.mosaic_layers(f, te)
        # how much of the mosaic shows: tile 75 alone while zoomed in, then everything
        a_others = smooth((te - MOS_IN[0]) / (MOS_IN[1] - MOS_IN[0])) * \
            (1 - smooth((te - OTHERS_OUT[0]) / (OTHERS_OUT[1] - OTHERS_OUT[0])))
        a75 = 1 - smooth((z - 2.2) / 1.5)
        mask = np.full((MH, MW, 1), a_others, np.float32)
        tx, ty = self.tile_xy(i75)
        mask[ty - MY0:ty - MY0 + MT, tx - MX0:tx - MX0 + MT] = a75
        rgba = rgba * mask
        em = em * mask
        if z > 1.0005:
            px, py = self.zoom_centre()
            M = np.array([[z, 0, px + z * (MX0 - px)], [0, z, py + z * (MY0 - py)]], np.float32)
            big = cv2.warpAffine(np.concatenate([rgba, em], -1), M, (W, H), flags=cv2.INTER_LINEAR)
            lin_img *= 1 - big[..., 3:4]
            lin_img += big[..., :3]
            emis += big[..., 4:7]
        else:
            reg = lin_img[MY0:MY0 + MH, MX0:MX0 + MW]
            reg *= 1 - rgba[..., 3:4]
            reg += rgba[..., :3]
            emis[MY0:MY0 + MH, MX0:MX0 + MW] += em
        a_in = smooth((te - MOS_IN[0]) / 0.5)
        a_ui = a_in * (1 - smooth((te - UI_OUT[0]) / (UI_OUT[1] - UI_OUT[0])))
        # ours: an amber ring around tile 75, which follows the tile through the zoom (fading as it grows)
        a_ring = a_in * (1 - smooth((z - 1.3) / 2.0)) if te >= EXPAND[0] else a_in
        if a_ring > 0:
            rx, ry, rs = self.tile75_rect(z)
            pul = 1 + 0.1 * math.sin(2 * math.pi * te / 1.5)
            for lw, c, al in ((6, (0, 0, 0), 0.6), (3, rgb(AMBER), 1.0)):
                hud.set_source_rgba(*c, al * a_ring)
                hud.set_line_width(lw)
                e = 8 * pul
                rr(hud, rx - e, ry - e, rs + 2 * e, rs + 2 * e, 6)
                hud.stroke()
        a_ours = a_ui * max(0.0, 1 - (z - 1) / 0.5)                     # the label points at the tile's home spot
        if a_ours > 0:
            font(hud, "black", 26)
            lab = "OURS"
            w = hud.text_extents(lab).x_advance
            bx = tx + MT / 2 - w / 2
            hud.set_source_rgba(*rgb(AMBER), 0.8 * a_ours)
            hud.set_line_width(2)
            hud.move_to(tx + MT / 2, 650)
            hud.line_to(tx + MT / 2, ty - 9)
            hud.stroke()
            hud.set_source_rgba(0.02, 0.03, 0.07, 0.75 * a_ours)
            rr(hud, bx - 10, 614, w + 20, 36, 8)
            hud.fill()
            hud.set_source_rgba(*rgb(AMBER), a_ours)
            hud.move_to(bx, 642)
            hud.show_text(lab)
        if a_ui <= 0:
            return
        self._dial(g, hud, f, te, a_ui * smooth((te - DIAL_IN[0]) / (DIAL_IN[1] - DIAL_IN[0])))

    def px_of(self, p):
        return DLX0 + (p - P0) / (P1 - P0) * (DLX1 - DLX0)

    def _dial(self, g, hud, f, te, a):
        if a <= 0:
            return
        mo = self.meta["mosaic"]
        n = self.f_dial[f]
        p_now = n / NSQ * 100
        x_now = self.px_of(p_now)
        # the curve: forests burned through, against the share of squares with trees
        ps = np.arange(5700, 6101) / 100
        cnt = np.searchsorted(self.ns_sorted, np.round(ps / 100 * NSQ).astype(np.int64), side="right")
        p_max = P1 if te >= DIAL_KEYS[-1][0] else p_now                # once drawn, the curve stays
        keep = ps <= p_max + 1e-9
        ybase = DLY - 14
        if keep.sum() > 1:
            xs = self.px_of(ps[keep])
            ys = ybase - cnt[keep] / 1000 * CURVE_H
            g.set_source_rgba(*rgb(MAGENTA), 0.9 * a)
            g.set_line_width(3)
            g.move_to(xs[0], ys[0])
            for x, y in zip(xs[1:], ys[1:]):
                g.line_to(x, y)
            g.stroke()
        hud.set_source_rgba(1, 1, 1, 0.12 * a)
        hud.set_line_width(1)
        hud.set_dash([4, 6])
        hud.move_to(DLX0, ybase - CURVE_H)
        hud.line_to(DLX1, ybase - CURVE_H)
        hud.stroke()
        hud.set_dash([])
        font(hud, "bold", 22)
        hud.set_source_rgba(1, 1, 1, 0.45 * a)
        show_tracked(hud, "ALL 1,000", DLX0, ybase - CURVE_H - 10, 0.08 * 22)
        # the dial itself
        hud.set_source_rgba(*rgb(AMBER), 0.85 * a)
        hud.set_line_width(2)
        hud.move_to(DLX0, DLY)
        hud.line_to(DLX1, DLY)
        hud.stroke()
        glow93 = smooth((te - (DIAL_BACK[1] - 0.25)) / 0.5)
        for p in (57, 58, 59, 59.3, 60, 61):
            x = self.px_of(p)
            special = p == 59.3
            hud.set_source_rgba(*rgb(AMBER), (0.9 if special else 0.7) * a)
            hud.set_line_width(2)
            hud.move_to(x, DLY - (10 if not special else 16))
            hud.line_to(x, DLY + 10)
            hud.stroke()
            if special:
                continue
            font(hud, "bold", 24)
            lab = f"{p}%"
            w = hud.text_extents(lab).x_advance
            hud.set_source_rgba(1, 1, 1, 0.75 * a)
            hud.move_to(x - w / 2, DLY + 40)
            hud.show_text(lab)
        if glow93 > 0:
            x = self.px_of(self.half)
            pul = 0.78 + 0.22 * math.cos(2 * math.pi * (te - DIAL_BACK[1]) / 1.6)      # a slow pulse while it holds
            g.set_source_rgba(*rgb(AMBER), a * glow93 * pul)
            g.set_line_width(3)
            g.move_to(x, DLY + 12)
            g.line_to(x, ybase - CURVE_H - 4)
            g.stroke()
            # half of the 1,000: a dashed guide at 500 that meets the curve at the marker
            yh = ybase - 0.5 * CURVE_H
            hud.set_source_rgba(1, 1, 1, 0.4 * a * glow93)
            hud.set_line_width(1.5)
            hud.set_dash([5, 5])
            hud.move_to(DLX0, yh)
            hud.line_to(x - 4, yh)
            hud.stroke()
            hud.set_dash([])
            font(hud, "bold", 22)
            hud.set_source_rgba(1, 1, 1, 0.6 * a * glow93)
            show_tracked(hud, "HALF", DLX0, yh - 9, 0.08 * 22)
            font(hud, "black", 28)
            lab = f"{self.half:.1f}%"
            w = hud.text_extents(lab).x_advance
            hud.set_source_rgba(*rgb(AMBER), a * glow93)
            hud.move_to(x - w / 2, DLY + 72)
            hud.show_text(lab)
        # the knob, and where it sits on the curve
        g.set_source_rgba(*rgb(AMBER), a)
        g.new_sub_path()
        g.arc(x_now, DLY, 9, 0, 2 * math.pi)
        g.fill()
        if te >= DIAL_KEYS[0][0]:
            yc = ybase - self.f_through[f] / 1000 * CURVE_H
            g.set_source_rgba(*rgb("#FFD6E4"), a)
            g.new_sub_path()
            g.arc(x_now, yc, 6, 0, 2 * math.pi)
            g.fill()
            hud.set_source_rgba(1, 1, 1, 0.25 * a)
            hud.set_line_width(1.5)
            hud.set_dash([3, 4])
            hud.move_to(x_now, yc + 7)
            hud.line_to(x_now, DLY - 10)
            hud.stroke()
            hud.set_dash([])
        # the first and last forests to tip
        a_fl = a * smooth((te - (DIAL_KEYS[-1][0] + 0.05)) / 0.5)
        if a_fl > 0:
            for key, al in (("earliest", "left"), ("latest", "right")):
                e = mo[key]
                i = e["seed"] - 1
                tx, ty = self.tile_xy(i)
                hud.set_source_rgba(*rgb(WHITE), 0.9 * a_fl)
                hud.set_line_width(2.5)
                rr(hud, tx - 4, ty - 4, MT + 8, MT + 8, 5)
                hud.stroke()
                x = self.px_of(e["density"] * 100)
                y = ybase - (1 if key == "earliest" else 999) / 1000 * CURVE_H
                font(hud, "bold", 22)
                lab = f"{'FIRST' if key == 'earliest' else 'LAST'}: {100 * e['density']:.2f}%"
                w = tracked_width(hud, lab, 0.06 * 22)
                hud.set_source_rgba(1, 1, 1, 0.9 * a_fl)
                if al == "right":                                   # under the plateau, clear of the rise
                    lx, ly = min(x - w / 2, 900 - w), y + 44
                else:
                    lx, ly = x + 10, y - 16
                show_tracked(hud, lab, lx, ly, 0.06 * 22)
                hud.new_sub_path()
                hud.arc(x, y, 4, 0, 2 * math.pi)
                hud.fill()

    # ------------------------------------------------------------ the HUD

    def _hud(self, ctx, f, te, a):
        """The HUD is always on. Its sets of values hand over by crossfading (see _hud_mix): end state -> toy forest
        over HUD_TOY (real time, across the wipe), toy -> big forest over HUD_PULL, hero -> dial over HUD_MOS and
        dial -> end state over HUD_HERO."""
        t = f / FPS
        if te >= DUR:                                                   # the end state continuing after the seam
            v = smooth((t - HUD_TOY[0]) / (HUD_TOY[1] - HUD_TOY[0]))
            self._hud_mix(ctx, self._hero_cols(f, te), self._toy_cols(t), v)
        elif te < HUD_PULL[1]:
            v = smooth((te - HUD_PULL[0]) / (HUD_PULL[1] - HUD_PULL[0]))
            self._hud_mix(ctx, self._toy_cols(te), self._hero_cols(f, te), v)
        elif te < HUD_MOS[1]:
            v = smooth((te - HUD_MOS[0]) / (HUD_MOS[1] - HUD_MOS[0]))
            self._hud_mix(ctx, self._hero_cols(f, te), self._dial_cols(f, te), v)
        elif te < HUD_HERO[1]:
            v = smooth((te - HUD_HERO[0]) / (HUD_HERO[1] - HUD_HERO[0]))
            self._hud_mix(ctx, self._dial_cols(f, te), self._hero_cols(f, te), v)
        else:
            self._hud_mix(ctx, self._hero_cols(f, te))

    def _toy_cols(self, te):
        m = self.meta
        s = math.floor((te - DEMO_LIT) * FPS / DEMO_SPF + 1e-6) if te >= DEMO_LIT else -1
        st = self.demo_step
        burned = int(((st >= 0) & (st <= s)).sum())
        dead = s > m["demo"]["last_step"]
        return [("TREES", fmt(m["demo"]["trees"]), f"OF {m['demo']['cells']} SQUARES", WHITE),
                ("BURNED", fmt(burned), None, MAGENTA),
                ("REACHED BOTTOM", "NO" if dead else "–", f"OUT AT STEP {m['demo']['last_step']}" if dead else
                 (f"STEP {s}" if s >= 0 else None), CYAN)]

    def _hero_cols(self, f, te):
        second = te >= F2_KEYS[0][0]
        if second:                                                      # fire 2, and the end state (its last step)
            s = self.f_s2[f]
            trees = self.n2
            burned = int(self.cum2[s]) if s >= 0 else 0
            reached = s >= self.bottom
            r_val = "YES" if reached else "–"
            r_sub = f"AT STEP {fmt(self.bottom)}" if reached else (f"STEP {fmt(s)}" if s >= 0 else None)
        else:
            if te < REWIND[0]:
                s = self.f_s1[f]
            elif te < REWIND[1] + 0.05:
                s = self.f_rew[f]
            else:
                s = -1
            trees = self.n2 if te >= POP_T else self.n1
            burned = int(self.cum1[s]) if s >= 0 else 0
            out = REWIND[0] > te >= F1_T[1]
            r_val = "NO" if out else "–"
            r_sub = f"OUT AT STEP {self.last1}" if out else (f"STEP {fmt(s)}" if s >= 0 and te < REWIND[0] else None)
        share = f"{100 * burned / trees:.1f}% OF TREES"
        return [("TREES", fmt(trees), None, AMBER if (te >= POP_T and not second) else WHITE),
                ("BURNED", fmt(burned), share, MAGENTA),
                ("REACHED BOTTOM", r_val, r_sub, CYAN)]

    def _dial_cols(self, f, te):
        m = self.meta
        n = self.f_dial[f]
        # on our exact tipping count the dial's 59.78% is n* = 174,309 trees (round(59.78% * squares) would be
        # 174,318, where one more forest has tipped): say so under the value
        ours = (n == m["nstar"]) and te >= self.t_land
        note = (f"TREE #{fmt(n)}", AMBER, smooth((te - self.t_land) / 0.3)) if ours else None
        return [("TREES", f"{100 * n / NSQ:.2f}%", note, WHITE),
                ("BURNED THROUGH", fmt(self.f_through[f]), "OF 1,000 FORESTS", MAGENTA),
                ("OURS TIPPED AT", f"{100 * m['tip_density']:.2f}%", None, AMBER)]

    # one HUD column: a tracked caps label at y 470, the fixed-cell value at y 542 and a small note at y 584; column 2
    # is right aligned at x 910. A note is a string, or (text, colour, alpha).
    def _hud_label(self, ctx, k, lab, dy=0.0):
        if not lab:
            return
        font(ctx, "bold", 22)
        ctx.set_source_rgba(1, 1, 1, 0.55)
        w = tracked_width(ctx, lab, 0.14 * 22)
        show_tracked(ctx, lab, HUD_X[k] - w if k == 2 else HUD_X[k], 470 + dy, 0.14 * 22)

    def _hud_value(self, ctx, k, val, colr, dy=0.0):
        if not val:
            return
        font(ctx, "dbold", 64)
        ctx.set_source_rgba(*rgb(colr), 1.0)
        w = cells_width(ctx, val, HUD_CELLS)
        show_cells(ctx, val, HUD_X[k] - w if k == 2 else HUD_X[k], 542 + dy, HUD_CELLS)

    def _hud_note(self, ctx, k, sub, dy=0.0):
        if not sub:
            return
        text, c_sub, a_sub = (sub, None, 1.0) if isinstance(sub, str) else sub
        font(ctx, "bold", 22)
        if c_sub is None:
            ctx.set_source_rgba(1, 1, 1, 0.7)
        else:
            ctx.set_source_rgba(*rgb(c_sub), a_sub)
        w = tracked_width(ctx, text, 0.06 * 22)
        show_tracked(ctx, text, HUD_X[k] - w if k == 2 else HUD_X[k], 584 + dy, 0.06 * 22)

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

    def _hud_mix(self, ctx, A, B=None, v=0.0):
        """Draw the HUD columns A, flipping over to B by v (0..1). Whatever A and B share stays still; each changed
        label, value or note rolls up inside its own band, so the HUD never blinks or empties."""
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
                self._roll(ctx, 448, 478, lambda dy: self._hud_label(ctx, k, la, dy),
                           lambda dy: self._hud_label(ctx, k, lb, dy), e)
            if (va, ca) == (vb, cb):
                self._hud_value(ctx, k, va, ca)
            else:
                self._roll(ctx, 490, 558, lambda dy: self._hud_value(ctx, k, va, ca, dy),
                           lambda dy: self._hud_value(ctx, k, vb, cb, dy), e)
            if sa == sb:
                self._hud_note(ctx, k, sa)
            else:
                self._roll(ctx, 562, 592, lambda dy: self._hud_note(ctx, k, sa, dy),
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
                grgb, ga = surf_rgba(gsurf)
                gl = cv2.GaussianBlur(ga[band], (0, 0), 12) * 1.1 * alpha
                img[band] += gl[..., None] * np.array(rgb(AMBER), np.float32)
            sh = np.roll(cv2.GaussianBlur(a_band, (0, 0), 10) * 0.65 * alpha, 3, axis=0)
            img[band] *= (1 - sh)[..., None]
            img[band] *= (1 - a_band * alpha)[..., None]
            img[band] += trgb[band] * alpha
        np.clip(img, 0, 1, out=img)


def rr(ctx, x, y, w, h, r):
    """Rounded rectangle path."""
    r = min(r, w / 2, h / 2)
    ctx.new_sub_path()
    ctx.arc(x + w - r, y + r, r, -math.pi / 2, 0)
    ctx.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
    ctx.arc(x + r, y + h - r, r, math.pi / 2, math.pi)
    ctx.arc(x + r, y + r, r, math.pi, 3 * math.pi / 2)
    ctx.close_path()
