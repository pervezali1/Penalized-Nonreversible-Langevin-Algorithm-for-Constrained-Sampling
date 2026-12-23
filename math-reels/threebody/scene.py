"""Burrau's three suns, computed. Masses 3, 4 and 5 start at rest on a 3-4-5 triangle; the hero universe dances,
makes 20 close passes (one 0.0004 apart) and throws out sun 3 at t = 62.4, leaving 4 and 5 as a tight pair. A twin
started 0.0001 to the right rides along, peels away near t = 40 and throws out sun 4. Then the fate map: 540 x 450
starting spots for sun 3, each run twice (fictitious steps 0.1 and 0.05), coloured only where both runs throw out the
same sun and both keep energy to 1e-4; white where they disagree or drift, navy where a run is still bound at t = 300.
A x3 zoom into a ring edge and our start's own block. The end state is the dimmed map with the hero dance replaying
on top; the first 2.9 s continue it.
    frame(f) -> uint8 1080x1920 RGB"""

import json
import math
import os
import sys

import cairo
import cv2
import numpy as np
from scipy.interpolate import PchipInterpolator

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from textkit import (H, W, cells_width, ease_out_cubic, font, layer,  # noqa: E402
                     linear_to_srgb, over, rgb, show_cells, show_tracked, smooth, srgb_to_linear,
                     surf_rgba, tracked_width)

FPS, N_FRAMES = 60, 1800
DUR = N_FRAMES / FPS
WIPE = (2.4, 2.9)
CYAN, MAGENTA, AMBER, WHITE = "#2EE6FF", "#FF3D7F", "#FFC94D", "#F5F7FF"
SLATE, NAVY = "#7C88B5", "#101528"
SUN_COL = (CYAN, MAGENTA, AMBER)                  # suns 3, 4 and 5
CX = 470
MAX_TEXT_W = 820
AX, AY = 540.0, 1100.0                            # where the camera's centre sits on screen
MAP_Y0, MAP_Y1 = 650, 1550                        # the map: 540 x 450 universes at 2 x 2 px
DIG = {**{str(c): 42 for c in range(10)}, ",": 17, ".": 17, "%": 50}     # HUD value cells at size 64
MASK = (615.0, 680.0)                             # the dance fades out above this band (headline and HUD)

# ---- the timeline (loop seconds; the first 2.9 s continue the end state)
CLOCK1 = ((2.9, 0.0), (4.2, 0.0), (5.55, 14.8), (6.15, 16.9), (8.85, 61.9), (9.65, 63.5), (11.55, 80.0))
X_NUDGE = (11.55, 11.72, 11.9)                    # the ejection fades out; the two runs fade in at hero time 30
CLOCK2 = ((11.9, 30.0), (12.3, 40.0), (13.35, 56.0), (13.75, 57.5), (14.55, 63.2), (15.4, 64.0))
PULL = (14.6, 15.4)                               # the camera pulls back to the map window and the dance fades
REVEAL = (15.2, 17.95)                            # the map develops by pass-A ejection time, t = 1.5 -> 300
T_REV0 = 1.5
LEGEND = ((18.1, 19.2), (19.2, 20.3), (20.3, 21.45))   # the classes light in turn: colour, white, navy
ZOOM_IN = (21.5, 22.4)                            # x 3 into the ring edge above the pair (6 px per universe)
PAN = (22.4, 24.4)                                # then 1 px per frame toward our start (20 universes)
ZOOM_9 = (24.4, 25.0)                             # x 9 onto our start's block (18 px per universe)
START_FX = (25.0, 26.9)                           # our start's marker, its 5 x 5 block, the '+0.0001' label
ZOOM_OUT = (26.9, 27.6)                           # back out to the whole map, dimming to 45%
END_T0 = 27.4                                     # the hero dance replays from hero time 0 ...
REPLAY_V = 10.0                                   # ... at 10 time units per second, on absolute time
DIM = 0.45
TRAIL_S = 1.2
S_DANCE, C_DANCE = 108.0, (0.07, -0.62)           # the dance camera: px per unit and world centre
C_ESC = (84.0, 0.83, 2.7)                         # framing sun 3 and the pair at the moment of the ejection
C_GHOST = (92.0, 1.1, 0.4)                        # framing the twin's ejection of sun 4
ZOOM_A = (327.5, 104.5, 3)                        # x 3 window centre (column, row): 180 x 150 universes
ZOOM_C = (327.5, 70.5, 9)                         # x 9 window centre: 60 x 50 universes, our start's block in it
PAN_PX = 120

HUD_HOOK = (2.45, 2.75)                           # (real time) end-state HUD -> the setup's
HUD_NUDGE = (11.55, 11.85)
HUD_MAP = (15.55, 15.85)                          # after the nudge headline has gone
HUD_ZOOM = (21.9, 22.2)
HUD_START = (24.6, 24.9)
HUD_END = (27.05, 27.35)
REV_NOTE_OUT = (18.0, 18.3)                       # the reveal clock's note leaves as the legend starts
ROLL_EVENT = 0.15                                 # a headline waits this long after the HUD event it states
ROLL_FRAMES = 5                                   # an in-place value roll at an event (a new closest pass, an escape)
TAG_X_MAX = 940.0                                 # an OUT tag fades once its sun is past here (or off the map area)
TAG_HOLD = 0.55                                   # ... but not before it has marked the exit for this long


def lin(h):
    return np.array(srgb_to_linear(rgb(h)), np.float32)


def fmt(n):
    return f"{n:,}"


def pct_half_up(n, d):
    return (200 * n + d) // (2 * d)


_DITHER = []


def dither_fixed(img):
    """textkit.dither(img, 0) for every frame: one fixed noise pattern, so whatever does not move stays identical from
    frame to frame (no temporal noise for the encoder to chase on the static map, and the loop's last and first frames
    differ only where something moves)."""
    if not _DITHER:
        rng = np.random.default_rng(0)
        _DITHER.append((rng.random(img.shape[:2] + (1,), np.float32) + rng.random(img.shape[:2] + (1,), np.float32)
                        - 1) / 255)
    return np.clip((img + _DITHER[0]) * 255 + 0.5, 0, 255).astype(np.uint8)


def t1(x):
    """A time as the HUD shows it: floored to 0.1, like the clocks (so a note never runs ahead of a clock)."""
    return f"{math.floor(x * 10 + 1e-7) / 10:.1f}"


def t_rev_str(q):
    """The reveal clock's display: 0.1 below 100, whole numbers above (the clock is quantised to exactly this)."""
    return f"{q:.1f}" if q < 100 else f"{q:.0f}"


def cam_lerp(c0, c1, u):
    s = math.exp(math.log(c0[0]) + (math.log(c1[0]) - math.log(c0[0])) * u)
    return (s, c0[1] + (c1[1] - c0[1]) * u, c0[2] + (c1[2] - c0[2]) * u)


def cam_zoom(c0, c1, u, target):
    """From camera c0 to c1, scaling exponentially while the target point moves on a straight screen path."""
    s = math.exp(math.log(c0[0]) + (math.log(c1[0]) - math.log(c0[0])) * u)
    x0, y0 = AX + (target[0] - c0[1]) * c0[0], AY - (target[1] - c0[2]) * c0[0]
    x1, y1 = AX + (target[0] - c1[1]) * c1[0], AY - (target[1] - c1[2]) * c1[0]
    xs, ys = x0 + (x1 - x0) * u, y0 + (y1 - y0) * u
    return (s, target[0] - (xs - AX) / s, target[1] + (ys - AY) / s)


def to_screen(cam, x, y):
    s, cx, cy = cam
    return AX + (np.asarray(x) - cx) * s, AY - (np.asarray(y) - cy) * s


class Clock:
    """Hero time as a monotone (PCHIP) function of loop time, and its inverse."""

    def __init__(self, keys):
        te, h = np.array(keys, float).T
        self.f = PchipInterpolator(te, h)
        self.t0, self.t1, self.h0, self.h1 = te[0], te[-1], h[0], h[-1]
        g = np.linspace(self.t0, self.t1, int((self.t1 - self.t0) * 4000) + 1)
        hg = self.f(g)
        assert np.all(np.diff(hg) >= -1e-12)
        self.g, self.hg = g, np.maximum.accumulate(hg) + np.arange(len(g)) * 1e-12

    def __call__(self, te):
        if te <= self.t0:
            return float(self.h0)
        if te >= self.t1:
            return float(self.h1)
        return float(self.f(te))

    def inv(self, h):
        return np.interp(h, self.hg, self.g)


def rr(ctx, x, y, w, h, r):
    r = min(r, w / 2, h / 2)
    ctx.new_sub_path()
    ctx.arc(x + w - r, y + r, r, -math.pi / 2, 0)
    ctx.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
    ctx.arc(x + r, y + h - r, r, math.pi / 2, math.pi)
    ctx.arc(x + r, y + r, r, math.pi, 3 * math.pi / 2)
    ctx.close_path()


class Scene:
    def __init__(self, data_path):
        d = np.load(data_path)
        with open(data_path.replace(".npz", ".json")) as fh:
            self.meta = m = json.load(fh)
        mp = self.meta["map"]
        assert not m["dev"] or "dev" in data_path
        self.mass = m["masses"]
        assert self.mass == [3.0, 4.0, 5.0] and m["start"] == [[1.0, 3.0], [-2.0, -1.0], [1.0, -1.0]]
        self.start = np.array(m["start"])
        # each sun sits opposite the side of its own length (the screen labels the sides 3, 4 and 5)
        self.sides = [float(np.hypot(*(self.start[(k + 1) % 3] - self.start[(k + 2) % 3]))) for k in range(3)]
        assert self.sides == [3.0, 4.0, 5.0]
        self.radius = [13.0 * (mm / 5.0) ** (1 / 3) for mm in self.mass]          # 11.0, 12.1, 13.0 px
        # ---- the two traces (t, x3, y3, x4, y4, x5, y5, then velocities)
        self.H, self.N = d["hero"], d["nudged"]
        for tr in (self.H, self.N):
            assert np.all(np.diff(tr[:, 0]) > 0) and tr[0, 0] == 0.0 and tr[-1, 0] >= m["hero_t_end"]
        hero, nud = m["hero"], m["nudged"]
        self.t_esc, self.t_esc_n = hero["escape"]["t"], nud["escape"]["t"]
        assert hero["escape"]["sun"] == 3 and nud["escape"]["sun"] == 4
        assert self.N[0, 1] - self.H[0, 1] == m["nudge"] == 1e-4 or abs(self.N[0, 1] - self.H[0, 1] - 1e-4) < 1e-15
        self.close = [(c["t"], c["pair"], c["d"]) for c in hero["close"]]
        assert len(self.close) == hero["n_close"] == 40
        assert sum(c[0] <= self.t_esc for c in self.close) == hero["n_close_before_escape"] == 20
        assert f"{hero['closest']['d']:.4f}" == "0.0004" and f"{hero['closest']['t']:.2f}" == "15.83"
        assert all(c[2] < m["close_below"] == 0.1 for c in self.close)
        # the pair's osculating eccentricity at every stored step after the ejection rounds to the HUD's 0.989
        k0 = np.searchsorted(self.H[:, 0], self.t_esc)
        q, v = self.H[k0:, 3:7], self.H[k0:, 9:13]
        rel, vel = q[:, 2:4] - q[:, 0:2], v[:, 2:4] - v[:, 0:2]
        mu = self.mass[1] + self.mass[2]
        en = 0.5 * np.sum(vel ** 2, 1) - mu / np.hypot(rel[:, 0], rel[:, 1])
        hz = rel[:, 0] * vel[:, 1] - rel[:, 1] * vel[:, 0]
        ecc = np.sqrt(1 + 2 * en * hz ** 2 / mu ** 2)
        assert {f"{e:.3f}" for e in ecc} == {"0.989"} and f"{hero['pair']['e']:.3f}" == "0.989"
        self.e_pair = f"{hero['pair']['e']:.3f}"
        assert hero["pair"]["suns"] == [4, 5]
        # half the hero's step: the same suns are thrown out
        st = m["steps"]
        assert st["hero"]["0.005"]["sun"] == 3 and st["nudged"]["0.005"]["sun"] == 4
        # ---- clocks and their events
        self.c1, self.c2 = Clock(CLOCK1), Clock(CLOCK2)
        self.te_near = float(self.c1.inv(hero["closest"]["t"]))
        self.te_esc1 = float(self.c1.inv(self.t_esc))
        self.te_ghost = float(self.c2.inv(self.t_esc_n))
        self.te_esc2 = float(self.c2.inv(self.t_esc))
        assert self.c2(PULL[0]) > self.t_esc + 0.5 and self.c1(CLOCK1[-1][0]) == 80.0
        assert self.c2(X_NUDGE[2]) == 30.0 and m["split"]["0.05"] > 40.0      # identical to the eye until t = 40
        # the CLOSEST cell's running minimum during the dance: the whole list the screen shows, and where it rolls
        seq = []
        for tp, pair, dd in self.close:
            if tp <= self.t_esc and (not seq or dd < seq[-1][2]):
                seq.append((f"{dd:.4f}", f"SUNS {pair[0]} + {pair[1]} AT t = {t1(tp)}", dd, tp))
        assert [s[:2] for s in seq] == [("0.0097", "SUNS 4 + 5 AT t = 1.8"), ("0.0085", "SUNS 4 + 5 AT t = 8.7"),
                                        ("0.0004", "SUNS 4 + 5 AT t = 15.8")]
        self.closest_rolls = [s[3] for s in seq]
        assert t1(self.t_esc) == "62.4" and t1(self.t_esc_n) == "56.3"
        # each event roll starts on exactly the frame on which its counter ticks or its cell changes
        for clock, tp in [(self.c1, tp) for tp in self.closest_rolls + [self.t_esc]] + [(self.c2, self.t_esc_n)]:
            f0 = math.ceil(float(clock.inv(tp)) * FPS - 1e-9)
            assert clock((f0 - 1) / FPS) < tp <= clock(f0 / FPS), tp
        # when each OUT tag's sun leaves the picture: the tag fades out then instead of floating on its own
        self.tag_leave = {"dance": self._leave_time("dance", 0, self.te_esc1),
                          "nudge": self._leave_time("nudge", 0, self.te_esc2),
                          "ghost": self._leave_time("ghost", 1, self.te_ghost)}
        # ---- the map
        self.cls = d["cls"]
        self.tA = d["tA"].astype(np.float64)
        self.NY, self.NX = self.cls.shape
        assert (self.NX, self.NY) == (mp["nx"], mp["ny"]) == (540, 450) and self.NX * self.NY == mp["universes"]
        self.dxy = mp["cell"]
        assert abs(self.dxy - 14 / 539) < 1e-15 and 2 / self.dxy - 77.0 < 1e-9
        self.x_lo, self.y_top = mp["x_lo"], mp["y_top"]
        xs, ys = d["xs"], d["ys"]
        assert abs(xs[0] - self.x_lo) < 1e-12 and abs(ys[0] - self.y_top) < 1e-12
        assert abs(ys[-1] - mp["y_bottom"]) < 1e-12
        self.s_map = 2.0 / self.dxy
        self.cam_map = (self.s_map, self.x_lo + 269.5 * self.dxy, self.y_top - 224.5 * self.dxy)
        counts = [int(np.sum(self.cls == k)) for k in range(5)]
        assert counts == mp["counts"] and sum(counts) == 243_000
        self.counts = counts
        self.pct = [pct_half_up(c, 243_000) for c in counts]
        assert self.pct == mp["pct_int"] == [45, 14, 3, 18, 20] and sum(self.pct) == 100
        self.called = sum(counts[:3])
        assert self.called == mp["called"] and pct_half_up(self.called, 243_000) == sum(self.pct[:3]) == 62
        ag = mp["agree"]
        self.agree = [pct_half_up(ag["quick_same_n"], ag["quick_n"]), pct_half_up(ag["slow_same_n"], ag["slow_n"])]
        assert self.agree == mp["agree_int"] and ag["quick_t"] == 30.0
        # (recount the agreement rates from the arrays)
        wA, wB, tA = d["wA"], d["wB"], self.tA
        both = (wA >= 0) & (wB >= 0)
        qk, sl = both & (tA < ag["quick_t"]), both & (tA >= ag["quick_t"])
        assert int(qk.sum()) == ag["quick_n"] and int(np.sum(wA[qk] == wB[qk])) == ag["quick_same_n"]
        assert int(sl.sum()) == ag["slow_n"] and int(np.sum(wA[sl] == wB[sl])) == ag["slow_same_n"]
        self.t_max = mp["t_max"]
        # a run stops at its first step past t = 300, so an ejection can land just past it (one universe does)
        assert self.t_max == 300.0 and np.all(tA[self.cls < 4] < self.t_max + 0.01) and tA.min() > T_REV0
        # our start: the block it falls in (both the original and the nudged start), and its 5 x 5 neighbourhood
        sc = mp["start_cell"]
        self.ci, self.cj = sc["col"], sc["row"]
        for x0 in (1.0, 1.0 + m["nudge"]):
            assert abs(xs[self.ci] - x0) <= self.dxy / 2 and abs(ys[self.cj] - 3.0) <= self.dxy / 2
        blk = self.cls[self.cj - 2:self.cj + 3, self.ci - 2:self.ci + 3]
        assert [int(np.sum(blk == k)) for k in range(5)] == mp["block5"]
        assert sum(1 for k in range(3) if np.any(blk == k)) >= 2          # different suns are thrown out nearby
        self.ratio = self.dxy / m["nudge"]
        assert f"{self.dxy:.3f}" == "0.026" and round(self.ratio) == 260
        # colours: by the agreed sun, brighter for quicker ejections; white for can't call; navy for still dancing
        b = np.clip(1 - np.log(np.maximum(tA, 1.0)) / math.log(self.t_max), 0, 1).astype(np.float32)
        self.navy = lin(NAVY)
        base = np.empty((self.NY, self.NX, 3), np.float32)
        base[:] = self.navy
        emit = np.zeros_like(base)
        for k in range(3):
            sel = self.cls == k
            base[sel] = lin(SUN_COL[k]) * (0.2 + 0.8 * b[sel])[:, None]
            emit[sel] = lin(SUN_COL[k]) * (np.clip((b[sel] - 0.5) / 0.5, 0, 1) ** 1.5 * 0.55)[:, None]
        base[self.cls == 3] = lin(WHITE) * 0.25
        self.base, self.emit = base, emit
        self.flash_c = np.where((self.cls == 3)[..., None], lin(WHITE)[None, None], base / np.maximum(
            base.max(axis=2, keepdims=True), 1e-3)).astype(np.float32)
        # the reveal: a universe lights when the reveal clock (quantised to exactly what its note shows) reaches its
        # first run's ejection time; the one universe that met the test on the step crossing t = 300 lights at 300
        self.t_lit = np.where(self.cls < 4, np.minimum(tA, self.t_max), np.inf)
        u = np.log(np.maximum(self.t_lit, T_REV0) / T_REV0) / math.log(self.t_max / T_REV0)
        self.te_lit = np.where(self.cls < 4, REVEAL[0] + u * (REVEAL[1] - REVEAL[0]), np.inf)   # (for the flashes)
        self.lit_sorted = [np.sort(self.t_lit[self.cls == k]) for k in range(4)]
        assert self.lit_counts(REVEAL[1] + 0.01) == counts[:4] and self.lit_counts(REVEAL[0]) == [0, 0, 0, 0]
        qs = [self.rev_clock(f / FPS) for f in range(int(REVEAL[0] * FPS) - 2, int(REVEAL[1] * FPS) + 3)]
        assert all(b >= a for a, b in zip(qs, qs[1:])) and qs[0] == T_REV0 and qs[-1] == self.t_max
        assert all(float(t_rev_str(q)) == q for q in qs)                  # the note shows the clock exactly
        # ---- schedules on the frame grid
        self.bg = self._background()
        self.cues = self._cues()
        self.mask_rows = np.array([smooth((y - MASK[0]) / (MASK[1] - MASK[0])) for y in range(H)], np.float32)

    # ------------------------------------------------------------ state and clocks

    def state(self, t):
        if t < WIPE[1]:
            a = 1.0 if t < WIPE[0] else 1 - smooth((t - WIPE[0]) / (WIPE[1] - WIPE[0] - 0.05))
            return t + DUR, a
        return t, 1.0

    def replay_h(self, te):
        return REPLAY_V * (te - END_T0)

    def rev_clock(self, te):
        """The map reveal's clock: t from T_REV0 to t_max on a log scale across REVEAL, quantised to its note (0.1
        below 100, whole numbers above), so the lit universes, the counters and the note always agree."""
        if te <= REVEAL[0]:
            return T_REV0
        if te >= REVEAL[1]:
            return self.t_max
        t = T_REV0 * (self.t_max / T_REV0) ** ((te - REVEAL[0]) / (REVEAL[1] - REVEAL[0]))
        q = math.floor(t * 10 + 1e-9) / 10 if t < 100 else float(math.floor(t + 1e-9))
        return min(max(q, T_REV0), self.t_max)

    def lit_counts(self, te):
        """Universes of each class lit at loop time te: thrown out (first run) by the reveal clock's value."""
        q = self.rev_clock(te)
        return [int(np.searchsorted(s, q, side="right")) for s in self.lit_sorted]

    def _leave_time(self, kind, k, te0):
        """The first frame time after te0 at which sun k of the 'dance', 'nudge' or 'ghost' run is off the picture:
        past x = TAG_X_MAX, off the left edge, under the text band or below the frame."""
        f0 = int(math.ceil(te0 * FPS))
        for f in range(f0, f0 + 2 * FPS):
            te = f / FPS
            if kind == "dance":
                h, tr = self.c1(te), self.H
                cam = self.cam_hero(h)
            else:
                h, tr = self.c2(te), (self.H if kind == "nudge" else self.N)
                cam = self.cam_nudge(h)
            p, _ = self.pos(tr, h)
            x, y = to_screen(cam, p[k, 0], p[k, 1])
            if not (0.0 <= float(x) <= TAG_X_MAX and MASK[1] <= float(y) <= H):
                return te
        return math.inf

    @staticmethod
    def pos(tr, h):
        """Positions (3, 2) and velocities (3, 2) of a trace at hero time h (linear between stored steps)."""
        k = int(np.clip(np.searchsorted(tr[:, 0], h), 1, len(tr) - 1))
        t0, t1 = tr[k - 1, 0], tr[k, 0]
        w = 0.0 if t1 == t0 else min(max((h - t0) / (t1 - t0), 0.0), 1.0)
        r = tr[k - 1] + (tr[k] - tr[k - 1]) * w
        return r[1:7].reshape(3, 2), r[7:13].reshape(3, 2)

    def pair_com(self, h):
        p, _ = self.pos(self.H, h)
        return (self.mass[1] * p[1] + self.mass[2] * p[2]) / (self.mass[1] + self.mass[2])

    def cam_hero(self, h):
        c = cam_lerp((S_DANCE, *C_DANCE), C_ESC, smooth((h - 57.0) / 5.45))
        com = self.pair_com(h)
        return cam_lerp(c, (118.0, com[0], com[1] + 1.4), smooth((h - self.t_esc) / 2.3))

    def cam_nudge(self, h):
        c = cam_lerp((S_DANCE, *C_DANCE), C_GHOST, smooth((h - 46.0) / 10.4))
        return cam_lerp(c, C_ESC, smooth((h - 56.4) / 6.05))

    def zoom_cam(self, zc, k=0):
        """The camera at zoom zc[2] centred on universe column/row zc[:2], moved up by k px. With a half-integer
        centre every universe is a whole block of 2 z px starting on an even pixel (asserted in _check_blocks)."""
        z = zc[2]
        j_c = zc[1] - k / (2.0 * z)
        return (z * self.s_map, self.x_lo + zc[0] * self.dxy, self.y_top - j_c * self.dxy)

    def map_cam(self, te):
        if te < ZOOM_IN[0] or te >= ZOOM_OUT[1]:
            return self.cam_map
        ca = self.zoom_cam(ZOOM_A)
        if te < ZOOM_IN[1]:
            u = smooth((te - ZOOM_IN[0]) / (ZOOM_IN[1] - ZOOM_IN[0]))
            return cam_zoom(self.cam_map, ca, u, ca[1:])
        cp = self.zoom_cam(ZOOM_A, PAN_PX)
        if te < ZOOM_9[0]:
            k = min(PAN_PX, max(0, int(round((te - PAN[0]) * FPS))))
            return self.zoom_cam(ZOOM_A, k)
        cc = self.zoom_cam(ZOOM_C)
        cell = (self.x_lo + self.ci * self.dxy, self.y_top - self.cj * self.dxy)
        if te < ZOOM_9[1]:
            u = smooth((te - ZOOM_9[0]) / (ZOOM_9[1] - ZOOM_9[0]))
            return cam_zoom(cp, cc, u, cell)
        if te < ZOOM_OUT[0]:
            return cc
        u = smooth((te - ZOOM_OUT[0]) / (ZOOM_OUT[1] - ZOOM_OUT[0]))
        return cam_zoom(cc, self.cam_map, u, cell) if u < 1 else self.cam_map

    # ------------------------------------------------------------ text

    def _cues(self):
        m = self.meta
        hero = m["hero"]
        nd = f"{m['nudge']:.4f}"
        assert nd == "0.0001" and f"{hero['closest']['d']:.4f}" == "0.0004"
        def hook(t_line):
            return [("Move one sun by " + nd + ".", "black", 64, WHITE, 312, 1, t_line),
                    ([("A ", WHITE, None), ("DIFFERENT", MAGENTA, MAGENTA), (" sun gets thrown out.", WHITE, None)],
                     "black", 58, WHITE, 400, 1, t_line)]
        t_ej = math.ceil((self.te_esc1 + 0.06) * 20) / 20           # the ejection cue lands as sun 3 gets its tag
        # the near-miss line once CLOSEST has rolled to 0.0004; "sun 4 is thrown out" once NUDGED shows SUN 4
        t_l2n = math.ceil((self.te_near + ROLL_EVENT) * 20) / 20
        t_l2g = math.ceil((self.te_ghost + ROLL_EVENT * 0.8) * 20) / 20
        ns = f"{self.counts[4] * 100 / 243_000:.0f}"
        assert int(ns) == self.pct[4]
        cues = [
            (0.0, 2.35, hook(0.0), 0, 6, "none"),
            (2.5, 4.95, [("Three suns, masses 3, 4 and 5.", "black", 56, WHITE, 312, 1, 2.5),
                         ("At rest. Let go. Only gravity.", "dbold", 52, WHITE, 400, 1, 2.5)], 8, 6, "pop"),
            (5.05, t_ej - 0.1, [("No shortcut: compute every step.", "black", 58, WHITE, 312, 1, 5.05),
                                ([("One near-miss: just ", WHITE, None), ("0.0004", WHITE, WHITE),
                                  (" apart.", WHITE, None)], "dbold", 50, WHITE, 400, 1, t_l2n)], 8, 6, "pop"),
            (t_ej, 11.5, [([("The lightest sun, ", WHITE, None), ("3", CYAN, None), (", is flung out.", WHITE,
                                                                                    None)],
                           "black", 56, WHITE, 312, 1, t_ej),
                          ([("Suns ", WHITE, None), ("4", MAGENTA, None), (" and ", WHITE, None), ("5", AMBER, None),
                            (" leave as a tight pair.", WHITE, None)], "dbold", 52, WHITE, 400, 1, t_ej)], 8, 6,
             "pop"),
            (11.65, 15.55, [([("Nudge sun ", WHITE, None), ("3", CYAN, None), ("'s start by " + nd + ".", WHITE, None)],
                             "black", 56, WHITE, 312, 1, 11.65),
                            ([("This time sun ", WHITE, None), ("4", MAGENTA, MAGENTA), (" is thrown out.", WHITE,
                                                                                          None)],
                             "dbold", 54, WHITE, 400, 1, t_l2g)], 8, 6, "pop"),
            (15.65, 18.0, [("Each dot is a start for sun 3:", "black", 58, WHITE, 312, 1, 15.65),
                           (f"{fmt(243_000)} universes, each run twice.", "dbold", 52, WHITE, 400, 1, 15.65)], 8, 6,
             "pop"),
            (18.1, 21.4, [([("Colour: ", CYAN, None), ("same sun out in both runs.", WHITE, None)],
                           "black", 50, WHITE, 286, 1, 18.1),
                          ([("White: ", WHITE, None), ("they disagree or lose accuracy.", WHITE, None)],
                           "dbold", 46, WHITE, 352, 1, 18.1),
                          ([("Navy: ", SLATE, None), (f"a run still dancing at t = {self.t_max:.0f} ({ns}%).", WHITE,
                                                      None)],
                           "dbold", 46, WHITE, 414, 1, 18.1)], 8, 6, "pop"),
            (21.5, 24.5, [("Near the pair: predictable rings.", "black", 54, WHITE, 312, 1, 21.5),
                          ("In between: chaos. The step size matters.", "dbold", 50, WHITE, 400, 1, 21.5)], 8, 6,
             "pop"),
            (24.6, 26.95, [("Our 3-4-5 start sits in the static:", "black", 56, WHITE, 312, 1, 24.6),
                           ("a hair away, a different sun is thrown out.", "dbold", 48, WHITE, 400, 1, 24.6)], 8, 6,
             "pop"),
            (27.05, 29.35, [("Three bodies, no usable formula.", "black", 58, WHITE, 312, 1, 27.05),
                            ("Only computation.", "dbold", 50, WHITE, 400, 1, 27.05)], 8, 6, "pop"),
            (29.45, DUR + 0.2, hook(29.45), 12, 0, "fade"),                # fades back in; full by the loop point
        ]
        # readability: two-line cues >= 2.3 s, three-line >= 3.0 s, a late line >= 2.0 s on screen, 0.1 s gaps
        for k, (t0, t1_, lines, n_in, n_out, style) in enumerate(cues):
            if k in (0, len(cues) - 1):
                continue
            assert t1_ - t0 >= (3.0 if len(lines) == 3 else 2.3) - 1e-9, (k, t1_ - t0)
            assert all(t1_ - ln[6] >= 2.0 - 1e-9 and ln[6] >= t0 for ln in lines), k
            assert t0 - cues[k - 1][1] >= 0.1 - 1e-9, k
        assert t_ej >= self.te_esc1 and t_l2n >= self.te_near + ROLL_EVENT - 1e-9
        assert t_l2g >= self.te_ghost + 0.1
        # the return of the hook fades in from zero and is complete before the loop point
        assert cues[-1][0] == cues[-1][2][0][6] and cues[-1][0] + cues[-1][3] / FPS <= DUR - 0.1
        # no first line is shrunk by the width fit below the lines under it
        surf, ctx = layer(8, 8)
        for t0, _, lines, *_ in cues:
            eff = [self._line_size(ctx, ln) for ln in lines]
            assert eff[0] >= max(eff[1:]) - 1e-6 and min(eff) >= 40.0, (t0, eff)
        return cues

    @staticmethod
    def _line_size(ctx, ln):
        """The size a headline line is drawn at after the width fit to MAX_TEXT_W."""
        s, kind, size, colr = ln[:4]
        segs = s if isinstance(s, list) else [(s, colr, None)]
        font(ctx, kind, size)
        w = sum(ctx.text_extents(seg).x_advance for seg, _, _ in segs)
        return size * min(1.0, MAX_TEXT_W / w)

    def _background(self):
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        r = np.sqrt((xx - 540) ** 2 + (yy - 1080) ** 2)
        c0, c1 = lin(NAVY), lin("#05060C")
        u = np.clip(r / 1100, 0, 1)[..., None]
        return (c0 * (1 - u) + c1 * u).astype(np.float32)

    # ------------------------------------------------------------ frame

    def frame(self, f):
        f %= N_FRAMES
        t = f / FPS
        te, a = self.state(t)
        lin_img = self.bg.copy()
        emis = np.zeros_like(lin_img)
        g_surf, g = layer()
        g.set_operator(cairo.OPERATOR_ADD)
        h_surf, hud = layer()
        # the map (from the pull-back to the end state, and the hook)
        if te >= PULL[0]:
            self._map(lin_img, emis, te, a)
            self._map_marks(g, hud, te, a)
        # the suns
        if te >= END_T0 - 0.2:                                            # the end state's replay (and the hook)
            ap = smooth((te - (END_T0 - 0.15)) / 0.3) * a
            for c in (g, hud):                                             # inside the map (it may still be zoomed)
                c.save()
                c.rectangle(0, MAP_Y0, W, MAP_Y1 - MAP_Y0)
                c.clip()
            self._run(g, hud, self.H, self.replay_h(te), self.map_cam(te), te, ap, "replay")
            for c in (g, hud):
                c.restore()
        if t < WIPE[1] + 0.05 and t >= WIPE[0]:                           # the setup arriving across the wipe
            self._setup(g, hud, t, 1 - a)
        elif WIPE[1] <= te < X_NUDGE[1]:
            self._setup(g, hud, te, 1.0)
            if te >= CLOCK1[1][0]:
                h = self.c1(te)
                av = 1 - smooth((te - X_NUDGE[0]) / (X_NUDGE[1] - X_NUDGE[0]))
                self._run(g, hud, self.H, h, self.cam_hero(h), te, av, "dance")
        if X_NUDGE[1] <= te < PULL[1]:
            h = self.c2(te)
            av = smooth((te - X_NUDGE[1]) / (X_NUDGE[2] - X_NUDGE[1])) * (1 - smooth((te - PULL[0]) / (
                PULL[1] - PULL[0] - 0.2)))
            cam = self.cam_nudge(h)
            if te > PULL[0]:
                cam = cam_lerp(self.cam_nudge(self.c2(PULL[0])), self.cam_map, smooth((te - PULL[0]) / (
                    PULL[1] - PULL[0])))
            self._run(g, hud, self.H, h, cam, te, av, "nudge")
            self._run(g, hud, self.N, h, cam, te, av, "ghost")
        # glow: the cairo glow layer (masked under the text band) plus the map's bright rings
        g_rgb, g_a = surf_rgba(g_surf)
        ys, xs = np.nonzero(g_a > 0)
        if len(ys):
            y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
            ga = g_a[y0:y1, x0:x1]
            em = (srgb_to_linear(g_rgb[y0:y1, x0:x1] / np.maximum(ga, 1e-4)[..., None]) * ga[..., None]).astype(
                np.float32)
            emis[y0:y1, x0:x1] += em * self.mask_rows[y0:y1, None, None]
        small = cv2.resize(emis, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
        glow = cv2.resize(0.45 * cv2.GaussianBlur(small, (0, 0), 2.5) + 0.3 * cv2.GaussianBlur(small, (0, 0), 8),
                          (W, H), interpolation=cv2.INTER_LINEAR)
        glow *= self.mask_rows[:, None, None]
        e = 1 - np.exp(-1.4 * (emis + glow))
        img = linear_to_srgb(1 - (1 - lin_img) * (1 - e)).astype(np.float32)
        self._hud(hud, f, te, t)
        trgb, ta = surf_rgba(h_surf)
        over(img, trgb, ta)
        self._headlines(img, f, t)
        return dither_fixed(img)

    # ------------------------------------------------------------ the suns

    def _setup(self, g, hud, te, a):
        """Three suns at rest on the 3-4-5 triangle: the sides, the masses and the problem's name. The sides fade as
        they are let go (4.2 s); the mass labels ride with the suns a little longer."""
        if a <= 0:
            return
        cam = (S_DANCE, *C_DANCE)
        X, Y = to_screen(cam, self.start[:, 0], self.start[:, 1])
        a_side = a * (1 - smooth((te - CLOCK1[1][0]) / 0.4))
        a_lab = a * (1 - smooth((te - (CLOCK1[1][0] + 0.5)) / 0.4))
        if te < CLOCK1[1][0] + 0.05:                                      # at rest: draw the suns here
            for k in range(3):
                self._sun(g, X[k], Y[k], self.radius[k], SUN_COL[k], a)
        if a_side > 0:
            hud.set_line_width(2)
            hud.set_dash([6, 7])
            hud.set_source_rgba(*rgb(SLATE), 0.8 * a_side)
            for k in range(3):
                i, j = (k + 1) % 3, (k + 2) % 3
                hud.move_to(X[i], Y[i])
                hud.line_to(X[j], Y[j])
                hud.stroke()
            hud.set_dash([])
            font(hud, "bold", 30)
            for k in range(3):                                            # side k is opposite sun k
                i, j = (k + 1) % 3, (k + 2) % 3
                mx, my = (X[i] + X[j]) / 2, (Y[i] + Y[j]) / 2
                nx, ny = mx - X.mean(), my - Y.mean()
                nn = math.hypot(nx, ny)
                lx, ly = mx + 30 * nx / nn, my + 30 * ny / nn
                s = f"{self.sides[k]:.0f}"
                w = hud.text_extents(s).x_advance
                hud.set_source_rgba(*rgb(SLATE), a_side)
                hud.move_to(lx - w / 2, ly + 11)
                hud.show_text(s)
            font(hud, "bold", 22)
            lab = "BURRAU'S PROBLEM, 1913"
            w = tracked_width(hud, lab, 0.14 * 22)
            hud.set_source_rgba(1, 1, 1, 0.55 * a_side)
            show_tracked(hud, lab, (X[1] + X[2]) / 2 - w / 2, Y[1] + 96, 0.14 * 22)
        if a_lab > 0:
            h = self.c1(te) if te >= CLOCK1[1][0] else 0.0
            p, _ = self.pos(self.H, h)
            Xs, Ys = to_screen(cam if h < 57 else self.cam_hero(h), p[:, 0], p[:, 1])
            font(hud, "dbold", 44)
            for k, (dx, dy) in enumerate(((26, 16), (-56, 16), (26, 16))):
                hud.set_source_rgba(*rgb(SUN_COL[k]), a_lab)
                hud.move_to(Xs[k] + dx, Ys[k] + dy)
                hud.show_text(f"{self.mass[k]:.0f}")
        self._triangle(hud, X[0], Y[0], 40, a * (1 - smooth((te - CLOCK1[1][0]) / 0.4)))

    def _sun(self, g, x, y, r, col, a):
        if a <= 0:
            return
        c = rgb(col)
        hot = tuple(0.45 * ci + 0.55 for ci in c)
        grad = cairo.RadialGradient(x, y, 0, x, y, r * 2.8)
        grad.add_color_stop_rgba(0.0, *hot, a)
        grad.add_color_stop_rgba(0.25, *c, a)
        grad.add_color_stop_rgba(1 / 2.8, *c, 0.9 * a)
        grad.add_color_stop_rgba(0.42, *c, 0.3 * a)
        grad.add_color_stop_rgba(1.0, *c, 0.0)
        g.set_source(grad)
        g.arc(x, y, r * 2.8, 0, 2 * math.pi)
        g.fill()

    def _run(self, g, hud, tr, h, cam, te, a, kind):
        """One universe at hero time h: comet trails (1.2 s of screen time), close-pass rings and the suns. kind is
        'dance' (clock 1), 'nudge' / 'ghost' (clock 2, the original and its nudged twin) or 'replay' (the end state:
        hero time from 0 at 10 units per second)."""
        if a <= 0.002:
            return
        if kind == "replay":
            h_lo = max(0.0, h - REPLAY_V * TRAIL_S)

            def te_of(hs):
                return END_T0 + np.asarray(hs) / REPLAY_V
        else:
            clock = self.c1 if kind == "dance" else self.c2
            h_lo = clock(te - TRAIL_S)
            te_of = clock.inv
            if kind != "dance":
                h_lo = max(h_lo, 30.0)
        if h <= 0 and kind == "replay":
            h_lo = 0.0
        ghost = kind == "ghost"
        p, _ = self.pos(tr, max(h, 0.0))
        X, Y = to_screen(cam, p[:, 0], p[:, 1])
        i0, i1 = np.searchsorted(tr[:, 0], h_lo), np.searchsorted(tr[:, 0], h)
        if i1 > i0:
            ts = np.append(tr[i0:i1, 0], h)
            age = te - te_of(ts)
            w8 = np.clip(1 - age / TRAIL_S, 0, 1) ** 1.6
            for k in range(3):
                px = np.append(tr[i0:i1, 1 + 2 * k], p[k, 0])
                py = np.append(tr[i0:i1, 2 + 2 * k], p[k, 1])
                sx, sy = to_screen(cam, px, py)
                col = (1.0, 1.0, 1.0) if ghost else rgb(SUN_COL[k])
                rep = kind == "replay"
                self._trail(g, sx, sy, w8, col, a * (0.42 if ghost else (1.0 if rep else 0.85)),
                            2.2 if ghost else (5.0 if rep else 4.2))
        # close-pass rings (the original universe only)
        if not ghost:
            for (tp, pair, dd) in self.close:
                if tp > h or tp < h_lo - 5:
                    continue
                age = te - float(te_of(tp))
                if not (0 <= age < 0.45):
                    continue
                pp, _ = self.pos(tr, tp)
                i, j = pair[0] - 3, pair[1] - 3
                mx, my = to_screen(cam, (pp[i, 0] + pp[j, 0]) / 2, (pp[i, 1] + pp[j, 1]) / 2)
                u = age / 0.45
                after = tp > self.t_esc
                rad = (10 + 26 * ease_out_cubic(u)) if after else (16 + 64 * ease_out_cubic(u))
                g.set_line_width(2.0 if after else 3.0)
                g.set_source_rgba(1, 1, 1, a * (1 - u) ** 1.5 * (0.22 if after else 0.85))
                g.arc(float(mx), float(my), rad, 0, 2 * math.pi)
                g.stroke()
        # the suns
        for k in range(3):
            if ghost:
                g.set_line_width(2.6)
                g.set_source_rgba(1, 1, 1, 0.6 * a)
                g.arc(X[k], Y[k], self.radius[k] + 6, 0, 2 * math.pi)
                g.stroke()
            else:
                self._sun(g, X[k], Y[k], self.radius[k], SUN_COL[k], a)
        # OUT tags: each marks where its sun leaves for about half a second, then fades once the sun has gone
        a_tag = a * (1 - smooth((te - PULL[0]) / 0.3)) if kind != "dance" else a
        if kind in ("dance", "nudge") and h >= self.t_esc:
            te0 = self.te_esc1 if kind == "dance" else self.te_esc2
            a_l = 1 - smooth((te - max(self.tag_leave[kind], te0 + TAG_HOLD)) / 0.3)
            self._out_tag(hud, X[0], Y[0], te - te0, CYAN, CYAN, a_tag * a_l, 728.0)
        if ghost and h >= self.t_esc_n:
            a_l = 1 - smooth((te - max(self.tag_leave["ghost"], self.te_ghost + TAG_HOLD)) / 0.3)
            self._out_tag(hud, X[1], Y[1], te - self.te_ghost, WHITE, MAGENTA, a_tag * a_l, 774.0)

    @staticmethod
    def _trail(g, sx, sy, w8, col, a, width):
        n = len(sx)
        if n < 2:
            return
        nch = min(36, n - 1)
        edges = np.linspace(0, n - 1, nch + 1).astype(int)
        for c in range(nch):
            s0, s1 = edges[c], edges[c + 1]
            if s1 <= s0:
                continue
            wm = float(w8[s0:s1 + 1].mean())
            if wm * a < 0.01:
                continue
            g.set_source_rgba(*col, a * wm)
            g.set_line_width(width * (0.3 + 0.7 * wm))
            g.move_to(sx[s0], sy[s0])
            for i in range(s0 + 1, s1 + 1):
                g.line_to(sx[i], sy[i])
            g.stroke()

    def _out_tag(self, hud, x, y, age, c_text, c_edge, a, y_min):
        """An 'OUT' tag beside a sun as it meets the escape test; it rides along, stops under the text band and
        fades out."""
        if age < 0:
            return
        al = a * smooth(age / 0.15) * (1 - smooth((age - 1.25) / 0.5))
        if al <= 0:
            return
        font(hud, "bold", 24)
        w = tracked_width(hud, "OUT", 0.14 * 24)
        tx = min(float(x) + 22, 925.0 - w)                            # the box ends left of x = 935
        ty = max(float(y) + 22, y_min)
        rr(hud, tx - 10, ty - 25, w + 20, 34, 9)
        hud.set_source_rgba(0.02, 0.03, 0.06, 0.65 * al)
        hud.fill_preserve()
        hud.set_line_width(2)
        hud.set_source_rgba(*rgb(c_edge), al)
        hud.stroke()
        hud.set_source_rgba(*rgb(c_text), al)
        show_tracked(hud, "OUT", tx, ty, 0.14 * 24)

    @staticmethod
    def _triangle(ctx, x, y, side, a, lw=2.5):
        if a <= 0:
            return
        r = side / math.sqrt(3)
        ctx.set_line_width(lw)
        ctx.set_source_rgba(*rgb(WHITE), a)
        for i in range(3):
            ang = -math.pi / 2 + i * 2 * math.pi / 3
            (ctx.move_to if i == 0 else ctx.line_to)(x + r * math.cos(ang), y + r * math.sin(ang))
        ctx.close_path()
        ctx.stroke()

    # ------------------------------------------------------------ the map

    def map_image(self, te):
        """Linear colour and emission of every universe at loop time te (the reveal lights each one when the clock
        passes its pass-A ejection time; still-dancing universes never light)."""
        if te >= REVEAL[1] + 0.3:
            return self.base, self.emit
        lit = self.t_lit <= self.rev_clock(te)
        col = np.where(lit[..., None], self.base, self.navy[None, None])
        em = np.where(lit[..., None], self.emit, 0)
        new = lit & (self.te_lit > te - 0.25)
        if new.any():
            fl = np.exp(-np.maximum(te - self.te_lit[new], 0.0) / 0.07).astype(np.float32)
            em = em.copy()
            em[new] += self.flash_c[new] * (fl * 0.6)[:, None]
        return col.astype(np.float32), em.astype(np.float32)

    def legend_weights(self, te):
        return [smooth((te - t0) / 0.25) * (1 - smooth((te - (t1 - 0.25)) / 0.25)) for t0, t1 in LEGEND]

    def _map(self, lin_img, emis, te, a):
        col, em = self.map_image(te)
        if LEGEND[0][0] <= te < LEGEND[-1][1]:                        # the legend: each class lights in turn
            wc, ww, wn = self.legend_weights(te)
            col, em = col.copy(), em.copy()
            for w_, sel in ((wc, self.cls < 3), (ww, self.cls == 3), (wn, self.cls == 4)):
                if w_ <= 0:
                    continue
                col[~sel] = self.navy + (col[~sel] - self.navy) * (1 - 0.5 * w_)
                em[~sel] *= 1 - 0.5 * w_
            if wc > 0:
                sel = self.cls < 3
                col[sel] *= 1 + 0.5 * wc
                em[sel] += self.base[sel] * (0.3 * wc)
            if ww > 0:
                col[self.cls == 3] = lin(WHITE) * (0.25 + 0.3 * ww)
            if wn > 0:
                col[self.cls == 4] = self.navy + (lin(SLATE) * 0.45 - self.navy) * wn
        dim = 1.0
        if te >= ZOOM_OUT[0]:
            dim = 1 - (1 - DIM) * smooth((te - ZOOM_OUT[0]) / (ZOOM_OUT[1] - ZOOM_OUT[0]))
        if dim < 1:
            col = self.navy + (col - self.navy) * dim
            em = em * dim
        cam = self.map_cam(te)
        rgba = np.concatenate([col, np.ones(col.shape[:2] + (1,), np.float32)], 2)
        if cam == self.cam_map:
            reg = np.repeat(np.repeat(rgba, 2, 0), 2, 1)
            reg_e = np.repeat(np.repeat(em, 2, 0), 2, 1)
        else:
            s, cx, cy = cam
            k = 1.0 / (s * self.dxy)
            bx = (cx - self.x_lo) / self.dxy + (0.5 - AX) * k
            by = (self.y_top - cy) / self.dxy + (MAP_Y0 + 0.5 - AY) * k
            M = np.array([[k, 0, bx], [0, k, by]], np.float64)
            fl = cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP
            reg = cv2.warpAffine(rgba, M, (W, MAP_Y1 - MAP_Y0), flags=fl, borderMode=cv2.BORDER_CONSTANT,
                                 borderValue=0)
            reg_e = cv2.warpAffine(em, M, (W, MAP_Y1 - MAP_Y0), flags=fl, borderMode=cv2.BORDER_CONSTANT,
                                   borderValue=0)
        al = a * smooth((te - PULL[0]) / (PULL[1] - PULL[0]))
        if al <= 0:
            return
        cov = reg[..., 3:4] * al
        sl = lin_img[MAP_Y0:MAP_Y1]
        sl *= 1 - cov
        sl += reg[..., :3] * cov
        emis[MAP_Y0:MAP_Y1] += reg_e * al

    def _map_marks(self, g, hud, te, a):
        """Suns 4 and 5 at their fixed starts and our start's white triangle; during the zoom, our block and the
        nudged start."""
        cam = self.map_cam(te)
        al = a * smooth((te - PULL[0]) / (PULL[1] - PULL[0]))
        a45 = al * (1 - smooth((te - ZOOM_OUT[0]) / 0.5))
        X, Y = to_screen(cam, self.start[:, 0], self.start[:, 1])
        for k in (1, 2):
            if a45 > 0 and MAP_Y0 < Y[k] < MAP_Y1 and -20 < X[k] < W + 20:
                hud.set_source_rgba(*rgb(SUN_COL[k]), a45)
                hud.arc(X[k], Y[k], 6.5, 0, 2 * math.pi)
                hud.fill()
                hud.set_line_width(2)
                hud.set_source_rgba(0.02, 0.03, 0.06, 0.8 * a45)
                hud.arc(X[k], Y[k], 7.5, 0, 2 * math.pi)
                hud.stroke()
        if not (MAP_Y0 < Y[0] < MAP_Y1):
            return
        # the triangle: always on the map (and in the end state), pulsing while it is the subject
        pulse = 1.0
        if START_FX[0] <= te < START_FX[1] + 0.3:
            pulse = 0.65 + 0.35 * math.cos(2 * math.pi * (te - START_FX[0]) / 0.8)
        z = cam[0] / self.s_map
        side = 26 if z < 1.5 else (22 if z < 5 else 15)
        self._triangle(hud, X[0], Y[0], side, al * pulse, 2.5)
        # our start's 5 x 5 block, and the nudged start inside our start's own block
        if START_FX[0] <= te < ZOOM_OUT[0] + 0.3:
            ab = al * smooth((te - START_FX[0]) / 0.3) * (1 - smooth((te - ZOOM_OUT[0]) / 0.25))
            s = cam[0] * self.dxy
            bx, by = to_screen(cam, self.x_lo + (self.ci - 2.5) * self.dxy, self.y_top - (self.cj - 2.5) * self.dxy)
            bx, by = float(bx), float(by)
            u = smooth((te - START_FX[0]) / 0.5)
            per = 4 * 5 * s
            for lw, col, al_ in ((6.0, (0.02, 0.03, 0.06), 0.75), (2.5, rgb(WHITE), 1.0)):
                hud.set_line_width(lw)
                hud.set_source_rgba(*col, al_ * ab)
                hud.set_dash([per * u, per])
                hud.rectangle(bx, by, 5 * s, 5 * s)
                hud.stroke()
            hud.set_dash([])
            cx_, cy_ = to_screen(cam, self.x_lo + (self.ci - 0.5) * self.dxy, self.y_top - (self.cj - 0.5) * self.dxy)
            cx_, cy_ = float(cx_), float(cy_)
            for lw, col, al_ in ((5.0, (0.02, 0.03, 0.06), 0.75), (2.0, rgb(WHITE), 1.0)):
                hud.set_line_width(lw)
                hud.set_source_rgba(*col, al_ * ab)
                hud.rectangle(cx_, cy_, s, s)
                hud.stroke()
            al2 = ab * smooth((te - (START_FX[0] + 0.45)) / 0.3)
            if al2 > 0:
                lab1, lab2 = "+" + f"{self.meta['nudge']:.4f}", "NUDGED START: SAME BLOCK"
                font(hud, "dbold", 40)
                w1 = hud.text_extents(lab1).x_advance
                font(hud, "bold", 20)
                w2 = tracked_width(hud, lab2, 0.1 * 20)
                wp = max(w1, w2) + 32                                  # the plate sits left of the block
                lx, ly = bx - 44 - wp + 16, by + 2.5 * s - 44
                assert lx - 16 >= 40
                rr(hud, lx - 16, ly, wp, 92, 12)
                hud.set_source_rgba(0.02, 0.03, 0.06, 0.82 * al2)
                hud.fill_preserve()
                hud.set_line_width(1.5)
                hud.set_source_rgba(1, 1, 1, 0.5 * al2)
                hud.stroke()
                hud.set_line_width(2)
                hud.set_source_rgba(1, 1, 1, 0.85 * al2)
                hud.move_to(cx_ - 3, cy_ + s / 2)
                hud.line_to(lx - 16 + wp, ly + 46)
                hud.stroke()
                font(hud, "dbold", 40)
                hud.set_source_rgba(*rgb(WHITE), al2)
                hud.move_to(lx, ly + 44)
                hud.show_text(lab1)
                font(hud, "bold", 20)
                hud.set_source_rgba(1, 1, 1, 0.8 * al2)
                show_tracked(hud, lab2, lx, ly + 76, 0.1 * 20)

    # ------------------------------------------------------------ the HUD

    def _end_cells(self):
        mp = self.meta["map"]
        return [(70, False, "UNIVERSES", fmt(mp["universes"]), f"{mp['nx']} × {mp['ny']}", WHITE, 64),
                (392, False, "CAN CALL", f"{sum(self.pct[:3])}%", fmt(self.called), WHITE, 64),
                (910, True, "CAN'T CALL", f"{self.pct[3]}%", fmt(self.counts[3]), WHITE, 64)]

    def _dance_cells(self, h, closest_upto=None):
        n = sum(c[0] <= h for c in self.close)
        cl = [c for c in self.close if c[0] <= (h if closest_upto is None else closest_upto)]
        cells = [(70, False, "TIME", t1(h), None, WHITE, 64),
                 (392, False, "CLOSE PASSES", str(n), "20 BEFORE THE EJECTION" if h >= self.t_esc else None,
                  WHITE, 64)]
        if h >= self.t_esc and closest_upto is None:
            cells.append((910, True, "PAIR 4 + 5", f"e = {self.e_pair}", None, WHITE, 64))
        elif cl:
            b = min(cl, key=lambda c: c[2])
            cells.append((910, True, "CLOSEST", f"{b[2]:.4f}", f"SUNS {b[1][0]} + {b[1][1]} AT t = {t1(b[0])}",
                          WHITE, 64))
        else:
            cells.append((910, True, "CLOSEST", "–", None, WHITE, 64))
        return cells

    def _nudge_cells(self, h, te, ghost_out, same):
        st = self.meta["steps"]
        o = (70, False, "ORIGINAL", "SUN 3", f"OUT AT t = {t1(self.t_esc)}", CYAN, 64)
        if ghost_out:
            n = (392, False, "NUDGED", "SUN 4", f"OUT AT t = {t1(self.t_esc_n)}", MAGENTA, 64)
        else:                                                   # its clock stops where its sun 4 is thrown out
            n = (392, False, "NUDGED", "–", f"t = {t1(min(h, self.t_esc_n))}", WHITE, 64)
        hs = f"{float([k for k in st['hero'] if k == '0.005'][0]):.3f}"
        s = (910, True, "HALF THE STEP", "SAME" if same else "–", f"AT STEP {hs}" if same else None, WHITE, 64)
        return [o, n, s]

    def _map_cells(self, te):
        cnt = self.lit_counts(te)
        labs = ("SUN 3 OUT", "SUN 4 OUT", "SUN 5 OUT", "CAN'T CALL")
        xs = (70, 290, 510, 910)
        return [(xs[k], k == 3, labs[k], f"{pct_half_up(cnt[k], 243_000)}%", fmt(cnt[k]),
                 (CYAN, MAGENTA, AMBER, WHITE)[k], 60) for k in range(4)]

    def _zoom_cells(self):
        qt = self.meta["map"]["agree"]["quick_t"]
        return [(70, False, "QUICK EJECTIONS AGREE", f"{self.agree[0]}%", f"THROWN OUT BEFORE t = {qt:.0f}", WHITE, 64),
                (910, True, "SLOW ONES AGREE", f"{self.agree[1]}%", f"AT t = {qt:.0f} OR LATER", WHITE, 64)]

    def _start_cells(self):
        return [(70, False, "BLOCK WIDTH", f"{self.dxy:.3f}", "EACH BLOCK: THE UNIVERSE AT ITS CENTRE", WHITE, 64),
                (910, True, "OUR NUDGE", f"{self.meta['nudge']:.4f}", f"{round(self.ratio)} TIMES SMALLER", WHITE, 64)]

    @staticmethod
    def _event_phase(te, tc, n):
        """The phase of an n-frame roll that starts on the first frame at or after the event time tc, so the frame
        on which a counter ticks already shows the roll under way: (k + 1) / n on its k-th frame, None outside."""
        k = int(round(te * FPS)) - math.ceil(tc * FPS - 1e-9)
        return (k + 1) / n if 0 <= k < n - 1 else None

    def _rev_note(self, ctx, te):
        """Under the map HUD while the map develops: the reveal clock the counters follow."""
        a = smooth((te - HUD_MAP[0]) / (HUD_MAP[1] - HUD_MAP[0])) * (
            1 - smooth((te - REV_NOTE_OUT[0]) / (REV_NOTE_OUT[1] - REV_NOTE_OUT[0])))
        if a <= 0:
            return
        s = f"THROWN OUT BY t = {t_rev_str(self.rev_clock(te))}"
        font(ctx, "bold", 20)
        ctx.set_source_rgba(*rgb(SLATE), a)
        show_tracked(ctx, s, 70, 628, 0.1 * 20)

    def _hud(self, ctx, f, te, t):
        if te >= DUR:                                                     # the end state across the seam
            v = (t - HUD_HOOK[0]) / (HUD_HOOK[1] - HUD_HOOK[0])
            return self._hud_mix(ctx, self._end_cells(), self._dance_cells(0.0), v)
        if te < HUD_NUDGE[0]:
            h = self.c1(te)
            cells = self._dance_cells(h)
            # a new closest pass, and the pair at the ejection, roll in place, starting on the very frame on which
            # the pass counter ticks (or the escape is met)
            for tp in self.closest_rolls:
                v = self._event_phase(te, float(self.c1.inv(tp)), ROLL_FRAMES)
                if v is not None:
                    prev = cells[:2] + self._dance_cells(h, closest_upto=tp - 1e-9)[2:]
                    return self._hud_mix(ctx, prev, cells, v, ease_out_cubic)
            v = self._event_phase(te, self.te_esc1, 2 * ROLL_FRAMES)
            if v is not None:                                           # the ejection: the pair replaces CLOSEST
                prev = self._dance_cells(self.t_esc - 1e-9)
                prev = [cells[0], (*cells[1][:4], None, *cells[1][5:]), prev[2]]
                return self._hud_mix(ctx, prev, cells, v, ease_out_cubic)
            return self._hud_mix(ctx, cells)
        if te < HUD_NUDGE[1]:
            v = (te - HUD_NUDGE[0]) / (HUD_NUDGE[1] - HUD_NUDGE[0])
            return self._hud_mix(ctx, self._dance_cells(80.0), self._nudge_cells(30.0, te, False, False), v)
        if te < HUD_MAP[0]:
            h = self.c2(te)
            go, sm = te >= self.te_ghost, te >= 14.6
            cells = self._nudge_cells(h, te, go, sm)
            for tc, prev, n in ((self.te_ghost, self._nudge_cells(h, te, False, False), ROLL_FRAMES),
                                (14.6, self._nudge_cells(h, te, True, False), 3 * ROLL_FRAMES)):
                v = self._event_phase(te, tc, n)
                if v is not None:
                    return self._hud_mix(ctx, prev, cells, v, ease_out_cubic)
            return self._hud_mix(ctx, cells)
        if te < HUD_MAP[1]:
            v = (te - HUD_MAP[0]) / (HUD_MAP[1] - HUD_MAP[0])
            self._rev_note(ctx, te)
            return self._hud_mix(ctx, self._nudge_cells(64.0, te, True, True), self._map_cells(te), v)
        if te < HUD_ZOOM[0]:
            self._rev_note(ctx, te)
            return self._hud_mix(ctx, self._map_cells(te))
        if te < HUD_ZOOM[1]:
            v = (te - HUD_ZOOM[0]) / (HUD_ZOOM[1] - HUD_ZOOM[0])
            return self._hud_mix(ctx, self._map_cells(te), self._zoom_cells(), v)
        if te < HUD_START[0]:
            return self._hud_mix(ctx, self._zoom_cells())
        if te < HUD_START[1]:
            v = (te - HUD_START[0]) / (HUD_START[1] - HUD_START[0])
            return self._hud_mix(ctx, self._zoom_cells(), self._start_cells(), v)
        if te < HUD_END[0]:
            return self._hud_mix(ctx, self._start_cells())
        if te < HUD_END[1]:
            v = (te - HUD_END[0]) / (HUD_END[1] - HUD_END[0])
            return self._hud_mix(ctx, self._start_cells(), self._end_cells(), v)
        return self._hud_mix(ctx, self._end_cells())

    @staticmethod
    def _hud_label(ctx, c, dy=0.0):
        x, right, lab = c[0], c[1], c[2]
        if not lab:
            return
        font(ctx, "bold", 22)
        ctx.set_source_rgba(1, 1, 1, 0.55)
        w = tracked_width(ctx, lab, 0.14 * 22)
        show_tracked(ctx, lab, x - w if right else x, 470 + dy, 0.14 * 22)

    @staticmethod
    def _hud_value(ctx, c, dy=0.0):
        x, right, val, colr, size = c[0], c[1], c[3], c[5], c[6]
        if not val:
            return
        font(ctx, "dbold", size)
        cells = {k: v * size / 64 for k, v in DIG.items()}
        ctx.set_source_rgba(*rgb(colr), 1.0)
        w = cells_width(ctx, val, cells)
        show_cells(ctx, val, x - w if right else x, 542 + dy, cells)

    @staticmethod
    def _hud_note(ctx, c, dy=0.0):
        x, right, sub = c[0], c[1], c[4]
        if not sub:
            return
        font(ctx, "bold", 22)
        ctx.set_source_rgba(1, 1, 1, 0.7)
        w = tracked_width(ctx, sub, 0.06 * 22)
        show_tracked(ctx, sub, x - w if right else x, 584 + dy, 0.06 * 22)

    @staticmethod
    def _roll(ctx, y0, y1, draw_old, draw_new, e):
        """A slot-counter flip inside the band y0..y1: the old item rises out as the new one rises in."""
        d = y1 - y0
        ctx.save()
        ctx.rectangle(0, y0, W, d)
        ctx.clip()
        draw_old(-d * e)
        draw_new(d * (1 - e))
        ctx.restore()

    def _hud_mix(self, ctx, A, B=None, v=0.0, ease=smooth):
        """Draw the HUD cells A, flipping over to B by v (linear 0..1, eased once here). With the same layout,
        whatever A and B share stays still and each changed label, value or note rolls in its own band; a new layout
        rolls each band as a whole."""
        if B is None or v <= 0 or v >= 1:
            for c in (B if (B is not None and v >= 1) else A):
                self._hud_label(ctx, c)
                self._hud_value(ctx, c)
                self._hud_note(ctx, c)
            return
        e = ease(v)
        same = [(c[0], c[1], c[6]) for c in A] == [(c[0], c[1], c[6]) for c in B]
        bands = ((448, 478, self._hud_label), (488, 558, self._hud_value), (562, 592, self._hud_note))
        if not same:
            for y0, y1, fn in bands:
                self._roll(ctx, y0, y1, lambda dy: [fn(ctx, c, dy) for c in A],
                           lambda dy: [fn(ctx, c, dy) for c in B], e)
            return
        for ca, cb in zip(A, B):
            for (y0, y1, fn), idx in zip(bands, ((2,), (3, 5), (4,))):
                if all(ca[i] == cb[i] for i in idx):
                    fn(ctx, ca)
                else:
                    self._roll(ctx, y0, y1, lambda dy, c=ca, fn=fn: fn(ctx, c, dy),
                               lambda dy, c=cb, fn=fn: fn(ctx, c, dy), e)

    # ------------------------------------------------------------ headlines

    def _headlines(self, img, f, t):
        for (t_in, t_out, lines, n_in, n_out, style) in self.cues:
            if not (t_in - 1e-6 <= t < t_out + n_out / FPS):
                continue
            k_out = (t - t_out) * FPS
            a_out = 1.0 if (k_out < 0 or not n_out) else max(0.0, 1 - k_out / n_out)
            if a_out <= 0:
                continue
            surf, ctx = layer()
            gsurf, gctx = layer()
            tops, bots = [], []
            glows = []
            any_line = False
            for (s, kind, size, colr, base, la, t_line) in lines:
                k_in = (t - t_line) * FPS
                if k_in < -1e-6:
                    continue
                alpha = a_out
                if n_in and k_in < n_in:
                    alpha = min(alpha, k_in / n_in if style == "fade" else ease_out_cubic(k_in / n_in))
                if alpha <= 0:
                    continue
                any_line = True
                sc, dy = 1.0, 0.0
                if style == "pop" and k_in < n_in:
                    u = ease_out_cubic(k_in / n_in)
                    sc, dy = 0.92 + 0.08 * u, 18 * (1 - u)
                segs = s if isinstance(s, list) else [(s, colr, None)]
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
                for seg, sc_col, gcol in segs:
                    ctx.set_source_rgba(*rgb(sc_col), la * alpha)
                    ctx.move_to(x, base)
                    ctx.show_text(seg)
                    if gcol:
                        glows.append((gcol, alpha))
                        gctx.set_source_rgba(*rgb(gcol), alpha)
                        gctx.move_to(x, base)
                        gctx.show_text(seg)
                    x += ctx.text_extents(seg).x_advance
                ctx.restore()
                gctx.restore()
                tops.append(base - size)
                bots.append(base + size * 0.3)
            if not any_line:
                continue
            y0, y1 = max(0, int(min(tops) - 60)), min(H, int(max(bots) + 60))
            trgb, ta = surf_rgba(surf)
            band = slice(y0, y1)
            a_band = ta[band]
            if glows:
                grgb, ga = surf_rgba(gsurf)
                gl = cv2.GaussianBlur(grgb[band], (0, 0), 12) * 1.1
                img[band] += gl
            sh = np.roll(cv2.GaussianBlur(a_band, (0, 0), 10) * 0.65, 3, axis=0)
            img[band] *= (1 - sh)[..., None]
            img[band] *= (1 - a_band)[..., None]
            img[band] += trgb[band]
        np.clip(img, 0, 1, out=img)
