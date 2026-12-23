"""The abc conjecture as a sky. Every sum a + b = c (a < b, no shared factor) is a point: x = log10 of its prime
product rad(abc), y = log10(c / rad(abc)). The horizon y = 0 is "c = prime product"; ordinary sums fall below it as
violet dust, and the rare hits (prime product smaller than c) shine above it as stars. Tilt = ln c / ln rad(abc), so a
star of tilt q sits on the ray y = (q - 1) x from the corner. Two worked examples (4 + 9 = 13, 1 + 8 = 9), the 1,501
sums below 100 (6 hits), then every sum below 10^8 (8,987 hits, the record 2 + 3^10 109 = 23^5 at tilt 1.6299), then a
beam raised from the corner: every star under it goes dark, and it parks at tilt 1.627 with one star left above it.
The first 2.4 s continue the end of the loop.
    frame(f) -> uint8 1080x1920 RGB"""

import json
import math
import os
import sys

import cairo
import cv2
import numba as nb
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
SLATE, VIOLET, LILAC, INK = "#7C88B5", "#6B4BD8", "#A99BFF", "#0A0E1C"
AXIS = "#A9B3DA"                                  # a lighter slate for the chart's small labels (legible on a phone)
LAB = 24                                          # size of the chart's small labels
CX = 470
X2 = 500                                          # the HUD's second cell
MAX_TEXT_W = 820
N_MAX = 10 ** 8
BELOW = 100                                       # the small-sums beat: every c < 100
# the chart panel (screen) and the camera windows (chart units: x = log10 rad, y = log10(c / rad))
PX0, PX1, PY0, PY1 = 100, 1000, 650, 1520
PW, PH = PX1 - PX0, PY1 - PY0
CAM_A = (0.0, 3.0, -1.2, 2.2)                     # the corner: the rule, the hit, below 100
CAM_B = (0.0, 4.4, -2.2, 0.9)                     # the rain of the sums below 100
CAM_F = (0.0, 8.6, -2.0, 3.4)                     # the full window
CAM_R = (1.83, 5.03, 1.545, 3.555)                # close on the record (at screen 760, 1050)
CARD = (112, 652, 724, 1004)                      # the record card (x0, y0, x1, y1)
# timeline (effective seconds)
RULE = (2.9, 6.4)
HITB = (6.4, 9.4)
RAIN = (9.45, 11.05)                              # c runs 3 -> 99
SEARCH = (12.4, 17.6)                             # c runs 100 -> 10^8 on a log schedule
RAIN_C9 = RAIN[0] + (9 - 3) / 96.0 * (RAIN[1] - RAIN[0])   # the count reaches 1 + 8 = 9: the counters come in
TO_B = (9.4, 9.95)                                # the corner -> the rain camera
ZOOM = (12.4, 13.9)                               # the rain camera -> the full window
REC_IN, REC_OUT = (17.55, 18.15), (21.25, 21.8)   # close on the record, and back
BEAM_ON, BEAM_T0, BEAM_T1 = 21.6, 21.8, 25.75     # the beam appears, starts to rise, parks
PARK = 1.627                                      # the beam parks here, between the two best stars
GLINT_P = 2.5                                     # a glint runs up the parked beam every 2.5 s
# headline windows (effective seconds), shared with the sound
CHAOS_CUE, REC_CUE = (15.15, 17.5), (17.6, 21.2)
BEAM_CUE, CONJ_CUE, NEWS_CUE = (21.35, 23.65), (23.75, 26.25), (26.35, 29.35)
HOOK_BACK = 29.45
# the record card's lines, in seconds after the close-up lands (REC_IN[1])
CARD_IN, CARD_CHIPS, CARD_CHIP_DT, CARD_RAD, CARD_RATIO, CARD_TILT, CARD_DEF = -0.45, -0.35, 0.08, 0.1, 0.45, 0.8, 0.95
_LOGC = PchipInterpolator([12.4, 13.4, 14.6, 15.3, 17.6], [2.0, 4.0, 6.0, math.log10(6436343), 8.0])
_BEAM = PchipInterpolator([BEAM_T0, BEAM_T0 + 2.05, BEAM_T0 + 3.15, BEAM_T1, BEAM_T1 + 0.8],
                          [1.0, 1.3, 1.56, PARK, PARK])
PRIME_COL = {2: CYAN, 3: MAGENTA, 5: AMBER, 7: WHITE}
DUST_K, DUST_REF, DUST_ALPHA = 0.3, 40.0, 0.42    # dust tone curve: log(1 + density / K), full at REF
# the worked examples, on a 3-second clock stretched to each beat
EX_EQ, EX_CHIPS, EX_MERGE, EX_SLIDE, EX_RAD, EX_CMP, EX_DROP = 0.05, 0.45, (1.15, 0.4), (1.6, 0.4), 1.9, 2.15, (2.55, 0.4)
EX_LAND = EX_DROP[0] + EX_DROP[1]
EX_K = {"4+9": (RULE[1] - RULE[0]) / 3.0, "1+8": (HITB[1] - HITB[0]) / 3.0}
LAND_RULE, LAND_HIT = RULE[0] + EX_LAND * EX_K["4+9"], HITB[0] + EX_LAND * EX_K["1+8"]
EQ_SIZE, EQ_Y, CHIP, CHIP_Y, PROD_Y, CMP_Y = 108, 800, 40, 895, 1000, 1100


def fmt(n):
    return f"{int(n):,}"


def c_float(te):
    """How far the count of c has got at effective time te (0 before it starts)."""
    if te < RAIN[0]:
        return 0.0
    if te < RAIN[1]:
        return 3.0 + 96.0 * (te - RAIN[0]) / (RAIN[1] - RAIN[0])
    if te < SEARCH[0]:
        return 99.0
    if te < SEARCH[1]:
        return float(10 ** _LOGC(te))
    return float(N_MAX - 1)


def beam_tilt(te):
    if te < BEAM_T0:
        return 1.0
    if te < BEAM_T1:
        return float(_BEAM(te))
    return PARK


def glint_pos(te):
    """(how far along the parked beam, 0..1; its brightness) for the glint, or None. It starts 0.6 s after the beam
    parks and repeats every GLINT_P seconds, so it runs on through the loop point and the hook."""
    t0 = BEAM_T1 + 0.6
    if te < t0:
        return None
    ph = ((te - t0) / GLINT_P) % 1.0
    run = 0.5                                     # half of each period travelling, half resting
    if ph >= run:
        return None
    s = ph / run
    return s, math.sin(math.pi * s) ** 0.8


def first_time(fn, value, lo, hi):
    """Smallest te in [lo, hi] with fn(te) >= value (fn non-decreasing), by bisection."""
    if fn(lo) >= value:
        return lo
    for _ in range(60):
        mid = (lo + hi) / 2
        if fn(mid) >= value:
            hi = mid
        else:
            lo = mid
    return hi


def ex_clock(te):
    """(which example, its 3-second clock) during the rule and hit beats."""
    if RULE[0] <= te < HITB[0]:
        return "4+9", (te - RULE[0]) / EX_K["4+9"]
    if HITB[0] <= te < HITB[1] + 0.3:
        return "1+8", (te - HITB[0]) / EX_K["1+8"]
    return None, None


def appear_times(C):
    """When the count reaches each c (the star appears): exact for the rain, by inverting the log schedule."""
    C = np.asarray(C, np.float64)
    out = RAIN[0] + (C - 3) / 96.0 * (RAIN[1] - RAIN[0])
    tt = np.linspace(SEARCH[0], SEARCH[1], 400001)
    cc = 10 ** _LOGC(tt)
    big = C >= 100
    j = np.clip(np.searchsorted(cc, C[big], side="left"), 0, len(tt) - 1)
    out[big] = tt[j]
    return out


def cool_times(Q):
    """When the rising beam reaches each tilt (the star goes dark); never for the stars above the parked beam."""
    tt = np.linspace(BEAM_T0, BEAM_T1, 400001)
    bb = _BEAM(tt)
    j = np.clip(np.searchsorted(bb, Q, side="left"), 0, len(tt) - 1)
    return np.where(np.asarray(Q) < PARK, tt[j], 1e9)


def mote_times(sm):
    """When each sum below 100 starts to fall (in order of c); 4 + 9 = 13 dropped in at the end of the rule beat."""
    out = np.array([RAIN[0] + (c - 3) / 96.0 * (RAIN[1] - RAIN[0]) + 0.012 * (k % 3)
                    for k, (a, b, c) in enumerate(sm)])
    ex = np.array([(int(a), int(b)) == (4, 9) for a, b, c in sm])
    out[ex] = LAND_RULE - 10.0                          # long landed
    return out


def sums_words(s):
    """An exact count as (number, unit): every digit below 10^9, then rounded to 3 significant figures and a word."""
    if s < 10 ** 9:
        return fmt(s), ""
    units = (("BILLION", 10 ** 9), ("TRILLION", 10 ** 12), ("QUADRILLION", 10 ** 15))
    for k, (unit, val) in enumerate(units):
        v = s / val
        for dec in (2, 1, 0):
            if v < 10 ** (3 - dec) - 0.5 * 10 ** (-dec):          # stays 3 significant figures after rounding
                return f"{v:.{dec}f}", unit
    raise ValueError(s)


@nb.njit(cache=True)
def splat(img, xs, ys, ws):
    h, w = img.shape
    for i in range(xs.shape[0]):
        x, y = xs[i], ys[i]
        if x < 0 or y < 0 or x >= w - 1 or y >= h - 1:
            continue
        ix, iy = int(x), int(y)
        fx, fy = x - ix, y - iy
        img[iy, ix] += ws[i] * (1 - fx) * (1 - fy)
        img[iy, ix + 1] += ws[i] * fx * (1 - fy)
        img[iy + 1, ix] += ws[i] * (1 - fx) * fy
        img[iy + 1, ix + 1] += ws[i] * fx * fy


@nb.njit(cache=True)
def stars(img, xs, ys, sig, amp, cols, y_lo, y_hi):
    """Gaussian star splats (linear light, additive) clipped to rows y_lo..y_hi."""
    w = img.shape[1]
    for i in range(xs.shape[0]):
        if amp[i] <= 0.0:
            continue
        s = sig[i]
        r = int(3.0 * s) + 1
        cx, cy = xs[i], ys[i]
        x0, x1 = max(0, int(cx) - r), min(w - 1, int(cx) + r + 1)
        y0, y1 = max(y_lo, int(cy) - r), min(y_hi - 1, int(cy) + r + 1)
        inv = 1.0 / (2.0 * s * s)
        for yy in range(y0, y1 + 1):
            dy2 = (yy + 0.5 - cy) ** 2
            for xx in range(x0, x1 + 1):
                g = amp[i] * math.exp(-((xx + 0.5 - cx) ** 2 + dy2) * inv)
                img[yy, xx, 0] += g * cols[i, 0]
                img[yy, xx, 1] += g * cols[i, 1]
                img[yy, xx, 2] += g * cols[i, 2]


def lerp_cam(c0, c1, u):
    """Zoom between two windows: the spans change geometrically and the low edges follow in step, so the window
    ends exactly on c1."""
    out = []
    for (a0, a1), (b0, b1) in (((c0[0], c0[1]), (c1[0], c1[1])), ((c0[2], c0[3]), (c1[2], c1[3]))):
        s = math.exp(math.log(a1 - a0) + (math.log(b1 - b0) - math.log(a1 - a0)) * u)
        k = (s - (a1 - a0)) / ((b1 - b0) - (a1 - a0)) if abs((b1 - b0) - (a1 - a0)) > 1e-12 else u
        lo = a0 + (b0 - a0) * k
        out += [lo, lo + s]
    return tuple(out)


class Scene:
    def __init__(self, data_path):
        d = np.load(data_path)
        with open(data_path.replace(".npz", ".json")) as fh:
            self.meta = m = json.load(fh)
        self.A, self.B, self.C, self.R = d["A"], d["B"], d["C"], d["R"]
        self.Q, self.X, self.Y = d["Q"], d["X"], d["Y"]
        self.grid, self.S = d["grid"], d["S"]
        self.dx, self.dy, self.dc = d["dust_x"].astype(np.float64), d["dust_y"].astype(np.float64), d["dust_c"]
        self.sm, self.sx, self.sy = d["small"], d["small_x"], d["small_y"]
        self.n = len(self.C)
        self.rec, self.ch = m["rec_index"], m["ch_index"]
        self.Qs = np.sort(self.Q)
        self.best = np.maximum.accumulate(self.Q)                    # running best tilt, in order of c
        # checks on what the scene shows
        assert self.n == m["hits"] == 8987 and int(self.S[-1]) == m["sums_covered"] and self.grid[-1] == N_MAX - 1
        assert (int(self.C[self.rec]), int(self.C[self.ch])) == (6436343, 48234496)
        assert int(self.S[np.searchsorted(self.grid, 99)]) == m["below100"]["sums"] == 1501
        assert sums_words(m["sums_covered"]) == ("1.52", "QUADRILLION")
        rq = m["record"]
        assert abs(rq["rad"] ** round(rq["tilt"], 2) / rq["c"] - 1) < 0.005     # 15,042^1.63 is within 0.5% of c
        # the beam parks between the two best tilts, leaving exactly one star above it
        assert m["second_q"] < PARK < m["max_q"] and self.above(PARK) == 1 and self.above(1.6) == 2
        assert (f"{PARK:.3f}", f"{m['second_q']:.4f}", f"{m['max_q']:.4f}") == ("1.627", "1.6260", "1.6299")
        # chart positions of the record and the runner-up (the runner-up sits higher, but on a lower ray)
        ch = m["challenger"]
        assert (f"{self.X[self.rec]:.3f}", f"{self.Y[self.rec]:.3f}") == ("4.177", "2.631")
        assert (f"{self.X[self.ch]:.3f}", f"{self.Y[self.ch]:.3f}") == ("4.725", "2.958")
        assert (f"{math.log10(ch['rad']):.3f}", f"{math.log10(ch['c'] / ch['rad']):.3f}") == ("4.725", "2.958")
        assert self.Y[self.ch] > self.Y[self.rec] and self.Y[self.ch] / self.X[self.ch] < self.Y[self.rec] / self.X[self.rec]
        # the counters come in only once the count has reached 1 + 8 = 9, so HITS never reads 0 beside that star
        for f in range(int(RAIN[0] * FPS), int(RAIN[1] * FPS) + 2):
            if f / FPS >= RAIN_C9:
                assert self.hits_at(self.count_C(f / FPS)) >= 1, f
        # headline windows: at least 2.3 s each, in order, the hook back at 29.45 s
        wins = [CHAOS_CUE, REC_CUE, BEAM_CUE, CONJ_CUE, NEWS_CUE]
        assert all(b - a >= 2.3 - 1e-9 for a, b in wins) and NEWS_CUE[1] - NEWS_CUE[0] >= 3.0 - 1e-9
        assert all(wins[i][1] < wins[i + 1][0] for i in range(len(wins) - 1)) and NEWS_CUE[1] < HOOK_BACK
        # the record card holds its tilt lines for at least 2 s before it fades
        assert REC_OUT[0] - (REC_IN[1] + CARD_TILT + 0.25) >= 2.0 - 1e-9
        # when each star appears (the count reaches its c) and when the beam covers it
        self.t_app = appear_times(self.C)
        self.t_app[0] = LAND_HIT                                     # 1 + 8 = 9 lands at the end of the hit beat
        self.t_cool = cool_times(self.Q)
        self.t_rec, self.t_ch = float(self.t_app[self.rec]), float(self.t_app[self.ch])
        # star looks
        u = np.clip((self.Q - 1) / 0.63, 0, 1)
        self.st_sig = 0.95 + 1.25 * u
        self.st_amp = 0.42 + 0.5 * u
        rng = np.random.default_rng(75)                              # covered stars twinkle (a picture only)
        self.tw_f = rng.uniform(0.25, 0.6, self.n)
        self.tw_p = rng.uniform(0.0, 1.0, self.n)
        self.amber_l = np.array(srgb_to_linear(rgb(AMBER)), np.float32)
        self.slate_l = np.array(srgb_to_linear(rgb(SLATE)), np.float32)
        self.mag_l = np.array(srgb_to_linear(rgb(MAGENTA)), np.float32)
        self.dust_c0 = np.array(srgb_to_linear(rgb(VIOLET)), np.float32)
        self.dust_c1 = np.array(srgb_to_linear(rgb("#8FE3FF")), np.float32)
        # the sums below 100: rain times (4 + 9 = 13 is already in place after the rule beat)
        self.sm_t = mote_times(self.sm)
        self.sm_ex = np.array([(int(a), int(b)) == (4, 9) for a, b, c in self.sm])
        self.sm_hit = np.array([int(r_) < int(c) for r_, (a, b, c) in zip(d["small_rad"], self.sm)])
        assert int(self.sm_hit.sum()) == 6 and int(self.sm_ex.sum()) == 1
        # the ladder of records for the best-tilt ray
        self.ladder = m["ladder"]
        self.bg = self._background()
        self.cues = self._cues()

    # ------------------------------------------------------------ text

    def _cues(self):
        """The headlines. Every number in them comes from the sim's JSON (asserted against the brief's values)."""
        m = self.meta
        hook = [("Two AI teams say they proved this:", "black", 58, WHITE, 292, 1),
                ("a + b = c", "black", 116, WHITE, 420, 1)]
        b100 = m["below100"]
        e1 = m["examples"]["1+8"]
        hit_head = f"Almost always bigger. But {e1['a']} + {e1['b']} = {e1['c']}:"
        hit_line = (f"{e1['b']} = {spelled(e1['fb'])} and {e1['c']} = {spelled(e1['fc'])}, so just "
                    f"{' × '.join(str(p) for p in e1['primes'])} = {e1['rad']}.")
        assert hit_line == "8 = 2·2·2 and 9 = 3·3, so just 2 × 3 = 6."
        rec = m["record"]
        rec_eq = record_eq(rec)
        assert rec_eq == "2 + 3^{10}·109 = 23^{5}" and rec["year"] == 1987
        assert int(self.sm[:, 2].max()) == BELOW - 1 and len(self.sm) == b100["sums"]
        assert self.sums_at(BELOW - 1) == b100["sums"]            # the totient count agrees with the brute force
        below = (f"Below {BELOW} there are {fmt(b100['sums'])} such sums.",
                 f"Only {len(b100['hits'])} are hits. Can you find the other {len(b100['hits']) - 1}?")
        assert below == ("Below 100 there are 1,501 such sums.", "Only 6 are hits. Can you find the other 5?")
        # The record wins on TILT (the steepest ray from the corner), not on height: the runner-up, which appears at
        # c = 48,234,496 during this headline, sits higher on the chart but under the record's dashed ray.
        chaos = ("One star has the steepest tilt,", f"and nothing found since {rec['year']} beats it.")
        assert m["max_q"] == float(self.Q.max()) and m["higher_than_record_by_y"] == 1
        return [
            (0.0, 2.35, hook, 0, 6, "glow"),
            (2.95, 6.25, [("Take a + b = c with no shared factor.", "black", 56, WHITE, 312, 1),
                          ("Multiply the DIFFERENT primes in all three.", "dbold", 48, CYAN, 400, 1)], 8, 6, "pop"),
            (6.45, 9.25, [(hit_head, "black", 58, WHITE, 312, 1),
                          (hit_line, "dbold", 48, AMBER, 400, 1)], 8, 6, "pop"),
            (9.45, 12.25, [(below[0], "black", 58, WHITE, 312, 1),
                           (below[1], "dbold", 48, AMBER, 400, 1)], 8, 6, "pop"),
            (12.45, 14.95, [(f"So I checked every sum below {fmt(m['n_max'])}:", "black", 56, WHITE, 312, 1),
                            (f"{fmt(m['sums_covered'])} of them.", "black", 60, CYAN, 402, 1)], 8, 6, "pop"),
            (*CHAOS_CUE, [(chaos[0], "black", 62, WHITE, 312, 1),
                          (chaos[1], "dbold", 50, MAGENTA, 400, 1)], 6, 6, "chaos"),
            (*REC_CUE, [(f"The best ever found ({rec['discoverer']}, {rec['year']}):", "black", 58, WHITE, 312, 1),
                        (rec_eq, "black", 74, MAGENTA, 410, 1)], 8, 6, "pop"),
            (*BEAM_CUE, [("Now raise a beam from the corner.", "black", 60, WHITE, 312, 1),
                         ("Every star under it goes dark.", "dbold", 52, CYAN, 400, 1)], 8, 6, "pop"),
            (*CONJ_CUE, [("The abc conjecture: tilt it even a hair,", "black", 56, WHITE, 312, 1),
                         ("and only finitely many stars stay lit. Ever.", "dbold", 48, CYAN, 400, 1)], 6, 6,
             "chaos"),
            (*NEWS_CUE, [("Dec 2026: Levent Alpöge, with Claude,", "black", 58, WHITE, 252, 1),
                         ("and OpenAI each claimed a proof.", "dbold", 52, AMBER, 328, 1),
                         ("Mathematicians are still reading.", "dbold", 48, CYAN, 400, 1)], 8, 6, "pop"),
            (HOOK_BACK, DUR + 0.2, hook, 12, 0, "fadeglow"),
        ]

    def _background(self):
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        r = np.sqrt((xx - 540) ** 2 + (yy - 1080) ** 2)
        c0 = np.array(srgb_to_linear(rgb("#101528")), np.float32)
        c1 = np.array(srgb_to_linear(rgb("#05060C")), np.float32)
        u = np.clip(r / 1100, 0, 1)[..., None]
        return (c0 * (1 - u) + c1 * u).astype(np.float32)          # linear light

    # ------------------------------------------------------------ camera and counts

    def cam(self, te):
        if te < TO_B[0]:
            return CAM_A
        if te < TO_B[1]:
            return lerp_cam(CAM_A, CAM_B, smooth((te - TO_B[0]) / (TO_B[1] - TO_B[0])))
        if te < ZOOM[0]:
            return CAM_B
        if te < ZOOM[1]:
            return lerp_cam(CAM_B, CAM_F, smooth((te - ZOOM[0]) / (ZOOM[1] - ZOOM[0])))
        if REC_IN[0] <= te < REC_OUT[1]:
            if te < REC_IN[1]:
                return lerp_cam(CAM_F, CAM_R, smooth((te - REC_IN[0]) / (REC_IN[1] - REC_IN[0])))
            if te < REC_OUT[0]:
                return CAM_R
            return lerp_cam(CAM_R, CAM_F, smooth((te - REC_OUT[0]) / (REC_OUT[1] - REC_OUT[0])))
        return CAM_F

    @staticmethod
    def to_screen(cam, x, y):
        x0, x1, y0, y1 = cam
        return PX0 + (x - x0) / (x1 - x0) * PW, PY0 + (y1 - y) / (y1 - y0) * PH

    def count_C(self, te):
        """The largest c on the sim's grid that the count has reached (0 before it starts)."""
        cf = c_float(te)
        if cf < 3:
            return 0
        i = int(np.searchsorted(self.grid, math.floor(cf + 1e-9), side="right")) - 1
        return int(self.grid[i])

    def sums_at(self, C):
        if C < 3:
            return 0
        return int(self.S[int(np.searchsorted(self.grid, C, side="right")) - 1])

    def hits_at(self, C):
        return int(np.searchsorted(self.C, C, side="right"))

    def above(self, tilt):
        return int(self.n - np.searchsorted(self.Qs, tilt, side="right"))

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
        emis_st = np.zeros((H, W, 3), np.float32)
        a_c = a * smooth((te - 2.9) / 0.35)
        if a_c > 0:
            self._chart(lin, g, hud, emis_st, te, a_c)
        if RULE[0] <= te < HITB[1] + 0.3:
            self._example(g, hud, self.cam(te), te)
        g_rgb, g_a = surf_rgba(g_surf)
        emis = srgb_to_linear(g_rgb / np.maximum(g_a, 1e-4)[..., None]).astype(np.float32) * g_a[..., None]
        emis += emis_st
        small = cv2.resize(emis, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
        glow = cv2.resize(0.45 * cv2.GaussianBlur(small, (0, 0), 2.5) + 0.3 * cv2.GaussianBlur(small, (0, 0), 8),
                          (W, H), interpolation=cv2.INTER_LINEAR)
        e = 1 - np.exp(-1.4 * (emis + glow))
        img = linear_to_srgb(1 - (1 - lin) * (1 - e)).astype(np.float32)
        self._hud(hud, te, a)
        trgb, ta = surf_rgba(h_surf)
        over(img, trgb, ta)
        self._headlines(img, f, t)
        return dither(img, f)

    # ------------------------------------------------------------ the chart

    def _dust(self, lin, cam, C, a):
        n = int(np.searchsorted(self.dc, C, side="right"))
        if n == 0 or a <= 0:
            return
        x0, x1, y0, y1 = cam
        xs = (self.dx[:n] - x0) / (x1 - x0) * PW
        ys = (y1 - self.dy[:n]) / (y1 - y0) * PH
        acc = np.zeros((PH, PW), np.float64)
        splat(acc, xs, ys, np.ones(n))
        acc = cv2.GaussianBlur(acc.astype(np.float32), (0, 0), 1.1)
        # log density, on a fixed scale (the full window holds up to ~57 sums per pixel)
        v = np.clip(np.log1p(acc / DUST_K) / math.log1p(DUST_REF / DUST_K), 0, 1)
        col = self.dust_c0 + (self.dust_c1 - self.dust_c0) * (v ** 1.5)[..., None]
        reg = lin[PY0:PY1, PX0:PX1]
        reg += (col - reg) * (np.minimum(1.0, v * 1.25) ** 0.9 * DUST_ALPHA * a)[..., None]

    def _chart(self, lin, g, hud, emis_st, te, a):
        cam = self.cam(te)
        x0, x1, y0, y1 = cam
        C = self.count_C(te)
        ox, oy = self.to_screen(cam, 0.0, 0.0)                    # the corner
        # dust: every ordinary sum within x100 of its prime product, as the count reaches it
        if te >= SEARCH[0]:
            self._dust(lin, cam, C, a * smooth((te - SEARCH[0]) / 0.6))
        # axes and the horizon
        hud.save()
        hud.set_source_rgba(1, 1, 1, 0.22 * a)
        hud.set_line_width(2)
        hud.move_to(PX0, PY0)
        hud.line_to(PX0, PY1)
        hud.line_to(PX1, PY1)
        hud.stroke()
        font(hud, "bold", LAB)
        last_r = -1e9                                        # right edge of the last tick label drawn
        for k in range(1, 9):
            xx, _ = self.to_screen(cam, k, 0)
            if not (PX0 + 20 < xx < PX1 - 2):
                continue
            hud.set_source_rgba(1, 1, 1, 0.06 * a)
            hud.move_to(xx, PY0)
            hud.line_to(xx, PY1)
            hud.stroke()
            hud.set_source_rgba(1, 1, 1, 0.35 * a)              # a short tick under the axis anchors each label
            hud.move_to(xx, PY1)
            hud.line_to(xx, PY1 + 7)
            hud.stroke()
            lab = {1: "10", 2: "100", 3: "1,000", 4: "10,000"}.get(k, f"10^{{{k}}}")
            w = rich_width(hud, lab, "bold", LAB)
            lx = min(xx - w / 2, 935 - w)                     # the last one ends at its tick, left of the buttons
            room = min(1.0, max(0.0, (lx - last_r - 10) / 18))   # give way rather than crowd the previous label
            if room <= 0:
                continue
            hud.set_source_rgba(1, 1, 1, 0.62 * a * room)
            rich_show(hud, lab, "bold", LAB, lx, PY1 + 34)
            last_r = lx + w
        hud.set_source_rgba(*rgb(AXIS), 0.9 * a)
        lab = "PRIME PRODUCT (LOG SCALE)"
        font(hud, "bold", LAB)
        show_tracked(hud, lab, 930 - tracked_width(hud, lab, 0.08 * LAB), PY1 + 70, 0.08 * LAB)
        for k, lab in ((1, "×10"), (2, "×100"), (3, "×1,000")):
            _, yy = self.to_screen(cam, 0, k)
            if PY0 + 12 < yy < PY1 - 12:
                font(hud, "bold", LAB)
                hud.set_source_rgba(1, 1, 1, 0.62 * a)
                hud.move_to(PX0 - 10 - hud.text_extents(lab).x_advance, yy + 8)
                hud.show_text(lab)
                hud.set_source_rgba(1, 1, 1, 0.06 * a)
                hud.move_to(PX0, yy)
                hud.line_to(PX1, yy)
                hud.stroke()
        font(hud, "bold", LAB)
        hud.set_source_rgba(*rgb(AXIS), 0.95 * a * (1 - self._card_u(te)))
        show_tracked(hud, "c BEATS IT BY ↑", PX0 + 12, PY0 + 32, 0.08 * LAB)
        _, yy = self.to_screen(cam, 0, -1)                      # below the horizon: the prime product wins
        if PY0 + 12 < yy < PY1 - 12:
            font(hud, "bold", LAB)
            hud.set_source_rgba(*rgb(AXIS), 0.85 * a)
            hud.move_to(PX0 - 10 - hud.text_extents("÷10").x_advance, yy + 8)
            hud.show_text("÷10")
            hud.set_source_rgba(1, 1, 1, 0.06 * a)
            hud.move_to(PX0, yy)
            hud.line_to(PX1, yy)
            hud.stroke()
        hud.restore()
        # the horizon: c = prime product
        if PY0 < oy < PY1:
            g.set_source_rgba(*rgb(WHITE), 0.75 * a)
            g.set_line_width(2.2)
            g.move_to(PX0, oy)
            g.line_to(PX1, oy)
            g.stroke()
            a_h = a * np.clip((PY1 - 40 - oy) / 40, 0, 1)            # labels under the line, while there is room
            font(hud, "bold", 24)
            hud.set_source_rgba(*rgb(WHITE), 0.9 * a_h)
            hud.move_to(PX0 + 12, oy + 32)
            hud.show_text("c = prime product")
            a_d = a * smooth((te - SEARCH[0] - 0.4) / 0.5) * np.clip((PY1 - 110 - oy) / 40, 0, 1)
            if a_d > 0:
                font(hud, "bold", LAB)
                hud.set_source_rgba(*rgb(AXIS), 0.95 * a_d)
                show_tracked(hud, "DUST: EVERY ORDINARY SUM", PX0 + 12, oy + 66, 0.08 * LAB)
                show_tracked(hud, "DOWN TO ÷100", PX0 + 12, oy + 96, 0.08 * LAB)
            a_l = a * (1 - smooth((te - SEARCH[0]) / 0.4))          # side labels: only while the corner is shown
            if a_l > 0:
                font(hud, "bold", LAB)
                hud.set_source_rgba(*rgb(AMBER), 0.9 * a_l)
                lab = "HITS ↑"
                show_tracked(hud, lab, 930 - tracked_width(hud, lab, 0.1 * LAB), oy - 14, 0.1 * LAB)
                hud.set_source_rgba(*rgb(AXIS), 0.95 * a_l)
                lab = "ORDINARY SUMS ↓"
                show_tracked(hud, lab, 930 - tracked_width(hud, lab, 0.1 * LAB), oy + 34, 0.1 * LAB)
        # the sums below 100, raining down (4 + 9 = 13 is there from the rule beat on)
        if LAND_RULE <= te < SEARCH[0] + 0.8:
            self._rain(hud, cam, te, a * (1 - smooth((te - SEARCH[0]) / 0.6)))
        # the best-tilt ray
        self._best_ray(hud, cam, te, C, a)
        # the beam
        if te >= BEAM_ON:
            self._beam(g, hud, cam, te, a * smooth((te - BEAM_ON) / 0.3))
        # the stars
        self._stars(g, hud, emis_st, cam, te, C, a)
        # the record card
        if REC_IN[0] <= te < REC_OUT[1]:
            self._record_card(hud, g, cam, te, a)

    def _rain(self, hud, cam, te, a):
        if a <= 0:
            return
        sx, sy = self.to_screen(cam, self.sx, self.sy)
        age = te - self.sm_t
        fall = 0.45
        hud.save()
        hud.rectangle(PX0, PY0, PW, PH)                   # the motes start inside the chart, clear of the HUD
        hud.clip()
        for i in range(len(self.sm)):
            if self.sm_hit[i] or age[i] < 0 or sx[i] > PX1 + 5:
                continue
            u = min(1.0, age[i] / fall)
            ytop = PY0 + 6
            y = ytop + (sy[i] - ytop) * u * u
            if y > PY1 + 10:
                continue
            al = a * (0.75 if u < 1 else 0.6) * min(1.0, age[i] / 0.1)
            hud.set_source_rgba(*rgb(SLATE), al)
            hud.new_sub_path()
            hud.arc(sx[i], y, 3.2, 0, 2 * math.pi)
            hud.fill()
        hud.restore()
        # labels after the rain: 1 + 8 = 9 and five question marks
        a_l = a * smooth((te - RAIN[1] - 0.2) / 0.3) * (1 - smooth((te - SEARCH[0]) / 0.3))
        if a_l > 0:
            for k, (h_a, h_b, h_c) in enumerate(self.meta["below100"]["hits"]):
                i = int(np.flatnonzero((self.C == h_c) & (self.A == h_a))[0])
                x, y = self.to_screen(cam, self.X[i], self.Y[i])
                if k == 0:
                    font(hud, "black", 30)
                    lab = f"{h_a} + {h_b} = {h_c}"
                    hud.set_source_rgba(*rgb(AMBER), a_l)
                    hud.move_to(x - hud.text_extents(lab).x_advance / 2, y - 22)
                    hud.show_text(lab)
                else:
                    font(hud, "black", 30)
                    left = self.X[i] < 1.55
                    w = hud.text_extents("?").x_advance
                    hud.set_source_rgba(*rgb(AMBER), a_l)
                    hud.move_to(x - 14 - w if left else x + 13, y + 11)
                    hud.show_text("?")

    def _best_now(self, te, C):
        """(tilt to draw the ray at, index of the best star) with a short swing when a record appears."""
        k = self.hits_at(C)
        if te < RAIN[0] or k == 0:
            if te >= self.t_app[0]:
                return float(self.Q[0]), 0
            return None, None
        i = int(np.argmax(self.Q[:k]))
        q = float(self.Q[i])
        # previous record
        prev = [d for d in self.ladder if d["i"] < i]
        if prev:
            dt = te - float(self.t_app[i])
            if dt < 0.3:
                q0 = prev[-1]["tilt"]
                q = q0 + (q - q0) * ease_out_cubic(dt / 0.3)
        return q, i

    def _ray_end(self, cam, q):
        """Where the ray of tilt q from the corner leaves the window (chart units)."""
        x0, x1, y0, y1 = cam
        s = q - 1
        xe = x1
        if s * xe > y1:
            xe = y1 / s
        return xe, s * xe

    def _best_ray(self, hud, cam, te, C, a):
        a_r = a * smooth((te - 9.5) / 0.4) * (1 - smooth((te - BEAM_ON) / 0.4))
        if a_r <= 0 or te < 9.5:
            return
        q, i = self._best_now(te, C)
        if q is None:
            return
        ox, oy = self.to_screen(cam, 0.0, 0.0)
        xe, ye = self._ray_end(cam, q)
        ex, ey = self.to_screen(cam, xe, ye)
        col = MAGENTA if i == self.rec else AMBER
        hud.save()
        hud.rectangle(PX0, PY0, PW, PH)
        hud.clip()
        hud.set_source_rgba(*rgb(col), 0.55 * a_r)
        hud.set_line_width(2)
        hud.set_dash([9, 9])
        hud.move_to(ox, oy)
        hud.line_to(ex, ey)
        hud.stroke()
        hud.set_dash([])
        hud.restore()
        a_l = a_r * (1 - smooth((te - SEARCH[0]) / 0.4))          # named while the corner is shown
        if a_l > 0:
            font(hud, "bold", LAB)
            lab = "BEST TILT"
            w = tracked_width(hud, lab, 0.1 * LAB)
            # above the ray, ending 85% of the way along its visible part: it glides with the camera (no jump when the
            # ray's end moves from the right edge to the top), stays inside the panel, and the dashes, which fall to
            # the left, stay below it
            px, py = ox + 0.85 * (ex - ox), oy + 0.85 * (ey - oy)
            lx, ly = min(px, 930.0) - w, py - 14
            assert ly - 0.75 * LAB >= PY0 + 4, (te, ly)
            hud.set_source_rgba(*rgb(col), 0.9 * a_l)
            show_tracked(hud, lab, lx, ly, 0.1 * LAB)

    def _beam(self, g, hud, cam, te, a):
        if a <= 0:
            return
        q = beam_tilt(te)
        ox, oy = self.to_screen(cam, 0.0, 0.0)
        xe, ye = self._ray_end(cam, q)
        ex, ey = self.to_screen(cam, xe, ye)
        ang = math.atan2(ey - oy, ex - ox)                   # screen angle of the upper edge
        L = 1500.0
        pulse = 0.85 + 0.15 * math.sin(2 * math.pi * te / 2.0)
        g.save()
        g.rectangle(PX0, PY0, PW, PH)
        g.clip()
        width = math.radians(3.0)
        nsub = 14
        for k in range(nsub):
            a0 = ang + width * k / nsub
            a1 = ang + width * (k + 1) / nsub
            al = a * 0.30 * (1 - k / nsub) ** 1.6 * pulse
            grad = cairo.RadialGradient(ox, oy, 0, ox, oy, L)
            cr, cg, cb = rgb(CYAN)
            grad.add_color_stop_rgba(0, cr, cg, cb, al)
            grad.add_color_stop_rgba(1, cr, cg, cb, al * 0.45)
            g.set_source(grad)
            g.move_to(ox, oy)
            g.line_to(ox + L * math.cos(a0), oy + L * math.sin(a0))
            g.line_to(ox + L * math.cos(a1), oy + L * math.sin(a1))
            g.close_path()
            g.fill()
        g.set_source_rgba(*rgb(CYAN), 0.9 * a)
        g.set_line_width(2.4)
        g.move_to(ox, oy)
        g.line_to(ox + L * math.cos(ang), oy + L * math.sin(ang))
        g.stroke()
        # once parked, a glint runs up the beam every GLINT_P seconds (it moves nothing that is counted)
        gs = glint_pos(te)
        if gs is not None:
            s, env = gs
            gx, gy = ox + s * (ex - ox), oy + s * (ey - oy)
            for rad_, col, al in ((26.0, CYAN, 0.5), (8.0, WHITE, 0.95)):
                grad = cairo.RadialGradient(gx, gy, 0, gx, gy, rad_)
                cr, cg, cb = rgb(col)
                grad.add_color_stop_rgba(0, cr, cg, cb, al * env * a)
                grad.add_color_stop_rgba(1, cr, cg, cb, 0)
                g.set_source(grad)
                g.new_sub_path()
                g.arc(gx, gy, rad_, 0, 2 * math.pi)
                g.fill()
        g.restore()
        # the tilt readout rides the tip
        font(hud, "black", 26)
        lab = f"TILT {q:.3f}"
        w = hud.text_extents(lab).x_advance
        if ey <= PY0 + 2:
            tx, ty = min(ex + 14, 930 - w), PY0 + 40
        else:
            tx, ty = 930 - w, min(ey - 16, PY1 - 16)
        hud.set_source_rgba(*rgb(INK), 0.8 * a)                # a dark backing keeps it clean over the stars
        rounded(hud, tx - 10, ty - 27, w + 20, 36, 10)
        hud.fill()
        hud.set_source_rgba(*rgb(CYAN), a)
        hud.move_to(tx, ty)
        hud.show_text(lab)

    def _stars(self, g, hud, emis_st, cam, te, C, a):
        k = self.hits_at(C) if te >= RAIN[0] else 0
        show = np.zeros(self.n, bool)
        show[:k] = True
        if te >= self.t_app[0]:
            show[0] = True
        if not show.any():
            return
        idx = np.flatnonzero(show)
        xs, ys = self.to_screen(cam, self.X[idx], self.Y[idx])
        ok = (xs > PX0 - 10) & (xs < PX1 + 10) & (ys > PY0 - 10) & (ys < PY1 + 10)
        idx, xs, ys = idx[ok], xs[ok], ys[ok]
        age = te - self.t_app[idx]
        pop = np.exp(-np.maximum(age, 0) / 0.14)
        cool = np.clip((te - self.t_cool[idx]) / 0.2, 0, 1)
        zoom = (CAM_F[1] - CAM_F[0]) / (cam[1] - cam[0])           # bigger, brighter stars when the camera is close
        sig = self.st_sig[idx] * (1 + 1.2 * pop) * zoom ** 0.55
        amp = self.st_amp[idx] * (1 + 2.2 * pop) * (1 - 0.7 * cool) * a * zoom ** 0.4
        # covered stars twinkle gently around their cooled brightness (a function of absolute time)
        amp *= 1 + 0.5 * cool * (np.sin(2 * math.pi * (te * self.tw_f[idx] + self.tw_p[idx])) * 0.5)
        cols = self.amber_l[None, :] * (1 - cool[:, None]) + self.slate_l[None, :] * cool[:, None]
        is_rec = idx == self.rec
        if is_rec.any():
            amp[is_rec] = 0                      # drawn separately below
        a_six = a * (1 - smooth((te - SEARCH[0]) / 0.5))          # the hits below 100 get a crisp core while
        if a_six > 0:                                              # the corner is shown
            for i, x, y, ag in zip(idx, xs, ys, age):
                if self.C[i] < 100 and ag >= 0:
                    hud.set_source_rgba(*rgb(AMBER), a_six * min(1.0, ag / 0.1 + 0.3))
                    hud.new_sub_path()
                    hud.arc(x, y, 4.5, 0, 2 * math.pi)
                    hud.fill()
        stars(emis_st, xs.astype(np.float64), ys.astype(np.float64), sig.astype(np.float64),
              amp.astype(np.float64), cols.astype(np.float64), PY0 - 12, PY1 + 12)
        # the record
        if is_rec.any() and te >= self.t_rec:
            x, y = self.to_screen(cam, self.X[self.rec], self.Y[self.rec])
            dt = te - self.t_rec
            flare = math.exp(-dt / 0.35)
            pul = 0.5 + 0.5 * math.sin(2 * math.pi * te / 1.2)
            zr = zoom ** 0.35
            one = np.array([x], np.float64), np.array([y], np.float64)
            stars(emis_st, one[0], one[1], np.array([(3.2 + 3.0 * flare) * zr]),
                  np.array([(1.3 + 0.5 * pul + 3.0 * flare) * a]), self.mag_l[None, :].astype(np.float64),
                  PY0 - 40, PY1 + 12)
            g.set_source_rgba(*rgb(MAGENTA), (0.4 + 0.4 * pul) * a)
            g.set_line_width(3)
            g.new_sub_path()
            g.arc(x, y, (16 + 7 * pul) * zr, 0, 2 * math.pi)
            g.stroke()
            hud.set_source_rgba(*rgb(MAGENTA), a)            # a crisp core, so it reads on top of the beam
            hud.new_sub_path()
            hud.arc(x, y, 5.5 * zr, 0, 2 * math.pi)
            hud.fill()
            hud.set_source_rgba(1, 1, 1, 0.9 * a)
            hud.new_sub_path()
            hud.arc(x, y, 2.2 * zr, 0, 2 * math.pi)
            hud.fill()
            if dt < 1.0:                         # expanding flare ring
                g.set_source_rgba(*rgb(MAGENTA), 0.8 * (1 - dt) * a)
                g.set_line_width(3)
                g.new_sub_path()
                g.arc(x, y, 18 + 120 * ease_out_cubic(dt), 0, 2 * math.pi)
                g.stroke()
            self._record_label(hud, x, y, te, a)
        # the challenger
        if k > self.ch and te < REC_IN[0] + 0.3:
            x, y = self.to_screen(cam, self.X[self.ch], self.Y[self.ch])
            dt = te - self.t_ch
            if dt < 0.8:
                g.set_source_rgba(*rgb(AMBER), 0.8 * (1 - dt / 0.8) * a)
                g.set_line_width(3)
                g.new_sub_path()
                g.arc(x, y, 14 + 70 * ease_out_cubic(dt / 0.8), 0, 2 * math.pi)
                g.stroke()
            blink = 1.0 if dt > 0.7 else (1.0 if (dt * 6) % 1 < 0.6 else 0.25)
            a_t = a * smooth(dt / 0.1) * blink * (1 - smooth((te - REC_IN[0]) / 0.25))
            if a_t > 0:
                font(hud, "black", 26)
                lab = f"so close: {self.Q[self.ch]:.4f}"
                w = hud.text_extents(lab).x_advance
                hud.set_source_rgba(*rgb(AMBER), a_t)
                hud.move_to(x + 30 if x + 30 + w < 935 else x - 30 - w, y + 9)
                hud.show_text(lab)

    def _record_label(self, hud, x, y, te, a):
        """'2 + 6,436,341 = 6,436,343' when it flares; '2 + 3^10·109 = 23^5' from the beam on."""
        r = self.meta["record"]
        a1 = a * smooth((te - self.t_rec) / 0.2) * (1 - smooth((te - REC_IN[0]) / 0.3))
        a2 = a * smooth((te - REC_OUT[1] + 0.2) / 0.4) if te < 30 else a
        for lab, al, size in ((f"{r['a']} + {fmt(r['b'])} = {fmt(r['c'])}", a1, 30),
                              (record_eq(r), a2, 36)):
            if al <= 0:
                continue
            w = rich_width(hud, lab, "black", size)
            hud.set_source_rgba(*rgb(MAGENTA), al)
            rich_show(hud, lab, "black", size, max(PX0 + 10, x - 26 - w), y + 12)

    def _card_u(self, te):
        """How much of the record card is showing."""
        if not (REC_IN[0] <= te < REC_OUT[1]):
            return 0.0
        return smooth((te - REC_IN[1] - CARD_IN) / 0.3) * (1 - smooth((te - REC_OUT[0]) / 0.3))

    def _record_card(self, hud, g, cam, te, a):
        """Close on the record: its primes, their product, how far c beats it, and its tilt (the reel's only
        definition of tilt, held for 2 s before the card fades)."""
        u = self._card_u(te) * a
        if u <= 0:
            return
        r = self.meta["record"]
        x0, y0, x1, y1 = CARD
        t1 = REC_IN[1]
        hud.save()
        rounded(hud, x0, y0, x1 - x0, y1 - y0, 22)
        hud.set_source_rgba(*rgb("#070A16"), 0.92 * u)
        hud.fill_preserve()
        hud.set_source_rgba(*rgb(MAGENTA), 0.6 * u)
        hud.set_line_width(2)
        hud.stroke()
        sx, sy = self.to_screen(cam, self.X[self.rec], self.Y[self.rec])
        hud.move_to(x1 - 40, y1)
        hud.line_to(sx - 14, sy - 14)
        hud.stroke()
        font(hud, "bold", LAB)
        hud.set_source_rgba(1, 1, 1, 0.62 * u)
        show_tracked(hud, "ITS PRIMES", x0 + 26, y0 + 42, 0.12 * LAB)
        # chips 2 x 3 x 109 x 23 = 15,042
        x = x0 + 26
        cy = y0 + 94
        for j, p in enumerate(r["rad_primes"]):
            v = smooth((te - (t1 + CARD_CHIPS + CARD_CHIP_DT * j)) / 0.2) * u
            w = chip(hud, x, cy, p, 32, v)
            x += w + 10
            if j < len(r["rad_primes"]) - 1:
                font(hud, "black", 32)
                hud.set_source_rgba(1, 1, 1, 0.75 * v)
                hud.move_to(x, cy + 11)
                hud.show_text("×")
                x += hud.text_extents("×").x_advance + 10
        v = smooth((te - (t1 + CARD_RAD)) / 0.25) * u
        font(hud, "black", 44)
        hud.set_source_rgba(*rgb(WHITE), v)
        hud.move_to(x + 4, cy + 16)
        hud.show_text(f"= {fmt(r['rad'])}")
        v = smooth((te - (t1 + CARD_RATIO)) / 0.25) * u
        font(hud, "black", 34)
        hud.set_source_rgba(*rgb(AMBER), v)
        hud.move_to(x0 + 26, y0 + 176)
        hud.show_text(f"{fmt(r['c'])} is {r['ratio_round']} times bigger")
        v = smooth((te - (t1 + CARD_TILT)) / 0.25) * u
        q2 = f"{r['tilt']:.2f}"
        hud.set_source_rgba(*rgb(CYAN), v)
        rich_show(hud, f"tilt {q2}:  {fmt(r['rad'])}^{{{q2}}} ≈ {fmt(r['c'])}", "black", 32, x0 + 26, y0 + 240)
        v = smooth((te - (t1 + CARD_DEF)) / 0.25) * u
        font(hud, "bold", 28)
        hud.set_source_rgba(*rgb(WHITE), 0.92 * v)
        for k, line in enumerate(("tilt = the power that turns", "the prime product into c")):
            hud.move_to(x0 + 26, y0 + 290 + 36 * k)
            hud.show_text(line)
        hud.restore()

    # ------------------------------------------------------------ the worked examples

    def _example(self, g, hud, cam, te):
        key, T = ex_clock(te)
        if key is None:
            return
        ex = self.meta["examples"][key]
        is_hit = ex["hit"]
        a = smooth((T - EX_EQ) / 0.3)
        drop = smooth((T - EX_DROP[0]) / EX_DROP[1])
        a_all = a * (1 - drop)
        hot = AMBER if is_hit else MAGENTA
        # the sum, big
        parts = [str(ex["a"]), " + ", str(ex["b"]), " = ", str(ex["c"])]
        font(hud, "black", EQ_SIZE)
        widths = [hud.text_extents(p).x_advance for p in parts]
        x = CX - sum(widths) / 2
        centres = []
        if a_all > 0:
            sc = 0.9 + 0.1 * ease_out_back(min(1.0, max(0.0, (T - EX_EQ) / 0.3)))
            hud.save()
            hud.translate(CX, EQ_Y - 36)
            hud.scale(sc, sc)
            hud.translate(-CX, -(EQ_Y - 36))
            hud.set_source_rgba(*rgb(WHITE), a_all)
            for p, w in zip(parts, widths):
                hud.move_to(x, EQ_Y)
                hud.show_text(p)
                centres.append(x + w / 2)
                x += w
            hud.restore()
        else:
            for p, w in zip(parts, widths):
                centres.append(x + w / 2)
                x += w
        # prime chips under a, b and c (with repeats), then the repeats fuse, then the distinct primes slide down
        merge = smooth((T - EX_MERGE[0]) / EX_MERGE[1])
        slide = smooth((T - EX_SLIDE[0]) / EX_SLIDE[1])
        primes = ex["primes"]
        cw = [chip_width(hud, p, CHIP) for p in primes]
        font(hud, "black", 56)
        eq_lab = f"= {ex['rad']}"
        eq_w = hud.text_extents(eq_lab).x_advance
        gap_x = 54
        row_w = sum(cw) + gap_x * (len(primes) - 1) + 22 + eq_w
        tx = CX - row_w / 2
        target = {}
        for p, w in zip(primes, cw):
            target[p] = tx + w / 2
            tx += w + gap_x
        j_all = 0
        for col, key_f in enumerate(("fa", "fb", "fc")):
            chips = [p for p, e in ex[key_f] for _ in range(e)]
            num_x = centres[2 * col]
            if not chips:
                v = a_all * smooth((T - EX_CHIPS - 0.1) / 0.2)
                if v > 0:
                    font(hud, "bold", 24)
                    lab = "no primes"
                    hud.set_source_rgba(*rgb(SLATE), v)
                    hud.move_to(num_x - hud.text_extents(lab).x_advance / 2, CHIP_Y + 8)
                    hud.show_text(lab)
                continue
            ws = [chip_width(hud, p, CHIP) for p in chips]
            gap = 8
            total = sum(ws) + gap * (len(chips) - 1)
            xs, x = [], num_x - total / 2
            for w in ws:
                xs.append(x + w / 2)
                x += w + gap
            for j, (p, w) in enumerate(zip(chips, ws)):
                v = smooth((T - EX_CHIPS - 0.07 * j_all) / 0.22)
                j_all += 1
                grp = [xs[jj] for jj, pp in enumerate(chips) if pp == p]
                first = chips.index(p) == j
                mid = sum(grp) / len(grp)
                px = xs[j] + (mid - xs[j]) * merge
                al = a_all * v
                if not first:
                    al *= 1 - smooth((merge - 0.7) / 0.3)
                    if al <= 0:
                        continue
                    chip(hud, px - w / 2, CHIP_Y, p, CHIP, al)
                    continue
                if len(grp) > 1 and 0.85 < merge and slide < 1:
                    pop = math.sin(math.pi * min(1.0, (T - EX_MERGE[0] - EX_MERGE[1] * 0.85) / 0.25))
                else:
                    pop = 0.0
                px = px + (target[p] - px) * slide
                py = CHIP_Y + (PROD_Y - CHIP_Y) * slide
                if p in primes and col > 0 and any(p == q for q in
                                                   [pp for kk in ("fa", "fb", "fc")[:col] for pp, _ in ex[kk]]):
                    continue                      # (a prime in two numbers: not needed for these examples)
                s_ = CHIP * (1 + 0.18 * pop)
                chip(hud, px - chip_width(hud, p, s_) / 2, py, p, s_, al)
        # the product row
        v = a_all * smooth((slide - 0.6) / 0.4)
        if v > 0:
            font(hud, "black", 44)
            hud.set_source_rgba(1, 1, 1, 0.85 * v)
            for j in range(len(primes) - 1):
                mx = (target[primes[j]] + cw[j] / 2 + target[primes[j + 1]] - cw[j + 1] / 2) / 2
                hud.move_to(mx - hud.text_extents("×").x_advance / 2, PROD_Y + 14)
                hud.show_text("×")
            v2 = a_all * smooth((T - EX_RAD) / 0.2)
            if v2 > 0:
                font(hud, "black", 56)
                hud.set_source_rgba(*rgb(hot), v2)
                hud.move_to(target[primes[-1]] + cw[-1] / 2 + 22, PROD_Y + 20)
                hud.show_text(eq_lab)
        # the verdict: prime product against c
        v = a_all * smooth((T - EX_CMP) / 0.2)
        if v > 0:
            sign = "<" if is_hit else ">"
            lab = f"{ex['rad']} {sign} {ex['c']}"
            font(hud, "black", 64)
            w = hud.text_extents(lab).x_advance
            note = "prime product is SMALLER" if is_hit else "prime product is bigger"
            font(hud, "bold", 24)
            nw = hud.text_extents(note).x_advance
            x_l = CX - w / 2 - (70 if is_hit else 0)
            font(hud, "black", 64)
            hud.set_source_rgba(*rgb(hot), v)
            hud.move_to(x_l, CMP_Y)
            hud.show_text(lab)
            font(hud, "bold", 24)
            hud.set_source_rgba(*rgb(hot), 0.85 * v)
            hud.move_to(x_l + w / 2 - nw / 2, CMP_Y + 36)
            hud.show_text(note)
            if is_hit:
                st = ease_out_back(min(1.0, max(0.0, (T - EX_CMP) / 0.25)))
                hud.save()
                hud.translate(x_l + w + 82, CMP_Y - 22)
                hud.rotate(-0.16)
                hud.scale(0.5 + 0.5 * st, 0.5 + 0.5 * st)
                font(hud, "black", 40)
                sw = hud.text_extents("HIT").x_advance
                rounded(hud, -sw / 2 - 16, -32, sw + 32, 52, 10)
                hud.set_source_rgba(*rgb(AMBER), v)
                hud.set_line_width(4)
                hud.stroke()
                hud.move_to(-sw / 2, 9)
                hud.show_text("HIT")
                hud.restore()
        # it flies to its place on the chart: a grey mote below the horizon, or a star above it
        if 0 < drop < 1:
            tx_, ty_ = self.to_screen(cam, ex["x"], ex["y"])
            px, py = CX, EQ_Y - 36
            u = drop
            xx, yy = px + (tx_ - px) * u, py + (ty_ - py) * u - 90 * math.sin(math.pi * u)
            g.set_source_rgba(*rgb(AMBER if is_hit else SLATE), 0.95)
            g.new_sub_path()
            g.arc(xx, yy, 9 - 5 * u, 0, 2 * math.pi)
            g.fill()

    # ------------------------------------------------------------ the HUD

    def _hud(self, ctx, te, a):
        big = {str(c): 38 for c in range(10)}
        big.update({",": 17, ".": 17})
        lab_tr = 0.14 * 24

        def labels(l1, l2, l3, u, u3=None):
            font(ctx, "bold", 24)
            ctx.set_source_rgba(1, 1, 1, 0.55 * u)
            show_tracked(ctx, l1, 70, 470, lab_tr)
            show_tracked(ctx, l2, X2, 470, lab_tr)
            ctx.set_source_rgba(1, 1, 1, 0.55 * (u if u3 is None else u3))
            show_tracked(ctx, l3, 910 - tracked_width(ctx, l3, lab_tr), 470, lab_tr)

        def value(s, x, col, al, right=False, unit=""):
            font(ctx, "dbold", 60)
            w = cells_width(ctx, s, big)
            if right:
                x = x - w
            ctx.set_source_rgba(*rgb(col), al)
            show_cells(ctx, s, x, 545, big)
            if unit:
                font(ctx, "black", 22)
                ctx.set_source_rgba(*rgb(col), 0.85 * al)
                show_tracked(ctx, unit, x + w + 10, 545, 0.05 * 22)

        key, T = ex_clock(te)
        if te < RAIN[0]:
            if key is None:
                return
            ex = self.meta["examples"][key]
            if key == "4+9":
                u = smooth((te - RULE[0]) / 0.3) * (1 - smooth((te - HITB[0] + 0.12) / 0.12))
            else:
                u = smooth((te - HITB[0]) / 0.12) * (1 - smooth((te - RAIN[0] + 0.12) / 0.12))
            labels("SUM", "PRIME PRODUCT", "HIT?", u)
            font(ctx, "dbold", 60)
            ctx.set_source_rgba(*rgb(WHITE), u)
            ctx.move_to(70, 545)
            ctx.show_text(f"{ex['a']} + {ex['b']} = {ex['c']}")
            col = AMBER if ex["hit"] else MAGENTA
            v = u * smooth((T - EX_RAD) / 0.2)
            if v > 0:
                value(str(ex["rad"]), X2, col, v)
            v = u * smooth((T - EX_CMP) / 0.2)
            if v > 0:
                font(ctx, "dbold", 60)
                s = "YES" if ex["hit"] else "NO"
                ctx.set_source_rgba(*rgb(col), v)
                ctx.move_to(910 - ctx.text_extents(s).x_advance, 545)
                ctx.show_text(s)
            return
        u = smooth((te - RAIN_C9) / 0.2) * a                   # in once the count has reached 1 + 8 = 9
        C = self.count_C(te)
        s = self.sums_at(C)
        k = self.hits_at(C)
        beam = te >= BEAM_ON
        u_old = 1 - smooth((te - BEAM_ON) / 0.15) if beam else 1.0      # BEST TILT out, then ABOVE THE BEAM in
        u3 = smooth((te - BEAM_ON - 0.15) / 0.15) if beam else 0.0
        if beam:
            labels("SUMS COVERED", "HITS", "BEST TILT", u, u * u_old)
            labels("SUMS COVERED", "HITS", "ABOVE THE BEAM", 0.0, u * u3)
        else:
            labels("SUMS COVERED", "HITS", "BEST TILT", u)
        num, unit = sums_words(s)
        value(num, 70, WHITE, u, unit=unit)
        value(fmt(k), X2, AMBER, u)
        if u_old > 0 and k > 0:
            best = float(self.best[k - 1])
            col = MAGENTA if k > self.rec else AMBER
            value(f"{best:.4f}", 910, col, u * u_old, right=True)
        if beam:
            v = self.above(beam_tilt(te))
            value(fmt(v), 910, MAGENTA if v == 1 else CYAN, u * u3, right=True)

    # ------------------------------------------------------------ headlines

    def _headlines(self, img, f, t):
        for (t_in, t_out, lines, n_in, n_out, style) in self.cues:
            if not (t_in - 1e-6 <= t < t_out + n_out / FPS):
                continue
            k_in = (t - t_in) * FPS
            k_out = (t - t_out) * FPS
            alpha = 1.0
            if n_in and k_in < n_in:
                alpha = k_in / n_in if style in ("fade", "fadeglow") else ease_out_cubic(k_in / n_in)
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
            glow_lines = []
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
                glow_lines.append((base - size, base + size * 0.3))
            y0, y1 = max(0, int(min(tops) - 60)), min(H, int(max(bots) + 60))
            trgb, ta = surf_rgba(surf)
            band = slice(y0, y1)
            a_band = ta[band]
            if style in ("chaos", "glow", "fadeglow"):
                src = a_band
                if style != "chaos":             # the hook: only "a + b = c" glows
                    yl0, yl1 = glow_lines[-1]
                    rows = np.arange(y0, y1)[:, None]
                    src = a_band * ((rows >= yl0 - 10) & (rows <= yl1 + 10))
                gl = cv2.GaussianBlur(src, (0, 0), 14) * 0.8 * alpha
                img[band] += gl[..., None] * np.array(rgb(CYAN), np.float32)
            sh = np.roll(cv2.GaussianBlur(a_band, (0, 0), 10) * 0.65 * alpha, 3, axis=0)
            img[band] *= (1 - sh)[..., None]
            img[band] *= (1 - a_band * alpha)[..., None]
            img[band] += trgb[band] * alpha
        np.clip(img, 0, 1, out=img)


# ------------------------------------------------------------ drawing helpers


def spelled(factors):
    """[[2, 3]] -> '2·2·2'."""
    return "·".join(str(p) for p, e in factors for _ in range(e))


def powers(factors):
    """[[3, 10], [109, 1]] -> '3^{10}·109' (exponents become raised text)."""
    return "·".join(f"{p}^{{{e}}}" if e > 1 else str(p) for p, e in factors)


def record_eq(rec):
    assert rec["a"] + rec["b"] == rec["c"]
    assert math.prod(p ** e for p, e in rec["b_factors"]) == rec["b"]
    assert math.prod(p ** e for p, e in rec["c_factors"]) == rec["c"]
    return f"{rec['a']} + {powers(rec['b_factors'])} = {powers(rec['c_factors'])}"


def rounded(ctx, x, y, w, h, r):
    ctx.new_sub_path()
    ctx.arc(x + w - r, y + r, r, -math.pi / 2, 0)
    ctx.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
    ctx.arc(x + r, y + h - r, r, math.pi / 2, math.pi)
    ctx.arc(x + r, y + r, r, math.pi, 3 * math.pi / 2)
    ctx.close_path()


def chip_width(ctx, p, size):
    font(ctx, "dbold", size)
    return max(ctx.text_extents(str(p)).x_advance + size * 0.9, size * 1.45)


def chip(ctx, x, cy, p, size, a):
    """A rounded prime chip with its left edge at x, centred on cy; returns its width."""
    w = chip_width(ctx, p, size)
    if a <= 0:
        return w
    h = size * 1.5
    col = PRIME_COL.get(p, LILAC)
    rounded(ctx, x, cy - h / 2, w, h, h / 2)
    ctx.set_source_rgba(*rgb(col), 0.92 * a)
    ctx.fill()
    font(ctx, "dbold", size)
    s = str(p)
    ctx.set_source_rgba(*rgb(INK), a)
    ctx.move_to(x + (w - ctx.text_extents(s).x_advance) / 2, cy + size * 0.36)
    ctx.show_text(s)
    return w


def rich_parts(s):
    """'2 + 3^{10}·109' -> [('2 + 3', False), ('10', True), ('·109', False)]: exponents are drawn as raised small
    text rather than with superscript glyphs."""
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
    for seg, sup_ in rich_parts(s):
        font(ctx, kind, size * (0.6 if sup_ else 1.0))
        w += ctx.text_extents(seg).x_advance + (size * 0.04 if sup_ else 0.0)
    return w


def rich_show(ctx, s, kind, size, x, base):
    for seg, sup_ in rich_parts(s):
        font(ctx, kind, size * (0.6 if sup_ else 1.0))
        ctx.move_to(x + (size * 0.02 if sup_ else 0.0), base - (size * 0.42 if sup_ else 0.0))
        ctx.show_text(seg)
        x += ctx.text_extents(seg).x_advance + (size * 0.04 if sup_ else 0.0)
