"""Robin's criterion: add up the divisors of n, score it sigma(n) / (n ln ln n), and compare with the line
e^gamma = 1.78107. One worked example (12), the 26 numbers from 3 to 5040 that cross the line, every number up to
10^8 as a cloud below it, then the champions (colossally abundant numbers) out to two million digits, with the
vertical scale zooming in so the line stays in reach: they creep closer forever and never cross. Robin (1984): that
never-crossing is the Riemann Hypothesis. The first 2.4 s continue the end of the loop.
    frame(f) -> uint8 1080x1920 RGB"""

import json
import math
import os
import sys

import cv2
import numba as nb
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
RED, SLATE = "#FF4A5A", "#7C88B5"
LINE_C = "#FFE7A8"
CX = 470
MAX_TEXT_W = 820
EG = math.exp(0.57721566490153286)
# the chart
CX0, CX1, CY0, CY1 = 110, 1000, 650, 1520
CW, CH = CX1 - CX0, CY1 - CY0
XA0, XA1 = 0.3, 8.15                              # phase A: x = log10 n
XB0, XB1 = -0.45, 6.55                            # phase B: x = log10(number of digits)
YA0, YA1 = 0.2, 2.7                               # phase A: score range
S_A = CH / (YA1 - YA0)                            # pixels per unit of score in phase A
YL_A = CY1 - (EG - YA0) * S_A                     # where the line sits in phase A
YB0, YB1 = 1.69, 1.792                            # phase B: a close-up of the score just under the line
S_B = CH / (YB1 - YB0)
YL_B = CY0 + (YB1 - EG) * S_B
LENS_R = 150.0
LENS_T = (20.3, 21.0)                             # the magnifying lens appears
# timeline
EXAMPLE = (2.9, 8.1)
SMALL = (8.0, 12.3)                               # counting 3 -> 5040
BIG = (12.6, 17.2)                                # counting 5040 -> 10^8
MORPH = (17.3, 19.0)                              # the x-axis turns into "digits"
ZOOMIN = (18.2, 20.6)                             # the vertical scale starts following the champions
_DS = CubicHermiteSpline([17.4, 21.0, 23.5, DUR], [0.85, 3.0, 6.0, 6.204], [0.0, 1.2, 0.06, 0.033])
D_END_S = 0.033


def fmt(n):
    return f"{int(n):,}"


def count_to(te):
    """How far the count has got (log10 n) at effective time te."""
    if te < SMALL[0]:
        return math.log10(12)
    if te < SMALL[1]:
        u = (te - SMALL[0]) / (SMALL[1] - SMALL[0])
        return math.log10(3) + (math.log10(5040) - math.log10(3)) * smooth(u) ** 0.85
    if te < BIG[0]:
        return math.log10(5040)
    if te < BIG[1]:
        u = smooth((te - BIG[0]) / (BIG[1] - BIG[0]))
        return math.log10(5040) + (8.0 - math.log10(5040)) * u
    return 8.0


def digits_log(te):
    """log10 of the number of digits of the champion shown at te (phase B)."""
    if te < 17.4:
        return 0.85
    if te <= DUR:
        return float(_DS(te))
    return float(_DS(DUR)) + D_END_S * (te - DUR)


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


class Scene:
    def __init__(self, data_path):
        d = np.load(data_path)
        with open(data_path.replace(".npz", ".json")) as fh:
            self.meta = m = json.load(fh)
        x0, x1, y0, y1 = d["xr"]
        hist = d["hist"]
        xb, yb = hist.shape
        ii, jj = np.nonzero(hist)
        self.c_lx = (x0 + (ii + 0.5) * (x1 - x0) / xb).astype(np.float64)        # log10 n of each bin
        self.c_sc = (y0 + (jj + 0.5) * (y1 - y0) / yb).astype(np.float64)        # score of each bin
        self.c_w = np.log1p(hist[ii, jj]).astype(np.float64)
        self.c_w /= np.percentile(self.c_w, 99.5)
        self.c_lld = np.log10(np.maximum(self.c_lx, 1e-9))                     # log10 of the digits
        self.viol = d["viol"]
        self.viol_sc = d["viol_score"]
        ch = d["champs"]
        self.ch_ld = np.log10(ch[:, 0])
        self.ch_sc = ch[:, 1]
        self.best = m["best_after_5040"]
        self.marks = m["marks"]
        self.bg = self._background()
        self.cues = self._cues()

    # ------------------------------------------------------------ text

    def _cues(self):
        m = self.meta
        k = self.marks
        g3 = f"{k['1000']['gap']:.4f}"
        g6 = f"{k['1000000']['gap']:.5f}"
        hook = [("If ONE number crosses this line,", "black", 60, WHITE, 300, 1),
                ("the Riemann Hypothesis is false.", "black", 58, AMBER, 384, 1)]
        div12 = " + ".join(str(v) for v in (1, 2, 3, 4, 6, 12))
        return [
            (0.0, 2.35, hook, 0, 6, "none"),
            (2.6, 5.2, [("Take a number. Add up its divisors.", "black", 60, WHITE, 312, 1),
                        (f"12:  {div12} = {m['sigma12']}", "dbold", 50, CYAN, 400, 1)], 8, 6, "pop"),
            (5.4, 7.9, [(f"Divide by 12 × ln ln 12: {m['score12']:.2f}.", "black", 58, WHITE, 312, 1),
                        ("Above the line.", "dbold", 52, RED, 400, 1)], 8, 6, "pop"),
            (8.1, 10.3, [("Small numbers cross it.", "black", 70, WHITE, 312, 1),
                         (f"{m['crossers_count']} of them, from 3 to {m['last_crosser']:,}.".replace(",", ""), "dbold", 52, RED, 400, 1)], 8, 6, "pop"),
            (10.5, 12.4, [(f"{m['last_crosser']} is the last one.", "black", 76, WHITE, 312, 1),
                          ("And after that…", "dbold", 52, CYAN, 400, 1)], 6, 6, "chaos"),
            (12.6, 15.0, [("I checked every number", "black", 70, WHITE, 312, 1),
                          (f"up to {fmt(m['n_max'])}.", "black", 70, CYAN, 396, 1)], 8, 6, "pop"),
            (15.2, 17.4, [("Not one more crosses.", "black", 74, WHITE, 312, 1),
                          (f"Closest: {fmt(self.best['n'])}, at {self.best['score']:.4f}.", "dbold", 50, AMBER, 400, 1)], 6, 6, "chaos"),
            (17.6, 20.4, [("Now follow the champions:", "black", 64, WHITE, 312, 1),
                          ("the top scorers, out to giant numbers.", "dbold", 46, AMBER, 400, 1)], 8, 6, "pop"),
            (20.6, 23.3, [(f"1,000 digits: {g3} below.", "black", 62, WHITE, 312, 1),
                          (f"A million digits: {g6} below.", "dbold", 50, AMBER, 400, 1)], 8, 6, "pop"),
            (23.5, 26.6, [("Closer forever. Never across.", "black", 62, WHITE, 312, 1),
                          ("Robin, 1984: that IS the Riemann Hypothesis.", "dbold", 44, CYAN, 400, 1)], 8, 6, "pop"),
            (26.8, 29.35, [("Nov 20, 2026: a proof written with AI", "black", 58, WHITE, 312, 1),
                           ("claims no number ever will.", "black", 60, AMBER, 394, 1)], 6, 6, "chaos"),
            (29.45, DUR + 0.2, hook, 12, 0, "fade"),
        ]

    def _background(self):
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        r = np.sqrt((xx - 540) ** 2 + (yy - 1080) ** 2)
        c0 = np.array(srgb_to_linear(rgb("#101528")), np.float32)
        c1 = np.array(srgb_to_linear(rgb("#05060C")), np.float32)
        u = np.clip(r / 1100, 0, 1)[..., None]
        return (c0 * (1 - u) + c1 * u).astype(np.float32)          # linear light

    # ------------------------------------------------------------ the chart's mapping

    def champ_at(self, ld):
        i = int(np.searchsorted(self.ch_ld, ld, side="right") - 1)
        return max(0, min(i, len(self.ch_ld) - 1))

    def mapping(self, te):
        """(u, S, YL): x-morph (0 = log10 n, 1 = log10 digits), pixels per unit score, where the line sits."""
        u = smooth((te - MORPH[0]) / (MORPH[1] - MORPH[0]))
        v = smooth((te - ZOOMIN[0]) / (ZOOMIN[1] - ZOOMIN[0]))
        S = math.exp(math.log(S_A) + (math.log(S_B) - math.log(S_A)) * v)
        YL = YL_A + (YL_B - YL_A) * v
        return u, S, YL

    def sx(self, lx, lld, u):
        xa = CX0 + (lx - XA0) / (XA1 - XA0) * CW
        xb = CX0 + (lld - XB0) / (XB1 - XB0) * CW
        return xa + (xb - xa) * u

    def sy(self, score, S, YL):
        return YL + (EG - score) * S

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
        a_c = a * smooth((te - 2.9) / 0.35)
        if a_c > 0:
            self._chart(lin, g, hud, te, a_c)
        if EXAMPLE[0] <= te < EXAMPLE[1] + 0.4:
            self._example(g, hud, te)
        g_rgb, g_a = surf_rgba(g_surf)
        emis = srgb_to_linear(g_rgb / np.maximum(g_a, 1e-4)[..., None]).astype(np.float32) * g_a[..., None]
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

    def _chart(self, lin, g, hud, te, a):
        u, S, YL = self.mapping(te)
        lx_now = count_to(te)
        # the zone above the line
        y_line = YL
        top = int(max(CY0, 0))
        if y_line > top:
            zone = slice(top, int(y_line))
            tint = np.array(srgb_to_linear(rgb("#3A0B1C")), np.float32)
            ramp = np.linspace(0.25, 1.0, int(y_line) - top, dtype=np.float32)[:, None, None]
            lin[zone, CX0:CX1] += (tint - lin[zone, CX0:CX1]) * 0.55 * a * ramp
        # the cloud of every score, up to where the count has got
        keep = self.c_lx <= lx_now
        if keep.any():
            xs = self.sx(self.c_lx[keep], self.c_lld[keep], u) - CX0
            ys = self.sy(self.c_sc[keep], S, YL) - CY0
            acc = np.zeros((CH, CW), np.float64)
            splat(acc, xs, ys, self.c_w[keep] * 0.55)
            acc = acc.astype(np.float32)
            v = 1 - np.exp(-1.6 * acc)
            c0 = np.array(srgb_to_linear(rgb("#1B4BD6")), np.float32)
            c1 = np.array(srgb_to_linear(rgb("#8FE9FF")), np.float32)
            col = c0 + (c1 - c0) * np.clip(v, 0, 1)[..., None] ** 1.5
            reg = lin[CY0:CY1, CX0:CX1]
            reg += (col - reg) * (v * a)[..., None]
        # axes
        hud.set_source_rgba(1, 1, 1, 0.28 * a)
        hud.set_line_width(2)
        hud.move_to(CX0, CY0)
        hud.line_to(CX0, CY1)
        hud.line_to(CX1, CY1)
        hud.stroke()
        font(hud, "bold", 20)
        a_xa = a * (1 - u)
        if a_xa > 0.01:
            for e in range(1, 9):
                x = self.sx(e, math.log10(e), u)
                lab = {1: "10", 2: "100", 3: "1,000"}.get(e, f"10{sup(e)}")
                hud.set_source_rgba(1, 1, 1, 0.55 * a_xa)
                hud.move_to(x - hud.text_extents(lab).x_advance / 2, CY1 + 30)
                hud.show_text(lab)
                hud.set_source_rgba(1, 1, 1, 0.07 * a_xa)
                hud.move_to(x, CY0)
                hud.line_to(x, CY1)
                hud.stroke()
            hud.set_source_rgba(1, 1, 1, 0.5 * a_xa)
            lab = "n (LOG SCALE)"
            show_tracked(hud, lab, CX1 - tracked_width(hud, lab, 0.08 * 20), CY1 + 62, 0.08 * 20)
            for sc in (0.5, 1.0, 1.5, 2.0, 2.5):
                y = self.sy(sc, S, YL)
                if CY0 + 10 < y < CY1 - 4:
                    hud.set_source_rgba(1, 1, 1, 0.5 * a_xa * (1 - smooth((te - ZOOMIN[0]) / 0.6)))
                    lab = f"{sc:.1f}"
                    hud.move_to(CX0 - 12 - hud.text_extents(lab).x_advance, y + 7)
                    hud.show_text(lab)
        if u > 0.01:
            for e in range(0, 7):
                x = self.sx(10 ** e, e, u)
                lab = {0: "1", 1: "10", 2: "100", 3: "1,000"}.get(e, f"10{sup(e)}")
                hud.set_source_rgba(1, 1, 1, 0.55 * a * u)
                hud.move_to(x - hud.text_extents(lab).x_advance / 2, CY1 + 30)
                hud.show_text(lab)
                hud.set_source_rgba(1, 1, 1, 0.07 * a * u)
                hud.move_to(x, CY0)
                hud.line_to(x, CY1)
                hud.stroke()
            hud.set_source_rgba(1, 1, 1, 0.5 * a * u)
            lab = "DIGITS IN n (LOG SCALE)"
            show_tracked(hud, lab, CX1 - tracked_width(hud, lab, 0.08 * 20), CY1 + 62, 0.08 * 20)
            v = smooth((te - ZOOMIN[0]) / (ZOOMIN[1] - ZOOMIN[0]))
            font(hud, "bold", 20)
            for sc in (1.70, 1.72, 1.74, 1.76):
                y = self.sy(sc, S, YL)
                if CY0 + 10 < y < CY1 - 4:
                    hud.set_source_rgba(1, 1, 1, 0.5 * a * v)
                    lab = f"{sc:.2f}"
                    hud.move_to(CX0 - 12 - hud.text_extents(lab).x_advance, y + 7)
                    hud.show_text(lab)
                    hud.set_source_rgba(1, 1, 1, 0.06 * a * v)
                    hud.move_to(CX0, y)
                    hud.line_to(CX1, y)
                    hud.stroke()
        g.save()
        g.rectangle(CX0, CY0 - 30, CW, CH + 30)
        g.clip()
        # the line
        g.set_source_rgba(*rgb(LINE_C), a)
        g.set_line_width(3.2)
        g.move_to(CX0, YL)
        g.line_to(CX1, YL)
        g.stroke()
        hud.set_source_rgba(*rgb(LINE_C), 0.95 * a)
        line_label(hud, f" = {EG:.5f}…", CX1, YL - 14, 22)
        # the numbers that cross it
        a_v = a * (1 - u)
        for n, sc in zip(self.viol, self.viol_sc):
            lx = math.log10(n)
            if a_v <= 0.01 or (lx > lx_now + 1e-9 and not (n == 12 and te >= 7.1)) or (te < SMALL[0] and n != 12) \
                    or (te < 7.1 and n == 12):
                continue
            x = self.sx(lx, math.log10(lx), u)
            y = self.sy(sc, S, YL)
            clipped = y < CY0 + 14
            y = max(y, CY0 + 14)
            if x < CX0 - 10 or y > CY1:
                continue
            age = max(0.0, (lx_now - lx) / 0.15) if te < SMALL[1] + 0.2 and lx <= lx_now else 9.0
            pop = 1 + 0.8 * math.exp(-age * 2.5) if te < SMALL[1] + 0.2 else 1.0
            g.set_source_rgba(*rgb(RED), a_v)
            g.new_sub_path()
            g.arc(x, y, 6.5 * pop, 0, 2 * math.pi)
            g.fill()
            if clipped:
                hud.set_source_rgba(*rgb(RED), 0.9 * a_v)
                font(hud, "bold", 17)
                lab = f"↑{sc:.1f}"
                hud.move_to(x - hud.text_extents(lab).x_advance / 2, CY0 - 6)
                hud.show_text(lab)
            if n in (12, 5040) and u < 0.99:
                font(hud, "black", 26)
                lab = fmt(n)
                hud.set_source_rgba(*rgb(RED), a * (1 - u))
                hud.move_to(x + 10, y - 12)
                hud.show_text(lab)
        # closest after 5040
        bn, bs = self.best["n"], self.best["score"]
        if math.log10(bn) <= lx_now and u < 0.99:
            x = self.sx(math.log10(bn), math.log10(math.log10(bn)), u)
            y = self.sy(bs, S, YL)
            a_b = a * smooth((te - 15.2) / 0.4) * (1 - u)
            if a_b > 0:
                g.set_source_rgba(*rgb(AMBER), a_b)
                g.set_line_width(3)
                g.new_sub_path()
                g.arc(x, y, 12, 0, 2 * math.pi)
                g.stroke()
                font(hud, "bold", 22)
                hud.set_source_rgba(*rgb(AMBER), a_b)
                hud.move_to(x + 18, y + 26)
                hud.show_text(f"{fmt(bn)}: {bs:.4f}")
        # the champions (phase B)
        if te >= 17.3:
            a_ch = a * smooth((te - 17.3) / 0.6)
            ld_now = digits_log(te)
            k = self.champ_at(ld_now)
            idx = np.unique(np.concatenate([np.flatnonzero(self.ch_ld <= 0.95),
                                            np.searchsorted(self.ch_ld, np.linspace(0.95, ld_now, 900))]))
            idx = idx[idx <= k]
            if len(idx) > 1:
                lld = self.ch_ld[idx]
                xs = self.sx(10 ** lld, lld, u)
                ys = self.sy(self.ch_sc[idx], S, YL)
                ok = (ys < CY1 + 400) & (xs >= CX0 - 5)
                g.set_source_rgba(*rgb(AMBER), 0.85 * a_ch)
                g.set_line_width(2.6)
                first = True
                for xx, yy, o in zip(xs, ys, ok):
                    if not o:
                        first = True
                        continue
                    yy = min(yy, CY1 + 300)
                    if first:
                        g.move_to(xx, yy)
                        first = False
                    else:
                        g.line_to(xx, yy)
                g.stroke()
                v5 = smooth((te - ZOOMIN[1]) / 0.5)
                if v5 > 0:                                   # the last champion above the line
                    lx5 = math.log10(math.log10(5040))
                    x5, y5 = self.sx(math.log10(5040), lx5, u), self.sy(1.790973366534881, S, YL)
                    hud.set_source_rgba(*rgb(RED), 0.95 * a_ch * v5)
                    hud.new_sub_path()
                    hud.arc(x5, y5, 7, 0, 2 * math.pi)
                    hud.fill()
                    font(hud, "black", 24)
                    hud.move_to(x5 + 12, y5 - 10)
                    hud.show_text("5040: the last one above")
                hx, hy = self.sx(10 ** self.ch_ld[k], self.ch_ld[k], u), self.sy(self.ch_sc[k], S, YL)
                if hy < CY1:
                    pul = 1 + 0.15 * math.sin(2 * math.pi * 1.3 * te)
                    g.set_source_rgba(*rgb(AMBER), a_ch)
                    g.new_sub_path()
                    g.arc(hx, hy, 9 * pul, 0, 2 * math.pi)
                    g.fill()
        g.restore()
        if te >= LENS_T[0]:
            self._lens(hud, te, a * smooth((te - LENS_T[0]) / (LENS_T[1] - LENS_T[0])), u, S, YL)

    def _lens(self, hud, te, a, u, S, YL):
        """A magnifying lens on the current champion: the same picture, stretched vertically until the gap shows."""
        if a <= 0:
            return
        k = self.champ_at(digits_log(te))
        hx, hy = self.sx(10 ** self.ch_ld[k], self.ch_ld[k], u), self.sy(self.ch_sc[k], S, YL)
        gap = EG - self.ch_sc[k]
        M = max(1.0, 95.0 / (gap * S))                       # the gap shows as 95 pixels inside the lens
        lx = min(max(hx - 330, CX0 + LENS_R + 20), CX1 - LENS_R - 20)
        ly = min(max(hy + 360, CY0 + LENS_R + 40), CY1 - LENS_R - 60)
        # the callout
        hud.set_source_rgba(*rgb(CYAN), 0.6 * a)
        hud.set_line_width(2)
        ang = math.atan2(hy - ly, hx - lx)
        hud.move_to(lx + LENS_R * math.cos(ang), ly + LENS_R * math.sin(ang))
        hud.line_to(hx - 10 * math.cos(ang), hy - 10 * math.sin(ang))
        hud.stroke()
        hud.new_sub_path()
        hud.arc(hx, hy, 14, 0, 2 * math.pi)
        hud.stroke()
        hud.save()
        hud.new_sub_path()
        hud.arc(lx, ly, LENS_R, 0, 2 * math.pi)
        hud.set_source_rgba(*rgb("#070A16"), 0.94 * a)
        hud.fill_preserve()
        hud.clip()
        ly_line = ly - 45
        hud.set_source_rgba(*rgb(LINE_C), a)
        hud.set_line_width(3.5)
        hud.move_to(lx - LENS_R, ly_line)
        hud.line_to(lx + LENS_R, ly_line)
        hud.stroke()
        hud.set_source_rgba(*rgb("#3A0B1C"), 0.6 * a)
        hud.rectangle(lx - LENS_R, ly - LENS_R, 2 * LENS_R, ly_line - (ly - LENS_R))
        hud.fill()
        # neighbouring champions, same horizontal scale, magnified vertically
        lo = max(0, k - 4000)
        idx = np.unique(np.linspace(lo, k, 400).astype(int))
        xs = self.sx(10 ** self.ch_ld[idx], self.ch_ld[idx], u) - hx + (lx - 0)
        ys = ly_line + (EG - self.ch_sc[idx]) * S * M
        hud.set_source_rgba(*rgb(AMBER), a)
        hud.set_line_width(3)
        first = True
        for xx, yy in zip(xs, ys):
            if yy > ly + LENS_R + 40:
                first = True
                continue
            if first:
                hud.move_to(xx, yy)
                first = False
            else:
                hud.line_to(xx, yy)
        hud.stroke()
        hy_l = ly_line + gap * S * M
        hud.new_sub_path()
        hud.arc(lx, hy_l, 8, 0, 2 * math.pi)
        hud.fill()
        hud.set_dash([5, 5])
        hud.set_line_width(2)
        hud.move_to(lx, hy_l - 10)
        hud.line_to(lx, ly_line + 4)
        hud.stroke()
        hud.set_dash([])
        dec = max(4, int(-math.floor(math.log10(gap))) + 1)
        font(hud, "black", 26)
        lab = f"{gap:.{dec}f}"
        hud.move_to(lx + 14, (hy_l + ly_line) / 2 + 9)
        hud.show_text(lab)
        hud.restore()
        hud.set_source_rgba(*rgb(CYAN), 0.9 * a)
        hud.set_line_width(3)
        hud.new_sub_path()
        hud.arc(lx, ly, LENS_R, 0, 2 * math.pi)
        hud.stroke()
        font(hud, "black", 26)
        lab = f"ZOOM ×{fmt(round(M, -1) if M > 100 else round(M))}"
        hud.set_source_rgba(*rgb(CYAN), a)
        hud.move_to(lx - hud.text_extents(lab).x_advance / 2, ly + LENS_R + 36)
        hud.show_text(lab)

    # ------------------------------------------------------------ the worked example

    def _example(self, g, hud, te):
        a = smooth((te - EXAMPLE[0]) / 0.3) * (1 - smooth((te - EXAMPLE[1]) / 0.35))
        if a <= 0:
            return
        x0, y0 = 150, 1120
        divs = (1, 2, 3, 4, 6, 12)
        font(hud, "bold", 22)
        hud.set_source_rgba(1, 1, 1, 0.55 * a)
        show_tracked(hud, "THE DIVISORS OF 12", x0, y0, 0.12 * 22)
        x = x0
        for i, dv in enumerate(divs):
            t_in = 3.0 + 0.24 * i
            u = smooth((te - t_in) / 0.18)
            if u <= 0:
                continue
            font(hud, "black", 64)
            s = str(dv)
            hud.set_source_rgba(*rgb(CYAN), a * u)
            hud.save()
            hud.translate(x, y0 + 82)
            sc = 0.6 + 0.4 * ease_out_back(u)
            hud.scale(sc, sc)
            hud.move_to(0, 0)
            hud.show_text(s)
            hud.restore()
            x += hud.text_extents(s).x_advance + 18
            if i < len(divs) - 1:
                font(hud, "black", 44)
                hud.set_source_rgba(1, 1, 1, 0.5 * a * u)
                hud.move_to(x, y0 + 76)
                hud.show_text("+")
                x += hud.text_extents("+").x_advance + 18
        if te > 4.6:
            u = smooth((te - 4.6) / 0.25)
            font(hud, "black", 64)
            hud.set_source_rgba(*rgb(WHITE), a * u)
            hud.move_to(x + 6, y0 + 82)
            hud.show_text(f"= {self.meta['sigma12']}")
        if te > 5.5:
            u = smooth((te - 5.5) / 0.3)
            lnln = math.log(math.log(12))
            font(hud, "dbold", 44)
            hud.set_source_rgba(1, 1, 1, 0.9 * a * u)
            s = f"28 ÷ (12 × {lnln:.3f}) = {self.meta['score12']:.4f}"
            hud.move_to(x0, y0 + 160)
            hud.show_text(s)
            font(hud, "bold", 20)
            hud.set_source_rgba(1, 1, 1, 0.5 * a * u)
            show_tracked(hud, "SCORE = SUM OF DIVISORS ÷ (n × ln ln n)", x0, y0 + 200, 0.08 * 20)
        # the score flies from the card to the chart
        if te > 6.4:
            u = smooth((te - 6.4) / 0.7)
            _, S, YL = self.mapping(te)
            tx, ty = self.sx(math.log10(12), math.log10(math.log10(12)), 0.0), self.sy(self.meta["score12"], S, YL)
            px, py = x0 + 520, y0 + 145
            xx, yy = px + (tx - px) * u, py + (ty - py) * u - 120 * math.sin(math.pi * u)
            g.set_source_rgba(*rgb(RED), a)
            g.new_sub_path()
            g.arc(xx, yy, 9, 0, 2 * math.pi)
            g.fill()

    # ------------------------------------------------------------ the HUD

    def _hud(self, ctx, te, a):
        big = {str(c): 50 for c in range(10)}
        big.update({",": 22, ".": 22})
        font(ctx, "bold", 24)
        if te < SMALL[0]:
            u = smooth((te - 2.9) / 0.35)
            ctx.set_source_rgba(1, 1, 1, 0.55 * u)
            show_tracked(ctx, "n", 70, 470, 0.14 * 24)
            lab = "ITS SCORE"
            show_tracked(ctx, lab, 910 - tracked_width(ctx, lab, 0.14 * 24), 470, 0.14 * 24)
            font(ctx, "dbold", 76)
            ctx.set_source_rgba(*rgb(WHITE), u)
            show_cells(ctx, "12", 70, 545, big)
            if te > 5.5:
                v = f"{self.meta['score12']:.4f}"
                ctx.set_source_rgba(*rgb(RED), u * smooth((te - 5.5) / 0.3))
                show_cells(ctx, v, 910 - cells_width(ctx, v, big), 545, big)
            return
        if te < 17.4:
            u = smooth((te - 2.9) / 0.35)
            n = 10 ** count_to(te) if te >= SMALL[0] else 12
            n = int(round(n)) if te >= SMALL[0] else 12
            crossed = int(np.sum(self.viol <= n)) if te >= SMALL[0] else 1
            ctx.set_source_rgba(1, 1, 1, 0.55 * u)
            show_tracked(ctx, "NUMBERS CHECKED", 70, 470, 0.14 * 24)
            lab = "CROSSED THE LINE"
            show_tracked(ctx, lab, 910 - tracked_width(ctx, lab, 0.14 * 24), 470, 0.14 * 24)
            font(ctx, "dbold", 76)
            ctx.set_source_rgba(*rgb(WHITE), u)
            v = fmt(n - 2 if te >= SMALL[0] else 1)
            show_cells(ctx, v, 70, 545, big)
            ctx.set_source_rgba(*rgb(RED), u)
            v = fmt(crossed)
            show_cells(ctx, v, 910 - cells_width(ctx, v, big), 545, big)
            return
        u = smooth((te - 17.4) / 0.4)
        k = self.champ_at(digits_log(te))
        digits = int(math.floor(10 ** self.ch_ld[k])) + 1
        gap = EG - self.ch_sc[k]
        ctx.set_source_rgba(1, 1, 1, 0.55 * u)
        show_tracked(ctx, "CHAMPION'S DIGITS", 70, 470, 0.14 * 24)
        lab = "BELOW THE LINE BY"
        show_tracked(ctx, lab, 910 - tracked_width(ctx, lab, 0.14 * 24), 470, 0.14 * 24)
        font(ctx, "dbold", 76)
        ctx.set_source_rgba(*rgb(WHITE), u)
        v = fmt(digits)
        show_cells(ctx, v, 70, 545, big)
        ctx.set_source_rgba(*rgb(AMBER), u)
        dec = max(4, int(-math.floor(math.log10(gap))) + 1)
        v = f"{gap:.{dec}f}"
        show_cells(ctx, v, 910 - cells_width(ctx, v, big), 545, big)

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


SUP = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def sup(n):
    return str(int(n)).translate(SUP)


def line_label(ctx, tail, x_right, base, size):
    """'THE LINE: e^gamma = 1.78107...' right-aligned, with the gamma drawn as a raised small letter."""
    parts = [("THE LINE: e", size, 0.0), ("γ", size * 0.68, -size * 0.42), (tail, size, 0.0)]
    widths = []
    for s, sz, _ in parts:
        font(ctx, "bold", sz)
        widths.append(ctx.text_extents(s).x_advance)
    x = x_right - sum(widths)
    for (s, sz, dy), w in zip(parts, widths):
        font(ctx, "bold", sz)
        ctx.move_to(x, base + dy)
        ctx.show_text(s)
        x += w

