"""Sonification for the sofa reel, every sound driven by the scene's data. A sine whose pitch follows the AREA the HUD
shows (1.0000 -> 220 Hz, 2.2195 -> 440 Hz, gliding between values); a soft rasp whose loudness follows how much area
each frame carves away (the bite out of Hammersley's block, then the hallway turning round the slab); a wooden thunk
as each named shape finishes its turn; a ratchet tick each time the optimiser's AREA counter steps; a major chord
when Gerver's outline snaps onto the computed edge; a low bell on 2024; a warm drone under the last turn, on integer
cycles so that it wraps. Circular over exactly 30 s.
    python audio.py <sofa.npz> <out.wav> [events.json]"""

import json
import math
import os
import sys

import numpy as np
import pyloudnorm
from scipy.io import wavfile
from scipy.signal import butter, resample_poly, sosfilt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import importlib.util  # noqa: E402

from scene import (CV_TURN, DUR, FIN_CAM, FPS, GV_DROP, H90, HM_BITE, N_FRAMES, OPT, R_SUB, WIPE,  # noqa: E402
                   Scene, carve_cols, fmt4)

sys.path.insert(0, os.path.join(ROOT, "pendulum"))
_spec = importlib.util.spec_from_file_location("pend_audio", os.path.join(ROOT, "pendulum", "audio.py"))
A = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(A)

SR = 48000
NS = int(SR * DUR)
TT = np.arange(NS) / SR
FRAME_T = np.arange(N_FRAMES) / FPS
BAEK_T = 22.85                                     # the '2024' headline


def db(x):
    return 10 ** (x / 20)


def circ_interp(v):
    return np.interp(TT, np.append(FRAME_T, DUR), np.append(v, v[0]))


def integer_cycles(inc):
    C = inc.sum() / (2 * math.pi)
    return inc + 2 * math.pi * ((round(C) - C) / DUR) / SR


def place(buf, clip, t0):
    i0 = int(round(t0 * SR)) % NS
    idx = (i0 + np.arange(len(clip))) % NS
    if buf.ndim == 2 and clip.ndim == 1:
        clip = np.stack([clip, clip], 1)
    np.add.at(buf, idx, clip)


def eff(t):
    return t + DUR if t < WIPE[1] else t


def thunk(rng, level):
    """A wooden thunk: a damped low body with a short knock on top."""
    n = int(SR * 0.6)
    t = np.arange(n) / SR
    body = sum(a * np.sin(2 * math.pi * f0 * t) * np.exp(-t / tau)
               for f0, a, tau in ((132.0, 1.0, 0.09), (264.7, 0.45, 0.05), (531.0, 0.25, 0.025)))
    knock = sosfilt(butter(2, [700, 2400], "band", fs=SR, output="sos"), rng.standard_normal(n)) * np.exp(-t / 0.008)
    knock /= np.max(np.abs(knock)) + 1e-9
    out = (body / 1.7 + 0.35 * knock) * np.minimum(1, t / 0.001)
    return out * db(level)


def tick(rng, level, pitch=1.0):
    n = int(SR * 0.025)
    t = np.arange(n) / SR
    x = sosfilt(butter(2, [2600 * pitch, 5200 * pitch], "band", fs=SR, output="sos"), rng.standard_normal(n))
    x = x / (np.max(np.abs(x)) + 1e-9) * np.exp(-t / 0.004)
    return x * db(level)


def chord(freqs, level, seconds=3.0):
    n = int(SR * seconds)
    t = np.arange(n) / SR
    out = np.zeros(n)
    for i, f0 in enumerate(freqs):
        for mult, a in ((1, 1.0), (2, 0.35), (3, 0.12)):
            out += a * np.sin(2 * math.pi * f0 * mult * t + i) * np.exp(-t / (1.1 / mult))
    out *= np.minimum(1, t / 0.04) / (1.47 * len(freqs))
    return out * db(level)


def low_bell(level):
    n = int(SR * 4.0)
    t = np.arange(n) / SR
    out = np.zeros(n)
    for mult, a, tau in ((1, 1.0, 1.6), (2.0, 0.5, 1.0), (2.76, 0.35, 0.7), (5.4, 0.12, 0.35)):
        out += a * np.sin(2 * math.pi * 98.0 * mult * t) * np.exp(-t / tau)
    return out * np.minimum(1, t / 0.003) / 1.97 * db(level)


def swoosh(rng, seconds, level, lo=400, hi=3500):
    n = int(seconds * SR)
    t = np.arange(n) / SR
    x = sosfilt(butter(2, [lo, hi], "band", fs=SR, output="sos"), rng.standard_normal(n))
    x /= np.std(x) * 3
    return x * np.sin(np.pi * t / seconds) ** 2 * db(level)


def carved_per_frame(sc):
    """Area cut away by each frame: the bite out of the block, then each frame of the hallway's turn round the slab."""
    cut = np.zeros(N_FRAMES)
    rr = 2 / math.pi
    m = sc.ham_n * R_SUB
    xs = np.linspace(sc.P_ham[-1, 0] - 1, 1, 8001)
    xs = 0.5 * (xs[1:] + xs[:-1])
    dx = xs[1] - xs[0]
    areas = {}

    def area_at(J):
        if J not in areas:
            lo, hi = carve_cols(sc.P_ham, sc.ham_n, R_SUB, xs, J)
            areas[J] = float(np.sum(np.clip(hi - lo, 0, None)) * dx)
        return areas[J]

    from textkit import smooth
    for f in range(N_FRAMES):
        te = eff(f / FPS)
        tp = eff(((f - 1) % N_FRAMES) / FPS)
        if HM_BITE[0] <= te <= HM_BITE[1] + 1 / FPS:
            b1 = smooth((te - HM_BITE[0]) / (HM_BITE[1] - HM_BITE[0]))
            b0 = smooth((tp - HM_BITE[0]) / (HM_BITE[1] - HM_BITE[0]))
            cut[f] = 0.5 * math.pi * rr * rr * (b1 * b1 - b0 * b0)
        if CV_TURN[0] <= te <= CV_TURN[1] + 1 / FPS:
            J1 = int(math.floor(m * min(1.0, (te - CV_TURN[0]) / (CV_TURN[1] - CV_TURN[0])) + 1e-9))
            J0 = int(math.floor(m * max(0.0, min(1.0, (tp - CV_TURN[0]) / (CV_TURN[1] - CV_TURN[0]))) + 1e-9))
            cut[f] = area_at(J0) - area_at(J1)
    assert abs(area_at(0) - (2 - sc.P_ham[-1, 0])) < 1e-3 and abs(area_at(m) - sc.meta["hammersley_160"]) < 2e-3
    assert np.all(cut >= -1e-12)
    return cut


def render(data_path, out_wav, events_json=None):
    sc = Scene(data_path)
    rng = np.random.default_rng(79)
    mix = np.zeros((NS, 2))

    # 1. a sine on the HUD's AREA: 1.0000 -> 220 Hz, 2.2195 -> 440 Hz (exponential in between), gliding
    area = np.array([sc.hud_area(f) for f in range(N_FRAMES)])
    a_top = float(fmt4(sc.meta["computer"]))
    hz = 220.0 * 2 ** ((area - 1.0) / (a_top - 1.0))
    assert abs(hz.min() - 220.0) < 1e-9 and abs(hz.max() - 440.0) < 1e-9, (hz.min(), hz.max())
    lhz = A.onepole_circ_fast(circ_interp(np.log(hz)), 0.09)
    moving = np.r_[np.abs(np.diff(area, append=area[0])) > 0].astype(float)
    swell = A.onepole_circ_fast(circ_interp(moving), 0.35)
    ph = np.cumsum(integer_cycles(2 * math.pi * np.exp(lhz) / SR))
    sine = (np.sin(ph) + 0.18 * np.sin(2 * ph)) * (db(-33) + db(-27) * np.clip(swell * 3, 0, 1))
    mix += np.stack([sine, sine], 1)

    # 2. the rasp: band-limited noise, loudness following the area carved away per frame
    cut = carved_per_frame(sc)
    env = A.onepole_circ_fast(circ_interp(np.sqrt(cut / cut.max())), 0.03)
    noise = A.circ_filter(butter(2, [900, 4200], "band", fs=SR, output="sos"), rng.standard_normal((NS, 2)))
    noise /= np.std(noise)
    mix += noise * env[:, None] * db(-24)

    # 3. a thunk as each shape finishes its turn
    clears = sc.clear_times()
    for name, t0 in clears.items():
        place(mix, thunk(rng, -12), t0)

    # 4. a ratchet tick each time the optimiser's AREA counter steps
    steps = [f for f in range(int(round(OPT[0] * FPS)) + 1, int(round((OPT[1] + 0.1) * FPS)))
             if sc.opt_str.get(f, (None,))[0] != sc.opt_str.get(f - 1, (None,))[0]]
    for i, f in enumerate(steps):
        c = tick(rng, -21, 1.0 + 0.25 * (i % 2))
        pan = 0.5 + 0.3 * math.sin(i * 1.7)
        place(mix, np.stack([c * pan, c * (1 - pan)], 1), f / FPS)

    # 5. the moments
    place(mix, chord((440.0, 554.37, 659.26), -15), GV_DROP[1])              # Gerver's outline snaps on
    place(mix, low_bell(-17), BAEK_T)                                          # 2024
    place(mix, swoosh(rng, 0.55, -24), WIPE[0] - 0.05)

    # 6. a warm drone under the last turn, wrapping through the loop point into the hook
    gate = np.zeros(N_FRAMES)
    for f in range(N_FRAMES):
        te = eff(f / FPS)
        if te >= FIN_CAM[0]:
            gate[f] = min(1.0, (te - FIN_CAM[0]) / 0.8)
        if f / FPS < WIPE[1] and f / FPS >= WIPE[0]:
            gate[f] = max(0.0, 1 - (f / FPS - WIPE[0]) / (WIPE[1] - WIPE[0]))
    gt = A.onepole_circ_fast(circ_interp(gate), 0.12)
    drone = np.zeros(NS)
    for fr_hz, lev in ((110.0, -29), (164.81, -32), (220.0, -36), (277.18, -39)):
        drone += np.sin(np.cumsum(integer_cycles(np.full(NS, 2 * math.pi * fr_hz / SR)))) * db(lev)
    wob = 1 + 0.15 * np.sin(np.cumsum(integer_cycles(np.full(NS, 2 * math.pi * 0.2 / SR))))
    mix += np.stack([drone * gt * wob, drone * gt * (2 - wob)], 1)

    out = A.circ_reverb(mix, rt60=1.6, wet=0.16)
    out = A.circ_filter(butter(2, 35, "high", fs=SR, output="sos"), out)
    meter = pyloudnorm.Meter(SR)
    for _ in range(5):
        out *= db(-14.0 - meter.integrated_loudness(out))
        if np.max(np.abs(resample_poly(out, 4, 1, axis=0))) > db(-1.2):
            out = np.tanh(out / db(-1.2) * 0.9) * db(-1.2) / 0.9 * 0.98
    loud = meter.integrated_loudness(out)
    tp = 20 * math.log10(np.max(np.abs(resample_poly(out, 4, 1, axis=0))))
    assert abs(loud + 14) < 0.3 and tp <= -1.0, (loud, tp)
    step = np.percentile(np.abs(np.diff(out, axis=0)), 99.9)
    print(f"loudness {loud:.2f} LUFS, true peak {tp:.2f} dBTP, seam {np.abs(out[0] - out[-1]).max():.4f} "
          f"(99.9th pct sample step {step:.4f}); {len(steps)} ticks, thunks at "
          + ", ".join(f"{k} {v:.3f}s" for k, v in clears.items()), flush=True)
    wavfile.write(out_wav, SR, out.astype(np.float32))
    if events_json:
        with open(events_json, "w") as fh:
            json.dump(dict(lufs=loud, true_peak=tp, ticks=len(steps), thunks=clears, chord=GV_DROP[1], bell=BAEK_T,
                           carved_total=float(cut.sum()), hz_range=[float(hz.min()), float(hz.max())],
                           h90=H90), fh, indent=1)


if __name__ == "__main__":
    render(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
