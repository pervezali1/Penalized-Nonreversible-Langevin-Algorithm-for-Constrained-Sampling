"""Sonification for Robin's criterion. A plink for each divisor of 12 and a chime for their sum; a plink for each of
the 26 numbers that cross the line as the count reaches them (lower as they sit closer to the line) and a bell for
5040, the last; a rising sweep while the count runs to 10^8. From the champions on, the line is a steady tone and the
champion is a second tone, flat by an amount proportional to its gap: the two beat against each other, and the
beating slows to a standstill as the champion creeps closer. Circular.
    python audio.py <robin.npz> <out.wav> [events.json]"""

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

from scene import BIG, DUR, EG, FPS, N_FRAMES, SMALL, WIPE, count_to, digits_log  # noqa: E402

sys.path.insert(0, os.path.join(ROOT, "pendulum"))
_spec = importlib.util.spec_from_file_location("pend_audio", os.path.join(ROOT, "pendulum", "audio.py"))
A = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(A)

SR = 48000
NS = int(SR * DUR)
TT = np.arange(NS) / SR
FRAME_T = np.arange(N_FRAMES) / FPS
LINE_HZ = 330.0
BEAT_PER_GAP = 6.0 / 0.06                          # beat frequency (Hz) per unit of gap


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


def plink(freq, level, tau_=0.06, seconds=0.3):
    n = int(seconds * SR)
    t = np.arange(n) / SR
    out = (np.sin(2 * math.pi * freq * t) + 0.3 * np.sin(2 * math.pi * 2.01 * freq * t)) * np.exp(-t / tau_)
    return out * np.minimum(1, t / 0.001) * level


def swoosh(rng, seconds, level, lo=500, hi=4000):
    n = int(seconds * SR)
    t = np.arange(n) / SR
    x = sosfilt(butter(2, [lo, hi], "band", fs=SR, output="sos"), rng.standard_normal(n))
    x /= np.std(x) * 3
    return x * np.sin(np.pi * t / seconds) ** 2 * db(level)


def eff(t):
    return t + DUR if t < WIPE[1] else t


def time_of_count(lx):
    lo, hi = SMALL[0], SMALL[1]
    for _ in range(50):
        mid = (lo + hi) / 2
        if count_to(mid) < lx:
            lo = mid
        else:
            hi = mid
    return hi


def render(data_path, out_wav, events_json=None):
    d = np.load(data_path)
    ch_ld, ch_sc = np.log10(d["champs"][:, 0]), d["champs"][:, 1]
    rng = np.random.default_rng(74)
    mix = np.zeros((NS, 2))
    bell = A.bell_e6()
    # the divisors of 12, then their sum
    for i, f0 in enumerate((523.3, 587.3, 659.3, 784.0, 880.0, 1046.5)):
        place(mix, plink(f0, db(-19), 0.09, 0.5), 3.0 + 0.24 * i)
    place(mix, A.chime(), 4.6)
    place(mix, A.pluck(110.0, 0.7, 0.0), 7.1)                 # 12 lands above the line
    # the numbers that cross the line, as the count reaches them
    for n, sc in zip(d["viol"], d["viol_score"]):
        if n == 12:
            continue
        t0 = time_of_count(math.log10(n))
        f0 = 392.0 * 2 ** (min(sc - EG, 1.0) * 1.2)
        L = 0.5 + 0.4 * math.sin(n)
        c = plink(f0, db(-19), 0.08, 0.5)
        place(mix, np.stack([c * L, c * (1 - L)], 1), t0)
    place(mix, bell * 1.1, time_of_count(math.log10(5040)))
    # the count runs on to 10^8
    n = int((BIG[1] - BIG[0]) * SR)
    t = np.arange(n) / SR
    sweep = A.bandpass_sweep(rng.standard_normal(n), 250, 6000, t[-1], q=3.0)
    sweep = sweep / np.std(sweep) * np.sin(np.pi * t / t[-1]) ** 1.5 * db(-30)
    place(mix, sweep, BIG[0])
    # the line and the champion: two tones beating at a rate proportional to the gap
    gap = np.zeros(N_FRAMES)
    gate = np.zeros(N_FRAMES)
    for f in range(N_FRAMES):
        tt = f / FPS
        te = eff(tt)
        if te >= 17.4:
            k = max(0, int(np.searchsorted(ch_ld, digits_log(te), side="right") - 1))
            gap[f] = EG - ch_sc[k]
            g = min(1.0, (te - 17.4) / 0.8)
            if tt < WIPE[1]:
                g = 1.0 if tt < WIPE[0] else max(0.0, 1 - (tt - WIPE[0]) / (WIPE[1] - WIPE[0]))
            gate[f] = g
    gp = A.onepole_circ_fast(circ_interp(gap), 0.03)
    gt = A.onepole_circ_fast(circ_interp(gate), 0.08)
    ph_line = np.cumsum(integer_cycles(np.full(NS, 2 * math.pi * LINE_HZ / SR)))
    ph_ch = np.cumsum(integer_cycles(2 * math.pi * (LINE_HZ - BEAT_PER_GAP * gp) / SR))
    line = (np.sin(ph_line) + 0.2 * np.sin(2 * ph_line)) * gt * db(-27)
    champ = (np.sin(ph_ch) + 0.2 * np.sin(2 * ph_ch)) * gt * db(-27)
    mix += np.stack([line * 0.8 + champ * 0.6, line * 0.6 + champ * 0.8], 1)
    # the moments
    place(mix, swoosh(rng, 0.6, -20), WIPE[0] - 0.05)
    place(mix, A.chime(), 2.6)
    place(mix, A.chime(), 8.1)
    place(mix, A.pluck(98.0, 0.7, 0.0), 12.6)
    place(mix, A.impact(rng) * 0.25, 15.2)
    place(mix, A.chime(), 17.6)
    place(mix, plink(659.3, db(-20), 0.15, 0.8), 20.6)
    place(mix, plink(987.8, db(-21), 0.15, 0.8), 21.9)
    place(mix, bell * 0.9, 23.5)
    place(mix, A.impact(rng) * 0.3, 26.8)
    place(mix, A.chime(), 26.9)
    drone = np.zeros(NS)
    for fr_hz, lev in ((55.0, -29), (82.41, -31)):
        drone += np.sin(np.cumsum(integer_cycles(np.full(NS, 2 * math.pi * fr_hz / SR)))) * db(lev)
    mix += np.stack([drone, drone], 1)
    out = A.circ_reverb(mix, rt60=1.8, wet=0.18)
    out = A.circ_filter(butter(2, 30, "high", fs=SR, output="sos"), out)
    meter = pyloudnorm.Meter(SR)
    for _ in range(4):
        out *= db(-14.0 - meter.integrated_loudness(out))
        if np.max(np.abs(resample_poly(out, 4, 1, axis=0))) > db(-1.0):
            out = np.tanh(out / db(-1.0) * 0.9) * db(-1.0) / 0.9 * 0.98
    loud = meter.integrated_loudness(out)
    tp = 20 * math.log10(np.max(np.abs(resample_poly(out, 4, 1, axis=0))))
    step = np.percentile(np.abs(np.diff(out, axis=0)), 99.9)
    print(f"loudness {loud:.2f} LUFS, true peak {tp:.2f} dBTP, seam {np.abs(out[0] - out[-1]).max():.4f} "
          f"(99.9th pct sample step {step:.4f})")
    wavfile.write(out_wav, SR, out.astype(np.float32))
    if events_json:
        with open(events_json, "w") as fh:
            json.dump(dict(lufs=loud, true_peak=tp), fh)


if __name__ == "__main__":
    render(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
