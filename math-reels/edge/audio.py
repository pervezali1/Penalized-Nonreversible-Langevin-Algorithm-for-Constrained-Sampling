"""Sonification for the edge of learning. Gradient-descent steps tick (then whir as they speed up); A's tone follows its
loss down and settles, B's follows its loss up and ends in an impact at the step it blows up; the map scans in with a
rising sweep; the zoom is a Shepard tone (a pitch that rises forever) whose glide follows the zoom speed, with a bell
at x10, x100, x1,000 and x10,000. Circular: the zoom (and its tone) runs across the loop point.
    python audio.py <workdir> <out.wav> [events.json]"""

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

from scene import DUR, FPS, N_FRAMES, REVEAL, TRAIN, WIPE, ZOOM0, step_of, zoom_level  # noqa: E402

sys.path.insert(0, os.path.join(ROOT, "pendulum"))
_spec = importlib.util.spec_from_file_location("pend_audio", os.path.join(ROOT, "pendulum", "audio.py"))
A = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(A)

SR = 48000
NS = int(SR * DUR)
TT = np.arange(NS) / SR
FRAME_T = np.arange(N_FRAMES) / FPS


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


def tick(rng, level=-30):
    m = int(0.03 * SR)
    tap = rng.standard_normal(m) * np.exp(-np.arange(m) / (0.004 * SR))
    tap = sosfilt(butter(2, [1800, 6000], "band", fs=SR, output="sos"), tap)
    return tap / (np.max(np.abs(tap)) + 1e-9) * db(level)


def swoosh(rng, seconds, level, lo=500, hi=4000):
    n = int(seconds * SR)
    t = np.arange(n) / SR
    x = sosfilt(butter(2, [lo, hi], "band", fs=SR, output="sos"), rng.standard_normal(n))
    x /= np.std(x) * 3
    return x * np.sin(np.pi * t / seconds) ** 2 * db(level)


def eff(t):
    """Effective scene time for real time t (the first 2.9 s continue the end of the loop)."""
    return t + DUR if t < WIPE[1] else t


def time_of_step(k):
    lo, hi = TRAIN
    for _ in range(50):
        mid = (lo + hi) / 2
        if step_of(mid) < k:
            lo = mid
        else:
            hi = mid
    return hi


def time_of_zoom(z):
    lo, hi = ZOOM0, DUR
    for _ in range(60):
        mid = (lo + hi) / 2
        if zoom_level(mid) < z:
            lo = mid
        else:
            hi = mid
    return hi


def render(work, out_wav, events_json=None):
    with open(f"{work}/edge.json") as fh:
        meta = json.load(fh)
    d = np.load(f"{work}/demo.npz")
    lossA, lossB = d["lossA"], d["lossB"]
    L0 = float(lossA[0])
    kB = int(meta["demo_B"]["blew_up_step"])
    close = np.abs(d["outA"] - float(d["y"])) < 1e-4
    kA = int(len(close) - np.argmin(close[::-1])) if not close.all() else 0
    rng = np.random.default_rng(73)
    mix = np.zeros((NS, 2))
    bell = A.bell_e6()
    # gradient-descent steps: a tick each for the slow first ones, then a whir that follows the step rate
    for k in range(1, 40):
        t0 = time_of_step(k)
        if k > 1 and t0 - time_of_step(k - 1) < 0.07:
            break
        place(mix, tick(rng, -29 + 0.15 * k), t0)
    rate = np.zeros(N_FRAMES)
    for f in range(N_FRAMES):
        te = eff(f / FPS)
        if TRAIN[0] <= te <= TRAIN[1]:
            rate[f] = (step_of(te + 0.5 / FPS) - step_of(te - 0.5 / FPS)) * FPS
    r = A.onepole_circ_fast(circ_interp(np.clip(rate / 250, 0, 1)), 0.08)
    whir = A.circ_filter(butter(2, [900, 5000], "band", fs=SR, output="sos"), rng.standard_normal(NS))
    whir = whir / np.std(whir) * r ** 1.5 * db(-31)
    mix += np.stack([whir * 0.9, whir], 1)
    # the two losses as two tones (A settles low, B climbs), during training and a little after
    vA = np.zeros(N_FRAMES)
    vB = np.zeros(N_FRAMES)
    gA = np.zeros(N_FRAMES)
    gB = np.zeros(N_FRAMES)
    for f in range(N_FRAMES):
        te = eff(f / FPS)
        if TRAIN[0] - 0.2 <= te <= TRAIN[1] + 0.8:
            k = min(int(step_of(te)), 499)
            vA[f] = math.log10(max(lossA[min(k, len(lossA) - 1)] / L0, 1e-12))
            gA[f] = 1.0 if te <= TRAIN[1] + 0.3 else 0.0
            if k < kB:
                vB[f] = math.log10(max(lossB[k] / L0, 1e-12))
                gB[f] = 1.0
    ga = A.onepole_circ_fast(circ_interp(gA), 0.06)
    gb = A.onepole_circ_fast(circ_interp(gB), 0.02)
    va = A.onepole_circ_fast(circ_interp(np.clip(vA, -9, 6)), 0.03)
    vb = A.onepole_circ_fast(circ_interp(np.clip(vB, -9, 6)), 0.03)
    phA = np.cumsum(integer_cycles(2 * math.pi * 220.0 * 2 ** (va / 9) / SR))
    phB = np.cumsum(integer_cycles(2 * math.pi * 233.1 * 2 ** (vb / 3) / SR))
    toneA = (np.sin(phA) + 0.3 * np.sin(2 * phA)) * ga * db(-24)
    toneB = (np.sin(phB) + 0.35 * np.sin(3 * phB)) * gb * db(-26)
    mix += np.stack([toneA * 0.95 + toneB * 0.55, toneA * 0.55 + toneB * 0.95], 1)
    tB = time_of_step(kB)
    place(mix, A.impact(rng) * 0.4, tB)
    place(mix, swoosh(rng, 0.5, -19, 300, 6000), tB - 0.05)
    # the map scans in
    n = int((REVEAL[1] - REVEAL[0]) * SR)
    t = np.arange(n) / SR
    noise = rng.standard_normal(n)
    sweep = A.bandpass_sweep(noise, 300, 5000, t[-1], q=3.0)
    sweep = sweep / np.std(sweep) * np.sin(np.pi * t / t[-1]) ** 1.5 * db(-29)
    place(mix, sweep, REVEAL[0])
    place(mix, A.pluck(98.0, 0.7, 0.0), REVEAL[1])
    # A and B marked
    place(mix, plink(659.3, db(-20), 0.12, 0.6), 13.1)
    place(mix, plink(880.0, db(-21), 0.12, 0.6), 13.22)
    # the zoom: a Shepard tone whose glide follows the zoom
    zf = np.zeros(N_FRAMES)
    gz = np.zeros(N_FRAMES)
    for f in range(N_FRAMES):
        t = f / FPS
        te = eff(t)
        zf[f] = zoom_level(te)
        if te >= ZOOM0:
            g = min(1.0, (te - ZOOM0) / 0.6)
            if t < WIPE[1]:
                g = 1.0 if t < WIPE[0] else max(0.0, 1 - (t - WIPE[0]) / (WIPE[1] - WIPE[0]))
            gz[f] = g
    # unwrap the zoom across the loop so the pitch keeps rising through the seam and into silence
    zz = circ_interp(zf)
    gzz = A.onepole_circ_fast(circ_interp(gz), 0.05)
    shep = np.zeros(NS)
    NP, FMIN = 8, 45.0
    for k in range(NP):
        p = (k + zz * 0.8) % NP
        fr = FMIN * 2 ** p
        amp = np.exp(-((p - NP / 2) / (NP / 5.0)) ** 2)
        ph = np.cumsum(integer_cycles(2 * math.pi * fr / SR))
        shep += np.sin(ph) * amp
    shep *= gzz * db(-27)
    mix += np.stack([shep, shep * 0.97], 1)
    for m in (1, 2, 3, 4):
        z = m * math.log2(10)
        if z <= zf.max():
            place(mix, bell * 0.7, time_of_zoom(z))
    # the moments
    place(mix, swoosh(rng, 0.6, -20), WIPE[0] - 0.05)
    place(mix, A.chime(), 2.6)
    place(mix, A.chime(), 5.2)
    place(mix, plink(440.0, db(-18), 0.25, 1.2), time_of_step(kA))     # A settles
    place(mix, plink(659.3, db(-20), 0.25, 1.2), time_of_step(kA) + 0.1)
    place(mix, bell * 1.0, 8.8)
    place(mix, A.pluck(130.8, 0.7, 0.0), 10.75)
    place(mix, A.pluck(98.0, 0.6, 0.0), 15.5)
    place(mix, A.chime(), 18.4)
    place(mix, A.impact(rng) * 0.25, 21.4)
    place(mix, plink(523.3, db(-19), 0.15, 0.8), 25.0)
    place(mix, plink(784.0, db(-20), 0.15, 0.8), 25.12)
    place(mix, A.chime(), 27.5)
    drone = np.zeros(NS)
    for fr_hz, lev in ((55.0, -29), (82.41, -31)):
        drone += np.sin(np.cumsum(integer_cycles(np.full(NS, 2 * math.pi * fr_hz / SR)))) * db(lev)
    mix += np.stack([drone, drone], 1)
    out = A.circ_reverb(mix, rt60=1.8, wet=0.18)
    out = A.circ_filter(butter(2, 30, "high", fs=SR, output="sos"), out)
    meter = pyloudnorm.Meter(SR)
    for _ in range(4):                                  # the gate depends on level, so settle it in a few passes
        out *= db(-14.0 - meter.integrated_loudness(out))
        if np.max(np.abs(resample_poly(out, 4, 1, axis=0))) > db(-1.0):
            out = np.tanh(out / db(-1.0) * 0.9) * db(-1.0) / 0.9 * 0.98
    loud = meter.integrated_loudness(out)
    tp = 20 * math.log10(np.max(np.abs(resample_poly(out, 4, 1, axis=0))))
    step = np.percentile(np.abs(np.diff(out, axis=0)), 99.9)
    print(f"loudness {loud:.2f} LUFS, true peak {tp:.2f} dBTP, seam {np.abs(out[0] - out[-1]).max():.4f} "
          f"(99.9th pct sample step {step:.4f}), B blows up at {tB:.2f}s")
    wavfile.write(out_wav, SR, out.astype(np.float32))
    if events_json:
        with open(events_json, "w") as fh:
            json.dump(dict(lufs=loud, true_peak=tp, b_blows_up_at=tB), fh)


if __name__ == "__main__":
    render(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
