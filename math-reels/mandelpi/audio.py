"""Sonification for pi in the Mandelbrot set. Every hop of the drawn orbits is a tick, panned left or right by which
side of -1/2 the orbit lands on (its real ping-pong), so gap 0.1 is a stereo patter and gap 0.01 a whirr; each deeper
decade is a whirr whose pitch rises with log(steps). Each new digit of pi that the step count matches rings a bell on a
pentatonic scale (3-1-4-1-5-9-2-6-5); the dent plays the same melody an octave lower. A rising sweep under the zooms, a
pad under the tan picture, a low drone under the history, a detuned buzz on the wrong float count and a chime on the
right one, and a quiet pad that breathes with the lens (2 s period). Circular.
    python audio.py <mandel.npz> <out.wav> [events.json]"""

import json
import math
import os
import sys

import numpy as np
import pyloudnorm
from scipy.io import wavfile
from scipy.signal import butter, resample_poly

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import importlib.util  # noqa: E402

from scene import (CHIP_T, DEC, DENT_DEC, DENT_FLY, DUR, END_LENS, FPS, G001, G01, HIST_T,  # noqa: E402
                   HOP_LAND, HUD_END, LENS_OUT, T9_RESET, TAN_T, WIPE, ZIN1, ZIN2)

sys.path.insert(0, os.path.join(ROOT, "pendulum"))
_spec = importlib.util.spec_from_file_location("pend_audio", os.path.join(ROOT, "pendulum", "audio.py"))
A = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(A)

SR = 48000
NS = int(SR * DUR)
TT = np.arange(NS) / SR
PI_DIGITS = "314159265358979"
# a pentatonic scale over two octaves (C D E G A), indexed by the digit
PENTA = [523.25, 587.33, 659.25, 783.99, 880.00, 1046.50, 1174.66, 1318.51, 1567.98, 1760.00]


def db(x):
    return 10 ** (x / 20)


def integer_cycles(inc):
    C = inc.sum() / (2 * math.pi)
    return inc + 2 * math.pi * ((round(C) - C) / DUR) / SR


def place(buf, clip, t0):
    i0 = int(round(t0 * SR)) % NS
    idx = (i0 + np.arange(len(clip))) % NS
    if buf.ndim == 2 and clip.ndim == 1:
        clip = np.stack([clip, clip], 1)
    np.add.at(buf, idx, clip)


def tick(freq, level, pan, tau_=0.012):
    """A soft tick: a 2 ms raised-cosine attack (a sharper one makes the AAC encoder overshoot), and the 2.7x partial
    only while it stays below about 5.4 kHz."""
    n = int(0.06 * SR)
    t = np.arange(n) / SR
    part = 0.4 if freq <= 2000 else 0.0
    out = (np.sin(2 * math.pi * freq * t) + part * np.sin(2 * math.pi * 2.7 * freq * t)) * np.exp(-t / tau_)
    out *= np.where(t < 0.002, 0.5 - 0.5 * np.cos(np.pi * t / 0.002), 1.0) * level
    L, R = math.cos((pan + 1) * math.pi / 4), math.sin((pan + 1) * math.pi / 4)
    return np.stack([out * L, out * R], 1)


def bell(freq, level, seconds=2.2):
    n = int(seconds * SR)
    t = np.arange(n) / SR
    out = np.zeros(n)
    for mult, a, tau in ((1, 1.0, 0.7), (2.76, 0.35, 0.3), (5.40, 0.12, 0.15)):
        out += a * np.sin(2 * math.pi * freq * mult * t) * np.exp(-t / tau)
    return out * np.minimum(1, t / 0.002) * level / 1.5


def env(t0, t1, fade_in=0.08, fade_out=0.12):
    """A circular gate from t0 to t1 with raised-cosine edges."""
    x = (TT - t0) % DUR
    d = (t1 - t0) % DUR
    g = np.where(x < d, 1.0, 0.0)
    g *= np.where(x < fade_in, 0.5 - 0.5 * np.cos(np.pi * np.clip(x / fade_in, 0, 1)), 1.0)
    g *= np.where((d - x) < fade_out, 0.5 - 0.5 * np.cos(np.pi * np.clip((d - x) / fade_out, 0, 1)), 1.0)
    return g


def render(data_path, out_wav, events_json=None):
    d = np.load(data_path)
    with open(data_path.replace(".npz", ".json")) as fh:
        m = json.load(fh)
    neck = {r["k"]: r for r in m["neck"]}
    dent = {r["k"]: r for r in m["dent"]}
    rng = np.random.default_rng(80)
    mix = np.zeros((NS, 2))
    # ---------------------------------------------------------------- the hops of the drawn orbits
    o0 = d["neck_orbit_0"]
    for i, th in enumerate(HOP_LAND):                      # gap 1: z1, z2, z3 (escaped), as each hop lands
        pan = float(np.clip((o0[0, i + 1] + 0.5) * 1.5, -0.9, 0.9))
        place(mix, tick(700 * 1.25 ** i, db(-16), pan, 0.03), th)
    for k, win in ((1, G01), (2, G001)):
        o = d[f"neck_orbit_{k}"]
        n = neck[k]["n"]
        assert o.shape[1] == n + 1
        for i in range(1, n + 1):                         # hop i lands on z_i, panned by its side of -1/2
            t_i = win[0] + (i / n) * (win[1] - win[0])
            pan = 0.85 * math.copysign(1.0, o[0, i] + 0.5)
            f0 = 900 + 600 * (i / n)
            place(mix, tick(f0, db(-21 if k == 1 else -27), pan), t_i)
    # ---------------------------------------------------------------- deeper decades: a whirr per orbit
    for k, t0, t1 in DEC:
        nn = int(round((t1 - t0) * SR))
        t = np.arange(nn) / SR
        f = 110.0 * 2 ** (math.log10(neck[k]["n"]) / 3.0)   # pitch rises with log(steps)
        rate = 24.0 + 4 * k                                 # the left-right alternation
        ph = 2 * math.pi * f * t
        tone = np.sin(ph) + 0.35 * np.sin(2 * ph) + 0.15 * np.sin(3 * ph)
        e = np.sin(np.pi * np.clip(t / (t1 - t0), 0, 1)) ** 0.7
        L = 0.5 + 0.5 * np.sign(np.sin(2 * math.pi * rate * t))
        lev = db(-30 if k < 9 else -27)
        clip = np.stack([tone * e * lev * (0.35 + 0.65 * L), tone * e * lev * (1 - 0.65 * L)], 1)
        place(mix, clip, t0)
    # ---------------------------------------------------------------- a bell for each new digit of pi matched
    def bells(t_land, prev, cur, octave, level):
        for j, dg in enumerate(range(prev, cur)):
            place(mix, bell(PENTA[int(PI_DIGITS[dg])] * octave, level), t_land + 0.11 * j)
    # 10^-9: the counter steps through the lens's snapshots (it shows snapshot i from the frame where it dominates)
    _, t0, t1 = DEC[-1]
    snaps = m["window"]["snap_steps"]
    ns = len(snaps)
    t_snap = [math.ceil((t0 + (i + 0.5) / ns * (t1 - t0)) * FPS - 1e-9) / FPS for i in range(ns)]
    for i, (ts, st) in enumerate(zip(t_snap, snaps)):
        f0 = 500.0 * 2 ** (math.log10(st) / 4.0)
        place(mix, tick(f0, db(-22), 0.6 * math.sin(1.7 * i)), ts)
    prev = 0
    lands = [(0, HOP_LAND[2]), (1, G01[1]), (2, G001[1])] + [(k, t1) for k, _, t1 in DEC[:-1]] + [(9, t_snap[-1])]
    for k, t_land in lands:
        cur = neck[k]["pi_digits_steps"]
        if cur > prev:
            bells(t_land, prev, cur, 1.0, db(-17 if k < 9 else -14))
        else:
            place(mix, A.pluck(196.0, 0.5, 0.0), t_land)      # no new digit: a soft pluck
        prev = max(prev, cur)
    assert prev == 9
    place(mix, A.impact(rng) * 0.22, t_snap[-1])
    place(mix, A.pluck(130.81, 0.45, 0.0), T9_RESET)       # the counter starts again from 0 for gap 10^-9
    prev = 0
    for k, t_land in DENT_DEC:                              # the dent: the same melody an octave lower
        cur = dent[k]["pi_digits_steps"]
        bells(t_land + 0.11, prev, cur, 0.5, db(-16))
        prev = cur
    assert prev == 9
    # ---------------------------------------------------------------- sweeps, pad, drone
    for t0, t1, lo, hi in ((ZIN1[0], ZIN2[1], 300, 5000), (DENT_FLY[0], DENT_FLY[1], 300, 4000)):
        nn = int((t1 - t0) * SR)
        t = np.arange(nn) / SR
        sw = A.bandpass_sweep(rng.standard_normal(nn), lo, hi, t[-1], q=3.0)
        sw = sw / np.std(sw) * np.sin(np.pi * t / t[-1]) ** 1.5 * db(-31)
        place(mix, sw, t0)
    place(mix, A.bandpass_sweep(rng.standard_normal(int(0.6 * SR)), 3000, 400, 0.6, q=2.5) * 0.002,
          WIPE[0] - 0.05)
    pad = np.zeros(NS)
    for fr_hz, lev in ((261.63, -31), (329.63, -33), (392.0, -32), (440.0, -34)):
        pad += np.sin(np.cumsum(integer_cycles(np.full(NS, 2 * math.pi * fr_hz / SR)))) * db(lev)
    pad *= env(TAN_T[0], TAN_T[1] + 0.2, 0.5, 0.6)
    drone = np.zeros(NS)
    for fr_hz, lev in ((55.0, -26), (82.41, -29)):
        drone += np.sin(np.cumsum(integer_cycles(np.full(NS, 2 * math.pi * fr_hz / SR)))) * db(lev)
    drone *= env(HIST_T[0], HIST_T[1] + 0.2, 0.5, 0.6)
    # the breathing bed: always on, 15 breaths per loop (the lens's 2 s period)
    breath = 0.65 + 0.35 * np.sin(2 * math.pi * TT / 2.0)
    bed = np.zeros(NS)
    for fr_hz, lev in ((110.0, -31), (164.81, -33), (220.0, -36)):
        bed += np.sin(np.cumsum(integer_cycles(np.full(NS, 2 * math.pi * fr_hz / SR)))) * db(lev)
    bed *= breath
    # the cross's hum, while the 10^-9 cross is in the lens: the last whirr's pitch, held, breathing with it
    f9 = 110.0 * 2 ** (math.log10(neck[9]["n"]) / 3.0)
    hum = np.zeros(NS)
    for mult, lev in ((0.5, -28), (1.0, -32), (1.5, -36)):
        hum += np.sin(np.cumsum(integer_cycles(np.full(NS, 2 * math.pi * f9 * mult / SR)))) * db(lev)
    hum *= breath * (env(DEC[-1][2], LENS_OUT[1], 0.3, 0.4) + env(END_LENS[0], WIPE[1], 0.5, 0.45))
    mix += np.stack([pad + drone + bed + hum * 0.9, pad + drone + bed + hum], 1)
    # ---------------------------------------------------------------- honesty: the wrong count buzzes, the right one chimes
    nn = int(0.45 * SR)
    t = np.arange(nn) / SR
    buzz = sum(np.sign(np.sin(2 * math.pi * f * t)) * 0.5 for f in (116.0, 123.0))
    buzz = buzz * np.exp(-t / 0.18) * np.minimum(1, t / 0.005) * db(-24)
    place(mix, np.stack([buzz * 0.9, buzz], 1), CHIP_T[0] + 0.45)
    place(mix, A.chime(), CHIP_T[0] + 0.72)
    place(mix, bell(PENTA[5] * 0.5, db(-20)), HUD_END)       # the end state's count rolls in again
    out = A.circ_reverb(mix, rt60=1.6, wet=0.2)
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
            json.dump(dict(lufs=loud, true_peak=tp, seam=float(np.abs(out[0] - out[-1]).max()),
                           step=float(step)), fh)


if __name__ == "__main__":
    render(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
