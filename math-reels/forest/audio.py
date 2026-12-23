"""Sonification for the forest fire. A crackle whose grains follow the number of trees catching fire in each frame
(one grain per tree in the toy forest), over a low drone whose filter opens with the share of trees burned. Dead air
when fire 1 dies; the rewind is fire 1's own crackle played backwards and fast. A bright pluck for the added tree, a
soft tick when it catches, a boom when the fire reaches the bottom. In the mosaic every forest that burns through
is a plink, pitched by its tipping density (earlier is lower) and panned by its column, so the flips arrive as a
burst of rain on the cliff. A chord over the end state. Rendered circularly over exactly 30 s.
    python audio.py <forest.npz> <out.wav> [events.json]"""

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

from scene import (DEMO_LIT, DEMO_SPF, DIAL_BACK, DIAL_IN, DIAL_OURS, DUR, EXPAND, F1_T, F2_KEYS, FPS,  # noqa: E402
                   FRAME_TE, MCOLS, N_FRAMES, NSQ, PATH_T, POP_T, REWIND, SHRINK, WIPE, Scene)

sys.path.insert(0, os.path.join(ROOT, "pendulum"))
_spec = importlib.util.spec_from_file_location("pend_audio", os.path.join(ROOT, "pendulum", "audio.py"))
A = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(A)

SR = 48000
NS = int(SR * DUR)
TT = np.arange(NS) / SR
FRAME_T = np.arange(N_FRAMES) / FPS
DRONE_HZ = (55.0, 82.5)                            # A1 and its fifth: whole numbers of cycles in 30 s
PENTA = (220.0, 261.63, 293.66, 329.63, 392.0, 440.0, 523.25, 587.33, 659.26, 783.99, 880.0)
P_LO, P_HI = 0.573, 0.607                          # the plinks' pitch range (tipping densities)


def db(x):
    return 10 ** (x / 20)


def circ_interp(v):
    return np.interp(TT, np.append(FRAME_T, DUR), np.append(v, v[0]))


def place(buf, clip, t0):
    i0 = int(round(t0 * SR)) % NS
    idx = (i0 + np.arange(len(clip))) % NS
    if buf.ndim == 2 and clip.ndim == 1:
        clip = np.stack([clip, clip], 1)
    np.add.at(buf, idx, clip)


def pan(clip, p):
    a = (min(max(p, -1.0), 1.0) + 1) * math.pi / 4
    return np.stack([clip * math.cos(a), clip * math.sin(a)], 1)


def plink(freq, level, tau_=0.07, seconds=0.35):
    n = int(seconds * SR)
    t = np.arange(n) / SR
    out = (np.sin(2 * math.pi * freq * t) + 0.25 * np.sin(2 * math.pi * 2.01 * freq * t)) * np.exp(-t / tau_)
    return out * np.minimum(1, t / 0.001) * level


def noise_sweep(rng, seconds, f0, f1, level, q=3.0):
    n = int(seconds * SR)
    t = np.arange(n) / SR
    x = A.bandpass_sweep(rng.standard_normal(n), f0, f1, seconds, q=q)
    return x / (np.std(x) + 1e-12) * np.sin(np.pi * t / seconds) ** 2 * db(level)


def grain_bank(rng, n=96):
    """Short crackle grains: mostly sharp ticks, some deeper pops."""
    bank = []
    for i in range(n):
        if i % 3:
            m, tau, band = int(SR * 0.006), rng.uniform(0.0006, 0.0018), (rng.uniform(1500, 3000),
                                                                           rng.uniform(5000, 9000))
        else:
            m, tau, band = int(SR * 0.02), rng.uniform(0.002, 0.005), (rng.uniform(300, 600), rng.uniform(1500, 2500))
        t = np.arange(m) / SR
        x = sosfilt(butter(2, band, "band", fs=SR, output="sos"), rng.standard_normal(m) * np.exp(-t / tau))
        bank.append(x / (np.max(np.abs(x)) + 1e-9))
    return bank


def grains(buf, rng, bank, t0, k, level, spread):
    for _ in range(k):
        g = bank[rng.integers(len(bank))] * level * db(rng.uniform(-6, 0))
        place(buf, pan(g, rng.uniform(-0.7, 0.7)), t0 + rng.uniform(0, spread))


def note_of(p):
    u = (p - P_LO) / (P_HI - P_LO)
    return PENTA[int(np.clip(round(u * (len(PENTA) - 1)), 0, len(PENTA) - 1))]


def render(data_path, out_wav, events_json=None):
    sc = Scene(data_path)
    m = sc.meta
    rng = np.random.default_rng(76)
    mix = np.zeros((NS, 2))
    fire1 = np.zeros((NS, 2))                       # fire 1's crackle on its own (the rewind plays it backwards)
    bank = grain_bank(rng)
    te = FRAME_TE
    order = np.argsort(te, kind="stable")

    # ---- the toy forest: one grain per tree as it catches
    ds = sc.demo_step
    for s in range(m["demo"]["last_step"] + 1):
        k = int(np.sum(ds == s))
        grains(mix, rng, bank, DEMO_LIT + s * DEMO_SPF / FPS, k, db(-17), 0.05)
    assert int(np.sum(ds >= 0)) == m["demo"]["burned"]

    # ---- the two fires: grains per frame follow the trees that catch in that frame (an exact count), with a
    #      short memory for the trees still burning
    burning = np.zeros(N_FRAMES)
    lit_total = [0, 0]
    keep = math.exp(-1 / (FPS * 0.3))
    prev_s1 = prev_s2 = -1
    b = 0.0
    for f in order:
        x = te[f]
        lit = 0
        if F1_T[0] <= x < REWIND[0]:
            s = sc.f_s1[f]
            lit = int(sc.cum1[s] - (sc.cum1[prev_s1] if prev_s1 >= 0 else 0)) if s > prev_s1 else 0
            prev_s1 = max(prev_s1, s)
            lit_total[0] += lit
        elif F2_KEYS[0][0] <= x < SHRINK[0]:
            s = sc.f_s2[f]
            lit = int(sc.cum2[s] - (sc.cum2[prev_s2] if prev_s2 >= 0 else 0)) if s > prev_s2 else 0
            prev_s2 = max(prev_s2, s)
            lit_total[1] += lit
        b = b * keep + lit
        burning[f] = b
        if lit or b > 1:
            k = rng.poisson(min(14.0, 0.12 * math.sqrt(b)))
            lev = db(-25) * (0.6 + 0.4 * min(1.0, b / 5000))
            grains(fire1 if x < REWIND[0] else mix, rng, bank, x, k, lev, 1 / FPS)
    assert lit_total == [m["fire1"]["burned"], m["fire2"]["burned"]], lit_total
    mix += fire1
    # embers: a sparse crackle while the finished fire 2 flickers (after it ends, and in the end state)
    for f in order:
        x = te[f]
        if F2_KEYS[-1][0] + 0.3 <= x < SHRINK[0] or x >= EXPAND[1]:
            grains(mix, rng, bank, x, rng.poisson(0.12), db(-31), 1 / FPS)

    # ---- the rewind: fire 1's crackle, backwards and three times as fast, with a falling sweep
    i0, i1 = int(F1_T[0] * SR), int((F1_T[1] + 0.3) * SR)
    zip_ = resample_poly(fire1[i0:i1][::-1], 1, 3, axis=0)
    zip_ = A.circ_filter(butter(2, 3500, "low", fs=SR, output="sos"), zip_) * 1.4
    zip_ *= np.minimum(1, np.arange(len(zip_)) / (0.05 * SR))[:, None]
    place(mix, zip_, REWIND[0])
    place(mix, noise_sweep(rng, REWIND[1] - REWIND[0], 2600, 380, -31), REWIND[0])

    # ---- the drone: additive harmonics through a low-pass whose cutoff follows the burned share
    share = np.zeros(N_FRAMES)
    gain = np.ones(N_FRAMES)
    for f in range(N_FRAMES):
        x = te[f]
        if x < F1_T[0]:
            s = math.floor((x - DEMO_LIT) * FPS / DEMO_SPF + 1e-6) if x >= DEMO_LIT else -1
            share[f] = np.sum((ds >= 0) & (ds <= s)) / m["demo"]["trees"]
        elif x < REWIND[0]:
            share[f] = sc.cum1[sc.f_s1[f]] / sc.n1 if sc.f_s1[f] >= 0 else 0.0
        elif x < REWIND[1] + 0.05:
            share[f] = sc.cum1[sc.f_rew[f]] / sc.n1 if sc.f_rew[f] >= 0 else 0.0
        elif x < F2_KEYS[0][0]:
            share[f] = 0.0
        elif x < DIAL_IN[0] or x >= EXPAND[1]:
            s = sc.last2 if x >= EXPAND[1] else sc.f_s2[f]
            share[f] = sc.cum2[s] / sc.n2 if s >= 0 else 0.0
        else:
            share[f] = sc.f_through[f] / 1000
        if F1_T[1] + 0.2 <= x < REWIND[0]:
            gain[f] = 0.4                          # dead air
        elif DIAL_IN[0] <= x < EXPAND[0]:
            gain[f] = 0.8
    fc = 90 * 2 ** (np.minimum(A.onepole_circ_fast(circ_interp(share), 0.15), 1.0) * 4.5)
    gn = A.onepole_circ_fast(circ_interp(gain), 0.25)
    drone = np.zeros(NS)
    for f0, lev in zip(DRONE_HZ, (-22, -25)):
        assert abs(f0 * DUR - round(f0 * DUR)) < 1e-9
        for k in range(1, 25):
            amp = (1 / k) / (1 + (k * f0 / fc) ** 4)
            drone += np.sin(2 * math.pi * k * f0 * TT) * amp * db(lev)
    drone *= gn
    mix += np.stack([drone, drone], 1)

    # ---- the mosaic: a plink for every forest that burns through, as the dial reaches its tipping count
    fr = np.flatnonzero((te >= DIAL_IN[0]) & (te <= EXPAND[1] + 0.1))
    fr = fr[np.argsort(te[fr])]
    prev = sc.ns <= sc.f_dial[fr[0]]
    n_plinks = 0
    for f in fr:
        c = sc.ns <= sc.f_dial[f]
        new = np.flatnonzero(c & ~prev)
        prev = c
        if not len(new):
            continue
        lev = db(-25) * len(new) ** -0.4
        for i in new:
            f0 = note_of(sc.ns[i] / NSQ) * (2 if rng.random() < 0.1 else 1)
            col = i % MCOLS
            place(mix, pan(plink(f0, lev * db(rng.uniform(-3, 0))), (col - 19.5) / 22), te[f] + rng.uniform(0, 1 / FPS))
            n_plinks += 1
    assert n_plinks == int(sc.n_up.sum())
    place(mix, noise_sweep(rng, DIAL_BACK[1] - DIAL_BACK[0], 3400, 700, -32), DIAL_BACK[0])

    # ---- the moments
    bell = A.bell_e6()
    place(mix, noise_sweep(rng, 0.6, 500, 4000, -21), WIPE[0] - 0.05)              # the hook gives way
    for t0 in (DEMO_LIT, F1_T[0], F2_KEYS[0][0]):                                   # a top edge lights
        place(mix, noise_sweep(rng, 0.7, 300, 2200, -27), t0 - 0.12)
    place(mix, A.pluck(110.0, 0.5, 0.0), DEMO_LIT + (m["demo"]["last_step"] + 1) * DEMO_SPF / FPS)  # out
    place(mix, A.pluck(98.0, 0.6, 0.0), F1_T[1])                                    # fire 1 is out
    place(mix, A.pluck(880.0, 0.9, 0.15), POP_T)                                    # the added tree
    t_catch = float(sc.T2[sc.catch])
    place(mix, pan(A.woodblock() * 1.3, 0.35), t_catch)                             # it catches
    place(mix, pan(plink(1318.5, db(-24), 0.12, 0.6), 0.35), t_catch)
    place(mix, A.impact(rng) * 0.32, float(sc.T2[sc.bottom]))                        # the bottom edge
    place(mix, noise_sweep(rng, PATH_T[1] - PATH_T[0], 500, 5000, -30), PATH_T[0])
    place(mix, A.chime(), PATH_T[1])
    rc = A.chime(reverse=True)
    place(mix, rc, SHRINK[1] - len(rc) / SR + 0.02)                                 # into tile 75
    place(mix, bell * 0.8, DIAL_BACK[1])                                             # 59.3%
    place(mix, A.chime(), DIAL_OURS[1])                                              # ours
    # the end chord, held over the end state and across the seam
    n = int(4.4 * SR)
    t = np.arange(n) / SR
    env = np.minimum(1, t / 0.8) * np.clip((4.4 - t) / 0.6, 0, 1)
    chord = sum(np.sin(2 * math.pi * fq * t) * a for fq, a in ((220.0, 1.0), (261.63, 0.7), (329.63, 0.8),
                                                                  (493.88, 0.45)))
    place(mix, pan(chord * env * db(-31), 0.0), EXPAND[0] - 0.05)

    out = A.circ_reverb(mix, rt60=1.6, wet=0.16)
    out = A.circ_filter(butter(2, 30, "high", fs=SR, output="sos"), out)
    meter = pyloudnorm.Meter(SR)
    for _ in range(5):
        out *= db(-14.0 - meter.integrated_loudness(out))
        if np.max(np.abs(resample_poly(out, 4, 1, axis=0))) > db(-1.0):
            out = np.tanh(out / db(-1.0) * 0.9) * db(-1.0) / 0.9 * 0.98
    loud = meter.integrated_loudness(out)
    tp = 20 * math.log10(np.max(np.abs(resample_poly(out, 4, 1, axis=0))))
    step = np.percentile(np.abs(np.diff(out, axis=0)), 99.9)
    seam = np.abs(out[0] - out[-1]).max()
    print(f"loudness {loud:.2f} LUFS, true peak {tp:.2f} dBTP, seam {seam:.4f} (99.9th pct sample step {step:.4f}); "
          f"{n_plinks} plinks, catch at {t_catch:.3f} s, bottom at {float(sc.T2[sc.bottom]):.3f} s")
    wavfile.write(out_wav, SR, out.astype(np.float32))
    if events_json:
        with open(events_json, "w") as fh:
            json.dump(dict(lufs=loud, true_peak=tp, seam=float(seam), step999=float(step), plinks=n_plinks,
                           catch_t=t_catch, bottom_t=float(sc.T2[sc.bottom])), fh)


if __name__ == "__main__":
    render(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
