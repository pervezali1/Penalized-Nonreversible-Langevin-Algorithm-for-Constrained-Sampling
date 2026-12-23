"""Sonification for the three suns. Each sun has a drone on a C-major triad (sun 5 C3, sun 4 E3, sun 3 G3) whose
loudness follows that sun's speed in the visible universe, so close passes swell; every close pass adds a short
whoosh (louder the closer it is) and the 0.0004 pass a sharp transient. An ejection is a falling tone with a sub hit,
and sun 3's drone fades with its distance. In the nudge, the twin's drones are detuned by an amount that grows with
its separation from the original: a slow beating that turns into a clash after t = 40. The map reveal is a granular
crackle, one grain stream per class (sun 3 high, sun 4 mid, sun 5 low, noise for can't call) whose rate follows the
universes resolving per frame; a Shepard rise runs under the zoom. The end state's replay brings the drones back
across the seam. Circular: every drone runs a whole number of cycles per loop and every event wraps.
    python audio.py <tb.npz> <out.wav> [events.json]"""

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

from scene import (CLOCK1, DUR, END_T0, FPS, N_FRAMES, PULL, REVEAL, START_FX, WIPE, X_NUDGE,  # noqa: E402
                   ZOOM_9, ZOOM_IN, Scene, smooth)

sys.path.insert(0, os.path.join(ROOT, "pendulum"))
_spec = importlib.util.spec_from_file_location("pend_audio", os.path.join(ROOT, "pendulum", "audio.py"))
A = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(A)

SR = 48000
NS = int(SR * DUR)
TT = np.arange(NS) / SR
FRAME_T = np.arange(N_FRAMES) / FPS
DRONE_HZ = (196.00, 164.81, 130.81)               # suns 3, 4, 5: G3, E3, C3
GRAIN_HZ = ((1567.98, 1975.53, 2349.32), (659.26, 783.99, 987.77), (261.63, 329.63, 392.00))
MAX_GRAINS = 14                                   # per frame


def db(x):
    return 10 ** (x / 20)


def circ_interp(v):
    return np.interp(TT, np.append(FRAME_T, DUR), np.append(v, v[0]))


def integer_cycles(inc):
    C = inc.sum() / (2 * math.pi)
    return inc + 2 * math.pi * ((round(C) - C) / DUR) / SR


def place(buf, clip, t0):
    """Add a mono or stereo clip at time t0 (any value: it wraps around the loop)."""
    if buf.ndim == 2 and clip.ndim == 1:
        clip = np.stack([clip, clip], 1)
    i0 = int(round(t0 * SR)) % NS
    n = len(clip)
    while n > 0:
        k = min(n, NS - i0)
        buf[i0:i0 + k] += clip[:k]
        clip = clip[k:]
        n -= k
        i0 = 0


def pan(clip, p):
    a = p * math.pi / 2
    return np.stack([clip * math.cos(a), clip * math.sin(a)], 1)


def plink(freq, level, tau_=0.05, seconds=0.25):
    n = int(seconds * SR)
    t = np.arange(n) / SR
    out = (np.sin(2 * math.pi * freq * t) + 0.25 * np.sin(2 * math.pi * 2.01 * freq * t)) * np.exp(-t / tau_)
    return out * np.minimum(1, t / 0.001) * level


def chirp(f0, f1, seconds, level, tau_=None):
    n = int(seconds * SR)
    t = np.arange(n) / SR
    f = f0 * (f1 / f0) ** (t / seconds)
    out = np.sin(2 * math.pi * np.cumsum(f) / SR) + 0.3 * np.sin(4 * math.pi * np.cumsum(f) / SR)
    env = np.exp(-t / tau_) if tau_ else np.sin(np.pi * t / seconds) ** 1.5
    return out * env * np.minimum(1, t / 0.004) * level


def noise_grain(rng, lo, hi, seconds, level):
    n = int(seconds * SR)
    x = sosfilt(butter(2, [lo, hi], "band", fs=SR, output="sos"), rng.standard_normal(n))
    return x / (np.std(x) * 3 + 1e-12) * np.hanning(n) * level


def swoosh(rng, seconds, level, lo=300, hi=3000):
    n = int(seconds * SR)
    t = np.arange(n) / SR
    x = A.bandpass_sweep(rng.standard_normal(n), lo, hi, seconds, q=2.5)
    x /= np.std(x) * 3 + 1e-12
    return x * np.sin(np.pi * t / seconds) ** 2 * level


def views(sc, f):
    """The universes on screen at frame f, as the scene draws them: (trace, hero time, alpha, ghost)."""
    t = f / FPS
    te, a = sc.state(t)
    out = []
    if te >= END_T0 - 0.2:
        out.append((sc.H, sc.replay_h(te), smooth((te - (END_T0 - 0.15)) / 0.3) * a, False))
    if WIPE[1] <= te < X_NUDGE[1] and te >= CLOCK1[1][0]:
        out.append((sc.H, sc.c1(te), 1 - smooth((te - X_NUDGE[0]) / (X_NUDGE[1] - X_NUDGE[0])), False))
    if X_NUDGE[1] <= te < PULL[1]:
        h = sc.c2(te)
        av = smooth((te - X_NUDGE[1]) / (X_NUDGE[2] - X_NUDGE[1])) * (1 - smooth((te - PULL[0]) / (
            PULL[1] - PULL[0] - 0.2)))
        out += [(sc.H, h, av, False), (sc.N, h, av, True)]
    return out


def render(data_path, out_wav, events_json=None):
    sc = Scene(data_path)
    d = np.load(data_path)
    rng = np.random.default_rng(78)
    mix = np.zeros((NS, 2))
    counts = {}

    # ---- the drones: per-frame loudness from each sun's speed (and sun 3's distance once it is out)
    g_main = np.zeros((3, N_FRAMES))
    g_ghost = np.zeros((3, N_FRAMES))
    cents = np.zeros(N_FRAMES)
    sep_t, sep = d["sep_t"], d["sep"].astype(np.float64)
    for f in range(N_FRAMES):
        for tr, h, al, ghost in views(sc, f):
            if al <= 0 or h <= 0:
                continue
            p, v = sc.pos(tr, h)
            sp = np.hypot(v[:, 0], v[:, 1])
            g = al * sp / (sp + 1.5)
            if not ghost and h > sc.t_esc:
                com = (4 * p[1] + 5 * p[2]) / 9
                g[0] *= min(1.0, 4.0 / float(np.hypot(*(p[0] - com))))
            if ghost:
                g_ghost[:, f] = np.maximum(g_ghost[:, f], g)
                s = float(np.interp(h, sep_t, sep))
                cents[f] = 1.5 + 80 * (1 - math.exp(-s / 0.15))
            else:
                g_main[:, f] = np.maximum(g_main[:, f], g)
    counts["drone_frames"] = int(np.sum(g_main.max(0) > 0.01))
    for k in range(3):
        for gains, det, lev in ((g_main[k], None, -19.0), (g_ghost[k], cents, -22.0)):
            if gains.max() <= 0:
                continue
            env = A.onepole_circ_fast(circ_interp(gains), 0.035)
            fr = DRONE_HZ[k] * (2 ** (circ_interp(det) / 1200) if det is not None else 1.0)
            ph = np.cumsum(integer_cycles(np.full(NS, 2 * math.pi / SR) * fr))
            tone = np.sin(ph) + 0.35 * np.sin(2 * ph) + 0.12 * np.sin(3 * ph) + 0.05 * np.sin(5 * ph)
            sig = tone * env * db(lev)
            pp = (0.62, 0.38, 0.5)[k] if det is None else (0.3, 0.7, 0.5)[k]
            mix += pan(sig, pp)

    # ---- a soft bed (C2 + G2) under everything, and the wipe and the hook's return
    bed = np.zeros(NS)
    for fr_hz, lev in ((65.41, -33), (98.0, -36)):
        bed += np.sin(np.cumsum(integer_cycles(np.full(NS, 2 * math.pi * fr_hz / SR)))) * db(lev)
    bed *= 1 + 0.12 * np.sin(2 * math.pi * TT / DUR * 6)                  # a slow swell, six per loop
    mix += np.stack([bed, bed], 1)
    place(mix, swoosh(rng, 0.6, db(-22)), WIPE[0] - 0.05)
    rev = A.chime(reverse=True)
    place(mix, rev[-int(0.7 * SR):] * 0.7, 29.45 - 0.7)
    place(mix, rev[-int(1.0 * SR):] * 0.45, CLOCK1[1][0] - 1.0)       # a swell into 'let go'

    # ---- close passes: whooshes (louder for closer passes), the 0.0004 pass a sharp transient; the pair's
    # pericentres after the ejection only tick softly
    n_sw = 0
    for tp, pair, dd in sc.close:
        lev = -27 + 7 * min(1.0, max(0.0, math.log10(0.1 / dd) / 2.5))
        events = []
        if tp <= 80:
            events.append((float(sc.c1.inv(tp)), 1.0))                      # the dance and the ejection
        if 30 <= tp <= 64:
            events.append((float(sc.c2.inv(tp)), 0.8))                      # the nudge (the original)
        if tp <= 10 * (DUR + WIPE[1] - END_T0):
            events.append((END_T0 + tp / 10, 0.8))                          # the end state's replay
        for te_p, w in events:
            if tp > sc.t_esc:
                place(mix, pan(plink(1046.5, db(-36) * w, 0.03, 0.15), 0.5), te_p)
                continue
            place(mix, pan(swoosh(rng, 0.32, db(lev) * w, 400, 3800), 0.5 + 0.15 * rng.standard_normal()), te_p - 0.16)
            n_sw += 1
    counts["whooshes"] = n_sw
    best_t = sc.meta["hero"]["closest"]["t"]
    for te_p, w in ((sc.te_near, 1.0), (END_T0 + best_t / 10, 0.6)):
        place(mix, pan(A.click(rng) * 2.0 * w, 0.5), te_p)
        place(mix, pan(plink(2093.0, db(-20) * w, 0.12, 0.6), 0.55), te_p)
        place(mix, pan(noise_grain(rng, 3000, 9000, 0.05, db(-22) * w), 0.45), te_p)

    # ---- ejections: a falling tone and a sub hit (the twin's softer, and a little flat)
    for te_e, w, f0 in ((sc.te_esc1, 1.0, 520.0), (sc.te_esc2, 0.7, 520.0), (sc.te_ghost, 0.75, 490.0)):
        place(mix, pan(chirp(f0, 70.0, 1.4, db(-17) * w, 0.55), 0.55), te_e)
        hit = A.impact(rng)
        place(mix, np.stack([hit, hit], 1) * db(-4) * w, te_e)

    # ---- the nudge appears and the pull back to the map
    place(mix, pan(A.pluck(392.0, 0.35, 0.5)[:, 0] * 1.4, 0.5), X_NUDGE[1])
    place(mix, swoosh(rng, 0.9, db(-23), 200, 1500), PULL[0])

    # ---- the map reveal: one grain stream per class, rate following the universes lit per frame
    prev = sc.lit_counts(REVEAL[0] - 1e-6)
    n_gr = 0
    for f in range(int(REVEAL[0] * FPS), int((REVEAL[1] + 0.1) * FPS) + 1):
        cur = sc.lit_counts(f / FPS)
        new = [c - p for c, p in zip(cur, prev)]
        prev = cur
        tot = sum(new)
        if tot <= 0:
            continue
        ng = min(MAX_GRAINS, max(1, int(round(2 + 3 * math.log10(1 + tot)))))
        share = np.array(new, float) / tot
        alloc = np.floor(share * ng).astype(int)
        for k in np.argsort(-(share * ng - alloc))[:ng - alloc.sum()]:
            alloc[k] += 1
        for k in range(4):
            for _ in range(alloc[k] if new[k] > 0 else 0):
                lev = db(-31) * (0.5 + 0.5 * min(1.0, math.log10(1 + new[k]) / 3.5))
                t0 = f / FPS + rng.random() / FPS
                if k == 3:
                    clip = noise_grain(rng, 2500, 7000, 0.018, lev * 1.3)
                else:
                    clip = plink(GRAIN_HZ[k][rng.integers(3)], lev, 0.025, 0.12)
                place(mix, pan(clip, 0.2 + 0.6 * rng.random()), t0)
                n_gr += 1
    counts["grains"] = n_gr

    # ---- the Shepard rise under the zoom (x3, the pan and x9)
    z0, z1 = ZOOM_IN[0], ZOOM_9[1]
    i0, i1 = int(z0 * SR), int(z1 * SR)
    tz = (np.arange(i1 - i0) / SR)
    rise = tz / (z1 - z0) * 1.2                                         # 1.2 octaves
    sh = np.zeros(len(tz))
    for i in range(8):
        octv = (i + rise) % 8
        fr = 55.0 * 2 ** octv
        amp = np.exp(-0.5 * ((octv - 4.0) / 1.3) ** 2)
        ph = 2 * math.pi * np.cumsum(fr) / SR
        sh += np.sin(ph) * amp
    env = np.minimum(1, tz / 0.5) * np.minimum(1, (z1 - z0 - tz) / 0.6)
    sh *= env * db(-27)
    mix[i0:i1] += np.stack([sh, sh], 1)

    # ---- while the map is on screen: a quiet C-major pad (C4 E4 G4) and a soft hiss for the static
    env = np.clip(np.minimum((TT - 15.2) / 0.8, (27.8 - TT) / 0.6), 0, 1)
    env = env * env * (3 - 2 * env)
    pad = np.zeros(NS)
    for fr_hz, lev in ((261.63, -31), (329.63, -33), (392.0, -34)):
        ph = np.cumsum(integer_cycles(np.full(NS, 2 * math.pi * fr_hz / SR)))
        pad += np.sin(ph + 0.004 * fr_hz * np.sin(2 * math.pi * TT / DUR * 15)) * db(lev)
    hiss = A.circ_filter(butter(2, [3000, 9000], "band", fs=SR, output="sos"), rng.standard_normal(NS))
    hiss = hiss / np.std(hiss) * db(-40)
    mix += np.stack([(pad + hiss) * env, (pad + 0.8 * hiss) * env], 1)

    # ---- our start: soft pings with the marker's pulse, and a pluck as the '+0.0001' label lands
    for k in range(3):
        place(mix, pan(plink(1318.5, db(-31), 0.15, 0.6), 0.55), START_FX[0] + 0.8 * k)
    place(mix, pan(A.pluck(440.0, 0.4, 0.5)[:, 0] * 1.4, 0.6), START_FX[0] + 0.45)

    out = A.circ_reverb(mix, rt60=1.8, wet=0.16)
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
          f"(99.9th pct sample step {step:.4f}); {counts}")
    assert len(out) == NS == 1_440_000
    wavfile.write(out_wav, SR, out.astype(np.float32))
    if events_json:
        with open(events_json, "w") as fh:
            json.dump(dict(lufs=loud, true_peak=tp, **counts), fh)


if __name__ == "__main__":
    render(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
