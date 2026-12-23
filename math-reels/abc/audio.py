"""Sonification for the abc sky. Every star plinks as the count reaches it, on a pentatonic scale whose pitch rises
with its tilt (tilt 1.0 -> C5, 1.63 -> C7); crowded frames keep at most 12 plinks and turn the rest into a soft
granular shimmer. The worked examples click as their repeated primes merge, thud for 78 > 13 and chime for the hit.
The sums below 100 patter down as they land. The record rings a bell and holds a high A to the end; the challenger
rings the same bell 40 cents flat, cut short. The beam is a sine that glides with its tilt (1.0 -> 220 Hz,
1.63 -> 440 Hz); every star it covers answers with a short falling blip, and the challenger with a long one. The news
beats add a low drone that flows into the hook. Circular.
    python audio.py <abc.npz> <out.wav> [events.json]"""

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

from scene import (BEAM_ON, BEAM_T1, CARD_CHIP_DT, CARD_CHIPS, CARD_RAD, CARD_RATIO, CARD_TILT, DUR,  # noqa: E402
                   CAM_F, EX_CHIPS, EX_CMP, EX_DROP, EX_K, EX_MERGE, EX_RAD, FPS, HITB, HOOK_BACK, LAND_HIT,
                   N_FRAMES, NEWS_CUE, PARK, RAIN, REC_IN, RULE, SEARCH, WIPE, Scene, appear_times, beam_tilt,
                   cool_times, glint_pos, mote_times, smooth)

sys.path.insert(0, os.path.join(ROOT, "pendulum"))
_spec = importlib.util.spec_from_file_location("pend_audio", os.path.join(ROOT, "pendulum", "audio.py"))
A = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(A)

SR = 48000
NS = int(SR * DUR)
TT = np.arange(NS) / SR
FRAME_T = np.arange(N_FRAMES) / FPS
PENTA = [523.25, 587.33, 659.26, 783.99, 880.00, 1046.50, 1174.66, 1318.51, 1567.98, 1760.00, 2093.00]
MAX_PLINKS = 12                                    # per frame; the rest of a crowded frame becomes shimmer


def db(x):
    return 10 ** (x / 20)


def circ_interp(v):
    return np.interp(TT, np.append(FRAME_T, DUR), np.append(v, v[0]))


def integer_cycles(inc):
    C = inc.sum() / (2 * math.pi)
    return inc + 2 * math.pi * ((round(C) - C) / DUR) / SR


def place(buf, clip, t0):
    """Add a mono or stereo clip at time t0 (seconds, any value: it wraps around the loop)."""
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
    """p in [0, 1]: 0 left, 1 right (equal power)."""
    a = p * math.pi / 2
    return np.stack([clip * math.cos(a), clip * math.sin(a)], 1)


def plink(freq, level, tau_=0.08, seconds=0.35):
    n = int(seconds * SR)
    t = np.arange(n) / SR
    out = (np.sin(2 * math.pi * freq * t) + 0.3 * np.sin(2 * math.pi * 2.01 * freq * t)) * np.exp(-t / tau_)
    return out * np.minimum(1, t / 0.001) * level


def chirp(f0, f1, seconds, level, tau_=None, detune=0.0):
    n = int(seconds * SR)
    t = np.arange(n) / SR
    f = f0 * (f1 / f0) ** (t / seconds)
    ph = 2 * math.pi * np.cumsum(f) / SR
    out = np.sin(ph)
    if detune:
        out = 0.5 * (out + np.sin(ph * (1 + detune)))
    env = np.exp(-t / tau_) if tau_ else np.sin(np.pi * t / seconds) ** 1.5
    return out * env * np.minimum(1, t / 0.002) * level


def grain(rng, lo, hi, seconds, level):
    n = int(seconds * SR)
    x = sosfilt(butter(2, [lo, hi], "band", fs=SR, output="sos"), rng.standard_normal(n))
    return x / (np.std(x) * 3 + 1e-12) * np.hanning(n) * level


def swoosh(rng, seconds, level, lo=500, hi=4000):
    n = int(seconds * SR)
    t = np.arange(n) / SR
    x = sosfilt(butter(2, [lo, hi], "band", fs=SR, output="sos"), rng.standard_normal(n))
    x /= np.std(x) * 3
    return x * np.sin(np.pi * t / seconds) ** 2 * db(level)


def bell_detuned(cents, cut=None):
    """bell_e6 resampled by a number of cents (negative is flat), optionally faded out after `cut` seconds."""
    b = A.bell_e6()
    r = 2 ** (cents / 1200)
    x = np.arange(0, len(b) - 1, r)
    out = np.interp(x, np.arange(len(b)), b)
    if cut:
        n = int(cut * SR)
        env = np.ones(len(out))
        env[n:] = 0
        env[n:n + int(0.08 * SR)] = np.linspace(1, 0, min(int(0.08 * SR), len(out) - n))
        out = out * env
    return out


def event_rate(frames):
    """Events per second around each frame (an 11-frame moving count), indexed by frame."""
    n = np.bincount(frames, minlength=N_FRAMES + 64)[:N_FRAMES + 64].astype(np.float64)
    return np.convolve(n, np.ones(11) / 11, mode="same") * FPS


def tilt_note(q):
    return PENTA[int(np.clip(round((q - 1) / 0.63 * 10), 0, 10))]


def render(data_path, out_wav, events_json=None):
    d = np.load(data_path)
    C, Q = d["C"], d["Q"]
    with open(data_path.replace(".npz", ".json")) as fh:
        meta = json.load(fh)
    rec, ch = meta["rec_index"], meta["ch_index"]
    rng = np.random.default_rng(75)
    mix = np.zeros((NS, 2))
    counts = {}

    # ---- the stars: one plink each as the count reaches it, at most 12 per frame, the rest a shimmer
    t_app = appear_times(C)
    t_app[0] = LAND_HIT
    fr = np.floor(t_app * FPS + 1e-9).astype(np.int64)
    rate = event_rate(fr)                                  # stars per second around each frame
    cache = {}
    n_pl = n_sh = 0
    for f in np.unique(fr):
        idx = np.flatnonzero(fr == f)
        idx = idx[idx != rec]
        if len(idx) == 0:
            continue
        top = idx[np.argsort(-Q[idx])][:MAX_PLINKS]
        lev = db(-19) / math.sqrt(max(1.0, min(rate[f], MAX_PLINKS * FPS) / 8.0))   # gain falls as the rate rises
        for k, i in enumerate(top):
            fq = tilt_note(Q[i])
            if fq not in cache:
                cache[fq] = plink(fq, 1.0, 0.09, 0.4)
            t0 = f / FPS + k * (1 / FPS) / max(1, len(top))      # spread across the frame
            place(mix, pan(cache[fq] * lev, 0.5 + 0.35 * math.sin(1.7 * i)), t0)
            n_pl += 1
        if len(idx) > MAX_PLINKS:
            place(mix, pan(grain(rng, 3500, 9000, 0.05, db(-41) * min(2.5, math.sqrt(len(idx) / MAX_PLINKS))),
                           rng.uniform(0.25, 0.75)), f / FPS)
            n_sh += 1
    counts.update(star_plinks=n_pl, shimmer_grains=n_sh)

    # ---- the record: a bell and an impact, then a held high A to the end of the loop
    t_rec, t_ch = float(t_app[rec]), float(t_app[ch])
    place(mix, A.bell_e6() * 1.2, t_rec)
    place(mix, A.impact(rng) * 0.22, t_rec)
    # ---- the challenger: the same bell 40 cents flat, cut short
    place(mix, pan(bell_detuned(-40, cut=0.35) * 0.9, 0.7), t_ch)

    # ---- the worked examples
    for key, t0 in (("4+9", RULE[0]), ("1+8", HITB[0])):
        k = EX_K[key]
        ex = meta["examples"][key]
        place(mix, A.pluck(196.0, 0.8, 0.0), t0 + 0.05 * k)                        # the sum appears
        n_chips = sum(e for f_ in ("fa", "fb", "fc") for _, e in ex[f_])
        for j in range(n_chips):                                                   # each prime chip
            place(mix, pan(A.click(rng) * 1.4, 0.3 + 0.4 * j / max(1, n_chips - 1)), t0 + (EX_CHIPS + 0.07 * j) * k)
            place(mix, plink(PENTA[j % 5] / 2, db(-27), 0.06, 0.3), t0 + (EX_CHIPS + 0.07 * j) * k)
        merged = [p for f_ in ("fa", "fb", "fc") for p, e in ex[f_] if e > 1]
        assert len(merged) == 2                                                    # two soft clicks: 2s and 3s
        for j, _ in enumerate(merged):
            place(mix, pan(A.click(rng) * 2.0, 0.35 + 0.3 * j), t0 + (EX_MERGE[0] + 0.85 * EX_MERGE[1]) * k + 0.06 * j)
        place(mix, plink(659.26, db(-19), 0.12, 0.6), t0 + EX_RAD * k)             # '= 78' / '= 6'
        if ex["hit"]:
            place(mix, A.chime() * 1.6, t0 + EX_CMP * k)                           # 'HIT'
            place(mix, chirp(300, 900, 0.35, db(-22), tau_=0.2), t0 + EX_DROP[0] * k)   # rises to its place
        else:
            place(mix, A.pluck(98.0, 1.0, 0.0), t0 + EX_CMP * k)                   # 78 > 13: a dull thud
            place(mix, chirp(600, 200, 0.4, db(-22), tau_=0.25), t0 + EX_DROP[0] * k)   # sinks below the line

    # ---- the sums below 100 patter down as they land
    land = mote_times(d["small"]) + 0.45
    lf = np.floor(land * FPS).astype(np.int64)
    for f in np.unique(lf[land > RAIN[0]]):
        n = int(np.sum(lf == f))
        place(mix, pan(grain(rng, 1500, 4500, 0.025, db(-31) * min(3.0, math.sqrt(n))), rng.uniform(0.2, 0.8)),
              f / FPS)
    place(mix, plink(659.26, db(-24), 0.15, 0.6), RAIN[1] + 0.2)                   # the five question marks
    place(mix, plink(880.00, db(-24), 0.15, 0.6), RAIN[1] + 0.32)

    # ---- the search: a rising sweep while the count runs to 10^8
    n = int((SEARCH[1] - SEARCH[0]) * SR)
    t = np.arange(n) / SR
    sweep = A.bandpass_sweep(rng.standard_normal(n), 300, 6000, t[-1], q=3.0)
    place(mix, sweep / np.std(sweep) * np.sin(np.pi * t / t[-1]) ** 1.5 * db(-33), SEARCH[0])

    # ---- the record card: its primes click in, then three soft notes ('= 15,042', '428 times', 'tilt 1.63')
    t1 = REC_IN[1]
    for j in range(4):
        place(mix, pan(A.click(rng), 0.3 + 0.13 * j), t1 + CARD_CHIPS + CARD_CHIP_DT * j)
    for dt, fq in ((CARD_RAD, 783.99), (CARD_RATIO, 1046.5), (CARD_TILT, 1318.51)):
        place(mix, plink(fq, db(-24), 0.15, 0.7), t1 + dt)

    # ---- the beam covers the stars: a falling blip each (at most 6 per frame), the challenger a long one
    t_cool = cool_times(Q)
    cov = np.flatnonzero(t_cool < 1e8)
    cf = np.floor(t_cool[cov] * FPS).astype(np.int64)
    rate_c = event_rate(cf)
    n_bl = 0
    for f in np.unique(cf):
        idx = cov[cf == f]
        idx = idx[idx != ch]
        if len(idx) == 0:
            continue
        top = idx[np.argsort(-Q[idx])][:6]
        lev = db(-22) / math.sqrt(max(1.0, min(rate_c[f], 6 * FPS) / 10.0))
        for k, i in enumerate(top):
            f0 = tilt_note(Q[i]) * 0.75
            place(mix, pan(chirp(f0, f0 * 0.6, 0.08, lev, tau_=0.03), 0.5 + 0.3 * math.sin(2.3 * i)),
                  f / FPS + k / FPS / len(top))
            n_bl += 1
        if len(idx) > 6:
            place(mix, pan(grain(rng, 2000, 6000, 0.04, db(-42) * min(2.5, math.sqrt(len(idx) / 6))), 0.5), f / FPS)
    place(mix, pan(chirp(1046.5, 392.0, 0.55, db(-21), detune=0.015), 0.65), float(t_cool[ch]))
    counts.update(beam_blips=n_bl)

    # ---- continuous voices, gated per frame (the end state runs on through the hook and fades with the wipe)
    sc_state = Scene.state
    g_rec, g_beam, f_beam, g_news = (np.zeros(N_FRAMES) for _ in range(4))
    for f in range(N_FRAMES):
        te, a = sc_state(None, f / FPS)
        if te >= t_rec:
            g_rec[f] = smooth((te - t_rec) / 0.6) * a
        if te >= BEAM_ON:
            g_beam[f] = smooth((te - BEAM_ON) / 0.3) * (1 - smooth((te - BEAM_T1) / 0.9)) * a
        f_beam[f] = 220.0 * 2 ** ((beam_tilt(te) - 1) / 0.63)
        if te >= NEWS_CUE[0] - 0.05:
            g_news[f] = smooth((te - NEWS_CUE[0] + 0.05) / 1.2) * a
    gr = A.onepole_circ_fast(circ_interp(g_rec), 0.05)
    gb = A.onepole_circ_fast(circ_interp(g_beam), 0.03)
    gn = A.onepole_circ_fast(circ_interp(g_news), 0.1)
    fb = A.onepole_circ_fast(circ_interp(f_beam), 0.02)
    ph_a6 = np.cumsum(integer_cycles(np.full(NS, 2 * math.pi * 1760.0 / SR)))
    held = (np.sin(ph_a6) + 0.15 * np.sin(2 * ph_a6)) * (1 + 0.15 * np.sin(2 * math.pi * TT / 1.2)) * gr * db(-37)
    ph_b = np.cumsum(integer_cycles(2 * math.pi * fb / SR))
    beam = (np.sin(ph_b) + 0.25 * np.sin(2 * ph_b) + 0.1 * np.sin(3 * ph_b)) * gb * db(-27)
    mix += np.stack([held * 0.6 + beam * 0.75, held * 0.8 + beam * 0.65], 1)
    drone = np.zeros(NS)
    for fr_hz, lev in ((55.0, -26), (82.41, -30), (110.0, -34)):
        drone += np.sin(np.cumsum(integer_cycles(np.full(NS, 2 * math.pi * fr_hz / SR)))) * db(lev)
    noise = A.circ_filter(butter(2, 320, "low", fs=SR, output="sos"), rng.standard_normal(NS))
    drone += noise / np.std(noise) * db(-36)
    mix += np.stack([drone * gn, drone * gn], 1)
    base = np.zeros(NS)                                                             # a soft bed under everything
    for fr_hz, lev in ((110.0, -35), (164.81, -38)):
        base += np.sin(np.cumsum(integer_cycles(np.full(NS, 2 * math.pi * fr_hz / SR)))) * db(lev)
    mix += np.stack([base, base], 1)

    # ---- the moments
    place(mix, swoosh(rng, 0.6, -22), WIPE[0] - 0.05)
    place(mix, A.pluck(110.0, 0.35, 0.0), NEWS_CUE[0])                              # the news
    place(mix, A.pluck(130.81, 0.25, 0.0), NEWS_CUE[0] + 0.12)
    rev = A.chime(reverse=True)
    place(mix, rev[-int(0.7 * SR):] * 0.8, HOOK_BACK - 0.7)                         # the hook returns
    place(mix, A.pluck(146.83, 0.3, 0.0), BEAM_ON)                                 # the beam appears
    place(mix, A.pluck(98.0, 0.5, 0.0), float(BEAM_T1))                            # it parks at 1.627
    assert abs(beam_tilt(BEAM_T1 + 1.0) - PARK) < 1e-12
    # each glint up the parked beam touches the record, which answers softly with its own note (tilt 1.63 -> C7)
    s_rec = meta["record"]["x"] / min(CAM_F[1], CAM_F[3] / (PARK - 1))           # the record's place along the beam
    n_gl = 0
    gp = glint_pos(sc_state(None, (N_FRAMES - 1) / FPS)[0])
    prev = gp[0] if gp else None
    for f in range(N_FRAMES):
        te, a = sc_state(None, f / FPS)
        gp = glint_pos(te)
        s = gp[0] if gp else None
        if prev is not None and s is not None and prev < s_rec <= s and a > 0:
            place(mix, pan(plink(tilt_note(meta["max_q"]), db(-33) * a, 0.12, 0.5), 0.55), f / FPS)
            n_gl += 1
        prev = s
    counts.update(glint_notes=n_gl)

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
          f"(99.9th pct sample step {step:.4f}); {counts}")
    wavfile.write(out_wav, SR, out.astype(np.float32))
    if events_json:
        with open(events_json, "w") as fh:
            json.dump(dict(lufs=loud, true_peak=tp, **counts), fh)


if __name__ == "__main__":
    render(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
