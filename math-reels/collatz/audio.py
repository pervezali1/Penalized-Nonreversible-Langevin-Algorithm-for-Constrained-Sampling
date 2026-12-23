"""Sonification for the Collatz reel. Every sound follows the data:
- pitch follows the value on a log scale (x2 = 3 semitones): 6's path and 27's climb play as melodies, so 4, 2, 1
  is a falling three-note figure at the end of every path, and 27's peak (9,232) is the top note, held;
- the tree grows to a rising harp glissando, one string per 10 rings;
- the 9,663 flight is a filtered-noise sweep whose centre follows its value;
- in the release, arrivals at 1 plink: one per arrival up to 3 per step, louder where the true arrival histogram
  is higher (a shower around steps 40 to 100 thinning to single drops); the last 8 each ping with their pulsing ring
  (pitched by their start value) over a tension tone that climbs a semitone each time one of them lands, and 6,171
  lands as a bell with a pluck at the pitch of 1;
- the 2^71 ticker ticks each time the exponent shown changes; the glitch is a bit-crushed stutter;
- the perpetual rain: a plink for each spark that reaches 1, placed circularly;
- a low drone whose filter opens as the tree fills, and stays open through the loop.
    python audio.py <collatz.npz> <out.wav> [events.json]"""

import json
import math
import os
import sys

import numpy as np
import pyloudnorm
from scipy.io import wavfile
from scipy.signal import butter, resample_poly, sosfilt, sosfilt_zi

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import importlib.util  # noqa: E402

import scene as S  # noqa: E402

sys.path.insert(0, os.path.join(ROOT, "pendulum"))
_spec = importlib.util.spec_from_file_location("pend_audio", os.path.join(ROOT, "pendulum", "audio.py"))
A = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(A)

SR = 48000
DUR = S.DUR
NS = int(SR * DUR)
TT = np.arange(NS) / SR
FRAME_T = np.arange(S.N_FRAMES) / S.FPS
F1 = 196.0                                   # the pitch of the value 1 (G3); value v sounds at F1 * v^(1/4)


def db(x):
    return 10 ** (x / 20)


def vpitch(v):
    return F1 * float(v) ** 0.25              # x2 in value = 3 semitones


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


def pan(clip, p):
    L, R = A.pan_lr(p)
    return np.stack([clip * L, clip * R], 1)


def plink(freq, level, tau_=0.06, seconds=0.3):
    n = int(seconds * SR)
    t = np.arange(n) / SR
    out = (np.sin(2 * math.pi * freq * t) + 0.3 * np.sin(2 * math.pi * 2.01 * freq * t)) * np.exp(-t / tau_)
    return out * np.minimum(1, t / 0.001) * level


def glass(freq, level, tau_=0.22, seconds=0.9):
    """A glassy ping: inharmonic partials, fast attack."""
    n = int(seconds * SR)
    t = np.arange(n) / SR
    out = np.zeros(n)
    for mult, a, tk in ((1.0, 1.0, 1.0), (2.76, 0.45, 0.5), (5.40, 0.2, 0.3)):
        out += a * np.sin(2 * math.pi * freq * mult * t) * np.exp(-t / (tau_ * tk))
    return out * np.minimum(1, t / 0.0015) * level / 1.65


def held(freq, level, seconds):
    """A held tone with a slow vibrato (27's peak)."""
    n = int(seconds * SR)
    t = np.arange(n) / SR
    ph = 2 * math.pi * np.cumsum(freq * (1 + 0.004 * np.sin(2 * math.pi * 5.5 * t))) / SR
    env = np.minimum(1, t / 0.01) * np.exp(-t / (seconds * 0.45))
    return (np.sin(ph) + 0.25 * np.sin(2 * ph) + 0.08 * np.sin(3 * ph)) * env * level


def swoosh(rng, seconds, level, lo=500, hi=4000):
    n = int(seconds * SR)
    t = np.arange(n) / SR
    x = sosfilt(butter(2, [lo, hi], "band", fs=SR, output="sos"), rng.standard_normal(n))
    x /= np.std(x) * 3
    return x * np.sin(np.pi * t / seconds) ** 2 * db(level)


def stutter(level):
    """A bit-crushed stutter: a buzzy grain, sample-held and quantised to 3 bits, repeated with gaps (0.1 s)."""
    g = int(0.018 * SR)
    t = np.arange(g) / SR
    grain = np.sign(np.sin(2 * math.pi * 233.1 * t)) * 0.6 + 0.4 * np.sin(2 * math.pi * 1864.7 * t)
    held_ = np.repeat(grain[::14], 14)[:g]
    crushed = np.round(held_ * 3.5) / 3.5
    out = np.zeros(int(0.1 * SR))
    for j, (off, a) in enumerate(((0.0, 1.0), (0.025, 0.8), (0.05, 0.9), (0.075, 0.55))):
        i = int(off * SR)
        out[i:i + g] += crushed * a * (1 if j % 2 == 0 else -1)
    return out * level


def varying_filter(x, fc, kind="low", chunk=256, q=None):
    """Second-order filter whose cutoff (or centre) changes per chunk, run twice round the loop so its state is
    continuous across the seam."""
    zi = None
    out = np.zeros_like(x)
    for _pass in range(2):
        for i in range(0, len(x), chunk):
            c = float(fc[min(i + chunk // 2, len(fc) - 1)])
            if kind == "low":
                sos = butter(2, min(c, SR / 2 - 100), "low", fs=SR, output="sos")
            else:
                lo, hi = c / math.sqrt(1 + 1 / (2 * q)), min(c * math.sqrt(1 + 1 / (2 * q)), SR / 2 - 100)
                sos = butter(2, [lo, hi], "band", fs=SR, output="sos")
            if zi is None:
                zi = sosfilt_zi(sos) * 0
            seg, zi = sosfilt(sos, x[i:i + chunk], zi=zi)
            out[i:i + chunk] = seg
    return out


def crossings(fn, t0, t1, dt=1 / 4800):
    """Times in [t0, t1] where the integer value of fn(t) increases, with the new value."""
    out = []
    prev = fn(t0)
    for t in np.arange(t0, t1 + dt, dt):
        v = fn(t)
        if v > prev:
            out.append((float(t), v))
        prev = v
    return out


def wipe_gain(t):
    """The picture's own fade during the wipe (the end state fades out between 2.4 and 2.9 s)."""
    if t < S.WIPE[0]:
        return 1.0
    if t < S.WIPE[1]:
        return 1 - S.smooth((t - S.WIPE[0]) / (S.WIPE[1] - S.WIPE[0] - 0.05))
    return 1.0


def render(data_path, out_wav, events_json=None):
    sc = S.Scene(data_path)
    m = sc.meta
    rng = np.random.default_rng(1937)
    mix = np.zeros((NS, 2))
    ev = {}

    # 6: one note per value, as the head reaches it
    six = m["six"]
    times6 = [S.RULE[0]] + [t for t, _ in crossings(lambda te: int(S.prog6(te)), S.RULE[0], S.RULE[1] + 0.01)]
    assert len(times6) == len(six)
    for j, (t0, v) in enumerate(zip(times6, six)):
        place(mix, A.pluck(vpitch(v), 0.75 if v > 1 else 0.9, 0.25 * math.sin(j)), t0)
    place(mix, A.chime() * 0.7, times6[-1] + 0.02)
    ev["six"] = [[round(t, 3), v] for t, v in zip(times6, six)]

    # 27: up to 9,232 (the top note, held), then down to 1
    t27 = m["t27"]
    pk, n27 = m["t27_peak_step"], m["t27_steps"]
    times27 = [S.UP27[0]] + [t for t, _ in crossings(lambda te: int(S.prog27(te, pk, n27)), S.UP27[0],
                                                       S.DN27[1] + 0.01)]
    assert len(times27) == n27 + 1
    top = max(vpitch(v) for v in t27)
    assert top == vpitch(m["t27_peak"])
    for j, (t0, v) in enumerate(zip(times27, t27)):
        if j == pk:
            place(mix, pan(held(vpitch(v), db(-19), 0.9), 0.1), t0)
            continue
        c = plink(vpitch(v), db(-24), 0.05, 0.25)
        place(mix, pan(c, 0.5 * math.sin(0.7 * j)), t0)
    place(mix, A.chime(), times27[-1] + 0.02)
    ev["t27_peak_note_hz"] = round(top, 2)

    # the tree grows: a harp glissando, one string per 10 rings (a G minor scale from G2)
    scale = [0, 2, 3, 5, 7, 8, 10]
    strings = crossings(lambda te: S.ring_at(te, m["max_depth"]) // 10, S.GROW[0], S.GROW[1] + 0.01)
    for t0, j in strings:
        semi = 12 * ((j - 1) // 7) + scale[(j - 1) % 7]
        place(mix, A.pluck(98.0 * 2 ** (semi / 12), 0.55, -0.6 + 1.2 * (j / 26)), t0)
    ev["harp_strings"] = len(strings)
    assert len(strings) == m["max_depth"] // 10

    # the highest flight: a noise sweep whose centre follows the value (log scale), 250 Hz at 1
    fl = sc.pflight
    vals_fl = [int(sc.vals[i]) for i in fl]
    i0, i1 = int((S.FLIGHT[0] - 0.1) * SR), int((S.FLIGHT[1] + 0.1) * SR)
    n = i1 - i0
    tt = S.FLIGHT[0] - 0.1 + np.arange(n) / SR
    u = np.clip((tt - S.FLIGHT[0]) / (S.FLIGHT[1] - S.FLIGHT[0]), 0, 1)
    k = np.minimum((len(fl) - 1) * u * u * (3 - 2 * u), len(fl) - 1).astype(int)
    lv = np.log10(np.array(vals_fl, float))[k]
    fc = 250.0 * 14.0 ** (lv / math.log10(m["top"]["peak"]))
    noise = rng.standard_normal(n)
    sw = varying_filter(noise, fc, "band", q=3.0)
    sw = sw / np.std(sw) * np.sin(np.pi * np.arange(n) / n) ** 1.2 * db(-27)
    place(mix, pan(sw, -0.3), tt[0])

    # the release: arrivals at 1, as the true histogram has them
    hist = np.bincount(sc.steps, minlength=m["max_steps"] + 1)
    assert hist.sum() == m["n_max"] and int(hist[m["max_arrivals"]["step"]]) == m["max_arrivals"]["count"]
    penta = [392.0, 466.16, 523.25, 587.33, 698.46, 784.0, 932.33, 1046.5, 1174.66]
    n_plinks = 0
    for kk in range(1, len(hist)):
        c = int(hist[kk])
        if c == 0:
            continue
        ta, tb = S.release_time(kk), S.release_time(kk + 1)
        nk = min(c, 3)
        lev = db(-21) * (c / hist.max()) ** 0.35 / math.sqrt(nk)
        for j in range(nk):
            f0 = penta[int(rng.integers(0, len(penta)))]
            place(mix, pan(plink(f0, lev, 0.05, 0.25), float(rng.uniform(-0.7, 0.7))),
                  ta + (tb - ta) * j / nk)
            n_plinks += 1
    ev["release_plinks"] = n_plinks
    place(mix, A.impact(rng) * 0.22, S.GO)

    # the last 8: a glassy ping per spark at every pulse of its ring, pitched by its start (an octave below 27's
    # scale), until it lands; 6,171 lands as a bell
    t_ring = S.release_time(238)
    pulses = [0.125 + 0.5 * j for j in range(int(t_ring * 2) - 2, int(S.release_time(262) * 2) + 2)]
    pulses = [p for p in pulses if p >= t_ring + 0.1]
    pings = 0
    for nn, st in sc.last8:
        land = S.release_time(st)
        for p in pulses:
            if p < land - 0.05:
                place(mix, pan(glass(vpitch(nn) / 2, db(-25)), 0.4 * math.sin(nn)), p)
                pings += 1
        place(mix, pan(glass(vpitch(nn) / 2, db(-23), 0.35, 1.5), 0.0), land)
    n_last, st_last = sc.last8[-1]
    t_last = S.release_time(st_last)
    place(mix, A.bell_e6() * 1.1, t_last)
    ev["last8_pings"] = pings
    ev["bell_at"] = round(t_last, 3)

    # tension under the hunt: a held tone that climbs a semitone each time one of the last 8 lands (its pitch
    # follows STILL FALLING, from the pitch of 1 up to a fifth above it), pulsing with the rings (2 Hz) and growing;
    # it stops as 6,171 lands, and the bell and a pluck at the pitch of 1 answer it
    lands = np.array([S.release_time(st) for _, st in sc.last8])
    assert abs(lands[-1] - t_last) < 1e-12 and np.all(np.diff(lands) >= 0)
    i_a, i_b = int(round(t_ring * SR)), int(round(t_last * SR))
    tt = np.arange(i_a, i_b) / SR
    landed = (lands[None, :] <= tt[:, None]).sum(1).astype(float)          # 0, 2, 3, ..., 7 of them home
    assert landed[0] == 0 and landed[-1] == len(lands) - 1
    g = int(0.02 * SR)                                                      # a 20 ms glide between the steps
    semi = np.convolve(np.concatenate([np.full(g, landed[0]), landed]), np.ones(g) / g, mode="valid")[:len(tt)]
    ph = 2 * math.pi * np.cumsum(vpitch(1) * 2 ** (semi / 12)) / SR
    tone = sum(np.sin(h * ph) / h ** 1.3 for h in range(1, 7)) + 0.5 * np.sin(1.004 * ph)
    tone = sosfilt(butter(2, 2200, "low", fs=SR, output="sos"), tone)
    pulse = 0.7 + 0.3 * np.cos(2 * math.pi * 2.0 * (tt - 0.125))           # peaks with the rings and the pings
    grow = 0.5 + 0.5 * np.arange(len(tt)) / len(tt)
    env = np.minimum(1, (tt - tt[0]) / 0.25) * np.minimum(1, (tt[-1] - tt) / 0.03)
    place(mix, pan(tone * pulse * grow * env * db(-27), 0.0), tt[0])
    place(mix, A.pluck(vpitch(1), 0.8, 0.0), t_last)
    ev["tension_semitones"] = int(landed[-1])

    # the 2^71 ticker: one tick per exponent shown (frame-locked), a chime at 2^71
    pw = m["pow"]
    prev = None
    ticks = 0
    for f in range(int(S.TICK[0] * S.FPS) - 1, int(S.TICK[1] * S.FPS) + 2):
        kk = S.ticker_k(f / S.FPS, pw)
        if prev is not None and kk != prev:
            place(mix, pan(A.click(rng) * (0.6 + 0.6 * kk / pw), 0.3 * math.sin(kk)), f / S.FPS)
            ticks += 1
            if kk == pw:
                place(mix, A.chime() * 0.8, f / S.FPS)
        prev = kk
    ev["ticker_ticks"] = ticks

    # the glitch
    if S.CATCH2_STORY:
        place(mix, pan(stutter(db(-17)), 0.0), S.GLITCH)

    # the rain: a plink for each spark that reaches 1 (placed circularly; faded with the picture in the wipe)
    arr = sc.rain_t + sc.rain_d / S.RAIN_SPS
    keep = arr < DUR + S.WIPE[1]
    rain_n = 0
    for te in arr[keep]:
        t = te - DUR if te >= DUR else te
        g = wipe_gain(t) * min(1.0, (te - S.RAIN0) / 0.5)
        if g <= 0:
            continue
        f0 = penta[int(rng.integers(3, len(penta)))] * 2
        place(mix, pan(plink(f0, db(-29) * g, 0.045, 0.2), float(rng.uniform(-0.8, 0.8))), t)
        rain_n += 1
    ev["rain_plinks"] = rain_n

    # the moments
    place(mix, swoosh(rng, 0.6, -22), S.WIPE[0] - 0.05)
    place(mix, A.chime(), S.CATCH1)
    place(mix, A.pluck(98.0, 0.7, 0.0), S.CATCH3)
    place(mix, A.chime(reverse=True) * 0.8, 29.45 - 2.0)

    # the drone: G1 and D2, its filter opening as the tree fills
    cut = np.zeros(S.N_FRAMES)
    for f in range(S.N_FRAMES):
        t = f / S.FPS
        te, a = sc.state(t)
        if te >= DUR:
            cut[f] = 1300.0 if t < S.WIPE[0] else 180.0 + (1300.0 - 180.0) * a
        elif te < S.GROW[0]:
            cut[f] = 180.0
        else:
            cut[f] = 180.0 + (1300.0 - 180.0) * S.smooth((te - S.GROW[0]) / (S.GROW[1] - S.GROW[0] + 0.5))
    fc = A.onepole_circ_fast(circ_interp(cut), 0.05)
    drone = np.zeros(NS)
    for fr_hz, lev in ((49.0, -32), (73.42, -36)):
        ph = np.cumsum(integer_cycles(np.full(NS, 2 * math.pi * fr_hz / SR)))
        saw = sum(np.sin(h * ph) / h for h in range(1, 14))
        drone += saw * db(lev)
    drone = varying_filter(drone, fc, "low")
    mix += np.stack([drone, drone], 1)

    out = A.circ_reverb(mix, rt60=1.8, wet=0.2)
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
    print("events", json.dumps(ev))
    wavfile.write(out_wav, SR, out.astype(np.float32))
    if events_json:
        with open(events_json, "w") as fh:
            json.dump(dict(lufs=loud, true_peak=tp, **ev), fh)


if __name__ == "__main__":
    render(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
