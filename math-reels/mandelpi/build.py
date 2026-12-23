"""One-shot build for the pi-in-the-Mandelbrot reel: the counts and pictures -> audio -> video -> cover + QA stills.
    python build.py <workdir> [--force] [--audio]
--force reruns the sim (about 3 minutes, plus the 240-bit checks if they are missing: about 50 minutes on 2 cores);
--audio remakes only the sound."""

import json
import os
import subprocess
import sys
import time

import cv2
import numpy as np
from scipy.io import wavfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from reelkit import render_video, save_png  # noqa: E402

QA_TIMES = [0.0, 1.0, 2.0, 2.6, 3.0, 3.6, 4.6, 4.75, 5.45, 5.9, 6.45, 6.75, 7.65, 8.5, 9.6, 10.3, 11.4, 12.5,
            13.3, 13.6, 14.0, 14.6, 14.95, 16.0, 17.4, 18.3, 19.7, 21.0, 21.9, 22.6, 23.4, 24.3, 24.8, 26.0, 27.2,
            28.0, 28.7, 29.0, 29.4, 29.98]
COVER_FRAME = 60                                   # 1.0 s: the hook over the end state
AAC_FRAME = 1024
WORKERS = 3                                        # the machine's cores are shared


def run(cmd, **kw):
    return subprocess.run(cmd, check=True, **kw)


def mux_loop_audio(video, wav, out, work):
    """Mux the circular sound so that the loop point is clean in the AAC stream as well. The encoder adds 1,024 samples
    of priming and pads its last frame, and ffmpeg decodes that padding (silence, then a jump back to the loop's
    start). So the loop is encoded with a circular pre-roll of P samples (P makes pre-roll + loop + priming a whole
    number of frames) and one frame of circular post-roll; the track is shifted P samples early so that the edit list
    skips the pre-roll, and the post-roll's packet is dropped. The decoded track is then exactly the loop."""
    sr, x = wavfile.read(wav)
    n = len(x)
    assert n == 1_440_000, n                        # 30 s at 48 kHz
    p = (-n) % AAC_FRAME + 3 * AAC_FRAME            # 3,840 samples (80 ms) for 1,440,000
    assert (n + p + AAC_FRAME) % AAC_FRAME == 0 and (p * 1_000_000) % sr == 0      # whole frames; an exact offset
    pre = f"{work}/audio_prepost.wav"
    m4a = f"{work}/audio_prepost.m4a"
    wavfile.write(pre, sr, np.concatenate([x[-p:], x, x[:AAC_FRAME]]).astype(np.float32))
    run(["ffmpeg", "-v", "error", "-y", "-i", pre, "-c:a", "aac", "-b:a", "256k", "-ar", str(sr), m4a])
    pk = int(run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-count_packets", "-show_entries",
                  "stream=nb_read_packets", "-of", "csv=p=0", m4a], capture_output=True, text=True).stdout.strip())
    assert pk == (n + p + 2 * AAC_FRAME) // AAC_FRAME, pk
    run(["ffmpeg", "-v", "error", "-y", "-i", video, "-itsoffset", f"-{p * 1_000_000 // sr}us", "-i", m4a,
         "-map", "0:v", "-map", "1:a", "-c", "copy", "-frames:a", str(pk - 1), "-movflags", "+faststart", out])
    dec = run(["ffmpeg", "-v", "error", "-i", out, "-map", "0:a", "-f", "f32le", "-ac", "2", "-"],
              capture_output=True).stdout
    d = np.frombuffer(dec, np.float32).reshape(-1, 2)
    assert len(d) == n, (len(d), n)                 # exactly the loop: no padding after it
    err = float(np.sqrt(np.mean((d - x) ** 2)))
    assert err < 0.005, err                         # and aligned with it (a one-sample slip would show here)
    probe = run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,duration,nb_frames", "-of", "compact",
                 out], capture_output=True, text=True).stdout.split()
    return err, len(d), np.abs(d[0] - d[-1]), np.abs(x[0] - x[-1]), probe


def main():
    work = os.path.abspath(sys.argv[1])
    force = "--force" in sys.argv
    os.makedirs(work, exist_ok=True)
    data, wav_p = f"{work}/mandel.npz", f"{work}/audio.wav"
    mp4_v, mp4 = f"{work}/mandelpi_video.mp4", f"{work}/mandelpi_reel.mp4"
    if force or not os.path.exists(data):
        run([sys.executable, f"{HERE}/mandelsim.py", work])
    if force or "--audio" in sys.argv or not os.path.exists(wav_p):
        run([sys.executable, f"{HERE}/audio.py", data, wav_p, f"{work}/events.json"])
    from scene import FPS, N_FRAMES, Scene
    scene = Scene(data)
    m = scene.meta
    print("neck", [r["n"] for r in m["neck"]], "dent", [r["n"] for r in m["dent"]], flush=True)
    t0 = time.time()
    render_video(scene.frame, N_FRAMES, mp4_v, fps=FPS, crf=16, preset="slow", workers=WORKERS)
    print(f"video in {time.time() - t0:.0f}s -> {mp4_v}", flush=True)
    err, n_dec, wrap, wrap_src, probe = mux_loop_audio(mp4_v, wav_p, mp4, work)
    print(f"audio muxed: decoded track is exactly the loop ({n_dec:,} samples), rms error {err:.5f}, wrap step "
          f"{wrap.round(4)} (source {wrap_src.round(4)}) -> {mp4}", flush=True)
    print(" ".join(probe), flush=True)
    qa = f"{work}/qa_build"
    os.makedirs(qa, exist_ok=True)
    frames = [min(N_FRAMES - 1, int(round(t * FPS))) for t in QA_TIMES]
    for f in frames:
        save_png(scene.frame(f), f"{qa}/f{f:04d}.png")
    save_png(scene.frame(COVER_FRAME), f"{work}/cover.png")
    a, b, c = (scene.frame(i).astype(np.float32) for i in (N_FRAMES - 1, 0, 1))
    seam, step = np.abs(b - a).mean(), np.abs(c - b).mean()
    print(f"seam diff {seam:.3f} vs ordinary step {step:.3f}", flush=True)
    ims = [cv2.resize(cv2.imread(f"{qa}/f{f:04d}.png"), (360, 640), interpolation=cv2.INTER_AREA) for f in frames]
    for im, f in zip(ims, frames):
        cv2.putText(im, f"{f / FPS:.2f}s", (8, 630), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (120, 136, 181), 1, cv2.LINE_AA)
    while len(ims) % 7:
        ims.append(np.zeros_like(ims[0]))
    rows = [np.hstack(ims[i:i + 7]) for i in range(0, len(ims), 7)]
    cv2.imwrite(f"{work}/contact_sheet.png", np.vstack(rows))
    with open(f"{work}/build_info.json", "w") as fh:
        json.dump(dict(seam=float(seam), step=float(step), frames=N_FRAMES, fps=FPS, qa_frames=frames,
                       audio_rms_err=err, audio_samples=n_dec, audio_wrap=wrap.tolist(),
                       audio_wrap_source=wrap_src.tolist()), fh, indent=1)


if __name__ == "__main__":
    main()
