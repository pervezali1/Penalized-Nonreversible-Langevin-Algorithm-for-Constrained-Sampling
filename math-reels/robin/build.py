"""One-shot build for the Robin's-criterion reel: the scores and champions -> audio -> video -> cover + QA stills.
    python build.py <workdir> [--force]"""

import json
import os
import subprocess
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from reelkit import render_video, save_png  # noqa: E402

QA_FRAMES = [0, 150, 170, 240, 330, 440, 520, 600, 700, 800, 900, 1000, 1060, 1110, 1200, 1300, 1420, 1520, 1620, 1720, 1799]
COVER_FRAME = 70


def main():
    work = os.path.abspath(sys.argv[1])
    force = "--force" in sys.argv
    os.makedirs(work, exist_ok=True)
    data, wav_p, mp4 = f"{work}/robin.npz", f"{work}/audio.wav", f"{work}/robin_reel.mp4"
    if force or not os.path.exists(data):
        subprocess.run([sys.executable, f"{HERE}/robsim.py", data], check=True)
    if force or not os.path.exists(wav_p):
        subprocess.run([sys.executable, f"{HERE}/audio.py", data, wav_p, f"{work}/events.json"], check=True)
    from scene import N_FRAMES, Scene
    scene = Scene(data)
    m = scene.meta
    print("crossers", m["crossers_count"], "last", m["last_crosser"], "closest after", m["best_after_5040"],
          "champion gap at a million digits", m["marks"]["1000000"]["gap"])
    t0 = time.time()
    render_video(scene.frame, N_FRAMES, mp4, fps=60, crf=16, preset="slow", audio_path=wav_p)
    print(f"video in {time.time() - t0:.0f}s -> {mp4}")
    qa = f"{work}/qa"
    os.makedirs(qa, exist_ok=True)
    for f in QA_FRAMES:
        save_png(scene.frame(f), f"{qa}/f{f:04d}.png")
    save_png(scene.frame(COVER_FRAME), f"{work}/cover.png")
    a, b, c = (scene.frame(i).astype(np.float32) for i in (N_FRAMES - 1, 0, 1))
    seam, step = np.abs(b - a).mean(), np.abs(c - b).mean()
    print(f"seam diff {seam:.3f} vs ordinary step {step:.3f}")
    ims = [cv2.resize(cv2.imread(f"{qa}/f{f:04d}.png"), (360, 640)) for f in QA_FRAMES]
    while len(ims) % 7:
        ims.append(np.zeros_like(ims[0]))
    rows = [np.hstack(ims[i:i + 7]) for i in range(0, len(ims), 7)]
    cv2.imwrite(f"{work}/contact_sheet.png", np.vstack(rows))
    with open(f"{work}/build_info.json", "w") as fh:
        json.dump(dict(seam=float(seam), step=float(step)), fh, indent=1)


if __name__ == "__main__":
    main()
