"""One-shot build for the Collatz reel: the tree and its numbers -> audio -> video -> cover + QA stills.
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

QA_FRAMES = [0, 60, 150, 220, 330, 420, 520, 620, 700, 774, 880, 950, 1020, 1068, 1150, 1250, 1300, 1410, 1530,
             1650, 1799]
COVER_FRAME = 60


def main():
    work = os.path.abspath(sys.argv[1])
    force = "--force" in sys.argv
    os.makedirs(work, exist_ok=True)
    data, wav_p, mp4 = f"{work}/collatz.npz", f"{work}/audio.wav", f"{work}/collatz_reel.mp4"
    if force or not os.path.exists(data):
        subprocess.run([sys.executable, f"{HERE}/collatzsim.py", data], check=True)
    if force or not os.path.exists(wav_p):
        subprocess.run([sys.executable, f"{HERE}/audio.py", data, wav_p, f"{work}/events.json"], check=True)
    from scene import N_FRAMES, Scene
    scene = Scene(data)
    m = scene.meta
    print("numbers", m["n_max"], "total steps", m["total_steps"], "tree", m["nodes"], "27:", m["t27_steps"],
          m["t27_peak"], "top", m["top"]["start"], m["top"]["peak"], "last home", m["last8"][-1],
          "via 5", m["traffic"]["5"], "2^71", m["pow71"])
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
