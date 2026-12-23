"""One-shot build for the forest-fire (percolation) reel: the forests -> audio -> video -> cover + QA stills.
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

QA_FRAMES = [0, 72, 150, 168, 252, 300, 336, 420, 522, 594, 678, 717, 756, 891, 960, 1017, 1056, 1134, 1170, 1218,
             1305, 1374, 1413, 1476, 1530, 1626, 1680, 1716, 1749, 1776, 1799]
COVER_FRAME = 72                                    # 1.2 s: the hook over the finished fire, lens on the tree


def main():
    work = os.path.abspath(sys.argv[1])
    force = "--force" in sys.argv
    os.makedirs(work, exist_ok=True)
    data, wav_p, mp4 = f"{work}/forest.npz", f"{work}/forest.wav", f"{work}/forest_reel.mp4"
    if force or not os.path.exists(data):
        subprocess.run([sys.executable, f"{HERE}/forestsim.py", data], check=True)
    if force or not os.path.exists(wav_p):
        subprocess.run([sys.executable, f"{HERE}/audio.py", data, wav_p, f"{work}/audio_events.json"], check=True)
    from scene import N_FRAMES, Scene
    scene = Scene(data)
    m = scene.meta
    print("tipping tree", m["nstar"], "fire 1 burned", m["fire1"]["burned"], "fire 2 burned", m["fire2"]["burned"],
          "bottom at step", m["fire2"]["bottom_step"], "58%:", m["mosaic"]["counts_at"]["58.00"],
          "60%:", m["mosaic"]["counts_at"]["60.00"], "median", m["mosaic"]["median"])
    t0 = time.time()
    render_video(scene.frame, N_FRAMES, mp4, fps=60, workers=3, crf=16, preset="slow", audio_path=wav_p)
    print(f"video in {time.time() - t0:.0f}s -> {mp4}")
    qa = f"{work}/qa"
    os.makedirs(qa, exist_ok=True)
    for f in QA_FRAMES:
        save_png(scene.frame(f), f"{qa}/f{f:04d}.png")
    save_png(scene.frame(COVER_FRAME), f"{work}/cover.png")
    a, b, c = (scene.frame(i).astype(np.float32) for i in (N_FRAMES - 1, 0, 1))
    seam, step = np.abs(b - a).mean(), np.abs(c - b).mean()
    print(f"seam diff {seam:.3f} vs ordinary step {step:.3f}")
    ims = [cv2.resize(cv2.imread(f"{qa}/f{f:04d}.png"), (360, 640), interpolation=cv2.INTER_AREA) for f in QA_FRAMES]
    while len(ims) % 7:
        ims.append(np.zeros_like(ims[0]))
    rows = [np.hstack(ims[i:i + 7]) for i in range(0, len(ims), 7)]
    cv2.imwrite(f"{work}/contact_sheet.png", np.vstack(rows))
    with open(f"{work}/build_info.json", "w") as fh:
        json.dump(dict(seam=float(seam), step=float(step)), fh, indent=1)


if __name__ == "__main__":
    main()
