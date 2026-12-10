"""Records one episode from the side camera: assets/demo.mp4 and a smaller assets/demo.gif.

    MUJOCO_GL=egl python scripts/record_demo.py --seed 0
"""
from __future__ import annotations

import argparse
import os
import sys

import imageio.v2 as imageio
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pickplace.robot import PickPlace  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="assets")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    pp = PickPlace(a.seed, record=True, record_every=20)  # 0.002 s steps, so 25 frames per sim second
    ep = pp.run()
    print("placed", sum(p.placed for p in ep.picks), "of", len(ep.picks), "frames", len(pp.frames))
    imageio.mimwrite(os.path.join(a.out, "demo.mp4"), pp.frames, fps=50, quality=7, macro_block_size=8)  # 2x speed
    # gif for the README: every 10th frame (5x speed), 256 colours from one shared palette
    small = [Image.fromarray(f).resize((320, 240)) for f in pp.frames[::10]]
    pal = small[len(small) // 2].quantize(colors=128, method=Image.Quantize.MEDIANCUT)
    frames = [im.quantize(palette=pal, dither=Image.Dither.NONE) for im in small]
    frames[0].save(os.path.join(a.out, "demo.gif"), save_all=True, append_images=frames[1:],
                   duration=80, loop=0, optimize=True)


if __name__ == "__main__":
    main()
