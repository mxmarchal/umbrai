"""Render a procedural 60-triangle table with the 512 -> 256 CPU and Metal kernels.

Run directly from the repository root with zero external downloads or Blender:

    python3 renderer/example.py
    python3 renderer/example.py --metal   # macOS Apple Silicon parity check
"""

from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent


def box(x, y, bottom, top, width, depth):
    vertices = [
        (x + i * width / 2, y + j * depth / 2, z)
        for z in (bottom, top)
        for i, j in [(-1, -1), (1, -1), (1, 1), (-1, 1)]
    ]
    for a, b, c, d in [
        (0, 3, 2, 1),
        (4, 5, 6, 7),
        (0, 1, 5, 4),
        (1, 2, 6, 5),
        (2, 3, 7, 6),
        (3, 0, 4, 7),
    ]:
        for idx in (a, b, c, a, c, d):
            yield vertices[idx]


def write_scene(path: Path, light_x: float) -> None:
    vertices = list(box(0, 0, 0.82, 0.92, 1.4, 0.84))
    for x in (-0.58, 0.58):
        for y in (-0.31, 0.31):
            vertices.extend(box(x, y, 0, 0.82, 0.1, 0.1))
    # Area lamp facing down; local +Z points away from the ground plane.
    lamp = np.eye(4, dtype=np.float32)
    lamp[:3, 3] = (light_x, -3.4, 4.0)
    with path.open("wb") as f:
        lamp.tofile(f)
        np.array([0.8], dtype=np.float32).tofile(f)
        np.array(vertices, dtype=np.float32).tofile(f)


def check(raw: bytes) -> np.ndarray:
    matte = np.frombuffer(raw, dtype=np.float32).reshape(256, 256)
    if not (0 <= matte.min() < 0.01 and 0.95 < matte.max() <= 1.00001):
        raise ValueError("Invalid or empty shadow map")
    return matte


def render(work: Path, metal: bool):
    scenes = [work / "left.geo", work / "right.geo"]
    for scene, x in zip(scenes, (-2.6, 2.6)):
        write_scene(scene, x)

    subprocess.run(
        ["c++", "-std=c++17", "-O3", "-ffast-math", HERE / "cpu/cpu.cpp", "-o", work / "cpu"],
        check=True,
    )
    shadows = []
    for scene in scenes:
        result = subprocess.run(
            [work / "cpu", scene, "512", "8"], check=True, stdout=subprocess.PIPE
        )
        shadows.append(check(result.stdout))

    error = float(np.abs(shadows[0] - shadows[1][:, ::-1]).mean())
    if error > 0.001:
        raise ValueError(f"Mirrored lights disagree (MAE {error})")
    print(f"CPU mirror symmetry MAE: {error:.8f}")

    if metal:
        subprocess.run(
            [
                "clang++",
                "-std=c++17",
                "-O3",
                "-fobjc-arc",
                "-framework",
                "Foundation",
                "-framework",
                "Metal",
                HERE / "metal/bench.mm",
                "-o",
                work / "bench",
            ],
            check=True,
        )
        env = {k: v for k, v in os.environ.items() if k not in ("RESIDENT", "ROTATE_LIGHT")}
        subprocess.run(
            [work / "bench", "512", "8", "1", *scenes],
            cwd=HERE / "metal",
            env=env,
            check=True,
            stdout=subprocess.DEVNULL,
        )
        for scene, cpu in zip(scenes, shadows):
            gpu = check(Path(f"{scene}.512.64.f32").read_bytes())
            mae = float(np.abs(gpu - cpu).mean())
            if mae > 0.001:
                raise ValueError(f"CPU and Metal disagree (MAE {mae})")
            print(f"{scene.stem} CPU vs Metal MAE: {mae:.8f}")
    return shadows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metal", action="store_true", help="Also run and verify Apple Metal on macOS")
    parser.add_argument("--output", type=Path, default=Path("outputs/renderer-example.png"))
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        left, right = render(Path(tmp).resolve(), args.metal)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    preview = np.hstack((left, right))
    Image.fromarray(np.rint(255 * (1 - preview)).astype(np.uint8)).save(args.output)
    print(f"Saved preview to {args.output}")


if __name__ == "__main__":
    main()
