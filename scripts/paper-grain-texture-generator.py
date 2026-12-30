#!/usr/bin/env python3
"""
Generate a paper grain texture on a warm beige background.

The result is saved as a fully opaque RGB PNG: no alpha channel, no
transparency chunks, every pixel 100% opaque.

Requires: numpy, Pillow
Usage:
    python paper_grain.py                       # 1024x1024, defaults
    python paper_grain.py --width 2048 --height 1024 --grain 12 --seed 7
"""

import argparse

import numpy as np
from PIL import Image, ImageFilter


def blurred_uniform_noise(rng, shape, radius):
    """Uniform noise in [0, 1], smoothed with a Gaussian blur."""
    noise = rng.random(shape).astype(np.float32)
    img = Image.fromarray((noise * 255.0).round().astype(np.uint8), mode="L")
    return np.asarray(img.filter(ImageFilter.GaussianBlur(radius)), dtype=np.float32) / 255.0


def fractal_noise(rng, shape, octaves):
    """Coarse-to-fine multi-octave blurred noise in [0, 1].

    The first (strongest) octave is heavily blurred, so low frequencies
    dominate: this mimics the uneven pulp and pressing blotches of paper.
    """
    acc = np.zeros(shape, dtype=np.float32)
    amp, total = 1.0, 0.0
    for octave in range(octaves):
        radius = float(2 ** (octaves - 1 - octave))
        acc += blurred_uniform_noise(rng, shape, radius) * amp
        total += amp
        amp *= 0.5
    return acc / total


def unit_variance(layer):
    """Normalize a layer to zero mean and unit standard deviation."""
    std = float(layer.std())
    return (layer - layer.mean()) / (std if std > 1e-8 else 1.0)


def make_paper(width, height, beige, grain_strength, mottle_strength,
               fiber_strength, tint_strength, seed):
    rng = np.random.default_rng(seed)
    shape = (height, width)

    # 1. Low-frequency mottling: uneven pulp, pressing and drying blotches.
    mottle = unit_variance(fractal_noise(rng, shape, octaves=6))

    # 2. Fine grain: the paper "tooth", lightly smoothed so it reads as
    #    fibre structure rather than harsh digital static.
    fine = rng.standard_normal(shape).astype(np.float32)
    fine = np.asarray(
        Image.fromarray(((fine * 40.0) + 128.0).clip(0, 255).astype(np.uint8), "L")
        .filter(ImageFilter.GaussianBlur(0.6)),
        dtype=np.float32,
    ) / 255.0
    grain = unit_variance(fine)

    # 3. Faint horizontal fibers: coarse noise stretched sideways, as if
    #    the paper had a machine direction.
    step = 16
    streaks = rng.standard_normal((height, width // step + 1)).astype(np.float32)
    streaks = np.repeat(streaks, step, axis=1)[:, :width]
    streaks = np.asarray(
        Image.fromarray(((streaks * 40.0) + 128.0).clip(0, 255).astype(np.uint8), "L")
        .filter(ImageFilter.GaussianBlur(1.5)),
        dtype=np.float32,
    ) / 255.0
    fiber = unit_variance(streaks)

    # Combine luminance layers, then add a subtle per-channel tint so the
    # grain does not look perfectly gray.
    luma = (
        grain_strength * grain
        + mottle_strength * mottle
        + fiber_strength * fiber
    )[..., None]
    tint = rng.standard_normal((height, width, 3)).astype(np.float32) * tint_strength

    rgb = np.asarray(beige, dtype=np.float32) + luma + tint
    return np.clip(rgb, 0, 255).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="paper_grain.png")
    parser.add_argument("--beige", type=int, nargs=3, default=(233, 221, 199),
                        metavar=("R", "G", "B"), help="beige base color")
    parser.add_argument("--grain", type=float, default=9.0,
                        help="fine per-pixel grain strength")
    parser.add_argument("--mottle", type=float, default=13.0,
                        help="low-frequency blotch strength")
    parser.add_argument("--fiber", type=float, default=5.0,
                        help="horizontal fiber strength")
    parser.add_argument("--tint", type=float, default=1.5,
                        help="per-channel color tint strength")
    args = parser.parse_args()

    rgb = make_paper(
        width=args.width,
        height=args.height,
        beige=tuple(args.beige),
        grain_strength=args.grain,
        mottle_strength=args.mottle,
        fiber_strength=args.fiber,
        tint_strength=args.tint,
        seed=args.seed,
    )

    # Mode "RGB" guarantees a fully opaque image: PNG stores no alpha channel.
    image = Image.fromarray(rgb, mode="RGB")
    image.save(args.output)
    print(f"Saved {args.output} ({image.size[0]}x{image.size[1]}, mode={image.mode})")


if __name__ == "__main__":
    main()
