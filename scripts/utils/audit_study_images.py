"""List candidate near-duplicate image pairs for review before split preparation."""

import argparse
import csv
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from scipy.fft import dctn

from scripts.utils.study_data import read_dataset


def perceptual_hash(image):
    pixels = np.asarray(image.convert("L").resize((32, 32), Image.Resampling.LANCZOS), dtype=float)
    coefficients = dctn(pixels, norm="ortho")[:8, :8].flatten()[1:]
    bits = coefficients > np.median(coefficients)
    return int.from_bytes(np.packbits(bits).tobytes(), "big")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("clipsyntel", "slake", "pad-ufes-20"), required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--distance", type=int, default=6)
    args = parser.parse_args()
    rows = read_dataset(args.dataset, args.metadata, args.image_root)
    exact = {row["image_path"]: row["image_hash"] for row in rows}
    hashes = {}
    for path in sorted(exact):
        with Image.open(args.image_root / path) as raw:
            image = ImageOps.exif_transpose(raw)
            hashes[path] = (perceptual_hash(image), perceptual_hash(ImageOps.mirror(image)))
    with args.output.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("left", "right", "hamming_distance"))
        for left, right in combinations(hashes, 2):
            if exact[left] == exact[right]:
                continue
            distance = min((a ^ b).bit_count() for a in hashes[left] for b in hashes[right])
            if distance <= args.distance:
                writer.writerow((left, right, distance))


if __name__ == "__main__":
    main()
