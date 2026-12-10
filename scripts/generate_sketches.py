"""Generate offline sketch images (*_sketch.JPEG) from raw ImageNet-EEG stimuli.

Implements the paper's sketch-view preprocessing:
Gaussian blurring to suppress local texture/noise followed by Canny edge detection.
"""

import argparse
import os

import cv2
from tqdm import tqdm


def convert_to_sketch(image_path: str, blur_ksize: int, canny_low: int, canny_high: int, invert: bool):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Failed to read image: {image_path}")
    blurred = cv2.GaussianBlur(img, (blur_ksize, blur_ksize), 0)
    edges = cv2.Canny(blurred, canny_low, canny_high)
    if invert:
        edges = 255 - edges
    return cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)


def main():
    parser = argparse.ArgumentParser(description="Generate *_sketch.JPEG files alongside raw *.JPEG images.")
    parser.add_argument("--image_dir", type=str, required=True, help="Root directory containing class subfolders.")
    parser.add_argument("--blur_ksize", type=int, default=5, help="Odd Gaussian blur kernel size.")
    parser.add_argument("--canny_low", type=int, default=50, help="Lower Canny threshold.")
    parser.add_argument("--canny_high", type=int, default=150, help="Upper Canny threshold.")
    parser.add_argument("--invert", action="store_true", help="Invert edges to dark lines on white background.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing *_sketch.JPEG files.")
    args = parser.parse_args()

    raw_files = []
    for root, _, files in os.walk(args.image_dir):
        for fname in files:
            if fname.endswith(".JPEG") and not fname.endswith("_sketch.JPEG"):
                raw_files.append(os.path.join(root, fname))

    created = 0
    skipped = 0
    for raw_path in tqdm(raw_files, desc="Generating sketches"):
        sketch_path = raw_path[:-5] + "_sketch.JPEG"
        if os.path.exists(sketch_path) and not args.overwrite:
            skipped += 1
            continue
        sketch = convert_to_sketch(
            raw_path,
            blur_ksize=args.blur_ksize,
            canny_low=args.canny_low,
            canny_high=args.canny_high,
            invert=args.invert,
        )
        cv2.imwrite(sketch_path, sketch)
        created += 1

    print(f"Done. Created: {created}, Skipped: {skipped}, Total raw images: {len(raw_files)}")


if __name__ == "__main__":
    main()
