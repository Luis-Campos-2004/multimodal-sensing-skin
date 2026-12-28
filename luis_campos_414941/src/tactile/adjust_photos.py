import argparse
import os

import cv2
import numpy as np

src = "data/raw/shape_pictures_v2"
dst = "data/processed/shape_pictures_v2"
band_width = 350
flat_sigma = 150
disc_frac = 0.45
clip_pct = (1, 99)


def edge_band(gray):
    """Keep only the housing at both sides of the photo."""
    m = np.zeros_like(gray)
    m[:, :band_width] = 1
    m[:, -band_width:] = 1
    return gray * m


def align(gray, ref_gray, window):
    """Translate gray onto ref_gray; returns the aligned image and the shift."""
    (sx, sy), _ = cv2.phaseCorrelate(edge_band(ref_gray), edge_band(gray), window)
    shift = np.float32([[1, 0, -sx], [0, 1, -sy]])
    out = cv2.warpAffine(gray, shift, gray.shape[::-1], flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REFLECT)
    return out, (sx, sy)


def adjust(gray, clahe=None):
    """Flat-field, then a percentile stretch inside the membrane disc."""
    flat = gray / np.maximum(cv2.GaussianBlur(gray, (0, 0), flat_sigma), 1.0)
    h, w = flat.shape
    yy, xx = np.ogrid[:h, :w]
    disc = np.hypot(yy - h / 2, xx - w / 2) < disc_frac * h
    lo, hi = np.percentile(flat[disc], clip_pct)
    out = np.clip((flat - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
    return clahe.apply(out) if clahe is not None else out


def main():
    """Align and even out every photo of a photo set."""
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", nargs="?", default=src)
    ap.add_argument("dst", nargs="?", default=dst)
    ap.add_argument("--clahe", action="store_true",
                    help="add local contrast equalisation (CLAHE) after the stretch")
    args = ap.parse_args()

    ref_path = os.path.join(args.src, "reference.jpg")
    ref = cv2.imread(ref_path, cv2.IMREAD_GRAYSCALE)
    if ref is None:
        raise FileNotFoundError(ref_path)
    ref = ref.astype(np.float32)
    window = cv2.createHanningWindow(ref.shape[::-1], cv2.CV_32F)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)) if args.clahe else None

    os.makedirs(args.dst, exist_ok=True)
    cv2.imwrite(os.path.join(args.dst, "reference.png"), adjust(ref, clahe))
    n = 0
    for shape in sorted(os.listdir(args.src)):
        folder = os.path.join(args.src, shape)
        if not os.path.isdir(folder):
            continue
        os.makedirs(os.path.join(args.dst, shape), exist_ok=True)
        for f in sorted(os.listdir(folder)):
            if not f.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            gray = cv2.imread(os.path.join(folder, f), cv2.IMREAD_GRAYSCALE)
            if gray is None or gray.shape != ref.shape:
                print(f"  skipped {shape}/{f} (unreadable or not {ref.shape[::-1]})")
                continue
            aligned, (sx, sy) = align(gray.astype(np.float32), ref, window)
            out = os.path.join(args.dst, shape, os.path.splitext(f)[0] + ".png")
            cv2.imwrite(out, adjust(aligned, clahe))
            print(f"  {shape}/{f}: shifted ({-sx:+.1f}, {-sy:+.1f}) px")
            n += 1
    print(f"{n} photos + reference -> {args.dst}/")


if __name__ == "__main__":
    main()
