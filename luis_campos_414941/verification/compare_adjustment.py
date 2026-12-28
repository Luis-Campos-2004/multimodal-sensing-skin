import argparse
import csv
import hashlib
import os
import sys
import tempfile

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, "..", "src"))
sys.path.insert(0, here)
import tactile.adjust_photos as ap
import tactile.detect_shape as ds
import segment_photos_v2 as sp2

raw = "data/raw/shape_pictures_v2"
adj = "data/processed/shape_pictures_v2"
out = "results/segmentation_v2/shape_pictures_v2/brightness_contrast"
right, wrong, surface, ink = "#1baf7a", "#eb6834", "#fcfcfb", "#0b0b0b"


def show(ax, res, title, ok):
    """Photo as it is (0..255, so the adjustment is visible) + contour."""
    img = res["def"]
    ax.imshow(img, cmap="gray", vmin=0, vmax=255)
    if res["mask"].any():
        ax.contour((res["mask"] > 0).astype(float), levels=[0.5],
                   colors=right if ok else wrong, linewidths=1.8)
    n = img.shape[0]
    ax.set_xlim(0.12 * n, 0.88 * n)
    ax.set_ylim(0.88 * n, 0.12 * n)
    ax.set_title(title, color=ink, fontsize=8.5)
    ax.set_axis_off()


def main():
    """Compare the segmentation with and without the adjustment."""
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=out)
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    ref_raw = os.path.join(raw, "reference.jpg")
    ref_adj = os.path.join(adj, "reference.png")
    crop, _ = sp2.crop_ratio_for(ref_adj)
    ref_g = cv2.imread(ref_raw, cv2.IMREAD_GRAYSCALE).astype(np.float32)
    window = cv2.createHanningWindow(ref_g.shape[::-1], cv2.CV_32F)

    rows, seen = [], set()
    with tempfile.TemporaryDirectory() as tmp:
        for shape in sorted(os.listdir(raw)):
            folder = os.path.join(raw, shape)
            if not os.path.isdir(folder):
                continue
            expected = sp2.expected.get(shape, 1)
            pairs = []
            for f in sorted(os.listdir(folder)):
                path = os.path.join(folder, f)
                digest = hashlib.md5(open(path, "rb").read()).hexdigest()
                if digest in seen:
                    continue
                seen.add(digest)
                stem = os.path.splitext(f)[0]
                gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE).astype(np.float32)
                aligned, _ = ap.align(gray, ref_g, window)
                raw_path = os.path.join(tmp, f"{shape}_{stem}.png")
                cv2.imwrite(raw_path, np.clip(aligned, 0, 255).astype(np.uint8))
                r_raw = ds.detect(ref_raw, raw_path, crop_ratio=crop, **sp2.params)
                r_adj = ds.detect(ref_adj, os.path.join(adj, shape, stem + ".png"),
                                  crop_ratio=crop, **sp2.params)
                pairs.append((stem, r_raw, r_adj))
                n_raw, n_adj = r_raw.get("n_contacts", 0), r_adj.get("n_contacts", 0)
                change = ("improved" if n_raw != expected and n_adj == expected else
                          "worse" if n_raw == expected and n_adj != expected else "same")
                rows.append({"shape": shape, "angle_deg": int(stem.replace("rot_", "")),
                             "expected": expected, "contacts_original": n_raw,
                             "contacts_adjusted": n_adj, "change": change,
                             "area_original_mm2": round(float(r_raw["mask"].sum()) / sp2.px_per_mm ** 2, 1),
                             "area_adjusted_mm2": round(float(r_adj["mask"].sum()) / sp2.px_per_mm ** 2, 1)})

            fig, axes = plt.subplots(2, len(pairs), figsize=(3.1 * len(pairs), 7.8),
                                     facecolor=surface, squeeze=False,
                                     gridspec_kw={"hspace": 0.35})
            for j, (stem, r_raw, r_adj) in enumerate(pairs):
                angle = int(stem.replace("rot_", ""))
                for i, (label, res) in enumerate((("original", r_raw), ("adjusted", r_adj))):
                    n_c = res.get("n_contacts", 0)
                    area = float(res["mask"].sum()) / sp2.px_per_mm ** 2
                    show(axes[i, j], res, f"{label} {angle}°\n{n_c} contact(s), {area:.0f} mm²",
                         n_c == expected)
            fig.suptitle(f"{shape}: green = right number of contacts ({expected}), "
                         f"orange = wrong", color=ink, fontsize=11, fontweight="bold")
            fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.88,
                                wspace=0.05)
            fig.savefig(os.path.join(args.out, shape.replace(" ", "_") + ".png"),
                        dpi=100, facecolor=surface)
            plt.close(fig)

    with open(os.path.join(args.out, "comparison.csv"), "w", newline="",
              encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)

    for kind in ("improved", "worse"):
        hits = [r for r in rows if r["change"] == kind]
        print(f"{kind} with the adjustment: {len(hits)}")
        for r in hits:
            print(f"  {r['shape']} {r['angle_deg']}°: {r['contacts_original']} -> "
                  f"{r['contacts_adjusted']} contacts (expected {r['expected']})")
    ok_raw = sum(r["contacts_original"] == r["expected"] for r in rows)
    ok_adj = sum(r["contacts_adjusted"] == r["expected"] for r in rows)
    print(f"\nright number of contacts: original {ok_raw}/{len(rows)}, "
          f"adjusted {ok_adj}/{len(rows)}")
    print(f"figures + comparison.csv -> {args.out}/")


if __name__ == "__main__":
    main()
