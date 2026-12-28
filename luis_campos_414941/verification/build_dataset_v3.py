import argparse
import os
import re
import shutil

import cv2
import numpy as np

v2 = "data/raw/shape_pictures_v2"
v3 = "data/raw/shape_pictures_v3"
ann = "data/annotations/shape_pictures_v3"
folders = {"F_shape_data": "F shape", "P_shape_data": "P shape", "M_shape_data": "M shape",
           "Ring_shape_data": "Ring", "Square_shape_data": "Square",
           "Square_Circle_Shape_data": "Square Circle", "Star_shape_data": "Star",
           "Three-Circles_shape_data": "Three Circles"}
same_photo = 1.0


def main():
    """Copy the shape photos into the dataset folder."""
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", nargs="?", default=os.path.expanduser("~/Desktop"))
    args = ap.parse_args()

    os.makedirs(v3, exist_ok=True)
    shutil.copy2(os.path.join(v2, "reference.jpg"), os.path.join(v3, "reference.jpg"))
    for folder, shape in folders.items():
        src = os.path.join(args.src, folder)
        if not os.path.isdir(src):
            print(f"  missing {src}, skipped")
            continue
        os.makedirs(os.path.join(v3, shape), exist_ok=True)
        os.makedirs(os.path.join(ann, shape), exist_ok=True)
        photos = {f: cv2.imread(os.path.join(v2, shape, f), cv2.IMREAD_GRAYSCALE).astype(np.float32)
                  for f in sorted(os.listdir(os.path.join(v2, shape))) if f.endswith(".jpg")}
        for g in sorted(os.listdir(src)):
            m = re.search(r"_(\d+)\D*_gt\.(jpe?g|png)$", g, re.I)
            if not m:
                continue
            angle = int(m.group(1))
            name = f"rot_{angle:03d}"
            gt = cv2.imread(os.path.join(src, g))
            gray = cv2.cvtColor(gt, cv2.COLOR_BGR2GRAY).astype(np.float32)
            diffs = {f: float(np.abs(gray - p).mean()) for f, p in photos.items()}
            best = min(diffs, key=diffs.get)
            out_photo = os.path.join(v3, shape, name + ".jpg")
            if diffs[best] < same_photo:
                shutil.copy2(os.path.join(v2, shape, best), out_photo)
                note = f"drawn on v2 {best}" + ("" if best == name + ".jpg" else "  (relabelled)")
            else:
                b, gch, r = (gt[..., i].astype(int) for i in range(3))
                line = ((r - np.maximum(gch, b)) > 30).astype(np.uint8)
                line = cv2.dilate(line, np.ones((5, 5), np.uint8))
                clean = cv2.inpaint(gt, line, 3, cv2.INPAINT_TELEA)
                cv2.imwrite(out_photo, clean, [cv2.IMWRITE_JPEG_QUALITY, 98])
                note = "photo not in v2: clean copy rebuilt by inpainting the line"
            shutil.copy2(os.path.join(src, g), os.path.join(ann, shape, name + "_gt.jpg"))
            print(f"  {shape:14s} {g:28s} -> {name}  ({note})")
    print(f"photos -> {v3}/, outlines -> {ann}/")


if __name__ == "__main__":
    main()
