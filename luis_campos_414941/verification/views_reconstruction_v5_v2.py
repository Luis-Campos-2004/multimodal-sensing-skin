import argparse
import csv
import os
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage as ndi

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, "..", "src"))
sys.path.insert(0, here)
import tactile.reconstruct_v3 as rv3
import tactile.reconstruct_v4 as rv4
import tactile.reconstruct_v5 as rv5
import views_reconstruction_v5 as v1

out = "results/reconstruction_v5/views_v2"
margin_mm = 4.0
side = 900
ink, surface, orange = v1.ink, v1.surface, "#eb6834"


def spot(rec):
    """Centre (mm from the middle of the photo) and half-width of the close-up."""
    n, px = rec["n"], rec["px_per_mm"]
    ys, xs = np.nonzero(rec["mask"])
    half = 0.5 * max(np.ptp(ys), np.ptp(xs)) / px + margin_mm
    return (0.5 * (xs.min() + xs.max()) - n / 2) / px, (0.5 * (ys.min() + ys.max()) - n / 2) / px, half


def close_up(path, rec, where):
    """Colour close-up from the full-resolution photo, local contrast raised."""
    img = cv2.imread(path)
    h, w = img.shape[:2]
    k = rec["px_per_mm"] * h / rec["n"]
    x, y, half = where
    cx, cy, r = w / 2 + x * k, h / 2 + y * k, half * k
    m = np.float32([[side / (2 * r), 0, side / 2 - cx * side / (2 * r)], [0, side / (2 * r), side / 2 - cy * side / (2 * r)]])
    img = cv2.warpAffine(img, m, (side, side), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(3, 3)).apply(lab[..., 0])
    lightness = lab[..., 0].astype(np.float32)
    lo, hi = np.percentile(lightness, [1, 99])
    lab[..., 0] = np.clip((lightness - lo) / (hi - lo) * 235 + 10, 0, 255).astype(np.uint8)
    return cv2.cvtColor(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR), cv2.COLOR_BGR2RGB)


def mask_close_up(rec, where):
    """Outline in the frame of the close-up."""
    x, y, half = where
    g = np.linspace(-half, half, 400)
    grid_x, grid_y = np.meshgrid(g, g)
    px, n = rec["px_per_mm"], rec["n"]
    m = ndi.map_coordinates(rec["mask"].astype(float), [(grid_y + y) * px + n / 2, (grid_x + x) * px + n / 2], order=1)
    return g, ndi.gaussian_filter(m, 3)


def photo(ax, img, half, title, rec=None, where=None):
    """Draw a close-up, with the outline if given."""
    ax.imshow(img, extent=[-half, half, half, -half])
    if rec is not None:
        g, m = mask_close_up(rec, where)
        ax.contour(g, g, m, levels=[0.5], colors=orange, linewidths=3)
    ax.set_title(title, fontsize=12, color=ink)
    ax.set_xlabel("mm", fontsize=8)
    ax.tick_params(labelsize=7)


def star_figure(star, r, rec, path):
    """Figure of one star from several sides."""
    where = spot(rec)
    ref, dfm = (close_up(os.path.join(v1.root, r[k]), rec, where) for k in ("ref_file", "file"))
    zmax = max(rec["depth_mm"], 0.1)
    fig = plt.figure(figsize=(18, 12.2), facecolor=surface)
    photo(fig.add_subplot(2, 3, 1), ref, where[2], "before the press")
    photo(fig.add_subplot(2, 3, 2), dfm, where[2], f"pressed {float(r['depth_mm']):.1f} mm: the stripes bend")
    photo(fig.add_subplot(2, 3, 3), dfm, where[2], "outline found by the code", rec, where)
    rv4.stretch_view(fig.add_subplot(2, 3, 4), rec, "", rv5.window_mm)
    fig.axes[-1].set_title("stretch of the stripes and outline", fontsize=12, color=ink)
    for k, (name, elev, azim) in enumerate(v1.views[:2]):
        ax = fig.add_subplot(2, 3, 5 + k, projection="3d")
        rv4.surface(ax, rec, zmax, "", rv5.window_mm)
        ax.set_title("3-D reconstruction, " + name.replace("oblique, ", ""), fontsize=12, color=ink)
        ax.view_init(elev=elev, azim=azim)
    fig.suptitle(f"{star}   ·   {v1.numbers(r, rec)}", color=ink, fontsize=14, fontweight="bold", x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=100, facecolor=surface)
    plt.close(fig)
    return ref, dfm, where


def all_figure(items, path):
    """Figure of every star from several sides."""
    n = len(items)
    fig = plt.figure(figsize=(4.6 * n, 18.4), facecolor=surface)
    for j, (star, r, rec, ref, dfm, where) in enumerate(items):
        photo(fig.add_subplot(4, n, j + 1), ref, where[2], f"{star}: before the press")
        photo(fig.add_subplot(4, n, n + j + 1), dfm, where[2], f"pressed {float(r['depth_mm']):.1f} mm, "
              f"{0.5 * (float(r['force_lo_N']) + float(r['force_hi_N'])):.0f} N")
        photo(fig.add_subplot(4, n, 2 * n + j + 1), dfm, where[2], "outline found", rec, where)
        ax = fig.add_subplot(4, n, 3 * n + j + 1, projection="3d")
        rv4.surface(ax, rec, max(rec["depth_mm"], 0.1), "", rv5.window_mm)
        ge = "≥ " if rec["beyond_calibration"] else ""
        ax.set_title(f"3-D: {ge}{rec['depth_mm']:.2f} mm, {ge}{rec['force_N']:.0f} N", fontsize=12, color=ink)
        ax.view_init(elev=42, azim=-65)
    fig.tight_layout()
    fig.savefig(path, dpi=85, facecolor=surface)
    plt.close(fig)


def main():
    """Make the figures of the stars from several sides."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=out)
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(v1.root, "log_sheet.csv"), newline="", encoding="utf-8") as fh:
        log = [r for r in csv.DictReader(fh) if r["file"] and r["angle_deg"] == "0" and r["repeat"] == "1"]
    items = []
    for star in v1.stars:
        r = max((x for x in log if x["star"] == star), key=lambda x: float(x["depth_mm"]))
        rec = rv5.reconstruct(os.path.join(v1.root, r["ref_file"]), os.path.join(v1.root, r["file"]),
                              rv3.StretchCalibration(rv3.calib_csv, exclude=star))
        items.append((star, r, rec, *star_figure(star, r, rec, os.path.join(args.out, f"{star}_views.png"))))
        print(f"  {star}: {r['file']} -> {args.out}/{star}_views.png", flush=True)
    all_figure(items, os.path.join(args.out, "all_stars_views.png"))


if __name__ == "__main__":
    main()
