import argparse
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, "..", "src"))
import tactile.reconstruct_v3 as rv3
import tactile.reconstruct_v4 as rv4
import tactile.reconstruct_v5 as rv5

root = rv3.stars_dir
out = "results/reconstruction_v5/views"
stars = ["S1", "S2", "S3", "S4"]
views = [("oblique, front left", 42, -65), ("oblique, back right", 42, 115),
         ("low, from the side", 14, -90), ("from above", 89.9, -90)]
ink, surface = "#0b0b0b", "#fcfcfb"


def photo_view(ax, rec, title):
    """Draw the pressed photo with the outline."""
    sub, axis = rv4.window(rec["deformed"], rec, rv5.window_mm)
    msk, _ = rv4.window(rec["mask"], rec, rv5.window_mm)
    lo, hi = np.percentile(sub, [1, 99])
    ax.imshow(sub, cmap="gray", vmin=lo, vmax=hi, extent=[axis[0], axis[-1], axis[-1], axis[0]])
    ax.contour(axis, axis, msk.astype(float), levels=[0.5], colors="#eb6834", linewidths=1.5)
    ax.set_xlabel("x (mm)", fontsize=8)
    ax.set_ylabel("y (mm)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.set_title(title, fontsize=9)


def depth_view(ax, rec, zmax, title):
    """Draw the relief seen from above."""
    sub, axis = rv4.window(rec["depth"], rec, rv5.window_mm)
    im = ax.imshow(sub, cmap="viridis", vmin=0, vmax=zmax, extent=[axis[0], axis[-1], axis[-1], axis[0]])
    ax.set_xlabel("x (mm)", fontsize=8)
    ax.set_ylabel("y (mm)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.set_title(title, fontsize=9)
    return im


def numbers(r, rec):
    """Real and read depth and force as text."""
    ge = "≥ " if rec["beyond_calibration"] else ""
    return (f"MARK-10: {float(r['depth_mm']):.1f} mm, "
            f"{0.5 * (float(r['force_lo_N']) + float(r['force_hi_N'])):.1f} N   ·   "
            f"sensor: {ge}{rec['depth_mm']:.2f} mm, {ge}{rec['force_N']:.1f} N")


def star_figure(star, r, rec, path):
    """Figure of one star from several sides."""
    zmax = max(rec["depth_mm"], 0.1)
    fig = plt.figure(figsize=(17, 10.5), facecolor=surface)
    photo_view(fig.add_subplot(2, 3, 1), rec, "pressed photo and outline found")
    rv4.stretch_view(fig.add_subplot(2, 3, 2), rec, "stripe stretch and outline", rv5.window_mm)
    im = depth_view(fig.add_subplot(2, 3, 3), rec, zmax, "reconstructed depth, from above")
    fig.colorbar(im, ax=fig.axes[-1], shrink=0.8, label="depth (mm)")
    for k, (name, elev, azim) in enumerate(views[:3]):
        ax = fig.add_subplot(2, 3, 4 + k, projection="3d")
        rv4.surface(ax, rec, zmax, name, rv5.window_mm)
        ax.view_init(elev=elev, azim=azim)
    fig.suptitle(f"{star}: 3-D reconstruction from several sides\n{numbers(r, rec)}", color=ink, fontsize=12,
                 fontweight="bold", x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=100, facecolor=surface)
    plt.close(fig)


def all_figure(items, path):
    """Figure of every star from several sides."""
    fig = plt.figure(figsize=(4.3 * len(items), 4.1 * (len(views) + 1)), facecolor=surface)
    for j, (star, r, rec) in enumerate(items):
        photo_view(fig.add_subplot(len(views) + 1, len(items), j + 1), rec,
                   f"{star}\n" + numbers(r, rec).replace("   ·   ", "\n"))
        for k, (name, elev, azim) in enumerate(views):
            ax = fig.add_subplot(len(views) + 1, len(items), (k + 1) * len(items) + j + 1, projection="3d")
            rv4.surface(ax, rec, max(rec["depth_mm"], 0.1), name if j == 0 else "", rv5.window_mm)
            ax.view_init(elev=elev, azim=azim)
    fig.suptitle("The four stars at their deepest press: photo with the outline (top) and the reconstruction "
                 "from four viewpoints", color=ink, fontsize=12, fontweight="bold", x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=100, facecolor=surface)
    plt.close(fig)


def main():
    """Make the figures of the stars from several sides."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=out)
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(root, "log_sheet.csv"), newline="", encoding="utf-8") as fh:
        log = [r for r in csv.DictReader(fh) if r["file"] and r["angle_deg"] == "0" and r["repeat"] == "1"]
    items = []
    for star in stars:
        r = max((x for x in log if x["star"] == star), key=lambda x: float(x["depth_mm"]))
        rec = rv5.reconstruct(os.path.join(root, r["ref_file"]), os.path.join(root, r["file"]),
                              rv3.StretchCalibration(rv3.calib_csv, exclude=star))
        star_figure(star, r, rec, os.path.join(args.out, f"{star}_views.png"))
        items.append((star, r, rec))
        print(f"  {star}: {r['file']} -> {args.out}/{star}_views.png", flush=True)
    all_figure(items, os.path.join(args.out, "all_stars_views.png"))
    print(f"-> {args.out}/ (one figure per star + all_stars_views.png)")


if __name__ == "__main__":
    main()
