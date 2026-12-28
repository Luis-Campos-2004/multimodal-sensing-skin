import argparse
import csv
import os
import sys
from multiprocessing import Pool

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage as ndi

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, "..", "src"))
sys.path.insert(0, here)
import segment_paws as paws
import tactile.reconstruct_v3 as rv3
import tactile.reconstruct_v4 as rv4
import tactile.segment_edges as se
import tactile.strain_map as sm

out = "results/paws_3d"
half_mm = 30.0


def read(r):
    """Edge lines of one photo, and the depth and force read from its stretch."""
    ref, dfm = paws.photo(r)
    edge, fl = se.edge_map(ref, dfm)
    m = sm.measure(ref, dfm)
    cal = rv3.StretchCalibration()
    return {**r, "angle": int(r["angle_deg"]), "edge": edge, "period": fl["period"], "pxmm": fl["px_per_mm"],
            "img": fl["def"], "peak": m["peak"], "integral": m["integral"], "depth_mm": cal.depth(m["peak"]),
            "force_N": cal.force(m["integral"]), "beyond": bool(cal.beyond(m["peak"], m["integral"])),
            "depth_beyond": bool(m["peak"] > cal.peak_max), "force_beyond": bool(m["integral"] > cal.integral_max)}


def place(q, shape):
    """The shape of the paw, found with the 6 angles, put where it lies in one photo."""
    _, _, angle, dx, dy = se.recognise(q["edge"], {q["piece"]: shape["fused"]}, q["period"])[0]
    parts = se.turn_back(shape["parts"].astype(np.float32), angle, dx, dy, nearest=True).astype(int)
    plate = se.turn_back(shape["plate"].astype(np.float32), angle, dx, dy) > 0.5
    return paws.contact(q["piece"], parts, plate), parts, plate


def height_map(contact, depth, pxmm):
    """The part that presses the skin, raised to the depth read, with the soft rim of the skin."""
    return cv2.GaussianBlur(depth * contact.astype(np.float32), (0, 0), rv4.rim_mm * pxmm)


def figure(rows, path):
    """For each paw: the shape found on one press, and its 3D reconstruction."""
    fig = plt.figure(figsize=(9, 7.5))
    zmax = max(r["depth_mm"] for r in rows)
    for k, piece in enumerate(paws.pieces):
        own = [r for r in rows if r["piece"] == piece]
        shown = min(own, key=lambda r: r["peak"])
        recon = {"depth": shown["height"], "n": shown["height"].shape[0], "px_per_mm": shown["pxmm"]}
        ax = fig.add_subplot(2, 2, 2 * k + 1)
        se.draw(ax, shown["img"], shown["parts"], shown["plate"], shown["pxmm"],
                f"{piece}, {paws.pieces[piece]}: shape on the photo at {shown['angle']}°", half_mm)
        ax.set_xlabel("x (mm)")
        ax.set_ylabel("y (mm)")
        deep = f"at least {shown['depth_mm']:.1f} mm" if shown["depth_beyond"] else f"{shown['depth_mm']:.2f} mm"
        ax = fig.add_subplot(2, 2, 2 * k + 2, projection="3d")
        rv4.surface(ax, recon, zmax, f"3D reconstruction, {deep} deep", half_mm)
        ax.set_zticks([0, 2, 4])
    fig.subplots_adjust(left=0.07, right=0.97, bottom=0.07, top=0.95, wspace=0.3, hspace=0.3)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    """3D reconstruction of both paws, photo by photo."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=out)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    for d in ("figures", "maps"):
        os.makedirs(os.path.join(a.out, d), exist_ok=True)
    cal = rv3.StretchCalibration()
    with open(os.path.join(paws.root, "photos.csv"), newline="", encoding="utf-8") as fh:
        log = list(csv.DictReader(fh))
    with Pool(a.workers) as pool:
        data = pool.map(read, log, chunksize=1)
    shapes = {p: paws.shape_of([q for q in data if q["piece"] == p]) for p in paws.pieces}
    rows = []
    for q in data:
        contact, parts, plate = place(q, shapes[q["piece"]])
        height = height_map(contact, q["depth_mm"], q["pxmm"])
        np.savez_compressed(os.path.join(a.out, "maps", f"{q['piece']}_{q['angle']:03d}deg.npz"),
                            height_mm=height.astype(np.float32), contact=contact, px_per_mm=q["pxmm"],
                            img=q["img"], parts=parts.astype(np.int16), plate=plate)
        rows.append({**q, "contact": contact, "parts": parts, "plate": plate, "height": height,
                     "area_mm2": float(contact.sum() / q["pxmm"] ** 2), "n_parts": int(ndi.label(parts > 0)[1])})
    keys = ["piece", "angle", "depth_mm", "force_N", "depth_beyond", "force_beyond", "area_mm2", "n_parts", "peak", "integral"]
    with open(os.path.join(a.out, "results.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows([{k: (round(r[k], 4) if isinstance(r[k], float) else r[k]) for k in keys} for r in rows])
    figure(rows, os.path.join(a.out, "figures", "paws_3d.png"))
    lines = ["# Bear paws: 3D reconstruction", "",
             "The paws were pressed by hand, without the test stand, so there is no measured depth or force to compare "
             "with. Each press is rebuilt from the shape found with the 6 angles (edge lines), put where it lies in "
             "the photo, and raised to the depth read with the star calibration. p1: the disc presses the skin and "
             "the paw is a hole in it; p2: the pads press the skin.", "",
             "| paw | angle (°) | depth read (mm) | force read (N) | contact area (mm²) | parts |",
             "|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['piece']} | {r['angle']} | {'≥ ' if r['depth_beyond'] else ''}{r['depth_mm']:.2f} | "
                     f"{'≥ ' if r['force_beyond'] else ''}{r['force_N']:.1f} | {r['area_mm2']:.0f} | {r['n_parts']} |")
    beyond = [r for r in rows if r["beyond"]]
    if beyond:
        lines += ["", f"{len(beyond)} of {len(rows)} presses stretched the skin more than any star of the calibration "
                  f"(peak stretch up to {max(r['peak'] for r in rows) / cal.peak_max:.1f} times, summed stretch up to "
                  f"{max(r['integral'] for r in rows) / cal.integral_max:.1f} times the largest one). Where the "
                  f"stretch is beyond, the depth and force are only lower bounds (≥, at least {cal.depth(cal.peak_max):.2f} mm and "
                  f"{cal.force(cal.integral_max):.0f} N). The shape and the areas do not depend on the calibration."]
    lines += ["", "Figure: `figures/paws_3d.png`. Height maps: `maps/`."]
    with open(os.path.join(a.out, "summary.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
