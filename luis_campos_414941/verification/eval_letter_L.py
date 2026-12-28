import csv
import os
import sys
from multiprocessing import Pool

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from scipy import ndimage as ndi
from skimage.draw import polygon2mask

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, "..", "src"))
sys.path.insert(0, here)
import eval_edges_v3_photos as ee
import eval_segmentation as ev
import tactile.segment_edges as se

photos = "data/raw/letter_L"
outlines = "data/annotations/letter_L/outlines.csv"
out = "results/letter_L"
ink, surface = "#0b0b0b", "#fcfcfb"


def photo(a):
    """Edge lines and drawn outline of one photo of the letter."""
    r, pts = a
    edge, fl = se.edge_map(os.path.join(photos, r["ref_file"]), os.path.join(photos, r["file"]))
    roi = ndi.binary_erosion(fl["membrane"], iterations=int(round(se.border_t * fl["period"])))
    return {"shape": "L", "angle": int(r["angle_deg"]), "edge": edge, "period": fl["period"], "pxmm": fl["px_per_mm"],
            "img": fl["def"], "roi": roi, "pts": pts, "gt": polygon2mask(edge.shape, pts[:, ::-1])}


def left_out(a):
    """Outline of photo k from the shape made with the other photos."""
    k, shots = a
    _, f, m = ee.fused([s for i, s in enumerate(shots) if i != k])
    hit = se.recognise(shots[k]["edge"], {"L": f}, shots[k]["period"])[0]
    return se.turn_back(m.astype(np.float32), *hit[2:]) > 0.5


def letters(ell, res_l, dice_l, path):
    """Figure of the four letters."""
    names = [("E", "M shape", 90), ("P", "P shape", 0), ("F", "F shape", 0), ("L", None, 180)]
    jobs = [(s, f) for _, s, _ in names if s for f in sorted(os.listdir(os.path.join(ee.e3.raw, s)))]
    with Pool(6) as pool:
        shots = [x for x in pool.map(ee.photo, jobs, chunksize=2) if x]
        groups = [[x for x in shots if x["shape"] == s] for _, s, _ in names if s] + [ell]
        res = pool.map(ee.fused, groups[:3], chunksize=1) + [res_l]
    with open(os.path.join(ee.out, "results.csv"), newline="", encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r["method"] == "edges x6"]
    fig, axes = plt.subplots(2, 4, figsize=(15, 7.8), facecolor=surface, layout="constrained")
    for j, ((name, s, quarter), g, (_, f, m)) in enumerate(zip(names, groups, res)):
        d = np.mean([float(r["dice"]) for r in rows if r["shape"] == s]) if s else dice_l
        ys, xs = np.nonzero(m)
        cy, cx, r = (ys.min() + ys.max()) // 2, (xs.min() + xs.max()) // 2, int(23 * g[0]["pxmm"])
        mask, lines = (np.rot90(np.pad(q, r)[cy:cy + 2 * r, cx:cx + 2 * r], quarter // 90) for q in (m, f))
        axes[0, j].imshow(lines, cmap="magma", vmin=0, vmax=0.8)
        axes[0, j].set_title(f"{name}: edge lines, 6 angles", fontsize=11, color=ink)
        img = np.ones((*mask.shape, 3))
        img[mask] = to_rgb("#d2322d")
        axes[1, j].imshow(img)
        axes[1, j].set_title(f"read by the skin, Dice {100 * d:.0f} %", fontsize=11, color=ink)
    for a in axes.ravel():
        a.set_axis_off()
    fig.savefig(path, dpi=110, facecolor=surface)
    plt.close(fig)


def main():
    """Score the letter L against its outlines."""
    os.makedirs(os.path.join(out, "figures"), exist_ok=True)
    with open(outlines, newline="", encoding="utf-8") as fh:
        pts = {}
        for r in csv.DictReader(fh):
            pts.setdefault(int(r["angle_deg"]), []).append((float(r["x_px"]), float(r["y_px"])))
    with open(os.path.join(photos, "photos.csv"), newline="", encoding="utf-8") as fh:
        jobs = [(r, np.array(pts[int(r["angle_deg"])])) for r in csv.DictReader(fh)]
    with Pool(6) as pool:
        shots = pool.map(photo, jobs)
        loo = pool.map(left_out, [(k, shots) for k in range(len(shots))], chunksize=1)
    res = ee.fused(shots)
    rows = []
    for x, b, o in zip(shots, res[0], loo):
        x["read"] = b
        for name, m in (("edges x6", b), ("left out", o)):
            s = ev.score_mask(m.astype(np.uint8), x["gt"], x["roi"], x["pxmm"])
            rows.append({"angle_deg": x["angle"], "method": name, "dice": round(float(s["dice"]), 4), "iou": round(float(s["iou"]), 4),
                         "f_1mm": round(float(s["f_1mm"]), 4), "area_read_mm2": round(float(m.sum()) / x["pxmm"] ** 2, 1),
                         "area_outline_mm2": round(float(x["gt"].sum()) / x["pxmm"] ** 2, 1)})
    with open(os.path.join(out, "results.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    val = lambda m, k: np.array([r[k] for r in rows if r["method"] == m])
    fig, axes = plt.subplots(2, 3, figsize=(13, 9.2), facecolor=surface, layout="constrained")
    for ax, x, d in zip(axes.ravel(), shots, val("edges x6", "dice")):
        lo, hi = np.percentile(x["img"][150:620, 150:620], [2, 98])
        ax.imshow(x["img"], cmap="gray", vmin=lo, vmax=hi)
        ax.contour(x["read"].astype(float), [0.5], colors="#eb6834", linewidths=2.4)
        p = np.vstack([x["pts"], x["pts"][:1]])
        ax.plot(*p.T, color="#ffffff", lw=3.2)
        ax.plot(*p.T, color="#2a78d6", lw=1.8)
        ax.set(xlim=(170, 660), ylim=(600, 190))
        ax.set_title(f"{x['angle']}°: Dice {100 * d:.0f} %", fontsize=11, color=ink)
        ax.set_axis_off()
    fig.suptitle("Letter L: outline drawn by eye (blue) and shape read by the skin (orange)", fontsize=13, color=ink)
    fig.savefig(os.path.join(out, "figures", "L_outlines.png"), dpi=110, facecolor=surface)
    plt.close(fig)
    letters(shots, res, val("edges x6", "dice").mean(), os.path.join(out, "figures", "block9_letters.png"))
    lines = ["# Letter L against the outline drawn by eye", "",
         "Outlines drawn by Claude on each photo, with the criterion of the October ones, and fixed before the Dice was computed.", "",
         "| angle | Dice, 6 photos joined | Dice, shape made with the other 5 |", "|---|---|---|"]
    lines += [f"| {x['angle']}° | {100 * a:.1f} % | {100 * b:.1f} % |" for x, a, b in zip(shots, val("edges x6", "dice"), val("left out", "dice"))]
    lines += [f"| **mean** | **{100 * val('edges x6', 'dice').mean():.1f} %** | **{100 * val('left out', 'dice').mean():.1f} %** |", "",
          f"Mean area: {val('edges x6', 'area_read_mm2').mean():.0f} mm² read, {val('edges x6', 'area_outline_mm2').mean():.0f} mm² in the outline. "
          f"IoU {100 * val('edges x6', 'iou').mean():.1f} %, outline within 1 mm {100 * val('edges x6', 'f_1mm').mean():.1f} %."]
    with open(os.path.join(out, "summary.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
