import csv
import os
import re
import sys
from multiprocessing import Pool

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage as ndi
from scipy.stats import wilcoxon

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, "..", "src"))
sys.path.insert(0, here)
import eval_photos_v3 as e3
import eval_segmentation as ev
import tactile.adjust_photos as ap
import tactile.segment_edges as se

out = "results/segmentation_edges"
old = os.path.join(e3.out, "eval_photos_v3.csv")
names = {"contact15": "contact15", "fused": "contact15 x6"}
methods = ["contact15", "contact15 x6", "edges", "edges x6", "library"]
ref_path = os.path.join(e3.adj, "reference.png")


def photo(a):
    """Edge lines and drawn outline of one photo."""
    shape, f = a
    stem = os.path.splitext(f)[0]
    clean = cv2.imread(os.path.join(e3.raw, shape, f))
    ref = cv2.imread(os.path.join(e3.raw, "reference.jpg"), cv2.IMREAD_GRAYSCALE).astype(np.float32)
    _, shift = ap.align(cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY).astype(np.float32), ref,
                        cv2.createHanningWindow(ref.shape[::-1], cv2.CV_32F))
    gt_path = os.path.join(e3.ann, shape, stem + "_gt.jpg")
    if not os.path.exists(gt_path):
        return None
    gt = e3.to_frame(e3.fill(e3.close_gaps(e3.outline(cv2.imread(gt_path), clean))), shift, 0.5, se.sm.frame)
    if not gt.any():
        return None
    edge, fl = se.edge_map(ref_path, os.path.join(e3.adj, shape, stem + ".png"))
    roi = ndi.binary_erosion(fl["membrane"], iterations=int(round(se.border_t * fl["period"])))
    parts, plate = se.regions(edge, fl["px_per_mm"], roi)
    return {"shape": shape, "angle": int(re.search(r"(\d+)", stem).group(1)), "gt": gt, "edge": edge, "roi": roi,
            "period": fl["period"], "pxmm": fl["px_per_mm"], "img": fl["def"], "edges": se.contact_mask(parts, plate)}


def fused(shots):
    """Shape from the six photos of one object."""
    f, pose, _ = se.fuse([s["edge"] for s in shots], [s["angle"] for s in shots], shots[0]["period"])
    n = f.shape[0]
    yy, xx = np.mgrid[:n, :n]
    parts, plate = se.regions(f, shots[0]["pxmm"], np.hypot(yy - n / 2, xx - n / 2) < 0.5 * n - 2.5 * shots[0]["period"], se.fused)
    m = se.contact_mask(parts, plate).astype(np.float32)
    return [se.turn_back(m, *p[1:]) > 0.5 for p in pose], f, m > 0.5


def recognise(a):
    """Shape and outline of one photo from a library that never saw it."""
    k, shots, library = a
    x = shots[k]
    own = fused([s for s in shots if s["shape"] == x["shape"] and s is not x])
    lib = {**library, x["shape"]: own[1:]}
    hits = se.recognise(x["edge"], {n: v[0] for n, v in lib.items()}, x["period"])
    return hits[0][1], hits[0][0], hits[1][0], se.turn_back(lib[hits[0][1]][1].astype(np.float32), *hits[0][2:]) > 0.5


def main():
    """Score the edge lines on the photos with drawn outlines."""
    os.makedirs(os.path.join(out, "figures"), exist_ok=True)
    jobs = [(s, f) for s in sorted(os.listdir(e3.raw)) if os.path.isdir(os.path.join(e3.raw, s))
            for f in sorted(os.listdir(os.path.join(e3.raw, s)))]
    with Pool(6) as pool:
        shots = [x for x in pool.map(photo, jobs, chunksize=2) if x]
        shapes = list(dict.fromkeys(x["shape"] for x in shots))
        groups = [[x for x in shots if x["shape"] == s] for s in shapes]
        res = pool.map(fused, groups, chunksize=1)
        library = {s: r[1:] for s, r in zip(shapes, res)}
        found = pool.map(recognise, [(k, shots, library) for k in range(len(shots))], chunksize=1)
    for x, f in zip(shots, found):
        x["library"], x["recognised"] = f[3], f[0]
    rows = []
    with open(old, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["method"] in names:
                rows.append({"shape": r["shape"], "angle_deg": int(r["angle_deg"]), "method": names[r["method"]],
                             "dice": float(r["dice"]), "iou": float(r["iou"]), "f_1mm": float(r["f_1mm"])})
    fig, axes = plt.subplots(2, len(groups), figsize=(3.4 * len(groups), 7.2), facecolor="#fcfcfb", layout="constrained")
    for j, (g, (back, fused_map, m0)) in enumerate(zip(groups, res)):
        for x, b in zip(g, back):
            x["edges x6"] = b
            for m in ("edges", "edges x6", "library"):
                s = ev.score_mask(x[m].astype(np.uint8), x["gt"], x["roi"], x["pxmm"])
                rows.append({"shape": x["shape"], "angle_deg": x["angle"], "method": m, "dice": float(s["dice"]), "iou": float(s["iou"]), "f_1mm": float(s["f_1mm"])})
        c = slice(120, 648)
        axes[0, j].imshow(fused_map[c, c], cmap="magma", vmin=0, vmax=0.8)
        axes[0, j].set_title(f"{g[0]['shape']}: 6 angles fused", fontsize=10)
        x = g[0]
        lo, hi = np.percentile(x["img"][c, c], [2, 95])
        axes[1, j].imshow(x["img"][c, c], cmap="gray", vmin=lo, vmax=hi)
        axes[1, j].contour(x["gt"][c, c].astype(float), [0.5], colors="#ffffff", linewidths=3)
        axes[1, j].contour(x["gt"][c, c].astype(float), [0.5], colors="#0b0b0b", linewidths=1.2)
        if x["edges x6"].any():
            axes[1, j].contour(x["edges x6"][c, c].astype(float), [0.5], colors="#eb6834", linewidths=2)
        d = [r["dice"] for r in rows if r["shape"] == x["shape"] and r["angle_deg"] == x["angle"] and r["method"] == "edges x6"][0]
        axes[1, j].set_title(f"Dice {100 * d:.0f} %", fontsize=10)
        for a in axes[:, j]:
            a.set_axis_off()
    fig.suptitle("October photos: hand-drawn outline (black/white) and the edge-line method with 6 angles (orange)", fontsize=12)
    fig.savefig(os.path.join(out, "figures", "shapes.png"), dpi=90, facecolor="#fcfcfb")
    plt.close(fig)
    with open(os.path.join(out, "results.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows([{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for r in rows])
    val = lambda m, k, s=None: np.array([r[k] for r in sorted(rows, key=lambda r: (r["shape"], r["angle_deg"]))
                                         if r["method"] == m and (s is None or r["shape"] == s)])
    lines = ["# Edge lines on the 48 October photos with drawn outlines", "",
         "All values were chosen on the demo paws, not here. Two rules were added after seeing the P and the Ring fail on these photos: "
         "a closed region inside another one is a hole, and the strength of a border is now a percentile instead of the mean (the percentile was chosen on the paws).", "",
         "Mean Dice per shape (%). `edges` = edge lines in one photo; `edges x6` = 6 angles joined; `library` = one photo, recognised among the 8 shapes with a library that never saw it.", "",
         "| shape | " + " | ".join(methods) + " |", "|---|" + "---|" * len(methods)]
    for s in shapes:
        lines.append(f"| {s} | " + " | ".join(f"{100 * val(m, 'dice', s).mean():.1f}" for m in methods) + " |")
    lines.append("| **mean, Dice (%)** | " + " | ".join(f"**{100 * val(m, 'dice').mean():.1f}**" for m in methods) + " |")
    lines.append("| mean, IoU (%) | " + " | ".join(f"{100 * val(m, 'iou').mean():.1f}" for m in methods) + " |")
    lines.append("| mean, outline within 1 mm (%) | " + " | ".join(f"{100 * np.nanmean(val(m, 'f_1mm')):.1f}" for m in methods) + " |")
    a, b = val("edges x6", "dice"), val("contact15 x6", "dice")
    if len(a) == len(b):
        lines += ["", f"edges x6 against contact15 x6: {100 * (a - b).mean():+.1f} Dice points, better on {(a > b).sum()}/{len(a)} photos (Wilcoxon p = {wilcoxon(a, b).pvalue:.2g})."]
    good = [x["recognised"] == x["shape"] for x in shots]
    wrong = [f"{x['shape']} {x['angle']}° → {x['recognised']}" for x, g in zip(shots, good) if not g]
    lines += ["", f"One photo, recognition among the 8 shapes: **{sum(good)}/{len(good)}** right" + (f" (errors: {'; '.join(wrong)})." if wrong else ".")]
    with open(os.path.join(out, "summary.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
