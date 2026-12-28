import argparse
import contextlib
import csv
import io
import os
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, "..", "src"))
sys.path.insert(0, here)
import tactile.detect_shape as ds
import tactile.estimate_force_depth as efd
import tactile.reconstruct_v2 as rv
import tactile.uniform_reconstruct as ur
import eval_segmentation as ev

out = "results/reconstruction_v2"
test_files = ("img_04.jpg", "img_05.jpg")
no_press = ("img_02.jpg", "img_03.jpg", "img_04.jpg", "img_05.jpg")
c1, c2, ink, ink2, rule, surface_colour = "#1baf7a", "#eb6834", "#0b0b0b", "#52514e", "#e1e0d9", "#fcfcfb"
showcase = [("force 30 N", "data/raw/force_pictures/reference/img_01.jpg", "data/raw/force_pictures/30N/img_04.jpg"),
            ("Square", "data/raw/shape_pictures/Square/img_01.jpg", "data/raw/shape_pictures/Square/img_02.jpg"),
            ("Square Circle", "data/raw/shape_pictures/Square Circle/img_01.jpg",
             "data/raw/shape_pictures/Square Circle/img_02.jpg"),
            ("Three Circles", "data/raw/shape_pictures/Three Circles/img_01.jpg",
             "data/raw/shape_pictures/Three Circles/img_02.jpg")]


def to768(mask):
    """Mask resized to the working frame."""
    return cv2.resize(mask.astype(np.uint8), (ds.PROC_SIZE, ds.PROC_SIZE), interpolation=cv2.INTER_NEAREST) > 0


def run_v1(ref, dfm, cal1):
    """Liam's pipeline; (report, footprint mask in the 768 frame, depth map or None)."""
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            rec = ur.reconstruct_global(ref, dfm, cal1)
        return rec["report"], to768(rec["mask"]), rec
    except RuntimeError:
        return [], np.zeros((ds.PROC_SIZE,) * 2, bool), None


def circle_mask():
    """Mask of the calibration circle."""
    m = cv2.imread(ur.CALIB_MASK_PATH, cv2.IMREAD_GRAYSCALE)
    h, w = m.shape
    r = int(min(h, w) * ds.CROP_RATIO)
    crop = m[h // 2 - r:h // 2 + r, w // 2 - r:w // 2 + r]
    return cv2.resize(crop, (ds.PROC_SIZE,) * 2, interpolation=cv2.INTER_AREA) > 127


def dice(a, b):
    """Dice overlap of two masks."""
    return 2 * (a & b).sum() / max(a.sum() + b.sum(), 1)


def force_photos(cal1, cal2, mark10, pxmm):
    """Reconstruction of every force photo."""
    circ = circle_mask()
    rows = []
    levels = sorted((d for d in os.listdir(rv.force_dir) if d.endswith("N")), key=lambda d: int(d[:-1]))
    jobs = [(float(lv[:-1]), os.path.join(rv.force_dir, lv, fn)) for lv in levels for fn in test_files]
    jobs += [(0.0, os.path.join(rv.force_dir, "reference", fn)) for fn in no_press]
    for f, path in jobs:
        true_d = mark10.depth_from_force(f) if f > 0 else 0.0
        rep1, m1, _ = run_v1(rv.force_ref, path, cal1)
        with contextlib.redirect_stdout(io.StringIO()):
            rec2 = rv.reconstruct(rv.force_ref, path, cal2)
        rep2 = rec2["report"]
        for method, rep, mask in (("v1", rep1, m1), ("v2", rep2, rec2["mask"])):
            big = max(rep, key=lambda r: r["force_N"] if method == "v1" else r["area_mm2"]) if rep else None
            rows.append({"photo": os.path.relpath(path, rv.force_dir), "force_true": f, "depth_true": true_d,
                         "method": method, "n_contacts": len(rep),
                         "force_pred": big["force_N"] if big else 0.0,
                         "depth_pred": big["depth_mm"] if big else 0.0,
                         "area_mm2": float(mask.sum() / pxmm ** 2),
                         "dice_circle": float(dice(mask, circ)) if f > 0 else float("nan"),
                         "beyond": bool(big["beyond_calibration"]) if big else False})
        print(f"  {os.path.relpath(path, rv.force_dir):<22} true {f:4.0f} N / {true_d:.2f} mm | "
              + " | ".join(f"{r['method']} {r['force_pred']:5.1f} N {r['depth_pred']:.2f} mm "
                           f"({r['n_contacts']} contacts, {r['area_mm2']:.0f} mm2)" for r in rows[-2:]), flush=True)
    return rows


def force_summary(rows):
    """Errors of each version on the force photos."""
    out = {}
    for m in ("v1", "v2"):
        t = [r for r in rows if r["method"] == m and r["force_true"] > 0]
        fe = np.array([r["force_pred"] - r["force_true"] for r in t])
        de = np.array([r["depth_pred"] - r["depth_true"] for r in t])
        nop = [r for r in rows if r["method"] == m and r["force_true"] == 0]
        out[m] = {"n": len(t), "force_mae": np.abs(fe).mean(), "force_rmse": np.sqrt((fe ** 2).mean()),
                  "force_max": np.abs(fe).max(), "force_bias": fe.mean(),
                  "depth_mae": np.abs(de).mean(), "depth_rmse": np.sqrt((de ** 2).mean()),
                  "depth_max": np.abs(de).max(),
                  "area_median": np.median([r["area_mm2"] for r in t]),
                  "dice_median": np.median([r["dice_circle"] for r in t]),
                  "one_contact": sum(r["n_contacts"] == 1 for r in t),
                  "zero_force": sum(r["force_pred"] == 0 for r in t),
                  "nopress_false": sum(r["n_contacts"] > 0 for r in nop), "nopress_n": len(nop)}
    return out


def calibration_cv(mark10):
    """Leave-one-force-level-out on the calibration photos (what chose the settings)."""
    with open(rv.calib_csv, newline="", encoding="utf-8") as fh:
        r = list(csv.DictReader(fh))
    s = np.array([float(r["stretch"]) for r in r])
    f = np.array([float(r["force_N"]) for r in r])
    a = np.array([float(r["area_mm2"]) for r in r])
    d = np.array([float(r["depth_mm"]) for r in r])
    fe, de = [], []
    for lv in np.unique(f):
        tr, te = f != lv, f == lv
        cp = np.polyfit(s[tr], f[tr] / rv.calib_area_mm2, 2)
        cd = np.polyfit(s[tr], d[tr], 2)
        fe += list(np.maximum(np.polyval(cp, s[te]), 0) * a[te] - f[te])
        de += list(np.maximum(np.polyval(cd, s[te]), 0) - d[te])
    return np.abs(fe).mean(), np.abs(de).mean(), len(r)


def shape_photos(cal1, cal2, pxmm):
    """Reconstruction of every shape photo."""
    gts = {os.path.normpath(dfm): gtp for _, _, _, dfm, gtp in ev.find_pairs("data/raw/shape_pictures")}
    rows, scores = [], []
    root = "data/raw/shape_pictures"
    for shape in sorted(os.listdir(root)):
        d = os.path.join(root, shape)
        if not os.path.isdir(d):
            continue
        imgs = sorted(f for f in os.listdir(d) if f.startswith("img_") and f.endswith(".jpg"))
        for f in imgs[1:]:
            ref, dfm = os.path.join(d, imgs[0]), os.path.join(d, f)
            rep1, m1, _ = run_v1(ref, dfm, cal1)
            with contextlib.redirect_stdout(io.StringIO()):
                rec2 = rv.reconstruct(ref, dfm, cal2)
            for method, rep in (("v1", rep1), ("v2", rec2["report"])):
                for r in rep:
                    rows.append({"shape": shape, "photo": f, "method": method, "contact": r["contact"],
                                 "area_mm2": r["contact_area_mm2"] if method == "v1" else r["area_mm2"],
                                 "force_N": r["force_N"], "depth_mm": r["depth_mm"],
                                 "beyond": bool(r["beyond_calibration"]),
                                 "kind": rec2["kind"] if method == "v2" else "footprint"})
            if os.path.normpath(dfm) in gts:
                gt = ev.gt_mask(gts[os.path.normpath(dfm)])
                for method, mask in (("v1", m1), ("v2", rec2["mask"])):
                    scores.append({"shape": shape, "photo": f, "method": method,
                                   **ev.score_mask(mask, gt, rec2["roi"], pxmm)})
            print(f"  {shape}/{f}: v2 signal '{rec2['kind']}' (plateau {rec2['plateau']:+.2f} rad), "
                  f"v1 {len(rep1)} / v2 {len(rec2['report'])} contacts", flush=True)
    return rows, scores


def fig_force(rows, path):
    """Figure of force and depth against the real ones."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), facecolor=surface_colour)
    for ax, key, truth, unit, title in ((axes[0], "force_pred", "force_true", "N", "Force"),
                                        (axes[1], "depth_pred", "depth_true", "mm", "Depth")):
        t = [r for r in rows if r["force_true"] > 0]
        top = max(max(r[truth] for r in t), max(r[key] for r in t)) * 1.08
        ax.plot([0, top], [0, top], color=ink2, lw=1, ls=(0, (4, 3)), zorder=1)
        for m, col, lab in (("v1", c1, "Liam (v1)"), ("v2", c2, "v2")):
            x = [r[truth] for r in t if r["method"] == m]
            y = [r[key] for r in t if r["method"] == m]
            ax.scatter(x, y, s=34, color=col, edgecolor=surface_colour, linewidth=1.2, label=lab, zorder=3)
        ax.set_xlim(0, top)
        ax.set_ylim(0, top)
        ax.set_xlabel(f"true {title.lower()} ({unit})", color=ink)
        ax.set_ylabel(f"reconstructed {title.lower()} ({unit})", color=ink)
        ax.set_title(f"{title}: test photos (img_04-05), flat circle", color=ink, fontsize=11)
        ax.grid(color=rule, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=surface_colour)
    plt.close(fig)


def surface(ax, depth_768, pxmm, title, zmax):
    """Draw a relief as a surface."""
    n = depth_768.shape[0]
    step = max(1, n // 150)
    z = depth_768[::step, ::step]
    y, x = (np.mgrid[:n:step, :n:step].astype(np.float32) - n / 2) / pxmm
    ax.plot_surface(x, y, z, facecolors=cm.viridis(np.clip(z / zmax, 0, 1)), rstride=1, cstride=1,
                    linewidth=0, antialiased=False, shade=True)
    ax.set_zlim(0, zmax * 1.1)
    ax.set_xlabel("x (mm)", fontsize=8)
    ax.set_ylabel("y (mm)", fontsize=8)
    ax.set_zlabel("depth (mm)", fontsize=8)
    ax.set_title(title, fontsize=9, color=ink)
    ax.view_init(elev=35, azim=-60)


def fig_showcase(cal1, cal2, pxmm, out_dir):
    """Figure of the two versions on a few photos."""
    for name, ref, dfm in showcase:
        rep1, _, rec1 = run_v1(ref, dfm, cal1)
        with contextlib.redirect_stdout(io.StringIO()):
            rec2 = rv.reconstruct(ref, dfm, cal2)
        d1 = cv2.resize(rec1["depth"], (ds.PROC_SIZE,) * 2, interpolation=cv2.INTER_AREA) if rec1 else \
            np.zeros((ds.PROC_SIZE,) * 2, np.float32)
        d2 = rec2["depth"]
        zmax = max(float(d1.max()), float(d2.max()), 0.1)
        fig = plt.figure(figsize=(13, 5.6), facecolor=surface_colour)
        t1 = " | ".join(f"{r['depth_mm']:.2f} mm, {r['force_N']:.0f} N" for r in rep1) or "no contact"
        t2 = " | ".join(("≥ " if r["beyond_calibration"] else "") + f"{r['depth_mm']:.2f} mm, {r['force_N']:.1f} N"
                        for r in rec2["report"])
        surface(fig.add_subplot(121, projection="3d"), d1, pxmm, f"Liam (v1)\n{t1}", zmax)
        surface(fig.add_subplot(122, projection="3d"), d2, pxmm, f"v2\n{t2 or 'no contact'}", zmax)
        fig.suptitle(name, color=ink, fontsize=12, fontweight="bold")
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "3d_" + name.replace(" ", "_") + ".png"), dpi=110, facecolor=surface_colour)
        plt.close(fig)
        rv.show_overlay(rec2, title=name, show=False,
                        save_png=os.path.join(out_dir, "contacts_v2_" + name.replace(" ", "_") + ".png"))


def write_csv(path, rows):
    """Write a list of dictionaries as a CSV file."""
    with open(path, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


def main():
    """Compare the two reconstructions and write the results."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=out)
    args = p.parse_args()
    fig_dir = os.path.join(args.out, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    cal1 = efd.Calibration(ur.RATIO_CSV, ur.DEPTH_CSV)
    cal2 = rv.StretchCalibration(rv.calib_csv)
    mark10 = cal1
    pxmm = rv.px_per_mm()

    print("force photos (test: img_04-05 of every level; no-press: reference img_02-05)")
    frows = force_photos(cal1, cal2, mark10, pxmm)
    write_csv(os.path.join(args.out, "force_photos.csv"), frows)
    fs = force_summary(frows)
    cv_f, cv_d, n_cal = calibration_cv(mark10)

    print("\nshape photos")
    srows, sscores = shape_photos(cal1, cal2, pxmm)
    write_csv(os.path.join(args.out, "shape_contacts.csv"), srows)
    write_csv(os.path.join(args.out, "shape_outline_scores.csv"), sscores)

    fig_force(frows, os.path.join(fig_dir, "force_depth_vs_true.png"))
    fig_showcase(cal1, cal2, pxmm, fig_dir)

    lines = ["# 3-D reconstruction: Liam (v1) against v2", "",
             f"## Force photos (circle of 314 mm², {fs['v1']['n']} test photos: img_04-05 of each level)", "",
             "| | Liam (v1) | v2 |", "|---|---|---|"]
    def row(label, key, fmt):
        """One row of the summary table."""
        lines.append(f"| {label} | {fmt.format(fs['v1'][key])} | {fmt.format(fs['v2'][key])} |")
    row("mean force error (N)", "force_mae", "{:.2f}")
    row("force RMSE (N)", "force_rmse", "{:.2f}")
    row("max force error (N)", "force_max", "{:.1f}")
    row("force bias (N)", "force_bias", "{:+.2f}")
    row("mean depth error (mm)", "depth_mae", "{:.3f}")
    row("depth RMSE (mm)", "depth_rmse", "{:.3f}")
    row("max depth error (mm)", "depth_max", "{:.2f}")
    row("median region area (mm², real 314)", "area_median", "{:.0f}")
    row("median Dice against the circle (%)", "dice_median", "{:.1%}")
    row("photos with one contact", "one_contact", "{:d}")
    row("photos with zero force", "zero_force", "{:d}")
    lines.append(f"| photos without touch with a false contact (of {fs['v1']['nopress_n']}) | "
                 f"{fs['v1']['nopress_false']} | {fs['v2']['nopress_false']} |")
    lines += ["", f"Check of the v2 calibration (leaving one force level out, {n_cal} calibration photos): "
              f"mean force error {cv_f:.2f} N, depth error {cv_d:.3f} mm.", "",
              "## Shape photos: outline of the 3-D surface against the drawn outline", "",
              "| shape | Liam (v1): Dice / IoU / outline 1 mm | v2: Dice / IoU / outline 1 mm |", "|---|---|---|"]
    for shape in sorted({s["shape"] for s in sscores}):
        cells = []
        for m in ("v1", "v2"):
            s = [x for x in sscores if x["shape"] == shape and x["method"] == m][0]
            cells.append(f"{100 * s['dice']:.1f} / {100 * s['iou']:.1f} / {100 * s['f_1mm']:.1f}")
        lines.append(f"| {shape} | {cells[0]} | {cells[1]} |")
    means = []
    for m in ("v1", "v2"):
        s = [x for x in sscores if x["method"] == m]
        means.append(" / ".join(f"{np.mean([100 * x[k] for x in s]):.1f}" for k in ("dice", "iou", "f_1mm")))
    lines.append(f"| **mean** | **{means[0]}** | **{means[1]}** |")
    lines += ["", "## Shape photos: force and depth (no known real value)", "",
              "| shape | photo | method | contact | area (mm²) | force (N) | depth (mm) | beyond calibration |",
              "|---|---|---|---|---|---|---|---|"]
    for r in srows:
        lines.append(f"| {r['shape']} | {r['photo']} | {r['method']} | {r['contact']} | {r['area_mm2']:.0f} | "
                     f"{'≥ ' if r['beyond'] and r['method'] == 'v2' else ''}{r['force_N']:.1f} | "
                     f"{'≥ ' if r['beyond'] and r['method'] == 'v2' else ''}{r['depth_mm']:.2f} | "
                     f"{'yes' if r['beyond'] else ''} |")
    with open(os.path.join(args.out, "summary.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines[:22]))
    print(f"\n-> {args.out}/ (summary.md, CSVs, figures/)")


if __name__ == "__main__":
    main()
