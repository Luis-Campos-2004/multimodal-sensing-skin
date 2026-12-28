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
import pandas as pd
from matplotlib.colors import LightSource, to_rgb
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy import ndimage as ndi

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, "..", "src"))
sys.path.insert(0, here)
import eval_edges_v3_photos as ee
import identify_material_thermal as im
import tactile.segment_edges as se

out = "results/demo_v2"
ink, ink2, surface, rule = "#0b0b0b", "#52514e", "#fcfcfb", "#e1e0d9"
green, white = "#58b877", "#f4f3ee"
hard, soft = "P1", "P4"
disc = (859, 535, 538)
materials = ["metal", "glass", "silicone", "wood"]
l_dir = "data/raw/letter_L"


def plain(ax):
    """Grid and borders of a plot."""
    ax.grid(color=rule, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=ink2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def frame(root, file, t):
    """Skin disc in one frame of a video."""
    cap = cv2.VideoCapture(os.path.join(root, file))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * (cap.get(cv2.CAP_PROP_FPS) or 30.0))))
    ok, f = cap.read()
    if not ok:
        raise FileNotFoundError(f"{file} at {t:.1f} s in {root}")
    x, y, r = disc
    r = int(0.92 * r)
    f = cv2.cvtColor(f[y - r:y + r, x - r:x + r], cv2.COLOR_BGR2RGB)
    yy, xx = np.mgrid[-r:r, -r:r]
    f[np.hypot(yy, xx) > r] = [int(255 * c) for c in to_rgb(surface)]
    return f


def quiet_time(curve, a, b):
    """A moment in a..b without the red dot of the IR gun."""
    raw = curve["raw"]
    ok = raw[(raw["t_s"] >= a) & (raw["t_s"] <= b) & (raw["laser_px"] == 0)]
    return float(ok["t_s"].iloc[len(ok) // 2]) if len(ok) else 0.5 * (a + b)


def block2(root, log, curves, features, path):
    """Figure of the materials of block 2."""
    fig = plt.figure(figsize=(15, 8.2), facecolor=surface, layout="constrained")
    gs = fig.add_gridspec(2, 4, height_ratios=(1, 1.05))
    for j, m in enumerate(materials):
        r = log[(log["material"] == m) & (log["round"] == "4")].iloc[0]
        f = features[features["stem"] == im.stem_of(r)].iloc[0]
        ax = fig.add_subplot(gs[0, j])
        ax.imshow(frame(root, r["file"], quiet_time(curves[im.stem_of(r)], 84, 88)))
        ax.set_title(f"{m}: skin at {f['T_skin_1m30']:.1f} °C", fontsize=12, color=ink)
        ax.set_axis_off()
    ax = fig.add_subplot(gs[1, :2])
    for m in materials:
        q = features[(features["material"] == m) & (features["kind"] == "trial")]
        ax.scatter(q["L_end"], q["db_end"], marker=im.marker[m], s=95, color=im.colour[m], edgecolor=surface, linewidth=1.2, label=m, zorder=3)
    plain(ax)
    ax.set(xlabel="dark-stripe lightness L* (lower = colder skin)", ylabel="change of light-stripe b* (negative = blue)")
    ax.set_title("Every contact: 4 materials x 4 rounds", loc="left", fontsize=11)
    ax.legend(frameon=False, loc="lower right")
    p = pd.read_csv(os.path.join(im.out, "predictions.csv"))
    p = p[p["features"].str.startswith("A") & (p["model"] == "nearest centroid") & (p["n_classes"] == 4)]
    ax = fig.add_subplot(gs[1, 2:])
    matrix = np.array([[((p["true"] == a) & (p["pred"] == b)).sum() for b in materials] for a in materials])
    ax.imshow(matrix, cmap="Blues", vmin=0, vmax=4.6)
    for i in range(4):
        for j in range(4):
            if matrix[i, j]:
                ax.text(j, i, matrix[i, j], ha="center", va="center", fontsize=14, color=surface if matrix[i, j] > 2 else ink)
    ax.set_xticks(range(4), materials)
    ax.set_yticks(range(4), materials)
    ax.set(xlabel="answer of the skin", ylabel="true material")
    ax.set_title("Answers (trained on 3 rounds, tested on the 4th)", loc="left", fontsize=11)
    fig.savefig(path, dpi=110, facecolor=surface)
    plt.close(fig)
    return matrix


def block3(path):
    """Figure of the silicone mountain of block 3."""
    d = np.load("results/mountain/mountain.npz")
    z, x, y = d["height_mm"], d["x_mm"], d["y_mm"]
    low = float(np.nanmin(z))
    height = ndi.gaussian_filter(np.where(np.isnan(z), low, z), 1.6)
    height = np.where(ndi.binary_dilation(~np.isnan(z), iterations=2), height, low)
    half = y <= 0
    fine = 3
    height = ndi.zoom(height[half], fine, order=1)
    x, yb = np.linspace(x[0], x[-1], height.shape[1]), np.linspace(y[half][0], 0.0, height.shape[0])
    m_top = 3.5
    split = 0.5 * m_top
    floor = low - 2.0
    x2, y2 = np.meshgrid(x, -yb)
    w = np.clip((height - split) / 0.12 + 0.5, 0, 1)[..., None]
    col = (1 - w) * np.array(to_rgb(green)) + w * np.array(to_rgb(white))
    rgb = LightSource(azdeg=300, altdeg=45).shade_rgb(col, height, vert_exag=2.2 * fine, blend_mode="soft")
    fig = plt.figure(figsize=(16, 6.6), facecolor=surface)
    ax = fig.add_axes((-0.03, -0.12, 0.72, 1.16), projection="3d", computed_zorder=False)
    ax.set_facecolor("none")
    ax.plot_surface(x2, y2, height, facecolors=rgb, rstride=1, cstride=1, linewidth=0, antialiased=False, shade=False, zorder=1)
    cut = height[-1]
    for lo, hi, c in ((np.full_like(cut, floor), np.minimum(cut, split), green), (np.minimum(cut, split), cut, white)):
        v = [(a, 0.0, b) for a, b in zip(x, hi)] + [(a, 0.0, b) for a, b in zip(x[::-1], lo[::-1])]
        ax.add_collection3d(Poly3DCollection([v], facecolor=c, edgecolor="none", zorder=2))
    for line in (cut, np.where(cut > split, split, np.nan), np.full_like(cut, floor)):
        ax.plot(x, np.zeros_like(x), line, color=ink, lw=1, zorder=3)
    ax.set(xlim=(x[0], x[-1]), ylim=(0, 52), zlim=(floor, height.max()))
    ax.set_box_aspect((2, 1, 2.0 * (height.max() - floor) / 52), zoom=0.98)
    ax.view_init(elev=26, azim=-78)
    ax.set_axis_off()
    s = pd.read_csv("results/stiffness_identification_v2/indices.csv").set_index("piece")
    b = fig.add_axes((0.69, 0.17, 0.28, 0.62))
    for i, (p, c, t) in enumerate(((hard, green, "green: base and lower\nhalf of the 2nd level"), (soft, white, "white: upper half of the\n2nd level and the peak"))):
        real, read = s.loc[p, "true_k"], s.loc[p, "k_estimated"]
        b.barh([i - 0.19], [read], 0.34, color=c, edgecolor=ink, linewidth=1)
        b.barh([i + 0.19], [real], 0.34, color="none", edgecolor=ink2, linewidth=1, hatch="///")
        b.text(read + 0.6, i - 0.19, f"read by the skin: {read:.1f}", va="center", fontsize=10, color=ink)
        b.text(real + 0.6, i + 0.19, f"real: {real:.1f}", va="center", fontsize=10, color=ink2)
    b.set_yticks([0, 1], ["green: base and lower\nhalf of the 2nd level", "white: upper half of\nthe 2nd level and peak"])
    b.invert_yaxis()
    b.set_xlim(0, 46)
    plain(b)
    b.grid(axis="y", visible=False)
    b.set_xlabel("stiffness of the silicone cylinder (N/mm)")
    b.set_title(f"Stiffness: cylinders {hard} (hard) and {soft} (soft)", loc="left", fontsize=11)
    fig.text(0.02, 0.94, "Silicone mountain: shape read in block 1, cut in half; heights drawn x2", fontsize=12, color=ink)
    fig.savefig(path, dpi=115, facecolor=surface)
    plt.close(fig)
    return {p: (float(s.loc[p, "true_k"]), float(s.loc[p, "k_estimated"])) for p in (hard, soft)}, split


def block56(root, log, curves, features, path, csv_path):
    """Figure of the warm skin of blocks 5 and 6."""
    rows = []
    for _, r in log.iterrows():
        c, f = curves[im.stem_of(r)], features[features["stem"] == im.stem_of(r)].iloc[0]
        for moment, temperature, (a, b), cooling in im.ir_windows(f, c["t"][-1]):
            if np.isfinite(temperature) and cooling:
                rgb = {s: im.rgb_win(c, s, a, b) for s in ("light", "dark")}
                rows.append({"video": f["stem"], "moment": moment, "T_IR": temperature, "L_dark": float(im.win(c["t"], c["dark"], a, b)[0]),
                             "b_light": float(im.win(c["t"], c["light"], a, b)[2]),
                             **{f"{s}_{k}": float(v) for s in rgb for k, v in zip("RGB", rgb[s])}})
    readings = pd.DataFrame(rows).sort_values("T_IR")
    readings.round(3).to_csv(csv_path, index=False)
    pick = [("metal_control_roomT", "control"), ("metal_skin40C_r4", "1m30"), ("glass_skin40C_r1", "1m30"),
            ("wood_skin40C_r4", "1m30"), ("metal_skin40C_r4", "before")]
    fig = plt.figure(figsize=(16, 8.4), facecolor=surface, layout="constrained")
    gs = fig.add_gridspec(2, len(pick), height_ratios=(1, 1.05))
    files = {im.stem_of(r): r["file"] for _, r in log.iterrows()}
    for j, (stem, moment) in enumerate(pick):
        f = features[features["stem"] == stem].iloc[0]
        _, temperature, (a, b), _ = next(w for w in im.ir_windows(f, curves[stem]["t"][-1]) if w[0] == moment)
        t = {"control": 30.0, "before": max(a - 0.35, 0.1), "1m30": a - 0.15}[moment]
        ax = fig.add_subplot(gs[0, j])
        ax.imshow(frame(root, files[stem], t))
        ax.set_title(f"{temperature:.1f} °C", fontsize=14, color=ink)
        ax.set_axis_off()
    ax = fig.add_subplot(gs[1, :])
    ax.axvspan(33, 42, color="#e9e8e2", zorder=0)
    ax.axvspan(24, 33, color="#f6f5f0", zorder=0)
    c = readings[["dark_R", "dark_G", "dark_B"]].to_numpy() / 255
    ax.scatter(readings["T_IR"], readings["L_dark"], s=120, color=np.clip(c, 0, 1), edgecolor=ink, linewidth=0.8, zorder=3)
    for temperature, t in ((22.4, "cold: dark blue"), (28.5, "24 to 33 °C: the colour follows the temperature"), (37.5, "above 33 °C: grey, warm bed and warm water")):
        ax.text(temperature, 50.2, t, ha="center", fontsize=11, color=ink)
    ax.set(xlim=(20, 42), ylim=(18, 53), xlabel="temperature of the skin, IR gun (°C)", ylabel="lightness of the dark stripes L*")
    ax.set_title("Every IR reading of the session; each dot has the real colour of the dark stripes", loc="left", fontsize=11)
    plain(ax)
    fig.savefig(path, dpi=110, facecolor=surface)
    plt.close(fig)
    return readings


def photo_l(r):
    """Edge lines of one photo of the letter L."""
    edge, fl = se.edge_map(os.path.join(l_dir, r["ref_file"]), os.path.join(l_dir, r["file"]))
    return {"shape": "L", "angle": int(r["angle_deg"]), "edge": edge, "period": fl["period"], "pxmm": fl["px_per_mm"]}


def agreement(a, b, period):
    """Dice between two shapes of the same piece, after putting one on the other."""
    la, lb = se.lines_only(a[1], period), se.lines_only(b[1], period)
    g = se.align(la, lb, np.arange(0, 360, 6.0))
    g = se.align(la, lb, [g[1] + 0.5 * d for d in range(-12, 13)])
    m = se.turn(b[2].astype(np.float32), *g[1:]) > 0.5
    return float(2 * (a[2] & m).sum() / (a[2].sum() + m.sum()))


def block9(path, workers):
    """Figure of the letters of block 9."""
    names = [("E", "M shape", 90), ("P", "P shape", 0), ("F", "F shape", 0), ("L", None, 180)]
    jobs = [(s, f) for _, s, _ in names if s for f in sorted(os.listdir(os.path.join(ee.e3.raw, s)))]
    with open(os.path.join(l_dir, "photos.csv"), newline="", encoding="utf-8") as fh:
        log_l = list(csv.DictReader(fh))
    with Pool(workers) as pool:
        shots = [x for x in pool.map(ee.photo, jobs, chunksize=2) if x]
        ell = pool.map(photo_l, log_l)
        groups = [[x for x in shots if x["shape"] == s] if s else ell for _, s, _ in names]
        res = pool.map(ee.fused, groups + [ell[::2], ell[1::2]], chunksize=1)
    with open(os.path.join(ee.out, "results.csv"), newline="", encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r["method"] == "edges x6"]
    fig, axes = plt.subplots(2, 4, figsize=(15, 7.8), facecolor=surface, layout="constrained")
    out = {}
    for j, ((letter, shape, quarter), g, (_, f, m)) in enumerate(zip(names, groups, res)):
        out[letter] = (float(np.mean([float(r["dice"]) for r in rows if r["shape"] == shape])) if shape
                       else agreement(res[4], res[5], ell[0]["period"]))
        px = g[0]["pxmm"]
        ys, xs = np.nonzero(m)
        cy, cx, r = (ys.min() + ys.max()) // 2, (xs.min() + xs.max()) // 2, int(23 * px)
        pad = lambda a: np.rot90(np.pad(a, r)[cy:cy + 2 * r, cx:cx + 2 * r], quarter // 90)
        axes[0, j].imshow(pad(f), cmap="magma", vmin=0, vmax=0.8)
        axes[0, j].set_title(f"{letter}: edge lines, 6 angles", fontsize=11, color=ink)
        mask = pad(m)
        img = np.ones((*mask.shape, 3))
        img[mask] = to_rgb("#d2322d")
        axes[1, j].imshow(img)
        axes[1, j].set_title(f"read by the skin, Dice {100 * out[letter]:.0f} %" if shape else "read by the skin", fontsize=11, color=ink)
    for a in axes.ravel():
        a.set_axis_off()
    fig.savefig(path, dpi=110, facecolor=surface)
    plt.close(fig)
    out["L area"] = float(res[3][2].sum() / ell[0]["pxmm"] ** 2)
    return out


def main():
    """Make the results of blocks 2, 3, 5, 6 and 9."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video-root", default="~/Desktop/Lab Immersion II/material_identification")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    root, fd = os.path.expanduser(a.video_root), os.path.join(out, "figures")
    os.makedirs(fd, exist_ok=True)
    log = pd.read_csv(im.log_path, dtype=str).fillna("")
    ref = np.median(np.vstack([im.ring_rgb(pd.read_csv(os.path.join(im.curves_dir, im.stem_of(r) + ".csv"))) for _, r in log.iterrows()]), axis=0)
    curves = {im.stem_of(r): im.load_curve(im.stem_of(r), ref) for _, r in log.iterrows()}
    f = pd.read_csv(os.path.join(im.out, "features.csv"))
    m = block2(root, log, curves, f, os.path.join(fd, "block2_materials.png"))
    stiffness, split = block3(os.path.join(fd, "block3_silicone_mountain.png"))
    r = block56(root, log, curves, f, os.path.join(fd, "block5_6_temperature.png"), os.path.join(out, "temperature_colours.csv"))
    d = block9(os.path.join(fd, "block9_letters.png"), a.workers)
    hot, cold, mid = r[r["T_IR"] > 38], r[r["T_IR"] < 22], r[(r["T_IR"] >= 24) & (r["T_IR"] < 33)]
    warm = r[(r["T_IR"] >= 33) & (r["T_IR"] <= 38)]
    lines = ["# Demo blocks made with existing data", "",
         "## Block 2: materials of the trees", "", "| true | " + " | ".join(materials) + " |", "|---|---|---|---|---|"]
    lines += [f"| {m} | " + " | ".join(str(v) for v in row) + " |" for m, row in zip(materials, m)]
    g = m[0, 0] + m[3, 3] + m[1:3, 1:3].sum()
    lines += ["", f"Right: {np.trace(m)}/{m.sum()}. With glass and silicone as one group: {g}/{m.sum()}.", "",
          "## Block 3: silicone mountain (composition)", "",
          f"Shape: back half of the block 1 mountain. Green up to the middle of the second level ({split:.2f} mm above the top of the base), white above.", "",
          "| part | cylinder | real stiffness (N/mm) | read by the skin (N/mm) | error |", "|---|---|---|---|---|"]
    for p, t in ((hard, "verde, dura"), (soft, "branca, mole")):
        k, e = stiffness[p]
        lines.append(f"| {t} | {p} | {k:.1f} | {e:.1f} | {100 * (e / k - 1):+.0f} % |")
    lines += ["", f"The hard part is {stiffness[hard][0] / stiffness[soft][0]:.1f}x stiffer than the soft one; the skin reads {stiffness[hard][1] / stiffness[soft][1]:.1f}x.", "",
          "## Blocks 5 and 6: temperature", "", "| skin temperature (IR) | readings | L* of the dark stripes |", "|---|---|---|"]
    for n, q in (("cold, ~21 °C", cold), ("24 to 33 °C", mid), ("33 to 38 °C", warm), ("hot, 38.6 to 40.8 °C", hot)):
        lines.append(f"| {n} | {len(q)} | {q['L_dark'].min():.1f} to {q['L_dark'].max():.1f} |")
    c = hot[[f"{s}_{k}" for s in ("light", "dark") for k in "RGB"]].mean()
    lines += ["", f"Mean colour at ~40 °C (R, G, B): light stripes {c.iloc[0]:.0f}, {c.iloc[1]:.0f}, {c.iloc[2]:.0f}; dark stripes {c.iloc[3]:.0f}, {c.iloc[4]:.0f}, {c.iloc[5]:.0f}: grey.", "",
          "## Block 9: letters", "", "| letter | Dice against the drawn outline |", "|---|---|"]
    lines += [f"| {k} | {100 * d[k]:.1f} % |" for k in "EPF"] + ["| L | no drawn outline |"]
    lines += ["", f"L: {d['L area']:.0f} mm². The shape made with 3 photos matches the one made with the other 3 at {100 * d['L']:.1f} % (Dice)."]
    with open(os.path.join(out, "summary.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
