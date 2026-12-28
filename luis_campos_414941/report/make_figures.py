import csv
import os
import sys
from multiprocessing import Pool

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LightSource, ListedColormap
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from PIL import Image

root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
os.chdir(root)
sys.path[:0] = ["src", "verification"]
import demo_blocks_v2 as demo
import eval_edges_v3_photos as october
import eval_letter_L as letter
import reconstruct_mountain as mountain
import tactile.reconstruct_v3 as rv3
import tactile.reconstruct_v4 as rv4
import tactile.reconstruct_v5 as rv5
import tactile.segment_edges as edges
import views_reconstruction_v5_v2 as views

out = "report/figures"
videos = os.path.expanduser("~/Desktop/Lab Immersion II/material_identification")
ink, grey, light = "#1a1a1a", "#6b6a66", "#dddcd6"
blue, orange, green, yellow = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 7.5,
                     "axes.titlesize": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
                     "legend.fontsize": 6.5, "axes.edgecolor": grey, "axes.linewidth": 0.6, "text.color": ink,
                     "axes.labelcolor": ink, "xtick.color": grey, "ytick.color": grey, "savefig.dpi": 300})


def clean(ax):
    """Light grid and no top or right border."""
    ax.grid(color=light, lw=0.5)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def tag(ax, text, title="", pad=3):
    """Panel letter and title, left aligned."""
    ax.set_title(f"({text}) {title}", loc="left", pad=pad)


def square(path, side=700, at=(0.5, 0.5)):
    """Square crop of a photo around a relative position."""
    img = Image.open(path).convert("RGB")
    w, h = img.size
    s = min(w, h)
    x, y = int((w - s) * at[0]), int((h - s) * at[1])
    return np.asarray(img.crop((x, y, x + s, y + s)).resize((side, side), Image.LANCZOS))


def save(fig, name):
    """Write the figure as PDF and PNG."""
    fig.savefig(f"{out}/{name}.pdf", metadata={"CreationDate": None})
    fig.savefig(f"{out}/{name}.png")
    plt.close(fig)


def overview():
    """Sensor, demo design and photos of the real blocks."""
    width, height, top, cell = 6.5, 3.62, 2.18, 1.065
    fig = plt.figure(figsize=(width, height))
    sensor = Image.open("report/photos/sensor.png").convert("RGB")
    design = Image.open("report/photos/demo_design.png").convert("RGB").crop((60, 40, 1140, 1063))
    x = 0
    for k, (img, title) in enumerate(((sensor, "the sensor, assembled and open"), (design, "design of the demo"))):
        w = top * img.size[0] / img.size[1]
        x = 0 if k == 0 else width - w
        ax = fig.add_axes((x / width, (height - 0.18 - top) / height, w / width, top / height))
        ax.imshow(img)
        ax.set_axis_off()
        tag(ax, "ab"[k], title)
    blocks = [("1", "block1", "3D reconstruction", (0.5, 0.2)), ("2", "block2", "material\nidentification", (0.5, 0.5)), ("3", "block3", "stiffness", (0.5, 0.9)),
              ("5", "block5", "temperature", (0.5, 0.1)), ("7", "block7", "shape and\n3D reconstruction", (0.95, 0.5)), ("9", "block9", "shape", (0.5, 0.5))]
    gap = (width - 6 * cell) / 5
    for k, (number, name, what, at) in enumerate(blocks):
        ax = fig.add_axes((k * (cell + gap) / width, 0.0, cell / width, cell / height))
        ax.imshow(square(f"report/photos/{name}.jpg", at=at))
        ax.text(0.1, 0.9, number, transform=ax.transAxes, ha="center", va="center", fontsize=7, fontweight="bold",
                bbox={"boxstyle": "circle,pad=0.22", "fc": "white", "ec": ink, "lw": 0.7})
        ax.text(0.5, 0.05, what, transform=ax.transAxes, ha="center", va="bottom", fontsize=7,
                bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "none", "alpha": 0.9})
        ax.set_axis_off()
        if k == 0:
            tag(ax, "c", "the real blocks and what the skin reads on each")
    save(fig, "fig1_overview")


def signals():
    """One press from the two photos to the 3D reconstruction."""
    folder = "data/raw/depth_stars"
    with open(f"{folder}/log_sheet.csv", newline="", encoding="utf-8") as fh:
        row = next(r for r in csv.DictReader(fh) if r["star"] == "S2" and r["angle_deg"] == "0" and r["depth_mm"] == "3.5")
    before, pressed = (os.path.join(folder, row[k]) for k in ("ref_file", "file"))
    rec = rv5.reconstruct(before, pressed, rv3.StretchCalibration(rv3.calib_csv, exclude="S2"))
    x, y, half = where = views.spot(rec)
    edge, info = edges.edge_map(before, pressed)
    px, n = rec["px_per_mm"], rec["n"]
    box = tuple(slice(int(n / 2 + (c - half) * px), int(n / 2 + (c + half) * px)) for c in (y, x))
    extent = (-half, half, half, -half)
    height, side = 1.68, 0.193
    fig = plt.figure(figsize=(6.5, height))
    axes = [fig.add_axes((0.001 + k * (side + 0.006), 0.15, side, side * 6.5 / height)) for k in range(4)]
    for ax, path in zip(axes, (before, pressed)):
        ax.imshow(views.close_up(path, rec, where), extent=extent)
    maps = [None] * 4
    maps[2] = axes[2].imshow(100 * rec["stretch_fine"][box], cmap="RdBu_r", vmin=-9, vmax=9, extent=extent)
    maps[3] = axes[3].imshow(edge[box], cmap="magma", vmin=0, vmax=0.8, extent=extent)
    g, m = views.mask_close_up(rec, where)
    axes[2].contour(g, g, m, levels=[0.5], colors=ink, linewidths=0.9)
    titles = ("before", "pressed 3.5 mm", "stripe stretch", "contrast loss")
    for k, (ax, title) in enumerate(zip(axes, titles)):
        tag(ax, "abcd"[k], title)
        ax.set_xticks([])
        ax.set_yticks([])
        if maps[k] is not None:
            bar = fig.colorbar(maps[k], cax=fig.add_axes((0.001 + k * (side + 0.006), 0.095, side, 0.03)), orientation="horizontal",
                               ticks=([-9, 0, 9], [0, 0.4, 0.8])[k - 2])
            bar.ax.set_xticklabels((["−9 %", "0", "+9 %"], ["0", "0.4", "0.8"])[k - 2])
            bar.ax.tick_params(length=0, pad=1, labelsize=6)
            bar.outline.set_visible(False)
            for label, side_text in zip(bar.ax.get_xticklabels(), ("left", "center", "right")):
                label.set_ha(side_text)
    axes[0].plot([-half + 1.5, -half + 6.5], [half - 1.5] * 2, color="white", lw=3.2, solid_capstyle="butt")
    axes[0].text(-half + 4, half - 2.4, "5 mm", color="white", ha="center", va="bottom", fontsize=7, fontweight="bold")
    ax = fig.add_axes((0.797, 0.05, 0.205, 0.9), projection="3d")
    rv4.surface(ax, rec, rec["depth_mm"], "", 15)
    ax.view_init(elev=42, azim=-65)
    ax.set_axis_off()
    ax.set_box_aspect((1, 1, 0.34), zoom=1.12)
    fig.text(0.803, 0.913, "(e) 3D reconstruction", fontsize=7.5)
    save(fig, "fig2_signals")


def upright(fused, mask, quarter, pxmm, half=24):
    """Centre a fused shape in a square window and turn it upright."""
    ys, xs = np.nonzero(mask)
    cy, cx, r = (ys.min() + ys.max()) // 2, (xs.min() + xs.max()) // 2, int(half * pxmm)
    return [np.rot90(np.pad(q, r)[cy:cy + 2 * r, cx:cx + 2 * r], quarter) for q in (fused, mask)]


def letter_shots():
    """Edge maps of the six photos of the letter L."""
    points = {}
    for r in csv.DictReader(open(letter.outlines)):
        points.setdefault(int(r["angle_deg"]), []).append((float(r["x_px"]), float(r["y_px"])))
    rows = list(csv.DictReader(open(f"{letter.photos}/photos.csv")))
    return [(r, np.array(points[int(r["angle_deg"])])) for r in rows]


def shapes():
    """Shapes read from six angles and comparison with the earlier methods."""
    names = [("E", "M shape", 1), ("P", "P shape", 0), ("F", "F shape", 0)]
    jobs = [(s, f) for _, s, _ in names for f in sorted(os.listdir(os.path.join(october.e3.raw, s)))]
    with Pool(6) as pool:
        shots = [x for x in pool.map(october.photo, jobs, chunksize=2) if x]
        groups = [[x for x in shots if x["shape"] == s] for _, s, _ in names] + [pool.map(letter.photo, letter_shots())]
        fused = pool.map(october.fused, groups, chunksize=1)
    panels = [upright(f, m, q, g[0]["pxmm"]) for (_, f, m), g, q in zip(fused, groups, (1, 0, 0, 2))]
    for paw in ("p1", "p2"):
        d = np.load(f"results/paws/masks/{paw}_shape.npz")
        parts, plate = d["parts"], d["plate"].astype(bool)
        contact = plate & (parts == 0) if plate.any() else parts > 0
        both = upright(d["fused"], plate if plate.any() else parts > 0, 2, float(d["px_per_mm"]), 27)
        panels.append([both[0], upright(d["fused"], contact | (plate if plate.any() else contact), 2, float(d["px_per_mm"]), 27)[1]
                       if not plate.any() else upright(contact.astype(float), plate, 2, float(d["px_per_mm"]), 27)[0] > 0.5])
    fig = plt.figure(figsize=(6.5, 1.82))
    w, h = 0.098, 0.098 * 6.5 / 1.82
    for j, (lines, shape) in enumerate(panels):
        for i, (img, cmap) in enumerate(((lines, "magma"), (shape, ListedColormap(["#f3f2ee", "#d2322d"])))):
            ax = fig.add_axes((0.002 + j * (w + 0.004), 0.565 - i * (h + 0.125), w, h))
            ax.imshow(img, cmap=cmap, vmin=0, vmax=0.8 if i == 0 else 1)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.spines[:].set_visible(False)
            if j == 0:
                tag(ax, "ab"[i], ("edge lines, six angles joined", "shape read by the skin")[i], 2)
    old = pd.read_csv(october.old)
    new = pd.read_csv("results/segmentation_edges/results.csv")
    first = "footprint"
    series = [("original code", old[old["method"] == first], "#b5b4ad", "o"),
              ("stripe shift, 6 angles", old[old["method"] == "fused"], blue, "s"),
              ("edge lines, 6 angles", new[new["method"] == "edges x6"], orange, "D")]
    table = pd.DataFrame({name: 100 * d.groupby("shape")["dice"].mean() for name, d, _, _ in series})
    table.loc["L"] = [np.nan, np.nan, 100 * pd.read_csv("results/letter_L/results.csv").query("method == 'edges x6'")["dice"].mean()]
    table = table.sort_values(series[2][0])
    ax = fig.add_axes((0.752, 0.175, 0.237, 0.615))
    for y, (_, r) in enumerate(table.iterrows()):
        ax.plot([r.min(), r.max()], [y, y], color=light, lw=1.4, zorder=1)
    for name, _, color, marker in series:
        ax.scatter(table[name], range(len(table)), color=color, marker=marker, s=14, zorder=3, label=name, edgecolor="white", linewidth=0.4)
    labels = {"M shape": "E", "F shape": "F", "P shape": "P"}
    ax.set_yticks(range(len(table)), [labels.get(s, s) for s in table.index])
    ax.set_xlim(20, 102)
    ax.set_xlabel("Dice (%)", labelpad=1)
    clean(ax)
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.33, 0.97), ncol=1, handletextpad=0.1, labelspacing=0.15, borderpad=0)
    fig.text(0.632, 0.925, "(c)", fontsize=7.5)
    save(fig, "fig3_shape")
    print(table.round(1), table.mean().round(1))


def relief():
    """Mountain pieces, reconstruction, and depth and force against the test stand."""
    stars = pd.read_csv("results/depth_stars/predictions.csv")
    hill = pd.read_csv("results/mountain/photos.csv")
    hill = hill[~hill["beyond_calibration"].astype(bool)]
    fig = plt.figure(figsize=(6.5, 1.95))
    ax = fig.add_axes((0.0, 0.21, 0.2, 0.2 * 6.5 / 1.95))
    ax.imshow(square("report/photos/six_pieces.jpg"))
    ax.set_axis_off()
    tag(ax, "a", "the six pieces")
    d = np.load("results/mountain/mountain.npz")
    z, low = mountain.solid(d["height_mm"])
    touched = mountain.ndi.binary_dilation(~np.isnan(d["height_mm"]), iterations=1)
    rgb = LightSource(azdeg=315, altdeg=42).shade(z, cmap=mountain.cmap, vert_exag=2.5, blend_mode="overlay")
    rgb[~touched] = matplotlib.colors.to_rgba("#e7e6df")
    ax = fig.add_axes((0.2, 0.0, 0.335, 0.92), projection="3d")
    ax.set_facecolor("none")
    xx, yy = np.meshgrid(d["x_mm"], d["y_mm"])
    ax.plot_surface(xx, -yy, z, facecolors=rgb, rstride=1, cstride=1, linewidth=0, antialiased=False, shade=False, rasterized=True)
    ax.set_box_aspect((1, 1, 2 * (z.max() - low) / np.ptp(d["x_mm"])), zoom=1.36)
    ax.view_init(elev=36, azim=-62)
    ax.set_axis_off()
    fig.text(0.222, 0.921, "(b) 3D reconstruction by touch", fontsize=7.5)
    pairs = [("c", "depth", "mm", "depth_mm", "depth_pred_other_stars", "depth_sensor_mm", 4.4),
             ("d", "force", "N", "force_N", "force_pred_other_stars", "force_sensor_N", 85)]
    for k, (name, what, unit, true, star_pred, hill_pred, top) in enumerate(pairs):
        ax = fig.add_axes((0.595 + k * 0.223, 0.185, 0.175, 0.7))
        ax.plot([0, top], [0, top], color=grey, lw=0.7, ls=(0, (4, 3)))
        ax.scatter(stars[true], stars[star_pred], s=9, color=blue, marker="o", edgecolor="white", linewidth=0.3, label="stars", zorder=3)
        ax.scatter(hill[true], hill[hill_pred], s=10, color=orange, marker="^", edgecolor="white", linewidth=0.3, label="mountain", zorder=3)
        ax.set(xlim=(0, top), ylim=(0, top))
        ax.set_xlabel(f"test stand ({unit})", labelpad=1)
        ax.set_ylabel(f"skin ({unit})", labelpad=1)
        ticks = [0, 1, 2, 3, 4] if k == 0 else [0, 20, 40, 60, 80]
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set(xlim=(0, top), ylim=(0, top))
        clean(ax)
        tag(ax, name, what)
        if k == 0:
            ax.legend(frameon=False, loc="upper left", handletextpad=0.1, borderpad=0.1, labelspacing=0.2)
        for label, t, p in (("stars", stars[true], stars[star_pred]), ("mountain", hill[true], hill[hill_pred])):
            print(what, label, len(t), round(float((p - t).abs().mean()), 3))
    save(fig, "fig4_relief")


def silicone_mountain(ax):
    """Back half of the mountain of block 1, green where the hard silicone is and white where the soft one is."""
    d = np.load("results/mountain/mountain.npz")
    z, x, y = d["height_mm"], d["x_mm"], d["y_mm"]
    low = float(np.nanmin(z))
    height = mountain.ndi.gaussian_filter(np.where(np.isnan(z), low, z), 1.6)
    height = np.where(mountain.ndi.binary_dilation(~np.isnan(z), iterations=2), height, low)
    half = y <= 0
    height = mountain.ndi.zoom(height[half], 2, order=1)
    x, yb = np.linspace(x[0], x[-1], height.shape[1]), np.linspace(y[half][0], 0.0, height.shape[0])
    split, floor = 1.75, low - 2.0
    w = np.clip((height - split) / 0.12 + 0.5, 0, 1)[..., None]
    col = (1 - w) * np.array(matplotlib.colors.to_rgb(demo.green)) + w * np.array(matplotlib.colors.to_rgb("#f4f3ee"))
    rgb = LightSource(azdeg=300, altdeg=45).shade_rgb(col, height, vert_exag=4.4, blend_mode="soft")
    x2, y2 = np.meshgrid(x, -yb)
    ax.set_facecolor("none")
    ax.plot_surface(x2, y2, height, facecolors=rgb, rstride=1, cstride=1, linewidth=0, antialiased=False, shade=False,
                    rasterized=True)
    cut = height[-1]
    for lo, hi, c in ((np.full_like(cut, floor), np.minimum(cut, split), demo.green), (np.minimum(cut, split), cut, "#f4f3ee")):
        v = [(a, 0.0, b) for a, b in zip(x, hi)] + [(a, 0.0, b) for a, b in zip(x[::-1], lo[::-1])]
        ax.add_collection3d(Poly3DCollection([v], facecolor=c, edgecolor="none"))
    for line in (cut, np.where(cut > split, split, np.nan), np.full_like(cut, floor)):
        ax.plot(x, np.zeros_like(x), line, color=ink, lw=0.5)
    ax.set(xlim=(x[0], x[-1]), ylim=(0, 52), zlim=(floor, height.max()))
    ax.set_box_aspect((2, 1, 2.0 * (height.max() - floor) / 52), zoom=1.45)
    ax.view_init(elev=30, azim=-72)
    ax.set_axis_off()


def paws():
    """Shape and 3D reconstruction of the two bear paws."""
    fig = plt.figure(figsize=(6.5, 1.8))
    shown = {"p1": 0, "p2": 180}
    for k, (piece, angle) in enumerate(shown.items()):
        m = np.load(f"results/paws_3d/maps/{piece}_{angle:03d}deg.npz")
        pxmm, n = float(m["px_per_mm"]), m["height_mm"].shape[0]
        cy, cx = mountain.ndi.center_of_mass(m["contact"] | m["plate"])
        shift = (int(round(n / 2 - cy)), int(round(n / 2 - cx)))
        img, parts, plate, height = (np.roll(m[key], shift, (0, 1)) for key in ("img", "parts", "plate", "height_mm"))
        ax = fig.add_axes((k * 0.5, 0.0, 0.2, 0.2 * 6.5 / 1.8 * 0.88))
        edges.draw(ax, img, parts, plate, pxmm, "", 27)
        ax.set_xticks([])
        ax.set_yticks([])
        what = "paw cut into a disc" if piece == "p1" else "raised paw"
        fig.text(k * 0.5, 0.93, f"({'eg'[k]}) {piece}, {what}, shape", fontsize=7.5)
        fig.text(k * 0.5 + 0.255, 0.93, f"({'fh'[k]}) {piece}, 3D reconstruction", fontsize=7.5)
        r = int(27 * pxmm)
        sl = slice(n // 2 - r, n // 2 + r)
        z = height[sl, sl][::2, ::2]
        axis = (np.arange(z.shape[0]) - z.shape[0] / 2) * 2 / pxmm
        xx, yy = np.meshgrid(axis, axis)
        rgb = LightSource(azdeg=315, altdeg=45).shade(z, cmap=mountain.cmap, vmin=-0.5, vmax=z.max() + 0.5,
                                                      vert_exag=3, blend_mode="overlay")
        ax = fig.add_axes((k * 0.5 + 0.2, -0.1, 0.3, 1.08), projection="3d")
        ax.set_facecolor("none")
        ax.plot_surface(xx, -yy, z, facecolors=rgb, rstride=1, cstride=1, linewidth=0, antialiased=False, shade=False,
                        rasterized=True)
        ax.set_box_aspect((1, 1, 0.25), zoom=1.3)
        ax.view_init(elev=48, azim=-62)
        ax.set_axis_off()
    save(fig, "fig4_paws")


def stiffness():
    """Cylinders, their signal on the skin and the stiffness recovered."""
    skin = pd.read_csv("results/stiffness_v2/pieces_on_skin.csv")
    index = pd.read_csv("results/stiffness_identification_v2/indices.csv").set_index("piece")
    style = {"P1": ("green", "#4f9d1f", "o"), "P3": ("pink", "#c23f66", "^"), "P4": ("white", "#8d8c85", "D")}
    fig = plt.figure(figsize=(6.5, 1.75))
    ax = fig.add_axes((0.0, 0.37, 0.315, 0.52))
    img = Image.open("report/photos/cylinders.jpg").convert("RGB")
    w, h = img.size
    ax.imshow(img.crop((int(0.05 * w), int(0.1 * h), int(0.95 * w), int(0.95 * h))), aspect="auto")
    ax.set_axis_off()
    tag(ax, "a", "silicone cylinders on the demo base")
    for x, p in ((0.17, "P1"), (0.5, "P4"), (0.83, "P3")):
        fig.text(0.315 * x, 0.30, f"{style[p][0]} ({p})", ha="center", fontsize=7, color=style[p][1], fontweight="bold")
        fig.text(0.315 * x, 0.205, f"{index.loc[p, 'true_k']:.1f} N/mm", ha="center", fontsize=7)
    ax = fig.add_axes((0.30, 0.13, 0.45, 0.86), projection="3d", computed_zorder=False)
    silicone_mountain(ax)
    real = {p: index.loc[p, "true_k"] for p in (demo.hard, demo.soft)}
    read = {p: index.loc[p, "k_estimated"] for p in (demo.hard, demo.soft)}
    fig.text(0.335, 0.905, "(b) block 3, silicone mountain", fontsize=7.5)
    fig.text(0.345, 0.10, f"green, hard: {read[demo.hard]:.1f} N/mm read, {real[demo.hard]:.1f} real", fontsize=6.5, color="#2f7a46")
    fig.text(0.345, 0.02, f"white, soft: {read[demo.soft]:.1f} N/mm read, {real[demo.soft]:.1f} real", fontsize=6.5, color=ink)
    ax = fig.add_axes((0.735, 0.19, 0.255, 0.7))
    ax.plot([3, 45], [3, 45], color=grey, lw=0.7, ls=(0, (4, 3)))
    for p, (name, color, marker) in style.items():
        x, y = index.loc[p, "true_k"], index.loc[p, "k_estimated"]
        ax.scatter(x, y, color=color, marker=marker, s=30, edgecolor="white", linewidth=0.5, zorder=3)
        ax.annotate(f"{name} {index.loc[p, 'k_error_pct']:+.0f}%".replace("-", "−"), (x, y), xytext={"P1": (0, -13), "P3": (3, 8), "P4": (7, -11)}[p],
                    textcoords="offset points", fontsize=7, color=color, ha={"P1": "center", "P3": "center", "P4": "left"}[p])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ticks = [5, 10, 20, 40]
    ax.set_xticks(ticks, ticks)
    ax.set_yticks(ticks, ticks)
    ax.minorticks_off()
    ax.set(xlim=(3.6, 46), ylim=(3.6, 46))
    ax.set_xlabel("cylinder alone (N/mm)", labelpad=1)
    ax.set_ylabel("read on the skin (N/mm)", labelpad=1)
    clean(ax)
    tag(ax, "c", "stiffness")
    save(fig, "fig5_stiffness")


def thermal():
    """Skin colour against temperature and material identification."""
    im = demo.im
    log = pd.read_csv(im.log_path, dtype=str).fillna("")
    features = pd.read_csv(f"{im.out}/features.csv")
    reference = np.median(np.vstack([im.ring_rgb(pd.read_csv(os.path.join(im.curves_dir, im.stem_of(r) + ".csv"))) for _, r in log.iterrows()]), axis=0)
    pick = [("metal_control_roomT", "control"), ("metal_skin40C_r4", "1m30"), ("glass_skin40C_r1", "1m30"), ("wood_skin40C_r4", "1m30"), ("metal_skin40C_r4", "before")]
    files = {im.stem_of(r): r["file"] for _, r in log.iterrows()}
    fig = plt.figure(figsize=(6.5, 2.75))
    w = 0.118
    for j, (stem, moment) in enumerate(pick):
        curve = im.load_curve(stem, reference)
        f = features[features["stem"] == stem].iloc[0]
        _, temperature, (a, _), _ = next(v for v in im.ir_windows(f, curve["t"][-1]) if v[0] == moment)
        t = {"control": 30.0, "before": max(a - 0.35, 0.1), "1m30": a - 0.15}[moment]
        ax = fig.add_axes((0.03 + j * (w + 0.076), 0.645, w, w * 6.5 / 2.75))
        photo = demo.frame(videos, files[stem], t)
        n = photo.shape[0]
        yy, xx = np.mgrid[:n, :n]
        photo[np.hypot(yy - n / 2, xx - n / 2) > n / 2 - 1] = 255
        ax.imshow(photo)
        ax.set_axis_off()
        ax.text(0.5, -0.06, f"{temperature:.1f} °C", transform=ax.transAxes, ha="center", va="top", fontsize=7.5)
    fig.text(0.004, 0.955, "(a) the skin at five temperatures", fontsize=7.5)
    readings = pd.read_csv("results/demo_v2/temperature_colours.csv")
    ax = fig.add_axes((0.062, 0.125, 0.255, 0.365))
    ax.axvspan(24, 33, color="#f0efe9", zorder=0)
    ax.scatter(readings["T_IR"], readings["L_dark"], color=np.clip(readings[["dark_R", "dark_G", "dark_B"]].to_numpy() / 255, 0, 1),
               s=15, edgecolor=ink, linewidth=0.4, zorder=3)
    ax.text(28.5, 19.3, "colour follows\ntemperature", ha="center", va="bottom", fontsize=6.3, color=grey)
    ax.set(xlim=(20, 42), ylim=(18, 50))
    ax.set_xlabel("skin temperature, IR gun (°C)", labelpad=1)
    ax.set_ylabel("lightness L*", labelpad=1)
    clean(ax)
    tag(ax, "b", "colour against temperature")
    ax = fig.add_axes((0.415, 0.125, 0.255, 0.365))
    trial = features[features["kind"] == "trial"]
    look = {"metal": (blue, "o"), "glass": (green, "s"), "silicone": (yellow, "^"), "wood": (orange, "D")}
    for m, (color, marker) in look.items():
        q = trial[trial["material"] == m]
        ax.scatter(q["L_end"], q["db_end"], color=color, marker=marker, s=17, edgecolor="white", linewidth=0.4, zorder=3, label=m)
    ax.legend(frameon=False, loc="lower right", handletextpad=0.1, borderpad=0.1, labelspacing=0.2)
    ax.set_xlabel("lightness L* after 85 s", labelpad=1)
    ax.set_ylabel("change of b* (blue < 0)", labelpad=1)
    clean(ax)
    tag(ax, "c", "16 contacts, 4 materials")
    needed = pd.read_csv(f"{im.out}/time_needed.csv")
    ax = fig.add_axes((0.765, 0.125, 0.225, 0.365))
    for column, color, name in (("wood or metal", orange, "wood or metal"), ("all, glass = silicone", ink, "all, glass = silicone")):
        ax.plot(needed["t_s"], 100 * needed[column] / needed[column + " n"], color=color, lw=1.3, label=name)
    ax.set(xlim=(0, 92), ylim=(0, 105))
    ax.set_xlabel("time in the video (s)", labelpad=1)
    ax.set_ylabel("correct (%)", labelpad=1)
    ax.legend(frameon=False, loc="lower right", borderpad=0.1, labelspacing=0.2, handlelength=1.2)
    clean(ax)
    tag(ax, "d", "contact time needed")
    save(fig, "fig6_thermal")


if __name__ == "__main__":
    os.makedirs(out, exist_ok=True)
    chosen = sys.argv[1:] or ["overview", "signals", "shapes", "relief", "paws", "stiffness", "thermal"]
    for name in chosen:
        globals()[name]()
