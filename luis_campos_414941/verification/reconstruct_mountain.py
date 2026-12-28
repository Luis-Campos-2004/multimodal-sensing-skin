import argparse
import csv
import itertools
import os
import struct
import sys
from multiprocessing import Pool

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LightSource, LinearSegmentedColormap
from scipy import ndimage as ndi

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, "..", "src"))
import tactile.reconstruct_v3 as rv3
import tactile.reconstruct_v6 as v6

root, stars, cyl, out = "data/raw/mountain", "data/raw/depth_stars", "data/raw/stiffness_pieces", "results/mountain"
base = {"B1": 180.0, "B2": 270.0, "B4": 0.0, "B3": 90.0}
pieces = ["B1", "B2", "B3", "B4", "M", "P"]
flat = ["S1", "S2", "S4", "cylinder P1", "cylinder P2"]
duplicate = ("B4", 1.5)
half, grid_step = 52.0, 0.5
plateau_mm = 1.0
ink, surface = "#0b0b0b", "#fcfcfb"


def rows_of(folder, keep):
    """Rows of a log sheet that have a photo."""
    with open(os.path.join(folder, "log_sheet.csv"), newline="", encoding="utf-8") as fh:
        return [r for r in csv.DictReader(fh) if r["file"] and r["depth_mm"] and keep(r)]


def job(a):
    """Measure one press."""
    name, r, folder, edges = a
    m = v6.measure(os.path.join(folder, r["ref_file"]), os.path.join(folder, r["file"]), edges)
    force = 0.5 * (float(r["force_lo_N"]) + float(r["force_hi_N"]))
    return name, float(r["depth_mm"]), force, r["file"], m


def measure_all(workers):
    """Measure every press of the mountain and of the flat objects."""
    jobs = [(r["piece"], r, root, r["piece"] in base) for r in rows_of(root, lambda r: True)]
    jobs += [(r["star"], r, stars, False) for r in rows_of(stars, lambda r: r["angle_deg"] == "0" and r["repeat"] == "1")]
    jobs += [("cylinder " + r["piece"], r, cyl, False) for r in rows_of(
        cyl, lambda r: r["piece"] in ("P1", "P2") and r["repeat"] == "1" and float(r["depth_mm"]) <= 3.5)]
    with Pool(workers) as pool:
        return pool.map(job, jobs, chunksize=2)


def grid():
    """Coordinates of the mountain grid in mm."""
    a = np.arange(-half, half + grid_step / 2, grid_step)
    return np.meshgrid(a, a)


def sample(h, pxmm, x0, y0, turn, x, y):
    """Map h (image grid) on the mountain grid: piece point (x0, y0) px goes to (0, 0), turned by `turn` degrees."""
    t = np.radians(turn)
    xi = (x * np.cos(t) + y * np.sin(t)) * pxmm + x0
    yi = (-x * np.sin(t) + y * np.cos(t)) * pxmm + y0
    known = ~np.isnan(h)
    w = ndi.map_coordinates(known.astype(float), [yi, xi], order=1, mode="constant")
    v = ndi.map_coordinates(np.where(known, h, 0.0), [yi, xi], order=1, mode="constant")
    return np.where(w > 0.5, v / np.maximum(w, 1e-6), np.nan)


def corner_small(rec):
    """Corner of a base piece on the relief grid."""
    q = v6.relief_step
    return (rec["corner"]["x"] - q / 2) / q, (rec["corner"]["y"] - q / 2) / q


def place_base(recs, x, y, order=("B1", "B2", "B4", "B3")):
    """order = the piece put in each quadrant: back-left, back-right, front-right, front-left."""
    out = {}
    for p, target in zip(order, (180.0, 270.0, 0.0, 90.0)):
        r = recs[p]
        x0, y0 = corner_small(r)
        turn = target - r["corner"]["angle"]
        h = sample(r["height"], r["px_per_mm"], x0, y0, turn, x, y)
        own = {180.0: (x <= 0) & (y <= 0), 270.0: (x >= 0) & (y <= 0), 0.0: (x >= 0) & (y >= 0), 90.0: (x <= 0) & (y >= 0)}[target]
        top = sample(np.where(flat_top(r), 1.0, np.nan), r["px_per_mm"], x0, y0, turn, x, y) > 0.5
        out[p] = {"h": np.where(own, h, np.nan), "top": top & own, "turn": (turn + 180) % 360 - 180}
    return out


def flat_top(rec):
    """Part of a piece touched within the first millimetre."""
    k = max(i for i, d in enumerate(rec["depths"]) if d <= plateau_mm)
    return rec["nested"][k]


def profiles(rec, inset=1.5, length=44.0):
    """Height along the two cuts of a base piece, `inset` mm inside."""
    x0, y0 = corner_small(rec)
    u, v = v6.rays(rec["corner"]["angle"])
    s = np.arange(1.0, length, 0.5)
    h, pxmm = np.where(np.isnan(rec["height"]), np.nan, rec["height"]), rec["px_per_mm"]
    out = []
    for a, b in ((u, v), (v, u)):
        x, y = x0 + (a[0] * s + b[0] * inset) * pxmm, y0 + (a[1] * s + b[1] * inset) * pxmm
        ok = (x > 0) & (y > 0) & (x < h.shape[1] - 1) & (y < h.shape[0] - 1)
        p = np.full(s.size, np.nan)
        p[ok] = h[np.round(y[ok]).astype(int), np.round(x[ok]).astype(int)]
        out.append(p)
    return s, out[0], out[1]


def seam_error(recs, order):
    """Mean |height difference| along the 4 cuts."""
    err = []
    for a, b in zip(order, order[1:] + order[:1]):
        _, _, pa = profiles(recs[a])
        _, pb, _ = profiles(recs[b])
        da, db = -recs[a]["depths"][-1], -recs[b]["depths"][-1]
        use = ~(np.isnan(pa) & np.isnan(pb))
        err.append(np.abs(np.where(np.isnan(pa), da, pa) - np.where(np.isnan(pb), db, pb))[use])
    return float(np.mean(np.concatenate(err))), [float(e.mean()) for e in err]


def sdf(mask):
    """Distance to the outline, positive inside."""
    return ndi.distance_transform_edt(mask) - ndi.distance_transform_edt(~mask)


def fit_outline(moving, pxmm, target, grid_x, grid_y, turn=None, free=0):
    """Position and angle that best put one outline on another."""
    target_map = np.clip(sdf(target) * grid_step, -12, 12)
    near = ndi.binary_dilation(target, iterations=int(12 / grid_step))
    moving_map = np.clip(sdf(moving) / pxmm, -12, 12)
    cy, cx = ndi.center_of_mass(moving)
    ty, tx = ndi.center_of_mass(target)
    gx, gy = grid_x[0, int(round(tx))], grid_y[int(round(ty)), 0]

    def score(dx, dy, turn):
        """Agreement of the two distance maps at one position."""
        t = np.radians(turn)
        x, y = grid_x - gx - dx, grid_y - gy - dy
        v = ndi.map_coordinates(moving_map, [(-x * np.sin(t) + y * np.cos(t)) * pxmm + cy, (x * np.cos(t) + y * np.sin(t)) * pxmm + cx],
                                order=1, mode="constant", cval=-12)
        return float(np.corrcoef(v[near], target_map[near])[0, 1])
    shifts = [(dx, dy) for dx in (-6, -3, 0, 3, 6) for dy in (-6, -3, 0, 3, 6)]
    by_angle = {a: max((score(dx, dy, a), dx, dy) for dx, dy in shifts) for a in range(-180, 180, 10)}
    if turn is None:
        a0 = max(by_angle, key=lambda a: by_angle[a][0])
        best = (*by_angle[a0], float(a0))
    else:
        best = max((*max((score(dx, dy, a), dx, dy) for dx, dy in shifts), a) for a in np.arange(turn - free, turn + free + 1, 5.0))
    for step, da in ((2, 4), (1, 2), (0.5, 1)):
        da = 0 if turn is not None and free == 0 else da
        best = max((score(best[1] + i * step, best[2] + j * step, best[3] + k * da), best[1] + i * step,
                    best[2] + j * step, best[3] + k * da) for i, j, k in itertools.product((-1, 0, 1), repeat=3))
    _, dx, dy, turn = best
    t = np.radians(turn)
    px, py = gx + dx, gy + dy
    x0 = cx - (px * np.cos(t) + py * np.sin(t)) * pxmm
    y0 = cy - (-px * np.sin(t) + py * np.cos(t)) * pxmm
    return {"score": best[0], "by_angle": {a: v[0] for a, v in by_angle.items()}, "turn": turn, "x0": x0, "y0": y0}


def iou(a, b):
    """IoU of two masks."""
    return float((a & b).sum() / max((a | b).sum(), 1))


def assemble(recs, heights, m_turn=None):
    """Join the six pieces into the mountain."""
    x, y = grid()
    base = place_base(recs, x, y)
    z, level = np.full(x.shape, np.nan), np.full(x.shape, -1)
    top = np.zeros(x.shape, bool)
    for p, b in base.items():
        shift = np.nanmedian(np.where(b["top"], b["h"], np.nan))
        hh = np.where(b["top"], 0.0, np.minimum(b["h"] - shift, 0.0))
        ok = ~np.isnan(b["h"])
        z[ok], level[ok] = hh[ok], 0
        top |= b["top"]
    top = ndi.binary_fill_holes(ndi.binary_closing(top, iterations=int(1.5 / grid_step)))
    z[top & np.isnan(z)] = 0.0
    z[top] = 0.0
    turns = np.array([b["turn"] for b in base.values()])
    arrow = float(np.mean(turns[np.abs(turns - np.median(turns)) < 30])) if m_turn is None else -m_turn
    fits, floor = {}, 0.0
    under = top
    for k, p in enumerate(("M", "P"), 1):
        r = recs[p]
        f = fit_outline(r["nested"][-1], r["px_per_mm"], under, x, y, arrow, 0 if p == "M" else 30)
        put = lambda m: sample(np.where(m, 1.0, np.nan), r["px_per_mm"], f["x0"], f["y0"], f["turn"], x, y) > 0.5
        h = sample(r["height"], r["px_per_mm"], f["x0"], f["y0"], f["turn"], x, y)
        foot, plateau = put(r["nested"][-1]), put(flat_top(r))
        f.update(foot=foot, iou=iou(foot, under), foot_mm2=float(foot.sum() * grid_step ** 2), under_mm2=float(under.sum() * grid_step ** 2))
        fits[p] = f
        piece_height = heights[p]
        if p == "M":
            shift = np.nanmedian(np.where(plateau, h, np.nan))
            h = np.where(plateau, 0.0, np.minimum(h - shift, 0.0))
        zp = floor + piece_height + h
        ok = ~np.isnan(zp)
        z[ok], level[ok] = np.maximum(zp, floor)[ok], k
        floor += piece_height
        under = plateau
    return {"X": x, "Y": y, "z": z, "level": level, "base": base, "top": top, "fits": fits}


def solid(z):
    """Surface for the figures and the STL: untouched ground is put at the lowest height read."""
    low = float(np.nanmin(z))
    f = np.where(np.isnan(z), low, z)
    known = ~np.isnan(z)
    s = ndi.gaussian_filter(f, 0.8 / grid_step)
    return np.where(ndi.binary_dilation(known, iterations=2), s, low), low


def write_stl(path, x, y, z, floor):
    """Closed binary STL (mm), y up towards the back of the mountain."""
    n, m = z.shape
    p = np.stack([x, -y, z - floor + 2.0], -1)
    q = p.copy()
    q[..., 2] = 0.0
    tri = []

    def quad(a, b, c, d):
        """Add two triangles for a four-sided face."""
        tri.append(np.stack([a, b, c], 1))
        tri.append(np.stack([a, c, d], 1))
    f = lambda a, i, j: a[i, j].reshape(-1, 3)
    i, j = slice(0, n - 1), slice(0, m - 1)
    i1, j1 = slice(1, n), slice(1, m)
    quad(f(p, i, j), f(p, i1, j), f(p, i1, j1), f(p, i, j1))
    quad(f(q, i, j), f(q, i, j1), f(q, i1, j1), f(q, i1, j))
    for a, b in ((p[0], q[0]), (p[-1][::-1], q[-1][::-1]), (p[:, 0][::-1], q[:, 0][::-1]), (p[:, -1], q[:, -1])):
        quad(a[:-1], a[1:], b[1:], b[:-1])
    t = np.concatenate(tri).astype("<f4")
    nrm = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9)
    rec = np.zeros(len(t), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec["n"], rec["v"] = nrm, t
    with open(path, "wb") as fh:
        fh.write(b"mountain from the tactile skin".ljust(80, b" ") + struct.pack("<I", len(t)) + rec.tobytes())


cmap = LinearSegmentedColormap.from_list("mountain", ["#3f6b4f", "#6f9463", "#a9b27a", "#b99a6b", "#8f7358", "#a89c93", "#ffffff"])
ground = "#e7e6df"


def fig_photos(path):
    """The photos as taken: reference and deepest press of every piece."""
    rows = rows_of(root, lambda r: True)
    fig, axes = plt.subplots(2, 6, figsize=(21, 7.4), facecolor=surface, layout="constrained")
    for j, p in enumerate(pieces):
        last = max((r for r in rows if r["piece"] == p), key=lambda r: float(r["depth_mm"]))
        for a, f, t in ((axes[0, j], last["ref_file"], f"{p}: reference"),
                        (axes[1, j], last["file"], f"{p}: {last['depth_mm']} mm, {last['force_written'].replace(' N', '')} N")):
            img = plt.imread(os.path.join(root, f))
            h, w = img.shape[:2]
            a.imshow(img[:, (w - h) // 2:(w + h) // 2])
            a.set_title(t, fontsize=11)
            a.set_axis_off()
    fig.savefig(path, dpi=80, facecolor=surface)
    plt.close(fig)


def fig_series(data, recs, path):
    """Every press: stretch of the skin and the edge of the contact taken from it."""
    cols = 9
    fig, axes = plt.subplots(6, cols, figsize=(2.5 * cols, 15.6), facecolor=surface, layout="constrained")
    for a in axes.ravel():
        a.set_axis_off()
    for i, p in enumerate(pieces):
        r = recs[p]
        meas = {d: (f, m) for q, d, f, _, m in data if q == p}
        for d, region in zip(r["depths"], r["regions"]):
            a, (f, m) = axes[i, int(round(2 * d)) - 1], meas[d]
            lim = 1.6 * m["peak"]
            a.imshow(np.where(m["inside"], m["stretch"], np.nan), cmap="RdBu_r", vmin=-lim, vmax=lim)
            if region.any():
                a.contour(region.astype(float), [0.5], colors=ink, linewidths=1.5)
            a.set_title(f"{p}  {d:.1f} mm, {f:.1f} N", fontsize=10)
    fig.savefig(path, dpi=75, facecolor=surface)
    plt.close(fig)


def fig_pieces(recs, path):
    """Figure of the relief of each piece."""
    fig, axes = plt.subplots(2, 6, figsize=(24, 8.6), facecolor=surface, layout="constrained")
    for j, p in enumerate(pieces):
        r = recs[p]
        n, px = r["n"], r["px_per_mm"]
        ext = [-n / 2 / px, n / 2 / px, n / 2 / px, -n / 2 / px]
        m = r["deepest"]
        lim = 1.6 * m["peak"]
        a = axes[0, j]
        a.imshow(np.where(m["inside"], m["stretch"], np.nan), cmap="RdBu_r", vmin=-lim, vmax=lim, extent=ext)
        a.set_title(f"{p}: stretch at {r['depths'][-1]:.1f} mm", fontsize=11)
        a = axes[1, j]
        im = a.imshow(r["height"], cmap=cmap, vmin=-5.0, vmax=0.8, extent=ext)
        g = (np.arange(n) + 0.5 - n / 2) / px
        for k, c in enumerate(r["nested"]):
            a.contour(g, g, c.astype(float), [0.5], colors=ink, linewidths=0.9)
        a.set_title(f"{p}: relief from {len(r['depths'])} contour lines", fontsize=11)
        for a in axes[:, j]:
            a.set_xlim(-46, 46)
            a.set_ylim(46, -46)
            a.tick_params(labelsize=7)
            if r["corner"]:
                c = r["corner"]
                x, y = (c["x"] - 384) / (px * v6.relief_step), (c["y"] - 384) / (px * v6.relief_step)
                for w in v6.rays(c["angle"]):
                    a.plot([x, x + 44 * w[0]], [y, y + 44 * w[1]], color="#e34948", lw=1.2, ls=(0, (4, 3)))
    fig.colorbar(im, ax=axes[1], shrink=0.85, label="mm below the top of the piece")
    fig.suptitle("The six pieces: every black line is the edge of the contact on one photo, 0.5 mm deeper each time "
                 "(red: cuts of the base found by the code)", fontsize=13)
    fig.savefig(path, dpi=90, facecolor=surface)
    plt.close(fig)


def fig_plan(mountain, path):
    """Figure of the mountain seen from above."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 7), facecolor=surface, layout="constrained")
    grid_x, grid_y, z = mountain["X"], mountain["Y"], mountain["z"]
    ext = [-half, half, half, -half]
    im = axes[0].imshow(z, cmap=cmap, extent=ext)
    axes[0].contour(grid_x, grid_y, np.where(np.isnan(z), np.nanmin(z) - 1, z), levels=np.arange(np.floor(np.nanmin(z)), np.nanmax(z), 0.5),
                    colors=ink, linewidths=0.5)
    fig.colorbar(im, ax=axes[0], shrink=0.8, label="height (mm), 0 = flat top of the base")
    axes[0].set_title("Map of the whole mountain, contour every 0.5 mm", fontsize=11)
    a = axes[1]
    a.imshow(np.where(mountain["top"], 1.0, np.nan), cmap="Blues", vmin=0, vmax=2.5, extent=ext)
    for p, c in (("M", "#eb6834"), ("P", "#e34948")):
        a.contour(grid_x, grid_y, mountain["fits"][p]["foot"].astype(float), [0.5], colors=c, linewidths=2)
    for p, (x, y) in {"B1": (-40, -40), "B2": (40, -40), "B3": (-40, 40), "B4": (40, 40)}.items():
        a.text(x, y, p, ha="center", va="center", fontsize=14, color=ink)
        a.contour(grid_x, grid_y, (~np.isnan(mountain["base"][p]["h"])).astype(float), [0.5], colors="#2a78d6", linewidths=1)
    a.set_title("How the pieces go together: blue = base (filled: flat top), orange = M, red = P", fontsize=11)
    for a in axes:
        a.axhline(0, color=ink, lw=0.5, ls=":")
        a.axvline(0, color=ink, lw=0.5, ls=":")
        a.set_xlabel("x (mm)")
        a.set_ylabel("y (mm), back of the mountain on top")
    fig.savefig(path, dpi=100, facecolor=surface)
    plt.close(fig)


def fig_3d(a, path, exaggerate=2.0):
    """Figure of the mountain in 3-D."""
    z, low = solid(a["z"])
    touched = ndi.binary_dilation(~np.isnan(a["z"]), iterations=1)
    rgb = LightSource(azdeg=315, altdeg=42).shade(z, cmap=cmap, vert_exag=2.5, blend_mode="overlay")
    rgb[~touched] = matplotlib.colors.to_rgba(ground)
    fig = plt.figure(figsize=(17, 7.4), facecolor=surface)
    for k, (el, az) in enumerate(((36, -62), (22, 35)), 1):
        ax = fig.add_subplot(1, 2, k, projection="3d")
        ax.plot_surface(a["X"], -a["Y"], z, facecolors=rgb, rstride=1, cstride=1, linewidth=0, antialiased=False, shade=False)
        ax.set_box_aspect((1, 1, exaggerate * (z.max() - low) / (2 * half)), zoom=1.2)
        ax.view_init(elev=el, azim=az)
        ax.set_xlabel("x (mm)", fontsize=8)
        ax.set_ylabel("y (mm)", fontsize=8)
        ax.set_zlabel("mm", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.set_facecolor(surface)
        for w in (ax.xaxis, ax.yaxis, ax.zaxis):
            w.set_pane_color((1, 1, 1, 0))
            w._axinfo["grid"]["color"] = "#e1e0d9"
    fig.suptitle(f"The mountain, rebuilt from the touch of its 6 pieces (heights drawn x{exaggerate:g}; grey = not touched)", fontsize=13)
    fig.subplots_adjust(left=0.01, right=0.98, top=0.94, bottom=0.03, wspace=0.02)
    fig.savefig(path, dpi=120, facecolor=surface)
    plt.close(fig)


def fig_checks(recs, photos, seams, path):
    """Figure of the checks of the reconstruction."""
    fig, axes = plt.subplots(1, 4, figsize=(23, 5.4), facecolor=surface, layout="constrained")
    a = axes[0]
    for p in flat:
        r = recs[p]
        k = max(i for i, d in enumerate(r["depths"]) if d <= 1.0)
        a.plot(r["depths"][k:], np.array(r["areas_mm2"][k:]) / r["areas_mm2"][k], color="#9a9992", lw=1.6)
        a.annotate(p, (r["depths"][-1], r["areas_mm2"][-1] / r["areas_mm2"][k]), fontsize=8, color="#52514e", xytext=(3, 0), textcoords="offset points", va="center")
    for p in pieces:
        r = recs[p]
        k = max(i for i, d in enumerate(r["depths"]) if d <= 1.0)
        a.plot(r["depths"][k:], np.array(r["areas_mm2"][k:]) / r["areas_mm2"][k], color="#eb6834", lw=2)
        a.annotate(p, (r["depths"][-1], r["areas_mm2"][-1] / r["areas_mm2"][k]), fontsize=9, color=ink, xytext=(3, 0), textcoords="offset points", va="center")
    a.set(xlabel="pressed (mm)", ylabel="contact area / area at 1 mm", title="Contact growth: flat pieces (grey), mountain (orange)")
    for a, t, s, lab in ((axes[1], "depth_mm", "depth_sensor_mm", "depth (mm)"), (axes[2], "force_N", "force_sensor_N", "force (N)")):
        hi = 1.08 * max(max(r[t], r[s]) for r in photos)
        a.plot([0, hi], [0, hi], color="#52514e", lw=1, ls=(0, (4, 3)))
        for b, c, label in ((False, "#2a78d6", "inside the calibration"), (True, "#c9c8c1", "outside it")):
            q = [r for r in photos if r["beyond_calibration"] == b]
            a.scatter([r[t] for r in q], [r[s] for r in q], color=c, edgecolor=surface, s=46, label=label, zorder=3)
        a.set(xlabel=f"MARK-10 {lab}", ylabel=f"skin {lab}", title=f"{lab.split(' ')[0].capitalize()} read by the skin, calibrated on the stars only", xlim=(0, hi), ylim=(0, hi))
        a.legend(frameon=False, fontsize=9)
    a = axes[3]
    e = [s[0] for s in seams]
    a.barh(range(len(e)), e, color=["#eb6834" if s[2] else "#c9c8c1" for s in seams])
    a.set_yticks(range(len(e)), [" → ".join(s[1]) for s in seams], fontsize=9)
    a.invert_yaxis()
    a.set(xlabel="mean height step along the cuts (mm)", title="Seams: the labelled order (orange) against the others")
    for a in axes:
        a.grid(color="#e1e0d9", lw=0.7)
        a.set_axisbelow(True)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
    fig.savefig(path, dpi=100, facecolor=surface)
    plt.close(fig)


def main():
    """Rebuild the mountain and write the results."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=out)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--m-turn", type=float, default=None, help="how much M was turned on the MARK-10 (degrees, clockwise)")
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "figures"), exist_ok=True)
    data = measure_all(a.workers)
    cal = rv3.StretchCalibration()
    photos = [{"piece": p, "depth_mm": d, "force_N": f, "depth_sensor_mm": cal.depth(m["peak"]),
               "force_sensor_N": cal.force(m["integral"]), "peak_stretch": m["peak"], "stretch_integral_mm2": m["integral"],
               "beyond_calibration": cal.beyond(m["peak"], m["integral"]), "file": file}
              for p, d, f, file, m in data if p in pieces and (p, d) != duplicate]
    recs = {}
    for p in pieces + flat + ["S3"]:
        ser = sorted([(d, m) for q, d, _, _, m in data if q == p and (p, d) != duplicate], key=lambda s: s[0])
        corner = None
        if p in base:
            corner = v6.find_corner(np.mean([m["edge"] for d, m in ser if d >= 2], axis=0), ser[0][1]["px_per_mm"])
        recs[p] = {**v6.reconstruct(ser, corner), "deepest": ser[-1][1]}

    with open(os.path.join(root, "pieces.csv"), newline="", encoding="utf-8") as fh:
        given = {r["piece"]: r["height_mm"].strip() for r in csv.DictReader(fh)}
    heights = {p: float(given[p]) if given.get(p) else recs[p]["depths"][-1] for p in ("M", "P")}
    mountain = assemble(recs, heights, a.m_turn)

    ours = ("B1", "B2", "B4", "B3")
    orders = [("B1",) + o for o in itertools.permutations(("B2", "B3", "B4"))]
    seams = sorted([(seam_error(recs, o)[0], o, o == ours) for o in orders], key=lambda s: s[0])
    each = seam_error(recs, ours)[1]

    fd = os.path.join(a.out, "figures")
    fig_photos(os.path.join(fd, "photos.png"))
    fig_series(data, recs, os.path.join(fd, "series.png"))
    fig_pieces(recs, os.path.join(fd, "pieces.png"))
    fig_plan(mountain, os.path.join(fd, "map.png"))
    fig_3d(mountain, os.path.join(fd, "mountain_3d.png"))
    fig_checks(recs, photos, seams, os.path.join(fd, "checks.png"))
    z, low = solid(mountain["z"])
    write_stl(os.path.join(a.out, "mountain.stl"), mountain["X"], mountain["Y"], z, low)
    np.savez_compressed(os.path.join(a.out, "mountain.npz"), x_mm=mountain["X"][0], y_mm=mountain["Y"][:, 0], height_mm=mountain["z"], level=mountain["level"])
    with open(os.path.join(a.out, "photos.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(photos[0]))
        w.writeheader()
        w.writerows([{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for r in photos])

    with open(os.path.join(a.out, "contours.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["piece", "depth_mm", "contact_mm2"])
        w.writerows([p, d, round(x, 1)] for p in pieces + flat for d, x in zip(recs[p]["depths"], recs[p]["areas_mm2"]))

    mae = lambda rs, t, s: np.mean([abs(r[t] - r[s]) for r in rs])
    inn = [r for r in photos if not r["beyond_calibration"]]
    grow = lambda r: r["areas_mm2"][-1] / r["areas_mm2"][max(i for i, d in enumerate(r["depths"]) if d <= 1.0)]
    assumed = [p for p in ("M", "P") if not given.get(p)]
    lines = ["# Mountain: 3-D reconstruction from the 6 pieces", "",
         "There is no CAD of the mountain on this computer, so the shape was not compared with the real one. The checks below are the ones possible without it.", "",
         f"- Assembled mountain: {np.nanmax(mountain['z']) - np.nanmin(mountain['z']):.1f} mm between the lowest point read and the peak."]
    if assumed:
        lines.append(f"- **The height of {' and '.join(assumed)} is still to be measured** (`data/raw/mountain/pieces.csv`). While it is empty, each piece enters with the "
                 "depth it was pressed (" + ", ".join(f"{p} {heights[p]:.1f} mm" for p in assumed) + "), which is the least it can have.")
    lines += ["", "## Pieces", "",
          "| piece | photos | contact at 1 mm -> at the end (mm²) | grows | nested contours (%) | sure relief (% of area) | turned on the MARK-10 (°) |", "|---|---|---|---|---|---|---|"]
    for p in pieces:
        r = recs[p]
        k = max(i for i, d in enumerate(r["depths"]) if d <= 1.0)
        t = mountain["base"][p]["turn"] if p in base else mountain["fits"][p]["turn"]
        lines.append(f"| {p} | {len(r['depths'])} | {r['areas_mm2'][k]:.0f} → {r['areas_mm2'][-1]:.0f} | {grow(r):.2f}× | {100 * np.mean(r['nesting']):.1f} | "
                 f"{100 * r['beyond_flat']:.0f} | {-t:+.0f} |")
    lines += ["", "Control, the same code on flat pieces:", "", "| flat piece | contact at 1 mm -> at the end (mm²) | grows | sure relief (%) |", "|---|---|---|---|"]
    for p in flat:
        r = recs[p]
        k = max(i for i, d in enumerate(r["depths"]) if d <= 1.0)
        lines.append(f"| {p} | {r['areas_mm2'][k]:.0f} → {r['areas_mm2'][-1]:.0f} | {grow(r):.2f}× | {100 * r['beyond_flat']:.0f} |")
    lines += ["", "\"Sure relief\" = contact that reaches further than any flat piece did. In the rest of the area, a slope and a vertical wall give the same signal. "
          "(S2 has thin ridges; it is not known whether it is really flat.)", "",
          "## Depth and force read by the skin (calibration made on the stars only)", "", "| | photos | mean depth error (mm) | mean force error (N) |", "|---|---|---|---|",
          f"| inside the calibration | {len(inn)} | {mae(inn, 'depth_mm', 'depth_sensor_mm'):.2f} | {mae(inn, 'force_N', 'force_sensor_N'):.1f} |"]
    for p in pieces:
        q = [r for r in inn if r["piece"] == p]
        lines.append(f"| — {p} | {len(q)} | {mae(q, 'depth_mm', 'depth_sensor_mm'):.2f} | {mae(q, 'force_N', 'force_sensor_N'):.1f} |")
    lines += ["", f"{len(photos) - len(inn)} photos are beyond the calibration (more stretch than with the stars); there the reading cannot be trusted and the force is stuck near 79 N.", "",
          "## Seams of the base", "",
          f"Mean step along the 4 cuts: **{seams[[s[2] for s in seams].index(True)][0]:.2f} mm** (" + ", ".join(f"{x}–{y} {e:.2f}" for x, y, e in zip(ours, ours[1:] + ours[:1], each)) + ").", "",
          "| order of the pieces around the centre | mean step (mm) |", "|---|---|"]
    lines += [f"| {' → '.join(o)}{' (the labelled one)' if t else ''} | {'**' if t else ''}{e:.2f}{'**' if t else ''} |" for e, o, t in seams]
    fm, fp = mountain["fits"]["M"], mountain["fits"]["P"]
    best = lambda f: max(f["by_angle"], key=f["by_angle"].get)
    rel = (-best(fp) + fm["turn"] + 180) % 360 - 180
    foot = recs["P"]["areas_mm2"][-1]
    lines += ["", "## Fit of the levels", "",
          f"- **P on M:** the base of P at the deepest press is {foot:.0f} mm² and the flat top of M, measured on other photos, is {fp['under_mm2']:.0f} mm². "
          f"Searching all angles, the best is {rel:+.0f}° from the arrow of M (similarity {max(fp['by_angle'].values()):.2f}, against {min(fp['by_angle'].values()):.2f} at the worst angle; "
          f"turned by 180° it would give {fp['by_angle'][(best(fp) + 360) % 360 - 180]:.2f}, because the ridge is almost symmetric).",
          f"- **M on the base:** the top of the base ({fm['under_mm2']:.0f} mm²) is almost round and does not fix the angle of M: the similarity only goes from {min(fm['by_angle'].values()):.2f} to {max(fm['by_angle'].values()):.2f}. "
          f"The arrow was used ({-fm['turn']:+.0f}°, like the base pieces that followed it; similarity {fm['score']:.2f}). From the outline alone, the best would be {-best(fm):+.0f}°. "
          "**To be confirmed with a photo of the assembled mountain from above**; to change it: `--m-turn`."]
    lines += ["", "Figures: `figures/mountain_3d.png`, `figures/map.png`, `figures/pieces.png`, `figures/checks.png`. 3-D model: `mountain.stl` (real scale)."]
    with open(os.path.join(a.out, "summary.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
