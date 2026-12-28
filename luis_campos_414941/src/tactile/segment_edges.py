ref_image = ""
def_image = ""
output_path = "output/segment_edges"
close_t = 0.35
scale_pct = 98.0
seed_h = 0.03
line_threshold = 0.22
line_pct = 40
closed_pct = 5
closed_threshold = 0.12
fused = (0.14, 0.04)
min_part_mm2 = 12.0
border_t = 3.0
smooth_mm = 0.35
window_mm = 30.0

import argparse
import os
import sys

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import h_minima
from skimage.segmentation import watershed

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import tactile.reconstruct_v5 as rv5
import tactile.strain_map as sm


def disk(r):
    """Round footprint for the morphology."""
    r = max(1, int(round(r)))
    yy, xx = np.ogrid[-r:r + 1, -r:r + 1]
    return (yy ** 2 + xx ** 2) <= r ** 2


def edge_map(ref_path, def_path):
    """Edge lines of one photo (0-1.5, fading to 0 at the end of the membrane) and its geometry."""
    fl = sm.phase_difference(ref_path, def_path)
    t = fl["period"]
    drop = rv5.amplitude_drop(ref_path, def_path, t)
    inside = ndi.binary_erosion(fl["membrane"], iterations=int(round(border_t * t)))
    edge = np.clip(drop / max(float(np.percentile(drop[inside], scale_pct)), 1e-6), 0, 1.5)
    edge = ndi.grey_closing(edge, footprint=disk(close_t * t))
    edge = cv2.GaussianBlur(edge.astype(np.float32), (0, 0), 0.12 * t)
    return edge * cv2.GaussianBlur(inside.astype(np.float32), (0, 0), 0.4 * t), fl


def turn(im, angle, dx=0.0, dy=0.0, nearest=False):
    """Rotate about the centre (degrees, counter-clockwise) and then shift (px)."""
    h, w = im.shape
    m = cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), angle, 1)
    m[:, 2] += (dx, dy)
    return cv2.warpAffine(im, m, (w, h), flags=cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR)


def turn_back(im, angle, dx, dy, nearest=False):
    """Inverse of turn()."""
    h, w = im.shape
    m = cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), angle, 1)
    m[:, 2] += (dx, dy)
    return cv2.warpAffine(im, m, (w, h),
                          flags=(cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR) | cv2.WARP_INVERSE_MAP)


def lines_only(edge, period):
    """Keep the thin lines and remove the slow background."""
    return edge - cv2.GaussianBlur(edge, (0, 0), 0.8 * period)


def best_shift(a, b):
    """Normalised correlation of b on a at its best shift: (score, dx, dy)."""
    a, b = a - a.mean(), b - b.mean()
    c = np.fft.irfft2(np.fft.rfft2(a) * np.conj(np.fft.rfft2(b)), a.shape)
    dy, dx = [(k + s // 2) % s - s // 2 for k, s in zip(np.unravel_index(c.argmax(), c.shape), a.shape)]
    return float(c.max() / np.sqrt((a ** 2).sum() * (b ** 2).sum())), dx, dy


def align(target, moving, angles):
    """Best (score, angle, dx, dy) that puts `moving` on `target`, over the angles given."""
    return max(((s, a, dx, dy) for a in angles for s, dx, dy in [best_shift(target, turn(moving, a))]),
               key=lambda t: t[0])


def fuse(edges, nominal, period, start=0, rounds=(1.5, 0.5, 0.25)):
    """Average of the edge maps of one piece, all turned onto photo `start`."""
    lines = [lines_only(e, period) for e in edges]
    tries = {}
    for sign in (1, -1):
        guess = [sign * (a - nominal[start]) for a in nominal]
        tries[sign] = [align(lines[start], line, [g + d for d in range(-15, 16, 3)]) for line, g in zip(lines, guess)]
    sign = max(tries, key=lambda s: sum(p[0] for p in tries[s]))
    pose = tries[sign]
    for step in rounds:
        for k in range(len(lines)):
            others = np.mean([turn(lines[j], *pose[j][1:]) for j in range(len(lines)) if j != k], axis=0)
            pose[k] = align(others, lines[k], [pose[k][1] + d * step for d in range(-4, 5)])
    return np.mean([turn(e, *p[1:]) for e, p in zip(edges, pose)], axis=0), pose, sign


def recognise(edge, library, period, coarse=6.0):
    """Which library shape this photo shows, at what angle and where, best match first."""
    out = []
    small = lambda m: cv2.resize(m, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    lines = lines_only(edge, period)
    for name, fused in library.items():
        f = lines_only(fused, period)
        g = align(small(f), small(lines), np.arange(0, 360, coarse))
        for step in (2.0, 0.5):
            g = align(f, lines, [g[1] + d * step for d in range(-3, 4)])
        out.append((g[0], name, (g[1] + 180) % 360 - 180, g[2], g[3]))
    return sorted(out, key=lambda t: -t[0])


def merge_regions(ws, edge, background, min_line):
    """Merge neighbours, weakest shared border first."""
    border, level = {}, {}
    size = {k: int(v) for k, v in enumerate(np.bincount(ws.ravel())) if v}
    for k in size:
        level[k] = float(np.median(edge[ws == k]))
    for dy, dx in ((0, 1), (1, 0)):
        a, b = ws[:ws.shape[0] - dy, :ws.shape[1] - dx], ws[dy:, dx:]
        e = np.maximum(edge[:ws.shape[0] - dy, :ws.shape[1] - dx], edge[dy:, dx:])
        d = a != b
        for i, j, v in zip(a[d].tolist(), b[d].tolist(), e[d].tolist()):
            for p, q in ((i, j), (j, i)):
                border.setdefault(p, {}).setdefault(q, []).append(v)
    strength = lambda i, j: np.percentile(border[i][j], line_pct) - max(level[i], level[j])
    todo = {(i, j): strength(i, j) for i in border for j in border[i] if i < j}
    owner = np.arange(ws.max() + 1)
    while todo:
        (i, j) = min(todo, key=todo.get)
        if todo[(i, j)] >= min_line:
            break
        keep, gone = (j, i) if j == background or (i != background and size[j] > size[i]) else (i, j)
        level[keep] = (size[keep] * level[keep] + size[gone] * level[gone]) / (size[keep] + size[gone])
        size[keep] += size[gone]
        owner[owner == gone] = keep
        for k, v in border.pop(gone).items():
            del border[k][gone]
            if k != keep:
                border[keep][k] = border[k][keep] = border[keep].get(k, []) + v
        todo = {k: v for k, v in todo.items() if gone not in k and keep not in k}
        todo.update({(min(keep, k), max(keep, k)): strength(keep, k) for k in border[keep]})
    return owner[ws]


def regions(edge, pxmm, usable, limits=None):
    """Closed regions of an edge map."""
    n = edge.shape[0]
    min_line, min_closed = limits or (line_threshold, closed_threshold)
    half = lambda m: cv2.resize(m.astype(np.float32), (n // 2, n // 2), interpolation=cv2.INTER_AREA)
    out = half(~usable) > 0.5
    land = np.where(out, 0.0, half(edge))
    markers, nm = ndi.label(h_minima(land.astype(np.float64), seed_h).astype(bool) & ~out, np.ones((3, 3)))
    markers[out] = nm + 1
    ws = merge_regions(watershed(land, markers), land, nm + 1, min_line)
    found = []
    for r in [r for r in np.unique(ws) if r != nm + 1]:
        m = ws == r
        if m.sum() * 4 / pxmm ** 2 < min_part_mm2:
            continue
        ring = ndi.binary_dilation(m, iterations=1) & ~ndi.binary_erosion(m, iterations=1)
        if np.percentile(land[ring], closed_pct) - np.median(land[m]) >= min_closed:
            found.append((m, ndi.binary_fill_holes(m)))
    parts, plate, k = np.zeros((n, n), np.int32), np.zeros((n, n), bool), 0
    for i, (m, filled) in enumerate(found):
        holds = any(filled[o].mean() > 0.8 for j, (o, _) in enumerate(found) if j != i)
        big = cv2.resize((filled if holds else m).astype(np.float32), (n, n))
        big = cv2.GaussianBlur(big, (0, 0), smooth_mm * pxmm) > 0.5
        if holds:
            plate |= big
        else:
            k += 1
            parts[big] = k
    return parts, plate


def contact_mask(parts, plate):
    """What presses the skin."""
    return plate ^ (parts > 0)


def areas(parts, pxmm):
    """Area of each part in mm2."""
    return [float((parts == k).sum() / pxmm ** 2) for k in range(1, int(parts.max()) + 1)]


def segment(ref_path, def_path):
    """One photo on its own, no library."""
    edge, fl = edge_map(ref_path, def_path)
    usable = ndi.binary_erosion(fl["membrane"], iterations=int(round(border_t * fl["period"])))
    parts, plate = regions(edge, fl["px_per_mm"], usable)
    return {"parts": parts, "n_parts": int(parts.max()), "plate": plate, "edge": edge, "fields": fl,
            "n": fl["n"], "px_per_mm": fl["px_per_mm"], "deformed": fl["def"],
            "areas_mm2": areas(parts, fl["px_per_mm"])}


def draw(ax, img, parts, plate, pxmm, title="", half_mm=window_mm, cmap="gray", lim=None):
    """Photo or map with the outlines: orange = parts, blue = plate."""
    n = img.shape[0]
    r = min(int(half_mm * pxmm), n // 2)
    c, g = slice(n // 2 - r, n // 2 + r), (np.arange(2 * r) - r) / pxmm
    lo, hi = lim or np.percentile(img[c, c], [2, 90])
    ax.imshow(img[c, c], cmap=cmap, vmin=lo, vmax=hi, extent=[g[0], g[-1], g[-1], g[0]])
    if plate is not None and plate.any():
        ax.contour(g, g, plate[c, c].astype(float), [0.5], colors="#2a78d6", linewidths=1.8)
    for k in range(1, int(parts.max()) + 1):
        ax.contour(g, g, (parts == k)[c, c].astype(float), [0.5], colors="#eb6834", linewidths=2)
    ax.set_title(title, fontsize=10)
    ax.tick_params(labelsize=7)


def main():
    """Segment one photo pair from the command line."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reference", default=ref_image)
    ap.add_argument("--deformed", default=def_image)
    ap.add_argument("-o", "--out", default=output_path)
    ap.add_argument("--no-show", action="store_true")
    a = ap.parse_args()
    if not (a.reference and a.deformed):
        ap.error("--reference and --deformed are needed")
    import matplotlib
    if a.no_show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    res = segment(a.reference, a.deformed)
    os.makedirs(a.out, exist_ok=True)
    stem = os.path.splitext(os.path.basename(a.deformed))[0]
    cv2.imwrite(os.path.join(a.out, stem + "_mask.png"), ((res["parts"] > 0) * 255).astype(np.uint8))
    print(f"{res['n_parts']} part(s): " + ", ".join(f"{x:.0f}" for x in res["areas_mm2"]) + " mm2"
          + ("  | on a plate" if res["plate"].any() else ""))
    ax = plt.subplots(1, 2, figsize=(11, 5.4))[1]
    draw(ax[0], res["edge"], res["parts"], res["plate"], res["px_per_mm"], "edge lines", cmap="magma", lim=(0, 1.2))
    draw(ax[1], res["deformed"], res["parts"], res["plate"], res["px_per_mm"], f"{res['n_parts']} part(s)")
    plt.suptitle(stem)
    plt.tight_layout()
    plt.savefig(os.path.join(a.out, stem + "_outline.png"), dpi=110)
    if not a.no_show:
        plt.show()


if __name__ == "__main__":
    main()
