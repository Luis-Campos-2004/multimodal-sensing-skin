import itertools
import os
import sys

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import convex_hull_image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import tactile.segment_edges as se
import tactile.strain_map as sm

stretch_frac = 0.30
stretch_min = 0.004
close_mm = 1.0
open_mm = 0.6
min_piece_frac = 0.10
flat_reach = ((1.0, 0.0), (1.5, 1.5), (2.0, 3.7), (2.5, 4.6), (3.0, 5.3), (3.5, 5.5), (4.5, 6.5))
first_mm = 1.0
smooth_mm = 0.6
relief_step = 4


def measure(ref_path, def_path, edges=False):
    """Stretch of one press, with the edge lines if asked."""
    m = sm.measure(ref_path, def_path)
    fl = m["fields"]
    out = {"stretch": m["stretch_fine"], "peak": m["peak"], "integral": m["integral"], "inside": fl["inside"],
           "period": fl["period"], "px_per_mm": fl["px_per_mm"], "n": fl["n"]}
    if edges:
        out["edge"] = np.clip(se.lines_only(se.edge_map(ref_path, def_path)[0], fl["period"]), 0, 0.6).astype(np.float32)
    return out


def rays(angle):
    """Unit vectors along the two cuts of a base piece."""
    t = np.radians(angle)
    u = np.array([np.cos(t), np.sin(t)])
    return u, np.array([-u[1], u[0]])


def find_corner(edge, pxmm, max_tilt=20, length_mm=24.0):
    """Corner (x, y) in px and direction in degrees of the two perpendicular cuts with the strongest edge lines."""
    distances = np.arange(2 * pxmm, length_mm * pxmm, 2.0)

    def score(x, y, angle):
        """Strength of the weaker of the two cuts."""
        return np.minimum(*[ndi.map_coordinates(edge, [y[..., None] + w[1] * distances,
                                                       x[..., None] + w[0] * distances], order=1,
                                                mode="constant").mean(-1) for w in rays(angle)])
    n = edge.shape[0]
    ys, xs = np.mgrid[int(.13 * n):int(.87 * n):6, int(.13 * n):int(.87 * n):6].astype(float)
    best = (-1.0,)
    for quarter, tilt in itertools.product(range(4), range(-max_tilt, max_tilt + 1, 2)):
        s = score(xs, ys, 90 * quarter + tilt)
        i = np.unravel_index(s.argmax(), s.shape)
        best = max(best, (float(s[i]), xs[i], ys[i], float(90 * quarter + tilt)))
    for step, turn in ((3, 1.0), (1, 0.5)):
        _, x0, y0, a0 = best
        dy, dx = np.mgrid[-3:4, -3:4] * float(step)
        for k in range(-3, 4):
            s = score(x0 + dx, y0 + dy, a0 + k * turn)
            i = np.unravel_index(s.argmax(), s.shape)
            best = max(best, (float(s[i]), x0 + dx[i], y0 + dy[i], a0 + k * turn))
    return {"x": best[1], "y": best[2], "angle": best[3], "strength": best[0]}


def quadrant(corner, n, pxmm):
    """Coordinates (mm) along the two cuts, from the corner."""
    yy, xx = np.mgrid[:n, :n]
    u, v = rays(corner["angle"])
    x, y = (xx - corner["x"]) / pxmm, (yy - corner["y"]) / pxmm
    return x * u[0] + y * u[1], x * v[0] + y * v[1]


def contact_region(m, corner=None):
    """Area of the skin touched in one press."""
    pxmm, n = m["px_per_mm"], m["n"]
    seen = (m["stretch"] > max(stretch_min, stretch_frac * m["peak"])) & m["inside"]
    close, opening = max(1, int(round(close_mm * pxmm))), max(1, int(round(open_mm * pxmm)))
    if corner is None:
        region = ndi.binary_fill_holes(ndi.binary_closing(seen, iterations=close))
    else:
        u, v = quadrant(corner, n, pxmm)
        piece = (u > 0) & (v > 0)
        seen = ndi.binary_closing(seen & piece, iterations=close) & piece
        reach = [np.percentile(a[seen & (b < 2.5)], 97) if (seen & (b < 2.5)).sum() > 50 else 0.0
                 for a, b in ((u, v), (v, u))]
        wall = ((v <= 0) & (v > -1) & (u > -1) & (u < reach[0])) | ((u <= 0) & (u > -1) & (v > -1) & (v < reach[1]))
        region = ndi.binary_fill_holes(seen | wall) & piece
        region |= fill_to_corner(region, u, v) & piece
    region = ndi.binary_opening(region, iterations=opening)
    lab, k = ndi.label(region)
    if k == 0:
        return region
    size = ndi.sum(region, lab, range(1, k + 1))
    return np.isin(lab, 1 + np.nonzero(size >= min_piece_frac * size.max())[0])


def fill_to_corner(region, u, v, max_gap_mm=32.0):
    """The corner is the middle of the mountain, where the next level stands."""
    ang = np.degrees(np.arctan2(v, u))
    r = np.hypot(u, v)
    bins = np.clip((ang / 2).astype(int), 0, 44)
    first = np.full(45, np.inf)
    ok = region & (ang >= 0) & (ang < 90)
    for k in range(45):
        s = r[ok & (bins == k)]
        if s.size > 30:
            first[k] = np.percentile(s, 2)
    first = np.where(first < max_gap_mm, first, np.nan)
    if np.isnan(first).all():
        return np.zeros_like(region)
    good = ~np.isnan(first)
    first = np.interp(np.arange(45), np.flatnonzero(good), first[good])
    return (r < first[bins] + 0.5) & (ang >= 0) & (ang < 90)


def apparent_relief(regions, depths, piece):
    """Height (mm below the top) from the nested contours; NaN below the deepest one."""
    h = np.full(piece.shape, np.nan)
    inner = regions[0]
    h[inner] = -depths[0] / 2
    nested = [inner]
    for k in range(1, len(depths)):
        outer = inner | regions[k]
        band = outer & ~inner
        if band.any():
            a = ndi.distance_transform_edt(~inner)
            rest = piece & ~outer
            b = ndi.distance_transform_edt(~rest) if rest.any() else np.full(piece.shape, 1.0)
            h[band] = -(depths[k - 1] + (depths[k] - depths[k - 1]) * (a / (a + b))[band])
        inner = outer
        nested.append(outer)
    return h, nested


def beyond_flat(nested, depths, piece, pxmm):
    """Where the contact goes further than a flat piece with the same first contact could."""
    k0 = max([k for k, d in enumerate(depths) if d <= first_mm], default=0)
    start = nested[k0]
    if not start.any():
        return np.zeros_like(piece)
    away = ndi.distance_transform_edt(~convex_hull_image(start)) / pxmm
    out = np.zeros_like(piece)
    for r, d in zip(nested[k0 + 1:], depths[k0 + 1:]):
        out |= r & (away > np.interp(d, *zip(*flat_reach)))
    return out


def reconstruct(series, corner=None):
    """series = [(depth_mm, measure(...))], any order. Relief on the RELIEF_STEP grid."""
    series = sorted(series, key=lambda s: s[0])
    m0 = series[0][1]
    n, pxmm = m0["n"], m0["px_per_mm"]
    full = [contact_region(m, corner) for _, m in series]
    q = relief_step
    piece = np.ones((n, n), bool)
    if corner is not None:
        u, v = quadrant(corner, n, pxmm)
        piece = (u > 0) & (v > 0)
    small = [r[q // 2::q, q // 2::q] for r in full]
    piece_s, depths = piece[q // 2::q, q // 2::q], [d for d, _ in series]
    h, nested = apparent_relief(small, depths, piece_s)
    sure = beyond_flat(nested, depths, piece_s, pxmm / q)
    ok = ~np.isnan(h)
    s = smooth_mm * pxmm / q
    w = cv2.GaussianBlur(ok.astype(np.float32), (0, 0), s)
    h = np.where(ok, cv2.GaussianBlur(np.where(ok, h, 0).astype(np.float32), (0, 0), s) / np.maximum(w, 1e-6), np.nan)
    inside = [float((a & b).sum() / max(a.sum(), 1)) for a, b in zip(small, small[1:])]
    return {"height": h, "depths": depths, "regions": full, "nested": nested, "nesting": inside, "corner": corner,
            "sure": sure, "beyond_flat": float(sure.sum() / max(nested[-1].sum(), 1)),
            "px_per_mm": pxmm / q, "n": h.shape[0], "piece": piece_s,
            "areas_mm2": [float(r.sum() / pxmm ** 2) for r in full]}
