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
import segment_photos_v2 as sp
import tactile.detect_shape as ds
import tactile.reconstruct_v3 as rv3
import tactile.reconstruct_v5 as rv5
import tactile.segment_edges as se

root, out = "data/raw/paws", "results/paws"
pieces = {"p1": "paw cut into a disc", "p2": "raised paw"}
methods = ["Liam tight", "contact mode (15 %)", "v5 outline", "edge lines, no library"]
n = se.sm.frame
surface, ink = "#fcfcfb", "#0b0b0b"


def photo(r):
    """Paths of the reference and the pressed photo."""
    return os.path.join(root, r["ref_file"]), os.path.join(root, r["file"])


def usable_disc(period):
    """Part of a fused map that all the photos cover."""
    yy, xx = np.mgrid[:n, :n]
    return np.hypot(yy - n / 2, xx - n / 2) < 0.5 * n - 2.5 * period


def contact(piece, parts, plate):
    """The part of the piece that presses the skin: the pads, or the disc around them."""
    return plate & (parts == 0) if piece == "p1" and plate.any() else parts > 0


def old_methods(ref, dfm):
    """Masks of the earlier methods, brought to the 768 px full-height frame."""
    crop, _ = sp.crop_ratio_for(ref)
    out = {}
    for name, kw in (("Liam tight", dict(tight=True)), ("contact mode (15 %)", sp.params)):
        m = ds.detect(ref, dfm, crop_ratio=crop, **kw)["mask"].astype(np.float32)
        side = int(round(2 * crop * n))
        small, full = cv2.resize(m, (side, side), interpolation=cv2.INTER_AREA), np.zeros((n, n), np.float32)
        a = (n - side) // 2
        full[a:a + side, a:a + side] = small
        out[name] = full > 0.5
    out["v5 outline"] = rv5.reconstruct(ref, dfm, rv3.StretchCalibration())["mask"]
    return out


def same_parts(a, b, pxmm):
    """Same number of parts, with the same areas within 25 %."""
    x, y = sorted(se.areas(a, pxmm)), sorted(se.areas(b, pxmm))
    return len(x) == len(y) and all(abs(i / j - 1) < 0.25 for i, j in zip(x, y))


def dice(a, b):
    """Dice overlap of two masks."""
    return float(2 * (a & b).sum() / max(a.sum() + b.sum(), 1))


def rim(mask):
    """Border pixels of a mask."""
    return mask & ~ndi.binary_erosion(mask)


def all_lines(parts, plate):
    """Outlines of every part."""
    out = rim(plate)
    for k in range(1, int(parts.max()) + 1):
        out |= rim(parts == k)
    return out


def seen(edge, lines, pxmm):
    """Share of the outline with an edge line within 1 mm."""
    ridge = se.lines_only(edge, rv5.sm.period_mm * pxmm) > 0.08
    return float(ndi.binary_dilation(ridge, se.disk(0.5 * pxmm))[lines].mean())


def prepare(r):
    """Edge lines and earlier methods on one photo."""
    ref, dfm = photo(r)
    edge, fl = se.edge_map(ref, dfm)
    alone, plate = se.regions(edge, fl["px_per_mm"],
                          ndi.binary_erosion(fl["membrane"], iterations=int(round(se.border_t * fl["period"]))))
    masks = old_methods(ref, dfm)
    masks["edge lines, no library"] = contact(r["piece"], alone, plate)
    return {**r, "angle": int(r["angle_deg"]), "edge": edge, "period": fl["period"], "pxmm": fl["px_per_mm"],
            "img": fl["def"], "masks": masks, "alone": alone, "alone_plate": plate}


def shape_of(photos, skip=None):
    """Shape of one paw from its photos."""
    use = [p for p in photos if p is not skip]
    fused, pose, sign = se.fuse([p["edge"] for p in use], [p["angle"] for p in use], use[0]["period"])
    parts, plate = se.regions(fused, use[0]["pxmm"], usable_disc(use[0]["period"]), se.fused)
    off = [np.exp(1j * np.radians(p["angle"] - sign * q[1])) for p, q in zip(use, pose)]
    return {"fused": fused, "parts": parts, "plate": plate, "sign": sign, "zero": float(np.degrees(np.angle(np.mean(off))))}


def test_photo(args):
    """Recognition and single-photo scores of one photo, with a library that never saw it."""
    k, data, full = args
    q = data[k]
    own = shape_of([p for p in data if p["piece"] == q["piece"]], skip=q)
    lib = {p: (own if p == q["piece"] else full[p]) for p in pieces}
    hits = se.recognise(q["edge"], {p: v["fused"] for p, v in lib.items()}, q["period"])
    _, name, ang, dx, dy = hits[0]
    angle = (own["sign"] * ang + own["zero"]) % 360 if name == q["piece"] else float("nan")
    right = next(h for h in hits if h[1] == q["piece"])
    put = lambda m: se.turn_back(m.astype(np.float32), *right[2:]) > 0.5
    parts = se.turn_back(own["parts"].astype(np.float32), *right[2:], nearest=True).astype(int)
    plate = put(own["plate"])
    truth, lines = contact(q["piece"], parts, plate), all_lines(parts, plate)
    far = np.mean([seen(q["edge"], np.roll(lines, s, (0, 1)), q["pxmm"]) for s in ((40, 25), (-40, 25), (25, -45), (-25, -45))])
    return {"piece": q["piece"], "angle_log": q["angle"], "recognised": name, "score": hits[0][0],
            "score_other": hits[1][0], "angle_found": angle,
            "angle_error": (angle - q["angle"] + 180) % 360 - 180, "library_ok": same_parts(own["parts"], full[q["piece"]]["parts"], q["pxmm"]),
            "outline_seen": seen(q["edge"], lines, q["pxmm"]), "outline_chance": float(far),
            **{m: max(dice(q["masks"][m], truth), dice(q["masks"][m], parts > 0)) for m in methods}, "parts": parts, "plate": plate}


def fig_shape(full, pxmm, path):
    """Figure of the shape of both paws."""
    fig, axes = plt.subplots(2, 3, figsize=(14, 9.6), facecolor=surface)
    for row, (p, text) in zip(axes, pieces.items()):
        s = full[p]
        se.draw(row[0], s["example"], np.zeros((n, n), int), None, pxmm, f"{p}: edge lines, one photo", 32, "magma", (0, 1.1))
        se.draw(row[1], s["fused"], np.zeros((n, n), int), None, pxmm, "edge lines, 6 angles together", 32, "magma", (0, 0.95))
        c = slice(n // 2 - int(32 * pxmm), n // 2 + int(32 * pxmm))
        img = np.ones((n, n, 3), np.float32) * 0.985
        img[s["plate"]] = (0.80, 0.87, 0.95)
        img[s["parts"] > 0] = (0.96, 0.74, 0.62) if p == "p2" else (1, 1, 1)
        g = (np.arange(c.stop - c.start) - (c.stop - c.start) // 2) / pxmm
        row[2].imshow(img[c, c], extent=[g[0], g[-1], g[-1], g[0]])
        for k in range(1, int(s["parts"].max()) + 1):
            m = s["parts"] == k
            row[2].contour(g, g, m[c, c].astype(float), [0.5], colors="#eb6834", linewidths=2)
            cy, cx = ndi.center_of_mass(m)
            row[2].text((cx - n / 2) / pxmm, (cy - n / 2) / pxmm, f"{m.sum() / pxmm ** 2:.0f}", ha="center", va="center", fontsize=9, color=ink)
        if s["plate"].any():
            row[2].contour(g, g, s["plate"][c, c].astype(float), [0.5], colors="#2a78d6", linewidths=2)
        row[2].set_title(f"shape found: {text} (areas in mm²)", fontsize=10)
        for a in row:
            a.set_xlabel("mm", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110, facecolor=surface)
    plt.close(fig)


def fig_photos(data, res, path):
    """Figure of the recognition of every photo."""
    fig, axes = plt.subplots(2, 6, figsize=(21, 8.2), facecolor=surface, layout="constrained")
    for a, q, r in zip(axes.ravel(), data, res):
        se.draw(a, q["img"], r["parts"], r["plate"], q["pxmm"], "", 32)
        a.set_title(f"photo {q['piece']} {q['angle']}°  →  {r['recognised']}, {r['angle_found']:.0f}°", fontsize=10, color=ink)
        a.set_axis_off()
    fig.suptitle("One photo at a time: piece, angle and outline found (the library never saw that photo)", fontsize=12)
    fig.savefig(path, dpi=100, facecolor=surface)
    plt.close(fig)


def fig_methods(data, res, path, angle=180):
    """Figure of every method on the same photo."""
    fig, axes = plt.subplots(2, 5, figsize=(20, 9), facecolor=surface, layout="constrained")
    for row, p in zip(axes, pieces):
        q, r = next((q, r) for q, r in zip(data, res) if q["piece"] == p and q["angle"] == angle)
        for a, m in zip(row, methods):
            se.draw(a, q["img"], q["masks"][m].astype(int), None, q["pxmm"], f"{m}\nDice {100 * r[m]:.0f} %", 32)
            a.set_axis_off()
        se.draw(row[4], q["img"], r["parts"], r["plate"], q["pxmm"], "edge lines + shape library", 32)
        row[4].set_axis_off()
    fig.savefig(path, dpi=100, facecolor=surface)
    plt.close(fig)


def main():
    """Read both paws and write the results."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=out)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    for d in ("figures", "masks"):
        os.makedirs(os.path.join(a.out, d), exist_ok=True)
    with open(os.path.join(root, "photos.csv"), newline="", encoding="utf-8") as fh:
        log = list(csv.DictReader(fh))
    with Pool(a.workers) as pool:
        data = pool.map(prepare, log, chunksize=1)
        full = {p: shape_of([q for q in data if q["piece"] == p]) for p in pieces}
        res = pool.map(test_photo, [(k, data, full) for k in range(len(data))], chunksize=1)
    pxmm = data[0]["pxmm"]
    for p in pieces:
        full[p]["example"] = next(q for q in data if q["piece"] == p)["edge"]
        np.savez_compressed(os.path.join(a.out, "masks", f"{p}_shape.npz"), fused=full[p]["fused"].astype(np.float32),
                            parts=full[p]["parts"].astype(np.int16), plate=full[p]["plate"], px_per_mm=pxmm)
        cv2.imwrite(os.path.join(a.out, "masks", f"{p}_contact.png"),
                    contact(p, full[p]["parts"], full[p]["plate"]).astype(np.uint8) * 255)
    keys = [k for k in res[0] if k not in ("parts", "plate")]
    with open(os.path.join(a.out, "results.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows([{k: (round(r[k], 4) if isinstance(r[k], float) else r[k]) for k in keys} for r in res])
    fig_shape(full, pxmm, os.path.join(a.out, "figures", "shape.png"))
    fig_photos(data, res, os.path.join(a.out, "figures", "single_photos.png"))
    fig_methods(data, res, os.path.join(a.out, "figures", "methods.png"))

    mean = lambda p, k: 100 * np.mean([r[k] for r in res if r["piece"] == p])
    err = np.array([abs(r["angle_error"]) for r in res])
    lines = ["# Bear paws: shape (demo)", "",
         "There is no CAD and no drawn outline of the paws: nothing here is compared with the real shape.", "",
         "## Shape found with the 6 angles joined", "",
         "| piece | parts | area of each part (mm²) | disc (mm²) | disc diameter (mm) |", "|---|---|---|---|---|"]
    for p, text in pieces.items():
        s = full[p]
        ar = sorted(se.areas(s["parts"], pxmm))
        d = s["plate"].sum() / pxmm ** 2
        lines.append(f"| {p} ({'paw as a hole in a disc' if p == 'p1' else 'raised paw'}) | {len(ar)} | "
                 f"{', '.join(f'{x:.0f}' for x in ar)} | {f'{d:.0f}' if d else '–'} | {f'{2 * np.sqrt(d / np.pi):.1f}' if d else '–'} |")
    lines += ["", "## One photo: which paw it is and at what angle", "",
          f"Right piece in **{sum(r['recognised'] == r['piece'] for r in res)}/{len(res)}** photos. Difference from the angle "
          f"written in the photo name: median {np.median(err):.1f}°, max {err.max():.1f}° (the angle was set by hand, "
          "so part of this difference comes from the placement).", "",
          "| photo | recognised | angle found (°) | similarity with the right one | with the other | outline seen within 1 mm (%) | by chance (%) |",
          "|---|---|---|---|---|---|---|"]
    for r in res:
        lines.append(f"| {r['piece']} {r['angle_log']}° | {r['recognised']} | {r['angle_found']:.1f} | {r['score']:.2f} | "
                 f"{r['score_other']:.2f} | {100 * r['outline_seen']:.0f} | {100 * r['outline_chance']:.0f} |")
    lines += ["", "## One photo: contact area of each method (mean Dice, %)", "",
          "Against the shape given by the other 5 photos of the same piece. That reference comes from the same kind of signal as the new "
          "method, which favours it a little. For p1 the better of two counts: the paw, or the disc around it.", "", "| method | p1 | p2 | mean |", "|---|---|---|---|"]
    for m in methods:
        x, y = mean("p1", m), mean("p2", m)
        lines.append(f"| {m} | {x:.1f} | {y:.1f} | {(x + y) / 2:.1f} |")
    bad = [f"{r['piece']} {r['angle_log']}°" for r in res if not r["library_ok"]]
    lines += ["", f"Shape made only with the other 5 photos: 5 right parts in {len(res) - len(bad)}/{len(res)}"
          + (f" (fails on {', '.join(bad)}). With the 6 photos the 5 parts always come out." if bad else ".")]
    lines += ["", "Figures: `figures/shape.png`, `figures/single_photos.png`, `figures/methods.png`. Masks: `masks/`."]
    with open(os.path.join(a.out, "summary.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
