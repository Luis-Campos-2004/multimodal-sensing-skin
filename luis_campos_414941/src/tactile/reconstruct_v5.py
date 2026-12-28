ref_image = ""
def_image = ""
output_path = "output/recon_v5"
edge_bw_frac = 0.6
edge_smooth_t = 0.25
edge_close_mm = 1.5
core_frac = 0.6
outside_frac = 0.12
edge_cut = 0.3
level_weight = 0.15
window_mm = 27.0

import argparse
import os
import sys

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.segmentation import watershed

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import tactile.detect_shape as ds
import tactile.reconstruct_v3 as rv3
import tactile.reconstruct_v4 as rv4
import tactile.strain_map as sm


def amplitude_drop(ref_path, def_path, period):
    """Relative loss of fringe amplitude, pressed photo against reference (0 = none)."""
    g_ref, g_def = sm.load_frame(ref_path), sm.load_frame(def_path)
    hp = lambda g: g - cv2.GaussianBlur(g, (0, 0), sm.bg_sigma_t * period)
    _, car = ds.find_carrier(g_ref)
    z_ref, _ = ds.demodulate(hp(g_ref), car, bw_frac=edge_bw_frac)
    z_def, _ = ds.demodulate(hp(g_def), car, bw_frac=edge_bw_frac)
    drop = np.clip(1 - np.abs(z_def) / np.maximum(np.abs(z_ref), 1e-6), 0, None).astype(np.float32)
    return cv2.GaussianBlur(drop, (0, 0), edge_smooth_t * period)


def edge_outline(rel, drop, inside, pxmm):
    """Watershed outline and how strongly its boundary sits on the edge line (0-1.5)."""
    scale = np.percentile(drop[inside & (rel > 0.1)], 99) + 1e-9
    edge = np.clip(drop / scale, 0, 1.5)
    r = int(round(edge_close_mm * pxmm))
    yy, xx = np.ogrid[-r:r + 1, -r:r + 1]
    edge = ndi.grey_closing(edge, footprint=(yy ** 2 + xx ** 2) <= r ** 2)
    land = edge + level_weight * np.exp(-((rel - rv4.outline_frac) / 0.1) ** 2)
    core = (rel > core_frac) & (edge < edge_cut)
    lab, nl = ndi.label(core)
    if nl == 0:
        return np.zeros_like(inside), 0.0
    biggest = lab == 1 + int(np.argmax(ndi.sum(core, lab, range(1, nl + 1))))
    body, _ = ndi.label((rel > rv4.outline_frac) & (edge < edge_cut))
    core &= body == np.bincount(body[biggest]).argmax()
    markers = np.zeros(rel.shape, np.int32)
    markers[(rel < outside_frac) | ~inside] = 1
    markers[core] = 2
    mask = ndi.binary_opening(watershed(land, markers) == 2, iterations=1)
    boundary = ndi.binary_dilation(mask, iterations=2) & ~ndi.binary_erosion(mask, iterations=2)
    return mask, float(edge[boundary].mean()) if boundary.any() else 0.0


def reconstruct(ref_path, def_path, cal):
    """Outline from the stretch and the edge line, raised to the depth read."""
    m = sm.measure(ref_path, def_path)
    fl = m["fields"]
    inside, pxmm = fl["inside"], fl["px_per_mm"]
    depth, force = cal.depth(m["peak"]), cal.force(m["integral"])

    fine = np.where(inside, m["stretch_fine"], 0.0)
    top = max(1, int(round(sm.peak_area_mm2 * pxmm ** 2)))
    rel = fine / max(float(np.sort(fine[inside])[-top:].mean()), 1e-9)
    drop = amplitude_drop(ref_path, def_path, fl["period"])
    mask, strength = edge_outline(rel, drop, inside, pxmm)
    if not mask.any():
        mask = rv4.outline_mask(m["stretch_fine"], inside, pxmm)
    depth_map = cv2.GaussianBlur(depth * mask.astype(np.float32), (0, 0), rv4.rim_mm * pxmm)
    return {"depth": depth_map, "mask": mask, "depth_mm": depth, "force_N": force,
            "peak_stretch": m["peak"], "stretch_integral_mm2": m["integral"],
            "area_mm2": float(mask.sum() / pxmm ** 2), "n_pieces": int(ndi.label(mask)[1]),
            "edge_strength": strength,
            "beyond_calibration": cal.beyond(m["peak"], m["integral"]),
            "stretch_fine": np.where(inside, m["stretch_fine"], np.nan), "amplitude_drop": drop,
            "n": fl["n"], "px_per_mm": pxmm, "deformed": fl["def"], "inside": inside}


def edge_view(ax, recon, title=""):
    """The amplitude drop (edge line) with the outline taken."""
    sub, axis = rv4.window(recon["amplitude_drop"], recon, window_mm)
    msk, _ = rv4.window(recon["mask"], recon, window_mm)
    ax.imshow(sub, cmap="magma", vmin=0, vmax=max(float(np.percentile(sub, 99.5)), 0.05),
              extent=[axis[0], axis[-1], axis[-1], axis[0]])
    ax.contour(axis, axis, msk.astype(float), levels=[0.5], colors="#7fe3ff", linewidths=1.2)
    ax.set_xlabel("x (mm)", fontsize=8)
    ax.set_ylabel("y (mm)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.set_title(title, fontsize=9)


def show(recon, title="", show_window=True, save_png=None):
    """Show or save the reconstruction of one press."""
    import matplotlib
    if not show_window:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(17, 5.6))
    rv4.stretch_view(fig.add_subplot(131), recon, "stretch map and outline", window_mm)
    edge_view(fig.add_subplot(132), recon, "loss of stripe contrast (edge line) and outline")
    rv4.surface(fig.add_subplot(133, projection="3d"), recon, max(recon["depth_mm"], 0.1), "3-D reconstruction",
                window_mm)
    ge = "≥ " if recon["beyond_calibration"] else ""
    fig.suptitle(f"{title}\nsensor: {ge}{recon['depth_mm']:.2f} mm, {ge}{recon['force_N']:.1f} N")
    fig.tight_layout()
    if save_png:
        fig.savefig(save_png, dpi=110, bbox_inches="tight")
    if show_window:
        plt.show()
    plt.close(fig)


def main():
    """Reconstruct one photo pair from the command line."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reference", default=ref_image)
    ap.add_argument("--deformed", default=def_image)
    ap.add_argument("-o", "--out", default=output_path)
    ap.add_argument("--calibration", default=rv3.calib_csv)
    ap.add_argument("--exclude-star", default=None, help="leave this star (e.g. S1) out of the calibration")
    ap.add_argument("--no-show", action="store_true")
    args = ap.parse_args()
    if not (args.reference and args.deformed):
        ap.error("--reference and --deformed are needed")
    cal = rv3.StretchCalibration(args.calibration, exclude=args.exclude_star)
    recon = reconstruct(args.reference, args.deformed, cal)
    os.makedirs(args.out, exist_ok=True)
    stem = os.path.splitext(os.path.basename(args.deformed))[0]
    np.save(os.path.join(args.out, f"{stem}_depth_mm.npy"), recon["depth"])
    warn = "  [beyond calibration: lower bounds]" if recon["beyond_calibration"] else ""
    print(f"outline {recon['area_mm2']:.0f} mm2 in {recon['n_pieces']} piece(s), edge strength "
          f"{recon['edge_strength']:.2f} | depth {recon['depth_mm']:.2f} mm, "
          f"force {recon['force_N']:.1f} N{warn}")
    show(recon, title=stem, show_window=not args.no_show, save_png=os.path.join(args.out, f"{stem}_3d.png"))
    print(f"saved {args.out}/{stem}_depth_mm.npy, {stem}_3d.png")


if __name__ == "__main__":
    main()
