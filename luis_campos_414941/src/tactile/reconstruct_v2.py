ref_image = ""
def_image = ""
output_path = "output/recon_v2"
calib_csv = "data/processed/csv_files/force_vs_local_stretch_v2.csv"
depth_csv = "data/processed/csv_files/force_vs_mean_depth.csv"
ratio_csv = "data/processed/csv_files/force_vs_mean_width_ratio_frequency.csv"
force_dir = "data/raw/force_pictures"
force_ref = "data/raw/force_pictures/reference/img_01.jpg"
calib_files = ("img_01.jpg", "img_02.jpg", "img_03.jpg")
calib_area_mm2 = 314.0

plateau_min_rad = 1.1
region_sigma_t = 1.0
region_frac = 0.55
measure_frac = 0.5
region_min_peak = 0.003
stretch_sigma_t = 0.75
stretch_erode_px = 13
bg_margin_px = 60
min_contact_mm2 = 10.0
rim_sigma_mm = 0.5
surf_grid = 160

import argparse
import csv
import os
import sys

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.restoration import unwrap_phase

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import tactile.detect_shape as ds
import tactile.estimate_force_depth as efd
import tactile.uniform_reconstruct as ur


def px_per_mm(size=ds.PROC_SIZE):
    """Detection-frame scale from the calibration circle's mask (11.8 px/mm)."""
    return float(np.sqrt(ur.calib_area_from_mask(ur.CALIB_MASK_PATH, size) / calib_area_mm2))


def fields(ref_path, def_path):
    """Unwrapped FTP phase difference, carrier (cycles/px) and ROI disc."""
    g_ref, g_def = ds.load_roi(ref_path), ds.load_roi(def_path)
    z_ref, car = ds.demodulate(g_ref)
    z_def, _ = ds.demodulate(g_def, car)
    n = g_ref.shape[0]
    f = np.array(car, float) / n
    yy, xx = np.mgrid[:n, :n]
    roi = np.hypot(yy - n / 2, xx - n / 2) < ds.ROI_RADIUS_FRAC * n
    dphi = unwrap_phase(np.angle(z_def * np.conj(z_ref))).astype(np.float32)
    return {"dphi": dphi, "f": f, "period": float(1 / np.hypot(*f)), "roi": roi,
            "def": g_def, "n": n}


def _ratio(phase, f):
    """Local period ratio (deformed / reference) from a smooth phase."""
    gy, gx = np.gradient(phase)
    return np.hypot(*f) / np.hypot(f[0] + gy / (2 * np.pi), f[1] + gx / (2 * np.pi))


def ratio_map(fl, sigma_t=region_sigma_t):
    """Stripe period ratio at every pixel."""
    return _ratio(cv2.GaussianBlur(fl["dphi"], (0, 0), sigma_t * fl["period"]), fl["f"])


def stretch_inside(fl, mask, sigma_t=stretch_sigma_t, erode=stretch_erode_px):
    """Median stretch (period ratio - 1) of `mask`, smoothing with its own pixels only."""
    m = ndi.binary_erosion(mask, iterations=erode) if erode else mask
    if m.sum() < 50:
        m = mask
    w = m.astype(np.float32)
    s = sigma_t * fl["period"]
    den = cv2.GaussianBlur(w, (0, 0), s)
    ph = cv2.GaussianBlur(fl["dphi"] * w, (0, 0), s) / np.maximum(den, 1e-3)
    core = ndi.binary_erosion(m, iterations=2) if m.sum() > 400 else m
    return float(np.median(_ratio(ph, fl["f"])[core])) - 1.0


def background_stretch(fl, contacts, sigma_t=stretch_sigma_t):
    """Stretch of the membrane away from the contacts."""
    free = fl["roi"] & ~ndi.binary_dilation(contacts, iterations=bg_margin_px)
    if free.sum() < 2000:
        free = fl["roi"] & ~contacts
    return stretch_inside(fl, free, sigma_t, 0)


def stretch_region(fl, sigma_t=region_sigma_t, frac=region_frac):
    """Where the stripes are stretched: the ratio map above frac x its peak."""
    roi = fl["roi"]
    d = ratio_map(fl, sigma_t)
    d = d - np.median(d[roi])
    peak = float(np.percentile(d[roi], 99.5))
    if peak < region_min_peak:
        return np.zeros_like(roi)
    mk = ndi.binary_opening((d > frac * peak) & roi, iterations=3)
    lab, nl = ndi.label(mk)
    if nl == 0:
        return mk
    sizes = ndi.sum(mk, lab, range(1, nl + 1))
    keep = np.isin(lab, 1 + np.nonzero(sizes >= 0.25 * sizes.max())[0])
    return ndi.binary_fill_holes(keep)


def phase_plateau(fl, mask):
    """Phase under the mask minus the phase just around it (rad)."""
    if not mask.any():
        return 0.0
    ring = (ndi.binary_dilation(mask, iterations=40) & ~ndi.binary_dilation(mask, iterations=15)
            & fl["roi"])
    return float(np.median(fl["dphi"][mask]) - np.median(fl["dphi"][ring]))


def contact_regions(ref_path, def_path, fl):
    """Outline mask, the mask the stretch is measured in, and the kind of signal ('shift' or 'stretch')."""
    shift = (ds.detect(ref_path, def_path, **ds.CONTACT_PARAMS)["mask"] > 0) & fl["roi"]
    plateau = phase_plateau(fl, shift)
    if abs(plateau) >= plateau_min_rad:
        return shift, shift, "shift", plateau
    return stretch_region(fl, frac=region_frac), stretch_region(fl, frac=measure_frac), "stretch", plateau


def contacts(outline, measure, min_px):
    """(outline component, measuring component) pairs, largest first."""
    lab, nl = ndi.label(outline, structure=np.ones((3, 3)))
    mlab, _ = ndi.label(measure, structure=np.ones((3, 3)))
    out = []
    for i in range(1, nl + 1):
        comp = lab == i
        if comp.sum() < min_px:
            continue
        hits = np.bincount(mlab[comp], minlength=1)
        hits[0] = 0
        meas = (mlab == int(np.argmax(hits))) if hits.any() else comp
        out.append((comp, meas | comp))
    return sorted(out, key=lambda c: -c[0].sum())


class StretchCalibration:
    """stretch -> pressure (N/mm^2) and stretch -> depth (mm), quadratic fits to the calibration photos."""

    def __init__(self, csv_path=calib_csv):
        """Fit the pressure and depth curves of the calibration."""
        with open(csv_path, newline="", encoding="utf-8") as fh:
            rows = [r for r in csv.DictReader(fh)]
        s = np.array([float(r["stretch"]) for r in rows])
        f = np.array([float(r["force_N"]) for r in rows])
        d = np.array([float(r["depth_mm"]) for r in rows])
        self.cp = np.polyfit(s, f / calib_area_mm2, 2)
        self.cd = np.polyfit(s, d, 2)
        self.s_min, self.s_max = float(s.min()), float(s.max())

    def _eval(self, c, s):
        """Value of a fitted curve, limited to the calibrated range."""
        return max(0.0, float(np.polyval(c, min(s, self.s_max))))

    def pressure(self, s):
        """Pressure from the stretch."""
        return self._eval(self.cp, s)

    def depth(self, s):
        """Depth from the stretch."""
        return self._eval(self.cd, s)

    def beyond(self, s):
        """Whether the stretch is beyond the calibrated range."""
        return s > self.s_max


def measure_force_photo(path, ref=force_ref):
    """Stretch and area of the largest contact in one force photo."""
    fl = fields(ref, path)
    outline, measure, kind, plateau = contact_regions(ref, path, fl)
    pxmm = px_per_mm(fl["n"])
    found = contacts(outline, measure, min_contact_mm2 * pxmm ** 2)
    if not found:
        return None
    comp, meas = found[0]
    s = stretch_inside(fl, meas) - background_stretch(fl, measure | outline)
    return {"stretch": s, "area_mm2": comp.sum() / pxmm ** 2, "kind": kind,
            "plateau": plateau, "mask": comp, "n_contacts": len(found)}


def build_calibration(out_csv=calib_csv, files=calib_files, force_dir=force_dir):
    """Calibration table from the force photos: one row per calibration photo."""
    mark10 = efd.Calibration(ratio_csv, depth_csv)
    rows = []
    levels = sorted((d for d in os.listdir(force_dir) if d.endswith("N")), key=lambda d: int(d[:-1]))
    for lv in levels:
        f = float(lv[:-1])
        for fn in files:
            m = measure_force_photo(os.path.join(force_dir, lv, fn))
            if m is None:
                print(f"  {lv}/{fn}: no contact found, skipped")
                continue
            rows.append({"force_N": f, "depth_mm": mark10.depth_from_force(f), "file": f"{lv}/{fn}",
                         "stretch": m["stretch"], "area_mm2": m["area_mm2"], "kind": m["kind"]})
            print(f"  {lv}/{fn}: stretch {m['stretch']:+.5f}, area {m['area_mm2']:.0f} mm2 ({m['kind']})")
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print(f"calibration: {len(rows)} photos -> {out_csv}")
    return out_csv


def reconstruct(ref_path, def_path, cal):
    """Contacts, force and depth of one press."""
    fl = fields(ref_path, def_path)
    n = fl["n"]
    pxmm = px_per_mm(n)
    outline, measure, kind, plateau = contact_regions(ref_path, def_path, fl)
    found = contacts(outline, measure, min_contact_mm2 * pxmm ** 2)
    depth = np.zeros((n, n), np.float32)
    report, masks = [], []
    bg = background_stretch(fl, measure | outline) if found else 0.0
    mask = np.zeros_like(outline)
    for comp, meas in found:
        area = comp.sum() / pxmm ** 2
        mask |= comp
        s = stretch_inside(fl, meas) - bg
        p = cal.pressure(s)
        d = cal.depth(s)
        depth[comp] = d
        masks.append(comp)
        report.append({"contact": len(report) + 1, "kind": kind, "area_mm2": float(area),
                       "stretch": float(s), "pressure_kPa": 1000.0 * p,
                       "force_N": p * area, "depth_mm": d, "beyond_calibration": cal.beyond(s)})
    depth = cv2.GaussianBlur(depth, (0, 0), rim_sigma_mm * pxmm)
    return {"depth": depth, "mask": mask, "masks": masks, "kind": kind, "plateau": plateau,
            "report": report, "n": n, "px_per_mm": pxmm, "deformed": fl["def"], "roi": fl["roi"]}


def show_overlay(recon, title="", show=True, save_png=None):
    """Draw the contacts on the pressed photo."""
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.5, 7.5))
    ax.imshow(recon["deformed"], cmap="gray")
    for r, comp in zip(recon["report"], recon["masks"]):
        ax.contour(comp, levels=[0.5], colors="#eb6834", linewidths=1.6)
        ys, xs = np.nonzero(comp)
        ge = "≥ " if r["beyond_calibration"] else ""
        ax.text(xs.mean(), ys.mean(), f"{ge}{r['depth_mm']:.2f} mm\n{ge}{r['force_N']:.1f} N",
                color="white", fontsize=10, fontweight="bold", ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.25", fc="black", alpha=0.55))
    ax.set_title(f"{title}\ncontact from the {'shifted' if recon['kind'] == 'shift' else 'stretched'} stripes")
    ax.axis("off")
    fig.tight_layout()
    if save_png:
        fig.savefig(save_png, dpi=110, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def show_3d(recon, title="", show=True, save_png=None, ax=None, zmax=None):
    """Draw the relief of the contacts in 3-D."""
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import cm
    n, pxmm, depth = recon["n"], recon["px_per_mm"], recon["depth"]
    step = max(1, n // surf_grid)
    z = depth[::step, ::step]
    y, x = (np.mgrid[:n:step, :n:step].astype(np.float32) - n / 2) / pxmm
    own = ax is None
    if own:
        fig = plt.figure(figsize=(9, 7))
        ax = fig.add_subplot(111, projection="3d")
    top = zmax or max(float(depth.max()), 1e-6)
    ax.plot_surface(x, y, z, facecolors=cm.viridis(np.clip(z / top, 0, 1)), rstride=1, cstride=1,
                    linewidth=0, antialiased=False, shade=True)
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    ax.set_zlabel("depth (mm)")
    ax.set_zlim(0, 1.1 * top)
    ax.set_title(title, fontsize=10)
    ax.view_init(elev=35, azim=-60)
    if own:
        if save_png:
            fig.savefig(save_png, dpi=110, bbox_inches="tight")
        if show:
            plt.show()
        plt.close(fig)


def main():
    """Reconstruct one photo pair from the command line."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reference", default=ref_image)
    ap.add_argument("--deformed", default=def_image)
    ap.add_argument("-o", "--out", default=output_path)
    ap.add_argument("--calibration", default=calib_csv)
    ap.add_argument("--build-calibration", action="store_true",
                    help="measure the calibration photos and write --calibration")
    ap.add_argument("--no-show", action="store_true")
    args = ap.parse_args()

    if args.build_calibration:
        build_calibration(args.calibration)
        if not args.deformed:
            return
    if not (args.reference and args.deformed):
        ap.error("--reference and --deformed are needed")
    cal = StretchCalibration(args.calibration)
    recon = reconstruct(args.reference, args.deformed, cal)
    os.makedirs(args.out, exist_ok=True)
    stem = (os.path.basename(os.path.dirname(args.deformed)) + "_"
            + os.path.splitext(os.path.basename(args.deformed))[0]).replace(" ", "_")
    np.save(os.path.join(args.out, f"{stem}_depth_mm.npy"), recon["depth"])
    print(f"signal: {recon['kind']} (phase plateau {recon['plateau']:+.2f} rad)")
    for r in recon["report"]:
        warn = "  [beyond calibration: lower bounds]" if r["beyond_calibration"] else ""
        print(f"contact #{r['contact']}: {r['area_mm2']:.0f} mm2 | stretch {r['stretch']:+.5f} | "
              f"{r['pressure_kPa']:.0f} kPa -> {r['force_N']:.1f} N, depth {r['depth_mm']:.2f} mm{warn}")
    show_overlay(recon, title=stem, show=not args.no_show,
                 save_png=os.path.join(args.out, f"{stem}_contacts.png"))
    show_3d(recon, title=stem, show=not args.no_show, save_png=os.path.join(args.out, f"{stem}_3d.png"))
    print(f"saved {args.out}/{stem}_depth_mm.npy, {stem}_contacts.png, {stem}_3d.png")


if __name__ == "__main__":
    main()
