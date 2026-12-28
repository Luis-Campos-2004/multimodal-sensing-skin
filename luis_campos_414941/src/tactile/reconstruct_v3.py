ref_image = ""
def_image = ""
output_path = "output/recon_v3"
calib_csv = "data/processed/csv_files/star_stretch_calibration_v3.csv"
stars_dir = "data/raw/depth_stars"
window_mm = 26.0
surf_grid = 140

import argparse
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import tactile.strain_map as sm


def _quad_fit(x, y):
    """Fit y = a x + b x^2 through the origin."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    coef, *_ = np.linalg.lstsq(np.c_[x, x ** 2], y, rcond=None)
    return coef


class StretchCalibration:
    """peak stretch -> depth (mm) and summed stretch -> force (N), y = a x + b x^2 through the origin."""

    def __init__(self, csv_path=calib_csv, exclude=None):
        """Fit the depth and force curves, leaving one star out if asked."""
        with open(csv_path, newline="", encoding="utf-8") as fh:
            rows = [r for r in csv.DictReader(fh) if r["star"] != exclude]
        peak = np.array([float(r["peak_stretch"]) for r in rows])
        integral = np.array([float(r["stretch_integral_mm2"]) for r in rows])
        self.cd = _quad_fit(peak, [float(r["depth_mm"]) for r in rows])
        self.cf = _quad_fit(integral, [float(r["force_N"]) for r in rows])
        self.peak_max, self.integral_max = float(peak.max()), float(integral.max())
        self.n = len(rows)

    @staticmethod
    def _eval(coef, x):
        """Value of a fitted curve, never negative."""
        return max(0.0, float(coef[0] * x + coef[1] * x ** 2))

    def depth(self, peak):
        """Depth in mm, limited to the calibrated range."""
        return self._eval(self.cd, min(peak, self.peak_max))

    def force(self, integral):
        """Force in N, limited to the calibrated range."""
        return self._eval(self.cf, min(integral, self.integral_max))

    def beyond(self, peak, integral):
        """Whether the stretch is beyond the calibrated range."""
        return peak > self.peak_max or integral > self.integral_max


def build_calibration(out_csv=calib_csv, stars_dir=stars_dir):
    """Measure every pressed star photo of the log sheet and write the calibration table."""
    with open(os.path.join(stars_dir, "log_sheet.csv"), newline="", encoding="utf-8") as fh:
        log = [r for r in csv.DictReader(fh) if r["file"]]
    rows = []
    for r in log:
        m = sm.measure(os.path.join(stars_dir, r["ref_file"]), os.path.join(stars_dir, r["file"]))
        rows.append({"star": r["star"], "angle_deg": r["angle_deg"], "repeat": r["repeat"],
                     "depth_mm": float(r["depth_mm"]),
                     "force_N": 0.5 * (float(r["force_lo_N"]) + float(r["force_hi_N"])),
                     "peak_stretch": m["peak"], "stretch_integral_mm2": m["integral"], "file": r["file"]})
        print(f"  {r['file']}: peak stretch {m['peak']:.4f}, summed stretch {m['integral']:.2f} mm2", flush=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print(f"calibration: {len(rows)} photos -> {out_csv}")
    return out_csv


def reconstruct(ref_path, def_path, cal):
    """Depth, force and relief of one press."""
    m = sm.measure(ref_path, def_path)
    fl = m["fields"]
    inside, pxmm = fl["inside"], fl["px_per_mm"]
    depth = cal.depth(m["peak"])
    force = cal.force(m["integral"])

    fine = np.where(inside, m["stretch_fine"], 0.0)
    top = max(1, int(round(sm.peak_area_mm2 * pxmm ** 2)))
    peak_fine = float(np.sort(fine[inside])[-top:].mean())
    rel = np.clip((fine / max(peak_fine, 1e-9) - sm.floor_frac) / (1.0 - sm.floor_frac), 0.0, 1.0)
    depth_map = (depth * rel).astype(np.float32)
    return {"depth": depth_map, "depth_mm": depth, "force_N": force, "peak_stretch": m["peak"],
            "stretch_integral_mm2": m["integral"], "area_mm2": m["area_mm2"], "region": m["region"],
            "beyond_calibration": cal.beyond(m["peak"], m["integral"]),
            "n": fl["n"], "px_per_mm": pxmm, "deformed": fl["def"], "inside": inside}


def window(recon, half_mm=window_mm):
    """Central square of the depth map and its axis (mm)."""
    n, pxmm = recon["n"], recon["px_per_mm"]
    r = min(int(round(half_mm * pxmm)), n // 2)
    sub = recon["depth"][n // 2 - r:n // 2 + r, n // 2 - r:n // 2 + r]
    return sub, (np.arange(sub.shape[0]) - r) / pxmm


def surface(ax, recon, zmax, title=""):
    """Draw the relief as a surface."""
    from matplotlib import cm
    sub, axis = window(recon)
    step = max(1, sub.shape[0] // surf_grid)
    z = sub[::step, ::step]
    x, y = np.meshgrid(axis[::step], axis[::step])
    ax.plot_surface(x, y, z, facecolors=cm.viridis(np.clip(z / zmax, 0, 1)), rstride=1, cstride=1,
                    linewidth=0, antialiased=False, shade=True)
    ax.set_zlim(0, 1.1 * zmax)
    ax.set_ylim(axis[-1], axis[0])
    ax.set_xlabel("x (mm)", fontsize=8)
    ax.set_ylabel("y (mm)", fontsize=8)
    ax.set_zlabel("depth (mm)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.set_title(title, fontsize=9)
    ax.view_init(elev=38, azim=-60)


def top_view(ax, recon, zmax, title=""):
    """Draw the relief seen from above."""
    sub, axis = window(recon)
    im = ax.imshow(sub, cmap="viridis", vmin=0, vmax=zmax, extent=[axis[0], axis[-1], axis[-1], axis[0]])
    ax.set_xlabel("x (mm)", fontsize=8)
    ax.set_ylabel("y (mm)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.set_title(title, fontsize=9)
    return im


def show(recon, title="", show_window=True, save_png=None):
    """Show or save the reconstruction of one press."""
    import matplotlib
    if not show_window:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    zmax = max(float(recon["depth"].max()), 0.1)
    fig = plt.figure(figsize=(12.5, 5.6))
    surface(fig.add_subplot(121, projection="3d"), recon, zmax)
    im = top_view(fig.add_subplot(122), recon, zmax, "seen from above")
    fig.colorbar(im, ax=fig.axes[1], shrink=0.8, label="depth (mm)")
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
    ap.add_argument("--calibration", default=calib_csv)
    ap.add_argument("--exclude-star", default=None,
                    help="leave this star (e.g. S1) out of the calibration")
    ap.add_argument("--build-calibration", action="store_true",
                    help="measure the star photos and write --calibration")
    ap.add_argument("--no-show", action="store_true")
    args = ap.parse_args()

    if args.build_calibration:
        build_calibration(args.calibration)
        if not args.deformed:
            return
    if not (args.reference and args.deformed):
        ap.error("--reference and --deformed are needed")
    cal = StretchCalibration(args.calibration, exclude=args.exclude_star)
    recon = reconstruct(args.reference, args.deformed, cal)
    os.makedirs(args.out, exist_ok=True)
    stem = os.path.splitext(os.path.basename(args.deformed))[0]
    np.save(os.path.join(args.out, f"{stem}_depth_mm.npy"), recon["depth"])
    warn = "  [beyond calibration: lower bounds]" if recon["beyond_calibration"] else ""
    print(f"peak stretch {recon['peak_stretch']:.4f}, summed stretch {recon['stretch_integral_mm2']:.2f} mm2 "
          f"-> depth {recon['depth_mm']:.2f} mm, force {recon['force_N']:.1f} N{warn}")
    show(recon, title=stem, show_window=not args.no_show, save_png=os.path.join(args.out, f"{stem}_3d.png"))
    print(f"saved {args.out}/{stem}_depth_mm.npy, {stem}_3d.png")


if __name__ == "__main__":
    main()
