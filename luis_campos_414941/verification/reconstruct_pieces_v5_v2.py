import argparse
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, "..", "src"))
import tactile.reconstruct_v3 as rv3
import tactile.reconstruct_v4 as rv4
import tactile.reconstruct_v5 as rv5

root = "data/raw/stiffness_pieces"
all_pieces = ["P1", "P2", "P3", "P4"]
drop = next((b for a, b in zip(sys.argv, sys.argv[1:]) if a == "--drop"), "P2")
pieces = [q for q in all_pieces if q != drop]
out = "results/reconstruction_pieces_v5" + ("_v2" if drop == "P2" else f"_v2_without_{drop}")
common_mm = 3.0
max_panels = 7
ink, surface = "#0b0b0b", "#fcfcfb"


def label(r):
    """Title of one panel."""
    ge = "≥ " if r["beyond"] else ""
    return (f"{r['piece']}\nMARK-10: {r['travel_mm']:.1f} mm travel, {r['force_N']:.1f} N\n"
            f"apparent: {ge}{r['depth_apparent_mm']:.2f} mm, {ge}{r['force_apparent_N']:.1f} N")


def sheet(items, path, title):
    """Figure of a series of presses."""
    n = len(items)
    zmax = max(max(rec["depth_mm"] for _, rec in items), 0.1)
    fig = plt.figure(figsize=(3.9 * n, 12.4), facecolor=surface)
    for j, (r, rec) in enumerate(items):
        rv4.stretch_view(fig.add_subplot(3, n, j + 1), rec, label(r), rv5.window_mm)
        rv5.edge_view(fig.add_subplot(3, n, n + j + 1), rec,
                      f"outline {rec['area_mm2']:.0f} mm² (Ø {2 * np.sqrt(rec['area_mm2'] / np.pi):.1f} mm)")
        rv4.surface(fig.add_subplot(3, n, 2 * n + j + 1, projection="3d"), rec, zmax, half_mm=rv5.window_mm)
    fig.suptitle(title, color=ink, fontsize=12, fontweight="bold", x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=100, facecolor=surface)
    plt.close(fig)


def main():
    """Reconstruct the three pieces and write the results."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=out)
    p.add_argument("--drop", default="P2", choices=all_pieces, help="piece left out (default P2)")
    args = p.parse_args()
    fig_dir = os.path.join(args.out, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    with open(os.path.join(root, "log_sheet.csv"), newline="", encoding="utf-8") as fh:
        log = [r for r in csv.DictReader(fh) if r["piece"] in pieces]
    cal = rv3.StretchCalibration(rv3.calib_csv)

    rows, recs = [], {}
    for r in log:
        rec = rv5.reconstruct(os.path.join(root, r["ref_file"]), os.path.join(root, r["file"]), cal)
        rows.append({"piece": r["piece"], "travel_mm": float(r["depth_mm"]),
                     "force_N": 0.5 * (float(r["force_lo_N"]) + float(r["force_hi_N"])),
                     "depth_apparent_mm": rec["depth_mm"], "force_apparent_N": rec["force_N"],
                     "beyond": rec["beyond_calibration"], "outline_mm2": rec["area_mm2"],
                     "outline_diameter_mm": 2 * np.sqrt(rec["area_mm2"] / np.pi), "outline_pieces": rec["n_pieces"],
                     "edge_strength": rec["edge_strength"], "peak_stretch": rec["peak_stretch"],
                     "stretch_integral_mm2": rec["stretch_integral_mm2"], "file": r["file"]})
        recs[r["file"]] = rec
        x = rows[-1]
        print(f"  {r['file']:<26} outline {x['outline_mm2']:4.0f} mm2 | apparent {x['depth_apparent_mm']:.2f} mm, "
              f"{x['force_apparent_N']:5.1f} N{' (>=)' if x['beyond'] else ''} | MARK-10 {x['travel_mm']:.1f} mm, "
              f"{x['force_N']:5.1f} N", flush=True)
    with open(os.path.join(args.out, "results.csv"), "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

    for piece in pieces:
        ser = sorted((r for r in rows if r["piece"] == piece), key=lambda r: r["travel_mm"])
        if len(ser) > max_panels:
            ser = [ser[i] for i in np.unique(np.linspace(0, len(ser) - 1, max_panels).round().astype(int))]
        sheet([(r, recs[r["file"]]) for r in ser], os.path.join(fig_dir, f"{piece}_series_3d.png"),
              f"{piece} at increasing travel: stretch map, edge line and 3-D reconstruction")
    same = [next(r for r in rows if r["piece"] == q and r["travel_mm"] == common_mm) for q in pieces]
    sheet([(r, recs[r["file"]]) for r in same], os.path.join(fig_dir, "pieces_same_travel_3d.png"),
          f"The three pieces at the same travel ({common_mm:.1f} mm): the softer the piece, the less it presses the skin")

    lines = [f"# 3-D reconstruction of pieces {pieces[0]}, {pieces[1]} and {pieces[2]} (v5)", "",
             "\"Apparent\" depth and force: read with the calibration of the rigid stars. "
             "Above the calibrated range, v5 gives the value at the end of the range (≥).", "",
             "## Outline found", "",
             "| piece | photos | mean area (mm²) | spread (%) | equivalent diameter (mm) | min-max (mm²) |",
             "|---|---|---|---|---|---|"]
    for q in pieces:
        a = np.array([r["outline_mm2"] for r in rows if r["piece"] == q])
        lines.append(f"| {q} | {len(a)} | {a.mean():.0f} | {100 * a.std() / a.mean():.0f} | "
                     f"{2 * np.sqrt(a.mean() / np.pi):.1f} | {a.min():.0f}–{a.max():.0f} |")
    lines += ["", f"## The three pieces at the same travel ({common_mm:.1f} mm)", "",
              "| piece | MARK-10 force (N) | apparent depth (mm) | apparent depth / travel | "
              "apparent force (N) | apparent force / real force |", "|---|---|---|---|---|---|"]
    for r in same:
        ge = "≥ " if r["beyond"] else ""
        lines.append(f"| {r['piece']} | {r['force_N']:.1f} | {ge}{r['depth_apparent_mm']:.2f} | "
                     f"{ge}{r['depth_apparent_mm'] / r['travel_mm']:.2f} | {ge}{r['force_apparent_N']:.1f} | "
                     f"{ge}{r['force_apparent_N'] / r['force_N']:.2f} |")
    lines += ["", "## Per photo", "",
              "| piece | travel (mm) | force (N) | outline (mm²) | apparent depth (mm) | apparent force (N) | above the range |",
              "|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['piece']} | {r['travel_mm']:.1f} | {r['force_N']:.2f} | {r['outline_mm2']:.0f} | "
                     f"{r['depth_apparent_mm']:.2f} | {r['force_apparent_N']:.1f} | {'yes' if r['beyond'] else ''} |")
    with open(os.path.join(args.out, "summary.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines[:lines.index("## Per photo")]))
    print(f"\n-> {args.out}/ (results.csv, summary.md, figures/)")


if __name__ == "__main__":
    main()
