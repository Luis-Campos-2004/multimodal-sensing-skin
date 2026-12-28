import argparse
import csv
import glob
import io
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, "..", "src"))
import tactile.strain_map as sm

root = "data/raw/stiffness_pieces"
contact_n = 1.0
fit_lo, fit_hi = 5.0, 20.0
common_mm = 3.0
all_pieces = ["P1", "P2", "P3", "P4"]
drop = next((b for a, b in zip(sys.argv, sys.argv[1:]) if a == "--drop"), "P2")
pieces = [q for q in all_pieces if q != drop]
tag = "_v2" if drop == "P2" else f"_v2_without_{drop}"
names = f"{pieces[0]}, {pieces[1]} and {pieces[2]}"
out = "results/stiffness" + tag
colour = dict(zip(all_pieces, ["#1baf7a", "#2a78d6", "#eb6834", "#eda100"]))
marker = dict(zip(all_pieces, ["o", "s", "^", "D"]))
end_dy = {"P1": -6, "P2": 6}
point_offset = {"P1": (8, 6), "P2": (8, 6), "P3": (8, 6), "P4": (-22, 6)}
ink, ink2, rule, surface = "#0b0b0b", "#52514e", "#e1e0d9", "#fcfcfb"


def read_run(path):
    """Load (N) and compression (mm, positive down) of one MARK-10 export."""
    lines = open(path, encoding="latin-1").read().replace("\r", "").split("\n")
    start = next(i for i, line in enumerate(lines) if line.startswith("Reading"))
    df = pd.read_csv(io.StringIO("\n".join(lines[start:])), sep="\t").dropna(axis=1, how="all")
    df.columns = ["reading", "load", "dist", "time"]
    load = df["load"].rolling(15, center=True, min_periods=1).median().to_numpy()
    travel = -df["dist"].to_numpy()
    i_max = int(np.argmax(load))
    i_touch = int(np.nonzero(load[:i_max] < contact_n)[0][-1])
    return travel[i_touch:i_max + 1] - travel[i_touch], load[i_touch:i_max + 1]


def mark10_stiffness():
    """Stiffness of each piece alone on the test stand."""
    rows, curves = [], {}
    grid = np.arange(0, 8.0, 0.01)
    for piece in pieces:
        runs = []
        for path in sorted(glob.glob(os.path.join(root, "mark10_runs", f"*_{piece}_run*.csv"))):
            x, y = read_run(path)
            fit = (y >= fit_lo) & (y <= fit_hi)
            k = float(np.polyfit(x[fit], y[fit], 1)[0])
            rows.append({"piece": piece, "run": int(re.search(r"run(\d+)", path).group(1)),
                         "stiffness_N_per_mm": k, "max_force_N": float(y.max()),
                         "compression_at_max_mm": float(x[-1]),
                         "compression_at_10N_mm": float(x[np.argmax(y >= 10)]),
                         "compression_at_20N_mm": float(x[np.argmax(y >= 20)])})
            runs.append(np.interp(grid, x, y, right=np.nan))
        runs = np.array(runs)
        ok = np.isfinite(runs).all(axis=0)
        curves[piece] = (grid[ok], runs[:, ok].mean(axis=0), runs[:, ok].std(axis=0))
    return rows, curves


def on_skin():
    """Stretch of the skin under each piece."""
    with open(os.path.join(root, "log_sheet.csv"), newline="", encoding="utf-8") as fh:
        log = list(csv.DictReader(fh))
    rows = []
    for r in log:
        m = sm.measure(os.path.join(root, r["ref_file"]), os.path.join(root, r["file"]))
        lo, hi = float(r["force_lo_N"]), float(r["force_hi_N"])
        rows.append({"piece": r["piece"], "travel_mm": float(r["depth_mm"]), "force_N": 0.5 * (lo + hi),
                     "force_lo_N": lo, "force_hi_N": hi, "peak_stretch": m["peak"],
                     "region_mm2": m["area_mm2"], "stretch_integral_mm2": m["integral"], "file": r["file"]})
        print(f"  {r['file']:<28} {rows[-1]['force_N']:5.2f} N  peak stretch {m['peak']:.4f}  "
              f"region {m['area_mm2']:.0f} mm2", flush=True)
    return rows


def style(ax, xlabel, ylabel, title):
    """Labels, grid and borders of a plot."""
    ax.set_xlabel(xlabel, color=ink)
    ax.set_ylabel(ylabel, color=ink)
    ax.set_title(title, color=ink, fontsize=11, loc="left")
    ax.grid(color=rule, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def fig_mark10(curves, stats, path):
    """Figure of the pieces alone on the test stand."""
    fig, ax = plt.subplots(figsize=(8.2, 5.2), facecolor=surface)
    for piece in pieces:
        x, mean, sd = curves[piece]
        ax.fill_between(x, mean - sd, mean + sd, color=colour[piece], alpha=0.25, lw=0)
        k, ks = stats[piece]
        ax.plot(x, mean, color=colour[piece], lw=2, label=f"{piece}: {k:.1f} ± {ks:.2f} N/mm")
        ax.annotate(piece, (x[-1], mean[-1]), xytext=(0, 6), textcoords="offset points", ha="center",
                    color=ink, fontsize=10)
    ax.set_xlim(0, max(c[0][-1] for c in curves.values()) * 1.05)
    ax.set_ylim(0, 24.5)
    ax.legend(frameon=False, loc="lower right", title=f"stiffness ({fit_lo:.0f}–{fit_hi:.0f} N)")
    style(ax, "compression of the piece (mm)", "force (N)",
          "Pieces alone on the MARK-10: mean of 5 runs (band = ± 1 sd)")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=surface)
    plt.close(fig)


def fig_on_skin(rows, path):
    """Figure of force and signal on the skin."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0), facecolor=surface)
    for piece in pieces:
        r = [x for x in rows if x["piece"] == piece]
        t = [x["travel_mm"] for x in r]
        f = np.array([x["force_N"] for x in r])
        err = [f - [x["force_lo_N"] for x in r], [x["force_hi_N"] for x in r] - f]
        axes[0].errorbar(t, f, yerr=err, color=colour[piece], marker=marker[piece], ms=6, lw=1.6,
                         mec=surface, mew=1.0, capsize=2, label=piece)
        axes[1].plot(t, [x["peak_stretch"] for x in r], color=colour[piece], marker=marker[piece],
                     ms=6, lw=1.6, mec=surface, mew=1.0, label=piece)
        for ax, y, dy in ((axes[0], f[-1], 0), (axes[1], r[-1]["peak_stretch"], end_dy.get(piece, 0))):
            ax.annotate(piece, (t[-1], y), xytext=(7, dy), textcoords="offset points", va="center",
                        color=ink, fontsize=9)
    style(axes[0], "travel after touch (mm)", "MARK-10 force (N)", "On the skin: force")
    style(axes[1], "travel after touch (mm)", "peak stripe stretch (sensor)", "On the skin: sensor signal")
    for ax in axes:
        ax.set_xlim(0, 7.7)
        ax.set_ylim(0, None)
        ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=surface)
    plt.close(fig)


def fig_vs_stiffness(table, path):
    """Figure of the signals against the real stiffness."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), facecolor=surface)
    panels = (("signal_per_mm", "sensor signal per mm of travel", "Sensor signal per mm"),
              ("skin_force_per_mm", "MARK-10 force per mm of travel (N/mm)", "Force per mm on the skin"),
              ("stretch_per_N", "sensor signal per newton", "Sensor signal per newton"))
    for ax, (key, ylabel, title) in zip(axes, panels):
        for piece in pieces:
            t = table[piece]
            ax.errorbar(t["stiffness"], t[key], xerr=t["stiffness_sd"], color=colour[piece],
                        marker=marker[piece], ms=9, mec=surface, mew=1.2, capsize=2)
            ax.annotate(piece, (t["stiffness"], t[key]), xytext=point_offset[piece],
                        textcoords="offset points", color=ink, fontsize=10)
        ax.set_xlim(0, 36)
        ax.set_ylim(0, 1.25 * max(table[p][key] for p in pieces))
        style(ax, "true stiffness of the piece (N/mm, MARK-10)", ylabel, title)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=surface)
    plt.close(fig)


def write_csv(path, rows):
    """Write a list of dictionaries as a CSV file."""
    with open(path, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


def main():
    """Measure the three pieces and write the results."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=out)
    p.add_argument("--drop", default="P2", choices=all_pieces, help="piece left out (default P2)")
    args = p.parse_args()
    fig_dir = os.path.join(args.out, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    print("pieces alone (MARK-10 runs)")
    runs, curves = mark10_stiffness()
    write_csv(os.path.join(args.out, "mark10_stiffness_runs.csv"), runs)
    stats = {}
    for piece in pieces:
        k = np.array([r["stiffness_N_per_mm"] for r in runs if r["piece"] == piece])
        stats[piece] = (float(k.mean()), float(k.std(ddof=1)))
        print(f"  {piece}: {len(k)} runs, stiffness {k.mean():.2f} ± {k.std(ddof=1):.2f} N/mm "
              f"(min {k.min():.2f}, max {k.max():.2f})")

    print("\npieces on the skin (photos)")
    rows = [r for r in on_skin() if r["piece"] in pieces]
    write_csv(os.path.join(args.out, "pieces_on_skin.csv"), rows)

    table = {}
    for piece in pieces:
        r = [x for x in rows if x["piece"] == piece and x["travel_mm"] <= common_mm]
        t = np.array([x["travel_mm"] for x in r])
        allr = [x for x in rows if x["piece"] == piece]
        force = np.array([x["force_N"] for x in allr])
        peak = np.array([x["peak_stretch"] for x in allr])
        table[piece] = {
            "stiffness": stats[piece][0], "stiffness_sd": stats[piece][1],
            "signal_per_mm": float(np.polyfit(t, [x["peak_stretch"] for x in r], 1)[0]),
            "skin_force_per_mm": float(np.polyfit(t, [x["force_N"] for x in r], 1)[0]),
            "stretch_per_N": float((force * peak).sum() / (force ** 2).sum()),
            "max_travel": max(x["travel_mm"] for x in allr), "n_photos": len(allr)}

    fig_mark10(curves, stats, os.path.join(fig_dir, "piece_stiffness_mark10.png"))
    fig_on_skin(rows, os.path.join(fig_dir, "on_skin_force_and_signal.png"))
    fig_vs_stiffness(table, os.path.join(fig_dir, "signal_vs_stiffness.png"))

    lines = [f"# Stiffness of three pieces ({names})", "",
             "## Real stiffness (piece alone on the MARK-10, 5 runs per piece)", "",
             f"Stiffness = slope of force against compression between {fit_lo:.0f} and {fit_hi:.0f} N.", "",
             "| piece | stiffness (N/mm), mean ± sd | compression at 10 N (mm) | compression at 20 N (mm) |", "|---|---|---|---|"]
    for piece in pieces:
        r = [x for x in runs if x["piece"] == piece]
        lines.append(f"| {piece} | {stats[piece][0]:.2f} ± {stats[piece][1]:.2f} | "
                     f"{np.mean([x['compression_at_10N_mm'] for x in r]):.2f} | "
                     f"{np.mean([x['compression_at_20N_mm'] for x in r]):.2f} |")
    lines += ["", "## On the skin (photos + log sheet)", "",
              f"Slopes fitted between 0.5 and {common_mm:.1f} mm of travel, the range shared by the three pieces. "
              "The signal per newton is fitted on all the points of each piece.", "",
              "| piece | photos | max travel (mm) | force per mm (N/mm) | sensor signal per mm | sensor signal per N |",
              "|---|---|---|---|---|---|"]
    for piece in pieces:
        t = table[piece]
        lines.append(f"| {piece} | {t['n_photos']} | {t['max_travel']:.1f} | {t['skin_force_per_mm']:.1f} | "
                     f"{t['signal_per_mm']:.4f} | {t['stretch_per_N']:.5f} |")
    with open(os.path.join(args.out, "summary.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))
    print(f"\n-> {args.out}/ (summary.md, CSVs, figures/)")


if __name__ == "__main__":
    main()
