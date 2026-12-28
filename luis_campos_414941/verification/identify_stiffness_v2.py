import argparse
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

f_lo, f_hi = 5.0, 20.0
common_mm = 3.0
all_pieces = ["P1", "P2", "P3", "P4"]
drop = next((b for a, b in zip(sys.argv, sys.argv[1:]) if a == "--drop"), "P2")
pieces = [q for q in all_pieces if q != drop]
tag = "_v2" if drop == "P2" else f"_v2_without_{drop}"
names = f"{pieces[0]}, {pieces[1]} and {pieces[2]}"
out = "results/stiffness_identification" + tag
skin_csv = f"results/stiffness{tag}/pieces_on_skin.csv"
runs_csv = f"results/stiffness{tag}/mark10_stiffness_runs.csv"
colour = dict(zip(all_pieces, ["#1baf7a", "#2a78d6", "#eb6834", "#eda100"]))
marker = dict(zip(all_pieces, ["o", "s", "^", "D"]))
ink, ink2, rule, surface = "#0b0b0b", "#52514e", "#e1e0d9", "#fcfcfb"


def read(path):
    """Read a CSV file as a list of dictionaries."""
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def travel_at(force, travel, target):
    """Travel at which the force reaches `target` (linear between the measured points)."""
    return float(np.interp(target, force, travel))


def indices():
    """Stiffness indices of every piece."""
    skin, runs = read(skin_csv), read(runs_csv)
    out = {}
    for p in pieces:
        r = sorted((x for x in skin if x["piece"] == p), key=lambda x: float(x["travel_mm"]))
        t = np.array([float(x["travel_mm"]) for x in r])
        f = np.array([float(x["force_N"]) for x in r])
        s = np.array([float(x["peak_stretch"]) for x in r])
        k = np.array([float(x["stiffness_N_per_mm"]) for x in runs if x["piece"] == p])
        common = t <= common_mm
        d_skin_travel = travel_at(f, t, f_hi) - travel_at(f, t, f_lo)
        out[p] = {"true_k": float(k.mean()), "true_k_sd": float(k.std(ddof=1)),
                  "stretch_per_mm": float(np.polyfit(t[common], s[common], 1)[0]),
                  "stretch_per_N": float((f * s).sum() / (f ** 2).sum()),
                  "travel_5to20": d_skin_travel,
                  "piece_5to20": (f_hi - f_lo) / float(k.mean())}
        out[p]["skin_5to20"] = out[p]["travel_5to20"] - out[p]["piece_5to20"]
    for p in pieces:
        skin_part = np.mean([out[q]["skin_5to20"] for q in pieces if q != p])
        piece_part = out[p]["travel_5to20"] - skin_part
        out[p]["skin_from_others"] = float(skin_part)
        out[p]["k_estimated"] = (f_hi - f_lo) / piece_part if piece_part > 0 else float("nan")
        out[p]["k_error_pct"] = 100 * (out[p]["k_estimated"] / out[p]["true_k"] - 1)
    return out


def style(ax, xlabel, ylabel, title):
    """Labels, grid and borders of a plot."""
    ax.set_xlabel(xlabel, color=ink)
    ax.set_ylabel(ylabel, color=ink)
    ax.set_title(title, color=ink, fontsize=11, loc="left")
    ax.grid(color=rule, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def figure(ix, path):
    """Figure of the indices and of the stiffness read."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), facecolor=surface)
    ax = axes[0]
    for p in pieces:
        ax.scatter(ix[p]["stretch_per_mm"], 1000 * ix[p]["stretch_per_N"], marker=marker[p], s=110,
                   color=colour[p], edgecolor=surface, linewidth=1.2, zorder=3)
        ax.annotate(f"{p}  ({ix[p]['true_k']:.1f} N/mm)", (ix[p]["stretch_per_mm"], 1000 * ix[p]["stretch_per_N"]),
                    xytext=(9, 7) if p != "P4" else (-9, -18), ha="left" if p != "P4" else "right",
                    textcoords="offset points", color=ink, fontsize=10)
    ax.set_xlim(0, 0.034)
    ax.set_ylim(0, 5.6)
    style(ax, "stretch per mm of travel (sensor + travel)", "stretch per newton, ×1000 (sensor + force)",
          "The three pieces in the two sensor indices")
    ax = axes[1]
    top = 36
    ax.plot([0, top], [0, top], color=ink2, lw=1, ls=(0, (4, 3)), zorder=1)
    for p in pieces:
        ax.errorbar(ix[p]["true_k"], ix[p]["k_estimated"], xerr=ix[p]["true_k_sd"], marker=marker[p], ms=10,
                    color=colour[p], mec=surface, mew=1.2, capsize=2, zorder=3)
        ax.annotate(f"{p}  ({ix[p]['k_error_pct']:+.0f}%)", (ix[p]["true_k"], ix[p]["k_estimated"]),
                    xytext=(9, -12), textcoords="offset points", color=ink, fontsize=10)
    ax.set_xlim(0, top)
    ax.set_ylim(0, top)
    style(ax, "true stiffness (N/mm, piece alone on the MARK-10)",
          "stiffness from force and travel on the skin (N/mm)",
          "Stiffness recovered on the skin (skin part from the other 2 pieces)")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=surface)
    plt.close(fig)


def main():
    """Identify the stiffness of the three pieces and write the results."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=out)
    p.add_argument("--drop", default="P2", choices=all_pieces, help="piece left out (default P2)")
    args = p.parse_args()
    os.makedirs(os.path.join(args.out, "figures"), exist_ok=True)
    ix = indices()
    with open(os.path.join(args.out, "indices.csv"), "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=["piece"] + list(ix["P1"]))
        wr.writeheader()
        for q in pieces:
            wr.writerow({"piece": q, **ix[q]})
    figure(ix, os.path.join(args.out, "figures", "identification.png"))

    order = lambda key, rev: " > ".join(sorted(pieces, key=lambda q: ix[q][key], reverse=rev))
    lines = [f"# Stiffness identification of pieces {names}", "",
             "## Indices measured on the skin, against the real stiffness", "",
             "| piece | real stiffness (N/mm) | A: stretch per mm | B: stretch per N (x1000) |", "|---|---|---|---|"]
    for q in pieces:
        lines.append(f"| {q} | {ix[q]['true_k']:.2f} ± {ix[q]['true_k_sd']:.2f} | {ix[q]['stretch_per_mm']:.4f} | "
                     f"{1000 * ix[q]['stretch_per_N']:.2f} |")
    lines += ["", f"- Real order, from stiffest to softest: {order('true_k', True)}.",
              f"- Order by index A (more signal per mm = stiffer): {order('stretch_per_mm', True)}.",
              f"- Order by index B (less signal per newton = stiffer): {order('stretch_per_N', False)}.", "",
              f"## C: stiffness recovered from force and travel on the skin ({f_lo:.0f} to {f_hi:.0f} N)", "",
              "| piece | travel on the skin (mm) | compression of the piece alone (mm) | skin part (mm) | "
              "skin part from the other 2 (mm) | estimated stiffness (N/mm) | real (N/mm) | error (%) |",
              "|---|---|---|---|---|---|---|---|"]
    for q in pieces:
        x = ix[q]
        lines.append(f"| {q} | {x['travel_5to20']:.2f} | {x['piece_5to20']:.2f} | {x['skin_5to20']:.2f} | "
                     f"{x['skin_from_others']:.2f} | {x['k_estimated']:.1f} | {x['true_k']:.1f} | {x['k_error_pct']:+.0f} |")
    skin = np.array([ix[q]["skin_5to20"] for q in pieces])
    lines += ["", f"The skin compresses {skin.mean():.2f} ± {skin.std(ddof=1):.2f} mm between {f_lo:.0f} and {f_hi:.0f} N "
              f"(mean ± sd over the three pieces), that is ~{(f_hi - f_lo) / skin.mean():.0f} N/mm.",
              f"Order by the estimated stiffness: {order('k_estimated', True)}."]
    with open(os.path.join(args.out, "summary.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\n-> {args.out}/ (summary.md, indices.csv, figures/identification.png)")


if __name__ == "__main__":
    main()
