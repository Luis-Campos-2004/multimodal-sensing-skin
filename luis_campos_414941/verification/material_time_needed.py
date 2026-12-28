import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import identify_material_thermal as im

times = list(range(6, 87, 4))
problems = {"wood or metal": ["wood", "metal"],
            "metal, wood, air": ["metal", "wood", "air"],
            "all, glass = silicone": ["metal", "glass", "silicone", "wood", "air"]}
colours = ["#eb6834", "#2a78d6", "#8c8b85"]


def main():
    """Find how long the skin has to touch a material to identify it."""
    log = pd.read_csv(im.log_path, dtype=str).fillna("")
    log = log[log["kind"] == "trial"]
    ref = np.median(np.vstack([im.ring_rgb(pd.read_csv(os.path.join(im.curves_dir, im.stem_of(r) + ".csv")))
                               for _, r in log.iterrows()]), axis=0)
    curves = {im.stem_of(r): im.load_curve(im.stem_of(r), ref) for _, r in log.iterrows()}
    rows = []
    for t in times:
        f = []
        for _, r in log.iterrows():
            c = curves[im.stem_of(r)]
            dark = im.win(c["t"], c["dark"][:, 0], t - 3, t - 0.6)
            blue = im.win(c["t"], c["light"][:, 2], t - 3, t - 0.6) - im.win(c["t"], c["light"][:, 2], *im.win_start)
            f.append({"stem": im.stem_of(r), "kind": "trial", "material": r["material"], "round": int(r["round"]),
                      "L_end": dark, "db_end": blue})
        f = pd.DataFrame(f)
        row = {"t_s": t}
        for name, classes in problems.items():
            q = im.loro(f, ["L_end", "db_end"], classes, "nearest centroid")
            g = lambda s: s.replace({"glass": "glass/silicone", "silicone": "glass/silicone"})
            row[name] = int((g(q["true"]) == g(q["pred"])).sum())
            row[name + " n"] = len(q)
        rows.append(row)
    results = pd.DataFrame(rows)
    results.to_csv(os.path.join(im.out, "time_needed.csv"), index=False)
    fig, ax = plt.subplots(figsize=(8.6, 4.6), facecolor=im.surface)
    for (name, _), c in zip(problems.items(), colours):
        ax.plot(results["t_s"], 100 * results[name] / results[name + " n"], color=c, lw=2, marker="o", ms=5, label=f"{name} ({results[name + ' n'][0]} videos)")
    im.style(ax, "time since the start of the video (s)", "right answers (%)", "How long the skin has to stay on the material")
    ax.set_ylim(0, 105)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(im.out, "figures", "time_needed.png"), dpi=130, facecolor=im.surface)
    print(results.to_string(index=False))
    for name in problems:
        ok = (results[name] == results[name + " n"]).to_numpy()
        k = len(ok) - np.argmin(ok[::-1]) if not ok.all() else 0
        print(f"{name}: always right from {results['t_s'][k]} s on" if k < len(ok) else f"{name}: never steadily right")


if __name__ == "__main__":
    main()
