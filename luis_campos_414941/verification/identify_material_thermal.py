import argparse
import contextlib
import io
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from skimage.color import rgb2lab
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from temperature.color_prediction import ColorPredictor
from temperature.black_prediction import BlackPredictor

log_path = "data/raw/material_thermal/log_sheet.csv"
curves_dir = "results/material_thermal/curves"
out = "results/material_thermal_identification"
win_start = (1.5, 2.5)
win_end = (84.0, 88.0)
smooth = 11
laser_min_px = 200
materials = ["metal", "glass", "silicone", "wood"]
classes5 = materials + ["air"]
colour = {"metal": "#2a78d6", "wood": "#eb6834", "glass": "#1baf7a", "silicone": "#eda100", "air": "#8c8b85"}
marker = {"metal": "o", "glass": "s", "silicone": "^", "wood": "D", "air": "v"}
ink, ink2, rule, surface = "#0b0b0b", "#52514e", "#e1e0d9", "#fcfcfb"
cal_cols = ["Temperature", "R", "G", "B", "H", "S", "V", "L", "a", "b"]
feature_sets = {
    "A colour: L_end + db_end": ["L_end", "db_end"],
    "B temperature: T_end_dark + db_end": ["T_end_dark", "db_end"],
    "C colour, 4 features": ["L_end", "dL_end", "db_end", "dL_30"],
}


def stem_of(row):
    """Name of a video without its folder and extension."""
    return os.path.splitext(os.path.basename(row["file"]))[0]


def ring_rgb(d):
    """Colour of the white ring of the housing."""
    return d[["ring_R", "ring_G", "ring_B"]].to_numpy()


def load_curve(stem, ring_ref=None):
    """Colour curves of one video."""
    d = pd.read_csv(os.path.join(curves_dir, stem + ".csv"))
    c = {"t": d["t_s"].to_numpy(), "raw": d, "rgb": {}}
    gain = 1.0
    if ring_ref is not None:
        ring = pd.DataFrame(ring_rgb(d)).rolling(smooth, center=True, min_periods=1).median().to_numpy()
        gain = ring_ref[None, :] / ring
    for s in ("light", "dark"):
        c["rgb"][s] = np.clip(d[[f"{s}_R", f"{s}_G", f"{s}_B"]].to_numpy() * gain, 0, 255)
        lab = rgb2lab(c["rgb"][s][None] / 255.0)[0]
        c[s] = pd.DataFrame(lab).rolling(smooth, center=True, min_periods=1).median().to_numpy()
    return c


def win(t, x, a, b):
    """Median of x (1-D or 2-D, along time) over a <= t < b."""
    sel = (t >= a) & (t < b)
    return np.nanmedian(x[sel], axis=0) if sel.any() else np.nan


def rgb_win(c, stripes, a, b):
    """Median colour of the stripes in a time window."""
    return win(c["t"], c["rgb"][stripes], a, b)


def laser_runs(t, px, min_px=laser_min_px, gap=0.5, min_len=0.3):
    """(start, end) of each stretch where the IR gun's red dot is seen through the skin."""
    on = px >= min_px
    runs, start, last = [], None, None
    for ti, o in zip(t, on):
        if o:
            if start is None or ti - last > gap:
                if start is not None:
                    runs.append((start, last))
                start = ti
            last = ti
    if start is not None:
        runs.append((start, last))
    return [(a, b) for a, b in runs if b - a >= min_len]


def ir_moments(t, px):
    """Which laser stretch is which IR reading."""
    runs = laser_runs(t, px)
    m = {}
    early = [r for r in runs if r[0] < 20]
    late = [r for r in runs if r[0] > 80]
    if early:
        m["before"] = early[0]
    if late:
        m["1m30"] = late[0]
        after = [r for r in late if r[0] > late[0][0] + 30]
        if after:
            m["2m30"] = after[0]
    return m


def detect_lift(t, x, t_max=125.0):
    """Moment the skin leaves the material, from x = dark-stripe a* + light-stripe b*."""
    sel = np.where((t >= 82) & (t <= t_max))[0]
    step = np.array([win(t, x, t[i], t[i] + 1) - win(t, x, t[i] - 1, t[i]) for i in sel])
    if step.max() < 0.3:
        return np.inf
    t_step = t[sel[np.argmax(step >= 0.5 * step.max())]]
    near = np.where((t >= t_step - 3) & (t <= t_step + 1))[0]
    return float(t[near[np.argmin(x[near])]])


def features(row, c):
    """Colour features and times of one video."""
    t, light, d = c["t"], c["light"], c["dark"]
    s_d, e_d = win(t, d, *win_start), win(t, d, *win_end)
    s_l, e_l = win(t, light, *win_start), win(t, light, *win_end)
    f = {"stem": stem_of(row), "kind": row["kind"], "material": row["material"], "round": int(row["round"]),
         "L_start": s_d[0], "L_end": e_d[0], "dL_end": e_d[0] - s_d[0], "db_end": e_l[2] - s_l[2],
         "dL_10": win(t, d[:, 0], 9.5, 10.5) - s_d[0], "dL_30": win(t, d[:, 0], 29, 31) - s_d[0],
         "dL_55": win(t, d[:, 0], 55, 60) - s_d[0], "db_55": win(t, light[:, 2], 55, 60) - s_l[2],
         "dE_light": float(np.linalg.norm(e_l - s_l)), "dE_dark": float(np.linalg.norm(e_d - s_d))}
    contact_trial = row["kind"] == "trial" and row["material"] != "air"
    ir = ir_moments(t, c["raw"]["laser_px"].to_numpy())
    for k in ("before", "1m30", "2m30"):
        f[f"laser_{k}_start"], f[f"laser_{k}_end"] = ir.get(k, (np.nan, np.nan))
    tl = np.nan
    if contact_trial:
        if "1m30" in ir:
            tl = min(detect_lift(t, d[:, 1] + light[:, 2], ir["1m30"][1] + 1.0), ir["1m30"][0])
        else:
            tl = detect_lift(t, d[:, 1] + light[:, 2])
        tl = tl if np.isfinite(tl) else np.nan
    f["t_lift"] = tl
    f["recovery"] = (win(t, d[:, 0], t[-1] - 5, t[-1] + 1) - win(t, d[:, 0], tl + 3, tl + 5)
                     if np.isfinite(tl) else np.nan)
    f["duration_s"] = float(t[-1])
    for k in ("T_skin_before", "T_skin_1m30", "T_skin_2m30", "T_material_before",
              "T_material_1m30", "T_material_2m30"):
        f[k] = float(row[k]) if str(row[k]).strip() not in ("", "nan") else np.nan
    return f


def ir_windows(f, t_end):
    """(IR reading, time window of the colour it is compared with) for one video."""
    if f["kind"] == "control":
        return [("control", f["T_skin_before"], (5.0, 60.0), True)]
    tl = f["t_lift"]
    default = {"before": win_start, "1m30": (tl + 1, tl + 3) if np.isfinite(tl) else (89.0, 91.0),
               "2m30": (t_end - 2, t_end + 1)}
    w = {}
    for k, d in default.items():
        a, b = f[f"laser_{k}_start"], f[f"laser_{k}_end"]
        w[k] = (a, b + 0.1) if np.isfinite(a) else d
    cooling = f["T_skin_2m30"] <= f["T_skin_1m30"]
    return [("before", f["T_skin_before"], w["before"], True), ("1m30", f["T_skin_1m30"], w["1m30"], True),
            ("2m30", f["T_skin_2m30"], w["2m30"], bool(cooling))]


def calibration_table(table, curves, stripes, exclude_round=None):
    """Colour of the skin at every reading of the infrared gun."""
    rows = []
    for _, f in table.iterrows():
        if exclude_round is not None and f["round"] == exclude_round:
            continue
        c = curves[f["stem"]]
        for _, t, (a, b), cooling in ir_windows(f, c["t"][-1]):
            if np.isfinite(t) and cooling:
                rgb, hsv, lab = ColorPredictor._pixel_to_all_spaces(*rgb_win(c, stripes, a, b))
                rows.append([t, *rgb, *hsv, *lab])
    return pd.DataFrame(rows, columns=cal_cols)


def make_predictor(cls, table):
    """Colour thermometer from a calibration table."""
    p = cls(io.StringIO(table.to_csv(index=False)), "Temperature", "auto", 3)
    with contextlib.redirect_stdout(io.StringIO()):
        p.load_reference()
    return p


def predict_curve(pred, c, stripes):
    """Temperature along a whole video."""
    t = np.array([pred.predict(rgb)[0] for rgb in c["rgb"][stripes]])
    return pd.Series(t).rolling(smooth, center=True, min_periods=1).median().to_numpy()


def temperature_parts(table, curves):
    """Liam's tables as they are, and recalibrated leave-one-round-out."""
    points, recal_curves = [], {}
    trials = table[table["kind"] == "trial"]
    for k in sorted(trials["round"].unique()):
        preds = {s: make_predictor(cls, calibration_table(table, curves, s, exclude_round=k))
                 for s, cls in (("light", ColorPredictor), ("dark", BlackPredictor))}
        for _, f in trials[trials["round"] == k].iterrows():
            c = curves[f["stem"]]
            recal_curves[f["stem"]] = {s: predict_curve(preds[s], c, s) for s in preds}
    for _, f in trials.iterrows():
        c = curves[f["stem"]]
        t = c["t"]
        liam_l, liam_d = c["raw"]["T_liam_color"].to_numpy(), c["raw"]["T_liam_black"].to_numpy()
        for moment, t_ir, (a, b), cooling in ir_windows(f, t[-1]):
            points.append({"stem": f["stem"], "material": f["material"], "round": f["round"],
                           "moment": moment, "cooling": cooling, "T_IR": t_ir,
                           "liam_light": win(t, liam_l, a, b), "liam_dark": win(t, liam_d, a, b),
                           "recal_light": win(t, recal_curves[f["stem"]]["light"], a, b),
                           "recal_dark": win(t, recal_curves[f["stem"]]["dark"], a, b)})
        table.loc[table["stem"] == f["stem"], "T_end_light"] = win(t, recal_curves[f["stem"]]["light"], *win_end)
        table.loc[table["stem"] == f["stem"], "T_end_dark"] = win(t, recal_curves[f["stem"]]["dark"], *win_end)
        table.loc[table["stem"] == f["stem"], "T_end_liam_dark"] = win(t, liam_d, *win_end)
    return pd.DataFrame(points), recal_curves


def loro(f, cols, classes, model):
    """Leave-one-round-out. Features standardised with the training rounds only."""
    d = f[f["material"].isin(classes) & (f["kind"] == "trial")]
    out = []
    for k in sorted(d["round"].unique()):
        tr, te = d[d["round"] != k], d[d["round"] == k]
        mu, sd = tr[cols].mean(), tr[cols].std(ddof=0).replace(0, 1)
        xtr, xte = ((tr[cols] - mu) / sd).to_numpy(), ((te[cols] - mu) / sd).to_numpy()
        if model == "nearest centroid":
            labels = sorted(tr["material"].unique())
            cent = np.array([xtr[tr["material"].to_numpy() == m].mean(axis=0) for m in labels])
            pred = [labels[i] for i in np.argmin(((xte[:, None, :] - cent[None]) ** 2).sum(-1), axis=1)]
        else:
            pred = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(
                xtr, tr["material"]).predict(xte)
        out += [{"stem": s, "round": k, "true": m, "pred": p} for s, m, p in zip(te["stem"], te["material"], pred)]
    return pd.DataFrame(out)


def confusion(p, classes):
    """Table of true against predicted materials."""
    m = pd.crosstab(pd.Categorical(p["true"], classes), pd.Categorical(p["pred"], classes), dropna=False)
    return m.reindex(index=classes, columns=classes, fill_value=0)


def style(ax, xlabel, ylabel, title):
    """Labels, grid and borders of a plot."""
    ax.set_xlabel(xlabel, color=ink)
    ax.set_ylabel(ylabel, color=ink)
    ax.set_title(title, color=ink, fontsize=11, loc="left")
    ax.grid(color=rule, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=ink2)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(ink2)


def fig_curves(table, curves, path):
    """Figure of the colour curves."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), facecolor=surface)
    for ax, (stripes, j, ylabel, title) in zip(axes, (
            ("dark", 0, "dark-stripe L*", "Dark stripes get darker as the skin cools"),
            ("light", 2, "light-stripe b*  (negative = blue)", "The blue pigment appears only on metal"))):
        ax.axvspan(*win_end, color=rule, alpha=0.7, lw=0, zorder=0)
        for m in classes5:
            for _, f in table[(table["material"] == m) & (table["kind"] == "trial")].iterrows():
                c = curves[f["stem"]]
                ax.plot(c["t"], c[stripes][:, j], color=colour[m], lw=1.1, alpha=0.9,
                        label=m if f["round"] == 1 else None)
                if np.isfinite(f["t_lift"]):
                    ax.plot(f["t_lift"], win(c["t"], c[stripes][:, j], f["t_lift"] - 0.5, f["t_lift"]),
                            marker="|", ms=12, mew=2, color=ink2)
        ax.text(np.mean(win_end), ax.get_ylim()[1], "features\n84–88 s", ha="center", va="top",
                color=ink2, fontsize=8)
        style(ax, "time from contact (s)  ·  | = skin lifted", ylabel, title)
    axes[0].legend(frameon=False, loc="lower left", fontsize=9, labelcolor=ink)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=surface)
    plt.close(fig)


def fig_features(f, path):
    """Figure of the colour features."""
    t = f[f["kind"] == "trial"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), facecolor=surface)
    for ax, (x, xlabel) in zip(axes, (("L_end", "dark-stripe L* at 84–88 s (colour)"),
                                      ("T_end_dark", "temperature at 84–88 s, recalibrated (°C)"))):
        for m in classes5:
            s = t[t["material"] == m]
            ax.scatter(s[x], s["db_end"], marker=marker[m], s=80, color=colour[m],
                       edgecolor=surface, linewidth=1.2, zorder=3, label=m)
            ax.annotate(m, (s[x].mean(), s["db_end"].mean()), xytext=(0, 14 if m != "metal" else -20),
                        textcoords="offset points", ha="center", color=ink, fontsize=10)
        style(ax, xlabel, "change of light-stripe b*", "")
    axes[0].set_title("Each video at the end of contact (4 rounds)", color=ink, fontsize=11, loc="left")
    axes[1].set_title("Same, colour turned into temperature (Liam's k-NN, new table)", color=ink,
                      fontsize=11, loc="left")
    axes[0].legend(frameon=False, loc="center right", fontsize=9, labelcolor=ink)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=surface)
    plt.close(fig)


def fig_temperature(p, path):
    """Figure of the temperature read against the infrared gun."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4), facecolor=surface)
    lo, hi = 18, 72
    for ax, (cols, title) in zip(axes, (
            (("liam_light", "liam_dark"), "Liam's tables as they are"),
            (("recal_light", "recal_dark"), "Liam's k-NN, table from this session (leave one round out)"))):
        ax.plot([lo, hi], [lo, hi], color=ink2, lw=1, ls=(0, (4, 3)), zorder=1)
        q, w = p[p["cooling"]], p[~p["cooling"]]
        for col, mk, lab in zip(cols, ("o", "s"), ("light stripes (ColorPredictor)", "dark stripes (BlackPredictor)")):
            ax.scatter(q["T_IR"], q[col], marker=mk, s=40, facecolor="none" if mk == "s" else colour["metal"],
                       edgecolor=colour["metal"] if mk == "s" else surface, linewidth=1.2, zorder=3, label=lab)
        ax.scatter(w["T_IR"], w[cols[1]], marker="x", s=36, color=colour["air"], linewidth=1.2, zorder=2,
                   label="dark, skin re-warming after the lift (not in the table)")
        rm = [np.sqrt(np.nanmean((q[c] - q["T_IR"]) ** 2)) for c in cols]
        ax.text(0.03, 0.97, f"RMSE (cooling points) light {rm[0]:.1f} °C · dark {rm[1]:.1f} °C",
                transform=ax.transAxes, va="top", color=ink, fontsize=10)
        ax.set_xlim(25, 43)
        ax.set_ylim(lo, hi)
        style(ax, "skin temperature from the IR gun (°C)", "temperature from the colour (°C)", title)
    axes[1].set_ylim(25, 43)
    axes[0].legend(frameon=False, loc="lower right", fontsize=9, labelcolor=ink)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=surface)
    plt.close(fig)


def fig_confusion(mats, path):
    """Figure of the confusion tables."""
    fig, axes = plt.subplots(1, len(mats), figsize=(5.6 * len(mats), 4.8), facecolor=surface)
    for ax, (title, m) in zip(np.atleast_1d(axes), mats.items()):
        v = m.to_numpy()
        ax.imshow(v, cmap="Blues", vmin=0, vmax=max(4, v.max()))
        for i in range(v.shape[0]):
            for j in range(v.shape[1]):
                if v[i, j]:
                    ax.text(j, i, str(v[i, j]), ha="center", va="center", fontsize=12,
                            color=surface if v[i, j] >= 3 else ink)
        ax.set_xticks(range(len(m.columns)), m.columns, color=ink)
        ax.set_yticks(range(len(m.index)), m.index, color=ink)
        ax.set_xlabel("predicted", color=ink)
        ax.set_ylabel("true", color=ink)
        ax.set_title(title, color=ink, fontsize=11, loc="left")
        for s in ax.spines.values():
            s.set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=surface)
    plt.close(fig)


def fig_temperature_curves(table, curves, recal, p, path):
    """Figure of the temperature along each video."""
    fig, ax = plt.subplots(figsize=(9.5, 5.2), facecolor=surface)
    for m in classes5:
        for _, f in table[(table["material"] == m) & (table["kind"] == "trial")].iterrows():
            ax.plot(curves[f["stem"]]["t"], recal[f["stem"]]["dark"], color=colour[m], lw=1.1,
                    label=m if f["round"] == 1 else None)
    s = p[p["moment"] == "1m30"]
    for m in classes5:
        q = s[s["material"] == m]
        lifts = table.set_index("stem").loc[q["stem"], "t_lift"].fillna(90.0).to_numpy() + 2
        ax.scatter(lifts, q["T_IR"], marker=marker[m], s=55, color=colour[m], edgecolor=ink, lw=0.8, zorder=4)
    style(ax, "time from contact (s)", "temperature from the dark stripes (°C)",
          "Recalibrated temperature of the skin; markers = IR gun just after the lift")
    ax.legend(frameon=False, loc="upper right", fontsize=9, labelcolor=ink)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=surface)
    plt.close(fig)


def ms(x):
    """Mean and standard deviation as text."""
    x = np.asarray(x, float)
    return f"{np.nanmean(x):.2f} ± {np.nanstd(x, ddof=1):.2f}"


def separability(f, col):
    """Cohen's d between each pair of materials and whether their 4 values overlap."""
    rows = []
    for i, a in enumerate(materials):
        for b in materials[i + 1:]:
            xa, xb = f.loc[f["material"] == a, col].to_numpy(), f.loc[f["material"] == b, col].to_numpy()
            d = abs(xa.mean() - xb.mean()) / np.sqrt((xa.var(ddof=1) + xb.var(ddof=1)) / 2)
            overlap = not (xa.max() < xb.min() or xb.max() < xa.min())
            rows.append((f"{a} – {b}", d, "yes" if overlap else "no"))
    return rows


def write_summary(table, points, results, conf, path):
    """Write the summary of the material identification."""
    t = table[table["kind"] == "trial"]
    c = table[table["kind"] == "control"]
    lines = []
    lines.append("# Material identification by temperature (session of 19-20 Nov 2026)\n")
    lines.append("Skin heated to ~40 °C, placed on metal, glass, wood and silicone at room temperature; "
             "4 rounds (round 5 was not acquired), 4 pressing controls (cold skin) and 4 air controls. "
             "Colour measured in a central disc (0.8 of the skin radius), light and dark stripes separated with "
             "the detector of Liam (`get_stripes` + `build_masks`, unchanged). "
             "The video starts with the skin in the air, just off the bed (laser of the \"before\" reading at 0.3-3.7 s), "
             "and the contact follows; lift at 90-92 s (silicone r4: ~117 s). "
             "Features measured at 84-88 s of video, before the earliest lift.\n")
    rm = lambda c, s=points: np.sqrt(np.nanmean((s[c] - s["T_IR"]) ** 2))
    a4, a5 = results[(list(feature_sets)[0], "nearest centroid")]
    q = points[points["cooling"]]
    lines.append("## Conclusion\n")
    lines.append(f"- With 2 colour features (L* of the dark stripes and Δb* of the light ones at 84-88 s), trained on 3 "
             f"rounds and tested on the 4th: **{a4[0]}/{a4[1]} material videos right**, {a5[0]}/{a5[1]} with air. "
             f"With glass and silicone as one group: {a4[2]}/{a4[1]} and {a5[2]}/{a5[1]}.")
    lines.append("- Metal, wood and air are always told apart. **Glass and silicone are not separated by temperature**: the "
             "IR gun also gives the same skin temperature at 1m30 on both "
             f"({ms(t.loc[t.material == 'glass', 'T_skin_1m30'])} vs "
             f"{ms(t.loc[t.material == 'silicone', 'T_skin_1m30'])} °C). Measured order: metal > glass ≈ silicone "
             "> wood > air (the protocol expected metal > glass > silicone ≥ wood).")
    lines.append(f"- The calibration tables of Liam do not fit this skin and camera (RMSE {rm('liam_dark'):.0f} °C); "
             f"the same k-NN with a table from this session gives {rm('recal_dark', q):.1f} °C (dark stripes, "
             "cooling points, leaving one round out).")
    mb = t.loc[t.material == "metal", "db_end"]
    ob = t.loc[t.material.isin(["glass", "silicone", "wood"]), "db_end"]
    lines.append(f"- Metal is the only one that brings the blue pigment back (Δb* {ms(mb)}, against "
             f"{ob.min():.1f} to {ob.max():.1f} for the others); it is the strongest feature.\n")
    lines.append("## 1. The tables of Liam, as they are\n")
    lines.append(f"RMSE against the IR gun (n = {len(points)} readings): light stripes (ColorPredictor) "
             f"{rm('liam_light'):.1f} °C, dark stripes (BlackPredictor) {rm('liam_dark'):.1f} °C. "
             "The skin at 40 °C comes out at "
             f"{np.nanmedian(points.loc[points.moment == 'before', 'liam_light']):.0f} °C (light) and "
             f"{np.nanmedian(points.loc[points.moment == 'before', 'liam_dark']):.0f} °C (dark). "
             "The tables were made with another skin (no stripes, one colour) and another camera, and above ~33 °C "
             "all rows of the table have almost the same colour, so the k-NN picks between 35 and 75 °C almost at random. "
             "**The code of Liam works; his table does not fit this skin.**\n")
    lines.append("## 2. The same k-NN with a table from this session\n")
    lines.append("Table = skin colour at the moment of each IR reading, given by the red dot of the gun laser seen "
             "through the skin (the laser pixels are left out of the mean). Without laser in the video: skin T before -> 1.5-2.5 s, "
             "skin T 1m30 -> 1-3 s after the lift (air: 89-91 s), skin T 2m30 -> last 2 s (the 2m30 laser "
             "almost never shows: it was read at the end or after the video stopped). Skin T 2m30 is used only when the skin "
             "was still cooling. Controls at ~21 °C. To predict one round, that round is left out of the table. "
             "The 2m30 points of metal, glass and silicone are left out: the skin warms up again after the lift and the "
             "pigment loses its colour at another temperature when warming (hysteresis).\n")
    lines.append("| moment | n | RMSE light (°C) | RMSE dark (°C) |\n|---|---|---|---|")
    for mo, lab in (("before", "before (skin ~40 °C, colour saturated above ~33 °C)"),
                    ("1m30", "1m30 (right after the lift)"), ("2m30", "2m30")):
        for cool, tag in ((True, ""), (False, " - warming up again, not in the table")):
            s = points[(points["moment"] == mo) & (points["cooling"] == cool)]
            if len(s):
                lines.append(f"| {lab}{tag} | {len(s)} | {rm('recal_light', s):.2f} | {rm('recal_dark', s):.2f} |")
    q = points[points["cooling"]]
    lines.append(f"| all cooling points | {len(q)} | {rm('recal_light', q):.2f} | {rm('recal_dark', q):.2f} |\n")
    lines.append("## 3. Features per material (mean ± sd, 4 rounds)\n")
    lines.append("| material | L* dark 84-88 s | ΔL* dark | Δb* light | ΔL* 0-30 s | T 84-88 s recalibrated (°C) "
             "| skin T IR 1m30 (°C) | material T IR 1m30 (°C) | lift (s) |\n|---|---|---|---|---|---|---|---|---|")
    for m in classes5:
        s = t[t["material"] == m]
        lines.append(f"| {m} | {ms(s.L_end)} | {ms(s.dL_end)} | {ms(s.db_end)} | {ms(s.dL_30)} | {ms(s.T_end_dark)} "
                 f"| {ms(s.T_skin_1m30)} | {ms(s.T_material_1m30) if m != 'air' else '–'} "
                 f"| {', '.join(f'{v:.1f}' for v in s.t_lift) if m != 'air' else '–'} |")
    lines.append("\nPressing controls (cold skin, ~21 °C), from the start to 55-60 s, still in contact: ΔL* dark "
             + ", ".join(f"{r.material} {r.dL_55:+.2f}" for _, r in c.iterrows())
             + "; Δb* light " + ", ".join(f"{r.material} {r.db_55:+.2f}" for _, r in c.iterrows())
             + ". Pressing without a temperature difference does not change the colour: there is nothing to subtract. "
             "(In the silicone control the skin was lifted at ~75 s and L* drops by "
             f"{c.loc[c.material == 'silicone', 'dL_end'].iloc[0] - c.loc[c.material == 'silicone', 'dL_55'].iloc[0]:+.2f} "
             "without a change of temperature: this is the size of the optical effect of replacing the material by air behind the skin.)\n")
    lines.append("Separation between pairs (Cohen's d; \"overlap\" = the 4 values of one material fall within those of the other):\n")
    lines.append("| pair | L* 84-88 s: d | overlap | Δb* light: d | overlap | recalibrated T: d | overlap |\n"
             "|---|---|---|---|---|---|---|")
    sa, sb, sc = (separability(t, c) for c in ("L_end", "db_end", "T_end_dark"))
    for (p, d1, o1), (_, d2, o2), (_, d3, o3) in zip(sa, sb, sc):
        lines.append(f"| {p} | {d1:.1f} | {o1} | {d2:.1f} | {o2} | {d3:.1f} | {o3} |")
    lines.append("\n## 4. Identification (trained on 3 rounds, tested on the 4th; 16 material videos, 20 with air)\n")
    lines.append("\"glass = silicone\": a confusion between glass and silicone counts as right (the groups that the "
             "skin temperature can separate: metal | glass or silicone | wood | air).\n")
    lines.append("| features | classifier | 4 materials | 4 materials, glass = silicone | 4 materials + air "
             "| + air, glass = silicone |\n|---|---|---|---|---|---|")
    pc = lambda k, n: f"{k}/{n} ({100 * k / n:.0f} %)"
    for (name, model), (a4, a5) in results.items():
        lines.append(f"| {name} | {model} | {pc(a4[0], a4[1])} | {pc(a4[2], a4[1])} | {pc(a5[0], a5[1])} "
                 f"| {pc(a5[2], a5[1])} |")
    lines.append("")
    for title, matrix in conf.items():
        lines.append(f"Confusion matrix - {title} (rows = true, columns = predicted):\n")
        lines.append("| | " + " | ".join(matrix.columns) + " |\n|---" * 1 + "|---" * len(matrix.columns) + "|")
        for m, r in matrix.iterrows():
            lines.append(f"| **{m}** | " + " | ".join(str(v) for v in r) + " |")
        lines.append("")
    dpath = os.path.join(os.path.dirname(path), "contact_deformation.csv")
    if os.path.exists(dpath):
        d = pd.read_csv(dpath)
        lines.append("## 5. Mechanical channel (verification/check_contact_deformation.py)\n")
        lines.append("Stripe phase (FTP of Liam) in contact (86 s) against the free skin 6 s after the lift; "
                 "air: 86 s against 140 s, both free.\n")
        lines.append("| material | mean deformation (rad) | strain (x1000 rad/px) |\n|---|---|---|")
        for m in classes5:
            s = d[d["material"] == m]
            lines.append(f"| {m} | {s.deform.mean():.4f} ± {s.deform.std(ddof=1):.4f} | {ms(1000 * s.strain)} |")
        lines.append("\nWith the skin resting under its own weight on a flat surface, the deformation is small and silicone "
                 "is not told apart from glass: for the mechanical signal to separate silicone, the press needs a "
                 "known force (MARK-10).\n")
    lines.append("## Timeline of each video (s from the start of the video)\n")
    lines.append("Laser = red dot of the IR gun seen through the skin, that is, the exact moment of the reading.\n")
    lines.append("| video | laser \"before\" | lift (colour) | laser 1m30 | laser 2m30 | duration |\n|---|---|---|---|---|---|")
    fmt = lambda a, b: f"{a:.1f}–{b:.1f}" if np.isfinite(a) else "–"
    for _, f in table.sort_values(["kind", "round", "material"]).iterrows():
        lines.append(f"| {f['stem']} | {fmt(f.laser_before_start, f.laser_before_end)} | "
                 f"{f.t_lift:.1f} | {fmt(f.laser_1m30_start, f.laser_1m30_end)} | "
                 f"{fmt(f.laser_2m30_start, f.laser_2m30_end)} | {f.duration_s:.1f} |".replace("| nan |", "| – |"))
    lines.append("")
    lines.append("Figures: `figures/curves.png`, `figures/features.png`, `figures/temperature_vs_ir.png`, "
             "`figures/temperature_curves.png`, `figures/confusion.png`; stripe masks in "
             "`results/material_thermal/figures/stripe_masks.png`.\n")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))


def main():
    """Identify the materials and write the results."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--log", default=log_path)
    p.add_argument("--out", default=out)
    p.add_argument("--norm", choices=("ring", "none"), default="ring",
                   help="ring: correct illumination with the white housing ring (default); none: raw colour")
    a = p.parse_args()
    os.makedirs(os.path.join(a.out, "figures"), exist_ok=True)
    log = pd.read_csv(a.log, dtype=str).fillna("")
    ring_ref = None
    if a.norm == "ring":
        ring_ref = np.median(np.vstack([ring_rgb(pd.read_csv(os.path.join(curves_dir, stem_of(r) + ".csv")))
                                        for _, r in log.iterrows()]), axis=0)
        print("ring reference RGB", np.round(ring_ref, 1))
    curves, feats = {}, []
    for _, row in log.iterrows():
        stem = stem_of(row)
        curves[stem] = load_curve(stem, ring_ref)
        feats.append(features(row, curves[stem]))
    f = pd.DataFrame(feats)

    points, recal = temperature_parts(f, curves)
    calibration_table(f, curves, "dark").to_csv(os.path.join(a.out, "calibration_session_dark.csv"), index=False)
    calibration_table(f, curves, "light").to_csv(os.path.join(a.out, "calibration_session_light.csv"), index=False)

    results, preds, conf = {}, [], {}
    for name, cols in feature_sets.items():
        for model in ("nearest centroid", "LDA"):
            acc = []
            for classes in (materials, classes5):
                q = loro(f, cols, classes, model)
                grp = lambda s: s.replace({"glass": "glass/silicone", "silicone": "glass/silicone"})
                acc.append((int((q["true"] == q["pred"]).sum()), len(q),
                            int((grp(q["true"]) == grp(q["pred"])).sum())))
                preds.append(q.assign(features=name, model=model, n_classes=len(classes)))
                if name.startswith("A") and model == "nearest centroid":
                    conf[f"A, nearest centroid, {len(classes)} classes"] = confusion(q, classes)
            results[(name, model)] = acc

    f.round(4).to_csv(os.path.join(a.out, "features.csv"), index=False)
    points.round(3).to_csv(os.path.join(a.out, "temperature_points.csv"), index=False)
    pd.concat(preds).to_csv(os.path.join(a.out, "predictions.csv"), index=False)
    fig_curves(f, curves, os.path.join(a.out, "figures", "curves.png"))
    fig_features(f, os.path.join(a.out, "figures", "features.png"))
    fig_temperature(points, os.path.join(a.out, "figures", "temperature_vs_ir.png"))
    fig_temperature_curves(f, curves, recal, points, os.path.join(a.out, "figures", "temperature_curves.png"))
    fig_confusion(conf, os.path.join(a.out, "figures", "confusion.png"))
    write_summary(f, points, results, conf, os.path.join(a.out, "summary.md"))

    print(f[f.kind == "trial"][["stem", "t_lift", "L_end", "dL_end", "db_end", "dL_30", "T_end_dark",
                                "T_skin_1m30"]].round(2).to_string(index=False))
    for (name, model), (a4, a5) in results.items():
        print(f"{name:40s} {model:17s} 4 materials {a4[0]}/{a4[1]} (glass=silicone {a4[2]})"
              f"   +air {a5[0]}/{a5[1]} (glass=silicone {a5[2]})")
    print(f"written to {a.out}/")


if __name__ == "__main__":
    main()
