import argparse
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

cal_csv = "data/processed/csv_files/force_vs_mean_width_ratio_frequency.csv"


def load_audit(path):
    """Read the audit CSV and reduce it to one row per force level."""
    df = pd.read_csv(path)

    def to_force(name):
        """Force written in a folder name."""
        try:
            return float(str(name).strip().rstrip("Nn"))
        except ValueError:
            return np.nan

    df["force_N"] = df["folder"].map(to_force)

    ref = df[df["force_N"].isna()]
    loaded = df[df["force_N"].notna()].copy()

    g = loaded.groupby("force_N").agg(
        period_mean=("period_px", "mean"),
        period_std=("period_px", "std"),
        sharp_mean=("sharpness", "mean"),
        snr_mean=("carrier_snr", "mean"),
        n=("period_px", "size"),
    ).reset_index().sort_values("force_N")


    ref_period = ref["period_px"].mean() if len(ref) else np.nan
    return g, ref_period


def fig_period_vs_load(g, ref_period, outdir):
    """Figure of the stripe period against the force."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.errorbar(g.force_N, g.period_mean, yerr=g.period_std,
                fmt="o-", capsize=3, lw=1.3, ms=4, label="measured")


    if np.isfinite(ref_period):
        ax.axhline(ref_period, ls="--", lw=1, color="0.5",
                   label=f"reference ({ref_period:.3f} px)")


    k = 4
    b, a = np.polyfit(g.force_N[:k], g.period_mean[:k], 1)
    xs = np.linspace(g.force_N.min(), g.force_N.max(), 50)
    ax.plot(xs, a + b * xs, ls=":", lw=1.2, color="C3",
            label="linear trend of the first 4 points")

    ax.set_xlabel("applied force (N)")
    ax.set_ylabel("stripe period (px)")
    ax.set_title("Stripe period vs load, response flattens at high force")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    p = os.path.join(outdir, "force_period_vs_load.png")
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def fig_linearity(outdir):
    """Invert Liam's own linear fit on his own calibration points."""
    if not os.path.exists(cal_csv):
        print(f"  (skipped force_linearity: {cal_csv} not found)")
        return None

    cal = pd.read_csv(cal_csv)
    f = cal["force_N"].values
    r = cal["mean_width_deformation_ratio"].values


    b, a = np.polyfit(f, r, 1)
    pred_f = (r - a) / b
    err = pred_f - f


    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(f, err, width=2.0, color=["C3" if abs(e) > 1 else "C0" for e in err])
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("applied force (N)")
    ax.set_ylabel("predicted - actual (N)")
    ax.set_title("Linear model tested on its own calibration points\n"
                 f"(arch shape = fitting a straight line to a curve; "
                 f"max error {np.abs(err).max():.1f} N)")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    p = os.path.join(outdir, "force_linearity.png")
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def fig_sensitivity(g, outdir):
    """Local slope: how many px of period change per newton."""
    f = g.force_N.values
    periods = g.period_mean.values
    mid = 0.5 * (f[1:] + f[:-1])
    sens = np.diff(periods) / np.diff(f)


    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(mid, sens * 1000, "o-", lw=1.3, ms=4)
    ax.set_xlabel("force (N)")
    ax.set_ylabel("sensitivity (milli-px per N)")
    ax.set_title("Sensitivity halves across the range — the sensor saturates")
    ax.grid(alpha=0.3)
    ax.set_ylim(bottom=0)
    fig.tight_layout()
    p = os.path.join(outdir, "force_sensitivity.png")
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def fig_noise(g, outdir):
    """Step between consecutive levels vs the scatter within a level."""
    f = g.force_N.values
    periods = g.period_mean.values
    s = g.period_std.values

    steps = np.abs(np.diff(periods))
    mid = 0.5 * (f[1:] + f[:-1])
    noise3 = 3.0 * 0.5 * (s[1:] + s[:-1])


    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(mid, steps, "o-", lw=1.3, ms=4, label="step between levels")
    ax.plot(mid, noise3, "s--", lw=1.3, ms=4, color="C3",
            label="3x within-level scatter")
    ax.fill_between(mid, 0, noise3, color="C3", alpha=0.12)
    ax.set_xlabel("force (N)")
    ax.set_ylabel("period change (px)")
    ax.set_title("Where the signal drops into the noise")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    p = os.path.join(outdir, "force_noise.png")
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def main():
    """Make the figures of the force audit."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit", default="audit_force.csv")
    ap.add_argument("--outdir", default="figures")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    g, ref_period = load_audit(args.audit)

    print(f"{len(g)} force levels, reference period = {ref_period:.4f} px\n")

    sig = 100 * (g.period_mean.max() - g.period_mean.min()) / g.period_mean.min()
    noi = 100 * (g.period_std / g.period_mean).mean()
    print(f"signal (period range)      : {sig:.3f} %")
    print(f"noise  (mean within-level) : {noi:.4f} %")
    print(f"signal / noise             : {sig / noi:.0f}")
    print(f"distinguishable levels (3s): {sig / (3 * noi):.0f}")

    first_step = g.period_mean.iloc[0] - ref_period
    print(f"\nreference -> {g.force_N.iloc[0]:.0f}N jump : {first_step:+.4f} px")
    print(f"typical later step          : "
          f"{np.median(np.diff(g.period_mean)):+.4f} px")

    if abs(first_step) > 2 * abs(np.median(np.diff(g.period_mean))):
        print("  ^ the first step is anomalously large — check the reference set")


    last = g.period_mean.iloc[-1] - g.period_mean.iloc[-2]
    last_noise = g.period_std.iloc[-1]
    print(f"\nlast step ({g.force_N.iloc[-2]:.0f}->{g.force_N.iloc[-1]:.0f}N): "
          f"{last:+.4f} px   vs within-level sigma {last_noise:.4f} px")
    if abs(last) < 3 * last_noise:
        print("  ^ below 3 sigma: these two levels are NOT distinguishable")

    print()
    for fn in (fig_period_vs_load(g, ref_period, args.outdir),
               fig_linearity(args.outdir),
               fig_sensitivity(g, args.outdir),
               fig_noise(g, args.outdir)):
        if fn:
            print(f"  wrote {fn}")


if __name__ == "__main__":
    main()
