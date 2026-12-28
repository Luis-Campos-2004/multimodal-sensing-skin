import argparse
import os
import sys

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from tactile.detect_shape import demodulate

log_path = "data/raw/material_thermal/log_sheet.csv"
features = "results/material_thermal_identification/features.csv"
out = "results/material_thermal_identification/contact_deformation.csv"
cx, cy, r = 859, 535, 538
half = int(0.75 * r)
frame_size = 768


def mean_frame(path, t, n=5):
    """Mean of a few frames of a video around a time."""
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * (cap.get(cv2.CAP_PROP_FPS) or 30.0)))
    acc = []
    for _ in range(n):
        ok, f = cap.read()
        if ok:
            acc.append(cv2.cvtColor(f[cy - half:cy + half, cx - half:cx + half], cv2.COLOR_BGR2GRAY).astype(np.float32))
    return cv2.resize(np.mean(acc, axis=0), (frame_size, frame_size), interpolation=cv2.INTER_AREA)


def main():
    """Measure how much each material deforms the skin."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--video-root", default=os.path.expanduser("~/Desktop"))
    a = p.parse_args()
    log = pd.read_csv(log_path)
    f = pd.read_csv(features).set_index("stem")
    yy, xx = np.ogrid[:frame_size, :frame_size]
    roi = np.hypot(xx - frame_size / 2, yy - frame_size / 2) < 0.48 * frame_size
    rows = []
    for _, r in log[log["kind"] == "trial"].iterrows():
        stem = os.path.splitext(os.path.basename(r["file"]))[0]
        t_c, t_f = (86.0, 140.0) if r["material"] == "air" else (86.0, f.loc[stem, "t_lift"] + 6.0)
        path = os.path.join(a.video_root, r["file"])
        g_free, g_cont = mean_frame(path, t_f), mean_frame(path, t_c)
        z_free, carrier = demodulate(g_free)
        z_cont, _ = demodulate(g_cont, carrier)
        dphi = np.angle(z_cont * np.conj(z_free))
        shift = float(np.angle(np.mean(np.exp(1j * dphi[roi]))))
        d = np.angle(np.exp(1j * (dphi - shift)))
        gy, gx = np.gradient(cv2.GaussianBlur(d.astype(np.float32), (0, 0), 6))
        rows.append({"stem": stem, "material": r["material"], "round": r["round"], "t_contact": t_c,
                     "t_free": round(t_f, 2), "global_shift": shift, "deform": float(np.abs(d[roi]).mean()),
                     "strain": float(np.hypot(gx, gy)[roi].mean())})
        print(f"  {stem:24s} shift {shift:+.3f}  deform {rows[-1]['deform']:.3f}  strain {rows[-1]['strain']:.2e}")
    table = pd.DataFrame(rows)
    table.round(5).to_csv(out, index=False)
    print(table.groupby("material")[["deform", "strain"]].agg(["mean", "std"]).round(4).to_string())
    print(f"written {out}")


if __name__ == "__main__":
    main()
