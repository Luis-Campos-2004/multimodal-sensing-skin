import argparse
import csv
import os
import sys
from multiprocessing import Pool

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import matplotlib
matplotlib.use("Agg")
from temperature import color_merged as cm
from temperature.color_prediction import ColorPredictor
from temperature.black_prediction import BlackPredictor

log_path = "data/raw/material_thermal/log_sheet.csv"
out = "results/material_thermal"
step = 3
mask_every = 30
roi_frac = 0.80
inner_frac = 0.45
crop = 512
ring_radii = (1.10, 1.20)
laser_r, laser_diff, laser_grow = 140, 60, 41


def find_disc(bgr):
    """Skin disc = the mid-grey region around the centre, inside the white ring."""
    h, w = bgr.shape[:2]
    g = cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (0, 0), 15)
    n, lab = cv2.connectedComponents((g < 175).astype(np.uint8))
    reg = (lab == lab[h // 2, w // 2]).astype(np.uint8)
    m = cv2.moments(reg)
    cx, cy = int(round(m["m10"] / m["m00"])), int(round(m["m01"] / m["m00"]))
    r = float(np.sqrt(reg.sum() / np.pi))
    if not (400 < r < 650):
        raise RuntimeError(f"skin disc not found (R = {r:.0f} px)")
    return cx, cy, r


def stripe_masks(bgr, cx, cy, r_roi):
    """Masks of the light and dark stripes."""
    h, w = bgr.shape[:2]
    val = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[..., 2].astype(float)
    lm = cm.get_stripes(val, h, w, cx, cy, r_roi, cm.SMOOTH_WIN, cm.SMOOTH_POLY,
                        cm.MIN_PEAK_DIST, cm.MIN_PEAK_PROM, cm.VERT_SMOOTH)
    wafer = cm.build_wafer_mask(h, w, cx, cy, r_roi)
    light, dark = cm.build_masks(lm, wafer, cm.MORPH_OPEN_K, cm.MORPH_CLOSE_K)
    return light > 0, dark > 0


def laser_mask(bgr):
    """Red dot of the IR gun's aiming laser, seen through the skin when the skin temperature is read."""
    b, g, r = (bgr[..., i].astype(np.int16) for i in range(3))
    m = ((r > laser_r) & (r - g > laser_diff) & (r - b > laser_diff)).astype(np.uint8)
    if not m.any():
        return m.astype(bool)
    return cv2.dilate(m, np.ones((laser_grow, laser_grow), np.uint8)) > 0


def mean_rgb(bgr, sel):
    """Mean colour of an area."""
    if not sel.any():
        return (np.nan, np.nan, np.nan)
    b, g, r = (bgr[..., i][sel].mean() for i in range(3))
    return (r, g, b)


def process(job):
    """Colour curves of one video."""
    path, stem, out_dir, step, mask_every = job
    out_csv = os.path.join(out_dir, "curves", stem + ".csv")
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    ok, first = cap.read()
    if not ok:
        return stem, "cannot read"
    height, width = first.shape[:2]
    cx, cy, radius = find_disc(first)
    r_roi, r_in = int(roi_frac * radius), int(inner_frac * radius)
    yy, xx = np.ogrid[:height, :width]
    dist = np.hypot(xx - cx, yy - cy)
    inner, outer = dist < r_in, (dist >= r_in) & (dist < r_roi)
    ring = (dist >= ring_radii[0] * radius) & (dist < ring_radii[1] * radius)

    win = cv2.createHanningWindow((crop, crop), cv2.CV_64F)
    def crop_gray(bgr):
        """Central crop of a frame in grey."""
        c = cv2.cvtColor(bgr[cy - crop // 2:cy + crop // 2, cx - crop // 2:cx + crop // 2],
                         cv2.COLOR_BGR2GRAY).astype(np.float64)
        return c - c.mean()
    ref_crop = crop_gray(first)
    roi_small = cv2.resize((dist < r_roi).astype(np.uint8), (width // 4, height // 4)) > 0

    cp = ColorPredictor(cm.COLOR_CSV_PATH, cm.TARGET_COL, cm.COLOR_SPACE, cm.N_NEIGHBORS)
    bp = BlackPredictor(cm.BLACK_CSV_PATH, cm.TARGET_COL, cm.BLACK_COLOR_SPACE, cm.N_NEIGHBORS)
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        cp.load_reference(); bp.load_reference()

    rows, prev_small, light, dark = [], None, None, None
    idx, frame = 0, first
    while True:
        if idx % step == 0:
            if light is None or idx % mask_every == 0:
                light, dark = stripe_masks(frame, cx, cy, r_roi)
            small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (width // 4, height // 4)).astype(np.float32)
            motion = np.nan if prev_small is None else float(np.abs(small - prev_small)[roi_small].mean())
            prev_small = small
            (dx, dy), resp = cv2.phaseCorrelate(ref_crop, crop_gray(frame), win)
            laser = laser_mask(frame)
            rec = {"frame": idx, "t_s": idx / fps, "motion": motion,
                   "shift_x": dx, "shift_y": dy, "shift_resp": resp,
                   "laser_px": int((laser & (dist < radius)).sum())}
            keep = ~laser
            for name, sel in (("light", light), ("dark", dark), ("light_in", light & inner),
                              ("light_out", light & outer), ("dark_in", dark & inner),
                              ("dark_out", dark & outer), ("disc", dist < r_roi), ("ring", ring)):
                r, g, b = mean_rgb(frame, sel & keep)
                rec.update({f"{name}_R": r, f"{name}_G": g, f"{name}_B": b})
            rec["T_liam_color"] = cp.predict((rec["light_R"], rec["light_G"], rec["light_B"]))[0]
            rec["T_liam_black"] = bp.predict((rec["dark_R"], rec["dark_G"], rec["dark_B"]))[0]
            rows.append(rec)
            if stem == "metal_skin40C_r1" and idx == 300:
                save_mask_figure(frame, light, dark, cx, cy, r_roi, r_in, radius, out_dir)
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})
    return stem, f"{len(rows)} samples, {idx + 1} frames, disc ({cx},{cy}) R={radius:.0f}px"


def save_mask_figure(frame, light, dark, cx, cy, r_roi, r_in, r, out_dir):
    """Save a figure of the stripe masks."""
    ov = frame.copy()
    ov[light] = (0.5 * ov[light] + 0.5 * np.array([255, 0, 255])).astype(np.uint8)
    ov[dark] = (0.5 * ov[dark] + 0.5 * np.array([255, 255, 0])).astype(np.uint8)
    for rad, col in ((r, (0, 200, 0)), (r_roi, (0, 0, 255)), (r_in, (0, 0, 255))):
        cv2.circle(ov, (cx, cy), int(rad), col, 3)
    cv2.putText(ov, "magenta = light stripes, cyan = dark stripes (Liam's get_stripes)",
                (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    cv2.imwrite(os.path.join(out_dir, "figures", "stripe_masks.png"), cv2.resize(ov, (1080, 720)))


def main():
    """Process every video of the session."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video-root", default=os.path.expanduser("~/Desktop"))
    ap.add_argument("--log", default=log_path)
    ap.add_argument("--out", default=out)
    ap.add_argument("--step", type=int, default=step)
    ap.add_argument("--mask-every", type=int, default=mask_every)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--only", default="", help="comma-separated video stems to (re)process")
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "curves"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "figures"), exist_ok=True)
    with open(a.log, newline="") as fh:
        log = list(csv.DictReader(fh))
    only = {s for s in a.only.split(",") if s}
    jobs = []
    for r in log:
        stem = os.path.splitext(os.path.basename(r["file"]))[0]
        if only and stem not in only:
            continue
        path = os.path.join(a.video_root, r["file"])
        if not os.path.exists(path):
            print(f"  missing: {path}")
            continue
        jobs.append((path, stem, a.out, a.step, a.mask_every))
    print(f"{len(jobs)} videos, step {a.step}, masks every {a.mask_every} frames, {a.workers} workers")
    with Pool(a.workers) as pool:
        for stem, msg in pool.imap_unordered(process, jobs):
            print(f"  {stem:28s} {msg}", flush=True)


if __name__ == "__main__":
    main()
