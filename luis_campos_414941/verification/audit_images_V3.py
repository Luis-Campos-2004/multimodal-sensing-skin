import argparse
import csv
import os
import sys
import time
from collections import defaultdict

import cv2
import numpy as np


img_ext = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

fft_crop = 1024
pad = 4
small_w = 800

roi_fraction = 0.60

clip_high_max = 1.0
clip_low_max = 1.0
carrier_snr_min = 8.0
vignette_lo = 0.80
vignette_hi = 1.20


def _parabolic(y_minus, y_zero, y_plus):
    """Sub-pixel position of a peak."""
    denom = y_minus - 2.0 * y_zero + y_plus
    if abs(denom) < 1e-12:
        return 0.0
    return 0.5 * (y_minus - y_plus) / denom


def _disc(h, w, frac):
    """Boolean mask of a centred disc, plus the distance map."""
    yy, xx = np.ogrid[:h, :w]
    r = np.hypot(yy - h / 2, xx - w / 2)
    return r < frac * min(h, w) / 2, r

def measure(path):

    """Quality measures of one photo."""
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape

    m = {}

    scale = small_w / float(w)
    small = cv2.resize(gray, (small_w, int(h * scale)), interpolation=cv2.INTER_AREA)
    s = small.astype(np.float32)


    roi_full, _ = _disc(h, w, roi_fraction)
    h2, w2 = s.shape
    roi_small, r_small = _disc(h2, w2, roi_fraction)
    r_roi = roi_fraction * min(h2, w2) / 2

    lap = cv2.Laplacian(small, cv2.CV_64F)
    m["sharpness"] = float(lap[roi_small].var())

    g_roi = gray[roi_full]
    m["clip_high"] = float(100.0 * np.mean(g_roi >= 250))
    m["clip_low"] = float(100.0 * np.mean(g_roi <= 5))
    m["mean"] = float(s[roi_small].mean())
    m["std"] = float(s[roi_small].std())

    n = min(fft_crop, h, w)
    n -= n % 2

    sub = gray[(h - n) // 2:(h + n) // 2,
               (w - n) // 2:(w + n) // 2].astype(np.float32)

    win = np.outer(np.hanning(n), np.hanning(n))

    windowed = (sub - sub.mean()) * win

    padded = n * pad
    mag = np.abs(np.fft.fftshift(np.fft.fft2(windowed, s=(padded, padded))))


    c = padded // 2

    search = mag.copy()
    dc_r = max(6 * pad, padded // 40)
    search[c - dc_r:c + dc_r + 1, c - dc_r:c + dc_r + 1] = 0.0

    iy, ix = np.unravel_index(np.argmax(search), search.shape)
    peak = float(search[iy, ix])

    dy = dx = 0.0
    if 0 < iy < padded - 1:
        dy = _parabolic(mag[iy - 1, ix], mag[iy, ix], mag[iy + 1, ix])
    if 0 < ix < padded - 1:
        dx = _parabolic(mag[iy, ix - 1], mag[iy, ix], mag[iy, ix + 1])

    fy = (iy + dy) - c
    fx = (ix + dx) - c
    fr = float(np.hypot(fy, fx))

    fr_orig = fr / pad
    m["period_px"] = float(n / fr_orig) if fr_orig > 0.5 else float("nan")

    m["angle_deg"] = float(np.degrees(np.arctan2(fy, fx)))

    med = float(np.median(mag))
    m["carrier_snr"] = peak / med if med > 0 else float("nan")

    sigma = max(m["period_px"], 2.0) if not np.isnan(m["period_px"]) else 8.0
    k = int(6 * sigma) | 1
    local_mean = cv2.GaussianBlur(sub, (k, k), sigma)
    bp = sub - local_mean
    denom = float(local_mean.mean())
    m["modulation"] = float(bp.std() / denom) if denom > 1e-6 else float("nan")


    centre = s[r_small < 0.3 * r_roi].mean()
    outer = s[(r_small > 0.7 * r_roi) & (r_small < 0.95 * r_roi)].mean()


    m["vignette"] = float(outer / centre) if centre > 1e-6 else float("nan")


    if os.environ.get("DEBUG_MASK"):
        dbg = cv2.cvtColor(small, cv2.COLOR_GRAY2BGR)
        cv2.circle(dbg, (w2 // 2, h2 // 2), int(r_roi), (0, 0, 255), 2)
        cv2.imwrite("debug_mask.png", dbg)

    return m


def flags(m):
    """Warnings for a photo whose quality is poor."""
    out = []
    if m["clip_high"] > clip_high_max:
        out.append("BLOWN_HIGHLIGHTS")
    if m["clip_low"] > clip_low_max:
        out.append("CRUSHED_BLACKS")
    if not np.isnan(m["carrier_snr"]) and m["carrier_snr"] < carrier_snr_min:
        out.append("WEAK_CARRIER")
    v = m["vignette"]
    if not np.isnan(v) and not (vignette_lo <= v <= vignette_hi):
        out.append("UNEVEN_LIGHT")
    return out


def folder_sort_key(name):
    """Sort key of a folder named after a force."""
    base = name.strip().rstrip("Nn")
    try:
        return (0, float(base))
    except ValueError:
        return (1, name)


def main():
    """Check the quality of every photo of a folder."""
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--out", default="audit.csv")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()


    if not os.path.isdir(args.root):
        sys.exit(f"Not a directory: {args.root}")

    paths = []
    for dirpath, _, filenames in os.walk(args.root):
        for fn in sorted(filenames):
            if os.path.splitext(fn)[1].lower() in img_ext:
                paths.append(os.path.join(dirpath, fn))

    if not paths:
        sys.exit(f"No images found under {args.root}")

    print(f"Found {len(paths)} images. Measuring (zero-pad {pad}x)...", flush=True)

    rows = []
    by_folder = defaultdict(list)
    t0 = time.time()

    for i, path in enumerate(paths, 1):
        m = measure(path)
        if m is None:
            print(f"  [{i}/{len(paths)}] UNREADABLE: {path}", flush=True)
            continue
        folder = os.path.relpath(os.path.dirname(path), args.root)
        fl = flags(m)
        rows.append({"folder": folder, "file": os.path.basename(path),
                     **m, "flags": "|".join(fl)})
        by_folder[folder].append(m)
        if not args.quiet:
            print(f"  [{i}/{len(paths)}] {folder}/{os.path.basename(path)}  "f"period={m['period_px']:.4f}  snr={m['carrier_snr']:.0f}",flush=True)
    print(f"\nDone in {time.time() - t0:.0f} s.\n", flush=True)

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)

    order = sorted(by_folder, key=folder_sort_key)

    print(f"{'folder':<12}{'n':>3}{'period_px':>22}{'sharpness':>16}"
          f"{'carrier_snr':>14}{'modulation':>14}{'vignette':>12}")
    print("-" * 94)
    for folder in order:
        ms = by_folder[folder]
        p = np.array([x["period_px"] for x in ms], float)
        line = f"{folder:<12}{len(ms):>3}"
        line += f"{np.nanmean(p):>14.4f}±{np.nanstd(p):<7.4f}"
        for k in ["sharpness", "carrier_snr", "modulation", "vignette"]:
            v = np.array([x[k] for x in ms], float)
            line += f"{np.nanmean(v):>14.2f}"
        print(line)

    print("\nWithin-folder period repeatability:")
    means = {}
    for folder in order:
        v = np.array([x["period_px"] for x in by_folder[folder]], float)
        mu = np.nanmean(v)
        means[folder] = mu
        if len(v) > 1 and mu > 0:
            cv_pct = 100 * np.nanstd(v) / mu
            note = "  <-- noisy" if cv_pct > 0.1 else ""
            print(f"  {folder:<12} mean={mu:9.4f} px   CV = {cv_pct:7.4f} %{note}")

    noise = np.nanmean([100 * np.nanstd([x["period_px"] for x in by_folder[f]])
                        / means[f] for f in order if np.isfinite(means[f])])

    finite = {k: v for k, v in means.items() if np.isfinite(v)}
    if len(finite) > 1:
        lo, hi = min(finite.values()), max(finite.values())
        signal = 100 * (hi - lo) / lo
        print(f"\nSignal  (period range across folders): {signal:.3f} %")
        print(f"Noise   (mean within-folder CV): {noise:.4f} %")
        if noise > 0:
            print(f"Signal / noise ratio:                  {signal / noise:.0f}")
            print(f"=> roughly {signal / (3 * noise):.0f} distinguishable levels "
                  f"across the range (3-sigma separation)")

    flagged = [r for r in rows if r["flags"]]
    print(f"\nFlagged: {len(flagged)} / {len(rows)} images")
    seen = {}
    for r in flagged:
        seen[r["flags"]] = seen.get(r["flags"], 0) + 1
    for k, v in sorted(seen.items(), key=lambda kv: -kv[1]):
        print(f"  {v:>4}x  {k}")
    print(f"\nFull results written to {args.out}")


if __name__ == "__main__":
    main()
