import os
import sys

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.restoration import unwrap_phase

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import tactile.detect_shape as ds

frame = 768
crop = 0.5
bw_frac = 0.4
bg_sigma_t = 1.0
edge_margin_t = 2.0
sigma_t = 1.0
sigma_fine_t = 0.5
peak_area_mm2 = 25.0
window_min = 0.01
region_frac = 0.5
floor_frac = 0.1
period_mm = 2.30


def load_frame(path, size=frame, crop=crop):
    """Central square of the photo (grayscale), resized to size x size."""
    g = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if g is None:
        raise FileNotFoundError(path)
    g = g.astype(np.float32)
    h, w = g.shape
    r = int(min(h, w) * crop)
    return cv2.resize(g[h // 2 - r:h // 2 + r, w // 2 - r:w // 2 + r], (size, size),
                      interpolation=cv2.INTER_AREA)


def membrane_mask(amp, period):
    """Where the reference has stripes."""
    n = amp.shape[0]
    win = np.outer(np.hanning(n), np.hanning(n)).astype(np.float32)
    a = cv2.GaussianBlur(amp.astype(np.float32), (0, 0), period) / np.maximum(
        cv2.GaussianBlur(win, (0, 0), period), 1e-4)
    yy, xx = np.mgrid[:n, :n]
    centre = np.hypot(yy - n / 2, xx - n / 2) < 0.25 * n
    lab, nl = ndi.label((a > 0.35 * np.median(a[centre])) & (win > window_min))
    if nl == 0:
        return np.zeros((n, n), bool)
    big = lab == 1 + int(np.argmax(ndi.sum(np.ones_like(a), lab, range(1, nl + 1))))
    return ndi.binary_fill_holes(big)


def phase_difference(ref_path, def_path):
    """Unwrapped FTP phase difference inside the membrane, and the frame geometry."""
    g_ref, g_def = load_frame(ref_path), load_frame(def_path)
    _, car0 = ds.find_carrier(g_ref)
    t0 = g_ref.shape[0] / float(np.hypot(*car0))
    hp = lambda g: g - cv2.GaussianBlur(g, (0, 0), bg_sigma_t * t0)
    z_ref, car = ds.demodulate(hp(g_ref), car0, bw_frac=bw_frac)
    z_def, _ = ds.demodulate(hp(g_def), car0, bw_frac=bw_frac)
    n = g_ref.shape[0]
    f = np.array(car, float) / n
    period = float(1 / np.hypot(*f))
    membrane = membrane_mask(np.abs(z_ref), period)
    inside = ndi.binary_erosion(membrane, iterations=int(round(edge_margin_t * period)))
    wrapped = np.ma.masked_array(np.angle(z_def * np.conj(z_ref)), mask=~membrane)
    dphi = np.ma.filled(unwrap_phase(wrapped), 0.0).astype(np.float32)
    rim = membrane & ~ndi.binary_erosion(membrane, iterations=int(round(period)))
    dphi -= np.median(dphi[inside & ndi.binary_dilation(rim, iterations=int(round(3 * period)))])
    return {"dphi": dphi, "f": f, "period": period, "membrane": membrane, "inside": inside,
            "def": g_def, "n": n, "px_per_mm": period / period_mm}


def stretch_map(fl, sigma_t=sigma_t):
    """period_deformed / period_reference - 1 at every pixel."""
    f = fl["f"]
    ph = cv2.GaussianBlur(fl["dphi"], (0, 0), sigma_t * fl["period"])
    gy, gx = np.gradient(ph)
    return (np.hypot(*f) / np.hypot(f[0] + gy / (2 * np.pi), f[1] + gx / (2 * np.pi)) - 1).astype(np.float32)


def measure(ref_path, def_path):
    """Stretch signals of one pressed photo against its reference."""
    fl = phase_difference(ref_path, def_path)
    inside, pxmm = fl["inside"], fl["px_per_mm"]
    s = stretch_map(fl)
    top = max(1, int(round(peak_area_mm2 * pxmm ** 2)))
    peak = float(np.sort(s[inside])[-top:].mean())
    region = ndi.binary_opening((s > region_frac * peak) & inside, iterations=2)
    lab, nl = ndi.label(region)
    if nl:
        sizes = ndi.sum(region, lab, range(1, nl + 1))
        region = np.isin(lab, 1 + np.nonzero(sizes >= 0.25 * sizes.max())[0])
    counted = (s > floor_frac * peak) & inside
    return {"peak": peak, "area_mm2": float(region.sum() / pxmm ** 2),
            "integral": float(s[counted].sum() / pxmm ** 2),
            "mean_region": float(s[region].mean()) if region.any() else 0.0,
            "n_regions": int(ndi.label(region)[1]), "region": region, "stretch": s,
            "stretch_fine": stretch_map(fl, sigma_fine_t), "fields": fl}
