import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import identify_material_thermal as v1

first_make_predictor = v1.make_predictor


def make_predictor(cls, table):
    """Liam's colour thermometer, with the RGB blue read from column B and not from the Lab b."""
    p = first_make_predictor(cls, table)
    rgb = table[["R", "G", "B"]].to_numpy(float)
    low = rgb.min(axis=0)
    span = rgb.max(axis=0) - low
    span = np.where(span > 0, span, 1.0)
    p.cal_rgb, p._mins["rgb"], p._rng["rgb"], p._cal_n["rgb"] = rgb, low, span, (rgb - low) / span
    return p


def main():
    """Same analysis as identify_material_thermal.py, with the corrected thermometer."""
    v1.make_predictor = make_predictor
    v1.out = "results/material_thermal_identification_v2"
    v1.main()


if __name__ == "__main__":
    main()
