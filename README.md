# Vision-Based Multimodal Sensing Skin for Contact Shape, 3D Reconstruction and Material Identification

CREATE Lab semester project of Luis Campos (414941), supervised by Prof. Josie Hughes and Benhui Dai, EPFL, 2026.

A soft skin with thermochromic stripes is filmed from inside by one camera. From the same image the code reads the shape of a contact in 2D and 3D, the depth and force of a press, the stiffness of the object, its material and the temperature.

## Repository

| Folder | Content |
|---|---|
| `liam_gibbons/` | Code, data and results of the earlier master thesis of Liam Gibbons, exactly as he left them (commit `5f63d96`). |
| `luis_campos_414941/` | Code, data and results of this project. |

The project reuses some files of Liam Gibbons without changing them. Inside `luis_campos_414941/` they appear as links to `liam_gibbons/`, so nothing is copied twice:

- `src/temperature/`, `src/tactile/uniform_reconstruct.py`, `src/tactile/estimate_force_depth.py`, `src/tactile/detect_shape_liam_original.py` and `src/integrated_pipeline.py`;
- `data/raw/shape_pictures/`, `force_pictures/`, `final_images/`, `full_color_experiment/`, `black_and_color_experiment/`, `data/masks/` and his tables in `data/processed/csv_files/`;
- `results/images_report/`.

`src/tactile/detect_shape.py` is his shape detection with a contact mode added. Its earlier modes give the same masks as the original.

## Installation

Python 3.12.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

All the commands below are run from `luis_campos_414941/`.

```bash
cd luis_campos_414941
```

## Main scripts

Earlier versions of each step are kept next to the final one (`_v2`, `_v3`, …) to show how the methods evolved. Each script writes its results to `results/<name>/`.

| Topic | Script | Result |
|---|---|---|
| Shape, earlier photos | `verification/eval_segmentation.py` | `results/segmentation_v2/shape_pictures/` |
| Shape, photos at six angles | `verification/eval_photos_v3.py`, `verification/compare_methods_table.py` | `results/segmentation_v2/` |
| Shape, edge lines | `verification/eval_edges_v3_photos.py` | `results/segmentation_edges/` |
| Shape, letter L | `verification/eval_letter_L.py` | `results/letter_L/` |
| Shape, paws | `verification/segment_paws.py` | `results/paws/` |
| Depth and force, stars | `verification/analyse_depth_stars.py`, `verification/eval_reconstruction_v3.py` to `_v5.py` | `results/depth_stars/`, `results/reconstruction_v3/` to `_v5/` |
| 3D reconstruction, mountain | `verification/reconstruct_mountain.py` | `results/mountain/` |
| 3D reconstruction, paws | `verification/reconstruct_paws.py` | `results/paws_3d/` |
| Stiffness | `verification/analyse_stiffness_v2.py`, `verification/identify_stiffness_v2.py` | `results/stiffness_v2/`, `results/stiffness_identification_v2/` |
| Material identification and temperature | `verification/identify_material_thermal_v2.py`, `verification/material_time_needed.py` | `results/material_thermal_identification_v2/` |
| Demonstrator blocks | `verification/demo_blocks_v2.py` | `results/demo_v2/` |
| Audits of the earlier data | `verification/audit_images_V3.py`, `verification/audit_shape.py`, `verification/audit_temperature.py`, `verification/plot_force.py` | `verification/*.csv`, `figures/` |
| Figures of the report | `report/make_figures.py` | `report/figures/` |

Example:

```bash
python verification/reconstruct_mountain.py
```

To run everything in order, about one hour, with the folder of the material videos in `VIDEOS`:

```bash
VIDEOS="/path/to/material_identification" ./run_all.sh
```

Every result is written again identically, so after a run `git status` shows no changed file.

## Notes on the data

- The photos at six angles are aligned and adjusted before some of the shape scripts. This writes `data/processed/shape_pictures_v2/` and `_v3/`, which are not stored in the repository:

  ```bash
  python src/tactile/adjust_photos.py data/raw/shape_pictures_v2 data/processed/shape_pictures_v2
  python src/tactile/adjust_photos.py data/raw/shape_pictures_v3 data/processed/shape_pictures_v3
  ```

- The 24 videos of the material session (4.8 GB) are not stored in the repository but in the folder `4_raw_data/material_identification` of the [shared project folder](https://drive.google.com/drive/folders/1SqeLjfm9aPyQLwz3LIVs3_IgweisLyDK), with the photos, CAD, report and slides. Their colour curves are in `results/material_thermal/curves/`, which is all that the material identification needs. Only `verification/analyse_material_thermal.py`, `verification/check_contact_deformation.py`, `verification/demo_blocks*.py` and the temperature figure of `report/make_figures.py` read the videos themselves, from the folder given with `--video-root`.
- Every pressed photo has its reference photo of the skin at rest in the same folder. The folders of this project (`depth_stars`, `mountain`, `paws`, `letter_L`, `stiffness_pieces`, `material_thermal`) have a CSV log of the photos or videos, with the depth and force of the test stand where they were measured.
