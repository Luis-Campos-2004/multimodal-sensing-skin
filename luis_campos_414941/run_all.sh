#!/usr/bin/env bash
cd "$(dirname "$0")"
python=${PYTHON:-python}
videos=${VIDEOS:-"$HOME/Desktop/Lab Immersion II/material_identification"}
failed=0
run() {
    echo "== $*"
    if ! "$python" "$@" > /dev/null 2>&1; then echo "   FAILED"; failed=$((failed + 1)); fi
}
run src/tactile/adjust_photos.py data/raw/shape_pictures_v2 data/processed/shape_pictures_v2
run src/tactile/adjust_photos.py data/raw/shape_pictures_v3 data/processed/shape_pictures_v3
run verification/analyse_depth_stars.py
run verification/eval_reconstruction_v3.py
run verification/eval_reconstruction_v4.py
run verification/eval_reconstruction_v5.py
run verification/views_reconstruction_v5.py
run verification/views_reconstruction_v5_v2.py
run verification/analyse_stiffness.py
run verification/identify_stiffness.py
run verification/analyse_stiffness_v2.py
run verification/identify_stiffness_v2.py
run verification/analyse_stiffness_v2.py --drop P3
run verification/identify_stiffness_v2.py --drop P3
run verification/reconstruct_pieces_v5.py
run verification/reconstruct_pieces_v5_v2.py
run verification/reconstruct_pieces_v5_v2.py --drop P3
run verification/reconstruct_mountain.py
run verification/segment_paws.py
run verification/eval_photos_v3.py
run verification/eval_edges_v3_photos.py
run verification/eval_letter_L.py
run verification/eval_reconstruction.py
run verification/eval_segmentation.py
run verification/segment_photos_v2.py
run verification/fuse_angles.py
run verification/compare_adjustment.py
run verification/compare_methods_table.py
run verification/show_adjusted.py
run verification/compare_liam_figures.py
run verification/audit_images_V3.py data/raw/force_pictures --out verification/audit_force.csv --quiet
run verification/audit_shape.py data/raw/shape_pictures --out verification/audit_shape.csv
run verification/audit_temperature.py data/raw/full_color_experiment --out verification/audit_temp_full_color_experiment.csv
run verification/audit_temperature.py data/raw/black_and_color_experiment --out verification/audit_temp_black_and_color_experiment.csv
run verification/plot_force.py --audit verification/audit_force.csv
run verification/analyse_material_thermal.py --video-root "$videos"
run verification/identify_material_thermal.py
run verification/material_time_needed.py
run verification/check_contact_deformation.py --video-root "$videos"
run verification/demo_blocks.py
run verification/demo_blocks_v2.py
run verification/reconstruct_paws.py
run verification/identify_material_thermal_v2.py
run report/make_figures.py
echo "done, $failed failed"
