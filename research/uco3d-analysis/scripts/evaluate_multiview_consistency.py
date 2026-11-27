
import os
import torch
import numpy as np
import pandas as pd

from uco3d import UCO3DDataset, UCO3DFrameDataBuilder

# ==========================================
# 1. INITIALISATION
# ==========================================

root = os.environ["UCO3D_DATASET_ROOT"]

subset_file = os.path.join(
    root, "set_lists", "set_lists_all-categories.sqlite"
)

motor = "20-38390-68010"
frames_to_test = [0, 20, 50, 100, 150, 199]

builder = UCO3DFrameDataBuilder(
    apply_alignment=True,
    load_images=True,
    load_depths=True,
    load_masks=True,
    load_depth_masks=True,
    load_point_clouds=False,
    load_segmented_point_clouds=True,
    load_sparse_point_clouds=False,
    load_gaussian_splats=False,
    box_crop=False,
    load_frames_from_videos=True,
    undistort_loaded_blobs=True,
)

dataset = UCO3DDataset(
    subset_lists_file=subset_file,
    subsets=["train"],
    frame_data_builder=builder,
    pick_sequences=(motor,),
)

# ==========================================
# 2. CHARGEMENT DU NUAGE 3D
# ==========================================

reference_frame = dataset[(motor, frames_to_test[0])]

points = (
    reference_frame.sequence_segmented_point_cloud.xyz
    .detach()
)

valid_points = torch.isfinite(points).all(dim=1)
points = points[valid_points]

print("Nombre de points 3D :", len(points))

# Chaque colonne représente une vue.
depth_ratios = []
depth_residuals = []
visibility = []

# ==========================================
# 3. EVALUATION DE CHAQUE VUE
# ==========================================

for frame_number in frames_to_test:

    print(f"\nTraitement frame {frame_number}...")

    frame = dataset[(motor, frame_number)]

    camera = frame.camera

    depth_map = (
        frame.depth_map[0].detach().cpu().numpy()
    )

    depth_mask = (
        frame.depth_mask[0].detach().cpu().numpy()
    )

    height, width = depth_map.shape

    # --------------------------------------
    # Projection 3D -> 2D
    # --------------------------------------

    with torch.no_grad():

        points_batch = points.unsqueeze(0)

        projected = camera.transform_points_screen(
            points_batch
        )[0]

        points_camera = (
            camera.transform_points_to_camera_coords(
                points_batch
            )[0]
        )

    projected = projected.cpu().numpy()
    points_camera = points_camera.cpu().numpy()

    x = projected[:, 0]
    y = projected[:, 1]
    z = points_camera[:, 2]

    # --------------------------------------
    # Vérification des projections
    # --------------------------------------

    inside = (
        (x >= 0) & (x < width) &
        (y >= 0) & (y < height)
    )

    valid_projection = (
        inside &
        (z > 0) &
        np.isfinite(z)
    )

    u = np.zeros(len(points), dtype=int)
    v = np.zeros(len(points), dtype=int)

    u[valid_projection] = np.rint(
        x[valid_projection]
    ).astype(int)

    v[valid_projection] = np.rint(
        y[valid_projection]
    ).astype(int)

    # --------------------------------------
    # Lecture des profondeurs
    # --------------------------------------

    sampled_depth = np.full(
        len(points), np.nan, dtype=np.float32
    )

    sampled_mask = np.zeros(
        len(points), dtype=bool
    )

    indices = np.where(valid_projection)[0]

    sampled_depth[indices] = depth_map[
        v[indices], u[indices]
    ]

    sampled_mask[indices] = (
        depth_mask[v[indices], u[indices]] > 0.5
    )

    valid = (
        valid_projection &
        sampled_mask &
        np.isfinite(sampled_depth) &
        (sampled_depth > 0)
    )

    # --------------------------------------
    # Calcul des ratios et résidus
    # --------------------------------------

    ratio = np.full(
        len(points), np.nan, dtype=np.float32
    )

    residual = np.full(
        len(points), np.nan, dtype=np.float32
    )

    ratio[valid] = sampled_depth[valid] / z[valid]

    residual[valid] = (
        sampled_depth[valid] - z[valid]
    )

    depth_ratios.append(ratio)
    depth_residuals.append(residual)
    visibility.append(valid)

    print("Points projetés :", np.sum(valid_projection))
    print("Points valides :", np.sum(valid))
    print("Ratio moyen :", np.nanmean(ratio))
    print("Ratio médian :", np.nanmedian(ratio))
    print("Résidu MAE :", np.nanmean(np.abs(residual)))

# ==========================================
# 4. MATRICES MULTI-VUES
# ==========================================

ratios = np.column_stack(depth_ratios)
residuals = np.column_stack(depth_residuals)
visibility = np.column_stack(visibility)

print("\n==========================================")
print("MULTI-VIEW SUMMARY")
print("==========================================")

print("Nombre de points :", len(points))

for i, frame_number in enumerate(frames_to_test):

    valid = np.isfinite(ratios[:, i])

    print(f"\nFrame {frame_number}")
    print("Points valides :", np.sum(valid))
    print("Ratio médian :", np.nanmedian(ratios[:, i]))
    print("Ratio moyen :", np.nanmean(ratios[:, i]))
    print(
        "Résidu absolu médian :",
        np.nanmedian(np.abs(residuals[:, i]))
    )

# ==========================================
# 5. COMPARAISON ENTRE PAIRES DE VUES
# ==========================================

print("\n==========================================")
print("PAIRWISE MULTI-VIEW CONSISTENCY")
print("==========================================")

pair_results = []

for i in range(len(frames_to_test)):

    for j in range(i + 1, len(frames_to_test)):

        valid = (
            np.isfinite(ratios[:, i]) &
            np.isfinite(ratios[:, j])
        )

        r1 = ratios[valid, i]
        r2 = ratios[valid, j]

        if len(r1) < 2:
            continue

        difference = np.abs(r1 - r2)

        correlation = (
            np.corrcoef(r1, r2)[0, 1]
            if np.std(r1) > 0 and np.std(r2) > 0
            else np.nan
        )

        result = {
            "Frame_A": frames_to_test[i],
            "Frame_B": frames_to_test[j],
            "Common_points": len(r1),
            "Mean_absolute_ratio_difference": np.mean(difference),
            "Median_absolute_ratio_difference": np.median(difference),
            "Pearson_correlation": correlation,
        }

        pair_results.append(result)

        print(
            f"\nFrames {frames_to_test[i]} - {frames_to_test[j]}"
        )
        print("Points communs :", len(r1))
        print("Différence moyenne :", np.mean(difference))
        print("Différence médiane :", np.median(difference))
        print("Corrélation :", correlation)

# ==========================================
# 6. EXPORT DES RESULTATS
# ==========================================

df = pd.DataFrame(pair_results)

output_file = "motor_multiview_consistency.csv"

df.to_csv(output_file, index=False)

print("\nRésultats enregistrés :", output_file)
print("\nEvaluation multi-vues terminée.")
