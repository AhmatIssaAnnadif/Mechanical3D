
import os
import torch
import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

from uco3d import UCO3DDataset, UCO3DFrameDataBuilder


# ==================================================
# 1. CONFIGURATION
# ==================================================

root = os.environ["UCO3D_DATASET_ROOT"]

subset_file = os.path.join(
    root,
    "set_lists",
    "set_lists_all-categories.sqlite"
)

motor = "20-38390-68010"

frames_to_test = [0, 20, 50, 100, 150, 199]

visibility_tolerance = 0.01

minimum_points_for_regression = 100


# ==================================================
# 2. CHARGEMENT DU DATASET
# ==================================================

print("\nChargement du dataset uCO3D...")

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


# ==================================================
# 3. NUAGE DE POINTS 3D DE REFERENCE
# ==================================================

print("\nChargement du nuage de points 3D...")

reference_frame = dataset[(motor, frames_to_test[0])]

points = (
    reference_frame.sequence_segmented_point_cloud.xyz
    .detach()
)

valid_points = torch.isfinite(points).all(dim=1)

points = points[valid_points]

print("Nombre de points 3D :", len(points))


# ==================================================
# 4. INITIALISATION DES RESULTATS
# ==================================================

depth_ratios = []
depth_residuals = []
visibility_masks = []

frame_results = []


# ==================================================
# 5. EVALUATION DE CHAQUE FRAME
# ==================================================

for frame_number in frames_to_test:

    print("\n" + "=" * 55)
    print(f"TRAITEMENT FRAME {frame_number}")
    print("=" * 55)

    frame = dataset[(motor, frame_number)]

    camera = frame.camera

    depth_map = (
        frame.depth_map[0]
        .detach()
        .cpu()
        .numpy()
    )

    depth_mask = (
        frame.depth_mask[0]
        .detach()
        .cpu()
        .numpy()
    )

    height, width = depth_map.shape

    # ----------------------------------------------
    # 5.1 Projection des points 3D
    # ----------------------------------------------

    with torch.no_grad():

        points_batch = points.unsqueeze(0)

        projected = camera.transform_points_screen(
            points_batch
        )[0]

        points_camera = camera.transform_points_to_camera_coords(
            points_batch
        )[0]

    projected = projected.cpu().numpy()
    points_camera = points_camera.cpu().numpy()

    x = projected[:, 0]
    y = projected[:, 1]
    z = points_camera[:, 2]

    inside = (
        (x >= 0) &
        (x < width) &
        (y >= 0) &
        (y < height)
    )

    valid_projection = (
        inside &
        (z > 0) &
        np.isfinite(z)
    )

    # ----------------------------------------------
    # 5.2 Conversion en coordonnées pixel
    # ----------------------------------------------

    u = np.zeros(len(points), dtype=np.int32)
    v = np.zeros(len(points), dtype=np.int32)

    indices = np.where(valid_projection)[0]

    u[indices] = np.rint(x[indices]).astype(np.int32)
    v[indices] = np.rint(y[indices]).astype(np.int32)

    # ----------------------------------------------
    # 5.3 Construction du Z-buffer
    # ----------------------------------------------

    z_buffer = np.full(
        (height, width),
        np.inf,
        dtype=np.float32
    )

    flat_indices = (
        v[indices] * width + u[indices]
    )

    np.minimum.at(
        z_buffer.ravel(),
        flat_indices,
        z[indices].astype(np.float32)
    )

    # ----------------------------------------------
    # 5.4 Filtrage des points occultés
    # ----------------------------------------------

    nearest_depth = np.full(
        len(points),
        np.inf,
        dtype=np.float32
    )

    nearest_depth[indices] = z_buffer[
        v[indices],
        u[indices]
    ]

    visible = (
        valid_projection &
        (z <= nearest_depth + visibility_tolerance)
    )

    visible_indices = np.where(visible)[0]

    # ----------------------------------------------
    # 5.5 Lecture de la profondeur correspondante
    # ----------------------------------------------

    sampled_depth = np.full(
        len(points),
        np.nan,
        dtype=np.float32
    )

    sampled_mask = np.zeros(
        len(points),
        dtype=bool
    )

    sampled_depth[visible_indices] = depth_map[
        v[visible_indices],
        u[visible_indices]
    ]

    sampled_mask[visible_indices] = (
        depth_mask[
            v[visible_indices],
            u[visible_indices]
        ] > 0.5
    )

    # ----------------------------------------------
    # 5.6 Sélection des points valides
    # ----------------------------------------------

    valid = (
        visible &
        sampled_mask &
        np.isfinite(sampled_depth) &
        (sampled_depth > 0)
    )

    # ----------------------------------------------
    # 5.7 Ratios et résidus
    # ----------------------------------------------

    ratio = np.full(
        len(points),
        np.nan,
        dtype=np.float32
    )

    residual = np.full(
        len(points),
        np.nan,
        dtype=np.float32
    )

    ratio[valid] = (
        sampled_depth[valid] / z[valid]
    )

    residual[valid] = (
        sampled_depth[valid] - z[valid]
    )

    depth_ratios.append(ratio)
    depth_residuals.append(residual)
    visibility_masks.append(valid)

    # ----------------------------------------------
    # 5.8 Statistiques initiales
    # ----------------------------------------------

    projected_count = int(valid_projection.sum())
    visible_count = int(visible.sum())
    valid_count = int(valid.sum())

    median_ratio = np.nan
    mean_ratio = np.nan
    median_abs_error = np.nan
    mean_abs_error = np.nan

    if valid_count > 0:

        median_ratio = float(
            np.nanmedian(ratio)
        )

        mean_ratio = float(
            np.nanmean(ratio)
        )

        median_abs_error = float(
            np.nanmedian(np.abs(residual))
        )

        mean_abs_error = float(
            np.nanmean(np.abs(residual))
        )

    print("\nVISIBILITE")
    print("Points projetés :", projected_count)
    print("Points visibles :", visible_count)
    print("Points valides :", valid_count)

    print("\nSTATISTIQUES INITIALES")
    print("Ratio médian :", median_ratio)
    print("Ratio moyen :", mean_ratio)
    print("Résidu absolu médian :", median_abs_error)
    print("MAE initial :", mean_abs_error)

    # ----------------------------------------------
    # 5.9 REGRESSION LINEAIRE
    # ----------------------------------------------

    regression_slope = np.nan
    regression_intercept = np.nan
    regression_r2 = np.nan
    corrected_mae = np.nan
    corrected_rmse = np.nan

    if valid_count >= minimum_points_for_regression:

        X = z[valid].reshape(-1, 1)

        y_true = sampled_depth[valid]

        regression = LinearRegression()

        regression.fit(X, y_true)

        predicted = regression.predict(X)

        regression_slope = float(
            regression.coef_[0]
        )

        regression_intercept = float(
            regression.intercept_
        )

        regression_r2 = float(
            r2_score(y_true, predicted)
        )

        corrected_mae = float(
            np.mean(np.abs(y_true - predicted))
        )

        corrected_rmse = float(
            np.sqrt(np.mean((y_true - predicted) ** 2))
        )

        print("\nREGRESSION LINEAIRE")

        print("Slope :", regression_slope)
        print("Intercept :", regression_intercept)
        print("R² :", regression_r2)

        print("\nAPRES CORRECTION LINEAIRE")

        print("MAE corrigé :", corrected_mae)
        print("RMSE corrigé :", corrected_rmse)

    else:

        print(
            "\nRegression ignorée : "
            "pas assez de points valides."
        )

    # ----------------------------------------------
    # 5.10 ENREGISTREMENT DES RESULTATS
    # ----------------------------------------------

    frame_results.append({

        "frame": frame_number,

        "projected_points": projected_count,
        "visible_points": visible_count,
        "valid_points": valid_count,

        "median_ratio": median_ratio,
        "mean_ratio": mean_ratio,

        "median_absolute_error": median_abs_error,
        "MAE": mean_abs_error,

        "regression_slope": regression_slope,
        "regression_intercept": regression_intercept,
        "regression_r2": regression_r2,

        "corrected_MAE": corrected_mae,
        "corrected_RMSE": corrected_rmse,

    })


# ==================================================
# 6. COMPARAISON MULTI-VUES
# ==================================================

ratios = np.column_stack(depth_ratios)

residuals = np.column_stack(depth_residuals)

visibility = np.column_stack(visibility_masks)

print("\n" + "=" * 55)
print("PAIRWISE MULTI-VIEW VISIBILITY")
print("=" * 55)

pair_results = []

for i in range(len(frames_to_test)):

    for j in range(i + 1, len(frames_to_test)):

        common = (
            np.isfinite(ratios[:, i]) &
            np.isfinite(ratios[:, j])
        )

        r1 = ratios[common, i]
        r2 = ratios[common, j]

        count = len(r1)

        if count == 0:
            continue

        differences = np.abs(r1 - r2)

        mean_difference = float(
            np.mean(differences)
        )

        median_difference = float(
            np.median(differences)
        )

        correlation = np.nan

        if (
            count > 1 and
            np.std(r1) > 0 and
            np.std(r2) > 0
        ):

            correlation = float(
                np.corrcoef(r1, r2)[0, 1]
            )

        print(
            f"\nFrames {frames_to_test[i]} - "
            f"{frames_to_test[j]}"
        )

        print("Points communs visibles :", count)
        print("Différence moyenne :", mean_difference)
        print("Différence médiane :", median_difference)
        print("Corrélation :", correlation)

        pair_results.append({

            "frame_1": frames_to_test[i],
            "frame_2": frames_to_test[j],

            "common_visible_points": count,

            "mean_ratio_difference": mean_difference,
            "median_ratio_difference": median_difference,

            "correlation": correlation,

        })


# ==================================================
# 7. SAUVEGARDE DES RESULTATS
# ==================================================

frame_df = pd.DataFrame(frame_results)

pair_df = pd.DataFrame(pair_results)

frame_df.to_csv(
    "motor_visibility_frame_results.csv",
    index=False
)

pair_df.to_csv(
    "motor_visibility_pair_results.csv",
    index=False
)


# ==================================================
# 8. RESUME FINAL
# ==================================================

print("\n" + "=" * 55)
print("RESUME FINAL")
print("=" * 55)

print("\nRESULTATS PAR FRAME")

columns_to_display = [
    "frame",
    "valid_points",
    "median_ratio",
    "MAE",
    "regression_slope",
    "regression_intercept",
    "regression_r2",
    "corrected_MAE",
]

print(
    frame_df[columns_to_display].to_string(
        index=False
    )
)

print("\nFICHIERS ENREGISTRES")

print("1. motor_visibility_frame_results.csv")
print("2. motor_visibility_pair_results.csv")

print("\nEvaluation multi-vues terminee.")
