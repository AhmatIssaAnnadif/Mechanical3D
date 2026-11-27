
import os
import torch
import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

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

tile_size = 100

test_size = 0.30

random_state = 42

minimum_points = 100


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
# 3. NUAGE DE POINTS 3D
# ==================================================

print("\nChargement du nuage de points...")

reference_frame = dataset[(motor, frames_to_test[0])]

points = (
    reference_frame.sequence_segmented_point_cloud.xyz
    .detach()
)

valid_points = torch.isfinite(points).all(dim=1)

points = points[valid_points]

print("Nombre de points 3D :", len(points))


# ==================================================
# 4. RESULTATS
# ==================================================

results = []


# ==================================================
# 5. EVALUATION SPATIALE
# ==================================================

for frame_number in frames_to_test:

    print("\n" + "=" * 65)
    print(f"FRAME {frame_number}")
    print("=" * 65)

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
    # 5.2 Coordonnees pixels
    # ----------------------------------------------

    u = np.zeros(len(points), dtype=np.int32)
    v = np.zeros(len(points), dtype=np.int32)

    indices = np.where(valid_projection)[0]

    u[indices] = np.rint(x[indices]).astype(np.int32)
    v[indices] = np.rint(y[indices]).astype(np.int32)

    # ----------------------------------------------
    # 5.3 Z-buffer
    # ----------------------------------------------

    z_buffer = np.full(
        (height, width),
        np.inf,
        dtype=np.float32
    )

    flat_indices = v[indices] * width + u[indices]

    np.minimum.at(
        z_buffer.ravel(),
        flat_indices,
        z[indices].astype(np.float32)
    )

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

    # ----------------------------------------------
    # 5.4 Echantillonnage des profondeurs
    # ----------------------------------------------

    visible_indices = np.where(visible)[0]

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

    valid = (
        visible &
        sampled_mask &
        np.isfinite(sampled_depth) &
        (sampled_depth > 0)
    )

    valid_count = int(valid.sum())

    print("Points projetés :", int(valid_projection.sum()))
    print("Points visibles :", int(visible.sum()))
    print("Points valides :", valid_count)

    if valid_count < minimum_points:
        print("Pas assez de points. Frame ignorée.")
        continue

    # ----------------------------------------------
    # 5.5 Donnees valides
    # ----------------------------------------------

    X = z[valid].reshape(-1, 1)
    y_true = sampled_depth[valid]

    valid_u = u[valid]
    valid_v = v[valid]

    # ----------------------------------------------
    # 5.6 Creation des groupes spatiaux
    # ----------------------------------------------

    n_tiles_x = int(np.ceil(width / tile_size))

    tile_x = valid_u // tile_size
    tile_y = valid_v // tile_size

    groups = (
        tile_y * n_tiles_x + tile_x
    )

    unique_groups = np.unique(groups)

    print("\nVALIDATION SPATIALE")

    print("Taille des cellules :", tile_size, "pixels")
    print("Nombre de cellules occupees :", len(unique_groups))

    if len(unique_groups) < 4:
        print("Pas assez de cellules spatiales.")
        continue

    # ----------------------------------------------
    # 5.7 Separation par groupes spatiaux
    # ----------------------------------------------

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=test_size,
        random_state=random_state
    )

    train_indices, test_indices = next(
        splitter.split(
            X,
            y_true,
            groups=groups
        )
    )

    X_train = X[train_indices]
    X_test = X[test_indices]

    y_train = y_true[train_indices]
    y_test = y_true[test_indices]

    train_groups = np.unique(groups[train_indices])
    test_groups = np.unique(groups[test_indices])

    print("Cellules train :", len(train_groups))
    print("Cellules test :", len(test_groups))

    print("Points train :", len(X_train))
    print("Points test :", len(X_test))

    # Vérification : aucune cellule commune
    common_groups = np.intersect1d(
        train_groups,
        test_groups
    )

    print("Cellules communes :", len(common_groups))

    if len(common_groups) != 0:
        raise RuntimeError(
            "Erreur : des cellules sont presentes dans les deux groupes."
        )

    # ----------------------------------------------
    # 5.8 Baseline : profondeur 3D directe
    # ----------------------------------------------

    baseline_predictions = X_test.ravel()

    baseline_mae = float(
        mean_absolute_error(
            y_test,
            baseline_predictions
        )
    )

    baseline_rmse = float(
        np.sqrt(
            mean_squared_error(
                y_test,
                baseline_predictions
            )
        )
    )

    baseline_r2 = float(
        r2_score(
            y_test,
            baseline_predictions
        )
    )

    # ----------------------------------------------
    # 5.9 Apprentissage de la regression
    # ----------------------------------------------

    regression = LinearRegression()

    regression.fit(
        X_train,
        y_train
    )

    slope = float(regression.coef_[0])

    intercept = float(regression.intercept_)

    # ----------------------------------------------
    # 5.10 Evaluation sur les cellules inconnues
    # ----------------------------------------------

    predictions = regression.predict(X_test)

    corrected_mae = float(
        mean_absolute_error(
            y_test,
            predictions
        )
    )

    corrected_rmse = float(
        np.sqrt(
            mean_squared_error(
                y_test,
                predictions
            )
        )
    )

    corrected_r2 = float(
        r2_score(
            y_test,
            predictions
        )
    )

    improvement = baseline_mae - corrected_mae

    # ----------------------------------------------
    # 5.11 Affichage
    # ----------------------------------------------

    print("\nBASELINE - TEST SPATIAL")

    print("MAE :", baseline_mae)
    print("RMSE :", baseline_rmse)
    print("R2 :", baseline_r2)

    print("\nREGRESSION")

    print("Slope :", slope)
    print("Intercept :", intercept)

    print("\nREGRESSION - TEST SPATIAL")

    print("MAE :", corrected_mae)
    print("RMSE :", corrected_rmse)
    print("R2 :", corrected_r2)

    print("\nAMELIORATION")

    print("MAE improvement :", improvement)

    # ----------------------------------------------
    # 5.12 Sauvegarde des resultats
    # ----------------------------------------------

    results.append({

        "frame": frame_number,

        "valid_points": valid_count,

        "tile_size": tile_size,

        "train_tiles": len(train_groups),
        "test_tiles": len(test_groups),

        "train_points": len(X_train),
        "test_points": len(X_test),

        "slope": slope,
        "intercept": intercept,

        "baseline_MAE": baseline_mae,
        "baseline_RMSE": baseline_rmse,
        "baseline_R2": baseline_r2,

        "spatial_MAE": corrected_mae,
        "spatial_RMSE": corrected_rmse,
        "spatial_R2": corrected_r2,

        "MAE_improvement": improvement,

    })


# ==================================================
# 6. TABLEAU FINAL
# ==================================================

print("\n" + "=" * 65)
print("RESUME FINAL - SPATIAL HOLDOUT VALIDATION")
print("=" * 65)

results_df = pd.DataFrame(results)

if not results_df.empty:

    print(
        results_df.to_string(
            index=False
        )
    )

    results_df.to_csv(
        "motor_depth_calibration_spatial.csv",
        index=False
    )

    print("\nFichier sauvegarde :")
    print("motor_depth_calibration_spatial.csv")

else:

    print("Aucun resultat exploitable.")


print("\nEvaluation spatiale terminee.")
