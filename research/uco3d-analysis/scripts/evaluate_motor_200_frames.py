
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from uco3d import UCO3DDataset, UCO3DFrameDataBuilder
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import r2_score


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = os.environ["UCO3D_DATASET_ROOT"]

SUBSET_FILE = os.path.join(
    ROOT,
    "set_lists",
    "set_lists_all-categories.sqlite"
)

SEQUENCE_NAME = "20-38390-68010"

FRAMES = range(200)

TILE_SIZE = 100
TEST_SIZE = 0.30
RANDOM_STATE = 42

OUTPUT_DIR = Path("outputs/depth_diagnostics_200frames")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. FONCTIONS UTILITAIRES
# ============================================================

def to_numpy(value):
    if torch.is_tensor(value):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def calculate_metrics(reference, estimate):

    error = estimate - reference
    absolute_error = np.abs(error)

    return {
        "mae": float(np.mean(absolute_error)),
        "rmse": float(np.sqrt(np.mean(error ** 2))),
        "median_ae": float(np.median(absolute_error)),
        "bias": float(np.mean(error))
    }


def calculate_correlation(a, b):

    if len(a) < 2:
        return float("nan")

    if np.std(a) == 0 or np.std(b) == 0:
        return float("nan")

    return float(np.corrcoef(a, b)[0, 1])


# ============================================================
# 3. CHARGEMENT DU DATASET
# ============================================================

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
    subset_lists_file=SUBSET_FILE,
    subsets=["train"],
    frame_data_builder=builder,
    pick_sequences=(SEQUENCE_NAME,)
)


# ============================================================
# 4. CHARGEMENT DU NUAGE DE POINTS 3D
# ============================================================

print("\nChargement du nuage de points 3D...")

reference_frame = dataset[(SEQUENCE_NAME, 0)]

points = (
    reference_frame.sequence_segmented_point_cloud.xyz
    .detach()
)

valid_points = torch.isfinite(points).all(dim=1)
points = points[valid_points]

print("Nombre de points 3D :", len(points))


# ============================================================
# 5. EVALUATION DES 200 FRAMES
# ============================================================

results = []

for frame_number in FRAMES:

    print("\n" + "=" * 60)
    print(f"FRAME {frame_number}/199")
    print("=" * 60)

    try:

        # ----------------------------------------------------
        # 5.1 Charger les données
        # ----------------------------------------------------

        frame = dataset[(SEQUENCE_NAME, frame_number)]

        depth_map = to_numpy(
            frame.depth_map[0]
        ).astype(np.float32)

        depth_mask = to_numpy(
            frame.depth_mask[0]
        )

        height, width = depth_map.shape

        camera = frame.camera

        # ----------------------------------------------------
        # 5.2 Projection du nuage 3D
        # ----------------------------------------------------

        with torch.no_grad():

            points_batch = points.unsqueeze(0)

            projected = camera.transform_points_screen(
                points_batch
            )[0]

            points_camera = camera.transform_points_to_camera_coords(
                points_batch
            )[0]

        projected = to_numpy(projected)
        points_camera = to_numpy(points_camera)

        x = projected[:, 0]
        y = projected[:, 1]
        z = points_camera[:, 2]

        valid_projection = (
            np.isfinite(x)
            & np.isfinite(y)
            & np.isfinite(z)
            & (z > 0)
            & (x >= 0)
            & (x < width)
            & (y >= 0)
            & (y < height)
        )

        projected_indices = np.where(valid_projection)[0]

        # ----------------------------------------------------
        # 5.3 Coordonnées pixels
        # ----------------------------------------------------

        u = np.rint(
            x[projected_indices]
        ).astype(np.int32)

        v = np.rint(
            y[projected_indices]
        ).astype(np.int32)

        inside = (
            (u >= 0)
            & (u < width)
            & (v >= 0)
            & (v < height)
        )

        projected_indices = projected_indices[inside]

        u = u[inside]
        v = v[inside]

        z_projected = z[projected_indices].astype(np.float32)

        # ----------------------------------------------------
        # 5.4 Construction du Z-buffer
        # ----------------------------------------------------

        z_buffer = np.full(
            (height, width),
            np.inf,
            dtype=np.float32
        )

        flat_indices = v * width + u

        np.minimum.at(
            z_buffer.ravel(),
            flat_indices,
            z_projected
        )

        has_3d = np.isfinite(z_buffer)

        # ----------------------------------------------------
        # 5.5 Pixels comparables
        # ----------------------------------------------------

        valid_depth_map = (
            np.isfinite(depth_map)
            & (depth_map > 0)
            & (depth_mask > 0.5)
        )

        comparable = has_3d & valid_depth_map

        rows, cols = np.where(comparable)

        comparable_pixels = len(rows)

        valid_depth_pixels = int(valid_depth_map.sum())

        projected_depth_pixels = int(has_3d.sum())

        if comparable_pixels < 100:

            print("Pas assez de pixels comparables.")
            continue

        z_reference = z_buffer[rows, cols]

        depth_estimate = depth_map[rows, cols]

        # ----------------------------------------------------
        # 5.6 Séparation spatiale Train / Test
        # ----------------------------------------------------

        n_tiles_x = int(np.ceil(width / TILE_SIZE))

        groups = (
            (rows // TILE_SIZE) * n_tiles_x
            + (cols // TILE_SIZE)
        )

        unique_groups = np.unique(groups)

        if len(unique_groups) < 2:

            print("Pas assez de cellules spatiales.")
            continue

        splitter = GroupShuffleSplit(
            n_splits=1,
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE
        )

        train_idx, test_idx = next(
            splitter.split(
                np.column_stack((cols, rows)),
                depth_estimate,
                groups=groups
            )
        )

        train_groups = np.unique(groups[train_idx])
        test_groups = np.unique(groups[test_idx])

        common_groups = np.intersect1d(
            train_groups,
            test_groups
        )

        if len(common_groups) > 0:

            raise RuntimeError(
                "Chevauchement entre les cellules Train et Test."
            )

        # ----------------------------------------------------
        # 5.7 Comparaison brute sur TEST
        # ----------------------------------------------------

        raw_metrics = calculate_metrics(
            z_reference[test_idx],
            depth_estimate[test_idx]
        )

        raw_correlation = calculate_correlation(
            z_reference[test_idx],
            depth_estimate[test_idx]
        )

        # ----------------------------------------------------
        # 5.8 Calibration entraînée uniquement sur TRAIN
        # ----------------------------------------------------

        model = LinearRegression()

        model.fit(
            z_reference[train_idx].reshape(-1, 1),
            depth_estimate[train_idx]
        )

        calibrated_test = model.predict(
            z_reference[test_idx].reshape(-1, 1)
        )

        calibrated_metrics = calculate_metrics(
            depth_estimate[test_idx],
            calibrated_test
        )

        calibrated_r2 = r2_score(
            depth_estimate[test_idx],
            calibrated_test
        )

        # ----------------------------------------------------
        # 5.9 Couverture de la Depth Map
        # ----------------------------------------------------

        coverage = (
            comparable_pixels / valid_depth_pixels
            if valid_depth_pixels > 0
            else float("nan")
        )

        # ----------------------------------------------------
        # 5.10 Enregistrer les résultats
        # ----------------------------------------------------

        row = {
            "frame": frame_number,

            "projected_3d_pixels": projected_depth_pixels,

            "valid_depth_pixels": valid_depth_pixels,

            "comparable_pixels": comparable_pixels,

            "coverage_ratio": coverage,

            "train_pixels": len(train_idx),

            "test_pixels": len(test_idx),

            "slope": float(model.coef_[0]),

            "intercept": float(model.intercept_),

            "raw_test_mae": raw_metrics["mae"],

            "raw_test_rmse": raw_metrics["rmse"],

            "raw_test_median_ae": raw_metrics["median_ae"],

            "raw_test_bias": raw_metrics["bias"],

            "raw_test_correlation": raw_correlation,

            "calibrated_test_mae": calibrated_metrics["mae"],

            "calibrated_test_rmse": calibrated_metrics["rmse"],

            "calibrated_test_r2": float(calibrated_r2)
        }

        results.append(row)

        # ----------------------------------------------------
        # 5.11 Affichage
        # ----------------------------------------------------

        print("Pixels comparables :", comparable_pixels)

        print(f"Couverture : {coverage * 100:.2f}%")

        print(
            f"MAE brute : {raw_metrics['mae']:.4f}"
        )

        print(
            f"RMSE brute : {raw_metrics['rmse']:.4f}"
        )

        print(
            f"MAE calibrée : {calibrated_metrics['mae']:.4f}"
        )

        print(
            f"R² calibré : {calibrated_r2:.4f}"
        )

        print(
            f"Pente : {model.coef_[0]:.6f}"
        )

    except Exception as error:

        print(
            f"ERREUR FRAME {frame_number} : {error}"
        )


# ============================================================
# 6. SAUVEGARDE CSV
# ============================================================

print("\n" + "=" * 60)
print("SAUVEGARDE DES RESULTATS")
print("=" * 60)

if len(results) == 0:

    raise RuntimeError(
        "Aucune frame n'a pu être évaluée."
    )

df = pd.DataFrame(results)

csv_path = OUTPUT_DIR / "motor_200_frames_metrics.csv"

df.to_csv(csv_path, index=False)

print("\nCSV sauvegardé :", csv_path)

print("Frames évaluées :", len(df))


# ============================================================
# 7. STATISTIQUES GLOBALES
# ============================================================

print("\n" + "=" * 60)
print("STATISTIQUES GLOBALES")
print("=" * 60)

print(
    "\nMAE brute moyenne :",
    df["raw_test_mae"].mean()
)

print(
    "MAE brute médiane :",
    df["raw_test_mae"].median()
)

print(
    "\nMAE calibrée moyenne :",
    df["calibrated_test_mae"].mean()
)

print(
    "MAE calibrée médiane :",
    df["calibrated_test_mae"].median()
)

print(
    "\nR² calibré moyen :",
    df["calibrated_test_r2"].mean()
)

print(
    "Couverture moyenne :",
    df["coverage_ratio"].mean() * 100,
    "%"
)


# ============================================================
# 8. MEILLEURES ET MOINS BONNES FRAMES
# ============================================================

print("\n" + "=" * 60)
print("TOP 10 - MEILLEURES FRAMES")
print("=" * 60)

best_frames = df.sort_values(
    by="raw_test_mae",
    ascending=True
).head(10)

print(
    best_frames[
        [
            "frame",
            "comparable_pixels",
            "raw_test_mae",
            "calibrated_test_mae",
            "calibrated_test_r2",
            "coverage_ratio"
        ]
    ].to_string(index=False)
)


print("\n" + "=" * 60)
print("TOP 10 - MOINS BONNES FRAMES")
print("=" * 60)

worst_frames = df.sort_values(
    by="raw_test_mae",
    ascending=False
).head(10)

print(
    worst_frames[
        [
            "frame",
            "comparable_pixels",
            "raw_test_mae",
            "calibrated_test_mae",
            "calibrated_test_r2",
            "coverage_ratio"
        ]
    ].to_string(index=False)
)


# ============================================================
# 9. GRAPHIQUE MAE PAR FRAME
# ============================================================

plt.figure(figsize=(14, 6))

plt.plot(
    df["frame"],
    df["raw_test_mae"],
    label="Raw MAE"
)

plt.plot(
    df["frame"],
    df["calibrated_test_mae"],
    label="Calibrated MAE"
)

plt.xlabel("Frame")
plt.ylabel("MAE")

plt.title("Depth Comparison - MAE across 200 Frames")

plt.legend()
plt.grid(True)

plt.savefig(
    OUTPUT_DIR / "mae_all_frames.png",
    dpi=150,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 10. GRAPHIQUE R² PAR FRAME
# ============================================================

plt.figure(figsize=(14, 6))

plt.plot(
    df["frame"],
    df["calibrated_test_r2"],
    label="Calibrated R²"
)

plt.axhline(
    y=0,
    linestyle="--",
    label="R² = 0"
)

plt.xlabel("Frame")
plt.ylabel("R²")

plt.title("Spatial Calibration R² - 200 Frames")

plt.legend()
plt.grid(True)

plt.savefig(
    OUTPUT_DIR / "r2_all_frames.png",
    dpi=150,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 11. GRAPHIQUE COUVERTURE
# ============================================================

plt.figure(figsize=(14, 6))

plt.plot(
    df["frame"],
    df["coverage_ratio"] * 100,
    label="Depth Map Coverage"
)

plt.xlabel("Frame")
plt.ylabel("Coverage (%)")

plt.title("3D Point Cloud Coverage of Valid Depth Pixels")

plt.legend()
plt.grid(True)

plt.savefig(
    OUTPUT_DIR / "coverage_all_frames.png",
    dpi=150,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 12. FIN
# ============================================================

print("\n" + "=" * 60)
print("EVALUATION DES 200 FRAMES TERMINEE")
print("=" * 60)

print("\nRésultats disponibles dans :")
print(OUTPUT_DIR)

print("\nFichiers générés :")
print("- motor_200_frames_metrics.csv")
print("- mae_all_frames.png")
print("- r2_all_frames.png")
print("- coverage_all_frames.png")
