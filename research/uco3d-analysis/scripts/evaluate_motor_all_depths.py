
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
# 2. FONCTION D'EVALUATION D'UNE FRAME
# ==========================================

def evaluate_frame(frame_number):

    frame = dataset[(motor, frame_number)]

    depth_map = (
        frame.depth_map[0].detach().cpu().numpy()
    )

    depth_mask = (
        frame.depth_mask[0].detach().cpu().numpy()
    )

    points = (
        frame.sequence_segmented_point_cloud.xyz.detach()
    )

    camera = frame.camera

    height, width = depth_map.shape

    # ======================================
    # 3. PROJECTION 3D -> 2D
    # ======================================

    valid_points = torch.isfinite(points).all(dim=1)
    points = points[valid_points]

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

    # ======================================
    # 4. FILTRAGE DES POINTS
    # ======================================

    inside = (
        (x >= 0) & (x < width) &
        (y >= 0) & (y < height)
    )

    in_front = z > 0

    valid = (
        inside &
        in_front &
        np.isfinite(z)
    )

    x = x[valid]
    y = y[valid]
    z = z[valid]

    u = np.rint(x).astype(int)
    v = np.rint(y).astype(int)

    # ======================================
    # 5. Z-BUFFER
    # ======================================

    pixel_indices = v * width + u

    z_buffer = np.full(
        height * width,
        np.inf,
        dtype=np.float32
    )

    np.minimum.at(
        z_buffer,
        pixel_indices,
        z.astype(np.float32)
    )

    z_buffer = z_buffer.reshape(height, width)

    # ======================================
    # 6. COMPARAISON DES PROFONDEURS
    # ======================================

    valid_comparison = (
        np.isfinite(z_buffer) &
        (z_buffer > 0) &
        np.isfinite(depth_map) &
        (depth_map > 0) &
        (depth_mask > 0.5)
    )

    z_3d = z_buffer[valid_comparison]
    z_depth = depth_map[valid_comparison]

    if len(z_3d) == 0:
        print(f"ATTENTION : aucun pixel comparable pour frame {frame_number}")
        return None

    # ======================================
    # 7. METRIQUES
    # ======================================

    errors = z_3d - z_depth
    absolute_errors = np.abs(errors)

    relative_errors = (
        absolute_errors / np.maximum(z_depth, 1e-6)
    )

    mae = np.mean(absolute_errors)
    rmse = np.sqrt(np.mean(errors ** 2))

    median_error = np.median(absolute_errors)
    mean_relative_error = np.mean(relative_errors) * 100

    correlation = np.corrcoef(z_3d, z_depth)[0, 1]

    # Régression linéaire : depth_map = a * z_3d + b
    slope, intercept = np.polyfit(z_3d, z_depth, 1)

    # Pourcentage d'erreurs sous différents seuils
    ratios = {
        threshold: np.mean(absolute_errors < threshold) * 100
        for threshold in [0.1, 0.25, 0.5, 1.0]
    }

    result = {
        "Frame": frame_number,
        "Comparable_pixels": len(z_3d),
        "MAE": mae,
        "RMSE": rmse,
        "Median_absolute_error": median_error,
        "Mean_relative_error_percent": mean_relative_error,
        "Pearson_correlation": correlation,
        "Regression_slope": slope,
        "Regression_intercept": intercept,
        "Error_below_0.1_percent": ratios[0.1],
        "Error_below_0.25_percent": ratios[0.25],
        "Error_below_0.5_percent": ratios[0.5],
        "Error_below_1.0_percent": ratios[1.0],
    }

    # ======================================
    # 8. AFFICHAGE
    # ======================================

    print(f"\n========== FRAME {frame_number} ==========")

    print("Comparable pixels:", len(z_3d))

    print("\n3D camera depth:")
    print("Mean:", np.mean(z_3d))
    print("Median:", np.median(z_3d))

    print("\nDepth map:")
    print("Mean:", np.mean(z_depth))
    print("Median:", np.median(z_depth))

    print("\nERROR METRICS")
    print("MAE:", mae)
    print("RMSE:", rmse)
    print("Median absolute error:", median_error)
    print("Mean relative error (%):", mean_relative_error)
    print("Pearson correlation:", correlation)

    print("\nLINEAR REGRESSION")
    print("Slope:", slope)
    print("Intercept:", intercept)

    print("\nERROR DISTRIBUTION")
    for threshold, ratio in ratios.items():
        print(f"Error < {threshold}: {ratio:.2f}%")

    return result


# ==========================================
# 9. EVALUATION DES SIX FRAMES
# ==========================================

print("\n==========================================")
print("MOTOR - MULTI-FRAME DEPTH EVALUATION")
print("==========================================")

results = []

for frame_number in frames_to_test:

    result = evaluate_frame(frame_number)

    if result is not None:
        results.append(result)


# ==========================================
# 10. TABLEAU RECAPITULATIF
# ==========================================

if not results:
    raise RuntimeError("Aucune frame n'a pu être évaluée.")

df = pd.DataFrame(results)

print("\n==========================================")
print("FINAL COMPARISON")
print("==========================================")

columns = [
    "Frame",
    "Comparable_pixels",
    "MAE",
    "RMSE",
    "Pearson_correlation",
    "Regression_slope",
]

print(df[columns].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

# ==========================================
# 11. SAUVEGARDE CSV
# ==========================================

output_file = "motor_depth_consistency_results.csv"

df.to_csv(output_file, index=False)

print("\nResults saved to:", output_file)
print("\nEvaluation terminee.")
