
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from tqdm import tqdm
from uco3d import UCO3DDataset, UCO3DFrameDataBuilder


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

OUTPUT_DIR = Path("outputs/depth_diagnostics_200frames_v2")
IMAGE_DIR = OUTPUT_DIR / "selected_frame_images"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
IMAGE_DIR.mkdir(parents=True, exist_ok=True)

N_FRAMES = 200
FOREGROUND_THRESHOLD = 0.5

# Échelles visuelles communes pour les images diagnostiques.
# Elles peuvent être ajustées après observation des résultats.
DEPTH_VMIN = 5.0
DEPTH_VMAX = 25.0

ZBUFFER_VMIN = 5.0
ZBUFFER_VMAX = 11.0

DIFF_LIMIT = 8.0

# Nombre de meilleures et moins bonnes frames à visualiser.
N_BEST = 10
N_WORST = 10


# ============================================================
# 2. UTILITAIRES
# ============================================================

def to_numpy(value):
    if torch.is_tensor(value):
        return value.detach().cpu().numpy()

    return np.asarray(value)


def prepare_map(value):
    return np.squeeze(
        to_numpy(value).astype(np.float32)
    )


def prepare_rgb(image):
    image = np.squeeze(to_numpy(image))

    if image.ndim != 3:
        raise ValueError(
            f"Format RGB inattendu : {image.shape}"
        )

    if image.shape[0] == 3:
        image = np.transpose(image, (1, 2, 0))

    elif image.shape[-1] != 3:
        raise ValueError(
            f"Canaux RGB inconnus : {image.shape}"
        )

    image = image.astype(np.float32)

    if np.nanmax(image) > 1.0:
        image /= 255.0

    return np.clip(image, 0.0, 1.0)


def get_foreground_mask(frame, height, width):

    if not hasattr(frame, "fg_probability"):
        raise AttributeError(
            "Le champ fg_probability est absent."
        )

    probability = prepare_map(frame.fg_probability)

    if probability.shape != (height, width):
        raise ValueError(
            f"Foreground shape {probability.shape}, "
            f"attendu {(height, width)}"
        )

    if np.nanmax(probability) > 1.0:
        probability = probability / 255.0

    foreground = (
        np.isfinite(probability)
        & (probability > FOREGROUND_THRESHOLD)
    )

    return probability, foreground


def calculate_metrics(
    depth_map,
    z_buffer,
    comparable,
    valid_region
):

    valid_pixels = int(valid_region.sum())
    comparable_pixels = int(comparable.sum())

    coverage = (
        comparable_pixels / valid_pixels * 100.0
        if valid_pixels > 0
        else np.nan
    )

    if comparable_pixels == 0:

        return {
            "valid_pixels": valid_pixels,
            "comparable_pixels": comparable_pixels,
            "coverage_percent": coverage,
            "mae": np.nan,
            "rmse": np.nan,
            "median_ae": np.nan,
            "bias": np.nan,
            "correlation": np.nan,
        }

    reference = z_buffer[comparable]
    estimated = depth_map[comparable]

    errors = estimated - reference
    absolute_errors = np.abs(errors)

    if (
        len(reference) > 1
        and np.std(reference) > 1e-8
        and np.std(estimated) > 1e-8
    ):
        correlation = float(
            np.corrcoef(reference, estimated)[0, 1]
        )
    else:
        correlation = np.nan

    return {
        "valid_pixels": valid_pixels,
        "comparable_pixels": comparable_pixels,
        "coverage_percent": coverage,
        "mae": float(np.mean(absolute_errors)),
        "rmse": float(np.sqrt(np.mean(errors ** 2))),
        "median_ae": float(np.median(absolute_errors)),
        "bias": float(np.mean(errors)),
        "correlation": correlation,
    }


# ============================================================
# 3. CHARGEMENT DATASET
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
    pick_sequences=(SEQUENCE_NAME,),
)

print("Nombre de frames :", len(dataset))

if len(dataset) < N_FRAMES:
    raise RuntimeError(
        f"Le dataset contient seulement {len(dataset)} frames."
    )


# ============================================================
# 4. CHARGEMENT NUAGE 3D
# ============================================================

print("\nChargement du nuage segmenté...")

reference_frame = dataset[(SEQUENCE_NAME, 0)]

points = (
    reference_frame
    .sequence_segmented_point_cloud
    .xyz
    .detach()
)

valid_points = torch.isfinite(points).all(dim=1)
points = points[valid_points]

print("Nombre de points 3D :", len(points))


# ============================================================
# 5. EVALUATION DES 200 FRAMES
# ============================================================

rows = []

print("\nDébut de l'évaluation des 200 frames...\n")

for frame_number in tqdm(range(N_FRAMES)):

    frame = dataset[(SEQUENCE_NAME, frame_number)]

    # --------------------------------------------------------
    # Depth Map et Depth Mask
    # --------------------------------------------------------

    depth_map = prepare_map(frame.depth_map[0])
    depth_mask = prepare_map(frame.depth_mask[0])

    height, width = depth_map.shape

    valid_depth = (
        np.isfinite(depth_map)
        & (depth_map > 0)
        & (depth_mask > 0.5)
    )

    # --------------------------------------------------------
    # Foreground
    # --------------------------------------------------------

    fg_probability, foreground_mask = (
        get_foreground_mask(frame, height, width)
    )

    object_valid = valid_depth & foreground_mask

    background_valid = valid_depth & ~foreground_mask

    # --------------------------------------------------------
    # Projection 3D
    # --------------------------------------------------------

    camera = frame.camera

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

    indices = np.where(valid_projection)[0]

    u = np.rint(x[indices]).astype(np.int32)
    v = np.rint(y[indices]).astype(np.int32)

    inside = (
        (u >= 0)
        & (u < width)
        & (v >= 0)
        & (v < height)
    )

    indices = indices[inside]
    u = u[inside]
    v = v[inside]

    z_projected = z[indices].astype(np.float32)

    # --------------------------------------------------------
    # Z-buffer
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # Comparaisons
    # --------------------------------------------------------

    comparable_all = has_3d & valid_depth

    comparable_object = has_3d & object_valid

    comparable_background = has_3d & background_valid

    # --------------------------------------------------------
    # Métriques
    # --------------------------------------------------------

    all_metrics = calculate_metrics(
        depth_map,
        z_buffer,
        comparable_all,
        valid_depth
    )

    object_metrics = calculate_metrics(
        depth_map,
        z_buffer,
        comparable_object,
        object_valid
    )

    background_metrics = calculate_metrics(
        depth_map,
        z_buffer,
        comparable_background,
        background_valid
    )

    row = {
        "frame": frame_number,

        "all_valid_pixels": all_metrics["valid_pixels"],
        "all_comparable_pixels": all_metrics["comparable_pixels"],
        "all_coverage_percent": all_metrics["coverage_percent"],
        "all_mae": all_metrics["mae"],
        "all_rmse": all_metrics["rmse"],
        "all_median_ae": all_metrics["median_ae"],
        "all_bias": all_metrics["bias"],
        "all_correlation": all_metrics["correlation"],

        "object_valid_pixels": object_metrics["valid_pixels"],
        "object_comparable_pixels": object_metrics["comparable_pixels"],
        "object_coverage_percent": object_metrics["coverage_percent"],
        "object_mae": object_metrics["mae"],
        "object_rmse": object_metrics["rmse"],
        "object_median_ae": object_metrics["median_ae"],
        "object_bias": object_metrics["bias"],
        "object_correlation": object_metrics["correlation"],

        "background_valid_pixels": background_metrics["valid_pixels"],
        "background_comparable_pixels": background_metrics["comparable_pixels"],
        "background_coverage_percent": background_metrics["coverage_percent"],
        "background_mae": background_metrics["mae"],
        "background_rmse": background_metrics["rmse"],
        "background_median_ae": background_metrics["median_ae"],
        "background_bias": background_metrics["bias"],
        "background_correlation": background_metrics["correlation"],
    }

    rows.append(row)


# ============================================================
# 6. EXPORT CSV
# ============================================================

df = pd.DataFrame(rows)

csv_path = OUTPUT_DIR / "motor_200_frames_metrics_v2.csv"

df.to_csv(csv_path, index=False)

print("\nCSV sauvegardé :", csv_path)


# ============================================================
# 7. STATISTIQUES GLOBALES
# ============================================================

print("\n" + "=" * 70)
print("STATISTIQUES GLOBALES - FOREGROUND")
print("=" * 70)

object_columns = [
    "object_coverage_percent",
    "object_mae",
    "object_rmse",
    "object_median_ae",
    "object_bias",
    "object_correlation",
]

for column in object_columns:

    values = df[column].replace(
        [np.inf, -np.inf],
        np.nan
    ).dropna()

    print(f"\n{column}")
    print("Moyenne :", values.mean())
    print("Médiane :", values.median())
    print("Minimum :", values.min())
    print("Maximum :", values.max())


# ============================================================
# 8. MEILLEURES ET PIRES FRAMES
# ============================================================

valid_df = df.dropna(subset=["object_mae"]).copy()

best_frames = valid_df.nsmallest(
    N_BEST,
    "object_mae"
)

worst_frames = valid_df.nlargest(
    N_WORST,
    "object_mae"
)

best_frames.to_csv(
    OUTPUT_DIR / "best_10_frames.csv",
    index=False
)

worst_frames.to_csv(
    OUTPUT_DIR / "worst_10_frames.csv",
    index=False
)

print("\n" + "=" * 70)
print("TOP 10 - MEILLEURES FRAMES")
print("=" * 70)

print(
    best_frames[
        [
            "frame",
            "object_coverage_percent",
            "object_mae",
            "object_rmse",
            "object_median_ae",
            "object_correlation",
        ]
    ].to_string(index=False)
)

print("\n" + "=" * 70)
print("TOP 10 - PIRES FRAMES")
print("=" * 70)

print(
    worst_frames[
        [
            "frame",
            "object_coverage_percent",
            "object_mae",
            "object_rmse",
            "object_median_ae",
            "object_correlation",
        ]
    ].to_string(index=False)
)


# ============================================================
# 9. GRAPHIQUES SUR 200 FRAMES
# ============================================================

def save_metric_plot(
    x,
    y,
    title,
    ylabel,
    filename,
    color="tab:blue"
):

    plt.figure(figsize=(15, 5))

    plt.plot(
        x,
        y,
        color=color,
        linewidth=1.5
    )

    plt.xlabel("Frame")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True, alpha=0.35)

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / filename,
        dpi=150
    )

    plt.close()


frames = df["frame"]

save_metric_plot(
    frames,
    df["object_mae"],
    "Object MAE - 200 Frames",
    "MAE",
    "object_mae_200frames.png"
)

save_metric_plot(
    frames,
    df["object_rmse"],
    "Object RMSE - 200 Frames",
    "RMSE",
    "object_rmse_200frames.png"
)

save_metric_plot(
    frames,
    df["object_median_ae"],
    "Object Median Absolute Error - 200 Frames",
    "Median AE",
    "object_median_ae_200frames.png"
)

save_metric_plot(
    frames,
    df["object_coverage_percent"],
    "Foreground Coverage - 200 Frames",
    "Coverage (%)",
    "object_coverage_200frames.png"
)

save_metric_plot(
    frames,
    df["object_correlation"],
    "Depth Correlation - 200 Frames",
    "Correlation",
    "object_correlation_200frames.png"
)


# ============================================================
# 10. VISUALISATION DES 20 FRAMES SELECTIONNEES
# ============================================================

selected_numbers = sorted(
    set(
        best_frames["frame"].astype(int).tolist()
        + worst_frames["frame"].astype(int).tolist()
    )
)

print("\nGénération des images diagnostiques...")
print("Frames sélectionnées :", selected_numbers)

for frame_number in tqdm(selected_numbers):

    frame = dataset[(SEQUENCE_NAME, frame_number)]

    rgb = prepare_rgb(frame.image_rgb)

    depth_map = prepare_map(frame.depth_map[0])
    depth_mask = prepare_map(frame.depth_mask[0])

    height, width = depth_map.shape

    fg_probability, foreground_mask = (
        get_foreground_mask(frame, height, width)
    )

    valid_depth = (
        np.isfinite(depth_map)
        & (depth_map > 0)
        & (depth_mask > 0.5)
    )

    object_valid = valid_depth & foreground_mask

    camera = frame.camera

    with torch.no_grad():

        projected = camera.transform_points_screen(
            points.unsqueeze(0)
        )[0]

        points_camera = camera.transform_points_to_camera_coords(
            points.unsqueeze(0)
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

    indices = np.where(valid_projection)[0]

    u = np.rint(x[indices]).astype(np.int32)
    v = np.rint(y[indices]).astype(np.int32)

    inside = (
        (u >= 0)
        & (u < width)
        & (v >= 0)
        & (v < height)
    )

    indices = indices[inside]
    u = u[inside]
    v = v[inside]

    z_projected = z[indices].astype(np.float32)

    z_buffer = np.full(
        (height, width),
        np.inf,
        dtype=np.float32
    )

    np.minimum.at(
        z_buffer.ravel(),
        v * width + u,
        z_projected
    )

    has_3d = np.isfinite(z_buffer)

    comparable_object = has_3d & object_valid

    depth_display = np.where(
        valid_depth,
        depth_map,
        np.nan
    )

    z_display = np.where(
        has_3d,
        z_buffer,
        np.nan
    )

    difference = np.full(
        (height, width),
        np.nan,
        dtype=np.float32
    )

    difference[comparable_object] = (
        depth_map[comparable_object]
        - z_buffer[comparable_object]
    )

    metric_row = df.loc[
        df["frame"] == frame_number
    ].iloc[0]

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(17, 10)
    )

    fig.suptitle(
        f"MOTOR - Frame {frame_number} | "
        f"Object MAE = {metric_row['object_mae']:.4f} | "
        f"Coverage = {metric_row['object_coverage_percent']:.2f}%",
        fontsize=14
    )

    axes[0, 0].imshow(rgb)
    axes[0, 0].set_title("1. RGB Original")
    axes[0, 0].axis("off")

    axes[0, 1].imshow(
        foreground_mask,
        cmap="gray",
        vmin=0,
        vmax=1
    )
    axes[0, 1].set_title("2. Foreground Mask")
    axes[0, 1].axis("off")

    axes[0, 2].imshow(
        depth_display,
        cmap="viridis",
        vmin=DEPTH_VMIN,
        vmax=DEPTH_VMAX
    )
    axes[0, 2].set_title("3. uCO3D Depth Map")
    axes[0, 2].axis("off")

    axes[1, 0].imshow(
        z_display,
        cmap="viridis",
        vmin=ZBUFFER_VMIN,
        vmax=ZBUFFER_VMAX
    )
    axes[1, 0].set_title("4. Projected 3D Z-buffer")
    axes[1, 0].axis("off")

    axes[1, 1].imshow(
        difference,
        cmap="coolwarm",
        vmin=-DIFF_LIMIT,
        vmax=DIFF_LIMIT
    )
    axes[1, 1].set_title("5. Object Depth Difference")
    axes[1, 1].axis("off")

    axes[1, 2].imshow(
        comparable_object,
        cmap="gray",
        vmin=0,
        vmax=1
    )
    axes[1, 2].set_title("6. Comparable Object Pixels")
    axes[1, 2].axis("off")

    plt.tight_layout()

    output_path = IMAGE_DIR / (
        f"motor_frame_{frame_number:03d}.png"
    )

    plt.savefig(
        output_path,
        dpi=130,
        bbox_inches="tight"
    )

    plt.close(fig)


# ============================================================
# 11. RESUME FINAL
# ============================================================

print("\n" + "=" * 70)
print("EXPERIENCE V2 - 200 FRAMES TERMINEE")
print("=" * 70)

print("Nombre de frames :", len(df))
print("CSV :", csv_path)

print("Graphiques :")
print(" - object_mae_200frames.png")
print(" - object_rmse_200frames.png")
print(" - object_median_ae_200frames.png")
print(" - object_coverage_200frames.png")
print(" - object_correlation_200frames.png")

print("\nImages diagnostiques :")
print(IMAGE_DIR)

print("\nMeilleures frames :", len(best_frames))
print("Pires frames :", len(worst_frames))

print("\nTerminé.")
