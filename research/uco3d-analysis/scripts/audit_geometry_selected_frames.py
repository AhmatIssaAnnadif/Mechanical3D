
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

FRAME_NUMBERS = [47, 99, 167]

OUTPUT_DIR = Path("outputs/geometry_audit")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FOREGROUND_THRESHOLD = 0.5

DEPTH_VMIN = 5.0
DEPTH_VMAX = 25.0

ZBUFFER_VMIN = 5.0
ZBUFFER_VMAX = 11.0

DIFF_LIMIT = 8.0

GRID_ROWS = 4
GRID_COLS = 4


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


def get_foreground(frame, height, width):

    probability = prepare_map(frame.fg_probability)

    if probability.shape != (height, width):
        raise ValueError(
            f"Foreground shape incorrecte : "
            f"{probability.shape}"
        )

    if np.nanmax(probability) > 1.0:
        probability /= 255.0

    mask = (
        np.isfinite(probability)
        & (probability > FOREGROUND_THRESHOLD)
    )

    return probability, mask


def calculate_metrics(depth, z_buffer, comparable):

    count = int(comparable.sum())

    if count == 0:
        return {
            "count": 0,
            "mae": np.nan,
            "rmse": np.nan,
            "median_ae": np.nan,
            "bias": np.nan,
            "correlation": np.nan,
            "p90_ae": np.nan,
            "p95_ae": np.nan,
        }

    estimated = depth[comparable]
    reference = z_buffer[comparable]

    errors = estimated - reference
    absolute_errors = np.abs(errors)

    if (
        np.std(estimated) > 1e-8
        and np.std(reference) > 1e-8
    ):
        correlation = float(
            np.corrcoef(reference, estimated)[0, 1]
        )
    else:
        correlation = np.nan

    return {
        "count": count,
        "mae": float(np.mean(absolute_errors)),
        "rmse": float(np.sqrt(np.mean(errors ** 2))),
        "median_ae": float(np.median(absolute_errors)),
        "bias": float(np.mean(errors)),
        "correlation": correlation,
        "p90_ae": float(np.percentile(absolute_errors, 90)),
        "p95_ae": float(np.percentile(absolute_errors, 95)),
    }


# ============================================================
# 3. PROJECTION ET Z-BUFFER
# ============================================================

def project_point_cloud(points, camera, height, width):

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

    valid = (
        np.isfinite(x)
        & np.isfinite(y)
        & np.isfinite(z)
        & (z > 0)
        & (x >= 0)
        & (x < width)
        & (y >= 0)
        & (y < height)
    )

    indices = np.where(valid)[0]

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

    flat_indices = v * width + u

    np.minimum.at(
        z_buffer.ravel(),
        flat_indices,
        z_projected
    )

    return {
        "x": u,
        "y": v,
        "z": z_projected,
        "z_buffer": z_buffer,
        "projected_points": len(indices),
    }


# ============================================================
# 4. ANALYSE REGIONALE
# ============================================================

def regional_analysis(
    depth,
    z_buffer,
    comparable,
    foreground_mask,
    frame_number
):

    rows = []

    ys, xs = np.where(foreground_mask)

    if len(xs) == 0:
        return rows

    x_min, x_max = xs.min(), xs.max()
    y_min, y_max = ys.min(), ys.max()

    x_edges = np.linspace(
        x_min, x_max + 1, GRID_COLS + 1
    ).astype(int)

    y_edges = np.linspace(
        y_min, y_max + 1, GRID_ROWS + 1
    ).astype(int)

    for r in range(GRID_ROWS):
        for c in range(GRID_COLS):

            x1, x2 = x_edges[c], x_edges[c + 1]
            y1, y2 = y_edges[r], y_edges[r + 1]

            region = np.zeros(
                foreground_mask.shape,
                dtype=bool
            )

            region[y1:y2, x1:x2] = True

            region_comparable = comparable & region

            metrics = calculate_metrics(
                depth,
                z_buffer,
                region_comparable
            )

            rows.append({
                "frame": frame_number,
                "grid_row": r,
                "grid_col": c,
                "x_min": x1,
                "x_max": x2,
                "y_min": y1,
                "y_max": y2,
                **metrics
            })

    return rows


# ============================================================
# 5. CHARGEMENT DATASET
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

print("Frames disponibles :", len(dataset))


# ============================================================
# 6. CHARGEMENT DU NUAGE 3D
# ============================================================

print("\nChargement du nuage 3D...")

reference_frame = dataset[(SEQUENCE_NAME, 0)]

points = (
    reference_frame
    .sequence_segmented_point_cloud
    .xyz
    .detach()
)

valid_points = torch.isfinite(points).all(dim=1)
points = points[valid_points]

print("Points 3D valides :", len(points))


# ============================================================
# 7. AUDIT DES TROIS FRAMES
# ============================================================

global_rows = []
regional_rows = []

for frame_number in tqdm(FRAME_NUMBERS):

    print(f"\nAnalyse frame {frame_number}")

    frame = dataset[(SEQUENCE_NAME, frame_number)]

    rgb = prepare_rgb(frame.image_rgb)

    depth = prepare_map(frame.depth_map[0])
    depth_mask = prepare_map(frame.depth_mask[0])

    height, width = depth.shape

    valid_depth = (
        np.isfinite(depth)
        & (depth > 0)
        & (depth_mask > 0.5)
    )

    fg_probability, foreground = get_foreground(
        frame, height, width
    )

    object_valid = valid_depth & foreground

    # --------------------------------------------------------
    # Projection
    # --------------------------------------------------------

    projection = project_point_cloud(
        points,
        frame.camera,
        height,
        width
    )

    z_buffer = projection["z_buffer"]

    has_3d = np.isfinite(z_buffer)

    # --------------------------------------------------------
    # Vérification des points projetés dans le masque
    # --------------------------------------------------------

    u = projection["x"]
    v = projection["y"]

    projected_in_foreground = foreground[v, u]

    projected_in_valid_depth = valid_depth[v, u]

    projected_fg_count = int(
        projected_in_foreground.sum()
    )

    projected_depth_count = int(
        projected_in_valid_depth.sum()
    )

    projected_fg_percent = (
        projected_fg_count / len(u) * 100
        if len(u) > 0 else np.nan
    )

    projected_depth_percent = (
        projected_depth_count / len(u) * 100
        if len(u) > 0 else np.nan
    )

    # --------------------------------------------------------
    # Comparaison des profondeurs
    # --------------------------------------------------------

    comparable = has_3d & object_valid

    metrics = calculate_metrics(
        depth,
        z_buffer,
        comparable
    )

    object_coverage = (
        comparable.sum() / object_valid.sum() * 100
        if object_valid.sum() > 0
        else np.nan
    )

    # --------------------------------------------------------
    # Bilan global
    # --------------------------------------------------------

    row = {
        "frame": frame_number,
        "valid_foreground_pixels": int(object_valid.sum()),
        "projected_points": projection["projected_points"],
        "projected_points_in_foreground": projected_fg_count,
        "projected_points_in_valid_depth": projected_depth_count,
        "projected_fg_percent": projected_fg_percent,
        "projected_depth_percent": projected_depth_percent,
        "object_coverage_percent": object_coverage,
        **metrics,
    }

    global_rows.append(row)

    print("\nRésultats :")
    for key, value in row.items():
        print(f"{key}: {value}")

    # --------------------------------------------------------
    # Analyse par région
    # --------------------------------------------------------

    regional_rows.extend(
        regional_analysis(
            depth,
            z_buffer,
            comparable,
            foreground,
            frame_number
        )
    )

    # --------------------------------------------------------
    # Visualisations
    # --------------------------------------------------------

    depth_display = np.where(
        valid_depth,
        depth,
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

    difference[comparable] = (
        depth[comparable] - z_buffer[comparable]
    )

    overlay = rgb.copy()

    # Points projetés dans le masque : vert.
    # Points projetés hors du masque : rouge.
    point_colors = np.where(
        projected_in_foreground,
        1,
        0
    )

    fig, axes = plt.subplots(
        2, 3,
        figsize=(17, 10)
    )

    fig.suptitle(
        f"MOTOR - Geometry Audit - Frame {frame_number}\n"
        f"MAE={metrics['mae']:.4f} | "
        f"Coverage={object_coverage:.2f}% | "
        f"Projected points in FG={projected_fg_percent:.2f}%",
        fontsize=13
    )

    axes[0, 0].imshow(rgb)
    axes[0, 0].set_title("1. RGB Original")
    axes[0, 0].axis("off")

    axes[0, 1].imshow(
        foreground,
        cmap="gray"
    )
    axes[0, 1].set_title("2. Foreground Mask")
    axes[0, 1].axis("off")

    axes[0, 2].imshow(
        overlay
    )

    axes[0, 2].scatter(
        u,
        v,
        c=point_colors,
        cmap="RdYlGn",
        s=1,
        alpha=0.7
    )

    axes[0, 2].set_title(
        "3. Projected Points / Foreground"
    )
    axes[0, 2].axis("off")

    axes[1, 0].imshow(
        depth_display,
        cmap="viridis",
        vmin=DEPTH_VMIN,
        vmax=DEPTH_VMAX
    )
    axes[1, 0].set_title("4. uCO3D Depth Map")
    axes[1, 0].axis("off")

    axes[1, 1].imshow(
        z_display,
        cmap="viridis",
        vmin=ZBUFFER_VMIN,
        vmax=ZBUFFER_VMAX
    )
    axes[1, 1].set_title("5. Projected Z-buffer")
    axes[1, 1].axis("off")

    axes[1, 2].imshow(
        difference,
        cmap="coolwarm",
        vmin=-DIFF_LIMIT,
        vmax=DIFF_LIMIT
    )
    axes[1, 2].set_title(
        "6. Object Depth Difference"
    )
    axes[1, 2].axis("off")

    plt.tight_layout()

    output_path = OUTPUT_DIR / (
        f"geometry_audit_frame_{frame_number:03d}.png"
    )

    plt.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Image sauvegardée :", output_path)


# ============================================================
# 8. EXPORT DES RESULTATS
# ============================================================

global_df = pd.DataFrame(global_rows)

regional_df = pd.DataFrame(regional_rows)

global_csv = OUTPUT_DIR / "geometry_audit_global.csv"
regional_csv = OUTPUT_DIR / "geometry_audit_regions.csv"

global_df.to_csv(global_csv, index=False)
regional_df.to_csv(regional_csv, index=False)

print("\n" + "=" * 65)
print("AUDIT GEOMETRIQUE TERMINE")
print("=" * 65)

print("\nRésultats globaux :")
print(global_df.to_string(index=False))

print("\nCSV global :", global_csv)
print("CSV régional :", regional_csv)
print("Dossier images :", OUTPUT_DIR)

print("\nTerminé.")
