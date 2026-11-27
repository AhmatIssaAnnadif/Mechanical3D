
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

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

SELECTED_FRAMES = [39, 47]

OUTPUT_DIR = Path("outputs/depth_visualizations_selected")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. UTILITAIRES
# ============================================================

def to_numpy(value):
    if torch.is_tensor(value):
        return value.detach().cpu().numpy()

    return np.asarray(value)


def prepare_rgb(image):
    """
    Convertit l'image RGB en format H x W x 3.
    """

    image = to_numpy(image)

    image = np.squeeze(image)

    if image.ndim != 3:
        raise ValueError(
            f"Format RGB inattendu : {image.shape}"
        )

    if image.shape[0] == 3:
        image = np.transpose(image, (1, 2, 0))

    elif image.shape[-1] != 3:
        raise ValueError(
            f"Impossible d'identifier les canaux RGB : {image.shape}"
        )

    image = image.astype(np.float32)

    if np.nanmax(image) > 1.0:
        image = image / 255.0

    return np.clip(image, 0.0, 1.0)


def prepare_depth(value):
    """
    Convertit une Depth Map en tableau H x W.
    """

    result = to_numpy(value).astype(np.float32)

    return np.squeeze(result)


def get_display_limits(array, valid_mask):
    """
    Calcule des limites robustes pour l'affichage.
    """

    values = array[valid_mask]

    if len(values) == 0:
        return 0.0, 1.0

    vmin, vmax = np.percentile(values, [2, 98])

    if vmin == vmax:
        vmax = vmin + 1e-6

    return float(vmin), float(vmax)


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
    pick_sequences=(SEQUENCE_NAME,),
)

print("Dataset chargé.")
print("Nombre de frames :", len(dataset))


# ============================================================
# 4. CHARGEMENT DU NUAGE 3D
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
# 5. TRAITEMENT DES FRAMES
# ============================================================

all_results = []

for frame_number in SELECTED_FRAMES:

    print("\n" + "=" * 60)
    print(f"VISUALISATION FRAME {frame_number}")
    print("=" * 60)

    frame = dataset[(SEQUENCE_NAME, frame_number)]

    # --------------------------------------------------------
    # 5.1 Données de l'image
    # --------------------------------------------------------

    rgb = prepare_rgb(frame.image_rgb)

    depth_map = prepare_depth(frame.depth_map[0])

    depth_mask = prepare_depth(frame.depth_mask[0])

    height, width = depth_map.shape

    if rgb.shape[:2] != (height, width):
        raise ValueError(
            f"Dimensions RGB {rgb.shape[:2]} "
            f"différentes de Depth Map {(height, width)}"
        )

    # --------------------------------------------------------
    # 5.2 Projection du nuage 3D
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

    projected_indices = np.where(valid_projection)[0]

    # --------------------------------------------------------
    # 5.3 Coordonnées pixels
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # 5.4 Construction du Z-buffer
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
    # 5.5 Pixels comparables
    # --------------------------------------------------------

    valid_depth_map = (
        np.isfinite(depth_map)
        & (depth_map > 0)
        & (depth_mask > 0.5)
    )

    comparable = has_3d & valid_depth_map

    comparable_pixels = int(comparable.sum())

    valid_depth_pixels = int(valid_depth_map.sum())

    projected_depth_pixels = int(has_3d.sum())

    coverage = (
        comparable_pixels / valid_depth_pixels
        if valid_depth_pixels > 0
        else float("nan")
    )

    if comparable_pixels == 0:
        print("Aucun pixel comparable.")
        continue

    # --------------------------------------------------------
    # 5.6 Différence de profondeur
    # --------------------------------------------------------

    z_reference = z_buffer[comparable]

    depth_estimate = depth_map[comparable]

    absolute_errors = np.abs(
        depth_estimate - z_reference
    )

    raw_mae = float(np.mean(absolute_errors))

    raw_rmse = float(
        np.sqrt(np.mean(absolute_errors ** 2))
    )

    difference_map = np.full(
        (height, width),
        np.nan,
        dtype=np.float32
    )

    difference_map[comparable] = (
        depth_map[comparable] - z_buffer[comparable]
    )

    # --------------------------------------------------------
    # 5.7 Préparation des cartes pour affichage
    # --------------------------------------------------------

    depth_display = np.where(
        valid_depth_map,
        depth_map,
        np.nan
    )

    zbuffer_display = np.where(
        has_3d,
        z_buffer,
        np.nan
    )

    depth_vmin, depth_vmax = get_display_limits(
        depth_map,
        valid_depth_map
    )

    z_vmin, z_vmax = get_display_limits(
        z_buffer,
        has_3d
    )

    diff_limit = np.nanpercentile(
        np.abs(difference_map[comparable]),
        98
    )

    if not np.isfinite(diff_limit) or diff_limit == 0:
        diff_limit = 1e-6

    # --------------------------------------------------------
    # 5.8 Visualisation comparative
    # --------------------------------------------------------

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(18, 11)
    )

    fig.suptitle(
        f"MOTOR - Frame {frame_number} | "
        f"MAE = {raw_mae:.4f} | "
        f"Coverage = {coverage * 100:.2f}%",
        fontsize=16
    )

    # RGB
    axes[0, 0].imshow(rgb)

    axes[0, 0].set_title("1. RGB Original")

    axes[0, 0].axis("off")

    # Depth Map
    im1 = axes[0, 1].imshow(
        depth_display,
        vmin=depth_vmin,
        vmax=depth_vmax
    )

    axes[0, 1].set_title("2. uCO3D Depth Map")

    axes[0, 1].axis("off")

    fig.colorbar(
        im1,
        ax=axes[0, 1],
        fraction=0.046,
        pad=0.04
    )

    # Depth Mask
    axes[0, 2].imshow(
        depth_mask,
        vmin=0,
        vmax=1
    )

    axes[0, 2].set_title("3. Depth Mask")

    axes[0, 2].axis("off")

    # Z-buffer
    im2 = axes[1, 0].imshow(
        zbuffer_display,
        vmin=z_vmin,
        vmax=z_vmax
    )

    axes[1, 0].set_title(
        "4. Projected 3D Point Cloud - Z-buffer"
    )

    axes[1, 0].axis("off")

    fig.colorbar(
        im2,
        ax=axes[1, 0],
        fraction=0.046,
        pad=0.04
    )

    # Pixels comparables
    axes[1, 1].imshow(
        comparable,
        vmin=0,
        vmax=1
    )

    axes[1, 1].set_title(
        f"5. Comparable Pixels ({comparable_pixels})"
    )

    axes[1, 1].axis("off")

    # Difference map
    im3 = axes[1, 2].imshow(
        difference_map,
        vmin=-diff_limit,
        vmax=diff_limit,
        cmap="coolwarm"
    )

    axes[1, 2].set_title(
        "6. Depth Map - Z-buffer"
    )

    axes[1, 2].axis("off")

    fig.colorbar(
        im3,
        ax=axes[1, 2],
        fraction=0.046,
        pad=0.04
    )

    plt.tight_layout()

    output_path = OUTPUT_DIR / (
        f"motor_frame_{frame_number:03d}_comparison.png"
    )

    plt.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)

    # --------------------------------------------------------
    # 5.9 Résultats
    # --------------------------------------------------------

    result = {
        "frame": frame_number,
        "valid_depth_pixels": valid_depth_pixels,
        "projected_depth_pixels": projected_depth_pixels,
        "comparable_pixels": comparable_pixels,
        "coverage_percent": coverage * 100,
        "raw_mae_all_comparable": raw_mae,
        "raw_rmse_all_comparable": raw_rmse,
        "visualization": str(output_path),
    }

    all_results.append(result)

    print("Pixels Depth Map valides :", valid_depth_pixels)
    print("Pixels projetés :", projected_depth_pixels)
    print("Pixels comparables :", comparable_pixels)

    print(f"Coverage : {coverage * 100:.2f}%")
    print(f"MAE brute sur tous les pixels comparables : {raw_mae:.4f}")
    print(f"RMSE brute : {raw_rmse:.4f}")

    print("Image sauvegardée :", output_path)


# ============================================================
# 6. SAUVEGARDE DU RÉSUMÉ
# ============================================================

if all_results:

    df = pd.DataFrame(all_results)

    csv_path = OUTPUT_DIR / "selected_frames_summary.csv"

    df.to_csv(csv_path, index=False)

    print("\n" + "=" * 60)
    print("VISUALISATIONS TERMINEES")
    print("=" * 60)

    print(df.to_string(index=False))

    print("\nDossier :", OUTPUT_DIR)

else:

    print("\nAucune visualisation n'a été générée.")
