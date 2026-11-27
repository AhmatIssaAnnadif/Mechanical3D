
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

OUTPUT_DIR = Path("outputs/depth_visualizations_v2")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FOREGROUND_THRESHOLD = 0.5


# ============================================================
# 2. UTILITAIRES
# ============================================================

def to_numpy(value):
    if torch.is_tensor(value):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def prepare_rgb(image):
    image = to_numpy(image)
    image = np.squeeze(image)

    if image.ndim != 3:
        raise ValueError(f"RGB inattendu : {image.shape}")

    if image.shape[0] == 3:
        image = np.transpose(image, (1, 2, 0))

    elif image.shape[-1] != 3:
        raise ValueError(f"Canaux RGB inconnus : {image.shape}")

    image = image.astype(np.float32)

    if np.nanmax(image) > 1.0:
        image /= 255.0

    return np.clip(image, 0.0, 1.0)


def prepare_map(value):
    result = to_numpy(value).astype(np.float32)
    return np.squeeze(result)


def find_foreground_probability(frame):
    """
    Recherche le champ de probabilité foreground
    dans les données retournées par le loader uCO3D.

    Ne confond pas le depth_mask avec le foreground mask.
    """

    candidates = [
        "fg_probability",
        "foreground_probability",
        "foreground_mask",
        "fg_mask",
    ]

    for name in candidates:

        if hasattr(frame, name):

            value = getattr(frame, name)

            if value is not None:

                probability = prepare_map(value)

                if probability.ndim == 2:
                    print(
                        f"Foreground trouvé dans : frame.{name}"
                    )
                    return probability, name

    available = [
        name for name in dir(frame)
        if not name.startswith("_")
    ]

    raise AttributeError(
        "\nImpossible de trouver le foreground mask.\n"
        "Champs disponibles dans frame :\n"
        + "\n".join(available)
    )


def robust_limits(arrays, masks, percentiles=(2, 98)):
    """
    Limites communes pour plusieurs images.
    """

    values = []

    for array, mask in zip(arrays, masks):

        selected = array[mask]

        if selected.size:
            values.append(selected)

    if not values:
        return 0.0, 1.0

    values = np.concatenate(values)

    low, high = np.percentile(values, percentiles)

    if high <= low:
        high = low + 1e-6

    return float(low), float(high)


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

print("\nChargement du nuage de points segmenté...")

reference_frame = dataset[(SEQUENCE_NAME, 0)]

points = reference_frame.sequence_segmented_point_cloud.xyz.detach()

valid_points = torch.isfinite(points).all(dim=1)

points = points[valid_points]

print("Points 3D valides :", len(points))


# ============================================================
# 5. CHARGEMENT DES FRAMES ET PROJECTION
# ============================================================

results = []

for frame_number in SELECTED_FRAMES:

    print("\n" + "=" * 65)
    print(f"TRAITEMENT FRAME {frame_number}")
    print("=" * 65)

    frame = dataset[(SEQUENCE_NAME, frame_number)]

    # --------------------------------------------------------
    # RGB, Depth Map, Depth Mask
    # --------------------------------------------------------

    rgb = prepare_rgb(frame.image_rgb)

    depth_map = prepare_map(frame.depth_map[0])

    depth_mask = prepare_map(frame.depth_mask[0])

    height, width = depth_map.shape

    if rgb.shape[:2] != (height, width):
        raise ValueError(
            f"RGB {rgb.shape[:2]} != Depth {(height, width)}"
        )

    # --------------------------------------------------------
    # Foreground probability
    # --------------------------------------------------------

    fg_probability, fg_field_name = (
        find_foreground_probability(frame)
    )

    if fg_probability.shape != (height, width):
        raise ValueError(
            f"Foreground {fg_probability.shape} != "
            f"Depth {(height, width)}"
        )

    # Protection si les probabilités sont encodées en 0..255
    if np.nanmax(fg_probability) > 1.0:
        fg_probability = fg_probability / 255.0

    foreground_mask = (
        np.isfinite(fg_probability)
        & (fg_probability > FOREGROUND_THRESHOLD)
    )

    # --------------------------------------------------------
    # Validité de la Depth Map
    # --------------------------------------------------------

    valid_depth = (
        np.isfinite(depth_map)
        & (depth_map > 0)
        & (depth_mask > 0.5)
    )

    valid_object_depth = valid_depth & foreground_mask

    valid_background_depth = valid_depth & ~foreground_mask

    # --------------------------------------------------------
    # Projection caméra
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
    # Comparaisons objet / arrière-plan
    # --------------------------------------------------------

    comparable_all = has_3d & valid_depth

    comparable_object = (
        has_3d & valid_object_depth
    )

    comparable_background = (
        has_3d & valid_background_depth
    )

    # --------------------------------------------------------
    # Métriques
    # --------------------------------------------------------

    def calculate_metrics(comparable, valid_region):

        valid_count = int(valid_region.sum())
        comparable_count = int(comparable.sum())

        coverage = (
            comparable_count / valid_count
            if valid_count > 0
            else np.nan
        )

        if comparable_count > 0:

            errors = (
                depth_map[comparable]
                - z_buffer[comparable]
            )

            mae = float(np.mean(np.abs(errors)))

            rmse = float(
                np.sqrt(np.mean(errors ** 2))
            )

            median_ae = float(
                np.median(np.abs(errors))
            )

        else:
            mae = np.nan
            rmse = np.nan
            median_ae = np.nan

        return {
            "valid_pixels": valid_count,
            "comparable_pixels": comparable_count,
            "coverage_percent": coverage * 100,
            "mae": mae,
            "rmse": rmse,
            "median_ae": median_ae,
        }

    object_metrics = calculate_metrics(
        comparable_object,
        valid_object_depth
    )

    background_metrics = calculate_metrics(
        comparable_background,
        valid_background_depth
    )

    all_metrics = calculate_metrics(
        comparable_all,
        valid_depth
    )

    # --------------------------------------------------------
    # Préparation des cartes
    # --------------------------------------------------------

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

    difference_object = np.full(
        (height, width),
        np.nan,
        dtype=np.float32
    )

    difference_background = np.full(
        (height, width),
        np.nan,
        dtype=np.float32
    )

    difference_object[comparable_object] = (
        depth_map[comparable_object]
        - z_buffer[comparable_object]
    )

    difference_background[comparable_background] = (
        depth_map[comparable_background]
        - z_buffer[comparable_background]
    )

    results.append({
        "frame": frame_number,
        "foreground_field": fg_field_name,

        "object_valid_pixels": object_metrics["valid_pixels"],
        "object_comparable_pixels": object_metrics["comparable_pixels"],
        "object_coverage_percent": object_metrics["coverage_percent"],
        "object_mae": object_metrics["mae"],
        "object_rmse": object_metrics["rmse"],
        "object_median_ae": object_metrics["median_ae"],

        "background_valid_pixels": background_metrics["valid_pixels"],
        "background_comparable_pixels": background_metrics["comparable_pixels"],
        "background_coverage_percent": background_metrics["coverage_percent"],
        "background_mae": background_metrics["mae"],
        "background_rmse": background_metrics["rmse"],

        "all_valid_pixels": all_metrics["valid_pixels"],
        "all_comparable_pixels": all_metrics["comparable_pixels"],
        "all_coverage_percent": all_metrics["coverage_percent"],
        "all_mae": all_metrics["mae"],
        "all_rmse": all_metrics["rmse"],

        "_rgb": rgb,
        "_depth": depth_display,
        "_depth_mask": depth_mask,
        "_foreground_probability": fg_probability,
        "_foreground_mask": foreground_mask,
        "_zbuffer": z_display,
        "_comparable_object": comparable_object,
        "_difference_object": difference_object,
        "_difference_background": difference_background,
    })

    print("Foreground field :", fg_field_name)
    print("Object valid pixels :", object_metrics["valid_pixels"])
    print("Object comparable :", object_metrics["comparable_pixels"])
    print("Object coverage : %.2f%%" % object_metrics["coverage_percent"])
    print("Object MAE :", object_metrics["mae"])

    print("Background valid pixels :", background_metrics["valid_pixels"])
    print("Background comparable :", background_metrics["comparable_pixels"])
    print("Background coverage : %.2f%%" % background_metrics["coverage_percent"])
    print("Background MAE :", background_metrics["mae"])


# ============================================================
# 6. ECHELLES COMMUNES POUR LES DEUX FRAMES
# ============================================================

depth_arrays = [r["_depth"] for r in results]

depth_masks = [
    np.isfinite(r["_depth"])
    for r in results
]

z_arrays = [r["_zbuffer"] for r in results]

z_masks = [
    np.isfinite(r["_zbuffer"])
    for r in results
]

depth_limits = robust_limits(
    depth_arrays,
    depth_masks
)

z_limits = robust_limits(
    z_arrays,
    z_masks
)

all_differences = []

for r in results:

    for key in [
        "_difference_object",
        "_difference_background"
    ]:

        values = r[key]
        values = values[np.isfinite(values)]

        if values.size:
            all_differences.append(values)

if all_differences:

    all_differences = np.concatenate(all_differences)

    difference_limit = float(
        np.percentile(np.abs(all_differences), 98)
    )

    if difference_limit <= 0:
        difference_limit = 1e-6

else:
    difference_limit = 1.0


print("\nEchelles communes :")
print("Depth :", depth_limits)
print("Z-buffer :", z_limits)
print("Difference :", difference_limit)


# ============================================================
# 7. VISUALISATION COMPARATIVE
# ============================================================

for r in results:

    frame_number = r["frame"]

    fig, axes = plt.subplots(
        2,
        4,
        figsize=(21, 11)
    )

    fig.suptitle(
        f"MOTOR - Frame {frame_number}\n"
        f"Object MAE: {r['object_mae']:.4f} | "
        f"Object Coverage: {r['object_coverage_percent']:.2f}% | "
        f"Background MAE: {r['background_mae']:.4f}",
        fontsize=15
    )

    # 1 RGB
    axes[0, 0].imshow(r["_rgb"])
    axes[0, 0].set_title("1. RGB Original")
    axes[0, 0].axis("off")

    # 2 Foreground probability
    im = axes[0, 1].imshow(
        r["_foreground_probability"],
        vmin=0,
        vmax=1,
        cmap="gray"
    )
    axes[0, 1].set_title("2. Foreground Probability")
    axes[0, 1].axis("off")
    fig.colorbar(im, ax=axes[0, 1], fraction=0.046)

    # 3 Foreground mask
    axes[0, 2].imshow(
        r["_foreground_mask"],
        cmap="gray",
        vmin=0,
        vmax=1
    )
    axes[0, 2].set_title("3. Binary Foreground Mask")
    axes[0, 2].axis("off")

    # 4 Depth mask
    axes[0, 3].imshow(
        r["_depth_mask"],
        cmap="gray",
        vmin=0,
        vmax=1
    )
    axes[0, 3].set_title("4. Depth Mask")
    axes[0, 3].axis("off")

    # 5 Depth Map
    im = axes[1, 0].imshow(
        r["_depth"],
        vmin=depth_limits[0],
        vmax=depth_limits[1],
        cmap="viridis"
    )
    axes[1, 0].set_title("5. uCO3D Depth Map")
    axes[1, 0].axis("off")
    fig.colorbar(im, ax=axes[1, 0], fraction=0.046)

    # 6 Z-buffer
    im = axes[1, 1].imshow(
        r["_zbuffer"],
        vmin=z_limits[0],
        vmax=z_limits[1],
        cmap="viridis"
    )
    axes[1, 1].set_title("6. Projected 3D Z-buffer")
    axes[1, 1].axis("off")
    fig.colorbar(im, ax=axes[1, 1], fraction=0.046)

    # 7 Object difference
    im = axes[1, 2].imshow(
        r["_difference_object"],
        vmin=-difference_limit,
        vmax=difference_limit,
        cmap="coolwarm"
    )
    axes[1, 2].set_title(
        "7. Object: Depth Map - Z-buffer"
    )
    axes[1, 2].axis("off")
    fig.colorbar(im, ax=axes[1, 2], fraction=0.046)

    # 8 Background difference
    im = axes[1, 3].imshow(
        r["_difference_background"],
        vmin=-difference_limit,
        vmax=difference_limit,
        cmap="coolwarm"
    )
    axes[1, 3].set_title(
        "8. Background: Depth Map - Z-buffer"
    )
    axes[1, 3].axis("off")
    fig.colorbar(im, ax=axes[1, 3], fraction=0.046)

    plt.tight_layout()

    output_path = OUTPUT_DIR / (
        f"motor_frame_{frame_number:03d}_v2.png"
    )

    plt.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("\nImage sauvegardée :", output_path)


# ============================================================
# 8. EXPORT CSV
# ============================================================

summary_rows = []

for r in results:

    summary_rows.append({
        key: value
        for key, value in r.items()
        if not key.startswith("_")
    })

df = pd.DataFrame(summary_rows)

csv_path = OUTPUT_DIR / "selected_frames_v2_metrics.csv"

df.to_csv(csv_path, index=False)

print("\n" + "=" * 65)
print("EXPERIENCE V2 TERMINEE")
print("=" * 65)

print(df.to_string(index=False))

print("\nCSV :", csv_path)
print("Dossier :", OUTPUT_DIR)
