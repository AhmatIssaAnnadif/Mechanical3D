import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupShuffleSplit
from uco3d import UCO3DDataset, UCO3DFrameDataBuilder


# Configuration
root = os.environ["UCO3D_DATASET_ROOT"]
subset_file = os.path.join(root, "set_lists", "set_lists_all-categories.sqlite")
sequence_name = "20-38390-68010"
frames_to_test = [0, 20, 50, 100, 150, 199]
tile_size = 100
test_size = 0.30
random_state = 42
output_dir = Path("outputs/depth_diagnostics_zbuffer")
output_dir.mkdir(parents=True, exist_ok=True)


def to_numpy(value):
    if torch.is_tensor(value):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def prepare_rgb(image):
    rgb = to_numpy(image)
    if rgb.ndim == 4:
        rgb = rgb[0]
    if rgb.ndim == 3 and rgb.shape[0] in (1, 3, 4):
        rgb = np.transpose(rgb, (1, 2, 0))
    if rgb.ndim == 3 and rgb.shape[-1] == 1:
        rgb = rgb[..., 0]
    rgb = np.nan_to_num(rgb)
    if rgb.max() > 1.0:
        rgb = rgb / 255.0
    return np.clip(rgb, 0.0, 1.0)


def metrics(reference, estimate):
    error = estimate - reference
    absolute = np.abs(error)
    return {
        "mae": float(np.mean(absolute)),
        "rmse": float(np.sqrt(np.mean(error ** 2))),
        "median_ae": float(np.median(absolute)),
        "bias": float(np.mean(error)),
    }


print("\\nChargement du dataset uCO3D...")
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
    pick_sequences=(sequence_name,),
)

print("\\nChargement du nuage de points 3D...")
reference_frame = dataset[(sequence_name, frames_to_test[0])]
points = reference_frame.sequence_segmented_point_cloud.xyz.detach()
points = points[torch.isfinite(points).all(dim=1)]
print("Nombre de points 3D :", len(points))

summary_rows = []

for frame_number in frames_to_test:
    print("\\n" + "=" * 65)
    print(f"FRAME {frame_number}")
    print("=" * 65)

    frame = dataset[(sequence_name, frame_number)]
    rgb = prepare_rgb(frame.image_rgb)
    depth_map = to_numpy(frame.depth_map[0]).astype(np.float32)
    depth_mask = to_numpy(frame.depth_mask[0])
    height, width = depth_map.shape
    camera = frame.camera

    # Project the point cloud and obtain camera-space Z.
    with torch.no_grad():
        points_batch = points.unsqueeze(0)
        projected = camera.transform_points_screen(points_batch)[0]
        points_camera = camera.transform_points_to_camera_coords(points_batch)[0]

    projected = to_numpy(projected)
    points_camera = to_numpy(points_camera)
    x, y = projected[:, 0], projected[:, 1]
    z = points_camera[:, 2]

    valid_projection = (
        np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
        & (z > 0) & (x >= 0) & (x < width) & (y >= 0) & (y < height)
    )
    projected_indices = np.where(valid_projection)[0]
    u = np.rint(x[projected_indices]).astype(np.int32)
    v = np.rint(y[projected_indices]).astype(np.int32)

    inside = (u >= 0) & (u < width) & (v >= 0) & (v < height)
    projected_indices = projected_indices[inside]
    u, v = u[inside], v[inside]
    z_projected = z[projected_indices].astype(np.float32)

    # One nearest camera-space depth per image pixel.
    z_buffer = np.full((height, width), np.inf, dtype=np.float32)
    flat_indices = v * width + u
    np.minimum.at(z_buffer.ravel(), flat_indices, z_projected)

    has_3d = np.isfinite(z_buffer)
    projected_depth_image = z_buffer.copy()
    projected_depth_image[~has_3d] = np.nan

    valid_depth_map = (
        np.isfinite(depth_map) & (depth_map > 0) & (depth_mask > 0.5)
    )
    comparable = has_3d & valid_depth_map
    rows, cols = np.where(comparable)

    if len(rows) < 100:
        print("Pas assez de pixels comparables : frame ignorée.")
        continue

    z_reference = z_buffer[rows, cols]
    depth_estimate = depth_map[rows, cols]
    absolute_error = np.abs(z_reference - depth_estimate)

    error_image = np.full((height, width), np.nan, dtype=np.float32)
    error_image[rows, cols] = absolute_error

    print("Points projetés :", len(projected_indices))
    print("Pixels avec profondeur 3D :", int(has_3d.sum()))
    print("Pixels comparables :", len(rows))

    # Split whole image tiles to prevent neighbouring pixels crossing sets.
    n_tiles_x = int(np.ceil(width / tile_size))
    groups = (rows // tile_size) * n_tiles_x + (cols // tile_size)
    splitter = GroupShuffleSplit(
        n_splits=1, test_size=test_size, random_state=random_state
    )
    train_idx, test_idx = next(
        splitter.split(np.column_stack((cols, rows)), depth_estimate, groups=groups)
    )
    train_groups = np.unique(groups[train_idx])
    test_groups = np.unique(groups[test_idx])
    common_groups = np.intersect1d(train_groups, test_groups)
    if len(common_groups):
        raise RuntimeError("Cellules spatiales communes entre train et test.")

    # Raw comparison on held-out spatial tiles.
    raw = metrics(z_reference[test_idx], depth_estimate[test_idx])

    # Fit an affine calibration on TRAIN only; evaluate on TEST.
    model = LinearRegression()
    model.fit(z_reference[train_idx].reshape(-1, 1), depth_estimate[train_idx])
    calibrated_test = model.predict(z_reference[test_idx].reshape(-1, 1))
    calibrated = metrics(depth_estimate[test_idx], calibrated_test)
    if len(test_idx) > 1:
        residual = depth_estimate[test_idx] - calibrated_test
        ss_res = np.sum(residual ** 2)
        ss_tot = np.sum((depth_estimate[test_idx] - np.mean(depth_estimate[test_idx])) ** 2)
        calibrated_r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    else:
        calibrated_r2 = float("nan")

    print("\\nValidation spatiale :")
    print("Cellules occupées :", len(np.unique(groups)))
    print("Cellules train :", len(train_groups))
    print("Cellules test :", len(test_groups))
    print("Cellules communes :", len(common_groups))
    print("\\nComparaison brute sur TEST :")
    print(f"MAE={raw['mae']:.4f} | RMSE={raw['rmse']:.4f} | MedAE={raw['median_ae']:.4f} | Bias={raw['bias']:.4f}")
    print("\\nCalibration affine (fit TRAIN seulement) :")
    print(f"Pente={model.coef_[0]:.6f} | Intercept={model.intercept_:.6f}")
    print(f"MAE calibrée TEST={calibrated['mae']:.4f} | RMSE={calibrated['rmse']:.4f} | R2={calibrated_r2:.4f}")

    summary_rows.append({
        "frame": frame_number,
        "comparable_pixels": len(rows),
        "slope": float(model.coef_[0]),
        "intercept": float(model.intercept_),
        "raw_test_mae": raw["mae"],
        "raw_test_rmse": raw["rmse"],
        "calibrated_test_mae": calibrated["mae"],
        "calibrated_test_rmse": calibrated["rmse"],
        "calibrated_test_r2": calibrated_r2,
    })

    # Six-panel diagnostic.
    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    fig.suptitle(f"uCO3D Z-buffer Depth Diagnostics - Frame {frame_number}", fontsize=16)

    axes[0, 0].imshow(rgb)
    axes[0, 0].set_title("1. RGB Image")

    im1 = axes[0, 1].imshow(depth_map, cmap="viridis")
    axes[0, 1].set_title("2. uCO3D Depth Map")
    fig.colorbar(im1, ax=axes[0, 1], fraction=0.046)

    axes[0, 2].imshow(depth_mask, cmap="gray", vmin=0, vmax=1)
    axes[0, 2].set_title("3. Depth Validity Mask")

    im2 = axes[1, 0].imshow(projected_depth_image, cmap="viridis")
    axes[1, 0].set_title("4. Z-buffer: Nearest 3D Depth per Pixel")
    fig.colorbar(im2, ax=axes[1, 0], fraction=0.046)

    im3 = axes[1, 1].imshow(error_image, cmap="inferno")
    axes[1, 1].set_title("5. Absolute Difference on Comparable Pixels")
    fig.colorbar(im3, ax=axes[1, 1], fraction=0.046)

    axes[1, 2].imshow(rgb)
    axes[1, 2].scatter(cols[train_idx], rows[train_idx], s=1, alpha=0.5, label="Train tiles")
    axes[1, 2].scatter(cols[test_idx], rows[test_idx], s=1, alpha=0.5, label="Test tiles")
    axes[1, 2].set_title("6. Spatial Train / Test Split")
    axes[1, 2].legend(markerscale=5)

    for axis in axes.ravel():
        axis.axis("off")

    plt.tight_layout()
    output_file = output_dir / f"frame_{frame_number:03d}.png"
    plt.savefig(output_file, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("\\nImage sauvegardée :", output_file)

if summary_rows:
    summary_path = output_dir / "zbuffer_depth_comparison_summary.csv"
    pd.DataFrame(summary_rows).to_csv(summary_path, index=False)
    print("\\nRésumé CSV sauvegardé :", summary_path)

print("\\n" + "=" * 65)
print("DIAGNOSTIC Z-BUFFER TERMINE")
print("=" * 65)
print("Résultats disponibles dans :", output_dir)
