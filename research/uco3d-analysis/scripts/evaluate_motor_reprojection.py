
import os
import torch
import numpy as np

from uco3d import UCO3DDataset, UCO3DFrameDataBuilder

root = os.environ["UCO3D_DATASET_ROOT"]

subset_file = os.path.join(
    root, "set_lists", "set_lists_all-categories.sqlite"
)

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

motor = "20-38390-68010"

dataset = UCO3DDataset(
    subset_lists_file=subset_file,
    subsets=["train"],
    frame_data_builder=builder,
    pick_sequences=(motor,),
)

frame = dataset[(motor, 0)]

# 1. Recuperer les donnees
points = frame.sequence_segmented_point_cloud.xyz.detach()

camera = frame.camera

foreground = (
    frame.fg_probability[0]
    .detach()
    .cpu()
    .numpy()
)

height, width = foreground.shape

# 2. Selectionner 5000 points
valid = torch.isfinite(points).all(dim=1)
points = points[valid]

torch.manual_seed(42)

if len(points) > 5000:
    indices = torch.randperm(len(points))[:5000]
    points = points[indices]

# 3. Projection officielle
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

# 4. Filtrage
x = projected[:, 0]
y = projected[:, 1]

inside = (
    (x >= 0) & (x < width) &
    (y >= 0) & (y < height)
)

in_front = points_camera[:, 2] > 0

valid_projection = inside & in_front

x_valid = x[valid_projection].astype(int)
y_valid = y[valid_projection].astype(int)

# 5. Evaluation du foreground
foreground_values = foreground[y_valid, x_valid]

foreground_hits = foreground_values > 0.5

total = len(points)
projected_count = len(x_valid)
foreground_count = int(foreground_hits.sum())

print("\n=== REPROJECTION EVALUATION ===")

print("Total 3D points:", total)
print("Valid projections:", projected_count)

if projected_count > 0:

    print(
        "Inside foreground:",
        foreground_count
    )

    print(
        "Foreground ratio among projections:",
        f"{100 * foreground_count / projected_count:.2f}%"
    )

    print(
        "Foreground probability mean:",
        f"{foreground_values.mean():.4f}"
    )

    print(
        "Foreground probability median:",
        f"{np.median(foreground_values):.4f}"
    )

else:
    print("No valid projections!")
