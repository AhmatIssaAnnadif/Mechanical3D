
import os
import torch
import numpy as np

from uco3d import UCO3DDataset, UCO3DFrameDataBuilder

root = os.environ["UCO3D_DATASET_ROOT"]

subset_file = os.path.join(
    root, "set_lists", "set_lists_all-categories.sqlite"
)

motor = "20-38390-68010"
frames = [0, 20, 50, 100, 150, 199]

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

# Utiliser le meme nuage 3D pour toutes les vues
first_frame = dataset[(motor, 0)]

points = (
    first_frame.sequence_segmented_point_cloud.xyz
    .detach()
    .cpu()
)

valid = torch.isfinite(points).all(dim=1)
points = points[valid]

torch.manual_seed(42)

max_points = 5000

if len(points) > max_points:
    indices = torch.randperm(len(points))[:max_points]
    points = points[indices]

print("\n========== MULTI-VIEW REPROJECTION ==========")
print("Sequence:", motor)
print("Sampled points:", len(points))

results = []

for frame_number in frames:

    frame = dataset[(motor, frame_number)]

    camera = frame.camera

    foreground = (
        frame.fg_probability[0]
        .detach()
        .cpu()
        .numpy()
    )

    height, width = foreground.shape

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

    inside = (
        (x >= 0) & (x < width) &
        (y >= 0) & (y < height)
    )

    in_front = points_camera[:, 2] > 0

    valid_projection = inside & in_front

    x_valid = x[valid_projection].astype(int)
    y_valid = y[valid_projection].astype(int)

    foreground_values = foreground[y_valid, x_valid]

    foreground_hits = foreground_values > 0.5

    projected_count = len(x_valid)

    if projected_count > 0:

        ratio = 100 * foreground_hits.sum() / projected_count
        mean_probability = foreground_values.mean()

    else:
        ratio = 0.0
        mean_probability = 0.0

    results.append((frame_number, projected_count, ratio))

    print(f"\nFrame {frame_number}")
    print("Valid projections:", projected_count)
    print("Foreground points:", int(foreground_hits.sum()))
    print(f"Foreground ratio: {ratio:.2f}%")
    print(f"Mean probability: {mean_probability:.4f}")

print("\n========== SUMMARY ==========")

for frame_number, count, ratio in results:
    print(
        f"Frame {frame_number}: "
        f"{ratio:.2f}% ({count} valid projections)"
    )
