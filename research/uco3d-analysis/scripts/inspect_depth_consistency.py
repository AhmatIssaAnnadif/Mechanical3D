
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

# Depth map
depth = frame.depth_map[0].detach().cpu().numpy()

# Valid depth pixels
depth_mask = frame.depth_mask[0].detach().cpu().numpy()

valid_depth = (
    np.isfinite(depth) &
    (depth > 0) &
    (depth_mask > 0.5)
)

values = depth[valid_depth]

print("\n========== DEPTH MAP ==========")
print("Shape:", depth.shape)
print("Valid pixels:", len(values))
print("Valid ratio:", f"{100 * valid_depth.mean():.2f}%")

print("Min:", float(values.min()))
print("Max:", float(values.max()))
print("Mean:", float(values.mean()))
print("Median:", float(np.median(values)))

# Point cloud depth in camera coordinates
points = frame.sequence_segmented_point_cloud.xyz.detach()

camera = frame.camera

with torch.no_grad():
    points_camera = camera.transform_points_to_camera_coords(
        points.unsqueeze(0)
    )[0]

z = points_camera[:, 2].cpu().numpy()

z = z[np.isfinite(z) & (z > 0)]

print("\n========== 3D POINT DEPTH ==========")
print("Valid points:", len(z))
print("Min:", float(z.min()))
print("Max:", float(z.max()))
print("Mean:", float(z.mean()))
print("Median:", float(np.median(z)))

print("\nInspection terminee.")
