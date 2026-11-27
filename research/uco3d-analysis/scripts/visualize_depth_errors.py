
import os
import torch
import numpy as np
import matplotlib.pyplot as plt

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
depth_map = frame.depth_map[0].detach().cpu().numpy()

depth_mask = (
    frame.depth_mask[0].detach().cpu().numpy()
)

# RGB
image = (
    frame.image_rgb.detach()
    .cpu()
    .permute(1, 2, 0)
    .numpy()
)

# 3D points
points = (
    frame.sequence_segmented_point_cloud.xyz
    .detach()
)

camera = frame.camera

height, width = depth_map.shape

# Projection
with torch.no_grad():

    projected = camera.transform_points_screen(
        points.unsqueeze(0)
    )[0]

    camera_points = camera.transform_points_to_camera_coords(
        points.unsqueeze(0)
    )[0]

projected = projected.cpu().numpy()
camera_points = camera_points.cpu().numpy()

x = projected[:, 0]
y = projected[:, 1]
z = camera_points[:, 2]

# Valid points
valid = (
    np.isfinite(x) &
    np.isfinite(y) &
    np.isfinite(z) &
    (z > 0) &
    (x >= 0) & (x < width) &
    (y >= 0) & (y < height)
)

x = x[valid]
y = y[valid]
z = z[valid]

u = np.rint(x).astype(int)
v = np.rint(y).astype(int)

# Z-buffer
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

# Comparison mask
valid_comparison = (
    np.isfinite(z_buffer) &
    (z_buffer > 0) &
    np.isfinite(depth_map) &
    (depth_map > 0) &
    (depth_mask > 0.5)
)

# Error map
error_map = np.full(
    (height, width),
    np.nan,
    dtype=np.float32
)

error_map[valid_comparison] = (
    z_buffer[valid_comparison] -
    depth_map[valid_comparison]
)

absolute_error = np.abs(error_map)

print("Comparable pixels:", valid_comparison.sum())
print("Mean signed error:", np.nanmean(error_map))
print("Mean absolute error:", np.nanmean(absolute_error))

# Visualization
fig, axes = plt.subplots(1, 3, figsize=(18, 6))

axes[0].imshow(image)
axes[0].set_title("RGB image")

axes[1].imshow(
    np.ma.masked_invalid(z_buffer),
    cmap="viridis"
)
axes[1].set_title("3D point cloud depth")

im = axes[2].imshow(
    np.ma.masked_invalid(error_map),
    cmap="coolwarm",
    vmin=-3,
    vmax=3
)
axes[2].set_title("Signed depth error (3D - Depth Map)")

plt.colorbar(im, ax=axes[2], label="Depth difference")

for ax in axes:
    ax.axis("off")

plt.tight_layout()

os.makedirs("../outputs", exist_ok=True)

plt.savefig(
    "../outputs/motor_depth_error_map.png",
    dpi=160
)

plt.show()
