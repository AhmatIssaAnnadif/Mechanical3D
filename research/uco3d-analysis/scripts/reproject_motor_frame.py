
import os
import numpy as np
import torch
import matplotlib.pyplot as plt

from uco3d import UCO3DDataset, UCO3DFrameDataBuilder

# ==========================================
# 1. INITIALISATION DU DATASET
# ==========================================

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
frame_number = 0

dataset = UCO3DDataset(
    subset_lists_file=subset_file,
    subsets=["train"],
    frame_data_builder=builder,
    pick_sequences=(motor,),
)

frame = dataset[(motor, frame_number)]

# ==========================================
# 2. RECUPERATION DES DONNEES
# ==========================================

image = (
    frame.image_rgb
    .detach()
    .cpu()
    .permute(1, 2, 0)
    .numpy()
)

points = (
    frame.sequence_segmented_point_cloud.xyz
    .detach()
)

camera = frame.camera

print("Image shape:", image.shape)
print("Point cloud shape:", points.shape)

# ==========================================
# 3. SELECTION DES POINTS 3D
# ==========================================

points = points.cpu()

valid = torch.isfinite(points).all(dim=1)
points = points[valid]

# Echantillonnage reproductible
torch.manual_seed(42)

max_points = 2000

if len(points) > max_points:
    indices = torch.randperm(len(points))[:max_points]
    points = points[indices]

# ==========================================
# 4. PROJECTION 3D -> 2D
# ==========================================

with torch.no_grad():

    points_batch = points.unsqueeze(0)

    # Projection officielle uCO3D
    projected = camera.transform_points_screen(
        points_batch
    )[0]

    # Coordonnees dans le repere camera
    points_camera = camera.transform_points_to_camera_coords(
        points_batch
    )[0]

projected = projected.cpu().numpy()
points_camera = points_camera.cpu().numpy()

# ==========================================
# 5. FILTRAGE DES PROJECTIONS
# ==========================================

height, width = image.shape[:2]

x = projected[:, 0]
y = projected[:, 1]

# Garder les points dans les limites de l'image
inside_image = (
    (x >= 0) &
    (x < width) &
    (y >= 0) &
    (y < height)
)

# Exclure les points derrière la caméra
in_front = points_camera[:, 2] > 0

valid_projection = inside_image & in_front

x_valid = x[valid_projection]
y_valid = y[valid_projection]

print("\n=== REPROJECTION RESULTS ===")
print("Total sampled points:", len(points))
print("In front of camera:", int(in_front.sum()))
print("Inside image:", int(inside_image.sum()))
print("Valid projected points:", len(x_valid))

if len(x_valid) > 0:
    print(
        "Valid ratio:",
        f"{100 * len(x_valid) / len(points):.2f}%"
    )
else:
    print("WARNING: No valid projected points!")

# ==========================================
# 6. VISUALISATION
# ==========================================

fig, ax = plt.subplots(figsize=(10, 8))

ax.imshow(image)

ax.scatter(
    x_valid,
    y_valid,
    s=5,
    c="red",
    alpha=0.65,
    marker="o",
    label="Projected 3D points"
)

ax.set_title(
    f"MOTOR - 3D to 2D Reprojection - Frame {frame_number}"
)

ax.set_xlim(0, width)
ax.set_ylim(height, 0)

ax.set_xlabel("X (pixels)")
ax.set_ylabel("Y (pixels)")

ax.legend()
plt.tight_layout()

# ==========================================
# 7. SAUVEGARDE
# ==========================================

output_dir = os.path.join("..", "outputs")
os.makedirs(output_dir, exist_ok=True)

output_path = os.path.join(
    output_dir,
    "motor_reprojection_frame0.png"
)

plt.savefig(
    output_path,
    dpi=160,
    bbox_inches="tight"
)

plt.show()

print("\nImage saved:", os.path.abspath(output_path))
