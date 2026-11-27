
import os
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
    load_point_clouds=True,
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

# Charger le nuage de points
sample = dataset[(motor, 0)]

pc = sample.sequence_segmented_point_cloud

points = pc.xyz.detach().cpu().numpy()

valid = np.isfinite(points).all(axis=1)
points = points[valid]

# Réduire le nombre de points pour faciliter l'affichage
rng = np.random.default_rng(42)

if len(points) > 6000:
    indices = rng.choice(len(points), 6000, replace=False)
    points_display = points[indices]
else:
    points_display = points

# Calculer les centres des caméras
frames = [0, 20, 50, 100, 150, 199]

centers = []

for frame_number in frames:

    frame = dataset[(motor, frame_number)]

    R = frame.camera.R[0].cpu().numpy()
    T = frame.camera.T[0].cpu().numpy()

    C = -T @ R.T

    centers.append(C)

centers = np.array(centers)

# Centre du nuage de points
cloud_center = points.mean(axis=0)

# Visualisation
fig = plt.figure(figsize=(12, 9))
ax = fig.add_subplot(111, projection="3d")

# Nuage de points du moteur
ax.scatter(
    points_display[:, 0],
    points_display[:, 1],
    points_display[:, 2],
    s=1,
    alpha=0.35,
    label="Motor Point Cloud"
)

# Centre du moteur
ax.scatter(
    cloud_center[0],
    cloud_center[1],
    cloud_center[2],
    marker="*",
    s=180,
    label="Point Cloud Center"
)

# Caméras
ax.scatter(
    centers[:, 0],
    centers[:, 1],
    centers[:, 2],
    marker="^",
    s=90,
    label="Camera Centers"
)

# Étiquettes des caméras
for i, frame_number in enumerate(frames):

    x, y, z = centers[i]

    ax.text(x, y, z, f"F{frame_number}")

# Liaisons entre les centres des caméras
ax.plot(
    centers[:, 0],
    centers[:, 1],
    centers[:, 2],
    linestyle="--",
    alpha=0.5,
    label="Camera Trajectory"
)

ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_zlabel("Z")

ax.set_title("MOTOR - Cameras and Point Cloud")
ax.legend()

# Même échelle visuelle sur les trois axes
all_points = np.vstack([points_display, centers])

ranges = np.ptp(all_points, axis=0)
midpoints = (all_points.max(axis=0) + all_points.min(axis=0)) / 2
max_range = ranges.max() / 2

ax.set_xlim(midpoints[0] - max_range, midpoints[0] + max_range)
ax.set_ylim(midpoints[1] - max_range, midpoints[1] + max_range)
ax.set_zlim(midpoints[2] - max_range, midpoints[2] + max_range)

plt.tight_layout()

output_dir = os.path.join("..", "outputs")
os.makedirs(output_dir, exist_ok=True)

output_path = os.path.join(
    output_dir,
    "motor_cameras_pointcloud.png"
)

plt.savefig(output_path, dpi=160, bbox_inches="tight")
plt.show()

print("Image sauvegardée :", os.path.abspath(output_path))
