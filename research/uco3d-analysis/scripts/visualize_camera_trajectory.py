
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
    load_point_clouds=False,
    load_segmented_point_clouds=False,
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

frames = [0, 20, 50, 100, 150, 199]

centers = []

for frame_number in frames:

    sample = dataset[(motor, frame_number)]

    R = sample.camera.R[0].cpu().numpy()
    T = sample.camera.T[0].cpu().numpy()

    C = -T @ R.T
    centers.append(C)

centers = np.array(centers)

fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection="3d")

ax.plot(
    centers[:, 0],
    centers[:, 1],
    centers[:, 2],
    marker="o"
)

for i, frame_number in enumerate(frames):

    x, y, z = centers[i]

    ax.text(x, y, z, f"Frame {frame_number}")

ax.scatter(0, 0, 0, marker="*", s=150, label="World origin")

ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_zlabel("Z")

ax.set_title("MOTOR - Camera trajectory")
ax.legend()

plt.tight_layout()

output_path = os.path.join(
    "..", "outputs", "motor_camera_trajectory.png"
)

plt.savefig(output_path, dpi=150)
plt.show()

print("Trajectory sauvegardée :", os.path.abspath(output_path))
