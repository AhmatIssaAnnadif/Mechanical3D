
import os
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
    load_point_clouds=True,
    load_segmented_point_clouds=True,
    load_sparse_point_clouds=True,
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

sample = dataset[(motor, 0)]

pc = sample.sequence_segmented_point_cloud

points = pc.xyz.detach().cpu().numpy()

print("Point cloud shape:", points.shape)
print("NaN:", np.isnan(points).sum())
print("Inf:", np.isinf(points).sum())

valid = points[np.isfinite(points).all(axis=1)]

center = valid.mean(axis=0)
minimum = valid.min(axis=0)
maximum = valid.max(axis=0)

print("\n=== MOTOR POINT CLOUD ===")
print("Center:", center)
print("Minimum:", minimum)
print("Maximum:", maximum)
print("Dimensions:", maximum - minimum)

print("\n=== CAMERA DISTANCES TO POINT CLOUD CENTER ===")

frames = [0, 20, 50, 100, 150, 199]

for frame_number in frames:

    frame = dataset[(motor, frame_number)]

    R = frame.camera.R[0].cpu().numpy()
    T = frame.camera.T[0].cpu().numpy()

    camera_center = -T @ R.T

    distance = np.linalg.norm(camera_center - center)

    print(
        f"Frame {frame_number}: "
        f"{distance:.5f} unités"
    )
