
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

poses = {}

for frame_number in frames:

    sample = dataset[(motor, frame_number)]

    R = sample.camera.R[0].detach().cpu().numpy()
    T = sample.camera.T[0].detach().cpu().numpy()

    poses[frame_number] = (R, T)

    orthogonality_error = np.linalg.norm(
        R @ R.T - np.eye(3)
    )

    determinant = np.linalg.det(R)

    print(f"\n========== FRAME {frame_number} ==========")
    print("Rotation matrix R:")
    print(np.round(R, 5))

    print("Translation T:")
    print(np.round(T, 5))

    print("Determinant:", determinant)
    print("Orthogonality error:", orthogonality_error)

print("\n========== COMPARAISON DES POSES ==========")

R0, T0 = poses[0]

for frame_number in frames[1:]:

    R, T = poses[frame_number]

    rotation_difference = np.linalg.norm(R - R0)
    translation_difference = np.linalg.norm(T - T0)

    print(
        f"Frame {frame_number}: "
        f"Rotation difference = {rotation_difference:.6f}, "
        f"Translation difference = {translation_difference:.6f}"
    )
