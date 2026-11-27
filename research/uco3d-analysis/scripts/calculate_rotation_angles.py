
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

rotations = {}

for frame_number in frames:
    sample = dataset[(motor, frame_number)]
    rotations[frame_number] = (
        sample.camera.R[0].cpu().numpy()
    )

R0 = rotations[0]

print("\nANGLES RELATIFS PAR RAPPORT A FRAME 0\n")

for frame_number in frames[1:]:

    R = rotations[frame_number]

    relative_R = R @ R0.T

    cos_angle = (np.trace(relative_R) - 1) / 2
    cos_angle = np.clip(cos_angle, -1.0, 1.0)

    angle = np.degrees(np.arccos(cos_angle))

    print(f"Frame {frame_number}: {angle:.2f} degrés")
