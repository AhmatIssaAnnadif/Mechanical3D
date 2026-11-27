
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

centers = {}

for frame_number in frames:

    sample = dataset[(motor, frame_number)]

    R = sample.camera.R[0].cpu().numpy()
    T = sample.camera.T[0].cpu().numpy()

    # Centre de caméra selon la convention PyTorch3D
    C = -T @ R.T

    centers[frame_number] = C

    print(f"\nFrame {frame_number}")
    print("Camera center:", np.round(C, 5))

print("\n========== DISTANCES DE BASELINE ==========")

C0 = centers[0]

for frame_number in frames[1:]:

    C = centers[frame_number]

    baseline = np.linalg.norm(C - C0)

    print(
        f"Frame 0 -> Frame {frame_number}: "
        f"{baseline:.5f} unités"
    )

print("\n========== DISTANCES ENTRE FRAMES SUCCESSIVES ==========")

for i in range(len(frames) - 1):

    f1 = frames[i]
    f2 = frames[i + 1]

    distance = np.linalg.norm(
        centers[f2] - centers[f1]
    )

    print(f"Frame {f1} -> Frame {f2}: {distance:.5f} unités")
