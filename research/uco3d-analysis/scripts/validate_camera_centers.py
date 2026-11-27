
import os
import numpy as np
import torch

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

print("\n=== VALIDATION DES CENTRES DE CAMERA ===")

for frame_number in frames:

    sample = dataset[(motor, frame_number)]
    camera = sample.camera

    R = camera.R[0].detach().cpu().numpy()
    T = camera.T[0].detach().cpu().numpy()

    # Méthode 1 : formule mathématique
    center_manual = -T @ R.T

    # Méthode 2 : fonction officielle uCO3D
    camera_origin = torch.zeros(
        (1, 1, 3),
        dtype=camera.R.dtype,
        device=camera.R.device
    )

    center_official = (
        camera.transform_points_to_world_coords(camera_origin)
        [0, 0]
        .detach()
        .cpu()
        .numpy()
    )

    error = np.linalg.norm(
        center_manual - center_official
    )

    print(f"\nFrame {frame_number}")
    print("Manual   :", np.round(center_manual, 6))
    print("Official :", np.round(center_official, 6))
    print("Difference:", f"{error:.12f}")

    assert error < 1e-5, "Les centres ne correspondent pas !"

print("\nTous les centres ont été validés.")
