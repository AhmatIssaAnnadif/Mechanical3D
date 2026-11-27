
import os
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

for frame_number in [0, 50, 100]:

    sample = dataset[(motor, frame_number)]

    print(f"\n========== FRAME {frame_number} ==========")

    print("Original image_size_hw:",
          sample.image_size_hw)

    print("Effective image_size_hw:",
          sample.effective_image_size_hw)

    camera = sample.camera

    print("Camera image_size:", camera.image_size)
    print("Camera focal_length:", camera.focal_length)
    print("Camera principal_point:", camera.principal_point)
    print("Camera in_ndc:", camera.in_ndc)

    print("RGB shape:", tuple(sample.image_rgb.shape))
