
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

for frame_number in [0, 50, 100]:

    sample = dataset[(motor, frame_number)]

    rgb = sample.image_rgb.cpu().numpy()
    depth = sample.depth_map[0].cpu().numpy()
    depth_mask = sample.depth_mask[0].cpu().numpy()
    foreground = sample.fg_probability[0].cpu().numpy()

    # Une ligne est considérée visible si elle contient
    # suffisamment de pixels RGB non noirs.
    rgb_rows = np.mean(rgb > 0.01, axis=(0, 2)) > 0.01
    rgb_cols = np.mean(rgb > 0.01, axis=(0, 1)) > 0.01

    def bounding_box(binary):
        ys, xs = np.where(binary)
        if len(xs) == 0:
            return "Aucun pixel valide"
        return (
            f"x={xs.min()}..{xs.max()}, "
            f"y={ys.min()}..{ys.max()}"
        )

    print(f"\n========== FRAME {frame_number} ==========")

    print("RGB shape :", rgb.shape)
    print("RGB non-black ratio :", round(np.mean(rgb > 0.01), 4))
    print("RGB bounding box :", bounding_box(
        np.any(rgb > 0.01, axis=0)
    ))

    print("Depth shape :", depth.shape)
    print("Depth mask valid ratio :", round(np.mean(depth_mask > 0), 4))
    print("Depth mask bounding box :", bounding_box(depth_mask > 0))

    print("Foreground probability min/max :",
          foreground.min(), foreground.max())
    print("Foreground ratio > 0.5 :",
          round(np.mean(foreground > 0.5), 4))

    print("RGB active rows :", np.where(rgb_rows)[0][[0, -1]]
          if np.any(rgb_rows) else "None")
    print("RGB active columns :", np.where(rgb_cols)[0][[0, -1]]
          if np.any(rgb_cols) else "None")

    print("Depth finite positive ratio :",
          round(np.mean(np.isfinite(depth) & (depth > 0)), 4))
