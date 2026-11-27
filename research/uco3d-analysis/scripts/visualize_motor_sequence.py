
import os
import numpy as np
import matplotlib.pyplot as plt

from uco3d import UCO3DDataset, UCO3DFrameDataBuilder

# Dataset
dataset_root = os.environ["UCO3D_DATASET_ROOT"]

subset_lists_file = os.path.join(
    dataset_root, "set_lists", "set_lists_all-categories.sqlite"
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

motor_name = "20-38390-68010"

dataset = UCO3DDataset(
    subset_lists_file=subset_lists_file,
    subsets=["train"],
    frame_data_builder=builder,
    pick_sequences=(motor_name,),
)

frame_numbers = [0, 20, 50, 100, 150, 199]

fig, axes = plt.subplots(
    len(frame_numbers), 3,
    figsize=(12, 22)
)

for row, frame_number in enumerate(frame_numbers):

    sample = dataset[(motor_name, frame_number)]

    # RGB : CHW -> HWC
    rgb = sample.image_rgb.detach().cpu().numpy()
    rgb = np.transpose(rgb, (1, 2, 0))
    rgb = np.clip(rgb, 0, 1)

    # Depth et masque
    depth = sample.depth_map[0].detach().cpu().numpy()
    mask = sample.depth_mask[0].detach().cpu().numpy() > 0

    # Exclure les pixels invalides
    valid_depth = depth[mask]

    # Limites robustes pour la visualisation
    vmin, vmax = np.percentile(valid_depth, [2, 98])

    depth_display = np.ma.masked_where(
        ~mask, depth
    )

    # Image RGB
    axes[row, 0].imshow(rgb)
    axes[row, 0].set_title(f"RGB - Frame {frame_number}")

    # Depth map
    axes[row, 1].imshow(
        depth_display,
        cmap="magma",
        vmin=vmin,
        vmax=vmax
    )
    axes[row, 1].set_title(f"Depth - Frame {frame_number}")

    # Depth mask
    axes[row, 2].imshow(mask, cmap="gray")
    axes[row, 2].set_title(f"Depth Mask - Frame {frame_number}")

    for col in range(3):
        axes[row, col].axis("off")

plt.tight_layout()

output_dir = os.path.join("..", "outputs")
os.makedirs(output_dir, exist_ok=True)

output_path = os.path.join(
    output_dir, "motor_sequence_preview.png"
)

plt.savefig(output_path, dpi=150, bbox_inches="tight")
plt.show()

print("Image sauvegardée :", os.path.abspath(output_path))
