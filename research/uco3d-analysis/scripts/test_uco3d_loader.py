
import os
import torch
from uco3d import UCO3DDataset, UCO3DFrameDataBuilder

# 1. Configuration
dataset_root = os.environ["UCO3D_DATASET_ROOT"]

subset_lists_file = os.path.join(
    dataset_root,
    "set_lists",
    "set_lists_all-categories.sqlite"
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

# 2. Initialisation
print("Initialisation du dataset...")

dataset = UCO3DDataset(
    subset_lists_file=subset_lists_file,
    subsets=["train"],
    frame_data_builder=builder,
)

print("Nombre de frames :", len(dataset))

# 3. Chargement : sample est défini ici
print("\nChargement du premier échantillon...")
sample = dataset[0]

# 4. Identification de la séquence
print("\n=== IDENTIFICATION DE LA SEQUENCE ===")
print("Sequence :", sample.sequence_name)
print("Category :", sample.sequence_category)
print("Super-category :", sample.sequence_super_category)
print("Frame number :", sample.frame_number.item())
print("Original image size :", sample.image_size_hw.tolist())

# 5. Statistiques des tensors
print("\n=== STATISTIQUES DES TENSORS ===")

tensors = {
    "RGB": sample.image_rgb,
    "Depth": sample.depth_map,
    "Depth mask": sample.depth_mask,
    "Foreground mask": sample.fg_probability,
}

for name, tensor in tensors.items():
    print(f"\n{name}:")

    if tensor is None:
        print("  None")
        continue

    print("  Shape:", tuple(tensor.shape))
    print("  Min:", tensor.min().item())
    print("  Max:", tensor.max().item())
    print("  Mean:", tensor.float().mean().item())
    print("  NaN:", torch.isnan(tensor).sum().item())

# 6. Informations caméra
print("\n=== CAMERA ===")

for name, value in vars(sample.camera).items():
    if hasattr(value, "shape"):
        print(name, ":", tuple(value.shape))
    else:
        print(name, ":", type(value))

# 7. Informations point clouds
print("\n=== POINT CLOUDS ===")

clouds = {
    "Complete": sample.sequence_point_cloud,
    "Segmented": sample.sequence_segmented_point_cloud,
    "Sparse": sample.sequence_sparse_point_cloud,
}

for name, cloud in clouds.items():
    print(f"\n{name}:")

    if cloud is None:
        print("  None")
        continue

    for attr, value in vars(cloud).items():
        if hasattr(value, "shape"):
            print(attr, ":", tuple(value.shape))
        else:
            print(attr, ":", type(value))

print("\nInspection terminée.")
