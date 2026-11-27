
import os
from uco3d import UCO3DDataset, UCO3DFrameDataBuilder

# Chemins
dataset_root = os.environ["UCO3D_DATASET_ROOT"]

subset_lists_file = os.path.join(
    dataset_root,
    "set_lists",
    "set_lists_all-categories.sqlite"
)

# Configuration du loader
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

# Dataset limité à la séquence MOTOR
motor_name = "20-38390-68010"

dataset = UCO3DDataset(
    subset_lists_file=subset_lists_file,
    subsets=["train"],
    frame_data_builder=builder,
    pick_sequences=(motor_name,),
)

print("Nombre de frames MOTOR :", len(dataset))

# Charger plusieurs vues de la même séquence
frame_numbers = [0, 20, 50, 100, 150, 199]

for frame_number in frame_numbers:

    print(f"\n=== FRAME {frame_number} ===")

    sample = dataset[(motor_name, frame_number)]

    print("Sequence :", sample.sequence_name)
    print("Category :", sample.sequence_category)
    print("Frame :", sample.frame_number.item())
    print("Timestamp :", sample.frame_timestamp.item())

    print("RGB :", tuple(sample.image_rgb.shape))
    print("Depth :", tuple(sample.depth_map.shape))
    print("Depth mask :", tuple(sample.depth_mask.shape))

    print("Camera R :", tuple(sample.camera.R.shape))
    print("Camera T :", tuple(sample.camera.T.shape))
    print("Focal length :", sample.camera.focal_length)

print("\nInspection MOTOR terminée.")
