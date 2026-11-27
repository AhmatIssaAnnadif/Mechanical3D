
import inspect
from uco3d import UCO3DDataset, UCO3DFrameDataBuilder
import os

root = os.environ["UCO3D_DATASET_ROOT"]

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

dataset = UCO3DDataset(
    subset_lists_file=os.path.join(
        root, "set_lists", "set_lists_all-categories.sqlite"
    ),
    subsets=["train"],
    frame_data_builder=builder,
    pick_sequences=("20-38390-68010",),
)

sample = dataset[("20-38390-68010", 0)]
camera = sample.camera

print("=== TYPE DE CAMERA ===")
print(type(camera))

print("\n=== METHODES CONTENANT 'CENTER' OU 'WORLD' ===")

for name in dir(camera):
    if "center" in name.lower() or "world" in name.lower():
        print(name)

print("\n=== ATTRIBUTS DISPONIBLES ===")

for name in dir(camera):
    if not name.startswith("_"):
        print(name)

print("\n=== SOURCE DE LA CLASSE ===")

try:
    print(inspect.getsource(type(camera)))
except (OSError, TypeError) as error:
    print("Source indisponible :", error)
