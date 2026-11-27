
import os
import numpy as np
import torch
import matplotlib.pyplot as plt

from pathlib import Path
from uco3d import UCO3DDataset, UCO3DFrameDataBuilder
from sklearn.model_selection import GroupShuffleSplit


# ============================================================
# 1. CONFIGURATION
# ============================================================

root = os.environ["UCO3D_DATASET_ROOT"]

subset_file = os.path.join(
    root,
    "set_lists",
    "set_lists_all-categories.sqlite"
)

motor = "20-38390-68010"

frames_to_test = [0, 20, 50, 100, 150, 199]

visibility_tolerance = 0.01
tile_size = 100
test_size = 0.30
random_state = 42

output_dir = Path("outputs/depth_diagnostics")
output_dir.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. FONCTION DE CONVERSION TENSOR -> NUMPY
# ============================================================

def to_numpy(value):

    if torch.is_tensor(value):
        return value.detach().cpu().numpy()

    return np.asarray(value)


# ============================================================
# 3. CHARGEMENT DU DATASET
# ============================================================

print("\nChargement du dataset uCO3D...")

builder = UCO3DFrameDataBuilder(
    apply_alignment=True,
    load_images=True,
    load_depths=True,
    load_masks=True,
    load_depth_masks=True,
    load_point_clouds=False,
    load_segmented_point_clouds=True,
    load_sparse_point_clouds=False,
    load_gaussian_splats=False,
    box_crop=False,
    load_frames_from_videos=True,
    undistort_loaded_blobs=True,
)

dataset = UCO3DDataset(
    subset_lists_file=subset_file,
    subsets=["train"],
    frame_data_builder=builder,
    pick_sequences=(motor,),
)


# ============================================================
# 4. CHARGEMENT DU NUAGE DE POINTS 3D
# ============================================================

print("\nChargement du nuage de points...")

reference_frame = dataset[(motor, frames_to_test[0])]

points = (
    reference_frame.sequence_segmented_point_cloud.xyz
    .detach()
)

valid_points = torch.isfinite(points).all(dim=1)

points = points[valid_points]

print("Nombre de points 3D :", len(points))


# ============================================================
# 5. TRAITEMENT DES FRAMES
# ============================================================

for frame_number in frames_to_test:

    print("\n" + "=" * 60)
    print(f"FRAME {frame_number}")
    print("=" * 60)

    frame = dataset[(motor, frame_number)]

    # --------------------------------------------------------
    # 5.1 CHARGEMENT DES DONNEES
    # --------------------------------------------------------

    rgb = to_numpy(frame.image_rgb)

    depth_map = to_numpy(frame.depth_map[0])

    depth_mask = to_numpy(frame.depth_mask[0])

    # Conversion RGB : CHW -> HWC
    if rgb.ndim == 4:
        rgb = rgb[0]

    if rgb.ndim == 3 and rgb.shape[0] in (1, 3, 4):
        rgb = np.transpose(rgb, (1, 2, 0))

    if rgb.ndim == 3 and rgb.shape[-1] == 1:
        rgb = rgb[..., 0]

    rgb = np.nan_to_num(rgb)

    if rgb.max() > 1:
        rgb = rgb / 255.0

    rgb = np.clip(rgb, 0, 1)

    height, width = depth_map.shape

    # --------------------------------------------------------
    # 5.2 PROJECTION DU NUAGE 3D
    # --------------------------------------------------------

    camera = frame.camera

    with torch.no_grad():

        points_batch = points.unsqueeze(0)

        projected = camera.transform_points_screen(
            points_batch
        )[0]

        points_camera = camera.transform_points_to_camera_coords(
            points_batch
        )[0]

    projected = to_numpy(projected)

    points_camera = to_numpy(points_camera)

    x = projected[:, 0]
    y = projected[:, 1]
    z = points_camera[:, 2]

    inside = (
        (x >= 0) &
        (x < width) &
        (y >= 0) &
        (y < height)
    )

    valid_projection = (
        inside &
        (z > 0) &
        np.isfinite(z)
    )

    # --------------------------------------------------------
    # 5.3 COORDONNEES PIXELS
    # --------------------------------------------------------

    u = np.zeros(len(points), dtype=np.int32)

    v = np.zeros(len(points), dtype=np.int32)

    indices = np.where(valid_projection)[0]

    u[indices] = np.rint(x[indices]).astype(np.int32)

    v[indices] = np.rint(y[indices]).astype(np.int32)

    # Vérification des coordonnées après arrondi
    inside_rounded = (
        (u[indices] >= 0) &
        (u[indices] < width) &
        (v[indices] >= 0) &
        (v[indices] < height)
    )

    indices = indices[inside_rounded]

    # --------------------------------------------------------
    # 5.4 CONSTRUCTION DU Z-BUFFER
    # --------------------------------------------------------

    z_buffer = np.full(
        (height, width),
        np.inf,
        dtype=np.float32
    )

    flat_indices = v[indices] * width + u[indices]

    np.minimum.at(
        z_buffer.ravel(),
        flat_indices,
        z[indices].astype(np.float32)
    )

    nearest_depth = np.full(
        len(points),
        np.inf,
        dtype=np.float32
    )

    nearest_depth[indices] = z_buffer[
        v[indices],
        u[indices]
    ]

    visible = (
        valid_projection &
        (z <= nearest_depth + visibility_tolerance)
    )

    # --------------------------------------------------------
    # 5.5 COMPARAISON AVEC LA CARTE DE PROFONDEUR
    # --------------------------------------------------------

    visible_indices = np.where(visible)[0]

    sampled_depth = np.full(
        len(points),
        np.nan,
        dtype=np.float32
    )

    sampled_mask = np.zeros(
        len(points),
        dtype=bool
    )

    sampled_depth[visible_indices] = depth_map[
        v[visible_indices],
        u[visible_indices]
    ]

    sampled_mask[visible_indices] = (
        depth_mask[
            v[visible_indices],
            u[visible_indices]
        ] > 0.5
    )

    valid = (
        visible &
        sampled_mask &
        np.isfinite(sampled_depth) &
        (sampled_depth > 0)
    )

    valid_indices = np.where(valid)[0]

    print("Points projetés :", int(valid_projection.sum()))

    print("Points visibles :", int(visible.sum()))

    print("Points valides :", len(valid_indices))

    if len(valid_indices) < 100:

        print("Pas assez de points : frame ignorée.")

        continue

    # --------------------------------------------------------
    # 5.6 DONNEES VALIDES
    # --------------------------------------------------------

    valid_u = u[valid]

    valid_v = v[valid]

    valid_z = z[valid].astype(np.float32)

    valid_depth = sampled_depth[valid]

    errors = np.abs(valid_z - valid_depth)

    # --------------------------------------------------------
    # 5.7 CREATION DES IMAGES DE PROFONDEUR
    # --------------------------------------------------------

    # IMPORTANT :
    # On initialise avec +inf, et non NaN.
    # np.minimum.at() peut ainsi remplir correctement
    # les pixels contenant des données.

    projected_depth_image = np.full(
        (height, width),
        np.inf,
        dtype=np.float32
    )

    absolute_error_image = np.full(
        (height, width),
        np.inf,
        dtype=np.float32
    )

    pixel_indices = valid_v * width + valid_u

    # Profondeur minimale du nuage 3D par pixel
    np.minimum.at(
        projected_depth_image.ravel(),
        pixel_indices,
        valid_z
    )

    # Erreur absolue minimale par pixel
    np.minimum.at(
        absolute_error_image.ravel(),
        pixel_indices,
        errors
    )

    # Conversion des pixels sans données en NaN
    projected_depth_image[
        ~np.isfinite(projected_depth_image)
    ] = np.nan

    absolute_error_image[
        ~np.isfinite(absolute_error_image)
    ] = np.nan

    # --------------------------------------------------------
    # 5.8 SEPARATION SPATIALE TRAIN / TEST
    # --------------------------------------------------------

    n_tiles_x = int(np.ceil(width / tile_size))

    tile_x = valid_u // tile_size

    tile_y = valid_v // tile_size

    groups = tile_y * n_tiles_x + tile_x

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=test_size,
        random_state=random_state
    )

    train_indices, test_indices = next(
        splitter.split(
            valid_u.reshape(-1, 1),
            valid_depth,
            groups=groups
        )
    )

    train_u = valid_u[train_indices]

    train_v = valid_v[train_indices]

    test_u = valid_u[test_indices]

    test_v = valid_v[test_indices]

    train_groups = np.unique(groups[train_indices])

    test_groups = np.unique(groups[test_indices])

    common_groups = np.intersect1d(
        train_groups,
        test_groups
    )

    if len(common_groups) != 0:

        raise RuntimeError(
            "Erreur : cellules spatiales communes entre train et test."
        )

    print("\nValidation spatiale :")

    print("Cellules occupées :", len(np.unique(groups)))

    print("Cellules train :", len(train_groups))

    print("Cellules test :", len(test_groups))

    print("Cellules communes :", len(common_groups))

    # --------------------------------------------------------
    # 5.9 VISUALISATION
    # --------------------------------------------------------

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(18, 11)
    )

    fig.suptitle(
        f"uCO3D Depth Diagnostics - Frame {frame_number}",
        fontsize=16
    )

    # 1. IMAGE RGB
    axes[0, 0].imshow(rgb)

    axes[0, 0].set_title("1. RGB Image")

    # 2. CARTE DE PROFONDEUR
    im1 = axes[0, 1].imshow(
        depth_map,
        cmap="viridis"
    )

    axes[0, 1].set_title("2. uCO3D Depth Map")

    fig.colorbar(
        im1,
        ax=axes[0, 1],
        fraction=0.046
    )

    # 3. MASQUE DE VALIDITE
    axes[0, 2].imshow(
        depth_mask,
        cmap="gray",
        vmin=0,
        vmax=1
    )

    axes[0, 2].set_title("3. Depth Validity Mask")

    # 4. PROFONDEUR DU NUAGE 3D PROJETE
    im2 = axes[1, 0].imshow(
        projected_depth_image,
        cmap="viridis"
    )

    axes[1, 0].set_title(
        "4. Projected 3D Point Cloud Depth"
    )

    fig.colorbar(
        im2,
        ax=axes[1, 0],
        fraction=0.046
    )

    # 5. DIFFERENCE ABSOLUE
    im3 = axes[1, 1].imshow(
        absolute_error_image,
        cmap="inferno"
    )

    axes[1, 1].set_title(
        "5. Absolute Depth Difference"
    )

    fig.colorbar(
        im3,
        ax=axes[1, 1],
        fraction=0.046
    )

    # 6. REPARTITION TRAIN / TEST
    axes[1, 2].imshow(rgb)

    axes[1, 2].scatter(
        train_u,
        train_v,
        s=1,
        alpha=0.5,
        label="Train"
    )

    axes[1, 2].scatter(
        test_u,
        test_v,
        s=1,
        alpha=0.5,
        label="Test"
    )

    axes[1, 2].set_title(
        "6. Spatial Train / Test Split"
    )

    axes[1, 2].legend(markerscale=5)

    # Suppression des axes
    for ax in axes.ravel():

        ax.axis("off")

    plt.tight_layout()

    # --------------------------------------------------------
    # 5.10 SAUVEGARDE
    # --------------------------------------------------------

    output_file = (
        output_dir /
        f"frame_{frame_number:03d}.png"
    )

    plt.savefig(
        output_file,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("\nImage sauvegardée :", output_file)


# ============================================================
# 6. FIN
# ============================================================

print("\n" + "=" * 60)

print("DIAGNOSTIC VISUEL TERMINE")

print("=" * 60)

print("Résultats disponibles dans :", output_dir)
