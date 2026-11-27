
import os
import torch
import numpy as np
import matplotlib.pyplot as plt

from scipy.stats import spearmanr

from uco3d import UCO3DDataset, UCO3DFrameDataBuilder


# =====================================================
# 1. INITIALISATION DU DATASET
# =====================================================

root = os.environ["UCO3D_DATASET_ROOT"]

subset_file = os.path.join(
    root,
    "set_lists",
    "set_lists_all-categories.sqlite"
)

motor = "20-38390-68010"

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

print("Initialisation du dataset...")

dataset = UCO3DDataset(
    subset_lists_file=subset_file,
    subsets=["train"],
    frame_data_builder=builder,
    pick_sequences=(motor,),
)

frame = dataset[(motor, 0)]

print("Sequence:", frame.sequence_name)
print("Frame:", frame.frame_number)


# =====================================================
# 2. RECUPERATION DES DONNEES
# =====================================================

depth_map = (
    frame.depth_map[0]
    .detach()
    .cpu()
    .numpy()
)

depth_mask = (
    frame.depth_mask[0]
    .detach()
    .cpu()
    .numpy()
)

points = (
    frame.sequence_segmented_point_cloud.xyz
    .detach()
)

camera = frame.camera

height, width = depth_map.shape

print("\n========== DATA INFORMATION ==========")
print("Depth map:", depth_map.shape)
print("Depth mask:", depth_mask.shape)
print("3D points:", points.shape)
print("Image dimensions:", width, "x", height)


# =====================================================
# 3. PROJECTION 3D -> 2D
# =====================================================

print("\nProjection 3D vers 2D...")

with torch.no_grad():

    projected = camera.transform_points_screen(
        points.unsqueeze(0)
    )[0]

    camera_points = camera.transform_points_to_camera_coords(
        points.unsqueeze(0)
    )[0]

projected = projected.cpu().numpy()
camera_points = camera_points.cpu().numpy()

x = projected[:, 0]
y = projected[:, 1]
z = camera_points[:, 2]


# =====================================================
# 4. FILTRAGE DES POINTS
# =====================================================

valid = (
    np.isfinite(x) &
    np.isfinite(y) &
    np.isfinite(z) &
    (z > 0) &
    (x >= 0) &
    (x < width) &
    (y >= 0) &
    (y < height)
)

x = x[valid]
y = y[valid]
z = z[valid]

u = np.rint(x).astype(int)
v = np.rint(y).astype(int)

print("Valid projected points:", len(z))


# =====================================================
# 5. CONSTRUCTION DU Z-BUFFER
# =====================================================

print("Construction du Z-buffer...")

pixel_indices = v * width + u

z_buffer = np.full(
    height * width,
    np.inf,
    dtype=np.float32
)

np.minimum.at(
    z_buffer,
    pixel_indices,
    z.astype(np.float32)
)

z_buffer = z_buffer.reshape(height, width)


# =====================================================
# 6. COMPARAISON DES PROFONDEURS
# =====================================================

valid_comparison = (
    np.isfinite(z_buffer) &
    (z_buffer > 0) &
    np.isfinite(depth_map) &
    (depth_map > 0) &
    (depth_mask > 0.5)
)

z_3d = z_buffer[valid_comparison]
z_depth = depth_map[valid_comparison]

if len(z_3d) < 10:
    raise RuntimeError(
        "Pas assez de pixels comparables."
    )

print("\n========== DEPTH CONSISTENCY ==========")
print("Comparable pixels:", len(z_3d))

print("\n3D camera depth:")
print("Mean:", np.mean(z_3d))
print("Median:", np.median(z_3d))

print("\nDepth Map:")
print("Mean:", np.mean(z_depth))
print("Median:", np.median(z_depth))


# =====================================================
# 7. REGRESSION LINEAIRE
# =====================================================

a, b = np.polyfit(z_3d, z_depth, 1)

predicted = a * z_3d + b

residuals = z_depth - predicted

pearson = np.corrcoef(
    z_3d,
    z_depth
)[0, 1]

print("\n========== LINEAR REGRESSION ==========")

print("Scale factor a:", a)
print("Offset b:", b)
print("Pearson correlation:", pearson)

print("\n========== RESIDUALS ==========")

print("Residual mean:", np.mean(residuals))
print("Residual MAE:", np.mean(np.abs(residuals)))

print(
    "Residual RMSE:",
    np.sqrt(np.mean(residuals ** 2))
)


# =====================================================
# 8. ANALYSE PAR INTERVALLES
# =====================================================

print("\n========== DEPTH BIN ANALYSIS ==========")

edges = np.linspace(
    z_3d.min(),
    z_3d.max(),
    11
)

for i in range(len(edges) - 1):

    mask = (
        (z_3d >= edges[i]) &
        (z_3d < edges[i + 1])
    )

    if mask.sum() < 20:
        continue

    d3 = z_3d[mask]
    dm = z_depth[mask]

    print(
        f"\n3D range: {edges[i]:.2f} - {edges[i+1]:.2f}"
    )

    print("Number of points:", len(d3))
    print("3D median:", np.median(d3))
    print("Depth Map median:", np.median(dm))
    print("Depth Map std:", np.std(dm))


# =====================================================
# 9. CORRELATION DE SPEARMAN
# =====================================================

spearman = spearmanr(
    z_3d,
    z_depth
)

print("\n========== SPEARMAN CORRELATION ==========")

print("Spearman coefficient:", spearman.statistic)
print("P-value:", spearman.pvalue)


# =====================================================
# 10. VISUALISATION
# =====================================================

fig, axes = plt.subplots(
    1,
    2,
    figsize=(14, 5)
)

# Scatter plot

axes[0].scatter(
    z_3d,
    z_depth,
    s=2,
    alpha=0.25
)

x_line = np.linspace(
    z_3d.min(),
    z_3d.max(),
    100
)

axes[0].plot(
    x_line,
    a * x_line + b,
    linewidth=2,
    label=f"Fit: y = {a:.3f}x + {b:.3f}"
)

axes[0].plot(
    x_line,
    x_line,
    linestyle="--",
    label="Ideal: y = x"
)

axes[0].set_xlabel("3D camera depth")
axes[0].set_ylabel("Depth Map")
axes[0].set_title("Depth relationship")
axes[0].legend()
axes[0].grid(True)


# Residual histogram

axes[1].hist(
    residuals,
    bins=60
)

axes[1].set_xlabel("Depth residual")
axes[1].set_ylabel("Number of points")
axes[1].set_title("Residual distribution")
axes[1].grid(True)


plt.tight_layout()

os.makedirs("../outputs", exist_ok=True)

output_path = "../outputs/depth_relationship.png"

plt.savefig(
    output_path,
    dpi=160
)

plt.show()

print("\nGraph saved to:", output_path)
print("\nAnalyse terminee.")
