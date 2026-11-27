
import os
from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from tqdm import tqdm

from uco3d import UCO3DDataset, UCO3DFrameDataBuilder


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = os.environ["UCO3D_DATASET_ROOT"]

SUBSET_FILE = os.path.join(
    ROOT,
    "set_lists",
    "set_lists_all-categories.sqlite"
)

SEQUENCE_NAME = "20-38390-68010"

# CSV contenant les 77 frames retenues lors de l'analyse précédente
RELIABLE_CSV = Path(
    "outputs/depth_diagnostics_200frames_v2/"
    "motor_reliable_frames.csv"
)

OUTPUT_DIR = Path("outputs/view_diversity")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FOREGROUND_THRESHOLD = 0.5

# Nombre de vues souhaité
TARGET_VIEWS = 12
MIN_VIEWS = 8

# Paramètres de sélection
TARGET_ANGLE_DEG = 45.0

# Pondération de la sélection
WEIGHT_ANGLE = 0.45
WEIGHT_OVERLAP = 0.35
WEIGHT_RELIABILITY = 0.20


# ============================================================
# 2. UTILITAIRES
# ============================================================

def to_numpy(value):
    if torch.is_tensor(value):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def prepare_map(value):
    return np.squeeze(
        to_numpy(value).astype(np.float32)
    )


def normalize(vector):
    norm = np.linalg.norm(vector)

    if norm < 1e-10:
        raise ValueError("Vecteur de norme presque nulle.")

    return vector / norm


def angle_between_vectors(a, b):
    a = normalize(a)
    b = normalize(b)

    cosine = np.clip(np.dot(a, b), -1.0, 1.0)

    return float(
        np.degrees(np.arccos(cosine))
    )


def get_camera_center(camera):
    """
    Convention PyTorch3D :
        X_camera = X_world @ R + T

    Centre caméra :
        C = -T @ R.T
    """

    R = camera.R
    T = camera.T

    if R.ndim == 2:
        R = R.unsqueeze(0)

    if T.ndim == 1:
        T = T.unsqueeze(0)

    camera_center = -torch.bmm(
        T.unsqueeze(1),
        R.transpose(1, 2)
    ).squeeze(1)

    return camera_center[0].detach().cpu().numpy()


def find_column(df, possible_names):
    for name in possible_names:
        if name in df.columns:
            return name

    raise ValueError(
        f"Colonne introuvable. "
        f"Noms recherchés : {possible_names}\n"
        f"Colonnes disponibles : {list(df.columns)}"
    )


def normalize_series(series, higher_is_better=True):
    """
    Normalisation min-max entre 0 et 1.
    """

    values = series.astype(float)

    minimum = values.min()
    maximum = values.max()

    if maximum - minimum < 1e-10:
        result = pd.Series(
            np.ones(len(values)),
            index=values.index
        )
    else:
        result = (values - minimum) / (maximum - minimum)

    if not higher_is_better:
        result = 1.0 - result

    return result


# ============================================================
# 3. CHARGEMENT DES FRAMES FIABLES
# ============================================================

print("\nChargement des frames fiables...")

if not RELIABLE_CSV.exists():
    raise FileNotFoundError(
        f"Fichier introuvable : {RELIABLE_CSV}"
    )

reliable_df = pd.read_csv(RELIABLE_CSV)

frame_column = find_column(
    reliable_df,
    ["frame", "frame_number", "frame_id"]
)

coverage_column = find_column(
    reliable_df,
    ["object_coverage_percent", "coverage_percent"]
)

mae_column = find_column(
    reliable_df,
    ["object_mae", "mae"]
)

correlation_column = find_column(
    reliable_df,
    ["object_correlation", "correlation"]
)

reliable_df = reliable_df.copy()

reliable_df["frame"] = (
    reliable_df[frame_column].astype(int)
)

reliable_df["coverage"] = (
    reliable_df[coverage_column].astype(float)
)

reliable_df["mae"] = (
    reliable_df[mae_column].astype(float)
)

reliable_df["correlation"] = (
    reliable_df[correlation_column].astype(float)
)

# Vérification des critères de fiabilité
reliable_df = reliable_df[
    (reliable_df["coverage"] >= 35.0)
    & (reliable_df["mae"] <= 0.55)
    & (reliable_df["correlation"] >= 0.45)
].copy()

reliable_df = (
    reliable_df
    .drop_duplicates(subset="frame")
    .reset_index(drop=True)
)

if len(reliable_df) < MIN_VIEWS:
    raise ValueError(
        f"Seulement {len(reliable_df)} frames fiables. "
        f"Il en faut au moins {MIN_VIEWS}."
    )

print("Frames fiables disponibles :", len(reliable_df))

# Score de fiabilité combiné
coverage_score = normalize_series(
    reliable_df["coverage"],
    higher_is_better=True
)

mae_score = normalize_series(
    reliable_df["mae"],
    higher_is_better=False
)

correlation_score = normalize_series(
    reliable_df["correlation"],
    higher_is_better=True
)

reliable_df["reliability_score"] = (
    0.30 * coverage_score
    + 0.35 * mae_score
    + 0.35 * correlation_score
)


# ============================================================
# 4. CHARGEMENT DU DATASET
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
    subset_lists_file=SUBSET_FILE,
    subsets=["train"],
    frame_data_builder=builder,
    pick_sequences=(SEQUENCE_NAME,),
)

print("Frames disponibles :", len(dataset))

# Vérification des indices
if reliable_df["frame"].max() >= len(dataset):
    raise ValueError(
        "Un indice de frame dépasse la taille du dataset."
    )


# ============================================================
# 5. CHARGEMENT DU NUAGE 3D
# ============================================================

print("\nChargement du nuage 3D...")

reference_frame = dataset[(SEQUENCE_NAME, 0)]

points = (
    reference_frame
    .sequence_segmented_point_cloud
    .xyz
    .detach()
)

valid_points = torch.isfinite(points).all(dim=1)

points = points[valid_points]

points_np = to_numpy(points)

object_center = np.mean(points_np, axis=0)

print("Nombre de points :", len(points_np))
print("Centre de l'objet :", object_center)


# ============================================================
# 6. ANALYSE DE CHAQUE VUE
# ============================================================

view_results = []
visible_point_sets = {}

candidate_frames = reliable_df["frame"].tolist()

print("\nAnalyse des vues fiables...")

for frame_number in tqdm(candidate_frames):

    frame = dataset[(SEQUENCE_NAME, frame_number)]

    camera = frame.camera

    depth_map = prepare_map(frame.depth_map[0])

    height, width = depth_map.shape

    foreground_probability = prepare_map(
        frame.fg_probability
    )

    if foreground_probability.shape != (height, width):
        raise ValueError(
            f"Dimensions FG incorrectes : frame {frame_number}"
        )

    if np.nanmax(foreground_probability) > 1.0:
        foreground_probability /= 255.0

    foreground = (
        np.isfinite(foreground_probability)
        & (foreground_probability > FOREGROUND_THRESHOLD)
    )

    depth_mask = prepare_map(frame.depth_mask[0])

    valid_depth = (
        np.isfinite(depth_map)
        & (depth_map > 0)
        & (depth_mask > 0.5)
    )

    # Position de la caméra
    camera_center = get_camera_center(camera)

    # Direction caméra vers objet
    viewing_direction = normalize(
        object_center - camera_center
    )

    # Azimut et élévation
    azimuth = np.degrees(
        np.arctan2(
            viewing_direction[1],
            viewing_direction[0]
        )
    )

    elevation = np.degrees(
        np.arcsin(
            np.clip(viewing_direction[2], -1.0, 1.0)
        )
    )

    # Projection des points 3D
    with torch.no_grad():
        projected = camera.transform_points_screen(
            points.unsqueeze(0)
        )[0]

    projected = to_numpy(projected)

    x = projected[:, 0]
    y = projected[:, 1]

    valid_projection = (
        np.isfinite(x)
        & np.isfinite(y)
        & (x >= 0)
        & (x < width)
        & (y >= 0)
        & (y < height)
    )

    point_indices = np.where(valid_projection)[0]

    u = np.rint(x[point_indices]).astype(np.int32)
    v = np.rint(y[point_indices]).astype(np.int32)

    inside = (
        (u >= 0)
        & (u < width)
        & (v >= 0)
        & (v < height)
    )

    point_indices = point_indices[inside]
    u = u[inside]
    v = v[inside]

    in_foreground = foreground[v, u]

    foreground_point_indices = (
        point_indices[in_foreground]
    )

    in_valid_depth = valid_depth[v, u]

    valid_depth_point_indices = (
        point_indices[in_valid_depth]
    )

    visible_point_sets[frame_number] = set(
        foreground_point_indices.tolist()
    )

    reliability_row = reliable_df[
        reliable_df["frame"] == frame_number
    ].iloc[0]

    view_results.append({
        "frame": frame_number,

        "camera_x": camera_center[0],
        "camera_y": camera_center[1],
        "camera_z": camera_center[2],

        "direction_x": viewing_direction[0],
        "direction_y": viewing_direction[1],
        "direction_z": viewing_direction[2],

        "azimuth_deg": azimuth,
        "elevation_deg": elevation,

        "projected_points": len(point_indices),
        "foreground_points": len(foreground_point_indices),
        "valid_depth_points": len(valid_depth_point_indices),

        "foreground_ratio": (
            len(foreground_point_indices) / len(point_indices)
            if len(point_indices) else np.nan
        ),

        "coverage": reliability_row["coverage"],
        "mae": reliability_row["mae"],
        "correlation": reliability_row["correlation"],
        "reliability_score": reliability_row["reliability_score"],
    })


views_df = pd.DataFrame(view_results)

if len(views_df) < MIN_VIEWS:
    raise ValueError(
        "Pas assez de vues analysées avec succès."
    )


# ============================================================
# 7. COMPARAISON DE TOUTES LES PAIRES
# ============================================================

print("\nCalcul des distances et des angles...")

view_lookup = {
    int(row["frame"]): row
    for row in view_results
}

pair_results = []

for frame_a, frame_b in combinations(candidate_frames, 2):

    view_a = view_lookup[frame_a]
    view_b = view_lookup[frame_b]

    center_a = np.array([
        view_a["camera_x"],
        view_a["camera_y"],
        view_a["camera_z"]
    ])

    center_b = np.array([
        view_b["camera_x"],
        view_b["camera_y"],
        view_b["camera_z"]
    ])

    direction_a = np.array([
        view_a["direction_x"],
        view_a["direction_y"],
        view_a["direction_z"]
    ])

    direction_b = np.array([
        view_b["direction_x"],
        view_b["direction_y"],
        view_b["direction_z"]
    ])

    camera_distance = float(
        np.linalg.norm(center_a - center_b)
    )

    viewing_angle = angle_between_vectors(
        direction_a,
        direction_b
    )

    set_a = visible_point_sets[frame_a]
    set_b = visible_point_sets[frame_b]

    intersection = len(set_a & set_b)
    union = len(set_a | set_b)

    jaccard = (
        intersection / union
        if union > 0 else np.nan
    )

    overlap_a = (
        intersection / len(set_a)
        if len(set_a) > 0 else np.nan
    )

    overlap_b = (
        intersection / len(set_b)
        if len(set_b) > 0 else np.nan
    )

    pair_results.append({
        "frame_a": frame_a,
        "frame_b": frame_b,
        "camera_distance": camera_distance,
        "viewing_angle_deg": viewing_angle,
        "common_points": intersection,
        "union_points": union,
        "jaccard_overlap": jaccard,
        "overlap_a_percent": overlap_a * 100,
        "overlap_b_percent": overlap_b * 100,
    })


pairs_df = pd.DataFrame(pair_results)

# Dictionnaire des mesures par paire
pair_lookup = {}

for row in pair_results:
    a = int(row["frame_a"])
    b = int(row["frame_b"])

    pair_lookup[(a, b)] = row
    pair_lookup[(b, a)] = row


# ============================================================
# 8. SELECTION AUTOMATIQUE DES VUES
# ============================================================

print("\nSélection automatique des vues...")

# Première vue : meilleure fiabilité
first_frame = int(
    views_df.sort_values(
        "reliability_score",
        ascending=False
    ).iloc[0]["frame"]
)

selected_frames = [first_frame]

remaining_frames = [
    int(f)
    for f in candidate_frames
    if int(f) != first_frame
]

selection_log = []

while (
    len(selected_frames) < TARGET_VIEWS
    and remaining_frames
):

    candidate_scores = []

    for candidate in remaining_frames:

        angles = []
        overlaps = []

        for selected in selected_frames:

            pair = pair_lookup[(candidate, selected)]

            angles.append(
                pair["viewing_angle_deg"]
            )

            overlaps.append(
                pair["jaccard_overlap"]
            )

        # Distance angulaire minimale par rapport
        # aux vues déjà sélectionnées
        min_angle = min(angles)

        # Chevauchement moyen avec les vues sélectionnées
        mean_overlap = float(np.mean(overlaps))

        # Plus l'angle est grand, plus la vue est différente
        angle_score = min(
            min_angle / TARGET_ANGLE_DEG,
            1.0
        )

        # Plus le Jaccard est faible, plus la vue est complémentaire
        overlap_score = 1.0 - mean_overlap

        reliability_score = float(
            view_lookup[candidate]["reliability_score"]
        )

        total_score = (
            WEIGHT_ANGLE * angle_score
            + WEIGHT_OVERLAP * overlap_score
            + WEIGHT_RELIABILITY * reliability_score
        )

        candidate_scores.append({
            "frame": candidate,
            "min_angle_deg": min_angle,
            "mean_jaccard_overlap": mean_overlap,
            "angle_score": angle_score,
            "overlap_score": overlap_score,
            "reliability_score": reliability_score,
            "selection_score": total_score,
        })

    candidate_scores.sort(
        key=lambda x: x["selection_score"],
        reverse=True
    )

    best = candidate_scores[0]

    selected_frames.append(best["frame"])
    remaining_frames.remove(best["frame"])

    selection_log.append({
        "selection_order": len(selected_frames),
        **best
    })

    print(
        f"Vue {len(selected_frames):02d} : "
        f"frame {best['frame']} | "
        f"angle min = {best['min_angle_deg']:.2f}° | "
        f"Jaccard moyen = {best['mean_jaccard_overlap']:.3f} | "
        f"score = {best['selection_score']:.3f}"
    )


# ============================================================
# 9. EXPORT DES RESULTATS
# ============================================================

selection_df = views_df[
    views_df["frame"].isin(selected_frames)
].copy()

selection_df["selection_order"] = (
    selection_df["frame"].map({
        frame: index + 1
        for index, frame in enumerate(selected_frames)
    })
)

selection_df = selection_df.sort_values(
    "selection_order"
)

selection_log_df = pd.DataFrame(selection_log)

views_path = OUTPUT_DIR / "view_camera_positions_77.csv"
pairs_path = OUTPUT_DIR / "view_pair_diversity_77.csv"
selection_path = OUTPUT_DIR / "selected_diverse_views.csv"
log_path = OUTPUT_DIR / "view_selection_log.csv"

views_df.to_csv(views_path, index=False)
pairs_df.to_csv(pairs_path, index=False)
selection_df.to_csv(selection_path, index=False)
selection_log_df.to_csv(log_path, index=False)


# ============================================================
# 10. VISUALISATION 3D
# ============================================================

fig = plt.figure(figsize=(11, 8))
ax = fig.add_subplot(111, projection="3d")

# Toutes les caméras fiables
ax.scatter(
    views_df["camera_x"],
    views_df["camera_y"],
    views_df["camera_z"],
    s=25,
    alpha=0.35,
    label="77 reliable cameras"
)

# Caméras sélectionnées
ax.scatter(
    selection_df["camera_x"],
    selection_df["camera_y"],
    selection_df["camera_z"],
    s=100,
    marker="o",
    label="Selected cameras"
)

# Centre objet
ax.scatter(
    object_center[0],
    object_center[1],
    object_center[2],
    marker="*",
    s=250,
    label="Object center"
)

for _, row in selection_df.iterrows():

    ax.text(
        row["camera_x"],
        row["camera_y"],
        row["camera_z"],
        f"F{int(row['frame'])}"
    )

ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_zlabel("Z")

ax.set_title("Reliable and Selected Camera Positions - MOTOR")

ax.legend()
plt.tight_layout()

camera_plot_path = OUTPUT_DIR / "selected_camera_positions_3d.png"

plt.savefig(camera_plot_path, dpi=160)
plt.close()


# ============================================================
# 11. MATRICE ANGULAIRE DES VUES SELECTIONNEES
# ============================================================

n = len(selected_frames)

angle_matrix = np.zeros((n, n))
overlap_matrix = np.zeros((n, n))

for i, frame_a in enumerate(selected_frames):

    for j, frame_b in enumerate(selected_frames):

        if i == j:
            angle_matrix[i, j] = 0
            overlap_matrix[i, j] = 1
            continue

        pair = pair_lookup[(frame_a, frame_b)]

        angle_matrix[i, j] = pair["viewing_angle_deg"]
        overlap_matrix[i, j] = pair["jaccard_overlap"]


fig, axes = plt.subplots(1, 2, figsize=(15, 6))

im1 = axes[0].imshow(
    angle_matrix,
    interpolation="nearest"
)

axes[0].set_title("Angular distance (degrees)")
axes[0].set_xlabel("Selected view")
axes[0].set_ylabel("Selected view")
axes[0].set_xticks(range(n))
axes[0].set_yticks(range(n))
axes[0].set_xticklabels(selected_frames, rotation=45)
axes[0].set_yticklabels(selected_frames)

fig.colorbar(im1, ax=axes[0])


im2 = axes[1].imshow(
    overlap_matrix,
    interpolation="nearest",
    vmin=0,
    vmax=1
)

axes[1].set_title("Jaccard overlap")
axes[1].set_xlabel("Selected view")
axes[1].set_ylabel("Selected view")
axes[1].set_xticks(range(n))
axes[1].set_yticks(range(n))
axes[1].set_xticklabels(selected_frames, rotation=45)
axes[1].set_yticklabels(selected_frames)

fig.colorbar(im2, ax=axes[1])

plt.tight_layout()

matrix_plot_path = OUTPUT_DIR / "selected_view_matrices.png"

plt.savefig(matrix_plot_path, dpi=160)
plt.close()


# ============================================================
# 12. RESUME FINAL
# ============================================================

selected_pairs = [
    pair_lookup[(a, b)]
    for a, b in combinations(selected_frames, 2)
]

selected_angles = [
    pair["viewing_angle_deg"]
    for pair in selected_pairs
]

selected_overlaps = [
    pair["jaccard_overlap"]
    for pair in selected_pairs
]

print("\n" + "=" * 70)
print("SELECTION FINALE DES VUES")
print("=" * 70)

print("\nFrames sélectionnées :")
print(selected_frames)

print("\nDétails des vues sélectionnées :")
print(
    selection_df[
        [
            "selection_order",
            "frame",
            "azimuth_deg",
            "elevation_deg",
            "coverage",
            "mae",
            "correlation",
            "reliability_score"
        ]
    ].round(4).to_string(index=False)
)

print("\n" + "=" * 70)
print("DIVERSITE DES VUES SELECTIONNEES")
print("=" * 70)

if selected_angles:
    print(
        "Angle minimal entre deux vues :",
        f"{min(selected_angles):.2f}°"
    )

    print(
        "Angle moyen entre les vues :",
        f"{np.mean(selected_angles):.2f}°"
    )

    print(
        "Angle maximal entre les vues :",
        f"{max(selected_angles):.2f}°"
    )

    print(
        "Jaccard moyen :",
        f"{np.mean(selected_overlaps):.4f}"
    )

    print(
        "Jaccard maximal :",
        f"{max(selected_overlaps):.4f}"
    )

print("\nNombre de vues retenues :", len(selected_frames))

if len(selected_frames) < MIN_VIEWS:
    print(
        "ATTENTION : moins de 8 vues ont été sélectionnées."
    )

print("\nFichiers créés :")
print(views_path)
print(pairs_path)
print(selection_path)
print(log_path)
print(camera_plot_path)
print(matrix_plot_path)


# ============================================================
# 13. EXPORT DES IMAGES RGB SELECTIONNEES
# ============================================================

from PIL import Image, ImageDraw

RGB_OUTPUT_DIR = OUTPUT_DIR / "selected_rgb_views"
RGB_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("\nExport des images RGB sélectionnées...")

for frame_number in selected_frames:

    frame = dataset[(SEQUENCE_NAME, frame_number)]

    rgb = to_numpy(frame.image_rgb)

    # Conversion éventuelle en HWC
    if rgb.ndim == 4:
        rgb = rgb[0]

    if rgb.ndim == 3 and rgb.shape[0] in (1, 3, 4):
        rgb = np.transpose(rgb, (1, 2, 0))

    rgb = np.nan_to_num(rgb)

    if rgb.max() <= 1.0:
        rgb = rgb * 255.0

    rgb = np.clip(rgb, 0, 255).astype(np.uint8)

    if rgb.shape[-1] == 1:
        rgb = np.repeat(rgb, 3, axis=-1)

    image = Image.fromarray(rgb[:, :, :3])

    image.save(
        RGB_OUTPUT_DIR / f"frame_{frame_number:03d}.png"
    )

    print(f"Frame {frame_number} exportée")

print("\nImages enregistrées dans :", RGB_OUTPUT_DIR)

print("\nAnalyse terminée.")

