# Préparation et DataLoader

~~~mermaid
flowchart LR
  U["uCO3D : vidéos RGB/masques, SQLite, HDF5, PLY"] --> Q["Triage, split par séquence, index"]
  Q --> T["Train : H2, cycles, pondération"]
  Q --> V["Val : cible de référence / Test : entrées"]
  T --> R["Crop 256 × 192, K corrigé, 32 plans"]
  V --> R
  S["Skoltech3D : RGB, poses, pistes, ROI"] --> K["Triplets et bornes gelés"]
  K --> R
  Z["Profondeur scanner"] --> X["Lecteur d'évaluation séparé"]
  R --> M["Six tenseurs du réseau"]
~~~

uCO3D charge des frames depuis vidéos avec alignment officiel, deux lectures Train raw et rectifiée, et callbacks de distorsion pour H2. A partir du foreground > 0,5 intersecté au support, le crop est centré sur le rectangle d’objet, avec 20 % de contexte total et facteur d’échelle plafonné à 2. L’interpolation RGB est bilinéaire et les cibles, masques et support utilisent nearest. Le padding est nul. Le crop agit sur K, tandis que les valeurs de Z gardent leur unité. Train valide l’identité des entrées par comparaison avec le chemin sans profondeur et reproduit les pixels de confiance du manifeste. Le support colorimétrique peut contenir du fond. Sources `prepare_uco3d_mvs_geometry.py:51`, `prepare_uco3d_mvs_triplets.py:36`, `mechanical_mvs_dataset_v2.py:204`.

Val active éventuellement un lecteur de cibles réservé aux références. Les pixels valides exigent profondeur finie positive, masque valide, foreground et support, et sont conservés hors plage pour la métrique primaire. Test expose les entrées seulement. PLY et Gaussian splats sont désactivés au chargement des batches. Les sous-ensembles SQLite temporaires sont propres à chaque origine. Loader uCO3D limite `num_workers=0`. Batch 1 pour train V1 et batch 2 dans l’audit des tenseurs uCO3D.

Skoltech3D part de 2368 × 1952, resize du crop vers 256 × 192 avec letterbox et RGB [0,1]. Downsample RGB INTER_AREA, sinon bilinéaire. Le masque consultatif demi-résolution est interpolé par sélection nearest, la ROI seule copie le support. RGB conservé intégralement dans le crop. Les cibles scanner utilisent la même grille par centres de pixels, valeurs positives finies, zéro sentinelle et masque in-range séparé. Pas de censure par silhouette ou plage pour l’évaluation primaire. Sources `skoltech3d_mvs_dataset.py:30`, `:65`, `:109`.

Séparer `foreground` (indication d’objet), `image_support` (canvas réel), `valid_mask` (cible) et `in_range_mask`. La supervision Train multiplie le poids H2 par le masque in-range. Les deux loaders exposent la provenance et les matrices P/E en plus des six tenseurs consommés par V1.
