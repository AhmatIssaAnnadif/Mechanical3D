# MechanicalMVS V1

~~~mermaid
flowchart LR
  I["RGB B,V,3,192,256 + support"] --> C["CNN partagée : demi 16 / quart 24 / huitième 32"]
  C --> F["Fusion 72 → 24 → 16, grille 48 × 64"]
  G["K, R, t, 32 plans"] --> W["Plane sweep bilinéaire FP32"]
  F --> W --> A["Moyenne des écarts carrés + fraction de sources"]
  A --> R["Conv3D masquées 17 → 8 → 8 → 8 → 1"]
  R --> P["Softmax masqué et profondeur harmonique"]
  P --> U["Entropie, pic, dispersion, support"]
  P --> L["Réplication ×4 + support de référence"]
  U --> L
~~~

Interface `MechanicalMVS.forward(images, intrinsics, rotations, translations, depth_values, image_support)`. B batch, V vues (V ≥2), H et W multiples de 8, référence indice 0. Les images sont FP32 [B,V,3,H,W], K/R FP32 [B,V,3,3], t FP32 [B,V,3], Z FP32 [B,D], support bool [B,V,1,H,W]. Sortie `MVSOutput` avec profondeur et inverse, validité, `native` et diagnostics natifs/pleine grille. Les 40 241 paramètres ont été vérifiés en instanciant le modèle CPU et en comptant chaque tenseur entraînable. Détail exact dans [model_statistics.json](model_statistics.json).

| Étape | Opération et tenseurs | Paramètres | Source / test |
|---|---|---:|---|
| CNN partagée | Replie B,V. Average pool 2×2 par étage puis deux Conv2D 3×3 sans biais, GroupNorm 4 groupes, SiLU. Canaux 3→16→16, 16→24→24, 24→32→32 sur grilles 96×128, 48×64, 24×32. Pool demi et bilinéaire huitième vers quart, concat 72, Conv1×1 72→24 puis Conv3×3 24→16 avec les mêmes GN/SiLU. Support de pool bool vrai uniquement si toute la cellule est valide. K est redimensionné pour chaque niveau. | 33 056 | `models/feature_extractor.py` / `test_feature_extractor.py` |
| Plane sweep | Un warp par source, [B,16,D,h,w] et bool [B,1,D,h,w]. Support des footprints, math en [caméra](05_CAMERA_GEOMETRY.md). | 0 | `geometry/plane_sweep.py` / `test_plane_sweep.py` |
| Agrégation | Pour chaque canal, Σ_j m_j(fwarp_j−fref)²/max(1,Σ_j m_j). Concatène Σ_j m_j/(V−1), volume FP32 [B,17,D,h,w]. Conserve `source_count` int32 et `valid=count>0`. Agrégation symétrique par sources, poids égaux. | 0 | `models/cost_volume.py` / `test_cost_volume.py` |
| Régularisation | Conv3D 3×3×3, padding 1, sans biais, GN4, SiLU. Stem 17→8, deux blocs résiduels 8→8, tête 1×1×1 8→1 avec biais. Remasque entrées et activations, aucune réduction de résolution. Les zéros participent aux statistiques GN. | 7 185 | `models/cost_regularizer.py` / `test_cost_regularizer.py` |
| Décodage | Logits FP32 [B,1,D,h,w], softmax sur D avec masquage à −∞ et traitement des colonnes vides. q=Σ p_i/Z_i, profondeur =1/q. Sortie Z, q et valid de forme [B,1,h,w]. Probabilités et support hypothèses [B,1,D,h,w]. | 0 | `models/depth_decoder.py` / `test_depth_decoder.py` |
| Diagnostics | H(p)/log n (0 si n<2), max p_i, std(Z)/E[Z], E[source_count]/(V−1), n/D, n, singleton et valid. FP32 [B,1,h,w]. Le pic est un diagnostic non calibré, comme la dispersion. | 0 | `models/uncertainty.py` / `test_uncertainty.py` |
| Sortie pleine grille | Copie de chaque prédiction sur une cellule 4×4 et intersection avec support pleine résolution ref. Z et diagnostics à zéro aux pixels invalides. | 0 | `models/mvs.py` / `test_mvs.py` |

Les chemins modèle sont relatifs à `src/mechanical3d/`, les tests à `tests/`. Les niveaux demi/quart/huitième alimentent la fusion et restent exposés par le CNN. Seul le niveau fusionné alimente le volume. La cohérence géométrique appartient à la loss, pas au forward d’inférence. Les Z-buffer et calibrations reproductibles historiques sous `research/uco3d-analysis/` servent à l’analyse de données. `training/__init__ (1).py` est un doublon nominal sans import normal. L’utilisation de poids préentraînés, la fusion de profondeurs en maillage, la calibration d’incertitude et la NBV n’ont pas d’implémentation intégrée dans V1.
