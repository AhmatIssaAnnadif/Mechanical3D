# Chronologie

| Date | Événement | Preuve |
|---|---|---|
| 27 novembre 2026 | Premier commit de recherche | `8c52fb6` dans `evidence/git_history.txt` |
| Novembre–décembre | Diagnostics MOTOR, reprojections depth/cloud, visibilité et sélection de vues, puis audit et acquisition par lots | `research/uco3d-analysis/scripts/`, `research/uco3d-analysis/results/`, `outputs/uco3d_*report*.json` |
| 3 décembre 2026 | Instantané Git de l’étape 1, données gelées et workspace organisé | `fa12117`, 15:22:30 UTC+3, et `documentation/ARCHITECTURE.md` |
| 3 décembre, 13:34:29 UTC | Smoke Trainer, inclut checkpoints courts | `outputs/mechanical_mvs_core_v1/trainer_smoke/20261203T133429_957611Z/` |
| 3 décembre, 13:42:48 UTC | Surapprentissage sur quatre triplets | `outputs/mechanical_mvs_core_v1/overfit_v1/20261203T134248_442971Z/` |
| 3 décembre, 17:12:27 UTC | Run synthétique, 2 époques | `outputs/mechanical_mvs_core_v1/train_synthetic_v1/20261203T171227_389332Z/` |
| 3 décembre, 17:16:43 UTC | Début du run uCO3D, 3 époques après validation initiale | `outputs/mechanical_mvs_core_v1/train_v1/20261203T171643_588694Z/` |

Les index uCO3D V1/V2, les variantes de données et les versions de format de checkpoint désignent des évolutions distinctes. Une seule architecture MechanicalMVS complète identifiable, V1. Le développement des composants figure dans le working tree non suivi et dans les hashes des rapports, ce qui limite l’attribution à une date ou un commit par composant. Les étapes futures dans [l’état d’avancement](12_PROJECT_PROGRESS.md) suivent le découpage architectural disponible. Un calendrier signé avec échéances et dépendances reste indisponible.
