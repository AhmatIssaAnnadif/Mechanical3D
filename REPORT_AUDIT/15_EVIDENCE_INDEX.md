# Index des preuves

Tous les chemins d’origine sont relatifs à la racine Mechanical3D. Le périmètre récursif inclut les médias, dépendances de l’environnement virtuel et métadonnées Git. L’inspection est graduée. Les fichiers volumineux, dépendances installées et objets Git sont principalement inventoriés par métadonnées. Les sources Python sont indexées par AST, les notebooks par cellules, les rapports retenus par parsing JSON, les checkpoints par conteneur et SHA-256, et les journaux des runs par lecture des métriques. Aucune affirmation de relecture manuelle de chaque fichier ni de vérification cryptographique exhaustive des jeux bruts.

| Preuve | Contenu |
|---|---|
| [inventory_summary.json](evidence/inventory_summary.json) | Nombre de fichiers récursifs, ventilé par zone et méthode. |
| [project_file_inventory.csv](evidence/project_file_inventory.csv) | Inventaire de travail hors médias bruts, objets Git et environnement virtuel. |
| [source_symbols.csv](evidence/source_symbols.csv) | Sources, imports, classes, méthodes et notes de notebooks. |
| [git_history.txt](evidence/git_history.txt) | Commits locaux, état du working tree et HEAD de deux dépôts amont. |
| [dataset_statistics.json](dataset_statistics.json) | Agrégations indépendantes des manifests, hachages et présence média vérifiée par chemin. |
| [model_statistics.json](model_statistics.json) | Tenseurs de paramètres et comptes par module. |
| [checkpoints.json](evidence/checkpoints.json) | Inventaire, tailles, SHA-256 et correspondance avec les logs quand disponible. |
| [run_crosschecks.json](evidence/run_crosschecks.json) | Comparaison provenance/source, checkpoints, métriques par triplet, historiques et fenêtres. |
| [report_catalog.json](evidence/report_catalog.json) | Index des rapports, champs scalaires, provenance par hash. |
| [experiments.csv](experiments.csv) | Inventaire des expériences et statuts déclarés. |
| [training_metrics.csv](training_metrics.csv) | Séries extraites des historiques, avec le split de chaque mesure. |
| [visual_catalog.json](evidence/visual_catalog.json) | Inventaire des ressources visuelles hors médias bruts et environnement virtuel. |
| [Figures](14_FIGURE_INDEX.md) | Copies, extractions fidèles, graphiques reconstruits et limites. |
| `evidence/selected/` | Instantanés des smokes, configs et résumés d’époque. |
| [recalculate.py](evidence/recalculate.py) | Calculs en lecture seule du workspace, sorties limitées au dossier d’audit. |

Les audits de tenseurs et de références datent de la préparation. Les recalculs du présent audit vérifient les index, la cohérence des traces et la présence des médias vérifiés par chemin. Un résultat enregistré reste distinct d’une réexécution. Tous les artefacts remis demeurent dans `REPORT_AUDIT/`.
