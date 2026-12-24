# Inventaire du projet

| Zone | Rôle et preuves |
|---|---|
| Racine | Acquisition `download_*`, qualité `audit_*`, sélection/gel `filter_*` et `freeze_*`, préparation géométrique `prepare_*`, index `build_*`, bornes `estimate_*`, intégration des variantes `merge_uco3d_train_extended_v2.py`, lecteurs `mechanical_mvs_dataset_v2.py` et `skoltech3d_mvs_dataset.py`. |
| src/mechanical3d | `geometry/plane_sweep.py` pour projection et intrinsics. `models/` pour le réseau. `training/losses.py`, `trainer.py`, `overfit.py` pour objectifs, optimisation et diagnostic. |
| scripts | Préparation du workspace, galerie et entrypoints de smoke, overfit et entraînement complet. |
| configs et tests | Trois configs V1. Tests unitaires par composant et tests d’intégration. |
| data | Médias uCO3D Train et Debug, métadonnées SQLite, acquisition Skoltech3D. Les inventaires de présence vérifient les objets sur disque sans les copier. |
| outputs | Index, releases, audits RGB/caméra/foreground/profondeur, smokes, gallery HTML, logs et checkpoints. |
| research/uco3d-analysis | Exploration MOTOR, caméra, géométrie, reprojection, visibilité, comparaison depth/cloud et diversité de vue. |
| research/sk3d_data, uco3d | Dépendances amont avec historique Git autonome et examples Skoltech d’images et de profondeur dans deux notebooks. |
| archive | Gel de travaux historiques et journal de migration `archive/asama1_20261203/`. |
| models, experiments, notebooks | Répertoires d’organisation. Les checkpoints et principales exécutions sont sous `outputs/`. |

Environnement courant observé sous Windows PowerShell, Python 3.11.9, NVIDIA GeForce RTX 4060 Laptop GPU, 8 188 MiB, pilote 610.91. Le run conserve sa propre provenance. `requirements.txt` épingle PyTorch 2.14.1+cu130, torchvision, NumPy, OpenCV, h5py, SciPy, pandas, scikit-learn, Matplotlib, Pillow et TensorBoard. Le packaging setuptools dans `pyproject.toml` affiche 0.1.0 et laisse les dépendances d’exécution hors métadonnées du paquet. SQLite sert aux index, HDF5 aux profondeurs uCO3D, PLY aux nuages, JSON/CSV/JSONL aux traces. La présence d’une bibliothèque dans requirements ne démontre pas son usage par le run.

Le catalogue [source_symbols.csv](evidence/source_symbols.csv) décrit les fichiers Python, imports, symboles, méthodes et lignes, ainsi que les cellules initiales des notebooks. Le [bilan de couverture](evidence/inventory_summary.json) différencie inventaire récursif et lecture structurée.
