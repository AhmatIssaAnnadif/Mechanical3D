# Entraînement et reprise

~~~mermaid
flowchart TD
  A["Config + hashes release, loader, losses, code"] --> B["Seed 2026, poids aléatoires"]
  B --> Z["Époque 0 : validation FP32"]
  Z --> L["Train mélangé, lot 1, accumulation 2"]
  L --> M["Forward ref + forwards sources"]
  M --> T["Loss supervisée + 0,1 géométrie + 0,01 lissage"]
  T --> U["Unscale, moyenne batches valides, clip, AdamW"]
  U --> V["Validation FP32 + baseline uniforme"]
  V --> C["Journal et checkpoint atomiques en fin d'époque"]
  C -->|suite ou reprise| L
~~~

`Trainer` utilise AdamW, lr 3×10⁻⁴ constant, weight decay 10⁻⁴, clip norme globale 1. Aucun scheduler configuré. Init Conv2D/3D PyTorch par défaut et GN affine, aucun préentraîné. Seed Torch 2026 et permutations `random.Random(seed+epoch)`. FP16 CUDA par défaut avec GradScaler initial 1024, option FP32, fallback CPU. Géométrie et la plupart des réductions sensibles en FP32, paramètres en FP32. Les métriques de validation sont évaluées sans autocast ni PyTorch autograd. Sources `configs/train_v1.json`, `scripts/train_mvs.py`, `src/mechanical3d/training/trainer.py`.

- Supervisée, Smooth L1 β=0,1 de (z−y)/y, sur la pleine grille et pondérée par confiance × in-range × validité prédiction. Réduction par somme de poids.
- Géométrie, Smooth L1 β=0,1 de log(Z reprojeté)−log(Z échantillonné), sur grille native, par permutation de chaque source en référence. Les plans de source dérivent du frustum ref, avec plancher à 5 % de near, marge et invalidation des frustums non éligibles. Les deux prédictions reçoivent des gradients. La cohérence ignore les occlusions.
- Lissage, inverse Z natif normalisé par la moyenne valide, différences absolues sur adjacences valides, poids exp(−10×gradient RGB moyen) et dénominateur nombre de voisins valides. Source `training/losses.py`.

Accumulation de deux microbatches avec moyenne effective des batches acceptés après unscale. Les lots sans support supervisé sont journalisés et ignorés. Un overflow AMP annule le step. FP32 non fini, gradient manquant et paramètres non finis déclenchent une erreur. Les gradients sont nettoyés en sortie de fenêtre. Le pic CUDA est mesuré avec max_memory_allocated/reserved par fenêtre. Ces statistiques PyTorch excluent certaines mémoires du pilote et ne mesurent pas le taux d’utilisation GPU.

Après chaque époque, dossier staging, métriques par triplet, checkpoint atomique puis promotion du dossier. Contrôle de continuité, SHA-256 et provenance en reprise, restauration modèle/optimiseur/scaler, compteurs et RNG torch CPU/CUDA. `weights_only=True` pour la reprise. Les dossiers pending restent sur disque après interruption. Reprise uniquement en fin d’époque dans train V1. Exemple de risque, crash après rename avant réécriture de history, le chemin de reprise vérifie les dossiers effectivement engagés. Validation avec macro métriques sur l’intersection support/cible et hash stable de masques. Déterminisme binaire CUDA non garanti.
