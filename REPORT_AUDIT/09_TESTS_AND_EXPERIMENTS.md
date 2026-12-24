# Vérifications, tests et expériences

Les suites sous `tests/` sont inventoriées dans [source_symbols.csv](evidence/source_symbols.csv). L’audit consultait les traces existantes et a instancié le réseau sur CPU pour compter ses paramètres. Les tests qui optimisent les poids ont été laissés à leurs résultats historiques.

| Périmètre | Vérifications couvertes | Trace |
|---|---|---|
| Caméras historiques | Projections, centre caméra, alignement 3D, Z-buffer, visibilité, variante de calibration, diagnostics MOTOR | `research/uco3d-analysis/{scripts,results}/` et `outputs/uco3d_{distortion,depth_domain}*report*.json` |
| Warping et intrinsics | Projection connue, resize, limites, gradients nuls des supports invalides, CPU/CUDA conditionnels | `tests/test_plane_sweep.py`, `outputs/mechanical_mvs_core_v1/plane_sweep_smoke.json` |
| Réseau | CNN, agrégation, régularisation, décodage, incertitude, masque vide, permutation, gradients, pleine résolution, AMP CPU/CUDA selon composant | `tests/test_{feature_extractor,cost_volume,cost_regularizer,depth_decoder,uncertainty,mvs}.py` et smokes homologues |
| Objectif | Valeurs de référence, gradients et comparaisons CPU/CUDA/AMP | `tests/test_losses.py`, `outputs/mechanical_mvs_core_v1/losses_smoke.json` |
| Trainer | Fenêtres partielles/vides, FP32/AMP, reprise et comparaison des poids | `tests/test_trainer.py`, `outputs/mechanical_mvs_core_v1/trainer_smoke/*/report.json` |
| Entrypoints | Métriques vides, in-range, hash checkpoint, historique et staging | `tests/test_train_mvs.py`, `tests/test_overfit.py` |
| Données | Checks d’intégrité, audit exhaustif des tenseurs, smokes uCO3D et Skoltech, cohérence profondeur/maillage/pose auditée sur 100 vues Skoltech | `outputs/mechanical_mvs_tensor_audit_v1/report.json`, `outputs/mechanical_mvs_dataloader_smoke_v2_extended_all.json`, `outputs/skoltech3d_preflight_v1/{skoltech3d_dataloader_smoke_v1,skoltech3d_tensor_audit_v1,reference_geometry_audit_v1}/report.json` |

[experiments.csv](experiments.csv) et [le catalogue des rapports](evidence/report_catalog.json) recensent les traces structurées, notamment pilotes sparse/foreground, révisions et échecs de sélection. Les statuts de JSON décrivent la portée du script correspondant. Les traces consultées ne fournissent pas un journal d’exécution de chaque méthode de test ou des tentatives jamais enregistrées.

Surapprentissage uCO3D du 3 décembre, quatre triplets Train fixes, 40 répétitions et 80 mises à jour, CUDA AMP, 16,96 s, pic réservé 291 504 128 octets. Le gate diagnostic passe avec −96,54 % de loss supervisée et −83,57 % d’AbsRel, 0,069426 → 0,011406. Baseline uniforme 0,067927 sur ce même sous-ensemble. Aucun split d’évaluation utilisé dans ce diagnostic. Source `outputs/mechanical_mvs_core_v1/overfit_v1/20261203T134248_442971Z/report.json`.

Run synthétique du 3 décembre, deux époques et quatre updates, AbsRel de validation synthétique 0,193268 → 0,117139, baseline 0,176775. Il exerce la chaîne et la sérialisation. Source `outputs/mechanical_mvs_core_v1/train_synthetic_v1/20261203T171227_389332Z/`.

Échecs documentés, voir `outputs/uco3d_mvs_resume_diagnostic.json` pour le hash de script différent au premier index et la vue vide, `outputs/uco3d_mvs_eval_index_v2/test/report.json` pour les exclusions terrain, et les rapports `foreground_fresh_holdout_v1` / `foreground_roi_fallback_v1` pour les limites de propagation à Skoltech et l’emploi de ROI. Les échecs répertoriés concernent les données et les pilotes. Aucun rapport de run V1 complet échoué trouvé dans les répertoires des runs.

## Résultats historiques de préparation

| Expérience | Trace locale | Résultat observé | Interprétation |
|---|---|---|---|
| MOTOR, profondeur Z et portée, calibration inter-images V3 | `archive/asama1_20261203/files/outputs/cross_frame_summary_v3.csv` | 8 frames d’ajustement, 4 retenues. D→Z MAE 0,25320 brute et 0,31994 calibrée. Calibration inverse 1/D→1/Z MAE 0,26268. | Exemple de calibration qui dégrade la MAE. Même séquence et unités de scène. |
| MOTOR, diagnostic 200 vues V2 | `research/uco3d-analysis/results/outputs/depth_diagnostics_200frames_v2/coverage_group_analysis.csv` | 38 frames à 20–25 % de couverture avec MAE moyenne 0,9509, et 70 à 35–40 % avec MAE moyenne 0,4637. | Association descriptive couverture/MAE sur une séquence, sans effet causal établi. |
| Comparaison H1/H2 sur lot pilote | `outputs/uco3d_depth_domain_report_batch_10.json` | 90 vues, 120 paires, 30 comparaisons nuage. IoU médiane des cartes de masque 0,998657. Médiane de séquence multivue 0,0198598 dans chaque variante. | Accord trop proche pour trancher le domaine optique natif, H2 reste provisoire. |
| Foreground Skoltech, holdouts frais | `outputs/skoltech3d_preflight_v1/foreground_fresh_holdout_v1/report.json` | 28 comparaisons sur 14 scènes, 13 passent le gate, yellow_coffee_mill échoue, zéro masque auto approuvé à ce stade. | Holdout intra-scène et annotations RGB approximatives. Conclusion valable pour le pilote foreground. |
| Plane sweep réel | `outputs/mechanical_mvs_core_v1/plane_sweep_smoke.json` | Sur un triplet Base, 24 653 et 22 546 projections valides sur 98 304 pour les sources, gradient L1 non nul. | Projection différentiable et support observé, visibilité et précision de profondeur non mesurées. |
| Reprise du smoke Trainer | `outputs/mechanical_mvs_core_v1/trainer_smoke/20261203T133429_957611Z/report.json` | 2 updates en CUDA AMP. Différence maximale de loss au replay 0, écart de paramètres 1,48×10⁻⁶, gate passé. Temps par fenêtres 3,745 s, 0,330 s puis 0,343 s pour le replay. | Vérification de reprise au seuil du smoke, variation CUDA résiduelle. |

Les dates d’expérience non présentes dans les traces et les durées des expériences historiques sont indisponibles. L’ordre V1/V2/V3 issu des noms de fichiers décrit des itérations, sans datation fine.
