# Résultats vérifiés

Run `outputs/mechanical_mvs_core_v1/train_v1/20261203T171643_588694Z/`, démarré le 3 décembre 2026 à 17:16:43 UTC. Extended All 3 372 Train et 449 Validation uCO3D, CUDA AMP, 3 époques configurées avec validation initiale et validation après chaque époque. 1 686 fenêtres et mises à jour par époque, 10 116 microbatches acceptés sur le run, zéro vide et zéro overflow.

| Époque | Updates cumulées | AbsRel val | RMSE relatif val | δ < 1,25 | Loss Train moyenne | Durée avec validation (s) |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 0,129758 | 0,156227 | 0,847090 | indisponible | 472,13 |
| 1 | 1 686 | 0,073501 | 0,104701 | 0,941727 | 0,027698 | 5 925,99 |
| 2 | 3 372 | 0,066501 | 0,098105 | 0,954263 | 0,020747 | 5 895,21 |
| 3 | 5 058 | 0,065855 | 0,098180 | 0,954232 | 0,019615 | 6 659,10 |

La durée cumulée des quatre phases journalisées est de 18 952,43 s, environ 5 h 16. Pics alloué/réservé 257 970 176 / 291 504 128 octets. Mesure d’utilisation GPU instantanée et profil système indisponibles. L’époque 3 est retenue sur AbsRel Validation. Le RMSE relatif et δ de l’époque 2 sont légèrement meilleurs. Baseline constante AbsRel 0,127806, RMSE relatif 0,153147, δ 0,851394. Elle prédit la profondeur harmonique avec probabilité uniforme sur les plans soutenus.

Couverture de prédiction 5 767 264 / 5 834 872 cibles valides, environ 98,8413 %. Les métriques primaires incluent les cibles hors plage sur l’intersection. En restreignant à la plage, 5 741 179 prédictions comparables et AbsRel 0,064770 à l’époque 3, baseline 0,126411. AbsRel est la moyenne de |z−y|/y par triplet, agrégée en macro sur 449 triplets. Le RMSE relatif donne la racine de la moyenne de ((z−y)/y)² par triplet. Le RMSE d’échelle scène est présent par triplet et n’est pas agrégé dans le résumé.

Les journaux `windows.jsonl`, `validation_samples.json`, `epoch_*/summary.json` et `history.json` sont recoupés dans [run_crosschecks.json](evidence/run_crosschecks.json). Les fichiers de poids ont été vérifiés par SHA-256 sans charger les poids d’entraînement. [training_metrics.csv](training_metrics.csv) conserve les valeurs complètes. Les résultats indépendants, reconstruction 3D, calibration d’incertitude et erreurs dimensionnelles restent indisponibles.
