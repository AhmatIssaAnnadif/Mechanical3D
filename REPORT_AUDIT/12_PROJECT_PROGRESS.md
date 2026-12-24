# État d’avancement réel

| Étape | Travail réalisé | Statut | Preuve | Résultat | Limitation | Travail restant |
|---|---|---|---|---|---|---|
| Aşama 1, préparation uCO3D | Acquisition, split, crop, triplets, bornes et gel | COMPLETED | `outputs/mechanical_mvs_uco3d_release_v1/` | 4 218 triplets | Pseudo-Z et tri lié au dataset | Comparer variantes à budget égal |
| Aşama 1, Skoltech externe | Acquisition, pistes, ROI et gel | COMPLETED | `outputs/skoltech3d_preflight_v1/skoltech3d_release_v1/` | 2 000 triplets | Scanner et poses cohérents en interne | Prédictions externes |
| Lecteurs et conventions | Audits CPU des tenseurs, cibles séparées | TESTED | `outputs/mechanical_mvs_tensor_audit_v1/`, audits Skoltech | Batches vérifiés historiquement | Windows worker 0 | Profilage charge disque |
| Aşama 2, MechanicalMVS V1 | CNN/plane sweep/volume/decoder et diagnostics | TESTED | `tests/`, `outputs/mechanical_mvs_core_v1/*smoke.json` | 40 241 paramètres | Branches CUDA selon environnement | Repère de version Git reproductible |
| Loss/optimiseur/reprise | AdamW AMP et checkpoint | TESTED | `trainer_smoke`, `train_synthetic_v1` | Checkpoints et courte optimisation | Reprise formelle en fin d’époque | Reproductibilité en répétitions |
| Surapprentissage | 4 triplets répétés | EXPERIMENTALLY VALIDATED | `overfit_v1/*/report.json` | Gate technique atteint | Réutilisation du Train | Aucune inférence de généralisation |
| Run V1 complet | Train et validation sur trois époques | EXPERIMENTALLY VALIDATED | `train_v1/*/report.json` | AbsRel val 0,065855 | Évaluation interne pseudo-depth | Répétitions et test |
| Fine-tuning | Audit du contrat | IN PROGRESS | [compatibilité](11_FINETUNING_COMPATIBILITY.md) | Adaptateur plausible | Candidat et ressources à vérifier | Étude et expériences |
| Test uCO3D | Entrées préparées, métriques du réseau indisponibles | NOT VERIFIED | `mechanical_mvs_dataset_v2.py`, `train_v1/*/report.json` | 397 entrées | Cibles non ouvertes par le run | Évaluation prévue |
| Test Skoltech3D | Références auditées, résultats du réseau indisponibles | NOT VERIFIED | `skoltech3d_mvs_dataset.py`, `train_v1/*/report.json` | 2 000 entrées | Périmètre scanner spécifique | Mesure externe après sélection |
| Galerie | Préparation à partir des vrais échantillons | IMPLEMENTED | `scripts/preview_datasets.py`, `outputs/dataset_demo/dataset_gallery.html` | Images récupérées | Galerie et audit qualitatif | Sorties d’inférence à conserver lors du test |
| Fusion/mesure/erreur/NBV | Responsabilités tracées dans architecture | PLANNED | `documentation/ARCHITECTURE.md` | Protocole conceptuel | Échelle et captures physiques à établir | Fusion, dimension, références et subset-only |
| Plateforme SaaS | Objectif futur | PLANNED | `README.md` | Indisponible | Hors expérience V1 | Architecture applicative |
