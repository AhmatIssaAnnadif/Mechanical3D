# Compatibilité avec le fine-tuning

Verdict préliminaire. Entraîner un MVS préentraîné dans son architecture native à partir d’un adaptateur uCO3D est faisable en principe. La preuve expérimentale dépend d’un modèle choisi, de ses droits d’utilisation, de ses spécifications de caméra et de ses contraintes mémoire. Le transfert direct des poids vers V1 n’est pas établi. Les convolutions de V1, les GroupNorm, la fusion et le volume 17 canaux imposent des formes et des sémantiques précises. Une correspondance de dimensions seule est insuffisante.

| Contrat V1 vérifié | Adaptation à vérifier par candidat |
|---|---|
| RGB FP32 [B,3,3,192,256] [0,1], référence d’abord, crop par vue, support bool | Normalisation native, format liste/tenseur, nombre de vues attendu, multiples de stride, padding correct et remasquage. |
| K crop par vue, R,t monde→caméra, E homogène et P disponible | Formats par stage, convention de pose, centre du pixel et K selon grille exacte. Vérifier identité et translation simple avant usage. |
| 32 plans inverses et sortie axiale | Si plans linéaires ou cascade locale, dériver near/far et pas dans la convention du candidat, aligner la sortie et ses masques sur le protocole courant. |
| Pseudo-Z H2 Train/Val en unités de scène | Adapter une loss relative et masquée. Appliquer toute normalisation dans la même unité aux Z et t. Définir la politique de supervision par stage et traitement hors plage. |
| Support distinct de foreground et de validité cible | Empêcher padding/cibles invalides de contribuer à la loss, conserver une métrique de couverture et diagnostiquer le support de chaque réseau. |
| Batch 1 / AMP / 2 accumulations sur GPU 8 Go, pic réservé V1 ~278 MiB | Mesurer profils candidat forward/backward. Le coût dépend notamment de B,V,C,D,H,W et des étages, de l’optimiseur et des activations. L’accumulation ne réduit pas le coût du forward d’une vue ou d’un volume donné. |

Réutilisables, adaptateurs et manifests gelés, conversions caméras, logique de crop, tests de projection, loss relative et protocole de métriques. La loss géométrique suppose trois forwards par triplet et une sortie native cohérente pour chaque référence, donc elle demande une vérification spécifique. Le warp et le régulariseur V1 restent pertinents comme référence interne ou ablation, sous réserve de préserver la sémantique du modèle préentraîné.

Protocole proposé pour l’étude ultérieure. Établir une baseline préentraînée sans ajustement sur Validation, puis comparer initialisation préentraînée et aléatoire de la même architecture avec budget et masques appariés. Fixer transformations, hyperparamètres et sélection sur Train/Validation uCO3D. Évaluer ensuite Test uCO3D si les cibles deviennent accessibles selon le protocole et préserver Skoltech3D comme test externe final. Aucune adaptation, sélection de seuil ou exclusion de scène sur Skoltech3D. Rapporter toutes les cibles positives finies au périmètre spatial gelé et la couverture. Si les supports diffèrent, rapporter aussi une intersection commune explicitement.

Sources locales `mechanical_mvs_dataset_v2.py`, `skoltech3d_mvs_dataset.py`, `src/mechanical3d/models/mvs.py`, `scripts/train_mvs.py`. Les contrats de modèles externes et le bénéfice du préentraînement restent à vérifier dans la future étude.
