# Audit technique Mechanical3D — 13 décembre 2026

Projet **Akıllı Telefon Görüntülerinden Mekanik Parçaların 3B Modellenmesi: Boyutsal Hata Tahmini ve Aktif Bakış Açısı Seçimi**.

Deux releases de données sont gelées. uCO3D fournit 3 372 triplets Train, 449 Validation et 397 Test. Skoltech3D fournit 2 000 triplets répartis sur 20 scènes, réservés à l’évaluation externe. Les comptes proviennent des manifests et les splits uCO3D sont disjoints par identifiant de séquence.

MechanicalMVS V1 dispose de 40 241 paramètres entraînables. Le run uCO3D du 3 décembre a terminé les trois époques configurées, avec 5 058 mises à jour. L’AbsRel macro de validation passe de 0,129758 à 0,065855, contre 0,127806 pour la baseline uniforme. La couverture de la cible est de 98,8413 %. Les références uCO3D sont des pseudo-profondeurs en unités de scène. Le résultat établit un gain en validation dans ce protocole. Les résultats du Test uCO3D, de l’évaluation Skoltech3D et de la métrologie restent indisponibles.

Le fine-tuning d’une architecture préentraînée distincte est techniquement plausible avec un adaptateur caméra, images, profondeur et masques. Le transfert direct dans V1 reste sans correspondance de poids démontrée. Voir [résultats](10_ACTUAL_RESULTS.md), [compatibilité](11_FINETUNING_COMPATIBILITY.md) et [inventaire des preuves](15_EVIDENCE_INDEX.md).
