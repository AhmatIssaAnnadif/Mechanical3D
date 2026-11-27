
import os
import h5py
import numpy as np

sequences = [
    (
        "MOTOR",
        r"..\data\uco3d_debug\vehicle_parts_and_miscellaneous\motor\20-38390-68010"
    ),
    (
        "FUNNEL",
        r"..\data\uco3d_debug\tools\funnel\156-6699-92799"
    )
]

for name, folder in sequences:
    path = os.path.join(folder, "depth_maps.h5")

    print("\n" + "=" * 65)
    print("SEQUENCE:", name)
    print("=" * 65)

    with h5py.File(path, "r") as f:
        keys = sorted(f.keys(), key=lambda x: int(x))

        print("Nombre de cartes:", len(keys))
        print("Première clé:", keys[0])
        print("Dernière clé:", keys[-1])

        for key in [keys[0], keys[1], keys[len(keys)//2], keys[-1]]:
            depth = f[key][:]

            valid = np.isfinite(depth) & (depth > 0)
            values = depth[valid]

            print("\nCarte:", key)
            print("Shape:", depth.shape)
            print("Dtype:", depth.dtype)
            print("Valeurs valides:", np.count_nonzero(valid))
            print("Pourcentage valide:", round(valid.mean() * 100, 2), "%")

            if values.size > 0:
                print("Min:", float(values.min()))
                print("Max:", float(values.max()))
                print("Moyenne:", float(values.mean()))
                print("Médiane:", float(np.median(values)))
            else:
                print("Aucune valeur de profondeur valide.")
