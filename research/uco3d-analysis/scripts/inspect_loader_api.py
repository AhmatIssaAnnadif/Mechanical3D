
import inspect
from uco3d import UCO3DDataset

print("=== CONSTRUCTEUR DU DATASET ===")
print(inspect.signature(UCO3DDataset))

print("\n=== METHODE __getitem__ ===")
print(inspect.getsource(UCO3DDataset.__getitem__))

print("\n=== METHODES DISPONIBLES ===")
for name in dir(UCO3DDataset):
    if not name.startswith("_"):
        print(name)
