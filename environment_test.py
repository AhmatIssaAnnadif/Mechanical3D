
import torch
import numpy as np
import cv2
import scipy
import matplotlib
import pandas as pd
import sklearn

print("===== MECHANICAL3D ENVIRONMENT =====")

print("PyTorch:", torch.__version__)
print("GPU:", torch.cuda.get_device_name(0))
print("NumPy:", np.__version__)
print("OpenCV:", cv2.__version__)
print("SciPy:", scipy.__version__)
print("Pandas:", pd.__version__)
print("Scikit-learn:", sklearn.__version__)

print("\nAll libraries imported successfully!")
