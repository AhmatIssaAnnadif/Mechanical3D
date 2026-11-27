
import torch

print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("CUDA version:", torch.version.cuda)

    vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print("VRAM:", round(vram, 2), "GB")

    # GPU matrix multiplication test
    x = torch.randn(3000, 3000, device="cuda")
    y = torch.randn(3000, 3000, device="cuda")

    z = torch.matmul(x, y)

    torch.cuda.synchronize()

    print("Matrix multiplication:", z.shape)
    print("GPU test: SUCCESS")

else:
    print("GPU test: FAILED")
