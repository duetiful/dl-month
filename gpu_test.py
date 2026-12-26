import torch

# System information
print("PyTorch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("CUDA version:", torch.version.cuda)

if torch.cuda.is_available():

    print("GPU:", torch.cuda.get_device_name(0))

    memory = torch.cuda.get_device_properties(0).total_memory
    print("GPU memory:", round(memory / 1024**3, 2), "GB")

    # Create two matrices directly on the GPU
    A = torch.randn(1000, 1000, device="cuda")
    B = torch.randn(1000, 1000, device="cuda")

    # Matrix multiplication
    C = A @ B

    print("Result shape:", C.shape)
    print("Computation device:", C.device)
    print("Sample result:", C[0, 0].item())

    print("GPU computation successful!")

else:
    print("GPU unavailable")