import torch

# Check if CUDA is available
cuda_available = torch.cuda.is_available()
print(f"CUDA Available: {cuda_available}")

# If CUDA is available, print details about the GPU
if cuda_available:
    print(f"Number of GPUs available: {torch.cuda.device_count()}")
    print(f"GPU Name: {torch.cuda.get_device_name(0)}")
    print(f"PyTorch's compiled CUDA version: {torch.version.cuda}")
else:
    print("CUDA is not available. PyTorch will use the CPU.")