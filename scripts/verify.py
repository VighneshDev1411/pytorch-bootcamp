import torch, platform, sys
print("Python:", sys.version)
print("PyTorch:", torch.__version__)
print("OS:", platform.platform())

cuda = torch.cuda.is_available()
mps  = torch.backends.mps.is_available() if hasattr(torch.backends, "mps") else False
print("CUDA available:", cuda)
print("MPS available:", mps)

x = torch.rand(3,3)
device = "cuda" if cuda else ("mps" if mps else "cpu")
x = x.to(device)
print("Tensor device:", x.device)
print("OK! Your setup works.")

