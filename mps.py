import torch

if torch.mps.is_available():
    print("Ok")
