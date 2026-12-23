import math
import torch

def positional_encoding(seq_length: int, d_model: int) -> torch.Tensor:
    pos = torch.arange(seq_length, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
    angles = pos * div
    pe = torch.zeros(seq_length, d_model, dtype=torch.float32)
    pe[:, 0::2] = torch.sin(angles)
    pe[:, 1::2] = torch.cos(angles)
    return pe