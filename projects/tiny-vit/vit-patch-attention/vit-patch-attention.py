import torch


def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> tuple:
    """
    Returns (output, weights): output (B, H, N, d) and attention weights (B, H, N, N).
    """
    score = (q@k.transpose(-2,-1))/q.shape[-1]**0.5
    softmax = torch.softmax(score,dim =-1)
    Output = softmax@v
    return (Output,softmax)
    pass
