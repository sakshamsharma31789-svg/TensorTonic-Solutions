import torch

def vae_decoder(z: torch.Tensor, W_dec: torch.Tensor, b_dec: torch.Tensor) -> torch.Tensor:
    """
    Returns the reconstruction with shape (B, D) and the dtype of z.
    """
    xcap = torch.sigmoid(z@W_dec + b_dec)
    return xcap
    pass
