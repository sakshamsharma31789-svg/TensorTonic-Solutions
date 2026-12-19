import torch

def compute_ddpm_loss(epsilon: torch.Tensor, epsilon_pred: torch.Tensor) -> torch.Tensor:
    """
    Returns the mean DDPM noise-prediction loss as a 0-dimensional tensor with the dtype of epsilon, or as a Python float.
    """
    return torch.mean((epsilon-epsilon_pred)**2)
    pass
