import torch

def squared_error_loss_gradients(predictions: torch.Tensor, targets: torch.Tensor) -> tuple:
    """
    Returns a scalar loss tensor and a prediction-shaped gradient tensor.
    """
    L = torch.sum((predictions-targets)**2)
    g = 2*(predictions-targets)
    return L,g
    pass
