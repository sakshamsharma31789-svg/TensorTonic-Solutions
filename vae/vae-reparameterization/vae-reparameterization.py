import torch

def reparameterize(mu: torch.Tensor, log_var: torch.Tensor, epsilon: torch.Tensor) -> torch.Tensor:
    """
    Returns the latent sample with the shape and dtype of mu.
    """
    sigma = torch.exp(0.5*log_var)
    return mu + sigma*epsilon
