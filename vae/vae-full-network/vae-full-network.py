import torch

def vae_forward(x: torch.Tensor, epsilon: torch.Tensor,
                W_mu: torch.Tensor, b_mu: torch.Tensor,
                W_logvar: torch.Tensor, b_logvar: torch.Tensor,
                W_dec: torch.Tensor, b_dec: torch.Tensor) -> dict:
    """
    Returns a dictionary with reconstruction of shape (B, D) and mu, log_var and z of shape (B, L), all with the dtype of x.
    """
    u = x@W_mu + b_mu
    l = x@W_logvar + b_logvar
    z = u +torch.exp(0.5*l)*epsilon
    xcap = torch.sigmoid(z@W_dec + b_dec)
    return {"reconstruction":xcap,
           "mu":u,
           "log_var":l,
           "z":z}
    pass
