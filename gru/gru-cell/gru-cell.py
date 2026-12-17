import torch

def gru_cell(x_t: torch.Tensor, h_prev: torch.Tensor,
             W_r: torch.Tensor, W_z: torch.Tensor, W_h: torch.Tensor,
             b_r: torch.Tensor, b_z: torch.Tensor, b_h: torch.Tensor) -> torch.Tensor:
    """
    Returns the next hidden state with the shape of h_prev and the dtype of x_t.
    """
    r = torch.sigmoid(torch.cat([h_prev,x_t],dim=-1)@W_r.T + b_r)
    zt = torch.sigmoid(torch.cat([h_prev,x_t],dim=-1)@W_z.T + b_z)
    hcapt = torch.tanh(torch.cat([r*h_prev,x_t],dim=-1)@W_h.T + b_h)
    ht = zt*h_prev + (1-zt)*hcapt
    return ht 
    pass
