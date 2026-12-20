import torch

def rmsnorm(x: torch.Tensor, g: torch.Tensor, epsilon: float) -> torch.Tensor:
    """
    Returns the RMS-normalized tensor with the same shape and dtype as x.
    """
    orig_dtype = x.dtype
    x_f32 = x.to(torch.float32)
    g_f32 = g.to(torch.float32)

    inv_rms = torch.rsqrt(torch.mean(x_f32 * x_f32, dim=-1, keepdim=True) + epsilon)
    out = x_f32 * inv_rms * g_f32
    return out.to(orig_dtype)
    pass
