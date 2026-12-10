import torch

def attention_scores(q: torch.Tensor, k: torch.Tensor, num_heads: int) -> torch.Tensor:
    """
    Returns scores of shape (batch, heads, query_length, key_length).
    """
    B, S_q, D = q.shape
    _, S_k, _ = k.shape
    dh = D//num_heads
    q = q.reshape(B,S_q,num_heads,dh)
    k = k.reshape(B,S_k,num_heads,dh)
    scores = torch.einsum("bihr,bjhr->bhij",q,k)/dh**0.5
    return scores
    pass
