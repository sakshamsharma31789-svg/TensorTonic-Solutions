import torch

def multi_head_attention(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    W_q: torch.Tensor,
    W_k: torch.Tensor,
    W_v: torch.Tensor,
    W_o: torch.Tensor,
    num_heads: int,
) -> torch.Tensor:
    """
    Returns the multi-head attention output with shape (batch, query_length, d_model)
    and the dtype of Q.
    """
    batch, seq_len, d_model = Q.shape
    d_k = d_model // num_heads

    # 1. Project Q, K, V once and split the last dim into (num_heads, d_k),
    #    then swap seq_len and num_heads -> (batch, num_heads, seq_len, d_k)
    q = (Q @ W_q).reshape(batch, seq_len, num_heads, d_k).transpose(1, 2)
    k = (K @ W_k).reshape(batch, seq_len, num_heads, d_k).transpose(1, 2)
    v = (V @ W_v).reshape(batch, seq_len, num_heads, d_k).transpose(1, 2)

    # 2. Compute scaled dot-product attention for all heads in parallel
    scores = (q @ k.transpose(-2, -1)) / (d_k ** 0.5)
    weights = torch.softmax(scores, dim=-1)
    heads = weights @ v  # (batch, num_heads, seq_len, d_k)

    # 3. Put the heads back side by side -> (batch, seq_len, d_model)
    concat = heads.transpose(1, 2).reshape(batch, seq_len, d_model)

    # 4. Final output projection
    return concat @ W_o