import torch


def sgns_sgd_step(
    W_in: torch.Tensor,
    W_out: torch.Tensor,
    center_id: int,
    pos_id: int,
    neg_ids: torch.Tensor,
    lr: float,
) -> dict:
    """
    Returns updated W_in and W_out float64 tensors in a dictionary.
    """
    W_in_new = W_in.to(dtype=torch.float64).clone()
    W_out_new = W_out.to(dtype=torch.float64).clone()

    # Pre-update embeddings
    vc = W_in_new[center_id].clone()
    u0 = W_out_new[pos_id].clone()
    u_neg = W_out_new[neg_ids].clone()

    # Scores (logits)
    s0 = torch.dot(vc, u0)
    sneg = u_neg @ vc

    # Sigmoid weights
    sig0 = torch.sigmoid(s0)
    sig_neg = torch.sigmoid(sneg)  # shape: (K,)
    sig_neg_col = sig_neg.unsqueeze(1)  # shape: (K, 1)

    # Gradients from pre-update embeddings
    deltau0 = (sig0 - 1.0) * vc
    deltaui = sig_neg_col * vc.unsqueeze(0)  # shape: (K, D)
    deltavc = (sig0 - 1.0) * u0 + torch.sum(sig_neg_col * u_neg, dim=0)

    # Apply updates (index_add_ safely accumulates repeated negative IDs)
    W_in_new[center_id] -= lr * deltavc
    W_out_new[pos_id] -= lr * deltau0
    W_out_new.index_add_(0, neg_ids, -lr * deltaui)

    return {"W_in": W_in_new, "W_out": W_out_new}