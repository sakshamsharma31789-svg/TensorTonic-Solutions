import torch


def lstm_forward(
    X: torch.Tensor,
    W_f: torch.Tensor,
    W_i: torch.Tensor,
    W_c: torch.Tensor,
    W_o: torch.Tensor,
    b_f: torch.Tensor,
    b_i: torch.Tensor,
    b_c: torch.Tensor,
    b_o: torch.Tensor,
    W_y: torch.Tensor,
    b_y: torch.Tensor,
) -> dict[str, torch.Tensor]:
    N, T, _ = X.shape
    H = b_f.shape[0]
    dtype = X.dtype

    h = torch.zeros(N, H, dtype=dtype, device=X.device)
    c = torch.zeros_like(h)
    step_outputs = []

    for t in range(T):
        x_t = X[:, t, :]
        cat = torch.cat([h, x_t], dim=-1)

        f_t = torch.sigmoid(cat @ W_f.T + b_f)
        i_t = torch.sigmoid(cat @ W_i.T + b_i)
        c_tilde = torch.tanh(cat @ W_c.T + b_c)
        c = f_t * c + i_t * c_tilde

        o_t = torch.sigmoid(cat @ W_o.T + b_o)
        h = o_t * torch.tanh(c)

        y_t = h @ W_y.T + b_y
        step_outputs.append(y_t)

    return {
        "outputs": torch.stack(step_outputs, dim=1),
        "final_hidden_state": h,
        "final_cell_state": c,
    }