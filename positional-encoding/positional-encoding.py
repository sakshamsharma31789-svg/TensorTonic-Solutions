import numpy as np

def positional_encoding(seq_len: int, d_model: int, base: float = 10000.0) -> np.ndarray:
    """
    Returns a NumPy array of shape (seq_len, d_model).
    """
    # 1. Positions column vector: shape (seq_len, 1)
    pos = np.arange(seq_len, dtype=float)[:, np.newaxis]

    # 2. Even dimension indices [0, 2, 4, ...]: shape (1, ceil(d_model / 2))
    even_dims = np.arange(0, d_model, 2, dtype=float)[np.newaxis, :]

    # 3. Frequency divisors: base ** (2i / d_model)
    div_term = base ** (even_dims / d_model)

    # 4. Broadcast (seq_len, 1) / (1, ceil(d_model / 2)) -> (seq_len, ceil(d_model / 2))
    angles = pos / div_term

    # 5. Allocate output and fill even columns with sin, odd columns with cos
    pe = np.zeros((seq_len, d_model), dtype=float)
    pe[:, 0::2] = np.sin(angles)
    pe[:, 1::2] = np.cos(angles[:, : d_model // 2])

    return pe