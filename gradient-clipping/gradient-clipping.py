import numpy as np

def clip_gradients(g: list, max_norm: float) -> np.ndarray:
    """
    Returns a NumPy array with the same shape as g.
    """
    g = np.asarray(g)
    g2 = np.linalg.norm(g)
    return np.where(g2<=max_norm,g,g*(max_norm/g2))
    pass