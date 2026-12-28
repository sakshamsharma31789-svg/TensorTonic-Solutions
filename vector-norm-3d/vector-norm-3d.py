import numpy as np

def vector_norm_3d(v: list) -> float | np.ndarray:
    """
    Returns a float or a NumPy array.
    """
    v = np.asarray(v,dtype=np.float64)
    norm = np.sqrt(np.sum(v**2,axis = -1))
    if norm.ndim==0:
        return float(norm)
    return norm
    pass