import numpy as np

def normalize_3d(v: list) -> np.ndarray:
    """
    Returns a NumPy array with the same shape as v.
    """
    values = np.asarray(v,dtype=np.float64)
    norms = np.linalg.norm(values,keepdims=True,axis = -1)
    return np.divide(values, norms, out=np.zeros_like(values), where=norms != 0)
    
    pass