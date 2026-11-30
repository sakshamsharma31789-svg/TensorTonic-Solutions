import numpy as np

def compute_gradient_with_skip(gradients_F: list, x: np.ndarray) -> np.ndarray:
    """
    Returns the gradient propagated through residual Jacobians.
    """
    g = np.asarray(x,dtype=np.float64).copy()
    jacobians = np.asarray(gradients_F,dtype=np.float64)
    for i in jacobians:
        g+=g@i
    return g
    pass

def compute_gradient_without_skip(gradients_F: list, x: np.ndarray) -> np.ndarray:
    """
    Returns the gradient propagated through plain Jacobians.
    """
    g = np.asarray(x,dtype=np.float64)
    jacobians = np.asarray(gradients_F,dtype=np.float64)
    for j in jacobians:
        g = g@j
    return g
    pass