import numpy as np
def linear_layer_forward(X: list, W: list, b: list) -> list:
    """
    Returns the affine transformation for every input row.
    """
    X,W,b = (np.asarray(m,dtype=np.float64) for m in (X,W,b))
    return X@W + b
        
    pass