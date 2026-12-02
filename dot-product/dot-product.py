import numpy as np

def dot_product(x: list, y: list) -> float:
    """
    Returns the dot product as a float.
    """
    x,y = (np.asarray(m,dtype=float) for m in (x,y))
    return np.dot(x,y)
    pass