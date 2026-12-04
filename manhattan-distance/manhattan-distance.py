import numpy as np

def manhattan_distance(x: list, y: list) -> float:
    """
    Returns the Manhattan distance as a Python float.
    """
    x,y = (np.asarray(m,dtype=int) for m in (x,y))
    return np.abs(x-y).sum()
    pass