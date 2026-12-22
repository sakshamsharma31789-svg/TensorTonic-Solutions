import numpy as np

def expected_value_discrete(x: list, p: list) -> float:
    """
    Returns the expected value as a Python float.
    """
    x,p = ((np.asarray(m,dtype=np.float64)) for m in (x,p))
    return np.sum(x*p)
    pass