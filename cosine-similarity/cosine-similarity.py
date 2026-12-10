import numpy as np

def cosine_similarity(a: list, b: list) -> float:
    """
    Returns the cosine similarity as a Python float.
    """
    norma = np.linalg.norm(a)
    normb = np.linalg.norm(b)
    if norma ==0 or normb ==0:
        return 0.0
    else:
        return np.dot(a,b)/(norma*normb)
    pass