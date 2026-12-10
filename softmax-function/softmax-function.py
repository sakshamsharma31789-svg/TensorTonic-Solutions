import numpy as np

def softmax(x: list) -> np.ndarray:
    """
    Returns stable softmax probabilities as a NumPy array matching the shape of x.
    """
    x = np.asarray(x,dtype=float)
    shifted = x - np.max(x,axis=-1,keepdims=True)
    expx = np.exp(shifted)
    return expx/np.sum(expx,axis=-1,keepdims=True)
    pass