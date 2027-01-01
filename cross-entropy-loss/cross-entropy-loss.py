import numpy as np

def cross_entropy_loss(y_true: list[int], y_pred: list[list[float]]) -> float:
    """
    Returns the mean multiclass cross-entropy loss as a Python float.
    """
    y_pred = np.asarray(y_pred)
    index = np.arange(len(y_true))
    probs = y_pred[index,y_true]
    L = -np.log(probs)
    return np.mean(L)
    pass