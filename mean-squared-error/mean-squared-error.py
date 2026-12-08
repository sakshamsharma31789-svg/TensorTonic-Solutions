import numpy as np

def mean_squared_error(y_pred: list, y_true: list) -> float:
    """
    Returns the error as a float.
    """
    N = len(y_true)
    y_pred,y_true = (np.asarray(m,dtype=np.float64) for m in (y_pred,y_true))
    MSE = np.sum((y_pred-y_true)**2)/N
    return MSE
    pass