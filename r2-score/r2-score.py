import numpy as np

def r2_score(y_true: list, y_pred: list) -> float:
    """
    Returns the coefficient of determination as a Python float.
    """
    y_pred = np.asarray(y_pred,dtype=float)
    y_true = np.asarray(y_true,dtype=float)
    num = (np.sum((y_true-y_pred)**2))
    denom = (np.sum((y_true-np.mean(y_true))**2))
    if denom ==0:
        return 1.0 if np.array_equal(y_pred,y_true) else 0.0
    return float(1- (num/denom))