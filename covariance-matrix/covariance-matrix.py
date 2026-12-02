import numpy as np

def covariance_matrix(X: list) -> np.ndarray:
    """
    Returns the covariance matrix as a NumPy array.
    """
    X = np.array(X,dtype=np.float64)
    n = X.shape[0]
    Xc = X-np.mean(X,axis=0)
    num = Xc.T@Xc
    denom = n-1
    return num/denom
    pass