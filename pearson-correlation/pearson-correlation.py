import numpy as np

def pearson_correlation(X: list) -> np.ndarray:
    """
    Returns the correlation matrix as a NumPy array.
    """
    X = np.asarray(X,dtype=np.float64)
    N = X.shape[0]
    
    centered = X-X.mean(axis=0)
    covariance = (centered.T@centered)/(N-1)
    stds = np.sqrt(np.diag(covariance))
    denom = np.outer(stds,stds)
    return covariance/denom
    pass