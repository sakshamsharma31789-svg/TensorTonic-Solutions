import numpy as np

def impute_missing(X: list, strategy: str = "mean") -> np.ndarray:
    """
    Returns a NumPy array with the same shape as X.
    """
    X = np.asarray(X, dtype=float)
    
    if strategy == "mean":
        fill_val = np.nanmean(X, axis=0)
    elif strategy == "median":
        fill_val = np.nanmedian(X, axis=0)
    else:
        raise ValueError("strategy must be 'mean' or 'median'")
        
    fill_val = np.nan_to_num(fill_val, nan=0.0)
    return np.where(np.isnan(X), fill_val, X)

    
    pass