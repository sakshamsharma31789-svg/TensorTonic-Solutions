import numpy as np

def pca_projection(X: list, k: int) -> list:
    """
    Returns the centered data projected onto the top components.
    """
    X = np.asarray(X, dtype=np.float64)
    n, d = X.shape
    
    # 1. Center the data by subtracting the feature-wise mean
    X_c = X - np.mean(X, axis=0)
    
    # 2. Compute the sample covariance matrix (d x d)
    C = (X_c.T @ X_c) / (n - 1)
    
    # 3. Compute eigenvalues and eigenvectors of the symmetric covariance matrix
    # eigh returns eigenvalues in ascending order, so we reverse them to get descending order
    eigenvalues, eigenvectors = np.linalg.eigh(C)
    idx = np.argsort(eigenvalues)[::-1]
    top_k_eigenvectors = eigenvectors[:, idx[:k]]
    
    # 4. Project the centered data onto the top-k principal components
    X_proj = X_c @ top_k_eigenvectors
    
    return X_proj.tolist()
    pass