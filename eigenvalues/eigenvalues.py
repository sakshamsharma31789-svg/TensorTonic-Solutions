import numpy as np

def calculate_eigenvalues(matrix: list) -> np.ndarray:
    """
    Returns a sorted NumPy array of real eigenvalues.
    """
    matrix = np.array(matrix)
    eigen = np.linalg.eigvals(matrix)
    return np.real(np.sort(eigen))
    pass