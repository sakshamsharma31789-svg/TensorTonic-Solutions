import numpy as np

def t_test_one_sample(x: list, mu0: float) -> float:
    """
    Returns the t-statistic as a float.
    """
    n = len(x)
    s = np.std(x,ddof=1)
    if np.mean(x) == mu0:
        return 0.0
    else:
        return (np.mean(x)-mu0)/(s/np.sqrt(n))
    pass