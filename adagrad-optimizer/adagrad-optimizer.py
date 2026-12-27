import numpy as np

def adagrad_step(w: list, g: list, G: list, lr: float = 0.01, eps: float = 1e-8) -> dict:
    """
    Returns a dictionary with new_w and new_G.
    """
    w,g,G = (np.asarray(m,dtype=np.float64) for m in (w,g,G))
    new_G = G + g**2
    new_w = w - lr*(g/(new_G+eps)**0.5)
    return {'new_G' : new_G,
           'new_w' : new_w}
    pass