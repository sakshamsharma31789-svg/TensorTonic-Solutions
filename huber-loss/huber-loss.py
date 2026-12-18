import numpy as np

def huber_loss(y_true: list, y_pred: list, delta: float = 1.0) -> float:
    y_true,y_pred = (np.asarray(m,dtype=np.float64) for m in (y_true,y_pred))
    e = np.abs(y_true-y_pred)
    losses =  np.where(e<=delta,(1/2)*(e**2),delta*(e-(1/2)*delta))
    return float(losses.mean())