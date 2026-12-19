import numpy as np

def roc_curve(y_true: list, y_score: list) -> dict:
    """
    Returns a dictionary with fpr, tpr, and thresholds.
    """
    y_true,y_score = (np.asarray(m) for m in (y_true,y_score))
    order = np.argsort(-y_score,kind="mergesort")
    y_true_sorted = y_true[order]
    y_score_sorted = y_score[order]

    distinct_idx = np.where(np.diff(y_score_sorted) != 0)[0]
    threshold_idx = np.r_[distinct_idx, y_score_sorted.size - 1]

    tps = np.cumsum(y_true_sorted)[threshold_idx]
    fps = (1 + threshold_idx) - tps

    positives = np.sum(y_true == 1)
    negatives = np.sum(y_true == 0)

    tpr = np.r_[0.0, tps / positives]
    fpr = np.r_[0.0, fps / negatives]
    thresholds = np.r_[np.inf, y_score_sorted[threshold_idx]]

    return {
        "fpr": fpr,
        "tpr": tpr,
        "thresholds": thresholds,
    }
    pass