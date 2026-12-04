def precision_recall_at_k(recommended: list, relevant: list, k: int) -> list[float]:
    """
    Returns [precision, recall] as a list of two floats.
    """
    topk = set(recommended[:k])
    relevant = set(relevant)
    precision = len(topk & relevant)/k
    recall = len(topk & relevant)/len(relevant)
    return precision,recall
    
    pass