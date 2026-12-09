import math

def novelty_score(recommendations: list, item_counts: list, n_users: int) -> float:
    """
    Returns the average self-information of the recommended items.
    """
    if not recommendations:
        return 0.0
    x =0.0
    for i in range (0,len(item_counts)):
        x += -math.log2(item_counts[i]/n_users)
    return x/len(recommendations)
    pass