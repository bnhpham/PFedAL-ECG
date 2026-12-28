"""Active learning: choose the beats the model is most unsure about (BvSB, paper eq. 7)."""
import numpy as np


def bvsb(probs):
    """Best-versus-Second-Best: gap between the two highest probabilities. Small gap = unsure model."""
    top2 = np.sort(probs, axis=1)[:, -2:]
    return top2[:, 1] - top2[:, 0]


def query(probs, labelled, n_queries, budget):
    """Add the most uncertain, not yet labelled pool positions to `labelled` without exceeding the budget."""
    
    n_queries = min(n_queries, budget - len(labelled), len(probs) - len(labelled))
    if n_queries <= 0:
        return labelled
    
    gap = bvsb(probs)
    gap[labelled] = np.inf # never ask for the same beat twice
    
    return labelled + np.argsort(gap, kind="stable")[:n_queries].tolist()
