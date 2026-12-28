"""Improved Softmax (paper eq. 4 and 5)."""
import torch
import torch.nn.functional as F


def class_scaling(labels, n_classes, alpha):
    """1 for classes this client has labelled beats of, alpha for missing classes.

    `labels` must only contain labels that were really asked for. Looking at the whole pool would be cheating.
    """
    scale = torch.full((n_classes,), float(alpha))
    scale[torch.unique(labels)] = 1.0
    return scale


def improved_softmax_loss(scores, labels, class_scale=None):
    """Cross-entropy on scaled scores. A smaller scale means the weights of a missing class are changed less.

    Without class_scale (server) this is the standard Softmax loss.
    """
    if class_scale is not None:
        scores = scores * class_scale.to(scores.device)
    return F.cross_entropy(scores, labels)
