import numpy as np


def confusion(y, p, n=3):
    return np.bincount(n * y.ravel().astype(int) + p.ravel(), minlength=n * n).reshape(n, n)


def iou(cm):
    """IoU par classe = intersection / union, calculée sur tous les pixels cumulés."""
    tp = np.diag(cm)
    return tp / np.maximum(cm.sum(0) + cm.sum(1) - tp, 1)
