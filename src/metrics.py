import numpy as np


def confusion(y, p, n=3):
    return np.bincount(n * y.ravel().astype(int) + p.ravel(), minlength=n * n).reshape(n, n)


def iou(cm):
    """IoU par classe = intersection / union, calculée sur tous les pixels cumulés.

    NaN si la classe est absente de l'annotation et de la prédiction.
    """
    tp = np.diag(cm)
    union = cm.sum(0) + cm.sum(1) - tp
    return np.where(union > 0, tp / np.maximum(union, 1), np.nan)
