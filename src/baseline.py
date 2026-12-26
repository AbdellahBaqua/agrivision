"""Méthode de référence OpenCV, sans apprentissage : Excess Green (ExG) + seuil d'Otsu.

Elle sépare les plantes du sol, mais ne peut pas distinguer culture et adventice :
les deux sont vertes. Toute la végétation est donc étiquetée "culture", la classe majoritaire.
"""
import cv2
import numpy as np

from data import exg


def predict_baseline(img):
    v = np.clip((exg(img) + 0.5) * 255, 0, 255).astype(np.uint8)
    v = cv2.GaussianBlur(v, (5, 5), 0)
    _, veg = cv2.threshold(v, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    veg = cv2.morphologyEx(veg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return (veg > 0).astype(np.uint8)
