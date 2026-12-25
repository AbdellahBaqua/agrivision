"""Méthode de référence OpenCV, sans apprentissage : NDVI + seuil d'Otsu.

Elle sépare bien les plantes du sol, mais ne peut pas distinguer culture et adventice :
les deux sont vertes. Toute la végétation est donc étiquetée "adventice", la classe majoritaire.
"""
import cv2
import numpy as np

from data import ndvi


def predict_baseline(img):
    v = np.clip((ndvi(img) + 1) * 127.5, 0, 255).astype(np.uint8)
    v = cv2.GaussianBlur(v, (5, 5), 0)
    _, veg = cv2.threshold(v, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    veg = cv2.morphologyEx(veg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return np.where(veg > 0, 2, 0).astype(np.uint8)
