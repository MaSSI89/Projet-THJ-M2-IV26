"""
Détecteurs de contours classiques.
Chaque détecteur est un "joueur" dans le jeu coopératif.
"""

import cv2
import numpy as np
from typing import Dict, Tuple


class EdgeDetectors:
    """
    Classe regroupant les différents détecteurs de contours.
    - Canny : utilisé comme Ground Truth (référence)
    - Sobel, Laplacien, Prewitt : joueurs du jeu coopératif
    """

    def __init__(self):
        self.detectors = {
            'sobel': self.sobel_detector,
            'laplacian': self.laplacian_detector,
            'prewitt': self.prewitt_detector,
        }
        self.player_names = list(self.detectors.keys())

    def preprocess(self, image: np.ndarray) -> np.ndarray:
        """Convertit l'image en niveaux de gris si nécessaire."""
        if len(image.shape) == 3:
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return image

    def sobel_detector(self, image: np.ndarray, threshold: float = 50) -> np.ndarray:
        """
        Détecteur de Sobel - calcule le gradient de l'image.
        Combine les gradients horizontaux et verticaux.
        """
        gray = self.preprocess(image)

        # Gradients en X et Y
        sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)

        # Magnitude du gradient
        magnitude = np.sqrt(sobel_x**2 + sobel_y**2)
        magnitude = (magnitude / magnitude.max() * 255).astype(np.uint8)

        # Binarisation
        _, binary = cv2.threshold(magnitude, threshold, 255, cv2.THRESH_BINARY)
        return (binary / 255).astype(np.uint8)

    def laplacian_detector(self, image: np.ndarray, threshold: float = 30) -> np.ndarray:
        """
        Détecteur Laplacien - détecte les contours via la dérivée seconde.
        Sensible au bruit mais détecte bien les contours fins.
        """
        gray = self.preprocess(image)

        # Application du filtre gaussien pour réduire le bruit
        blurred = cv2.GaussianBlur(gray, (3, 3), 0)

        # Laplacien
        laplacian = cv2.Laplacian(blurred, cv2.CV_64F)
        laplacian = np.abs(laplacian)
        laplacian = (laplacian / laplacian.max() * 255).astype(np.uint8)

        # Binarisation
        _, binary = cv2.threshold(laplacian, threshold, 255, cv2.THRESH_BINARY)
        return (binary / 255).astype(np.uint8)

    def prewitt_detector(self, image: np.ndarray, threshold: float = 50) -> np.ndarray:
        """
        Détecteur de Prewitt - similaire à Sobel mais avec des coefficients différents.
        """
        gray = self.preprocess(image)

        # Noyaux de Prewitt
        kernel_x = np.array(
            [[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.float64)
        kernel_y = np.array(
            [[-1, -1, -1], [0, 0, 0], [1, 1, 1]], dtype=np.float64)

        # Convolution
        prewitt_x = cv2.filter2D(gray.astype(np.float64), -1, kernel_x)
        prewitt_y = cv2.filter2D(gray.astype(np.float64), -1, kernel_y)

        # Magnitude
        magnitude = np.sqrt(prewitt_x**2 + prewitt_y**2)
        magnitude = (magnitude / magnitude.max() * 255).astype(np.uint8)

        # Binarisation
        _, binary = cv2.threshold(magnitude, threshold, 255, cv2.THRESH_BINARY)
        return (binary / 255).astype(np.uint8)

    def canny_ground_truth(self, image: np.ndarray,
                           low_threshold: int = 50,
                           high_threshold: int = 150) -> np.ndarray:
        """
        Détecteur de Canny - utilisé comme GROUND TRUTH.
        C'est le détecteur de référence, considéré comme la "vérité terrain".
        """
        gray = self.preprocess(image)

        # Application de Canny
        edges = cv2.Canny(gray, low_threshold, high_threshold)
        return (edges / 255).astype(np.uint8)

    def detect_all(self, image: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Applique tous les détecteurs (joueurs) sur l'image.
        Retourne un dictionnaire {nom_detecteur: carte_binaire}
        """
        results = {}
        for name, detector in self.detectors.items():
            results[name] = detector(image)
        return results

    def get_ground_truth(self, image: np.ndarray) -> np.ndarray:
        """Retourne le ground truth (Canny)."""
        return self.canny_ground_truth(image)


def load_image(path: str) -> np.ndarray:
    """
    Charge une image depuis un fichier.
    Gère les chemins avec caractères spéciaux (accents) sur Windows.
    """
    # Méthode robuste pour les chemins avec caractères non-ASCII
    try:
        # Essayer d'abord avec numpy pour gérer les caractères spéciaux
        image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    except Exception:
        # Fallback sur cv2.imread classique
        image = cv2.imread(path)
    
    if image is None:
        raise ValueError(f"Impossible de charger l'image: {path}")
    return image


def save_edge_map(edge_map: np.ndarray, path: str) -> None:
    """
    Sauvegarde une carte de contours.
    Gère les chemins avec caractères spéciaux sur Windows.
    """
    # Encoder pour gérer les caractères non-ASCII
    success, encoded = cv2.imencode('.png', (edge_map * 255).astype(np.uint8))
    if success:
        encoded.tofile(path)
    else:
        cv2.imwrite(path, (edge_map * 255).astype(np.uint8))
