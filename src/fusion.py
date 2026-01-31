"""
Méthodes de fusion des cartes de contours.
Combine les sorties de plusieurs détecteurs.
"""

import numpy as np
from typing import Dict, List


def fusion_vote_majoritaire(edge_maps: Dict[str, np.ndarray],
                            threshold: float = 0.5) -> np.ndarray:
    """
    Fusion par vote majoritaire.
    Un pixel est considéré comme contour si plus de 'threshold' des détecteurs le détectent.

    Args:
        edge_maps: Dictionnaire {nom_detecteur: carte_binaire}
        threshold: Seuil de vote (0.5 = majorité simple)

    Returns:
        Carte de contours fusionnée
    """
    if not edge_maps:
        raise ValueError("Aucune carte de contours fournie")

    # Empiler toutes les cartes
    maps = np.stack(list(edge_maps.values()), axis=0)

    # Moyenne (proportion de détecteurs qui votent pour chaque pixel)
    vote_ratio = np.mean(maps, axis=0)

    # Binarisation selon le seuil
    return (vote_ratio >= threshold).astype(np.uint8)


def fusion_union(edge_maps: Dict[str, np.ndarray]) -> np.ndarray:
    """
    Fusion par union (OR logique).
    Un pixel est contour si AU MOINS UN détecteur le détecte.
    """
    if not edge_maps:
        raise ValueError("Aucune carte de contours fournie")

    maps = np.stack(list(edge_maps.values()), axis=0)
    return np.max(maps, axis=0).astype(np.uint8)


def fusion_intersection(edge_maps: Dict[str, np.ndarray]) -> np.ndarray:
    """
    Fusion par intersection (AND logique).
    Un pixel est contour si TOUS les détecteurs le détectent.
    """
    if not edge_maps:
        raise ValueError("Aucune carte de contours fournie")

    maps = np.stack(list(edge_maps.values()), axis=0)
    return np.min(maps, axis=0).astype(np.uint8)


def fusion_ponderee(edge_maps: Dict[str, np.ndarray],
                    weights: Dict[str, float],
                    threshold: float = 0.5) -> np.ndarray:
    """
    Fusion pondérée par les poids (ex: valeurs de Shapley).

    Args:
        edge_maps: Dictionnaire {nom_detecteur: carte_binaire}
        weights: Dictionnaire {nom_detecteur: poids}
        threshold: Seuil pour la binarisation

    Returns:
        Carte de contours fusionnée
    """
    if not edge_maps:
        raise ValueError("Aucune carte de contours fournie")

    # Normaliser les poids
    total_weight = sum(weights.get(name, 0) for name in edge_maps.keys())
    if total_weight == 0:
        # Si tous les poids sont nuls, utiliser des poids égaux
        normalized_weights = {name: 1.0 /
                              len(edge_maps) for name in edge_maps.keys()}
    else:
        normalized_weights = {name: weights.get(name, 0) / total_weight
                              for name in edge_maps.keys()}

    # Somme pondérée
    result = np.zeros_like(list(edge_maps.values())[0], dtype=np.float64)
    for name, edge_map in edge_maps.items():
        result += normalized_weights[name] * edge_map

    # Binarisation
    return (result >= threshold).astype(np.uint8)


def fusion_shapley_adaptive(edge_maps: Dict[str, np.ndarray],
                            shapley_values: Dict[str, float]) -> np.ndarray:
    """
    Fusion adaptative basée sur les valeurs de Shapley.
    
    Stratégie: Exclure les détecteurs avec une contribution Shapley 
    très faible (< 10% de la contribution moyenne) et faire un vote
    pondéré sur les détecteurs restants.
    
    Args:
        edge_maps: Dictionnaire {nom_detecteur: carte_binaire}
        shapley_values: Valeurs de Shapley pour chaque détecteur
    
    Returns:
        Carte de contours fusionnée
    """
    if not edge_maps:
        raise ValueError("Aucune carte de contours fournie")
    
    # Calculer la contribution moyenne
    values = list(shapley_values.values())
    mean_contribution = np.mean(values)
    
    # Seuil pour exclure les mauvais détecteurs (< 20% de la moyenne)
    threshold_contribution = mean_contribution * 0.2
    
    # Filtrer les détecteurs avec une bonne contribution
    good_detectors = {name: shapley_values[name] 
                      for name in edge_maps.keys() 
                      if shapley_values.get(name, 0) >= threshold_contribution}
    
    if not good_detectors:
        # Si aucun bon détecteur, utiliser tous
        good_detectors = shapley_values
    
    # Normaliser les poids des bons détecteurs
    total = sum(good_detectors.values())
    normalized = {name: val/total for name, val in good_detectors.items()}
    
    # Somme pondérée uniquement sur les bons détecteurs
    result = np.zeros_like(list(edge_maps.values())[0], dtype=np.float64)
    for name in good_detectors.keys():
        result += normalized[name] * edge_maps[name]
    
    # Seuil adaptatif: plus le meilleur détecteur domine, plus on lui fait confiance
    max_weight = max(normalized.values())
    adaptive_threshold = 0.5 - (max_weight - 1/len(good_detectors)) * 0.3
    adaptive_threshold = max(0.3, min(0.6, adaptive_threshold))
    
    return (result >= adaptive_threshold).astype(np.uint8)


def fusion_coalition(edge_maps: Dict[str, np.ndarray],
                     coalition: List[str],
                     method: str = 'vote') -> np.ndarray:
    """
    Fusion d'une coalition spécifique de détecteurs.

    Args:
        edge_maps: Toutes les cartes de contours
        coalition: Liste des noms des détecteurs dans la coalition
        method: Méthode de fusion ('vote', 'union', 'intersection')

    Returns:
        Carte fusionnée de la coalition
    """
    if not coalition:
        # Coalition vide = pas de contours
        return np.zeros_like(list(edge_maps.values())[0], dtype=np.uint8)

    # Filtrer les cartes pour la coalition
    coalition_maps = {name: edge_maps[name]
                      for name in coalition if name in edge_maps}

    if method == 'vote':
        return fusion_vote_majoritaire(coalition_maps)
    elif method == 'union':
        return fusion_union(coalition_maps)
    elif method == 'intersection':
        return fusion_intersection(coalition_maps)
    else:
        raise ValueError(f"Méthode de fusion inconnue: {method}")
