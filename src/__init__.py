"""
Fichier __init__ pour le package src.
"""

from .detectors import EdgeDetectors, load_image, save_edge_map
from .evaluation import EdgeDetectionEvaluator
from .fusion import (
    fusion_vote_majoritaire,
    fusion_union,
    fusion_intersection,
    fusion_ponderee,
    fusion_coalition
)
from .coalition_game import CoalitionGame, create_game_from_detectors

__all__ = [
    'EdgeDetectors',
    'load_image',
    'save_edge_map',
    'EdgeDetectionEvaluator',
    'fusion_vote_majoritaire',
    'fusion_union',
    'fusion_intersection',
    'fusion_ponderee',
    'fusion_coalition',
    'CoalitionGame',
    'create_game_from_detectors'
]
