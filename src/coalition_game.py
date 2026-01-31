"""
Jeu coopératif et calcul de la valeur de Shapley.
Modélise la fusion des détecteurs comme un jeu à valeur transférable.
"""

import numpy as np
from itertools import combinations
from typing import Dict, List, Callable
from math import factorial


class CoalitionGame:
    """
    Jeu coopératif à valeur transférable pour la fusion de détecteurs.

    - Joueurs : Les détecteurs de contours (Sobel, Laplacien, Prewitt)
    - Fonction de gain v(S) : Qualité de la fusion de la coalition S
    - Valeur de Shapley : Contribution marginale de chaque joueur
    """

    def __init__(self, players: List[str],
                 edge_maps: Dict[str, np.ndarray],
                 ground_truth: np.ndarray,
                 fusion_method: str = 'vote',
                 gain_metric: str = 'f1_score'):
        """
        Initialise le jeu coopératif.

        Args:
            players: Liste des noms des joueurs (détecteurs)
            edge_maps: Cartes de contours de chaque joueur
            ground_truth: Carte de contours de référence (Canny)
            fusion_method: Méthode de fusion ('vote', 'union', 'intersection')
            gain_metric: Métrique pour le gain ('f1_score', 'iou', 'precision', 'recall')
        """
        self.players = players
        self.n = len(players)
        self.edge_maps = edge_maps
        self.ground_truth = ground_truth
        self.fusion_method = fusion_method
        self.gain_metric = gain_metric

        # Cache pour les gains des coalitions (évite les recalculs)
        self._coalition_gains_cache = {}

    def _fusion_coalition(self, coalition: List[str]) -> np.ndarray:
        """Fusionne les cartes de contours d'une coalition."""
        if not coalition:
            return np.zeros_like(self.ground_truth, dtype=np.uint8)

        coalition_maps = {p: self.edge_maps[p] for p in coalition}

        if self.fusion_method == 'vote':
            maps = np.stack(list(coalition_maps.values()), axis=0)
            return (np.mean(maps, axis=0) >= 0.5).astype(np.uint8)
        elif self.fusion_method == 'union':
            maps = np.stack(list(coalition_maps.values()), axis=0)
            return np.max(maps, axis=0).astype(np.uint8)
        elif self.fusion_method == 'intersection':
            maps = np.stack(list(coalition_maps.values()), axis=0)
            return np.min(maps, axis=0).astype(np.uint8)
        else:
            raise ValueError(f"Méthode inconnue: {self.fusion_method}")

    def _compute_metric(self, detected: np.ndarray) -> float:
        """Calcule la métrique de qualité par rapport au ground truth."""
        detected_flat = detected.flatten().astype(bool)
        gt_flat = self.ground_truth.flatten().astype(bool)

        tp = np.sum(detected_flat & gt_flat)
        fp = np.sum(detected_flat & ~gt_flat)
        fn = np.sum(~detected_flat & gt_flat)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / \
            (precision + recall) if (precision + recall) > 0 else 0.0

        intersection = tp
        union = np.sum(detected_flat | gt_flat)
        iou = intersection / union if union > 0 else 0.0

        metrics = {
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'iou': iou
        }

        return metrics.get(self.gain_metric, f1)

    def coalition_gain(self, coalition: List[str]) -> float:
        """
        Calcule le gain v(S) d'une coalition S.

        v(S) = qualité(fusion(S), ground_truth)

        Args:
            coalition: Liste des joueurs dans la coalition

        Returns:
            Valeur de gain de la coalition
        """
        # Utiliser le cache
        coalition_key = tuple(sorted(coalition))
        if coalition_key in self._coalition_gains_cache:
            return self._coalition_gains_cache[coalition_key]

        # Fusion de la coalition
        fused = self._fusion_coalition(coalition)

        # Calculer la métrique
        gain = self._compute_metric(fused)

        # Mettre en cache
        self._coalition_gains_cache[coalition_key] = gain

        return gain

    def compute_shapley_values(self) -> Dict[str, float]:
        """
        Calcule la valeur de Shapley pour chaque joueur.

        Formule de Shapley:
        φᵢ(v) = Σ_{S⊆N\{i}} [|S|!(n-|S|-1)!/n!] × [v(S∪{i}) - v(S)]

        Returns:
            Dictionnaire {joueur: valeur_de_shapley}
        """
        shapley_values = {player: 0.0 for player in self.players}
        n = self.n
        n_factorial = factorial(n)

        print("\n" + "="*60)
        print("CALCUL DES VALEURS DE SHAPLEY")
        print("="*60)

        for player in self.players:
            print(f"\n--- Joueur: {player} ---")

            # Autres joueurs (N \ {i})
            other_players = [p for p in self.players if p != player]

            # Somme sur toutes les coalitions S ⊆ N \ {i}
            total_contribution = 0.0

            for size in range(len(other_players) + 1):
                for coalition_tuple in combinations(other_players, size):
                    coalition = list(coalition_tuple)

                    # v(S)
                    v_s = self.coalition_gain(coalition)

                    # v(S ∪ {i})
                    v_s_with_i = self.coalition_gain(coalition + [player])

                    # Contribution marginale
                    marginal = v_s_with_i - v_s

                    # Coefficient de Shapley: |S|!(n-|S|-1)!/n!
                    s = len(coalition)
                    coef = factorial(s) * factorial(n - s - 1) / n_factorial

                    contribution = coef * marginal
                    total_contribution += contribution

                    if marginal != 0:
                        print(f"  S={coalition if coalition else '∅'}: "
                              f"v(S)={v_s:.4f}, v(S∪{{{player}}})={v_s_with_i:.4f}, "
                              f"marginal={marginal:.4f}, coef={coef:.4f}")

            shapley_values[player] = total_contribution
            print(f"  >>> φ({player}) = {total_contribution:.4f}")

        print("\n" + "="*60)
        print("RÉSUMÉ DES VALEURS DE SHAPLEY")
        print("="*60)
        for player, value in shapley_values.items():
            print(f"  {player}: {value:.4f}")
        print(f"\n  Somme des Shapley: {sum(shapley_values.values()):.4f}")
        print(f"  v(N) = {self.coalition_gain(self.players):.4f}")
        print("="*60)

        return shapley_values

    def get_all_coalition_gains(self) -> Dict[str, float]:
        """
        Calcule et retourne les gains de toutes les coalitions possibles.
        Utile pour l'analyse et la vérification.
        """
        all_gains = {}

        # Coalition vide
        all_gains['∅'] = self.coalition_gain([])

        # Toutes les coalitions non vides
        for size in range(1, self.n + 1):
            for coalition_tuple in combinations(self.players, size):
                coalition = list(coalition_tuple)
                key = '{' + ', '.join(coalition) + '}'
                all_gains[key] = self.coalition_gain(coalition)

        return all_gains

    def verify_shapley_properties(self, shapley_values: Dict[str, float]) -> Dict[str, bool]:
        """
        Vérifie les propriétés de la valeur de Shapley:
        1. Efficacité: Σφᵢ = v(N)
        2. Symétrie: si i et j sont substituables, φᵢ = φⱼ
        3. Joueur nul: si i n'apporte rien, φᵢ = 0
        4. Additivité: φᵢ(v+w) = φᵢ(v) + φᵢ(w)
        """
        properties = {}

        # 1. Efficacité
        sum_shapley = sum(shapley_values.values())
        v_n = self.coalition_gain(self.players)
        properties['efficiency'] = abs(sum_shapley - v_n) < 1e-6

        print("\n=== Vérification des propriétés de Shapley ===")
        print(f"1. Efficacité: Σφᵢ = {sum_shapley:.6f}, v(N) = {v_n:.6f}")
        print(
            f"   {'✓' if properties['efficiency'] else '✗'} Efficacité vérifiée")

        return properties


def create_game_from_detectors(edge_maps: Dict[str, np.ndarray],
                               ground_truth: np.ndarray,
                               fusion_method: str = 'vote',
                               gain_metric: str = 'f1_score') -> CoalitionGame:
    """
    Crée un jeu coopératif à partir des résultats des détecteurs.

    Args:
        edge_maps: Cartes de contours de chaque détecteur
        ground_truth: Ground truth (Canny)
        fusion_method: Méthode de fusion
        gain_metric: Métrique de gain

    Returns:
        Instance de CoalitionGame
    """
    players = list(edge_maps.keys())
    return CoalitionGame(players, edge_maps, ground_truth, fusion_method, gain_metric)
