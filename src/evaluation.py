import numpy as np
from sklearn.metrics import (f1_score, precision_score, recall_score,
                             accuracy_score, confusion_matrix)
import matplotlib.pyplot as plt
import seaborn as sns


class EdgeDetectionEvaluator:
    """Évaluation des performances des détecteurs de contours"""

    @staticmethod
    def compute_metrics(prediction, ground_truth):
        """Calcule diverses métriques de qualité"""
        y_true = ground_truth.flatten()
        y_pred = prediction.flatten()

        metrics = {
            'f1_score': f1_score(y_true, y_pred, zero_division=0),
            'precision': precision_score(y_true, y_pred, zero_division=0),
            'recall': recall_score(y_true, y_pred, zero_division=0),
            'accuracy': accuracy_score(y_true, y_pred),
            'iou': EdgeDetectionEvaluator.compute_iou(y_true, y_pred)
        }

        return metrics

    @staticmethod
    def compute_iou(y_true, y_pred):
        """Calcule l'Intersection over Union"""
        intersection = np.logical_and(y_true, y_pred).sum()
        union = np.logical_or(y_true, y_pred).sum()
        return intersection / union if union > 0 else 0

    @staticmethod
    def plot_comparison(original_image, ground_truth, edge_maps,
                        fusion_results, shapley_values=None):
        """Visualisation comparative"""
        n_detectors = len(edge_maps)
        n_cols = 4
        n_rows = (n_detectors + 3) // n_cols + 2

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(20, 5*n_rows))
        axes = axes.flatten()

        # Image originale
        axes[0].imshow(original_image, cmap='gray' if len(
            original_image.shape) == 2 else None)
        axes[0].set_title('Image originale')
        axes[0].axis('off')

        # Ground truth
        axes[1].imshow(ground_truth, cmap='gray')
        axes[1].set_title('Ground Truth')
        axes[1].axis('off')

        # Détecteurs individuels
        for idx, (detector_name, edge_map) in enumerate(edge_maps.items()):
            ax_idx = idx + 2
            axes[ax_idx].imshow(edge_map, cmap='gray')
            if shapley_values is not None and detector_name in shapley_values:
                title = f"{detector_name}\n(Shapley: {shapley_values[detector_name]:.3f})"
            else:
                title = detector_name
            axes[ax_idx].set_title(title)
            axes[ax_idx].axis('off')

        # Résultats de fusion
        start_idx = n_detectors + 2
        for idx, (method_name, result) in enumerate(fusion_results.items()):
            if start_idx + idx >= len(axes):
                break
            axes[start_idx + idx].imshow(result, cmap='gray')
            axes[start_idx + idx].set_title(f"Fusion: {method_name}")
            axes[start_idx + idx].axis('off')

        # Cacher les axes inutilisés
        for i in range(start_idx + len(fusion_results), len(axes)):
            axes[i].axis('off')

        plt.tight_layout()
        return fig

    @staticmethod
    def plot_shapley_barchart(shapley_values, title="Valeurs de Shapley"):
        """Diagramme en barres des valeurs de Shapley"""
        fig, ax = plt.subplots(figsize=(10, 6))
        detectors = list(shapley_values.keys())
        values = list(shapley_values.values())

        bars = ax.bar(detectors, values, color='skyblue')
        ax.set_xlabel('Détecteurs')
        ax.set_ylabel('Valeur de Shapley')
        ax.set_title(title)
        ax.set_ylim(0, max(values) * 1.1)

        # Ajouter les valeurs sur les barres
        for bar, value in zip(bars, values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{value:.3f}', ha='center', va='bottom')

        plt.xticks(rotation=45)
        plt.tight_layout()
        return fig

    @staticmethod
    def generate_report(metrics_dict, output_file=None):
        """Génère un rapport détaillé des performances"""
        report = "=" * 60 + "\n"
        report += "RAPPORT D'ÉVALUATION - FUSION DE DÉTECTEURS DE CONTOURS\n"
        report += "=" * 60 + "\n\n"

        for method_name, metrics in metrics_dict.items():
            report += f"Méthode: {method_name}\n"
            report += "-" * 40 + "\n"
            for metric_name, value in metrics.items():
                report += f"  {metric_name}: {value:.4f}\n"
            report += "\n"

        if output_file:
            with open(output_file, 'w') as f:
                f.write(report)

        return report
