# Option 1: Traiter TOUTES les images du dossier data/images
# IMAGES_TO_PROCESS = "all"

# Option 2: Traiter UNE SEULE image (spécifiez le nom du fichier)
# IMAGES_TO_PROCESS = ["1.jpg"]

# Option 3: Traiter PLUSIEURS images spécifiques
IMAGES_TO_PROCESS = ["1.jpg", "2.jpg", "3.jpg"]

# ============================================================================
# FIN DE LA CONFIGURATION
# ============================================================================

from src.coalition_game import create_game_from_detectors
from src.fusion import fusion_vote_majoritaire, fusion_ponderee, fusion_shapley_adaptive
from src.evaluation import EdgeDetectionEvaluator
from src.detectors import EdgeDetectors, load_image
import os
import sys
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')  # Mode non-interactif pour sauvegarder sans afficher
import matplotlib.pyplot as plt
from pathlib import Path
import json
import csv
from datetime import datetime

# Ajouter le dossier src au path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def create_results_directory():
    """Crée le dossier results s'il n'existe pas."""
    results_dir = Path(__file__).parent / "results"
    results_dir.mkdir(exist_ok=True)
    return results_dir


def visualize_detectors(image: np.ndarray,
                        edge_maps: dict,
                        ground_truth: np.ndarray,
                        save_path: str = None):
    """
    Visualise les résultats de tous les détecteurs.
    """
    n_detectors = len(edge_maps) + \
        2  # +2 pour l'image originale et le ground truth
    cols = 3
    rows = (n_detectors + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(15, 5 * rows))
    axes = axes.flatten()

    # Image originale
    if len(image.shape) == 3:
        axes[0].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    else:
        axes[0].imshow(image, cmap='gray')
    axes[0].set_title('Image Originale', fontsize=12)
    axes[0].axis('off')

    # Ground Truth (Canny)
    axes[1].imshow(ground_truth, cmap='gray')
    axes[1].set_title('Ground Truth (Canny)', fontsize=12, color='green')
    axes[1].axis('off')

    # Détecteurs (joueurs)
    for idx, (name, edge_map) in enumerate(edge_maps.items()):
        axes[idx + 2].imshow(edge_map, cmap='gray')
        axes[idx + 2].set_title(f'Joueur: {name.capitalize()}', fontsize=12)
        axes[idx + 2].axis('off')

    # Cacher les axes vides
    for idx in range(n_detectors, len(axes)):
        axes[idx].axis('off')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Figure sauvegardée: {save_path}")

    plt.close(fig)  # Fermer la figure pour libérer la mémoire


def visualize_fusion_results(ground_truth: np.ndarray,
                             fusion_simple: np.ndarray,
                             fusion_shapley: np.ndarray,
                             shapley_values: dict,
                             save_path: str = None):
    """
    Compare les résultats de fusion simple vs fusion pondérée par Shapley.
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].imshow(ground_truth, cmap='gray')
    axes[0].set_title('Ground Truth (Canny)', fontsize=14)
    axes[0].axis('off')

    axes[1].imshow(fusion_simple, cmap='gray')
    axes[1].set_title('Fusion Vote Majoritaire', fontsize=14)
    axes[1].axis('off')

    axes[2].imshow(fusion_shapley, cmap='gray')
    axes[2].set_title('Fusion Pondérée (Shapley)', fontsize=14)
    axes[2].axis('off')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Figure sauvegardée: {save_path}")

    plt.close(fig)  # Fermer la figure


def visualize_shapley_values(shapley_values: dict, save_path: str = None):
    """
    Visualise les valeurs de Shapley sous forme de graphique.
    """
    players = list(shapley_values.keys())
    values = list(shapley_values.values())

    # Couleurs selon la valeur
    colors = ['green' if v > 0 else 'red' for v in values]

    fig, ax = plt.subplots(figsize=(10, 6))

    bars = ax.bar(players, values, color=colors,
                  edgecolor='black', linewidth=1.5)

    ax.set_xlabel('Détecteurs (Joueurs)', fontsize=12)
    ax.set_ylabel('Valeur de Shapley φᵢ', fontsize=12)
    ax.set_title(
        'Contribution de chaque détecteur (Valeur de Shapley)', fontsize=14)
    ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)

    # Ajouter les valeurs sur les barres
    for bar, val in zip(bars, values):
        height = bar.get_height()
        ax.annotate(f'{val:.4f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3 if height > 0 else -15),
                    textcoords="offset points",
                    ha='center', va='bottom' if height > 0 else 'top',
                    fontsize=11, fontweight='bold')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Figure sauvegardée: {save_path}")

    plt.close(fig)  # Fermer la figure


def print_header():
    """Affiche l'en-tête du programme."""
    print("\n" + "="*70)
    print("   FUSION COOPÉRATIVE DE DÉTECTEURS DE CONTOURS")
    print("   Basée sur la Valeur de Shapley (Théorie des Jeux)")
    print("="*70)
    print("\n📊 Joueurs du jeu coopératif: Sobel, Laplacien, Prewitt")
    print("🎯 Ground Truth: Détecteur de Canny")
    print("📐 Fonction de gain: F1-Score par rapport au Ground Truth")
    print("="*70 + "\n")


def analyze_image(image_path: str, results_dir: Path):
    """
    Analyse complète d'une image avec fusion Shapley.
    """
    image_name = Path(image_path).stem
    print(f"\n{'='*70}")
    print(f"ANALYSE DE L'IMAGE: {image_name}")
    print(f"{'='*70}")

    # Charger l'image
    image = load_image(image_path)
    print(f"✓ Image chargée: {image.shape}")

    # Initialiser les détecteurs
    detectors = EdgeDetectors()

    # Obtenir le ground truth (Canny)
    ground_truth = detectors.get_ground_truth(image)
    print("✓ Ground Truth (Canny) généré")

    # Appliquer tous les détecteurs (joueurs)
    edge_maps = detectors.detect_all(image)
    print(f"✓ Détecteurs appliqués: {list(edge_maps.keys())}")

    # Évaluer chaque détecteur individuellement
    print("\n" + "-"*50)
    print("ÉVALUATION INDIVIDUELLE DES DÉTECTEURS")
    print("-"*50)
    individual_scores = {}
    evaluator = EdgeDetectionEvaluator()
    for name, edge_map in edge_maps.items():
        metrics = evaluator.compute_metrics(edge_map, ground_truth)
        individual_scores[name] = metrics
        print(f"\n  {name.capitalize()}:")
        for metric_name, value in metrics.items():
            print(f"    {metric_name}: {value:.4f}")

    # Créer le jeu coopératif
    print("\n" + "-"*50)
    print("CRÉATION DU JEU COOPÉRATIF")
    print("-"*50)
    game = create_game_from_detectors(
        edge_maps,
        ground_truth,
        fusion_method='vote',
        gain_metric='f1_score'
    )

    # Afficher les gains de toutes les coalitions
    print("\n--- Gains des coalitions ---")
    all_gains = game.get_all_coalition_gains()
    for coalition, gain in all_gains.items():
        print(f"  v({coalition}) = {gain:.4f}")

    # Calculer les valeurs de Shapley
    shapley_values = game.compute_shapley_values()

    # Vérifier les propriétés
    game.verify_shapley_properties(shapley_values)

    # Fusion simple (vote majoritaire)
    fusion_simple = fusion_vote_majoritaire(edge_maps)
    metrics_simple = evaluator.compute_metrics(fusion_simple, ground_truth)

    # Fusion pondérée par Shapley (seuil fixe 0.5)
    fusion_shapley = fusion_ponderee(edge_maps, shapley_values)
    metrics_shapley = evaluator.compute_metrics(fusion_shapley, ground_truth)

    # Fusion Shapley Adaptive (exclut les mauvais détecteurs)
    fusion_adaptive = fusion_shapley_adaptive(edge_maps, shapley_values)
    metrics_adaptive = evaluator.compute_metrics(fusion_adaptive, ground_truth)

    # Fusion des meilleurs détecteurs uniquement (basée sur l'analyse Shapley)
    # On exclut le Laplacian qui a une contribution très faible
    best_detectors = {k: v for k, v in edge_maps.items() 
                      if shapley_values.get(k, 0) > 0.1}
    if len(best_detectors) >= 2:
        fusion_best = fusion_vote_majoritaire(best_detectors, threshold=0.5)
        metrics_best = evaluator.compute_metrics(fusion_best, ground_truth)
    else:
        fusion_best = fusion_simple
        metrics_best = metrics_simple

    # Comparaison
    print("\n" + "="*60)
    print("COMPARAISON DES MÉTHODES DE FUSION")
    print("="*60)
    
    print("\n📊 1. Fusion Vote Majoritaire (3 détecteurs):")
    for metric, value in metrics_simple.items():
        print(f"   {metric}: {value:.4f}")

    print("\n📊 2. Fusion Pondérée Shapley (seuil 0.5):")
    for metric, value in metrics_shapley.items():
        print(f"   {metric}: {value:.4f}")

    print("\n📊 3. Fusion Shapley Adaptive:")
    for metric, value in metrics_adaptive.items():
        print(f"   {metric}: {value:.4f}")

    print("\n📊 4. Fusion Meilleurs Détecteurs (Sobel+Prewitt):")
    for metric, value in metrics_best.items():
        print(f"   {metric}: {value:.4f}")

    # Comparaisons
    print("\n" + "-"*50)
    print("AMÉLIORATIONS PAR RAPPORT AU VOTE MAJORITAIRE")
    print("-"*50)
    base_f1 = metrics_simple['f1_score']
    print(f"   Shapley Pondéré:  {metrics_shapley['f1_score'] - base_f1:+.4f}")
    print(f"   Shapley Adaptive: {metrics_adaptive['f1_score'] - base_f1:+.4f}")
    print(f"   Meilleurs Détect: {metrics_best['f1_score'] - base_f1:+.4f}")

    # Visualisations
    print("\n--- Génération des visualisations ---")

    # 1. Tous les détecteurs
    visualize_detectors(
        image, edge_maps, ground_truth,
        save_path=str(results_dir / f"{image_name}_detectors.png")
    )

    # 2. Valeurs de Shapley
    visualize_shapley_values(
        shapley_values,
        save_path=str(results_dir / f"{image_name}_shapley.png")
    )

    # 3. Comparaison des fusions
    visualize_fusion_results(
        ground_truth, fusion_simple, fusion_adaptive, shapley_values,
        save_path=str(results_dir / f"{image_name}_fusion.png")
    )

    return {
        'image_name': image_name,
        'shapley_values': shapley_values,
        'metrics_vote_majoritaire': metrics_simple,
        'metrics_shapley_pondere': metrics_shapley,
        'metrics_shapley_adaptive': metrics_adaptive,
        'metrics_best_detectors': metrics_best,
        'individual_scores': individual_scores,
        'all_coalition_gains': all_gains
    }


def export_results(all_results: dict, results_dir: Path):
    """
    Exporte tous les résultats vers des fichiers CSV et JSON.
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # 1. Export CSV - Résumé des résultats
    csv_path = results_dir / f"resultats_{timestamp}.csv"
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        
        # En-tête
        writer.writerow([
            'Image', 
            'Shapley_Sobel', 'Shapley_Laplacian', 'Shapley_Prewitt',
            'F1_Vote_Maj', 'F1_Shapley_Pond', 'F1_Shapley_Adapt', 'F1_Best_Detect',
            'Meilleure_Methode', 'Meilleur_F1'
        ])
        
        # Données
        for img_name, results in all_results.items():
            shapley = results['shapley_values']
            m_vote = results['metrics_vote_majoritaire']
            m_pond = results['metrics_shapley_pondere']
            m_adapt = results['metrics_shapley_adaptive']
            m_best = results['metrics_best_detectors']
            
            # Trouver la meilleure méthode
            scores = {
                'Vote_Majoritaire': m_vote['f1_score'],
                'Shapley_Pondere': m_pond['f1_score'],
                'Shapley_Adaptive': m_adapt['f1_score'],
                'Best_Detectors': m_best['f1_score']
            }
            best_method = max(scores, key=scores.get)
            best_f1 = scores[best_method]
            
            writer.writerow([
                img_name,
                shapley.get('sobel', 0),
                shapley.get('laplacian', 0),
                shapley.get('prewitt', 0),
                m_vote['f1_score'],
                m_pond['f1_score'],
                m_adapt['f1_score'],
                m_best['f1_score'],
                best_method,
                best_f1
            ])
    
    print(f"\n📊 Résultats CSV exportés: {csv_path}")
    
    # 2. Export JSON - Résultats détaillés
    json_path = results_dir / f"resultats_details_{timestamp}.json"
    
    # Convertir les types numpy en types Python natifs
    def convert_to_serializable(obj):
        if isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {k: convert_to_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_to_serializable(i) for i in obj]
        return obj
    
    json_data = convert_to_serializable(all_results)
    
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(json_data, f, indent=2, ensure_ascii=False)
    
    print(f"📋 Résultats JSON exportés: {json_path}")
    
    return csv_path, json_path


def main():
    """Fonction principale."""
    print_header()

    # Créer le dossier results
    results_dir = create_results_directory()

    # Trouver les images dans data/images
    images_dir = Path(__file__).parent / "data" / "images"

    if not images_dir.exists():
        images_dir.mkdir(parents=True, exist_ok=True)
        print(f"⚠️  Dossier créé: {images_dir}")
        print("   Veuillez y placer des images pour l'analyse.")
        return

    # Lister toutes les images disponibles
    image_extensions = ['.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff']
    all_images = [f for f in images_dir.iterdir()
                  if f.suffix.lower() in image_extensions]

    if not all_images:
        print(f"⚠️  Aucune image trouvée dans: {images_dir}")
        return

    # Filtrer selon la configuration IMAGES_TO_PROCESS
    if IMAGES_TO_PROCESS == "all":
        images = all_images
        print(f"📁 Mode: Traiter TOUTES les images ({len(images)} images)")
    else:
        # Filtrer les images spécifiées
        images = [img for img in all_images if img.name in IMAGES_TO_PROCESS]
        print(f"📁 Mode: Traiter {len(IMAGES_TO_PROCESS)} image(s) spécifique(s)")
        
        # Vérifier les images manquantes
        found_names = [img.name for img in images]
        missing = [name for name in IMAGES_TO_PROCESS if name not in found_names]
        if missing:
            print(f"⚠️  Images non trouvées: {missing}")

    if not images:
        print("❌ Aucune image à traiter!")
        return

    print(f"\n� Images à traiter:")
    for img in images:
        print(f"   - {img.name}")

    # Analyser chaque image
    all_results = {}
    for image_path in images:
        try:
            results = analyze_image(str(image_path), results_dir)
            all_results[image_path.name] = results
        except Exception as e:
            print(f"❌ Erreur pour {image_path.name}: {e}")
            import traceback
            traceback.print_exc()

    # Exporter les résultats
    if all_results:
        csv_path, json_path = export_results(all_results, results_dir)
        
        # Résumé final
        print("\n" + "="*70)
        print("RÉSUMÉ FINAL")
        print("="*70)
        
        for img_name, results in all_results.items():
            print(f"\n📷 {img_name}:")
            print(f"   Valeurs de Shapley:")
            for player, value in results['shapley_values'].items():
                print(f"      {player}: {value:.4f}")
            
            # Afficher les F1 de chaque méthode
            m_vote = results['metrics_vote_majoritaire']
            m_pond = results['metrics_shapley_pondere']
            m_adapt = results['metrics_shapley_adaptive']
            m_best = results['metrics_best_detectors']
            
            print(f"   Scores F1:")
            print(f"      Vote Majoritaire:    {m_vote['f1_score']:.4f}")
            print(f"      Shapley Pondéré:     {m_pond['f1_score']:.4f}")
            print(f"      Shapley Adaptatif:   {m_adapt['f1_score']:.4f}")
            print(f"      Meilleurs Détect.:   {m_best['f1_score']:.4f}")
            
            # Meilleure méthode
            scores = {
                'Vote Majoritaire': m_vote['f1_score'],
                'Shapley Pondéré': m_pond['f1_score'],
                'Shapley Adaptatif': m_adapt['f1_score'],
                'Meilleurs Détecteurs': m_best['f1_score']
            }
            best = max(scores, key=scores.get)
            print(f"   ✅ Meilleure: {best} ({scores[best]:.4f})")
        
        print("\n" + "="*70)
        print("FICHIERS GÉNÉRÉS")
        print("="*70)
        print(f"   📊 CSV:  {csv_path}")
        print(f"   📋 JSON: {json_path}")
        print(f"   🖼️  Images: {results_dir}")


if __name__ == "__main__":
    main()
