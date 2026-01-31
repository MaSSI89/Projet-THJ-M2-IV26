"""
Interface Graphique pour la Présentation
Fusion de Détecteurs de Contours par Théorie des Jeux
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import cv2
import numpy as np
from PIL import Image, ImageTk
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import os
from pathlib import Path

from src.detectors import EdgeDetectors, load_image
from src.coalition_game import create_game_from_detectors
from src.fusion import (fusion_vote_majoritaire, fusion_ponderee, 
                        fusion_shapley_adaptive)
from src.evaluation import EdgeDetectionEvaluator
from datetime import datetime
import json
import csv


class EdgeDetectionGameTheoryApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Théorie des Jeux pour la Fusion de Détecteurs de Contours")
        self.root.geometry("1400x900")
        self.root.configure(bg='#f0f0f0')
        
        # Variables
        self.current_image = None
        self.current_image_path = None
        self.edge_maps = {}
        self.ground_truth = None
        self.shapley_values = {}
        self.game = None
        self.detectors = EdgeDetectors()
        self.evaluator = EdgeDetectionEvaluator()
        self.individual_scores = {}
        self.all_metrics = {}
        
        # Interface
        self.create_widgets()
        
    def create_widgets(self):
        """Crée l'interface graphique."""
        
        # ============ TITRE ============
        title_frame = tk.Frame(self.root, bg='#2c3e50', height=80)
        title_frame.pack(fill=tk.X, pady=(0, 10))
        
        title_label = tk.Label(
            title_frame,
            text="🎮 Théorie des Jeux Coopératifs pour la Vision par Ordinateur",
            font=('Arial', 18, 'bold'),
            bg='#2c3e50',
            fg='white'
        )
        title_label.pack(pady=20)
        
        subtitle_label = tk.Label(
            title_frame,
            text="Fusion Intelligente de Détecteurs de Contours via Valeurs de Shapley",
            font=('Arial', 12),
            bg='#2c3e50',
            fg='#ecf0f1'
        )
        subtitle_label.pack()
        
        # ============ ZONE PRINCIPALE ============
        main_container = tk.Frame(self.root, bg='#f0f0f0')
        main_container.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Panel gauche - Contrôles
        left_panel = tk.Frame(main_container, bg='white', relief=tk.RAISED, bd=2)
        left_panel.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))
        left_panel.config(width=300)
        
        # Panel droit - Visualisation
        right_panel = tk.Frame(main_container, bg='white', relief=tk.RAISED, bd=2)
        right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        
        # ============ CONTRÔLES (GAUCHE) ============
        self.create_control_panel(left_panel)
        
        # ============ VISUALISATION (DROITE) ============
        self.create_visualization_panel(right_panel)
        
    def create_control_panel(self, parent):
        """Crée le panel de contrôle."""
        
        # Section 1: Sélection d'image
        section1 = tk.LabelFrame(parent, text="📁 1. Charger une Image", 
                                 font=('Arial', 11, 'bold'), bg='white', padx=10, pady=10)
        section1.pack(fill=tk.X, padx=10, pady=10)
        
        btn_load = tk.Button(section1, text="Parcourir...", 
                            command=self.load_image_dialog,
                            bg='#3498db', fg='white', font=('Arial', 10, 'bold'),
                            relief=tk.RAISED, cursor='hand2')
        btn_load.pack(fill=tk.X, pady=5)
        
        # Images prédéfinies
        tk.Label(section1, text="Ou sélectionner:", bg='white', 
                font=('Arial', 9)).pack(anchor=tk.W)
        
        self.image_listbox = tk.Listbox(section1, height=5, font=('Arial', 9))
        self.image_listbox.pack(fill=tk.X, pady=5)
        self.image_listbox.bind('<<ListboxSelect>>', self.on_image_select)
        
        # Charger les images disponibles
        self.load_available_images()
        
        # Section 2: Détecteurs
        section2 = tk.LabelFrame(parent, text="🔍 2. Détecteurs (Joueurs)", 
                                font=('Arial', 11, 'bold'), bg='white', padx=10, pady=10)
        section2.pack(fill=tk.X, padx=10, pady=10)
        
        btn_detect = tk.Button(section2, text="▶️ Appliquer les Détecteurs", 
                              command=self.apply_detectors,
                              bg='#27ae60', fg='white', font=('Arial', 10, 'bold'),
                              relief=tk.RAISED, cursor='hand2')
        btn_detect.pack(fill=tk.X, pady=5)
        
        info_text = "Joueurs:\n• Sobel\n• Laplacian\n• Prewitt\n\nGround Truth:\n• Canny"
        tk.Label(section2, text=info_text, bg='white', justify=tk.LEFT,
                font=('Arial', 9)).pack(anchor=tk.W, pady=5)
        
        # Section 3: Jeu Coopératif
        section3 = tk.LabelFrame(parent, text="🎲 3. Jeu Coopératif", 
                                font=('Arial', 11, 'bold'), bg='white', padx=10, pady=10)
        section3.pack(fill=tk.X, padx=10, pady=10)
        
        btn_shapley = tk.Button(section3, text="📊 Calculer Shapley", 
                               command=self.calculate_shapley,
                               bg='#e74c3c', fg='white', font=('Arial', 10, 'bold'),
                               relief=tk.RAISED, cursor='hand2')
        btn_shapley.pack(fill=tk.X, pady=5)
        
        tk.Label(section3, text="Valeur de Shapley:\nφᵢ(v) = contribution\nmarginale du joueur i",
                bg='white', font=('Arial', 8, 'italic'), justify=tk.LEFT).pack(anchor=tk.W, pady=5)
        
        # Section 4: Fusion
        section4 = tk.LabelFrame(parent, text="🔀 4. Méthodes de Fusion", 
                                font=('Arial', 11, 'bold'), bg='white', padx=10, pady=10)
        section4.pack(fill=tk.X, padx=10, pady=10)
        
        btn_fusion = tk.Button(section4, text="⚡ Fusionner & Comparer", 
                              command=self.compare_fusion_methods,
                              bg='#9b59b6', fg='white', font=('Arial', 10, 'bold'),
                              relief=tk.RAISED, cursor='hand2')
        btn_fusion.pack(fill=tk.X, pady=5)
        
        # Section 5: Export
        section5 = tk.LabelFrame(parent, text="💾 5. Exporter", 
                                font=('Arial', 11, 'bold'), bg='white', padx=10, pady=10)
        section5.pack(fill=tk.X, padx=10, pady=10)
        
        btn_export = tk.Button(section5, text="📊 Exporter Résultats", 
                              command=self.export_results,
                              bg='#16a085', fg='white', font=('Arial', 10, 'bold'),
                              relief=tk.RAISED, cursor='hand2')
        btn_export.pack(fill=tk.X, pady=5)
        
        # Section 6: Reset
        btn_reset = tk.Button(parent, text="🔄 Recommencer", 
                             command=self.reset_all,
                             bg='#95a5a6', fg='white', font=('Arial', 10, 'bold'),
                             relief=tk.RAISED, cursor='hand2')
        btn_reset.pack(side=tk.BOTTOM, fill=tk.X, padx=10, pady=10)
        
    def create_visualization_panel(self, parent):
        """Crée le panel de visualisation."""
        
        # Notebook avec onglets
        self.notebook = ttk.Notebook(parent)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Onglet 1: Image & Détecteurs
        self.tab1 = tk.Frame(self.notebook, bg='white')
        self.notebook.add(self.tab1, text="📷 Image & Détecteurs")
        
        # Onglet 2: Coalitions & Shapley
        self.tab2 = tk.Frame(self.notebook, bg='white')
        self.notebook.add(self.tab2, text="🎲 Coalitions & Shapley")
        
        # Onglet 3: Comparaison Fusion
        self.tab3 = tk.Frame(self.notebook, bg='white')
        self.notebook.add(self.tab3, text="📊 Comparaison Fusion")
        
        # Onglet 4: Métriques Détaillées
        self.tab4 = tk.Frame(self.notebook, bg='white')
        self.notebook.add(self.tab4, text="📈 Métriques Détaillées")
        
        # Onglet 5: Explication
        self.tab5 = tk.Frame(self.notebook, bg='white')
        self.notebook.add(self.tab5, text="📚 Théorie")
        
        self.setup_tab_contents()
        
    def setup_tab_contents(self):
        """Configure le contenu des onglets."""
        
        # Tab 1: Canvas pour les images
        self.canvas_tab1 = tk.Canvas(self.tab1, bg='white')
        self.canvas_tab1.pack(fill=tk.BOTH, expand=True)
        
        # Tab 2: Canvas pour Shapley
        self.canvas_tab2 = tk.Canvas(self.tab2, bg='white')
        self.canvas_tab2.pack(fill=tk.BOTH, expand=True)
        
        # Tab 3: Canvas pour comparaison
        self.canvas_tab3 = tk.Canvas(self.tab3, bg='white')
        self.canvas_tab3.pack(fill=tk.BOTH, expand=True)
        
        # Tab 4: Canvas pour métriques
        self.canvas_tab4 = tk.Canvas(self.tab4, bg='white')
        self.canvas_tab4.pack(fill=tk.BOTH, expand=True)
        
        # Tab 5: Texte explicatif
        self.create_theory_tab()
        5
    def create_theory_tab(self):
        """Crée l'onglet théorique."""
        
        text_frame = tk.Frame(self.tab4, bg='white')
        text_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
        
        # Scroll
        scrollbar = tk.Scrollbar(text_frame)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        text_widget = tk.Text(text_frame, wrap=tk.WORD, font=('Arial', 11),
                             yscrollcommand=scrollbar.set, bg='#fafafa')
        text_widget.pack(fill=tk.BOTH, expand=True)
        scrollbar.config(command=text_widget.yview)
        
        theory_text = """
🎓 THÉORIE DES JEUX COOPÉRATIFS POUR LA FUSION DE DÉTECTEURS

═══════════════════════════════════════════════════════════

📌 PROBLÉMATIQUE
────────────────
En vision par ordinateur, plusieurs algorithmes de détection de contours existent :
• Sobel, Laplacian, Prewitt, Canny, etc.

Question : Comment combiner intelligemment leurs résultats ?
→ Solution : Théorie des jeux coopératifs + Valeur de Shapley


🎮 MODÉLISATION PAR JEU COOPÉRATIF
──────────────────────────────────
• JOUEURS (N) : Les détecteurs {Sobel, Laplacian, Prewitt}
• COALITION (S) : Un sous-ensemble de joueurs
• FONCTION DE GAIN v(S) : Qualité de la fusion de la coalition S
  ➜ Mesurée par F1-Score vs Ground Truth (Canny)


📐 VALEUR DE SHAPLEY
────────────────────
La valeur de Shapley φᵢ(v) mesure la contribution marginale moyenne 
du joueur i à toutes les coalitions possibles.

Formule :
φᵢ(v) = Σ [|S|!(n-|S|-1)!/n!] × [v(S∪{i}) - v(S)]
        S⊆N\{i}

Propriétés garanties :
✓ Efficacité : Σφᵢ = v(N)
✓ Symétrie : Joueurs équivalents ont même valeur
✓ Linéarité : Additivité des gains
✓ Joueur nul : Contribution nulle → Shapley nulle


🔀 MÉTHODES DE FUSION
─────────────────────

1️⃣ VOTE MAJORITAIRE
   • Poids égaux pour tous les détecteurs
   • Pixel = contour si ≥50% votent "oui"
   
2️⃣ FUSION PONDÉRÉE SHAPLEY
   • Poids = Valeurs de Shapley
   • Favorise les détecteurs contributifs
   
3️⃣ FUSION ADAPTIVE
   • Exclut les détecteurs à Shapley négatif
   • Ne garde que les "bons joueurs"


📊 RÉSULTATS ATTENDUS
─────────────────────
Les méthodes basées sur Shapley surpassent le vote majoritaire car :
• Elles pondèrent selon la vraie contribution
• Elles excluent les détecteurs nuisibles
• Elles optimisent la coalition finale


💡 AVANTAGE DE CETTE APPROCHE
──────────────────────────────
Au lieu de traiter tous les détecteurs également, on mesure 
objectivement leur contribution réelle au résultat final !

═══════════════════════════════════════════════════════════
"""
        
        text_widget.insert('1.0', theory_text)
        text_widget.config(state=tk.DISABLED)  # Read-only
        
    def load_available_images(self):
        """Charge la liste des images disponibles."""
        images_dir = Path(__file__).parent / "data" / "images"
        if images_dir.exists():
            images = [f.name for f in images_dir.glob("*.jpg")]
            for img in sorted(images):
                self.image_listbox.insert(tk.END, img)
                
    def load_image_dialog(self):
        """Dialogue de sélection d'image."""
        filepath = filedialog.askopenfilename(
            title="Sélectionner une image",
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp"), ("Tous", "*.*")]
        )
        if filepath:
            self.load_image(filepath)
            
    def on_image_select(self, event):
        """Gestion de la sélection dans la listbox."""
        selection = self.image_listbox.curselection()
        if selection:
            img_name = self.image_listbox.get(selection[0])
            img_path = Path(__file__).parent / "data" / "images" / img_name
            self.load_image(str(img_path))
            
    def load_image(self, filepath):
        """Charge une image."""
        try:
            self.current_image = load_image(filepath)
            self.current_image_path = filepath
            self.reset_analysis()
            self.display_original_image()
            messagebox.showinfo("Succès", f"Image chargée !\n{Path(filepath).name}")
        except Exception as e:
            messagebox.showerror("Erreur", f"Erreur de chargement:\n{e}")
            
    def display_original_image(self):
        """Affiche l'image originale."""
        if self.current_image is None:
            return
            
        # Effacer le canvas
        for widget in self.canvas_tab1.winfo_children():
            widget.destroy()
            
        fig = Figure(figsize=(10, 6))
        ax = fig.add_subplot(111)
        
        if len(self.current_image.shape) == 3:
            ax.imshow(cv2.cvtColor(self.current_image, cv2.COLOR_BGR2RGB))
        else:
            ax.imshow(self.current_image, cmap='gray')
            
        ax.set_title('Image Originale', fontsize=14, fontweight='bold')
        ax.axis('off')
        
        canvas = FigureCanvasTkAgg(fig, self.canvas_tab1)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
    def apply_detectors(self):
        """Applique tous les détecteurs."""
        if self.current_image is None:
            messagebox.showwarning("Attention", "Veuillez d'abord charger une image !")
            return
            
        try:
            # Ground truth
            self.ground_truth = self.detectors.get_ground_truth(self.current_image)
            
            # Détecteurs
            self.edge_maps = self.detectors.detect_all(self.current_image)
            
            # Calculer les scores individuels
            self.individual_scores = {}
            for name, edge_map in self.edge_maps.items():
                metrics = self.evaluator.compute_metrics(edge_map, self.ground_truth)
                self.individual_scores[name] = metrics
            
            self.display_detectors()
            self.display_individual_scores()
            messagebox.showinfo("Succès", "Détecteurs appliqués !\nScores individuels calculés.")
            
        except Exception as e:
            messagebox.showerror("Erreur", f"Erreur lors de la détection:\n{e}")
            
    def display_detectors(self):
        """Affiche tous les détecteurs."""
        # Effacer
        for widget in self.canvas_tab1.winfo_children():
            widget.destroy()
            
        fig = Figure(figsize=(12, 8))
        
        # 2x3 grid
        ax1 = fig.add_subplot(2, 3, 1)
        ax2 = fig.add_subplot(2, 3, 2)
        ax3 = fig.add_subplot(2, 3, 3)
        ax4 = fig.add_subplot(2, 3, 4)
        ax5 = fig.add_subplot(2, 3, 5)
        ax6 = fig.add_subplot(2, 3, 6)
        
        # Original
        if len(self.current_image.shape) == 3:
            ax1.imshow(cv2.cvtColor(self.current_image, cv2.COLOR_BGR2RGB))
        else:
            ax1.imshow(self.current_image, cmap='gray')
        ax1.set_title('Image Originale', fontweight='bold')
        ax1.axis('off')
        
        # Ground Truth
        ax2.imshow(self.ground_truth, cmap='gray')
        ax2.set_title('Ground Truth (Canny)', fontweight='bold', color='green')
        ax2.axis('off')
        
        # Détecteurs
        axes = [ax4, ax5, ax6]
        for idx, (name, edge_map) in enumerate(self.edge_maps.items()):
            axes[idx].imshow(edge_map, cmap='gray')
            axes[idx].set_title(f'Joueur: {name.capitalize()}', fontweight='bold')
            axes[idx].axis('off')
        
    
    def display_individual_scores(self):
        """Affiche les scores individuels des détecteurs dans l'onglet métriques."""
        if not self.individual_scores:
            return
            
        for widget in self.canvas_tab4.winfo_children():
            widget.destroy()
            
        fig = Figure(figsize=(12, 8))
        
        # Tableau comparatif
        ax = fig.add_subplot(111)
        ax.axis('off')
        
        # Créer le tableau
        detectors = list(self.individual_scores.keys())
        metrics_names = ['F1-Score', 'Precision', 'Recall', 'Accuracy', 'IoU']
        
        table_data = []
        table_data.append(['Détecteur'] + metrics_names)
        
        for detector in detectors:
            scores = self.individual_scores[detector]
            row = [detector.capitalize()]
            row.append(f"{scores['f1_score']:.4f}")
            row.append(f"{scores['precision']:.4f}")
            row.append(f"{scores['recall']:.4f}")
            row.append(f"{scores['accuracy']:.4f}")
            row.append(f"{scores['iou']:.4f}")
            table_data.append(row)
        
        # Créer le tableau matplotlib
        table = ax.table(cellText=table_data, cellLoc='center', loc='center',
                        colWidths=[0.15] + [0.15]*5)
        table.auto_set_font_size(False)
        table.set_fontsize(11)
        table.scale(1, 2.5)
        
        # Styliser l'en-tête
        for i in range(len(metrics_names) + 1):
            cell = table[(0, i)]
            cell.set_facecolor('#3498db')
            cell.set_text_props(weight='bold', color='white')
        
        # Colorier les cellules selon les valeurs
        for i in range(1, len(table_data)):
            for j in range(1, len(table_data[i])):
                cell = table[(i, j)]
                value = float(table_data[i][j])
                if value > 0.7:
                    cell.set_facecolor('#d5f4e6')  # Vert clair
                elif value > 0.5:
                    cell.set_facecolor('#fff3cd')  # Jaune clair
                else:
                    cell.set_facecolor('#f8d7da')  # Rouge clair
        
        ax.set_title('Performance Individuelle des Détecteurs', 
                    fontsize=16, fontweight='bold', pad=20)
        
        fig.tight_layout()
        
        canvas = FigureCanvasTkAgg(fig, self.canvas_tab4)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        ax3.axis('off')
        
        fig.tight_layout()
        
        canvas = FigureCanvasTkAgg(fig, self.canvas_tab1)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
    def calculate_shapley(self):
        """Calcule les valeurs de Shapley."""
        if not self.edge_maps:
            messagebox.showwarning("Attention", "Appliquez d'abord les détecteurs !")
            return
            
        try:
            # Créer le jeu
            self.game = create_game_from_detectors(
                self.edge_maps,
                self.ground_truth,
                fusion_method='vote',
                gain_metric='f1_score'
            )
            
            # Calculer Shapley
            seFusion des meilleurs détecteurs (Shapley > 0.1)
            best_detectors = {k: v for k, v in self.edge_maps.items() 
                            if self.shapley_values.get(k, 0) > 0.1}
            if len(best_detectors) >= 2:
                fusion_best = fusion_vote_majoritaire(best_detectors, threshold=0.5)
            else:
                fusion_best = fusion_vote
            
            # Métriques
            metrics_vote = self.evaluator.compute_metrics(fusion_vote, self.ground_truth)
            metrics_shapley = self.evaluator.compute_metrics(fusion_shapley, self.ground_truth)
            metrics_adaptive = self.evaluator.compute_metrics(fusion_adaptive, self.ground_truth)
            metrics_best = self.evaluator.compute_metrics(fusion_best, self.ground_truth)
            
            # Stocker pour export
            self.all_metrics = {
                'vote_majoritaire': metrics_vote,
                'shapley_pondere': metrics_shapley,
                'shapley_adaptive': metrics_adaptive,
                'best_detectors': metrics_best
            }
            
            self.display_fusion_comparison( f_best,
                                  m_vote, m_shapley, m_adaptive, m_best):
        """Affiche la comparaison des fusions."""
        # Effacer
        for widget in self.canvas_tab3.winfo_children():
            widget.destroy()
            
        fig = Figure(figsize=(14, 10))
        
        # Images - 2x3 grid
        ax1 = fig.add_subplot(3, 3, 1)
        ax2 = fig.add_subplot(3, 3, 2)
        ax3 = fig.add_subplot(3, 3, 3)
        ax4 = fig.add_subplot(3, 3, 4)
        ax5 = fig.add_subplot(3, 3, 5)
        
        ax1.imshow(self.ground_truth, cmap='gray')
        ax1.set_title('Ground Truth (Canny)', fontweight='bold', color='green', fontsize=11)
        ax1.axis('off')
        
        ax2.imshow(f_vote, cmap='gray')
        ax2.set_title(f'Vote Majoritaire\nF1={m_vote["f1_score"]:.4f}', fontweight='bold', fontsize=10)
        ax2.axis('off')
        
        ax3.imshow(f_shapley, cmap='gray')
        ax3.set_title(f'Shapley Pondéré\nF1={m_shapley["f1_score"]:.4f}', fontweight='bold', fontsize=10)
        ax3.axis('off')
        
        ax4.imshow(f_adaptive, cmap='gray')
        ax4.set_title(f'Shapley Adaptatif\nF1={m_adaptive["f1_score"]:.4f}', fontweight='bold', fontsize=10)
        ax4.axis('off')
        
        ax5.imshow(f_best, cmap='gray')
        ax5.set_title(f'Meilleurs Détecteurs\nF1={m_best["f1_score"]:.4f}', fontweight='bold', fontsize=10)
        ax5.axis('off')
        
        # Barres de comparaison
        ax6 = fig.add_subplot(3, 1, 3)
        
        methods = ['Vote\nMajoritaire', 'Shapley\nPondéré', 'Shapley\nAdaptif', 'Meilleurs\nDétecteurs']
        f1_scores = [m_vote['f1_score'], m_shapley['f1_score'], m_adaptive['f1_score'], m_best['f1_score']]
        colors_bar = ['#3498db', '#e74c3c', '#9b59b6', '#27ae60top',
                    fontweight='bold', fontsize=11)
        
        # Tableau des coalitions
        ax2 = fig.add_subplot(2, 1, 2)
        ax2.axis('off')
        
        all_gains = self.game.get_all_coalition_gains()
        
        coalition_text = "GAINS DES COALITIONS v(S):\n" + "="*50 + "\n\n"
        for coalition, gain in sorted(all_gains.items(), key=lambda x: x[1], reverse=True):
            coalition_text += f"{coalition:30s} → {gain:.4f}\n"
            
        coalition_text += "\n" + "="*50 + "\n"
        coalition_text += f"Propriété d'efficacité: Σφᵢ = {sum(values):.4f} = v(N) = {self.game.coalition_gain(players):.4f}"
        
        ax2.text(0.05, 0.95, coalition_text, transform=ax2.transAxes,
                fontsize=10, verticalalignment='top', family='monospace',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
        
        fig.tight_layout()
        
        canvas = FigureCanvasTkAgg(fig, self.canvas_tab2)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
    def compare_fusion_methods(self):
        """Compare les différentes méthodes de fusion."""
        if not self.shapley_values:
            messagebox.showwarning("Attention", "Calculez d'abord les valeurs de Shapley !")
            return
            
        try:
            # Fusions
            fusion_vote = fusion_vote_majoritaire(self.edge_maps)
            fusion_shapley = fusion_ponderee(self.edge_maps, self.shapley_values)
            fusion_adaptive = fusion_shapley_adaptive(self.edge_maps, self.shapley_values)
            
            # Métriques
            metrics_vote = self.evaluator.compute_metrics(fusion_vote, self.ground_truth)
            metrics_shapley = self.evaluator.compute_metrics(fusion_shapley, self.ground_truth)
            metrics_adaptive = self.evaluator.compute_metrics(fusion_adaptive, self.ground_truth)
            
            self.display_fusion_comparison(
                fusion_vote, fusion_shapley, fusion_adaptive,
                metrics_vote, metrics_shapley, metrics_adaptive
            )
            
            messagebox.showinfo("Succès", "Comparaison effectuée !")
            
        except Exception as e:
            messagebox.showerror("Erreur", f"Erreur de fusion:\n{e}")
            
    def display_fusion_comparison(self, f_vote, f_shapley, f_adaptive,
                                  m_vote, m_shapley, m_adaptive):
        """Affiche la comparaison des fusions."""
        # Effacer
        for widge6.bar(methods, f1_scores, color=colors_bar, edgecolor='black', linewidth=2)
        ax6.set_ylabel('F1-Score', fontsize=12, fontweight='bold')
        ax6.set_title('Comparaison des Performances (F1-Score)', fontsize=14, fontweight='bold')
        ax6.set_ylim(0, 1)
        ax6.grid(axis='y', alpha=0.3)
        
        # Annotations
        for bar, score in zip(bars, f1_scores):
            height = bar.get_height()
            ax6.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                    f'{score:.4f}', ha='center', va='bottom',
                    fontweight='bold', fontsize=11)
        
        # Améliorations
        base_f1 = m_vote['f1_score']
        improvement_shapley = ((m_shapley['f1_score'] - base_f1) / base_f1) * 100 if base_f1 > 0 else 0
        improvement_adaptive = ((m_adaptive['f1_score'] - base_f1) / base_f1) * 100 if base_f1 > 0 else 0
        improvement_best = ((m_best['f1_score'] - base_f1) / base_f1) * 100 if base_f1 > 0 else 0
        
        info_text = f"📈 AMÉLIORATION vs VOTE MAJORITAIRE:\n"
        info_text += f"   • Shapley Pondéré:      {improvement_shapley:+.2f}%\n"
        info_text += f"   • Shapley Adaptatif:    {improvement_adaptive:+.2f}%\n"
        info_text += f"   • Meilleurs Détecteurs: {improvement_best:+.2f}%"
        
        ax6.text(0.02, 0.98, info_text, transform=ax6.transAxes,
                fontsize=10ison
        ax4 = fig.add_subplot(2, 1, 2)
        
        methods = ['Vote\nMajoritaire', 'Shapley\nPondéré', 'Shapley\nAdaptif']
        f1_scores = [m_vote['f1_score'], m_shapley['f1_score'], m_adaptive['f1_score']]
    
    def display_detailed_metrics(self):
        """Affiche toutes les métriques détaillées dans l'onglet 4."""
        if not self.all_metrics:
            return
            
        for widget in self.canvas_tab4.winfo_children():
            widget.destroy()
            
        fig = Figure(figsize=(14, 10))
        
        # Tableau comparatif de toutes les métriques
        ax1 = fig.add_subplot(2, 1, 1)
        ax1.axis('off')
        
        methods = ['Vote Majoritaire', 'Shapley Pondéré', 'Shapley Adaptatif', 'Meilleurs Détecteurs']
        metrics_names = ['F1-Score', 'Precision', 'Recall', 'Accuracy', 'IoU']
        
        table_data = []
        table_data.append(['Méthode'] + metrics_names)
        
        for method_key, method_name in zip(['vote_majoritaire', 'shapley_pondere', 'shapley_adaptive', 'best_detectors'], 
                                           methods):
            if method_key in self.all_metrics:
                scores = self.all_metrics[method_key]
                row = [m
        self.individual_scores = {}
        self.all_metrics = {}ethod_name]
                row.append(f"{scores['f1_score']:.4f}")
                row.append(f"{scores['precision']:.4f}")
                row.append(f"{scores['recall']:.4f}")
                row.append(f"{scores['accuracy']:.4f}")
                row.append(f"{scores['iou']:.4f}")
                table_data.append(row)
        
        table = ax1.table(cellText=table_data, cellLoc='center', loc='center',
                         colWidths=[0.2] + [0.15]*5)
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 2.5)
        
        # Styliser
        for i in range(len(metrics_names) + 1):
            cell = table[(0, i)]
            cell.set_facecolor('#2c3e50')
            cell.set_text_props(weight='bold', color='white')
        
        # Trouver la meilleure valeur pour chaque métrique
        for metric_idx in range(1, len(metrics_names) + 1):
            values = [float(table_data[i][metric_idx]) for i in range(1, len(table_data))]
        for widget in self.canvas_tab4.winfo_children():
            widget.destroy()
            max_value = max(values)
            for row_idx in range(1, len(table_data)):
                cell = table[(row_idx, metric_idx)]
                value = float(table_data[row_idx][metric_idx])
                if value == max_value:
                    cell.set_facecolor('#27ae60')  # Vert pour le meilleur
                    cell.set_text_props(weight='bold', color='white')
                elif value >= max_value * 0.95:
                    cell.set_facecolor('#d5f4e6')  # Vert clair
                else:
                    cell.set_facecolor('#fff3cd')  # Jaune
        
        ax1.set_title('Tableau Comparatif de Toutes les Métriques', 
                     fontsize=14, fontweight='bold', pad=20)
        
        # Graphique radar (si possible) ou barres groupées
        ax2 = fig.add_subplot(2, 1, 2)
        
        x = np.arange(len(metrics_names))
        width = 0.2
        
        for i, (method_key, method_name) in enumerate(zip(['vote_majoritaire', 'shapley_pondere', 'shapley_adaptive', 'best_detectors'], 
                                                          methods)):
            if method_key in self.all_metrics:
                scores = self.all_metrics[method_key]
                values = [scores['f1_score'], scores['precision'], scores['recall'], 
                         scores['accuracy'], scores['iou']]
                ax2.bar(x + i*width, values, width, label=method_name, alpha=0.8)
        
        ax2.set_xlabel('Métriques', fontsize=12, fontweight='bold')
        ax2.set_ylabel('Score', fontsize=12, fontweight='bold')
        ax2.set_title('Comparaison Visuelle de Toutes les Métriques', fontsize=14, fontweight='bold')
        ax2.set_xticks(x + width * 1.5)
        ax2.set_xticklabels(metrics_names)
        ax2.legend(loc='upper right')
        ax2.set_ylim(0, 1)
        ax2.grid(axis='y', alpha=0.3)
        
        fig.tight_layout()
        
        canvas = FigureCanvasTkAgg(fig, self.canvas_tab4)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
    
    def export_results(self):
        """Exporte les résultats en CSV et JSON."""
        if not self.all_metrics or not self.shapley_values:
            messagebox.showwarning("Attention", "Veuillez d'abord effectuer toutes les analyses !")
            return
        
        try:
            results_dir = Path(__file__).parent / "results"
            results_dir.mkdir(exist_ok=True)
            
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            image_name = Path(self.current_image_path).stem if self.current_image_path else "unknown"
            
            # Export CSV
            csv_path = results_dir / f"gui_export_{image_name}_{timestamp}.csv"
            with open(csv_path, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                
                writer.writerow(['IMAGE', image_name])
                writer.writerow([])
                
                writer.writerow(['VALEURS DE SHAPLEY'])
                writer.writerow(['Détecteur', 'Valeur de Shapley'])
                for det, val in self.shapley_values.items():
                    writer.writerow([det, f"{val:.6f}"])
                
                writer.writerow([])
                writer.writerow(['MÉTRIQUES DE FUSION'])
                writer.writerow(['Méthode', 'F1-Score', 'Precision', 'Recall', 'Accuracy', 'IoU'])
                
                methods = {
                    'Vote Majoritaire': 'vote_majoritaire',
                    'Shapley Pondéré': 'shapley_pondere',
                    'Shapley Adaptatif': 'shapley_adaptive',
                    'Meilleurs Détecteurs': 'best_detectors'
                }
                
                for name, key in methods.items():
                    if key in self.all_metrics:
                        m = self.all_metrics[key]
                        writer.writerow([
                            name,
                            f"{m['f1_score']:.6f}",
                            f"{m['precision']:.6f}",
                            f"{m['recall']:.6f}",
                            f"{m['accuracy']:.6f}",
                            f"{m['iou']:.6f}"
                        ])
            
            # Export JSON
            json_path = results_dir / f"gui_export_{image_name}_{timestamp}.json"
            export_data = {
                'image': image_name,
                'timestamp': timestamp,
                'shapley_values': self.shapley_values,
                'individual_scores': self.individual_scores,
                'fusion_metrics': self.all_metrics,
                'coalition_gains': self.game.get_all_coalition_gains() if self.game else {}
            }
            
            with open(json_path, 'w', encoding='utf-8') as f:
                json.dump(export_data, f, indent=2, ensure_ascii=False)
            
            messagebox.showinfo("Succès", 
                              f"Résultats exportés !\n\nCSV: {csv_path.name}\nJSON: {json_path.name}")
            
        except Exception as e:
            messagebox.showerror("Erreur", f"Erreur d'export:\n{e}")
        colors_bar = ['#3498db', '#e74c3c', '#9b59b6']
        
        bars = ax4.bar(methods, f1_scores, color=colors_bar, edgecolor='black', linewidth=2)
        ax4.set_ylabel('F1-Score', fontsize=12, fontweight='bold')
        ax4.set_title('Comparaison des Performances', fontsize=14, fontweight='bold')
        ax4.set_ylim(0, 1)
        ax4.grid(axis='y', alpha=0.3)
        
        # Annotations
        for bar, score in zip(bars, f1_scores):
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                    f'{score:.4f}', ha='center', va='bottom',
                    fontweight='bold', fontsize=12)
        
        # Amélioration
        improvement_shapley = ((m_shapley['f1_score'] - m_vote['f1_score']) / m_vote['f1_score']) * 100
        improvement_adaptive = ((m_adaptive['f1_score'] - m_vote['f1_score']) / m_vote['f1_score']) * 100
        
        info_text = f"📈 Amélioration vs Vote Majoritaire:\n"
        info_text += f"   • Shapley Pondéré: {improvement_shapley:+.2f}%\n"
        info_text += f"   • Shapley Adaptif: {improvement_adaptive:+.2f}%"
        
        ax4.text(0.02, 0.98, info_text, transform=ax4.transAxes,
                fontsize=11, verticalalignment='top', fontweight='bold',
                bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.7))
        
        fig.tight_layout()
        
        canvas = FigureCanvasTkAgg(fig, self.canvas_tab3)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
    def reset_analysis(self):
        """Réinitialise l'analyse."""
        self.edge_maps = {}
        self.ground_truth = None
        self.shapley_values = {}
        self.game = None
        
    def reset_all(self):
        """Réinitialise tout."""
        self.current_image = None
        self.current_image_path = None
        self.reset_analysis()
        
        # Effacer tous les canvas
        for widget in self.canvas_tab1.winfo_children():
            widget.destroy()
        for widget in self.canvas_tab2.winfo_children():
            widget.destroy()
        for widget in self.canvas_tab3.winfo_children():
            widget.destroy()
            
        messagebox.showinfo("Reset", "Interface réinitialisée !")


def main():
    root = tk.Tk()
    app = EdgeDetectionGameTheoryApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
