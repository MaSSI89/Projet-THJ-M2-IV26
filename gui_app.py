"""
Graphical Interface for Presentation
Edge Detector Fusion using Game Theory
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
from datetime import datetime
import json
import csv

from src.detectors import EdgeDetectors, load_image
from src.coalition_game import create_game_from_detectors
from src.fusion import (fusion_vote_majoritaire, fusion_ponderee, 
                        fusion_shapley_adaptive)
from src.evaluation import EdgeDetectionEvaluator


class EdgeDetectionGameTheoryApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Game Theory for Edge Detector Fusion")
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
        self.step_by_step_mode = False
        self.current_step = 0
        
        # Interface
        self.create_widgets()
        
    def create_widgets(self):
        """Crée l'interface graphique."""
        
        # ============ TITRE ============
        title_frame = tk.Frame(self.root, bg='#2c3e50', height=80)
        title_frame.pack(fill=tk.X, pady=(0, 10))
        
        title_label = tk.Label(
            title_frame,
            text="🎮 Cooperative Game Theory for Computer Vision",
            font=('Arial', 18, 'bold'),
            bg='#2c3e50',
            fg='white'
        )
        title_label.pack(pady=20)
        
        subtitle_label = tk.Label(
            title_frame,
            text="Intelligent Edge Detector Fusion via Shapley Values",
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
        
        # Section 1: Image selection
        section1 = tk.LabelFrame(parent, text="📁 1. Load an Image", 
                                 font=('Arial', 11, 'bold'), bg='white', padx=10, pady=10)
        section1.pack(fill=tk.X, padx=10, pady=10)
        
        btn_load = tk.Button(section1, text="Browse...", 
                            command=self.load_image_dialog,
                            bg='#3498db', fg='white', font=('Arial', 10, 'bold'),
                            relief=tk.RAISED, cursor='hand2')
        btn_load.pack(fill=tk.X, pady=5)
        
        # Predefined images
        tk.Label(section1, text="Or select:", bg='white', 
                font=('Arial', 9)).pack(anchor=tk.W)
        
        self.image_listbox = tk.Listbox(section1, height=5, font=('Arial', 9))
        self.image_listbox.pack(fill=tk.X, pady=5)
        self.image_listbox.bind('<<ListboxSelect>>', self.on_image_select)
        
        # Charger les images disponibles
        self.load_available_images()
        
        # Section 2: Detectors
        section2 = tk.LabelFrame(parent, text="🔍 2. Detectors (Players)", 
                                font=('Arial', 11, 'bold'), bg='white', padx=10, pady=10)
        section2.pack(fill=tk.X, padx=10, pady=10)
        
        btn_detect = tk.Button(section2, text="▶️ Apply Detectors", 
                              command=self.apply_detectors,
                              bg='#27ae60', fg='white', font=('Arial', 10, 'bold'),
                              relief=tk.RAISED, cursor='hand2')
        btn_detect.pack(fill=tk.X, pady=5)
        
        info_text = "Players:\n• Sobel\n• Laplacian\n• Prewitt\n\nGround Truth:\n• Canny"
        tk.Label(section2, text=info_text, bg='white', justify=tk.LEFT,
                font=('Arial', 9)).pack(anchor=tk.W, pady=5)
        
        # Section 3: Cooperative Game
        section3 = tk.LabelFrame(parent, text="🎲 3. Cooperative Game", 
                                font=('Arial', 11, 'bold'), bg='white', padx=10, pady=10)
        section3.pack(fill=tk.X, padx=10, pady=10)
        
        btn_shapley = tk.Button(section3, text="📊 Calculate Shapley", 
                               command=self.calculate_shapley,
                               bg='#e74c3c', fg='white', font=('Arial', 10, 'bold'),
                               relief=tk.RAISED, cursor='hand2')
        btn_shapley.pack(fill=tk.X, pady=5)
        
        tk.Label(section3, text="Shapley Value:\nφᵢ(v) = marginal\ncontribution of player i",
                bg='white', font=('Arial', 8, 'italic'), justify=tk.LEFT).pack(anchor=tk.W, pady=5)
        
        # Section 4: Fusion
        section4 = tk.LabelFrame(parent, text="🔀 4. Fusion Methods", 
                                font=('Arial', 11, 'bold'), bg='white', padx=10, pady=10)
        section4.pack(fill=tk.X, padx=10, pady=10)
        
        btn_fusion = tk.Button(section4, text="⚡ Fuse & Compare", 
                              command=self.compare_fusion_methods,
                              bg='#9b59b6', fg='white', font=('Arial', 10, 'bold'),
                              relief=tk.RAISED, cursor='hand2')
        btn_fusion.pack(fill=tk.X, pady=5)
        
        # Section 5: Export
        section5 = tk.LabelFrame(parent, text="💾 5. Export", 
                                font=('Arial', 11, 'bold'), bg='white', padx=10, pady=10)
        section5.pack(fill=tk.X, padx=10, pady=10)
        
        btn_export = tk.Button(section5, text="📊 Export Results", 
                              command=self.export_results,
                              bg='#16a085', fg='white', font=('Arial', 10, 'bold'),
                              relief=tk.RAISED, cursor='hand2')
        btn_export.pack(fill=tk.X, pady=5)
        
        # Section 6: Step-by-Step Mode
        section6 = tk.LabelFrame(parent, text="📖 Guided Mode", 
                                font=('Arial', 11, 'bold'), bg='white', padx=10, pady=10)
        section6.pack(fill=tk.X, padx=10, pady=10)
        
        self.step_mode_var = tk.BooleanVar(value=False)
        chk_step = tk.Checkbutton(section6, text="Step-by-step mode",
                                 variable=self.step_mode_var,
                                 command=self.toggle_step_mode,
                                 bg='white', font=('Arial', 9))
        chk_step.pack(anchor=tk.W)
        
        self.step_label = tk.Label(section6, text="Step 0/4", 
                                  bg='white', font=('Arial', 9, 'bold'),
                                  fg='#3498db')
        self.step_label.pack(anchor=tk.W, pady=5)
        
        self.explanation_text = tk.Text(section6, height=6, wrap=tk.WORD,
                                       font=('Arial', 8), bg='#f9f9f9')
        self.explanation_text.pack(fill=tk.X, pady=5)
        self.explanation_text.config(state=tk.DISABLED)
        
        # Section 7: Reset
        btn_reset = tk.Button(parent, text="🔄 Reset", 
                             command=self.reset_all,
                             bg='#95a5a6', fg='white', font=('Arial', 10, 'bold'),
                             relief=tk.RAISED, cursor='hand2')
        btn_reset.pack(side=tk.BOTTOM, fill=tk.X, padx=10, pady=10)
        
    def create_visualization_panel(self, parent):
        """Crée le panel de visualisation."""
        
        # Notebook avec onglets
        self.notebook = ttk.Notebook(parent)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Onglet 1: Image & Detectors
        self.tab1 = tk.Frame(self.notebook, bg='white')
        self.notebook.add(self.tab1, text="📷 Image & Detectors")
        
        # Onglet 2: Coalitions & Shapley
        self.tab2 = tk.Frame(self.notebook, bg='white')
        self.notebook.add(self.tab2, text="🎲 Coalitions & Shapley")
        
        # Onglet 3: Fusion Comparison
        self.tab3 = tk.Frame(self.notebook, bg='white')
        self.notebook.add(self.tab3, text="📊 Fusion Comparison")
        
        # Onglet 4: Detailed Metrics
        self.tab4 = tk.Frame(self.notebook, bg='white')
        self.notebook.add(self.tab4, text="📈 Detailed Metrics")
        
        # Onglet 5: Theory
        self.tab5 = tk.Frame(self.notebook, bg='white')
        self.notebook.add(self.tab5, text="📚 Theory")
        
        # Onglet 6: Coalition Gains Table
        self.tab6 = tk.Frame(self.notebook, bg='white')
        self.notebook.add(self.tab6, text="🎲 Coalition Table")
        
        # Onglet 7: Formula Panel
        self.tab7 = tk.Frame(self.notebook, bg='white')
        self.notebook.add(self.tab7, text="📐 Formulas")
        
        # Canvas pour chaque onglet
        self.canvas_tab1 = tk.Canvas(self.tab1, bg='white')
        self.canvas_tab1.pack(fill=tk.BOTH, expand=True)
        
        self.canvas_tab2 = tk.Canvas(self.tab2, bg='white')
        self.canvas_tab2.pack(fill=tk.BOTH, expand=True)
        
        self.canvas_tab3 = tk.Canvas(self.tab3, bg='white')
        self.canvas_tab3.pack(fill=tk.BOTH, expand=True)
        
        self.canvas_tab4 = tk.Canvas(self.tab4, bg='white')
        self.canvas_tab4.pack(fill=tk.BOTH, expand=True)
        
        # Tab théorie
        self.create_theory_tab()
        
        # Tab coalition gains
        self.create_coalition_gains_tab()
        
        # Tab formulas
        self.create_formulas_tab()
        
    def create_theory_tab(self):
        """Crée l'onglet théorique."""
        
        text_frame = tk.Frame(self.tab5, bg='white')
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

4️⃣ MEILLEURS DÉTECTEURS
   • Utilise uniquement détecteurs avec Shapley > 0.1
   • Coalition optimale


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
    
    def create_coalition_gains_tab(self):
        """Creates the detailed coalition gains tab."""
        
        text_frame = tk.Frame(self.tab6, bg='white')
        text_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
        
        # Title
        title = tk.Label(text_frame, text="🎲 Complete Table of Coalition Gains",
                        font=('Arial', 16, 'bold'), bg='white', fg='#2c3e50')
        title.pack(pady=(0, 15))
        
        # Canvas for table
        self.coalition_canvas = tk.Canvas(text_frame, bg='white')
        self.coalition_canvas.pack(fill=tk.BOTH, expand=True)
    
    def create_formulas_tab(self):
        """Creates the formulas display tab."""
        
        text_frame = tk.Frame(self.tab7, bg='white')
        text_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
        
        # Scroll
        scrollbar = tk.Scrollbar(text_frame)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        text_widget = tk.Text(text_frame, wrap=tk.WORD, font=('Courier', 10),
                             yscrollcommand=scrollbar.set, bg='#fafafa')
        text_widget.pack(fill=tk.BOTH, expand=True)
        scrollbar.config(command=text_widget.yview)
        
        formulas_text = """
╔════════════════════════════════════════════════════════════════╗
║                 📐 FORMULES MATHÉMATIQUES                     ║
╚════════════════════════════════════════════════════════════════╝

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
1️⃣  FONCTION DE GAIN v(S)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Définition:
    v(S) = F1-Score(fusion(S), Ground_Truth)

Où:
    • S ⊆ N est une coalition de détecteurs
    • fusion(S) est le résultat de la fusion par vote majoritaire
    • Ground_Truth est la référence (Canny)

Calcul du F1-Score:
    F1 = 2 × (Precision × Recall) / (Precision + Recall)
    
    Precision = VP / (VP + FP)
    Recall    = VP / (VP + FN)
    
    VP = Vrais Positifs (pixels correctement détectés comme contour)
    FP = Faux Positifs (pixels incorrectement détectés)
    FN = Faux Négatifs (pixels de contour manqués)

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
2️⃣  VALEUR DE SHAPLEY φᵢ(v)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Formule Générale:
    φᵢ(v) = Σ [|S|! × (n-|S|-1)! / n!] × [v(S∪{i}) - v(S)]
            S⊆N\{i}

Où:
    • N = ensemble de tous les joueurs
    • i = joueur dont on calcule la valeur
    • S = coalition ne contenant pas i
    • |S| = taille de la coalition S
    • n = nombre total de joueurs
    • v(S∪{i}) = gain avec le joueur i
    • v(S) = gain sans le joueur i
    • v(S∪{i}) - v(S) = contribution marginale de i à S

Interprétation:
    φᵢ(v) représente la contribution moyenne du joueur i 
    à toutes les coalitions possibles, pondérée par la 
    probabilité de formation de chaque coalition.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
3️⃣  EXEMPLE DE CALCUL (n=3 joueurs)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Joueurs: N = {sobel, laplacian, prewitt}
n = 3

Pour calculer φ_sobel:

Étape 1: Lister toutes les coalitions S ⊆ N\{sobel}
    S₁ = ∅              (coalition vide)
    S₂ = {laplacian}
    S₃ = {prewitt}
    S₄ = {laplacian, prewitt}

Étape 2: Calculer les contributions marginales
    m₁ = v({sobel}) - v(∅)
    m₂ = v({sobel, laplacian}) - v({laplacian})
    m₃ = v({sobel, prewitt}) - v({prewitt})
    m₄ = v({sobel, laplacian, prewitt}) - v({laplacian, prewitt})

Étape 3: Calculer les poids
    w₁ = 0! × 2! / 3! = 1/3
    w₂ = 1! × 1! / 3! = 1/6
    w₃ = 1! × 1! / 3! = 1/6
    w₄ = 2! × 0! / 3! = 1/3

Étape 4: Valeur de Shapley finale
    φ_sobel = w₁×m₁ + w₂×m₂ + w₃×m₃ + w₄×m₄

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
4️⃣  PROPRIÉTÉS VÉRIFIABLES
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

✓ EFFICACITÉ:
    Σᵢ φᵢ(v) = v(N)
    
    La somme des contributions individuelles égale
    le gain de la grande coalition.

✓ SYMÉTRIE:
    Si i et j sont interchangeables dans toutes les coalitions,
    alors φᵢ = φⱼ

✓ JOUEUR NUL:
    Si v(S∪{i}) = v(S) pour tout S,
    alors φᵢ = 0
    
    Un joueur qui n'apporte rien a une contribution nulle.

✓ ADDITIVITÉ:
    φᵢ(v₁ + v₂) = φᵢ(v₁) + φᵢ(v₂)

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
5️⃣  MÉTHODES DE FUSION
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

🔹 VOTE MAJORITAIRE (Baseline):
    pixel(x,y) = 1  si  Σᵢ edge_mapᵢ(x,y) ≥ n/2
                 0  sinon

🔹 FUSION PONDÉRÉE SHAPLEY:
    pixel(x,y) = 1  si  Σᵢ φᵢ × edge_mapᵢ(x,y) ≥ (Σᵢ φᵢ) / 2
                 0  sinon
    
    Les détecteurs avec Shapley plus élevé ont plus d'influence.

🔹 FUSION ADAPTATIVE:
    N' = {i ∈ N | φᵢ > 0}
    
    Applique la fusion pondérée uniquement sur les joueurs
    avec contribution positive.

🔹 MEILLEURS DÉTECTEURS:
    N'' = {i ∈ N | φᵢ > seuil}
    
    Utilise uniquement les détecteurs au-dessus d'un seuil
    (par défaut: 0.1)

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
        
        text_widget.insert('1.0', formulas_text)
        text_widget.config(state=tk.DISABLED)
        
    def load_available_images(self):
        """Charge la liste des images disponibles."""
        images_dir = Path(__file__).parent / "data" / "images"
        if images_dir.exists():
            images = [f.name for f in images_dir.glob("*.jpg")]
            for img in sorted(images):
                self.image_listbox.insert(tk.END, img)
    
    def toggle_step_mode(self):
        """Activates/deactivates step-by-step mode."""
        self.step_by_step_mode = self.step_mode_var.get()
        if self.step_by_step_mode:
            self.current_step = 0
            self.update_step_explanation()
            messagebox.showinfo("Guided Mode", 
                              "Step-by-step mode activated!\n\n" +
                              "Follow the steps in the left panel.")
    
    def update_step_explanation(self):
        """Updates the explanation for the current step."""
        if not self.step_by_step_mode:
            return
        
        explanations = [
            "Step 0: Loading\n\n📌 Load an image using the 'Browse...' button or select an image from the list.\n\nThis image will be analyzed by the different edge detectors.",
            "Step 1: Detection\n\n🔍 Click on 'Apply Detectors' to run the 3 players (Sobel, Laplacian, Prewitt).\n\nEach detector generates its own edge map.\n\nThe Ground Truth (Canny) serves as reference.",
            "Step 2: Shapley Calculation\n\n📊 Click on 'Calculate Shapley' to determine each detector's contribution.\n\nThe system evaluates all possible coalitions and calculates φᵢ(v) for each player i.",
            "Step 3: Fusion\n\n⚔️ Click on 'Fuse & Compare' to test different fusion methods.\n\nCompare the performance of majority voting vs Shapley fusion.",
            "Step 4: Analysis\n\n📊 Explore the results in the different tabs:\n- Coalition Table: all v(S) gains\n- Formulas: mathematical calculations\n- Metrics: detailed comparison"
        ]
        
        self.step_label.config(text=f"Step {self.current_step}/4")
        
        self.explanation_text.config(state=tk.NORMAL)
        self.explanation_text.delete('1.0', tk.END)
        if self.current_step < len(explanations):
            self.explanation_text.insert('1.0', explanations[self.current_step])
        self.explanation_text.config(state=tk.DISABLED)
                
    def load_image_dialog(self):
        """Image selection dialog."""
        filepath = filedialog.askopenfilename(
            title="Select an image",
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp"), ("All", "*.*")]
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
        """Loads an image."""
        try:
            self.current_image = load_image(filepath)
            self.current_image_path = filepath
            self.reset_analysis()
            self.display_original_image()
            
            if self.step_by_step_mode:
                self.current_step = 1
                self.update_step_explanation()
            
            messagebox.showinfo("Success", f"Image loaded!\n{Path(filepath).name}")
        except Exception as e:
            messagebox.showerror("Error", f"Loading error:\n{e}")
            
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
        """Applies all detectors."""
        if self.current_image is None:
            messagebox.showwarning("Warning", "Please load an image first!")
            return
            
        try:
            # Ground truth
            self.ground_truth = self.detectors.get_ground_truth(self.current_image)
            
            # Detectors
            self.edge_maps = self.detectors.detect_all(self.current_image)
            
            # Calculate individual scores
            self.individual_scores = {}
            for name, edge_map in self.edge_maps.items():
                metrics = self.evaluator.compute_metrics(edge_map, self.ground_truth)
                self.individual_scores[name] = metrics
            
            self.display_detectors()
            self.display_individual_scores()
            
            if self.step_by_step_mode:
                self.current_step = 2
                self.update_step_explanation()
            
            messagebox.showinfo("Success", "Detectors applied!\nIndividual scores calculated.")
            
        except Exception as e:
            messagebox.showerror("Error", f"Detection error:\n{e}")
            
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
        ax1.set_title('Original Image', fontweight='bold')
        ax1.axis('off')
        
        # Ground Truth
        ax2.imshow(self.ground_truth, cmap='gray')
        ax2.set_title('Ground Truth (Canny)', fontweight='bold', color='green')
        ax2.axis('off')
        
        # Detectors
        axes = [ax4, ax5, ax6]
        for idx, (name, edge_map) in enumerate(self.edge_maps.items()):
            axes[idx].imshow(edge_map, cmap='gray')
            axes[idx].set_title(f'Player: {name.capitalize()}', fontweight='bold')
            axes[idx].axis('off')
        
        ax3.axis('off')
        
        fig.tight_layout()
        
        canvas = FigureCanvasTkAgg(fig, self.canvas_tab1)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
    
    def display_individual_scores(self):
        """Affiche les scores individuels des détecteurs."""
        if not self.individual_scores:
            return
            
        for widget in self.canvas_tab4.winfo_children():
            widget.destroy()
            
        fig = Figure(figsize=(12, 8))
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
        
        ax.set_title('Individual Detector Performance', 
                    fontsize=16, fontweight='bold', pad=20)
        
        fig.tight_layout()
        
        canvas = FigureCanvasTkAgg(fig, self.canvas_tab4)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
    def calculate_shapley(self):
        """Calculates Shapley values."""
        if not self.edge_maps:
            messagebox.showwarning("Warning", "Apply detectors first!")
            return
            
        try:
            # Create game
            self.game = create_game_from_detectors(
                self.edge_maps,
                self.ground_truth,
                fusion_method='vote',
                gain_metric='f1_score'
            )
            
            # Calculate Shapley
            self.shapley_values = self.game.compute_shapley_values()
            
            self.display_shapley()
            self.display_coalition_gains_table()
            
            if self.step_by_step_mode:
                self.current_step = 3
                self.update_step_explanation()
            
            messagebox.showinfo("Success", "Shapley values calculated!")
            
        except Exception as e:
            messagebox.showerror("Error", f"Calculation error:\n{e}")
            
    def display_shapley(self):
        """Affiche les valeurs de Shapley."""
        # Effacer
        for widget in self.canvas_tab2.winfo_children():
            widget.destroy()
            
        fig = Figure(figsize=(12, 8))
        
        # Graphique des Shapley
        ax1 = fig.add_subplot(2, 1, 1)
        players = list(self.shapley_values.keys())
        values = list(self.shapley_values.values())
        colors = ['green' if v > 0.1 else 'orange' if v > 0 else 'red' for v in values]
        
        bars = ax1.bar(players, values, color=colors, edgecolor='black', linewidth=2)
        ax1.set_ylabel('Shapley Value φᵢ', fontsize=12, fontweight='bold')
        ax1.set_title('Contribution of Each Detector (Shapley Value)', 
                     fontsize=14, fontweight='bold')
        ax1.axhline(y=0, color='black', linestyle='-', linewidth=1)
        ax1.grid(axis='y', alpha=0.3)
        
        # Annotations
        for bar, val in zip(bars, values):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                    f'{val:.4f}', ha='center', 
                    va='bottom' if height > 0 else 'top',
                    fontweight='bold', fontsize=11)
        
        # Coalition table
        ax2 = fig.add_subplot(2, 1, 2)
        ax2.axis('off')
        
        all_gains = self.game.get_all_coalition_gains()
        
        coalition_text = "COALITION GAINS v(S):\n" + "="*50 + "\n\n"
        for coalition, gain in sorted(all_gains.items(), key=lambda x: x[1], reverse=True):
            coalition_text += f"{coalition:30s} → {gain:.4f}\n"
            
        coalition_text += "\n" + "="*50 + "\n"
        coalition_text += f"Efficiency property: Σφᵢ = {sum(values):.4f} = v(N) = {self.game.coalition_gain(players):.4f}"
        
        ax2.text(0.05, 0.95, coalition_text, transform=ax2.transAxes,
                fontsize=10, verticalalignment='top', family='monospace',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
        
        fig.tight_layout()
        
        canvas = FigureCanvasTkAgg(fig, self.canvas_tab2)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
    
    def display_coalition_gains_table(self):
        """Affiche la table détaillée des gains de toutes les coalitions."""
        if not self.game:
            return
        
        # Effacer
        for widget in self.coalition_canvas.winfo_children():
            widget.destroy()
        
        fig = Figure(figsize=(12, 10))
        ax = fig.add_subplot(111)
        ax.axis('off')
        
        all_gains = self.game.get_all_coalition_gains()
        players = self.game.players
        n = len(players)
        
        # Organiser par taille de coalition
        coalitions_by_size = {}
        for coalition_str, gain in all_gains.items():
            # Extraire les joueurs de la chaîne
            if coalition_str == "()":
                size = 0
            else:
                size = coalition_str.count(',') + 1
            
            if size not in coalitions_by_size:
                coalitions_by_size[size] = []
            coalitions_by_size[size].append((coalition_str, gain))
        
        # Créer le texte formaté
        table_text = ""
        table_text += "╔═════════════════════════════════════════════════════════════════════════╗\n"
        table_text += "║        COMPLETE TABLE OF COALITION GAINS v(S)                       ║\n"
        table_text += "╚═════════════════════════════════════════════════════════════════════════╝\n\n"
        
        for size in sorted(coalitions_by_size.keys()):
            if size == 0:
                table_text += "🔸 EMPTY COALITION (|S| = 0):\n"
                table_text += "━" * 73 + "\n"
            elif size == 1:
                table_text += "\n🔹 INDIVIDUAL COALITIONS (|S| = 1):\n"
                table_text += "━" * 73 + "\n"
            elif size == 2:
                table_text += "\n🔷 2-PLAYER COALITIONS (|S| = 2):\n"
                table_text += "━" * 73 + "\n"
            else:
                table_text += f"\n🔶 GRAND COALITION (|S| = {size}):\n"
                table_text += "━" * 73 + "\n"
            
            for coalition_str, gain in sorted(coalitions_by_size[size], key=lambda x: x[1], reverse=True):
                # Formater le nom de la coalition
                display_name = coalition_str if coalition_str != "()" else "∅ (empty)"
                table_text += f"  v({display_name:50s}) = {gain:8.6f}\n"
        
        table_text += "\n" + "━" * 73 + "\n"
        table_text += "\n📊 ANALYSE:\n"
        table_text += "━" * 73 + "\n"
        
        # Meilleure coalition
        best_coalition = max(all_gains.items(), key=lambda x: x[1])
        worst_coalition = min(all_gains.items(), key=lambda x: x[1])
        
        table_text += f"  ✅ Meilleure coalition:  {best_coalition[0]:40s} = {best_coalition[1]:.6f}\n"
        table_text += f"  ❌ Pire coalition:       {worst_coalition[0]:40s} = {worst_coalition[1]:.6f}\n"
        
        # Vérifier l'efficacité
        sum_shapley = sum(self.shapley_values.values())
        v_n = self.game.coalition_gain(players)
        table_text += f"\n  🎯 Propriété d'efficacité:\n"
        table_text += f"     Σφᵢ = {sum_shapley:.6f}\n"
        table_text += f"     v(N) = {v_n:.6f}\n"
        table_text += f"     Différence: {abs(sum_shapley - v_n):.8f} {'\u2713 Vérifiée!' if abs(sum_shapley - v_n) < 1e-6 else '⚠️ Erreur'}\n"
        
        table_text += "\n" + "━" * 73 + "\n"
        table_text += f"\n  Total de coalitions évaluées: {len(all_gains)} (2^{n} = {2**n})\n"
        
        # Afficher
        ax.text(0.05, 0.98, table_text, transform=ax.transAxes,
               fontsize=9, verticalalignment='top', family='monospace',
               bbox=dict(boxstyle='round', facecolor='#e8f4f8', alpha=0.8, edgecolor='#3498db', linewidth=2))
        
        fig.tight_layout()
        
        canvas = FigureCanvasTkAgg(fig, self.coalition_canvas)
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
            
            # Fusion des meilleurs détecteurs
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
            
            self.display_fusion_comparison(
                fusion_vote, fusion_shapley, fusion_adaptive, fusion_best,
                metrics_vote, metrics_shapley, metrics_adaptive, metrics_best
            )
            
            if self.step_by_step_mode:
                self.current_step = 4
                self.update_step_explanation()
            
            messagebox.showinfo("Succès", "Comparaison effectuée !")
            
        except Exception as e:
            messagebox.showerror("Erreur", f"Erreur de fusion:\n{e}")
            
    def display_fusion_comparison(self, f_vote, f_shapley, f_adaptive, f_best,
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
        colors_bar = ['#3498db', '#e74c3c', '#9b59b6', '#27ae60']
        
        bars = ax6.bar(methods, f1_scores, color=colors_bar, edgecolor='black', linewidth=2)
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
                fontsize=10, verticalalignment='top', fontweight='bold',
                bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.7))
        
        fig.tight_layout()
        
        canvas = FigureCanvasTkAgg(fig, self.canvas_tab3)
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
        
    def reset_analysis(self):
        """Réinitialise l'analyse."""
        self.edge_maps = {}
        self.ground_truth = None
        self.shapley_values = {}
        self.game = None
        self.individual_scores = {}
        self.all_metrics = {}
        
    def reset_all(self):
        """Réinitialise tout."""
        self.current_image = None
        self.current_image_path = None
        self.reset_analysis()
        
        if self.step_by_step_mode:
            self.current_step = 0
            self.update_step_explanation()
        
        # Effacer tous les canvas
        for widget in self.canvas_tab1.winfo_children():
            widget.destroy()
        for widget in self.canvas_tab2.winfo_children():
            widget.destroy()
        for widget in self.canvas_tab3.winfo_children():
            widget.destroy()
        for widget in self.canvas_tab4.winfo_children():
            widget.destroy()
        for widget in self.coalition_canvas.winfo_children():
            widget.destroy()
            
        messagebox.showinfo("Reset", "Interface réinitialisée !")


def main():
    root = tk.Tk()
    app = EdgeDetectionGameTheoryApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
