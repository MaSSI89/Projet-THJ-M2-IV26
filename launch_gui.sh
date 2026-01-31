#!/bin/bash
# Script de lancement de l'interface graphique
# Fusion de Détecteurs par Théorie des Jeux

echo "=========================================="
echo "  Lancement de l'Interface Graphique"
echo "  Théorie des Jeux - Vision par Ordinateur"
echo "=========================================="
echo ""

# Vérifier que Python est installé
if ! command -v python3 &> /dev/null
then
    echo "❌ Erreur: Python3 n'est pas installé"
    exit 1
fi

# Vérifier les dépendances
echo "🔍 Vérification des dépendances..."
python3 -c "import tkinter, cv2, numpy, matplotlib, PIL, sklearn" 2>/dev/null
if [ $? -ne 0 ]; then
    echo "⚠️  Certaines dépendances manquent"
    echo "📦 Installation des dépendances..."
    pip install opencv-python numpy matplotlib pillow scikit-learn
fi

echo "✅ Dépendances OK"
echo ""
echo "🚀 Lancement de l'interface..."
echo ""

# Lancer l'application
python3 gui_app.py

echo ""
echo "👋 Interface fermée"
