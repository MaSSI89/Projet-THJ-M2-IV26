# 🚀 DÉMARRAGE RAPIDE - Interface Graphique

## Lancer l'application

```bash
# Méthode 1 : Ligne de commande
python3 gui_app.py

# Méthode 2 : Script de lancement
./launch_gui.sh
```

## Workflow de Démonstration (5 minutes)

1. **Charger une image** → Sélectionnez "1.jpg" dans la liste

2. **Appliquer les détecteurs** → Clic sur "▶️ Appliquer les Détecteurs"
   - Résultat : Vous voyez les 3 détecteurs + Ground Truth

3. **Calculer Shapley** → Clic sur "📊 Calculer Shapley"
   - Allez dans l'onglet "🎲 Coalitions & Shapley"
   - Observez les valeurs de chaque détecteur

4. **Fusionner & Comparer** → Clic sur "⚡ Fusionner & Comparer"
   - Allez dans l'onglet "📊 Comparaison Fusion"
   - Voyez l'amélioration en %

5. **Métriques Détaillées** → Onglet "📈 Métriques Détaillées"
   - Consultez tous les scores (F1, Precision, Recall, IoU, Accuracy)

6. **Exporter** → Clic sur "💾 Exporter Résultats"
   - Fichiers sauvegardés dans results/

## Onglets Disponibles

- **📷 Image & Détecteurs** : Visualisation des détecteurs individuels
- **🎲 Coalitions & Shapley** : Valeurs de Shapley + gains des coalitions
- **📊 Comparaison Fusion** : Comparaison des 4 méthodes de fusion
- **📈 Métriques Détaillées** : Tableau comparatif de toutes les métriques
- **📚 Théorie** : Explication des concepts pour la présentation

## Points Clés pour la Présentation

### Ce que montre l'interface

✅ Les **détecteurs individuels** (Sobel, Laplacian, Prewitt) détectent différemment  
✅ La **valeur de Shapley** mesure la vraie contribution de chaque détecteur  
✅ Les **méthodes basées sur Shapley** surpassent le vote majoritaire  
✅ L'amélioration est **quantifiable** (+5% à +15% de F1-Score)

### Interprétation des Résultats

- **Shapley > 0.15** → Détecteur très contributif (garder, poids élevé)
- **Shapley 0.05-0.15** → Détecteur moyennement contributif
- **Shapley < 0.05** → Détecteur peu contributif (peut être exclu)
- **Shapley négatif** → Détecteur nuisible (à exclure absolument)

## Données Exportées

Fichiers créés dans `results/` :
- `gui_export_[image]_[timestamp].csv` → Résultats en tableau
- `gui_export_[image]_[timestamp].json` → Données complètes pour analyse

## Dépendances Requises

```bash
pip install opencv-python numpy matplotlib pillow scikit-learn
```

---

**Tout est prêt pour votre présentation ! 🎓**
