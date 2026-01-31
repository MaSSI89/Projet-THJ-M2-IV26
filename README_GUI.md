# 🎮 Interface Graphique - Théorie des Jeux pour la Vision par Ordinateur

## 📝 Description

Interface graphique interactive pour présenter votre projet universitaire sur l'application de la théorie des jeux coopératifs à la fusion de détecteurs de contours en vision par ordinateur.

## 🚀 Lancement de l'Application

### Méthode 1 : Ligne de commande
```bash
python3 gui_app.py
```

### Méthode 2 : Double-clic
- Rendre le fichier exécutable : `chmod +x gui_app.py`
- Double-cliquer sur `gui_app.py`

## 📚 Guide d'Utilisation pour la Présentation

### Étape 1 : Charger une Image
1. Cliquez sur **"Parcourir..."** ou sélectionnez une image dans la liste
2. L'image s'affiche dans l'onglet "📷 Image & Détecteurs"

### Étape 2 : Appliquer les Détecteurs (Joueurs)
1. Cliquez sur **"▶️ Appliquer les Détecteurs"**
2. Visualisez les 3 détecteurs :
   - **Sobel** (joueur 1)
   - **Laplacian** (joueur 2)
   - **Prewitt** (joueur 3)
3. Comparez avec le **Ground Truth (Canny)**
4. Les **scores individuels** de chaque détecteur sont automatiquement calculés

### Étape 3 : Calculer les Valeurs de Shapley
1. Cliquez sur **"📊 Calculer Shapley"**
2. Passez à l'onglet **"🎲 Coalitions & Shapley"**
3. Observez :
   - Le graphique en barres des contributions de chaque détecteur
   - Le tableau des gains de toutes les coalitions possibles
   - La vérification de la propriété d'efficacité : Σφᵢ = v(N)

### Étape 4 : Comparer les Méthodes de Fusion
1. Cliquez sur **"⚡ Fusionner & Comparer"**
2. Passez à l'onglet **"📊 Comparaison Fusion"**
3. Comparez les **4 méthodes** :
   - **Vote Majoritaire** (poids égaux - baseline)
   - **Shapley Pondéré** (poids = valeurs de Shapley)
   - **Shapley Adaptatif** (exclusion des mauvais détecteurs)
   - **Meilleurs Détecteurs** (uniquement Shapley > 0.1)
4. Observez les **pourcentages d'amélioration** par rapport au vote majoritaire

### Étape 5 : Analyser les Métriques Détaillées
1. Allez dans l'onglet **"📈 Métriques Détaillées"**
2. Consultez le tableau comparatif complet :
   - **F1-Score** (harmonie precision/recall)
   - **Precision** (faux positifs)
   - **Recall** (faux négatifs)
   - **Accuracy** (exactitude globale)
   - **IoU** (Intersection over Union)
3. Visualisez les graphiques en barres groupées

### Étape 6 : Exporter les Résultats
1. Cliquez sur **"💾 Exporter Résultats"**
2. Les fichiers sont sauvegardés dans `results/` :
   - **CSV** : Tableau des résultats
   - **JSON** : Données détaillées complètes

## 🎯 Points Clés pour la Présentation au Professeur

### 1. Introduction du Problème
> "En vision par ordinateur, nous avons plusieurs détecteurs de contours. Comment les combiner intelligemment ?"

### 2. Modélisation
> "Nous modélisons ceci comme un jeu coopératif où :
> - Les **joueurs** sont les détecteurs
> - La **fonction de gain v(S)** mesure la qualité de la fusion d'une coalition S
> - La **valeur de Shapley** mesure la contribution réelle de chaque joueur"

### 3. Démonstration Interactive
- Montrez comment chaque détecteur détecte différemment les contours
- Expliquez que certains sont meilleurs que d'autres
- Montrez les valeurs de Shapley : certaines sont positives (bon), d'autres faibles ou négatives (mauvais)

### 4. Résultats
> "Les méthodes basées sur Shapley surpassent le vote majoritaire car elles :
> - Pondèrent selon la vraie contribution
> - Excluent les détecteurs nuisibles
> - Optimisent la coalition finale"

## 🔑 Fonctionnalités de l'Interface

### Onglets Disponibles (efficacité : Σφᵢ = v(N))

3. **📊 Comparaison Fusion**
   - Comparaison visuelle des **4 méthodes** de fusion
   - Graphique de performance (F1-Score)
   - Pourcentages d'amélioration par rapport à la baseline

4. **📈 Métriques Détaillées**
   - Tableau comparatif de **toutes les métriques** (F1, Precision, Recall, Accuracy, IoU)
   - Graphiques en barres groupées
   - Identification automatique des meilleures performances (cellules vertes)

5. **📚 Théorie**
   - Explication complète du concept
   - Formules mathématiques
   - Propriétés de Shapley
   - Applications en vision par ordinateurriétés mathématiques

3. **📊 Comparaison Fusion**
   - Comparaison visuelle des 3 méthodes
   - Graphique de performance (F1-Score)
   - Pourcentage d'amélioration

4. **📚 Théorie**
   - Explication complète du concept
   - Formules mathématiques
   - Propriétés de Shapley

## 💡 Conseils pour la Présentation

### Structure Recommandée (10-15 minutes)

**1. Introduction (2 min)**
- Contexte : fusion de détecteurs en vision par ordinateur
- Problématique : comment combiner intelligemment ?

**2. Théorie des Je (ex: 1.jpg)
- Appliquez les détecteurs → montrez les différences visuelles
- Allez dans l'onglet "Métriques Détaillées" → montrez les scores individuels
- Calculez Shapley → interprétez les valeurs (qui contribue le plus ?)
- Comparez les fusions → montrez l'amélioration de +X% par rapport au vote majoritaire
- Expliquez pourquoi la méthode adaptive est souvent la meilleure

**3. Démonstration Live (5 min)**
- Chargez une image
- Appliquez les détecteurs → montrez les différences
- Calculez Shapley → interprétez les résultats
- Comparez les fusions → montrez l'amélioration
**Pourquoi Canny comme ground truth ?** → C'est le détecteur le plus robuste et sophistiqué
  - **Comment est calculée la fonction de gain ?** → F1-Score entre la fusion et Canny
  - **Complexité du calcul de Shapley ?** → O(2^n × n) - exponentielle, mais n=3 ici donc rapide
  - **Pourquoi certains détecteurs ont Shapley négatif ?** → Ils dégradent la performance de la coalition
  - **Extensions possibles** → Autres détecteurs, autres métriques, pondération dynamique par région
  - **Applications réelles** → Fusion de capteurs, diagnostic médical multi-modal, systèmes de recommandation
- Applications possibles

**5. Questions (3 min)**
- Préparez-vous à expliquer :
  - Pourquoi Canny comme ground truth ?
  - Comment est calculée la fonction de gain ?
  - Complexité du calcul de Shapley (factorielles)
### Ajouter vos propres images
Placez vos images dans :
```
data/images/
```
Formats supportés : JPG, JPEG, PNG, BMP

### Modifier les paramètres
Dans `src/detectors.py`, vous pouvez ajuster :
- Les seuils de binarisation (threshold)
- Les paramètres de Canny (low_threshold, high_threshold)
- Les tailles de noyaux

### Changer la métrique de gain
Dans le code du jeu, vous pouvez utiliser :
- `f1_score` (par défaut)
- `precision`
- `recall`  
- `iou`
- `accuracy`
data/images/
```

Les résultats sont exportables via le script principal `main.py`.

## 🐛 Dépannage

### L'interface ne démarre pas
```bash
# Vérifiez les dépendances
pip install tkinter pillow matplotlib numpy opencv-python scikit-learn
```

### Les images ne s'affichent pas
- Vérifiez que le dossier `data/images/` existe
- Vérifiez le format des images (JPG, PNG supportés)

## 📞 Support

Pour toute question lors de la préparation de la présentation, n'hésitez pas !

---

**Bonne présentation ! 🎓**
