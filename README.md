# 🧠 BrainScanAI — Détection de Cancer Cérébral par IRM

![Python](https://img.shields.io/badge/Python-3.8+-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-orange?logo=pytorch)
![License](https://img.shields.io/badge/Licence-Pédagogique-lightgrey)

> ⚠️ **Disclaimer** : ce projet est réalisé à des fins pédagogiques et expérimentales uniquement. Il ne constitue **en aucun cas** un dispositif médical ou un outil de diagnostic.

---

## 📌 Description

BrainScanAI est un projet de vision par ordinateur appliqué à l'analyse d'IRM cérébrales. L'objectif est de détecter la présence potentielle d'une tumeur à partir d'images médicales, dans un contexte de **données partiellement labellisées**.

Trois approches sont comparées :

- **Non supervisée** — clustering KMeans sur des features extraites par ResNet50
- **Semi-supervisée** — pseudo-labels KMeans + entraînement CNN sur les données non labellisées
- **Supervisée** — entraînement CNN direct sur le faible jeu de données annoté

---

## 📁 Structure du dataset

```
mri_dataset_brain_cancer_oc/
├── avec_labels/
│   ├── cancer/        # 50 images IRM cancéreuses
│   └── normal/        # 50 images IRM normales
└── sans_label/        # 1406 images IRM non labellisées
```

**Caractéristiques des images :**

| Propriété | Valeur |
|---|---|
| Résolution | 512 × 512 |
| Format | JPEG |
| Mode couleur | RGB |

L'exploration initiale confirme un dataset homogène, sans anomalie de format ou de résolution.

---

## 🔄 Pipeline

### 1. Exploration visuelle & contrôle qualité
- vérification de la structure des dossiers ;
- affichage d'exemples d'images (cancer, normal, non labellisé) ;
- contrôle de la résolution, du mode couleur et du format.

### 2. Prétraitement
- redimensionnement en **224 × 224** ;
- normalisation ImageNet (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`) ;
- data augmentation : `RandomHorizontalFlip`, `RandomVerticalFlip`, `RandomRotation(30°)`, `RandomAffine(15°, translate=10%)`.

### 3. Extraction de features
Les images sont encodées via **ResNet50 pré-entraîné sur ImageNet**, utilisé comme extracteur de features (dernière couche FC retirée).  
Chaque image est représentée par un **vecteur de 2048 dimensions**.

### 4. Analyse non supervisée
- standardisation des features (StandardScaler) ;
- réduction dimensionnelle : **PCA** (2048 → 50) puis **t-SNE** (50 → 2) pour la visualisation ;
- clustering **KMeans (k=2)** ;
- évaluation sur les données labellisées via l'**Adjusted Rand Index (ARI = 0.636)** ;
- DBSCAN testé mais non adapté (trop de points classés comme bruit).

### 5. Modélisation CNN
Un CNN custom est entraîné selon deux stratégies :

- **Semi-supervisée** : pré-entraînement sur les 1406 images pseudo-étiquetées par KMeans, puis affinage sur les données labellisées ;
- **Supervisée** : entraînement direct uniquement sur les 80 images labellisées d'entraînement.

---

## 🏗️ Architecture CNN

```
Conv2D(3 → 32)  + ReLU + MaxPool(2×2)
Conv2D(32 → 64) + ReLU + MaxPool(2×2)
Conv2D(64 → 128)+ ReLU + MaxPool(2×2)
Flatten
Linear(128×28×28 → 128) + ReLU + Dropout(0.5)
Linear(128 → 2)
```

**Optimiseur :** AdamW (lr=1e-4)  
**Loss :** CrossEntropyLoss  
**Scheduler :** ReduceLROnPlateau (patience=3, factor=0.5)  
**Early stopping :** patience=3

---

## 📊 Résultats

### Analyse non supervisée

Le score **ARI = 0.636** sur les données labellisées indique une bonne structuration des features extraites par ResNet50 — les deux classes sont globalement bien séparées, avec quelques outliers.

---

### Modèle semi-supervisé — données non labellisées

| Métrique | Score |
|---|---:|
| Accuracy | 0.869 |
| Precision | 0.925 |
| Recall | 0.855 |
| F1-score | 0.888 |
| **AUC** | **0.944** |

**Matrice de confusion :**

|  | Prédit Normal | Prédit Cancer |
|---|---:|---:|
| **Réel Normal** | 98 | 12 |
| **Réel Cancer** | 25 | 147 |

L'AUC de 0.944 confirme une excellente capacité de séparation. Le point critique reste les **25 faux négatifs** (cas cancéreux non détectés sur 172).


---

### Modèle semi-supervisé — évaluation sur données labellisées

| Métrique | Score |
|---|---:|
| Accuracy | 0.850 |
| Precision | 0.818 |
| Recall | 0.900 |
| F1-score | 0.857 |
| AUC | 0.850 |

**Matrice de confusion :**

|  | Prédit Normal | Prédit Cancer |
|---|---:|---:|
| **Réel Normal** | 8 | 2 |
| **Réel Cancer** | 1 | 9 |

Le modèle détecte **9 cancers sur 10**. Ces résultats sont encourageants mais à interpréter avec prudence : le jeu de test ne contient que **20 images**.

---

### Modèle supervisé — données labellisées uniquement

| Métrique | Score |
|---|---:|
| Accuracy | 0.750 |
| Precision | 0.692 |
| Recall | 0.900 |
| F1-score | 0.783 |
| AUC | 0.820 |

**Matrice de confusion :**

|  | Prédit Normal | Prédit Cancer |
|---|---:|---:|
| **Réel Normal** | 6 | 4 |
| **Réel Cancer** | 1 | 9 |

Le recall sur la classe cancer reste élevé, mais la précision baisse nettement. Cette approche est clairement limitée par la faible taille du dataset annoté.


---

### Comparaison globale

| Approche | Accuracy | F1-score | AUC |
|---|---:|---:|---:|
| Semi-supervisé (unlabeled) | 0.869 | 0.888 | **0.944** |
| Semi-supervisé (labeled) | 0.850 | 0.857 | 0.850 |
| Supervisé pur | 0.750 | 0.783 | 0.820 |


**Conclusion :** l'approche semi-supervisée surpasse nettement le supervisé pur. Le pré-entraînement sur les 1406 images non labellisées apporte un gain significatif, confirmant l'intérêt d'exploiter les données non annotées dans un contexte médical à données rares.

---

## 🛠️ Stack technique

| Catégorie | Librairies |
|---|---|
| Deep Learning | PyTorch, TorchVision |
| Vision | Pillow (PIL) |
| ML classique | scikit-learn (PCA, t-SNE, KMeans, DBSCAN) |
| Visualisation | Matplotlib, Seaborn |
| Données | Pandas, NumPy |

---

## ⚙️ Installation

```bash
git clone <repo_url>
cd brainscanai
pip install -r requirements.txt
```

---

## ▶️ Utilisation

```bash
jupyter notebook "Projet_7_-_Final.ipynb"
```

Exécuter les cellules dans l'ordre. Le dataset doit être placé à la racine du projet sous le nom `mri_dataset_brain_cancer_oc/`.

---

## 📌 Limites

- dataset labellisé très réduit (100 images) → risque de variance élevée sur les métriques ;
- 25 faux négatifs sur les données non labellisées : coût inacceptable en pratique clinique réelle ;
- absence de validation externe sur un second dataset ;
- évaluation clinique impossible à ce stade.

---

## 🔭 Pistes d'amélioration

- augmenter le volume de données annotées ;
- fine-tuning complet de ResNet50 ou tester **EfficientNet / DenseNet / ViT** ;
- ajuster le seuil de décision pour maximiser la sensibilité (recall) sur la classe cancer ;
- validation croisée stratifiée pour des métriques plus robustes ;
- intégrer **Grad-CAM** pour visualiser les zones d'intérêt et améliorer l'interprétabilité ;
- validation sur un dataset externe indépendant.

---

## 👨‍💻 Auteur

Projet réalisé dans le cadre d'un projet Data / IA.
