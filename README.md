# Project 2: Data Classification Using AI

DecodeLabs Industrial Training Kit | AI Internship | Batch 2026

## Overview

A supervised learning classification model that predicts the species of an
Iris flower based on 4 physical measurements, using the **K-Nearest
Neighbors (KNN)** algorithm.

This is **Project 2** of a 3-project internship series:
- **Project 1:** Rule-Based AI Chatbot — exact-match dictionary logic
- **Project 2 (this repo):** Data Classification — the machine *learns*
  the rules from data instead of being told them
- **Project 3:** AI Recommendation Logic using TF-IDF & Cosine Similarity

> **The conceptual shift from Project 1:** In Project 1, *I* wrote the
> rules. In Project 2, I provide historical data, and the algorithm
> *derives* the rules itself. This is the core idea behind Supervised
> Learning.

## Dataset

The **Iris dataset** — the classic benchmark for classification:

| Property | Value |
|---|---|
| Samples | 150 (50 per class, perfectly balanced) |
| Classes | Setosa, Versicolor, Virginica |
| Features | Sepal Length, Sepal Width, Petal Length, Petal Width (cm) |

## How It Works — The IPO Pipeline

**INPUT**
- Load the Iris dataset
- Apply `StandardScaler` to scale all features to mean=0, variance=1
  (critical for KNN since it's a *distance-based* algorithm — without
  scaling, features with bigger numeric ranges would unfairly dominate)

**PROCESS**
- Split data: 80% training / 20% testing (`train_test_split`, stratified
  so each class is proportionally represented in both sets)
- Train a `KNeighborsClassifier` (K=5): classifies a new flower by
  majority vote among its 5 closest neighbors in feature space

**OUTPUT**
- Confusion Matrix (visualizes exactly which classes get confused with
  which)
- F1 Score (harmonic mean of precision & recall — more reliable than
  raw accuracy, since "Accuracy is a lie" on imbalanced data)

## Why Not Just Use Accuracy?

The training material calls this the **"Accuracy Mirage"** — a 99%
accuracy score can hide serious problems on imbalanced datasets. That's
why this project always reports a full **Confusion Matrix** and
**F1 Score** alongside accuracy.

| Term | Meaning |
|---|---|
| TP (True Positive) | Correctly predicted |
| FP (False Positive) | False alarm (Type I error) |
| FN (False Negative) | Missed detection (Type II error) |
| TN (True Negative) | Correctly rejected |

## Requirements

```
pandas
scikit-learn
matplotlib
seaborn
```

Install with:
```bash
pip install -r requirements.txt
```

## How to Run

```bash
python classifier.py
```

This will:
1. Print dataset stats and the first few rows
2. Print train/test split info
3. Train the KNN model
4. Print Accuracy, F1 Score, Confusion Matrix, and a full classification
   report
5. Save `confusion_matrix.png` (heatmap of results)
6. Save `k_tuning.png` (error rate across K=1 to 20, to find the optimal K)

## Sample Output

```
Accuracy : 93.33%
F1 Score : 93.27% (weighted average)

Confusion Matrix:
 [[10  0  0]
 [ 0 10  0]
 [ 0  2  8]]
```

## Choosing K (Hyperparameter Tuning)

- **K too small (e.g. K=1):** the model overfits to noise in the
  training data
- **K too large (e.g. K=100):** the model underfits and becomes too
  generic
- The script automatically tests K=1 through K=20 and plots the error
  rate so you can visually spot "the elbow" — the optimal balance point

## Project Structure

```
project2-classification/
├── classifier.py          # Main pipeline script
├── requirements.txt       # Dependencies
├── confusion_matrix.png   # Generated after running
├── k_tuning.png            # Generated after running
└── README.md               # This file
```

## Key Concepts Demonstrated

- Data loading & exploration with pandas
- Feature scaling (`StandardScaler`) and why it matters for
  distance-based algorithms
- Train/test split with stratification
- Supervised learning with K-Nearest Neighbors
- Model evaluation beyond accuracy: Confusion Matrix, F1 Score,
  Precision, Recall
- Hyperparameter tuning (choosing the best K)

---
*Built as part of the DecodeLabs AI Engineering Internship.*
