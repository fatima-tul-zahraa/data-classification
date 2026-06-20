"""
Project 2: Data Classification Using AI
DecodeLabs Industrial Training Kit | Batch 2026

Goal: Build a basic classification model using a small dataset
(the Iris flower dataset) and evaluate it properly.

Pipeline (IPO Framework):
  INPUT   -> Iris dataset, Feature Scaling
  PROCESS -> Train-Test Split, KNN Algorithm
  OUTPUT  -> Confusion Matrix, F1 Score

Author: Fatima Tul Zahra (Fizz)
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    f1_score,
)


# ---------------------------------------------------------
# STEP 1: LOAD AND UNDERSTAND THE DATASET
# The Iris dataset: 150 samples, 3 classes (Setosa,
# Versicolor, Virginica), 4 features (sepal/petal
# length & width). This is the industry-standard
# "Hello World" dataset for classification.
# ---------------------------------------------------------
def load_data():
    iris = load_iris()
    X = pd.DataFrame(iris.data, columns=iris.feature_names)
    y = pd.Series(iris.target, name="species")
    class_names = iris.target_names

    print("=" * 55)
    print("STEP 1: DATASET OVERVIEW")
    print("=" * 55)
    print(f"Samples: {X.shape[0]} | Features: {X.shape[1]}")
    print(f"Classes: {list(class_names)}")
    print("\nFirst 5 rows:\n", X.head())
    print("\nClass distribution:\n", y.value_counts().sort_index())

    return X, y, class_names


# ---------------------------------------------------------
# STEP 2: SPLIT DATA (Train/Test) + SCALE FEATURES
# We split BEFORE scaling and fit the scaler only on
# training data, to avoid "data leakage" (letting the
# test set influence how we scale).
# Scaling matters for KNN because it's a distance-based
# algorithm -- features with bigger numeric ranges would
# unfairly dominate the distance calculation otherwise.
# ---------------------------------------------------------
def split_and_scale(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)  # transform only, never re-fit

    print("\n" + "=" * 55)
    print("STEP 2: TRAIN-TEST SPLIT & SCALING")
    print("=" * 55)
    print(f"Training samples: {X_train.shape[0]}")
    print(f"Testing samples:  {X_test.shape[0]}")
    print("Feature scaling applied: StandardScaler (mean=0, variance=1)")

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler


# ---------------------------------------------------------
# STEP 3: TRAIN THE KNN MODEL
# K-Nearest Neighbors: classify a new point by majority
# vote among its K closest neighbors in feature space.
# ---------------------------------------------------------
def train_model(X_train, y_train, k=5):
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train, y_train)

    print("\n" + "=" * 55)
    print("STEP 3: MODEL TRAINING")
    print("=" * 55)
    print(f"Algorithm: K-Nearest Neighbors (K={k})")
    print("Model trained successfully.")

    return model


# ---------------------------------------------------------
# STEP 4: EVALUATE THE MODEL
# Accuracy alone can be misleading ("Accuracy Mirage" on
# imbalanced data) so we also use a Confusion Matrix and
# F1 Score (harmonic mean of Precision & Recall).
# ---------------------------------------------------------
def evaluate_model(model, X_test, y_test, class_names):
    predictions = model.predict(X_test)

    acc = accuracy_score(y_test, predictions)
    f1 = f1_score(y_test, predictions, average="weighted")
    cm = confusion_matrix(y_test, predictions)

    print("\n" + "=" * 55)
    print("STEP 4: MODEL EVALUATION")
    print("=" * 55)
    print(f"Accuracy : {acc:.2%}")
    print(f"F1 Score : {f1:.2%} (weighted average)")
    print("\nConfusion Matrix:\n", cm)
    print("\nFull Classification Report:\n")
    print(classification_report(y_test, predictions, target_names=class_names))

    return cm


def plot_confusion_matrix(cm, class_names, save_path="confusion_matrix.png"):
    """Visualizes the confusion matrix as a heatmap and saves it to file."""
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=class_names, yticklabels=class_names
    )
    plt.title("Confusion Matrix - KNN on Iris Dataset")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"\nConfusion matrix plot saved as '{save_path}'")


# ---------------------------------------------------------
# STEP 5: FIND THE OPTIMAL K (Bonus / Experimentation)
# The PDF's conclusion explicitly invites experimenting
# with different algorithms/settings. Here we test K=1..20
# and plot error rate to visually find "the elbow".
# ---------------------------------------------------------
def find_optimal_k(X_train, y_train, X_test, y_test, max_k=20):
    error_rates = []
    for k in range(1, max_k + 1):
        knn = KNeighborsClassifier(n_neighbors=k)
        knn.fit(X_train, y_train)
        pred = knn.predict(X_test)
        error_rates.append(1 - accuracy_score(y_test, pred))

    plt.figure(figsize=(8, 5))
    plt.plot(range(1, max_k + 1), error_rates, marker="o", linestyle="--")
    plt.title("Error Rate vs. K Value")
    plt.xlabel("K")
    plt.ylabel("Error Rate")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("k_tuning.png", dpi=150)
    print("\nK-tuning plot saved as 'k_tuning.png'")

    best_k = error_rates.index(min(error_rates)) + 1
    print(f"Best K found: {best_k} (lowest error rate: {min(error_rates):.2%})")
    return best_k


# ---------------------------------------------------------
# MAIN PIPELINE
# ---------------------------------------------------------
def main():
    X, y, class_names = load_data()
    X_train, X_test, y_train, y_test, scaler = split_and_scale(X, y)

    model = train_model(X_train, y_train, k=5)
    cm = evaluate_model(model, X_test, y_test, class_names)
    plot_confusion_matrix(cm, class_names)

    find_optimal_k(X_train, y_train, X_test, y_test)


if __name__ == "__main__":
    main()
