"""
OptiCrop - Smart Agricultural Production Optimization Engine
==============================================================
Model Training & Selection Script

This script performs:
1. Data loading & preprocessing (missing values, feature scaling)
2. Exploratory visualizations (saved as PNG files)
3. Training & evaluation of multiple ML algorithms:
   - K-Nearest Neighbors (KNN)
   - Logistic Regression
   - Decision Tree
   - Random Forest
   - K-Means Clustering (unsupervised exploration)
4. Model comparison and selection of the best-performing supervised model
5. Persistence of the trained model + scaler + label encoder using Pickle

Run:
    python train_model.py
"""

import pickle
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

warnings.filterwarnings("ignore")

DATA_PATH = "data/Crop_recommendation.csv"
MODEL_DIR = "models"
RANDOM_STATE = 42

FEATURE_COLUMNS = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
TARGET_COLUMN = "label"


def load_and_preprocess_data(path):
    """Load raw CSV, handle missing values, encode target, scale features."""
    print("Step 1: Loading & Preprocessing Data")
    print("-" * 60)

    df = pd.read_csv(path)
    print(f"Raw dataset shape: {df.shape}")

    # Handle missing values (median imputation for numeric columns, if any)
    missing_before = df.isnull().sum().sum()
    if missing_before > 0:
        for col in FEATURE_COLUMNS:
            if df[col].isnull().sum() > 0:
                df[col] = df[col].fillna(df[col].median())
        print(f"Filled {missing_before} missing values using median imputation.")
    else:
        print("No missing values found in dataset.")

    # Remove exact duplicate rows
    dup_count = df.duplicated().sum()
    if dup_count > 0:
        df = df.drop_duplicates().reset_index(drop=True)
        print(f"Removed {dup_count} duplicate rows.")

    # Encode categorical target (crop label) -> numeric
    label_encoder = LabelEncoder()
    df["label_encoded"] = label_encoder.fit_transform(df[TARGET_COLUMN])

    X = df[FEATURE_COLUMNS].values
    y = df["label_encoded"].values

    # Feature scaling (standardization)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    print(f"Final dataset shape: {df.shape}")
    print(f"Number of crop classes: {df[TARGET_COLUMN].nunique()}")
    print()

    return df, X_scaled, y, scaler, label_encoder


def generate_eda_plots(df):
    """Generate exploratory data analysis visualizations."""
    print("Step 2: Generating EDA Visualizations")
    print("-" * 60)

    # Correlation heatmap
    plt.figure(figsize=(9, 7))
    corr = df[FEATURE_COLUMNS].corr()
    sns.heatmap(corr, annot=True, cmap="YlGnBu", fmt=".2f", linewidths=0.5)
    plt.title("Feature Correlation Heatmap - OptiCrop Dataset")
    plt.tight_layout()
    plt.savefig(f"{MODEL_DIR}/correlation_heatmap.png", dpi=120)
    plt.close()

    # Feature distributions
    fig, axes = plt.subplots(3, 3, figsize=(14, 10))
    axes = axes.flatten()
    for i, col in enumerate(FEATURE_COLUMNS):
        sns.histplot(df[col], kde=True, ax=axes[i], color="teal")
        axes[i].set_title(f"Distribution of {col}")
    for j in range(len(FEATURE_COLUMNS), len(axes)):
        fig.delaxes(axes[j])
    plt.tight_layout()
    plt.savefig(f"{MODEL_DIR}/feature_distributions.png", dpi=120)
    plt.close()

    # Crop count plot
    plt.figure(figsize=(10, 6))
    df[TARGET_COLUMN].value_counts().plot(kind="bar", color="seagreen")
    plt.title("Number of Samples per Crop")
    plt.xlabel("Crop")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(f"{MODEL_DIR}/crop_distribution.png", dpi=120)
    plt.close()

    print("Saved: correlation_heatmap.png, feature_distributions.png, crop_distribution.png")
    print()


def train_and_compare_models(X_train, X_test, y_train, y_test, label_encoder):
    """Train multiple classifiers and compare performance."""
    print("Step 3: Training & Comparing ML Algorithms")
    print("-" * 60)

    models = {
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE),
    }

    results = []
    trained_models = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
        rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)
        f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

        results.append({
            "Model": name,
            "Accuracy": round(acc, 4),
            "Precision": round(prec, 4),
            "Recall": round(rec, 4),
            "F1-Score": round(f1, 4),
        })
        trained_models[name] = model
        print(f"{name:22s} | Acc: {acc:.4f} | Prec: {prec:.4f} | Rec: {rec:.4f} | F1: {f1:.4f}")

    results_df = pd.DataFrame(results).sort_values("F1-Score", ascending=False).reset_index(drop=True)
    print()
    print("Model Comparison Summary:")
    print(results_df.to_string(index=False))
    print()

    # Bar chart comparing models
    plt.figure(figsize=(10, 6))
    x = np.arange(len(results_df))
    width = 0.2
    plt.bar(x - 1.5 * width, results_df["Accuracy"], width, label="Accuracy")
    plt.bar(x - 0.5 * width, results_df["Precision"], width, label="Precision")
    plt.bar(x + 0.5 * width, results_df["Recall"], width, label="Recall")
    plt.bar(x + 1.5 * width, results_df["F1-Score"], width, label="F1-Score")
    plt.xticks(x, results_df["Model"], rotation=15)
    plt.ylim(0.8, 1.02)
    plt.ylabel("Score")
    plt.title("OptiCrop - Model Performance Comparison")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{MODEL_DIR}/model_comparison.png", dpi=120)
    plt.close()

    # Confusion matrix for best model
    best_model_name = results_df.iloc[0]["Model"]
    best_model = trained_models[best_model_name]
    y_pred_best = best_model.predict(X_test)

    plt.figure(figsize=(12, 10))
    cm = confusion_matrix(y_test, y_pred_best)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=label_encoder.classes_, yticklabels=label_encoder.classes_)
    plt.title(f"Confusion Matrix - {best_model_name} (Best Model)")
    plt.xlabel("Predicted Crop")
    plt.ylabel("Actual Crop")
    plt.xticks(rotation=90)
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(f"{MODEL_DIR}/confusion_matrix_best_model.png", dpi=120)
    plt.close()

    print(f"Best performing model: {best_model_name}")
    print()
    print("Detailed Classification Report (Best Model):")
    print(classification_report(y_test, y_pred_best, target_names=label_encoder.classes_, zero_division=0))

    return best_model_name, best_model, results_df


def run_kmeans_exploration(X_scaled, df):
    """Unsupervised exploration using K-Means clustering (as required by spec)."""
    print("Step 4: K-Means Clustering (Unsupervised Exploration)")
    print("-" * 60)

    kmeans = KMeans(n_clusters=22, random_state=RANDOM_STATE, n_init=10)
    clusters = kmeans.fit_predict(X_scaled)
    df["cluster"] = clusters

    # How well do clusters align with actual crop labels? (informational only)
    crosstab = pd.crosstab(df["cluster"], df[TARGET_COLUMN])
    dominant_crop_per_cluster = crosstab.idxmax(axis=1)
    print("K-Means grouped samples into 22 clusters based on environmental similarity.")
    print("Sample of dominant crop per cluster (first 5 clusters):")
    print(dominant_crop_per_cluster.head())
    print()
    print("Note: K-Means is unsupervised and used here for exploratory pattern analysis")
    print("(e.g., grouping crops with similar soil/climate needs) rather than as the")
    print("deployed prediction model, since ground-truth labels are available for")
    print("supervised learning, which yields far higher accuracy.")
    print()

    with open(f"{MODEL_DIR}/kmeans_exploration.pkl", "wb") as f:
        pickle.dump(kmeans, f)


def save_artifacts(model, scaler, label_encoder, model_name):
    """Persist trained model, scaler, and label encoder using Pickle."""
    print("Step 5: Saving Model Artifacts (Pickle)")
    print("-" * 60)

    with open(f"{MODEL_DIR}/crop_model.pkl", "wb") as f:
        pickle.dump(model, f)
    with open(f"{MODEL_DIR}/scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    with open(f"{MODEL_DIR}/label_encoder.pkl", "wb") as f:
        pickle.dump(label_encoder, f)

    with open(f"{MODEL_DIR}/model_info.txt", "w") as f:
        f.write(f"Selected Model: {model_name}\n")
        f.write(f"Features: {FEATURE_COLUMNS}\n")

    print(f"Saved crop_model.pkl ({model_name}), scaler.pkl, label_encoder.pkl")
    print()


def main():
    df, X_scaled, y, scaler, label_encoder = load_and_preprocess_data(DATA_PATH)
    generate_eda_plots(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    best_model_name, best_model, results_df = train_and_compare_models(
        X_train, X_test, y_train, y_test, label_encoder
    )
    run_kmeans_exploration(X_scaled, df)
    save_artifacts(best_model, scaler, label_encoder, best_model_name)

    results_df.to_csv(f"{MODEL_DIR}/model_comparison_results.csv", index=False)
    print("=" * 60)
    print("Training pipeline complete. OptiCrop is ready for deployment.")
    print("=" * 60)


if __name__ == "__main__":
    main()
