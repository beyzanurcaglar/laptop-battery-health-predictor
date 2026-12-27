"""Evaluate the model with cross-validation, then train and save the final version."""

import joblib
import matplotlib

matplotlib.use("Agg")  # Save figures without opening a window

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from model import (
    CATEGORICAL_FEATURES,
    DATA_PATH,
    LABELS,
    MODEL_PATH,
    NUMERIC_FEATURES,
    ROOT,
    add_features,
    build_pipeline,
    categorize_health,
)

IMAGES_DIR = ROOT / "docs" / "images"
REPEATS = 10


def save_confusion_matrix(y_true, y_pred):
    # Every laptop is predicted once per repeat, so divide to get an average.
    matrix = confusion_matrix(y_true, y_pred, labels=LABELS) / REPEATS
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        matrix, annot=True, fmt=".1f", cmap="Blues", xticklabels=LABELS, yticklabels=LABELS
    )
    plt.title("Confusion matrix (cross-validation average)")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(IMAGES_DIR / "confusion_matrix.png", dpi=150)
    plt.close()


def save_feature_importance(pipeline):
    encoder = pipeline.named_steps["preprocessor"].named_transformers_["cat"]
    names = NUMERIC_FEATURES + list(encoder.get_feature_names_out(CATEGORICAL_FEATURES))
    importances = pd.Series(
        pipeline.named_steps["classifier"].feature_importances_, index=names
    )
    plt.figure(figsize=(7, 5))
    importances.nlargest(10).sort_values().plot(kind="barh", color="steelblue")
    plt.title("Top 10 feature importances")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(IMAGES_DIR / "feature_importance.png", dpi=150)
    plt.close()


def main():
    df = add_features(pd.read_csv(DATA_PATH))
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df["battery_health_percent"].apply(categorize_health)

    # The dataset is small, so repeat 5-fold cross-validation with different splits.
    predictions = [
        cross_val_predict(
            build_pipeline(),
            X,
            y,
            cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=seed),
        )
        for seed in range(REPEATS)
    ]
    scores = [accuracy_score(y, prediction) for prediction in predictions]
    y_true, y_pred = np.tile(y, REPEATS), np.concatenate(predictions)

    print(f"Laptops: {len(df)}")
    print(f"Always predicting the most common class: {y.value_counts(normalize=True).max():.2f}")
    print(f"Accuracy: {np.mean(scores):.2f} (from {min(scores):.2f} to {max(scores):.2f})")
    print(classification_report(y_true, y_pred, labels=LABELS))

    pipeline = build_pipeline().fit(X, y)
    joblib.dump(pipeline, MODEL_PATH)

    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    save_confusion_matrix(y_true, y_pred)
    save_feature_importance(pipeline)


if __name__ == "__main__":
    main()
