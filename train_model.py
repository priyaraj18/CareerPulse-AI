
import os
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# Create folders
os.makedirs("data", exist_ok=True)
os.makedirs("models", exist_ok=True)

print("Generating Student Placement Dataset...")

# Generate synthetic dataset
np.random.seed(42)
n = 1500

df = pd.DataFrame({
    "cgpa": np.round(np.random.uniform(4, 10, n), 2),
    "internships": np.random.randint(0, 5, n),
    "projects": np.random.randint(0, 8, n),
    "coding_score": np.random.randint(20, 101, n),
    "communication": np.random.randint(20, 101, n),
    "aptitude": np.random.randint(20, 101, n),
    "certifications": np.random.randint(0, 8, n)
})

# Generate placement labels for demonstration
score = (
    (df["cgpa"] - 4) * 7
    + df["internships"] * 5
    + df["projects"] * 2.5
    + df["coding_score"] * 0.20
    + df["communication"] * 0.10
    + df["aptitude"] * 0.15
    + df["certifications"] * 1.5
    + np.random.normal(0, 8, n)
)

df["placement"] = (score >= 62).astype(int)

# Save dataset
df.to_csv("data/placement_data.csv", index=False)

print("Dataset created successfully!")

# Separate features and target
X = df.drop("placement", axis=1)
y = df["placement"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Train Random Forest
print("\nTraining Random Forest Model...")

model = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    min_samples_split=5,
    random_state=42,
    class_weight="balanced"
)

model.fit(X_train, y_train)

# Predictions
predictions = model.predict(X_test)

# Evaluation
metrics = {
    "accuracy": float(accuracy_score(y_test, predictions)),
    "precision": float(precision_score(
        y_test, predictions, zero_division=0
    )),
    "recall": float(recall_score(
        y_test, predictions, zero_division=0
    )),
    "f1_score": float(f1_score(
        y_test, predictions, zero_division=0
    )),
    "confusion_matrix": confusion_matrix(
        y_test, predictions
    ).tolist()
}

# Save trained model
joblib.dump(model, "models/placement_model.pkl")

# Save evaluation metrics
with open("models/metrics.json", "w") as file:
    json.dump(metrics, file, indent=4)

# Display results
print("\n========== MODEL RESULTS ==========")
print("Dataset Size:", len(df))
print("Training Samples:", len(X_train))
print("Testing Samples:", len(X_test))

print("\nAccuracy:", round(metrics["accuracy"] * 100, 2), "%")
print("Precision:", round(metrics["precision"], 3))
print("Recall:", round(metrics["recall"], 3))
print("F1 Score:", round(metrics["f1_score"], 3))

print("\nClassification Report:")
print(classification_report(y_test, predictions))

print("\nModel saved successfully!")
print("Location: models/placement_model.pkl")
print("Dataset saved: data/placement_data.csv")
print("\nCAREERPULSE AI MODEL TRAINING COMPLETED!")
