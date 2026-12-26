
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    ConfusionMatrixDisplay
)

# 1. Create data directory
os.makedirs("data", exist_ok=True)

# 2. Generate synthetic flight scenarios
np.random.seed(42)

scenarios = {
    "Normal": [250, 10000, 3, 0, 0],
    "Low Airspeed": [130, 8000, 2, 0, 100],
    "High Airspeed": [370, 11000, 1, 0, 100],
    "Excessive Pitch": [220, 9000, 20, 5, 500],
    "Excessive Roll": [240, 10000, 3, 35, 200],
    "Abnormal Vertical Speed": [230, 7000, 5, 5, 2500]
}

std = [15, 1000, 4, 8, 400]

rows = []

for scenario, mean in scenarios.items():
    for _ in range(500):
        values = np.random.normal(mean, std)

        rows.append([
            *values,
            0 if scenario == "Normal" else 1,
            scenario
        ])

data = pd.DataFrame(
    rows,
    columns=[
        "airspeed",
        "altitude",
        "pitch",
        "roll",
        "vertical_speed",
        "flight_condition",
        "scenario"
    ]
)

# Shuffle dataset
data = data.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)

# 3. Save dataset
data.to_csv("data/aircraft_flight_data.csv", index=False)

print("Dataset generated successfully!")
print("\nScenario Distribution:")
print(data["scenario"].value_counts())

# 4. Prepare features and target
# Scenario is excluded to prevent data leakage.
X = data.drop(["flight_condition", "scenario"], axis=1)
y = data["flight_condition"]

# 5. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 6. Train Decision Tree
model = DecisionTreeClassifier(
    max_depth=4,
    min_samples_split=10,
    random_state=42
)

model.fit(X_train, y_train)

# 7. Make predictions
y_pred = model.predict(X_test)

# 8. Evaluate model
print("\nModel Accuracy:", accuracy_score(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["Normal", "Abnormal"],
    zero_division=0
))

# 9. Save confusion matrix
ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_pred,
    display_labels=["Normal", "Abnormal"]
)

plt.title("Aircraft Flight Condition - Confusion Matrix")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=300)
plt.close()

# 10. Save decision tree visualization
plt.figure(figsize=(18, 9))

plot_tree(
    model,
    feature_names=X.columns,
    class_names=["Normal", "Abnormal"],
    filled=True,
    rounded=True
)

plt.title("Aircraft Flight Condition Decision Tree")
plt.tight_layout()
plt.savefig("decision_tree.png", dpi=300)
plt.close()

# 11. Feature importance
importance = pd.Series(
    model.feature_importances_,
    index=X.columns
).sort_values(ascending=False)

print("\nFeature Importance:")
print(importance)

print("\nAll outputs generated successfully.")