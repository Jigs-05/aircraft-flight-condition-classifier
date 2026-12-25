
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

# Create data directory if it doesn't exist
os.makedirs("data", exist_ok=True)

# 1. Generate simulated flight data
np.random.seed(42)
n = 1000

data = pd.DataFrame({
    "airspeed": np.random.normal(250, 35, n),
    "altitude": np.random.normal(10000, 2000, n),
    "pitch": np.random.normal(3, 4, n),
    "roll": np.random.normal(0, 8, n),
    "vertical_speed": np.random.normal(0, 500, n)
})

# 2. Assign illustrative simulated labels
abnormal = (
    (data["airspeed"] < 170) |
    (data["airspeed"] > 330) |
    (data["pitch"].abs() > 12) |
    (data["roll"].abs() > 25) |
    (data["vertical_speed"].abs() > 1500)
)

data["flight_condition"] = np.where(abnormal, 1, 0)

# 3. Save dataset
data.to_csv("data/aircraft_flight_data.csv", index=False)
print("Dataset saved successfully.")

# 4. Prepare features and target
X = data.drop("flight_condition", axis=1)
y = data["flight_condition"]

# 5. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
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
print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(
    y_test, y_pred,
    target_names=["Normal", "Abnormal"],
    zero_division=0
))

# 9. Save confusion matrix
ConfusionMatrixDisplay.from_predictions(
    y_test, y_pred,
    display_labels=["Normal", "Abnormal"]
)
plt.title("Aircraft Flight Condition - Confusion Matrix")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=300)
plt.show()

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
plt.show()

# 11. Feature importance
importance = pd.Series(
    model.feature_importances_,
    index=X.columns
).sort_values(ascending=False)

print("\nFeature Importance:")
print(importance)
