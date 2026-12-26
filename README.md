# Aircraft Flight Condition Classification Using Decision Trees

## Overview
This project uses a Decision Tree Classifier to identify normal and abnormal aircraft flight conditions based on simulated flight parameters.

It demonstrates a basic machine learning approach to analysing flight data and classifying potentially abnormal operating conditions.

## Features
- Synthetic aircraft flight dataset generation.
- Six simulated flight scenarios.
- Decision Tree classification.
- Model evaluation using accuracy, precision, recall and F1-score.
- Confusion matrix visualisation.
- Decision tree visualisation.
- Feature importance analysis.

## Dataset
The dataset contains 3,000 simulated samples across six scenarios:

1. Normal
2. Low Airspeed
3. High Airspeed
4. Excessive Pitch
5. Excessive Roll
6. Abnormal Vertical Speed

### Input Parameters
- Airspeed
- Altitude
- Pitch
- Roll
- Vertical Speed

The target variable is `flight_condition`:
- `0` – Normal
- `1` – Abnormal

The dataset is synthetically generated using predefined scenario distributions. It does not represent actual aircraft flight recordings.

## Methodology
1. Generate simulated flight data for six scenarios.
2. Assign normal or abnormal labels.
3. Split the dataset into training and testing sets (80:20).
4. Train a Decision Tree Classifier.
5. Evaluate predictions using classification metrics.
6. Visualise the confusion matrix and trained decision tree.
7. Analyse feature importance.

## Model Performance
The current model achieved:

- **Accuracy:** 94%
- **Test samples:** 600
- **Training samples:** 2,400

The classification report also provides class-wise precision, recall and F1-score.

## Feature Importance

| Feature | Importance |
|---|---:|
| Vertical Speed | 36.88% |
| Airspeed | 31.62% |
| Roll | 31.30% |
| Altitude | 0.20% |
| Pitch | 0.00% |

## Visualisations

### Confusion Matrix
![Confusion Matrix](confusion_matrix.png)

### Decision Tree
![Decision Tree](decision_tree.png)

## Technologies Used
- Python
- NumPy
- Pandas
- Matplotlib
- Scikit-learn

## How to Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the project:

```bash
python decision_tree.py
```

The script generates the dataset, trains the model, prints evaluation metrics and saves the visualisations.

## Limitations
- The dataset is synthetically generated and not based on real aircraft telemetry.
- Scenario labels are assigned using predefined simulation categories.
- Model performance on this dataset does not establish real-world aircraft detection capability.
- This project is educational and is not intended for operational aircraft safety systems.

## Author
Jigyasa Y.

B.Tech Electronics and Communication Engineering (Avionics)
