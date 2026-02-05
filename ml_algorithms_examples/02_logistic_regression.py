"""
=============================================================================
LOGISTIC REGRESSION - Machine Learning Algorithm #2
=============================================================================

WHAT IS LOGISTIC REGRESSION?
----------------------------
Despite the name, Logistic Regression is a CLASSIFICATION algorithm (not regression).
It predicts the probability that an instance belongs to a particular class.

It uses the Sigmoid function: P(y=1) = 1 / (1 + e^(-z))
This squashes any value into a probability between 0 and 1.

WHERE TO USE IT:
- Email spam detection (spam or not spam)
- Disease diagnosis (disease present or not)
- Customer churn prediction (will leave or stay)
- Credit card fraud detection

KEY CONCEPTS:
- Sigmoid Function: Converts linear output to probability (0-1)
- Decision Boundary: The threshold (usually 0.5) to classify into categories
- Confusion Matrix: Shows True/False Positives and Negatives
- Precision, Recall, F1-Score: Metrics for classification quality
=============================================================================
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix,
                              classification_report, roc_curve, roc_auc_score)
from sklearn.preprocessing import StandardScaler

# ============================================================
# EXAMPLE 1: Binary Classification
# Predicting if a student passes or fails based on study hours
# ============================================================

print("=" * 60)
print("EXAMPLE 1: Binary Classification")
print("Will a Student Pass? (Based on Study Hours & Sleep)")
print("=" * 60)

# Step 1: Create sample data
np.random.seed(42)
n_students = 200

# Features
study_hours = np.random.uniform(0, 12, n_students)
sleep_hours = np.random.uniform(3, 10, n_students)

# Pass/Fail logic: students who study more AND sleep well tend to pass
# Score formula: study + sleep contribution
score = 2 * study_hours + 1.5 * sleep_hours + np.random.normal(0, 3, n_students)
passed = (score > 18).astype(int)  # 1 = Pass, 0 = Fail

X = np.column_stack([study_hours, sleep_hours])
y = passed

print(f"\nDataset: {n_students} students")
print(f"Passed: {sum(y)} | Failed: {n_students - sum(y)}")

# Step 2: Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

# Step 3: Scale features (important for Logistic Regression)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Step 4: Create and train the model
model = LogisticRegression(random_state=42)
model.fit(X_train_scaled, y_train)

# Step 5: Make predictions
y_pred = model.predict(X_test_scaled)
y_prob = model.predict_proba(X_test_scaled)[:, 1]  # Probability of passing

# Step 6: Evaluate the model
accuracy = accuracy_score(y_test, y_pred)
conf_matrix = confusion_matrix(y_test, y_pred)

print(f"\n--- Model Evaluation ---")
print(f"Accuracy: {accuracy:.2%}")
print(f"\nConfusion Matrix:")
print(f"                 Predicted Fail  Predicted Pass")
print(f"  Actual Fail:       {conf_matrix[0][0]:>4}            {conf_matrix[0][1]:>4}")
print(f"  Actual Pass:       {conf_matrix[1][0]:>4}            {conf_matrix[1][1]:>4}")

print(f"\nDetailed Classification Report:")
print(classification_report(y_test, y_pred, target_names=['Fail', 'Pass']))

# Step 7: Understanding the output
print("--- Understanding the Metrics ---")
print(f"  Precision: Of all students predicted to PASS, how many actually passed?")
print(f"  Recall:    Of all students who actually PASSED, how many did we catch?")
print(f"  F1-Score:  Harmonic mean of Precision and Recall")

# Step 8: Predict for a specific student
new_student = scaler.transform([[8, 7]])  # 8 hours study, 7 hours sleep
prob = model.predict_proba(new_student)[0]
prediction = model.predict(new_student)[0]
print(f"\nPrediction for a student studying 8hrs with 7hrs sleep:")
print(f"  Probability of Failing: {prob[0]:.2%}")
print(f"  Probability of Passing: {prob[1]:.2%}")
print(f"  Prediction: {'PASS' if prediction == 1 else 'FAIL'}")

# Step 9: Visualize
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Plot 1: Decision boundary
h = 0.02
x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))
Z = model.predict(scaler.transform(np.c_[xx.ravel(), yy.ravel()]))
Z = Z.reshape(xx.shape)

axes[0].contourf(xx, yy, Z, alpha=0.3, cmap='RdYlGn')
axes[0].scatter(X[y == 0, 0], X[y == 0, 1], c='red', alpha=0.5, label='Fail', edgecolors='k')
axes[0].scatter(X[y == 1, 0], X[y == 1, 1], c='green', alpha=0.5, label='Pass', edgecolors='k')
axes[0].set_xlabel('Study Hours')
axes[0].set_ylabel('Sleep Hours')
axes[0].set_title('Decision Boundary')
axes[0].legend()

# Plot 2: Confusion Matrix heatmap
im = axes[1].imshow(conf_matrix, cmap='Blues')
axes[1].set_xticks([0, 1])
axes[1].set_yticks([0, 1])
axes[1].set_xticklabels(['Fail', 'Pass'])
axes[1].set_yticklabels(['Fail', 'Pass'])
axes[1].set_xlabel('Predicted')
axes[1].set_ylabel('Actual')
axes[1].set_title('Confusion Matrix')
for i in range(2):
    for j in range(2):
        axes[1].text(j, i, str(conf_matrix[i, j]), ha='center', va='center', fontsize=20)

# Plot 3: ROC Curve
fpr, tpr, thresholds = roc_curve(y_test, y_prob)
auc_score = roc_auc_score(y_test, y_prob)
axes[2].plot(fpr, tpr, color='blue', linewidth=2, label=f'ROC Curve (AUC = {auc_score:.3f})')
axes[2].plot([0, 1], [0, 1], 'r--', label='Random Classifier')
axes[2].set_xlabel('False Positive Rate')
axes[2].set_ylabel('True Positive Rate')
axes[2].set_title('ROC Curve')
axes[2].legend()
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('ml_algorithms_examples/plots/02_logistic_regression.png', dpi=150, bbox_inches='tight')
plt.show()

# ============================================================
# EXAMPLE 2: Multi-class Classification
# Classifying iris flowers into 3 species
# ============================================================

print("\n" + "=" * 60)
print("EXAMPLE 2: Multi-class Logistic Regression")
print("Classifying Iris Flowers into 3 Species")
print("=" * 60)

from sklearn.datasets import load_iris

# Load the famous Iris dataset
iris = load_iris()
X_iris = iris.data
y_iris = iris.target

print(f"\nDataset: {len(X_iris)} flowers")
print(f"Features: {iris.feature_names}")
print(f"Classes: {list(iris.target_names)}")
print(f"Samples per class: {np.bincount(y_iris)}")

# Split and scale
X_train_i, X_test_i, y_train_i, y_test_i = train_test_split(
    X_iris, y_iris, test_size=0.3, random_state=42
)

scaler_i = StandardScaler()
X_train_i_scaled = scaler_i.fit_transform(X_train_i)
X_test_i_scaled = scaler_i.transform(X_test_i)

# Train multi-class logistic regression
model_iris = LogisticRegression(max_iter=200, random_state=42)
model_iris.fit(X_train_i_scaled, y_train_i)

# Evaluate
y_pred_i = model_iris.predict(X_test_i_scaled)
print(f"\nAccuracy: {accuracy_score(y_test_i, y_pred_i):.2%}")
print(f"\nClassification Report:")
print(classification_report(y_test_i, y_pred_i, target_names=iris.target_names))

print("\n--- KEY TAKEAWAYS ---")
print("1. Logistic Regression outputs PROBABILITIES (0-1), not raw values")
print("2. It uses the Sigmoid function to map values to probabilities")
print("3. Decision boundary is LINEAR (a straight line or hyperplane)")
print("4. Works well when classes are linearly separable")
print("5. Can handle multi-class problems using One-vs-Rest strategy")
print("6. Always SCALE your features before training!")
