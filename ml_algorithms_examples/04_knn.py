"""
=============================================================================
K-NEAREST NEIGHBORS (KNN) - Machine Learning Algorithm #5
=============================================================================

WHAT IS KNN?
------------
KNN is one of the simplest ML algorithms. It classifies a new data point
based on the majority class of its K nearest neighbors.

Analogy: "Tell me who your friends are, and I'll tell you who you are."
If most of your 5 nearest neighbors are cats, you're probably a cat too!

HOW IT WORKS:
1. Choose K (number of neighbors to consider)
2. Calculate distance from the new point to ALL training points
3. Find the K closest training points
4. Take the majority vote of those K neighbors
5. Assign that class to the new point

WHERE TO USE IT:
- Recommendation systems ("users who liked X also liked Y")
- Image recognition
- Pattern recognition
- Anomaly detection

KEY CONCEPTS:
- K value: Small K = complex boundary (overfit), Large K = smooth boundary (underfit)
- Distance metrics: Euclidean, Manhattan, Minkowski
- Feature scaling: CRITICAL for KNN (distance-based algorithm)
- Curse of dimensionality: KNN struggles with many features
=============================================================================
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
from sklearn.datasets import load_digits

# ============================================================
# EXAMPLE 1: KNN Classification
# Classifying fruits based on weight and color intensity
# ============================================================

print("=" * 60)
print("EXAMPLE 1: KNN Classification")
print("Classifying Fruits by Weight and Sweetness")
print("=" * 60)

# Create fruit dataset
np.random.seed(42)

# Apple: medium weight, medium sweetness
apple_weight = np.random.normal(180, 20, 50)
apple_sweet = np.random.normal(6, 1, 50)

# Orange: medium weight, lower sweetness
orange_weight = np.random.normal(200, 30, 50)
orange_sweet = np.random.normal(4, 1, 50)

# Grape: low weight, high sweetness
grape_weight = np.random.normal(5, 2, 50)
grape_sweet = np.random.normal(8, 1, 50)

# Combine data
X = np.vstack([
    np.column_stack([apple_weight, apple_sweet]),
    np.column_stack([orange_weight, orange_sweet]),
    np.column_stack([grape_weight, grape_sweet])
])
y = np.array([0]*50 + [1]*50 + [2]*50)  # 0=Apple, 1=Orange, 2=Grape
fruit_names = ['Apple', 'Orange', 'Grape']

print(f"\nDataset: {len(X)} fruits")
print(f"Features: Weight (grams), Sweetness (1-10)")
print(f"Classes: {fruit_names}")

# Split and scale
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Try different K values
print(f"\n--- Finding the Best K ---")
k_values = range(1, 21)
accuracies = []

for k in k_values:
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train_scaled, y_train)
    acc = knn.score(X_test_scaled, y_test)
    accuracies.append(acc)
    if k <= 10:
        print(f"  K={k:>2}: Accuracy = {acc:.2%}")

best_k = k_values[np.argmax(accuracies)]
best_acc = max(accuracies)
print(f"\n  Best K = {best_k} with accuracy = {best_acc:.2%}")

# Train final model with best K
knn_model = KNeighborsClassifier(n_neighbors=best_k)
knn_model.fit(X_train_scaled, y_train)
y_pred = knn_model.predict(X_test_scaled)

print(f"\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=fruit_names))

# Predict a new fruit
new_fruit = scaler.transform([[150, 7]])  # 150g, sweetness 7
prediction = knn_model.predict(new_fruit)
proba = knn_model.predict_proba(new_fruit)[0]
print(f"New fruit (150g, sweetness=7):")
print(f"  Prediction: {fruit_names[prediction[0]]}")
for name, prob in zip(fruit_names, proba):
    print(f"  P({name}): {prob:.2%}")

# Visualize
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Plot 1: Data and decision boundary
h = 0.3
x_min, x_max = X_train_scaled[:, 0].min() - 1, X_train_scaled[:, 0].max() + 1
y_min, y_max = X_train_scaled[:, 1].min() - 1, X_train_scaled[:, 1].max() + 1
xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))
Z = knn_model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

colors = ['red', 'orange', 'purple']
axes[0].contourf(xx, yy, Z, alpha=0.2, cmap='RdYlBu')
for i, (name, color) in enumerate(zip(fruit_names, colors)):
    mask = y_train == i
    axes[0].scatter(X_train_scaled[mask, 0], X_train_scaled[mask, 1],
                    c=color, label=name, alpha=0.7, edgecolors='k')
axes[0].set_xlabel('Weight (scaled)')
axes[0].set_ylabel('Sweetness (scaled)')
axes[0].set_title(f'KNN Decision Boundary (K={best_k})')
axes[0].legend()

# Plot 2: K vs Accuracy (Elbow method)
axes[1].plot(k_values, accuracies, 'b-o', markersize=5)
axes[1].axvline(x=best_k, color='red', linestyle='--', label=f'Best K={best_k}')
axes[1].set_xlabel('K (Number of Neighbors)')
axes[1].set_ylabel('Accuracy')
axes[1].set_title('Choosing K: Accuracy vs K Value')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

# Plot 3: Effect of K on decision boundary
for idx, k_demo in enumerate([1, 5, 15]):
    ax_inset = fig.add_axes([0.68 + idx * 0.01, 0.1, 0.3, 0.8]) if idx == 0 else None

knn_demo = {}
for k_val in [1, 5, 15]:
    knn_temp = KNeighborsClassifier(n_neighbors=k_val)
    knn_temp.fit(X_train_scaled, y_train)
    knn_demo[k_val] = knn_temp.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

# Show K=1 (overfitting) vs K=15 (smoother)
axes[2].contourf(xx, yy, knn_demo[1], alpha=0.15, cmap='RdYlBu')
axes[2].contour(xx, yy, knn_demo[1], alpha=0.3, colors='blue', linewidths=0.5)
axes[2].contour(xx, yy, knn_demo[15], alpha=0.8, colors='red', linewidths=2)
for i, (name, color) in enumerate(zip(fruit_names, colors)):
    mask = y_test == i
    axes[2].scatter(X_test_scaled[mask, 0], X_test_scaled[mask, 1],
                    c=color, alpha=0.7, edgecolors='k', s=50)
axes[2].set_xlabel('Weight (scaled)')
axes[2].set_ylabel('Sweetness (scaled)')
axes[2].set_title('K=1 (blue/filled) vs K=15 (red lines)')

plt.tight_layout()
plt.savefig('ml_algorithms_examples/plots/04_knn.png', dpi=150, bbox_inches='tight')
plt.show()

# ============================================================
# EXAMPLE 2: KNN on Handwritten Digits
# ============================================================

print("\n" + "=" * 60)
print("EXAMPLE 2: KNN for Handwritten Digit Recognition")
print("=" * 60)

# Load digits dataset (8x8 pixel images of digits 0-9)
digits = load_digits()
X_digits = digits.data
y_digits = digits.target

print(f"\nDataset: {len(X_digits)} handwritten digit images")
print(f"Image size: 8x8 pixels = 64 features")
print(f"Classes: digits 0-9")

# Split
X_train_d, X_test_d, y_train_d, y_test_d = train_test_split(
    X_digits, y_digits, test_size=0.2, random_state=42
)

# Scale
scaler_d = StandardScaler()
X_train_d_scaled = scaler_d.fit_transform(X_train_d)
X_test_d_scaled = scaler_d.transform(X_test_d)

# Train KNN
knn_digits = KNeighborsClassifier(n_neighbors=3)
knn_digits.fit(X_train_d_scaled, y_train_d)
y_pred_d = knn_digits.predict(X_test_d_scaled)

accuracy_d = accuracy_score(y_test_d, y_pred_d)
print(f"\nKNN (K=3) Accuracy: {accuracy_d:.2%}")
print(f"\nClassification Report:")
print(classification_report(y_test_d, y_pred_d))

# Show some predictions
fig, axes = plt.subplots(2, 5, figsize=(15, 6))
for i, ax in enumerate(axes.flat):
    ax.imshow(X_test_d[i].reshape(8, 8), cmap='gray')
    color = 'green' if y_pred_d[i] == y_test_d[i] else 'red'
    ax.set_title(f'Pred: {y_pred_d[i]} (True: {y_test_d[i]})', color=color, fontsize=12)
    ax.axis('off')
plt.suptitle('KNN Digit Recognition Results', fontsize=14)
plt.tight_layout()
plt.savefig('ml_algorithms_examples/plots/04b_knn_digits.png', dpi=150, bbox_inches='tight')
plt.show()

print("\n--- KEY TAKEAWAYS ---")
print("1. KNN is a 'lazy learner' - it memorizes ALL training data")
print("2. No training phase! All computation happens at prediction time")
print("3. ALWAYS scale your features (distance-based algorithm)")
print("4. Small K = complex boundary (overfitting risk)")
print("5. Large K = smooth boundary (underfitting risk)")
print("6. Use odd K for binary classification to avoid ties")
print("7. KNN gets slow with large datasets (must compute all distances)")
print("8. Struggles with high-dimensional data (curse of dimensionality)")
