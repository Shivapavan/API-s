"""
=============================================================================
DECISION TREE & RANDOM FOREST - Machine Learning Algorithms #3 & #4
=============================================================================

WHAT IS A DECISION TREE?
------------------------
A Decision Tree is like a flowchart. It splits data based on feature values,
creating a tree of decisions that leads to a prediction.

Think of it as playing "20 Questions":
  - Is temperature > 30C? -> Yes -> Is humidity > 70%? -> Yes -> "Rain likely"

WHAT IS A RANDOM FOREST?
-------------------------
A Random Forest is an ENSEMBLE of many Decision Trees. Each tree is trained
on a random subset of data and features. The final prediction is the majority
vote (classification) or average (regression) of all trees.

Think of it as "Wisdom of the Crowd" - many mediocre trees together make
excellent predictions!

WHERE TO USE THEM:
- Customer segmentation
- Medical diagnosis
- Credit scoring
- Feature importance analysis
- Any classification/regression problem

KEY CONCEPTS:
- Entropy/Gini Impurity: Measures "disorder" in data (used to decide splits)
- Information Gain: How much a split reduces disorder
- Overfitting: Trees can memorize training data (pruning helps)
- Bagging: Training trees on random subsets (what Random Forest does)
=============================================================================
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.datasets import load_wine

# ============================================================
# EXAMPLE 1: Decision Tree
# Predicting customer purchase decisions
# ============================================================

print("=" * 60)
print("EXAMPLE 1: Decision Tree Classifier")
print("Will a Customer Buy the Product?")
print("=" * 60)

# Create sample data: customer features
np.random.seed(42)
n_customers = 300

# Features
age = np.random.randint(18, 70, n_customers)
income = np.random.uniform(20000, 150000, n_customers)  # Annual income
time_on_site = np.random.uniform(1, 30, n_customers)     # Minutes on website
previous_purchases = np.random.randint(0, 20, n_customers)

# Purchase logic (non-linear relationships - perfect for trees!)
buy = ((income > 50000) & (time_on_site > 10) |
       (previous_purchases > 5) & (age > 25) |
       (income > 100000)).astype(int)
# Add some noise
noise_idx = np.random.choice(n_customers, 20, replace=False)
buy[noise_idx] = 1 - buy[noise_idx]

X = np.column_stack([age, income, time_on_site, previous_purchases])
feature_names = ['Age', 'Income', 'Time on Site (min)', 'Previous Purchases']
y = buy

print(f"\nDataset: {n_customers} customers")
print(f"Buyers: {sum(y)} | Non-buyers: {n_customers - sum(y)}")

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

# Train Decision Tree
dt_model = DecisionTreeClassifier(max_depth=4, random_state=42)
dt_model.fit(X_train, y_train)

# Evaluate
y_pred_dt = dt_model.predict(X_test)
accuracy_dt = accuracy_score(y_test, y_pred_dt)

print(f"\n--- Decision Tree Results ---")
print(f"Accuracy: {accuracy_dt:.2%}")
print(f"Tree Depth: {dt_model.get_depth()}")
print(f"Number of Leaves: {dt_model.get_n_leaves()}")

print(f"\nClassification Report:")
print(classification_report(y_test, y_pred_dt, target_names=['No Buy', 'Buy']))

# Feature Importance (one of the best features of Decision Trees!)
print(f"\n--- Feature Importance ---")
importances = dt_model.feature_importances_
for name, importance in sorted(zip(feature_names, importances), key=lambda x: -x[1]):
    bar = '#' * int(importance * 50)
    print(f"  {name:25s}: {importance:.4f} {bar}")

# Visualize the tree
fig, ax = plt.subplots(figsize=(20, 10))
plot_tree(dt_model,
          feature_names=feature_names,
          class_names=['No Buy', 'Buy'],
          filled=True,
          rounded=True,
          fontsize=10,
          ax=ax)
plt.title('Decision Tree: Customer Purchase Prediction', fontsize=16)
plt.tight_layout()
plt.savefig('ml_algorithms_examples/plots/03a_decision_tree.png', dpi=150, bbox_inches='tight')
plt.show()

# ============================================================
# EXAMPLE 2: Random Forest
# Classifying wine quality
# ============================================================

print("\n" + "=" * 60)
print("EXAMPLE 2: Random Forest Classifier")
print("Classifying Wine Types")
print("=" * 60)

# Load Wine dataset
wine = load_wine()
X_wine = wine.data
y_wine = wine.target

print(f"\nDataset: {len(X_wine)} wines")
print(f"Features ({len(wine.feature_names)}): {wine.feature_names[:5]}...")
print(f"Classes: {list(wine.target_names)}")

# Split data
X_train_w, X_test_w, y_train_w, y_test_w = train_test_split(
    X_wine, y_wine, test_size=0.25, random_state=42
)

# Train models with different numbers of trees to show the effect
n_trees_list = [1, 5, 10, 50, 100, 200]
accuracies = []

print(f"\n--- Effect of Number of Trees ---")
for n_trees in n_trees_list:
    rf = RandomForestClassifier(n_estimators=n_trees, random_state=42)
    rf.fit(X_train_w, y_train_w)
    acc = rf.score(X_test_w, y_test_w)
    accuracies.append(acc)
    print(f"  {n_trees:>3} trees -> Accuracy: {acc:.2%}")

# Train final model with 100 trees
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train_w, y_train_w)
y_pred_rf = rf_model.predict(X_test_w)

print(f"\n--- Random Forest (100 trees) Results ---")
print(f"Accuracy: {accuracy_score(y_test_w, y_pred_rf):.2%}")
print(f"\nClassification Report:")
print(classification_report(y_test_w, y_pred_rf, target_names=wine.target_names))

# Feature Importance from Random Forest
print(f"\n--- Feature Importance (Top 10) ---")
importances_rf = rf_model.feature_importances_
sorted_indices = np.argsort(importances_rf)[::-1]

for i in range(min(10, len(wine.feature_names))):
    idx = sorted_indices[i]
    bar = '#' * int(importances_rf[idx] * 50)
    print(f"  {wine.feature_names[idx]:25s}: {importances_rf[idx]:.4f} {bar}")

# ============================================================
# EXAMPLE 3: Decision Tree vs Random Forest comparison
# ============================================================

print("\n" + "=" * 60)
print("EXAMPLE 3: Decision Tree vs Random Forest Comparison")
print("=" * 60)

# Compare overfitting behavior
dt_train_acc = []
dt_test_acc = []
depths = range(1, 20)

for depth in depths:
    dt = DecisionTreeClassifier(max_depth=depth, random_state=42)
    dt.fit(X_train_w, y_train_w)
    dt_train_acc.append(dt.score(X_train_w, y_train_w))
    dt_test_acc.append(dt.score(X_test_w, y_test_w))

# Visualize comparisons
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Plot 1: Decision Tree overfitting with depth
axes[0].plot(depths, dt_train_acc, 'b-o', label='Training Accuracy', markersize=4)
axes[0].plot(depths, dt_test_acc, 'r-o', label='Testing Accuracy', markersize=4)
axes[0].set_xlabel('Tree Depth')
axes[0].set_ylabel('Accuracy')
axes[0].set_title('Decision Tree: Overfitting with Depth')
axes[0].legend()
axes[0].grid(True, alpha=0.3)
axes[0].axvline(x=4, color='green', linestyle='--', alpha=0.5, label='Optimal depth')

# Plot 2: Random Forest - accuracy vs number of trees
axes[1].plot(n_trees_list, accuracies, 'g-o', markersize=8, linewidth=2)
axes[1].set_xlabel('Number of Trees')
axes[1].set_ylabel('Accuracy')
axes[1].set_title('Random Forest: More Trees = Better')
axes[1].grid(True, alpha=0.3)

# Plot 3: Feature importance comparison
top_n = 8
indices = sorted_indices[:top_n]
axes[2].barh(range(top_n), importances_rf[indices], color='forestgreen', alpha=0.8)
axes[2].set_yticks(range(top_n))
axes[2].set_yticklabels([wine.feature_names[i] for i in indices])
axes[2].set_xlabel('Importance')
axes[2].set_title('Random Forest: Top Feature Importances')
axes[2].invert_yaxis()

plt.tight_layout()
plt.savefig('ml_algorithms_examples/plots/03b_random_forest.png', dpi=150, bbox_inches='tight')
plt.show()

best_dt_acc = max(dt_test_acc)
rf_acc = accuracy_score(y_test_w, y_pred_rf)
print(f"\n  Best Decision Tree accuracy: {best_dt_acc:.2%}")
print(f"  Random Forest accuracy:      {rf_acc:.2%}")
print(f"  Improvement:                 {(rf_acc - best_dt_acc)*100:+.1f}%")

print("\n--- KEY TAKEAWAYS ---")
print("1. Decision Trees split data using questions about features")
print("2. They are easy to interpret (you can visualize the tree)")
print("3. They tend to OVERFIT - limit depth or prune to prevent this")
print("4. Random Forest = many Decision Trees working together")
print("5. Random Forest reduces overfitting through averaging (bagging)")
print("6. Feature importance tells you WHICH features matter most")
print("7. Random Forest is one of the most reliable ML algorithms!")
