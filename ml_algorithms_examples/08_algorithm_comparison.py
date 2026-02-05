"""
=============================================================================
ALGORITHM COMPARISON - Putting It All Together
=============================================================================

This script compares ALL the algorithms we've learned on the same dataset,
so you can see their strengths and weaknesses side by side.

ALGORITHM CHEAT SHEET:
----------------------
| Algorithm          | Type           | Best For                    | Interpretable? |
|--------------------|----------------|-----------------------------|----------------|
| Linear Regression  | Regression     | Continuous predictions      | Yes            |
| Logistic Regression| Classification | Binary/multi-class (linear) | Yes            |
| Decision Tree      | Both           | Rule-based decisions        | Very Yes       |
| Random Forest      | Both           | General-purpose, robust     | Medium         |
| KNN                | Both           | Pattern matching            | Yes            |
| K-Means            | Clustering     | Grouping unlabeled data     | Yes            |
| SVM                | Both           | Clear margin problems       | Medium         |
| Neural Network     | Both           | Complex, non-linear patterns| No (black box) |

CHOOSING THE RIGHT ALGORITHM:
1. Small dataset + interpretability needed -> Decision Tree or Logistic Regression
2. Large dataset + complex patterns -> Random Forest or Neural Network
3. No labels available -> K-Means Clustering
4. Text classification -> SVM or Logistic Regression
5. Image recognition -> Neural Network
6. Need a quick baseline -> Logistic Regression (classification) or Linear Regression (regression)
=============================================================================
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from sklearn.datasets import make_classification, make_moons, make_circles

# Import all algorithms
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier

# ============================================================
# COMPARISON 1: All classifiers on the same dataset
# ============================================================

print("=" * 70)
print("COMPARISON 1: All Algorithms on the Same Classification Dataset")
print("=" * 70)

# Create a moderately complex dataset
X, y = make_classification(
    n_samples=1000, n_features=20, n_informative=10,
    n_redundant=5, n_classes=2, random_state=42
)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Define all classifiers
classifiers = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Decision Tree': DecisionTreeClassifier(max_depth=5, random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
    'K-Nearest Neighbors': KNeighborsClassifier(n_neighbors=5),
    'SVM (RBF)': SVC(kernel='rbf', random_state=42),
    'Neural Network': MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42),
}

# Train and evaluate each classifier
print(f"\nDataset: 1000 samples, 20 features, 2 classes")
print(f"Train: {len(X_train)} | Test: {len(X_test)}")
print(f"\n{'Algorithm':<25} {'Train Acc':>10} {'Test Acc':>10} {'CV Mean':>10} {'CV Std':>8}")
print("-" * 70)

results = {}
for name, clf in classifiers.items():
    # Train
    clf.fit(X_train_scaled, y_train)

    # Evaluate
    train_acc = clf.score(X_train_scaled, y_train)
    test_acc = clf.score(X_test_scaled, y_test)

    # Cross-validation (5-fold)
    cv_scores = cross_val_score(clf, X_train_scaled, y_train, cv=5)

    results[name] = {
        'train_acc': train_acc,
        'test_acc': test_acc,
        'cv_mean': cv_scores.mean(),
        'cv_std': cv_scores.std()
    }

    overfit = "OVERFIT!" if (train_acc - test_acc) > 0.05 else ""
    print(f"  {name:<23} {train_acc:>9.2%} {test_acc:>9.2%} {cv_scores.mean():>9.2%} {cv_scores.std():>7.3f} {overfit}")

# Find the winner
best_algo = max(results, key=lambda x: results[x]['test_acc'])
print(f"\n  Winner: {best_algo} (Test Accuracy: {results[best_algo]['test_acc']:.2%})")

# ============================================================
# COMPARISON 2: Decision Boundaries on 2D datasets
# ============================================================

print("\n" + "=" * 70)
print("COMPARISON 2: Decision Boundaries on Different Data Shapes")
print("=" * 70)

# Create three different 2D datasets
datasets = {
    'Linearly Separable': make_classification(n_samples=300, n_features=2,
                                               n_informative=2, n_redundant=0,
                                               n_clusters_per_class=1, random_state=42),
    'Moon-Shaped': make_moons(n_samples=300, noise=0.2, random_state=42),
    'Circular': make_circles(n_samples=300, noise=0.15, factor=0.5, random_state=42),
}

# Simplified classifiers for visualization
viz_classifiers = {
    'Logistic Reg.': LogisticRegression(max_iter=1000),
    'Decision Tree': DecisionTreeClassifier(max_depth=4),
    'Random Forest': RandomForestClassifier(n_estimators=50),
    'KNN (K=5)': KNeighborsClassifier(n_neighbors=5),
    'SVM (RBF)': SVC(kernel='rbf'),
    'Neural Net': MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=1000),
}

fig, axes = plt.subplots(len(datasets), len(viz_classifiers), figsize=(24, 12))

for row, (data_name, (X_data, y_data)) in enumerate(datasets.items()):
    # Scale
    sc = StandardScaler()
    X_scaled = sc.fit_transform(X_data)

    h = 0.02
    x_min, x_max = X_scaled[:, 0].min() - 1, X_scaled[:, 0].max() + 1
    y_min, y_max = X_scaled[:, 1].min() - 1, X_scaled[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))

    for col, (clf_name, clf) in enumerate(viz_classifiers.items()):
        ax = axes[row, col]
        clf.fit(X_scaled, y_data)
        Z = clf.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

        ax.contourf(xx, yy, Z, alpha=0.3, cmap='RdBu')
        ax.scatter(X_scaled[y_data == 0, 0], X_scaled[y_data == 0, 1],
                   c='red', alpha=0.5, s=15, edgecolors='k', linewidths=0.5)
        ax.scatter(X_scaled[y_data == 1, 0], X_scaled[y_data == 1, 1],
                   c='blue', alpha=0.5, s=15, edgecolors='k', linewidths=0.5)

        acc = clf.score(X_scaled, y_data)
        if row == 0:
            ax.set_title(f'{clf_name}', fontsize=11, fontweight='bold')
        ax.text(0.02, 0.98, f'{acc:.0%}', transform=ax.transAxes,
                fontsize=10, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

        if col == 0:
            ax.set_ylabel(data_name, fontsize=12, fontweight='bold')

        ax.set_xticks([])
        ax.set_yticks([])

plt.suptitle('Algorithm Comparison: Decision Boundaries on Different Data Shapes',
             fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('ml_algorithms_examples/plots/08_comparison.png', dpi=150, bbox_inches='tight')
plt.show()

# ============================================================
# COMPARISON 3: When to use which algorithm
# ============================================================

print("\n" + "=" * 70)
print("QUICK REFERENCE: When to Use Which Algorithm")
print("=" * 70)

print("""
STEP 1: What type of problem do you have?
  |
  +-- Predicting a NUMBER (regression)?
  |     -> Start with Linear Regression
  |     -> Try Random Forest Regressor for non-linear patterns
  |     -> Use Neural Network for very complex data
  |
  +-- Predicting a CATEGORY (classification)?
  |     -> Start with Logistic Regression (simple, fast baseline)
  |     -> Try Random Forest (usually the best general-purpose)
  |     -> Use SVM for small datasets with clear margins
  |     -> Use Neural Network for images/text/complex patterns
  |
  +-- Finding GROUPS in data (no labels)?
        -> Use K-Means Clustering
        -> Try DBSCAN for non-spherical clusters

STEP 2: Consider your constraints:
  +-- Need to EXPLAIN the model to stakeholders?
  |     -> Decision Tree (most interpretable)
  |     -> Logistic Regression (coefficients are meaningful)
  |
  +-- Have a SMALL dataset (< 1000 samples)?
  |     -> SVM, Logistic Regression, KNN
  |     -> AVOID Neural Networks (need lots of data)
  |
  +-- Have a LARGE dataset (> 100,000 samples)?
  |     -> Random Forest, Neural Network
  |     -> AVOID KNN (too slow at prediction time)
  |
  +-- Need FAST predictions?
        -> Logistic Regression, Decision Tree (fastest)
        -> AVOID KNN (computes distances to ALL training points)

STEP 3: The Golden Rule
  -> Always start SIMPLE, then add complexity only if needed!
  -> Logistic Regression -> Random Forest -> Neural Network
""")

# ============================================================
# Summary bar chart
# ============================================================

fig, ax = plt.subplots(figsize=(12, 6))

# Results
names = list(results.keys())
test_accs = [results[n]['test_acc'] for n in names]
train_accs = [results[n]['train_acc'] for n in names]

x = np.arange(len(names))
width = 0.35

bars1 = ax.bar(x - width/2, train_accs, width, label='Train Accuracy', color='#4ECDC4', alpha=0.8)
bars2 = ax.bar(x + width/2, test_accs, width, label='Test Accuracy', color='#FF6B6B', alpha=0.8)

ax.set_ylabel('Accuracy', fontsize=12)
ax.set_title('Algorithm Comparison: Training vs Test Accuracy', fontsize=14)
ax.set_xticks(x)
ax.set_xticklabels(names, rotation=30, ha='right', fontsize=10)
ax.legend(fontsize=11)
ax.set_ylim(0.8, 1.02)
ax.grid(True, alpha=0.3, axis='y')

# Add value labels on bars
for bar in bars1:
    height = bar.get_height()
    ax.annotate(f'{height:.1%}', xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3), textcoords="offset points", ha='center', fontsize=8)
for bar in bars2:
    height = bar.get_height()
    ax.annotate(f'{height:.1%}', xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3), textcoords="offset points", ha='center', fontsize=8)

plt.tight_layout()
plt.savefig('ml_algorithms_examples/plots/08b_accuracy_comparison.png', dpi=150, bbox_inches='tight')
plt.show()

print("\nAll comparisons complete! Check the plots/ folder for visualizations.")
