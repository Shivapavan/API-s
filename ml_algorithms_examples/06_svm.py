"""
=============================================================================
SUPPORT VECTOR MACHINE (SVM) - Machine Learning Algorithm #7
=============================================================================

WHAT IS SVM?
------------
SVM finds the BEST boundary (hyperplane) that separates different classes.
"Best" means the boundary with the MAXIMUM MARGIN - the widest possible
gap between classes.

Analogy: Imagine two groups of people on a field. SVM draws a line between
them such that the gap between the closest people from each group is as
wide as possible. Those closest people are called "Support Vectors."

THE KERNEL TRICK:
When data isn't linearly separable, SVM uses the "Kernel Trick" to project
data into a higher dimension where it CAN be separated by a line.

Imagine 2D data in a circle pattern - can't separate with a line.
But lift it into 3D (using x^2 + y^2 as height), and now you can!

WHERE TO USE IT:
- Text classification (spam detection, sentiment analysis)
- Image classification
- Handwriting recognition
- Bioinformatics (protein classification)
- Works great on small-to-medium datasets with clear margins

KEY CONCEPTS:
- Hyperplane: The decision boundary
- Support Vectors: Data points closest to the boundary
- Margin: Distance between boundary and nearest points
- Kernel: Function that transforms data (linear, RBF, polynomial)
- C parameter: Controls tradeoff between smooth boundary and classifying training points correctly
=============================================================================
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.svm import SVC, SVR
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
from sklearn.datasets import make_moons, make_circles

# ============================================================
# EXAMPLE 1: Linear SVM
# Separating two classes with maximum margin
# ============================================================

print("=" * 60)
print("EXAMPLE 1: Linear SVM")
print("Finding the Best Separating Line")
print("=" * 60)

# Create linearly separable data
np.random.seed(42)
n = 100
X_class0 = np.random.randn(n, 2) + np.array([2, 2])
X_class1 = np.random.randn(n, 2) + np.array([-2, -2])
X_linear = np.vstack([X_class0, X_class1])
y_linear = np.array([0]*n + [1]*n)

# Train Linear SVM
svm_linear = SVC(kernel='linear', C=1.0)
svm_linear.fit(X_linear, y_linear)

print(f"\nDataset: {len(X_linear)} points, 2 classes")
print(f"Number of Support Vectors: {sum(svm_linear.n_support_)}")
print(f"Support Vectors per class: {svm_linear.n_support_}")
print(f"Accuracy: {svm_linear.score(X_linear, y_linear):.2%}")

# Visualize with margin and support vectors
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Plot 1: Linear SVM with margin
ax = axes[0]
h = 0.02
x_min, x_max = X_linear[:, 0].min() - 1, X_linear[:, 0].max() + 1
y_min, y_max = X_linear[:, 1].min() - 1, X_linear[:, 1].max() + 1
xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))

Z = svm_linear.decision_function(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
ax.contourf(xx, yy, Z, levels=[-1, 0, 1], alpha=0.2, colors=['#FFAAAA', '#AAAAFF'])
ax.contour(xx, yy, Z, levels=[-1, 0, 1], colors=['red', 'black', 'blue'],
           linestyles=['--', '-', '--'], linewidths=[1, 2, 1])

ax.scatter(X_class0[:, 0], X_class0[:, 1], c='red', alpha=0.5, label='Class 0')
ax.scatter(X_class1[:, 0], X_class1[:, 1], c='blue', alpha=0.5, label='Class 1')
ax.scatter(svm_linear.support_vectors_[:, 0], svm_linear.support_vectors_[:, 1],
           s=200, facecolors='none', edgecolors='black', linewidths=2, label='Support Vectors')
ax.set_title('Linear SVM with Margin')
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3)

# ============================================================
# EXAMPLE 2: Non-linear SVM with different kernels
# ============================================================

print("\n" + "=" * 60)
print("EXAMPLE 2: Non-linear SVM (Kernel Trick)")
print("When Data Can't Be Separated by a Straight Line")
print("=" * 60)

# Create non-linearly separable data (moon-shaped)
X_moons, y_moons = make_moons(n_samples=200, noise=0.2, random_state=42)

# Scale data
scaler = StandardScaler()
X_moons_scaled = scaler.fit_transform(X_moons)

# Try different kernels
kernels = {
    'linear': SVC(kernel='linear', C=1.0),
    'rbf': SVC(kernel='rbf', C=1.0, gamma='scale'),
    'poly': SVC(kernel='poly', degree=3, C=1.0),
}

print(f"\nDataset: Moon-shaped data (200 points)")
print(f"\n--- Comparing Kernels ---")

for name, model in kernels.items():
    model.fit(X_moons_scaled, y_moons)
    acc = model.score(X_moons_scaled, y_moons)
    n_sv = sum(model.n_support_)
    print(f"  {name:>10} kernel: Accuracy={acc:.2%}, Support Vectors={n_sv}")

# Plot 2: RBF kernel on moon data
ax = axes[1]
X_plot = X_moons_scaled
svm_rbf = kernels['rbf']

h = 0.02
x_min, x_max = X_plot[:, 0].min() - 1, X_plot[:, 0].max() + 1
y_min, y_max = X_plot[:, 1].min() - 1, X_plot[:, 1].max() + 1
xx2, yy2 = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))

Z2 = svm_rbf.predict(np.c_[xx2.ravel(), yy2.ravel()]).reshape(xx2.shape)
ax.contourf(xx2, yy2, Z2, alpha=0.3, cmap='RdBu')
ax.scatter(X_plot[y_moons == 0, 0], X_plot[y_moons == 0, 1], c='red', alpha=0.6, label='Class 0')
ax.scatter(X_plot[y_moons == 1, 0], X_plot[y_moons == 1, 1], c='blue', alpha=0.6, label='Class 1')
ax.set_title('RBF Kernel SVM (Moon Data)')
ax.legend()
ax.grid(True, alpha=0.3)

# ============================================================
# EXAMPLE 3: Effect of C parameter
# ============================================================

print("\n" + "=" * 60)
print("EXAMPLE 3: Effect of C Parameter")
print("=" * 60)

# Create data with some overlap
X_circles, y_circles = make_circles(n_samples=200, noise=0.15, factor=0.5, random_state=42)
scaler2 = StandardScaler()
X_circles_scaled = scaler2.fit_transform(X_circles)

C_values = [0.01, 0.1, 1, 10, 100]
print(f"\n--- Effect of C on Classification ---")
for C in C_values:
    svm_c = SVC(kernel='rbf', C=C, gamma='scale')
    svm_c.fit(X_circles_scaled, y_circles)
    acc = svm_c.score(X_circles_scaled, y_circles)
    n_sv = sum(svm_c.n_support_)
    print(f"  C={C:>6}: Accuracy={acc:.2%}, Support Vectors={n_sv}")
    print(f"           {'(Wider margin, more errors)' if C < 1 else '(Narrower margin, fewer errors)' if C > 1 else '(Balanced)'}")

# Plot 3: Circle data with RBF kernel
ax = axes[2]
svm_circle = SVC(kernel='rbf', C=1.0, gamma='scale')
svm_circle.fit(X_circles_scaled, y_circles)

h = 0.02
x_min, x_max = X_circles_scaled[:, 0].min() - 1, X_circles_scaled[:, 0].max() + 1
y_min, y_max = X_circles_scaled[:, 1].min() - 1, X_circles_scaled[:, 1].max() + 1
xx3, yy3 = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))

Z3 = svm_circle.predict(np.c_[xx3.ravel(), yy3.ravel()]).reshape(xx3.shape)
ax.contourf(xx3, yy3, Z3, alpha=0.3, cmap='RdBu')
ax.scatter(X_circles_scaled[y_circles == 0, 0], X_circles_scaled[y_circles == 0, 1],
           c='red', alpha=0.6, label='Class 0')
ax.scatter(X_circles_scaled[y_circles == 1, 0], X_circles_scaled[y_circles == 1, 1],
           c='blue', alpha=0.6, label='Class 1')
ax.scatter(svm_circle.support_vectors_[:, 0], svm_circle.support_vectors_[:, 1],
           s=150, facecolors='none', edgecolors='yellow', linewidths=2, label='Support Vectors')
ax.set_title('RBF Kernel on Circle Data')
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('ml_algorithms_examples/plots/06_svm.png', dpi=150, bbox_inches='tight')
plt.show()

print("\n--- KEY TAKEAWAYS ---")
print("1. SVM finds the boundary with MAXIMUM MARGIN between classes")
print("2. Support Vectors are the critical points closest to the boundary")
print("3. The Kernel Trick handles non-linearly separable data")
print("4. Common kernels: linear, RBF (Gaussian), polynomial")
print("5. C parameter: High C = fit training data closely (risk overfit)")
print("                Low C  = wider margin, more tolerant of errors")
print("6. gamma parameter (RBF): Controls the 'reach' of each point")
print("7. SVM works great on small-medium datasets")
print("8. Less effective on very large datasets or noisy data with overlapping classes")
