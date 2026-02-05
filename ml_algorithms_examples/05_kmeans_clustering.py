"""
=============================================================================
K-MEANS CLUSTERING - Machine Learning Algorithm #6
=============================================================================

WHAT IS K-MEANS CLUSTERING?
----------------------------
K-Means is an UNSUPERVISED learning algorithm. Unlike previous algorithms,
it doesn't need labeled data! It discovers groups (clusters) in data.

Analogy: Imagine throwing colored balls on a table and asking someone to
group them WITHOUT telling them the colors. They'd naturally group similar
balls together - that's clustering!

HOW IT WORKS:
1. Choose K (number of clusters)
2. Randomly place K centroids (cluster centers)
3. Assign each point to the nearest centroid
4. Move each centroid to the center of its assigned points
5. Repeat steps 3-4 until centroids stop moving

WHERE TO USE IT:
- Customer segmentation (grouping customers by behavior)
- Image compression (reducing colors)
- Document clustering (grouping similar articles)
- Anomaly detection
- Market segmentation

KEY CONCEPTS:
- Unsupervised: No labels needed! The algorithm finds structure on its own
- Centroid: The center point of each cluster
- Inertia: Sum of distances from each point to its centroid (lower = tighter clusters)
- Elbow Method: Technique to find the optimal number of clusters (K)
=============================================================================
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from sklearn.datasets import make_blobs

# ============================================================
# EXAMPLE 1: Basic K-Means Clustering
# Customer Segmentation by spending behavior
# ============================================================

print("=" * 60)
print("EXAMPLE 1: Customer Segmentation")
print("Grouping Customers by Annual Income & Spending Score")
print("=" * 60)

# Create synthetic customer data
np.random.seed(42)

# Generate 5 distinct customer segments
# Segment 1: Low income, low spending (budget-conscious)
s1_income = np.random.normal(25, 5, 40)
s1_spending = np.random.normal(20, 5, 40)

# Segment 2: Low income, high spending (overspenders)
s2_income = np.random.normal(25, 5, 30)
s2_spending = np.random.normal(80, 5, 30)

# Segment 3: High income, low spending (savers)
s3_income = np.random.normal(80, 5, 30)
s3_spending = np.random.normal(20, 5, 30)

# Segment 4: High income, high spending (premium)
s4_income = np.random.normal(80, 5, 40)
s4_spending = np.random.normal(80, 5, 40)

# Segment 5: Average income, average spending (mainstream)
s5_income = np.random.normal(50, 10, 60)
s5_spending = np.random.normal(50, 10, 60)

# Combine all segments
income = np.concatenate([s1_income, s2_income, s3_income, s4_income, s5_income])
spending = np.concatenate([s1_spending, s2_spending, s3_spending, s4_spending, s5_spending])

X = np.column_stack([income, spending])
print(f"\nDataset: {len(X)} customers")
print(f"Features: Annual Income (K$), Spending Score (1-100)")
print(f"Note: We DON'T know the groups - K-Means will find them!")

# Step 1: Find optimal K using the Elbow Method
print(f"\n--- Finding Optimal K (Elbow Method) ---")
inertias = []
silhouette_scores = []
K_range = range(2, 11)

for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X)
    inertias.append(kmeans.inertia_)
    sil_score = silhouette_score(X, kmeans.labels_)
    silhouette_scores.append(sil_score)
    print(f"  K={k}: Inertia={kmeans.inertia_:>10.1f}, Silhouette={sil_score:.3f}")

print(f"\n  Best Silhouette Score at K={K_range[np.argmax(silhouette_scores)]}")

# Step 2: Train final model with K=5
k_optimal = 5
kmeans_final = KMeans(n_clusters=k_optimal, random_state=42, n_init=10)
kmeans_final.fit(X)
labels = kmeans_final.labels_
centroids = kmeans_final.cluster_centers_

print(f"\n--- Clustering Results (K={k_optimal}) ---")
segment_names = ['Budget-Conscious', 'Overspenders', 'Mainstream', 'Savers', 'Premium']

for i in range(k_optimal):
    cluster_mask = labels == i
    n_customers = sum(cluster_mask)
    avg_income = X[cluster_mask, 0].mean()
    avg_spending = X[cluster_mask, 1].mean()
    print(f"\n  Cluster {i} ({segment_names[i]}):")
    print(f"    Customers: {n_customers}")
    print(f"    Avg Income: ${avg_income:.1f}K")
    print(f"    Avg Spending Score: {avg_spending:.1f}")

# Step 3: Predict cluster for a new customer
new_customer = np.array([[60, 70]])
predicted_cluster = kmeans_final.predict(new_customer)
print(f"\nNew customer (Income: $60K, Spending: 70):")
print(f"  Assigned to Cluster {predicted_cluster[0]} ({segment_names[predicted_cluster[0]]})")

# Visualize
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Plot 1: Elbow Method
axes[0].plot(K_range, inertias, 'b-o', markersize=8)
axes[0].axvline(x=5, color='red', linestyle='--', label='Optimal K=5')
axes[0].set_xlabel('Number of Clusters (K)')
axes[0].set_ylabel('Inertia (Within-Cluster Sum of Squares)')
axes[0].set_title('Elbow Method: Finding Optimal K')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Plot 2: Silhouette Scores
axes[1].plot(K_range, silhouette_scores, 'g-o', markersize=8)
axes[1].axvline(x=K_range[np.argmax(silhouette_scores)], color='red', linestyle='--')
axes[1].set_xlabel('Number of Clusters (K)')
axes[1].set_ylabel('Silhouette Score')
axes[1].set_title('Silhouette Analysis')
axes[1].grid(True, alpha=0.3)

# Plot 3: Final Clustering Result
colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A', '#98D8C8']
for i in range(k_optimal):
    cluster_mask = labels == i
    axes[2].scatter(X[cluster_mask, 0], X[cluster_mask, 1],
                    c=colors[i], label=f'Cluster {i}: {segment_names[i]}',
                    alpha=0.6, edgecolors='k', s=50)
axes[2].scatter(centroids[:, 0], centroids[:, 1],
                c='black', marker='X', s=200, linewidths=2, label='Centroids')
axes[2].set_xlabel('Annual Income (K$)')
axes[2].set_ylabel('Spending Score (1-100)')
axes[2].set_title(f'Customer Segments (K={k_optimal})')
axes[2].legend(fontsize=8)

plt.tight_layout()
plt.savefig('ml_algorithms_examples/plots/05_kmeans.png', dpi=150, bbox_inches='tight')
plt.show()

# ============================================================
# EXAMPLE 2: K-Means Step-by-Step Visualization
# Watch the algorithm converge!
# ============================================================

print("\n" + "=" * 60)
print("EXAMPLE 2: K-Means Step by Step")
print("Watching the Algorithm Converge")
print("=" * 60)

# Create simple 2D data with 3 clear clusters
X_simple, y_true = make_blobs(n_samples=150, centers=3, cluster_std=1.5, random_state=42)

# Manual K-Means implementation to show steps
np.random.seed(42)
K = 3
# Random initial centroids
initial_centroids = X_simple[np.random.choice(len(X_simple), K, replace=False)]

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
axes = axes.flatten()

centroids_history = [initial_centroids.copy()]
current_centroids = initial_centroids.copy()

for step in range(6):
    # Assign points to nearest centroid
    distances = np.array([np.linalg.norm(X_simple - c, axis=1) for c in current_centroids])
    assignments = np.argmin(distances, axis=0)

    # Plot current state
    ax = axes[step]
    colors_step = ['#FF6B6B', '#4ECDC4', '#45B7D1']
    for i in range(K):
        mask = assignments == i
        ax.scatter(X_simple[mask, 0], X_simple[mask, 1],
                   c=colors_step[i], alpha=0.5, s=30)
    ax.scatter(current_centroids[:, 0], current_centroids[:, 1],
               c='black', marker='X', s=200, linewidths=2, zorder=5)

    # Draw lines from centroids to assigned points (for step 0 only to avoid clutter)
    if step == 0:
        for i in range(K):
            mask = assignments == i
            for point in X_simple[mask][:5]:  # Only first 5 lines
                ax.plot([current_centroids[i, 0], point[0]],
                       [current_centroids[i, 1], point[1]],
                       'k-', alpha=0.1)

    ax.set_title(f'Step {step + 1}', fontsize=14)
    ax.grid(True, alpha=0.3)

    # Update centroids
    new_centroids = np.array([X_simple[assignments == i].mean(axis=0) for i in range(K)])

    # Check convergence
    if np.allclose(current_centroids, new_centroids, atol=1e-4):
        print(f"  Converged at step {step + 1}!")
        # Fill remaining plots
        for remaining in range(step + 1, 6):
            axes[remaining].scatter(X_simple[:, 0], X_simple[:, 1],
                                    c=[colors_step[a] for a in assignments], alpha=0.5)
            axes[remaining].scatter(current_centroids[:, 0], current_centroids[:, 1],
                                    c='black', marker='X', s=200, linewidths=2)
            axes[remaining].set_title(f'Converged!', fontsize=14, color='green')
            axes[remaining].grid(True, alpha=0.3)
        break

    current_centroids = new_centroids.copy()
    print(f"  Step {step + 1}: Centroids moved, continuing...")

plt.suptitle('K-Means Algorithm: Step by Step Convergence', fontsize=16, y=1.02)
plt.tight_layout()
plt.savefig('ml_algorithms_examples/plots/05b_kmeans_steps.png', dpi=150, bbox_inches='tight')
plt.show()

print("\n--- KEY TAKEAWAYS ---")
print("1. K-Means is UNSUPERVISED - no labels needed!")
print("2. You must choose K (number of clusters) beforehand")
print("3. Use the Elbow Method or Silhouette Score to find optimal K")
print("4. The algorithm is sensitive to initial centroid placement")
print("5. Always scale your features before clustering")
print("6. K-Means assumes spherical clusters of similar size")
print("7. Great for customer segmentation, data exploration, and compression")
print("8. Not suitable for non-spherical or overlapping clusters")
