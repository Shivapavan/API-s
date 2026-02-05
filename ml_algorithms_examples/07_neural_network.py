"""
=============================================================================
NEURAL NETWORKS - Machine Learning Algorithm #8
=============================================================================

WHAT IS A NEURAL NETWORK?
--------------------------
A Neural Network is inspired by the human brain. It consists of layers of
interconnected "neurons" that learn complex patterns in data.

Structure:
  Input Layer -> Hidden Layers -> Output Layer

  Each neuron: output = activation(weights * inputs + bias)

Analogy: Think of it as a factory assembly line:
  - Input layer: Raw materials arrive
  - Hidden layers: Workers transform materials step by step
  - Output layer: Finished product comes out
  Each worker (neuron) specializes in detecting one pattern.

WHERE TO USE IT:
- Image recognition (faces, objects, medical scans)
- Natural language processing (translation, chatbots)
- Speech recognition
- Game playing (AlphaGo)
- Any complex, non-linear problem with lots of data

KEY CONCEPTS:
- Neurons: Basic computing units with weights and biases
- Activation Functions: ReLU, Sigmoid, Tanh - add non-linearity
- Forward Propagation: Data flows through the network
- Backpropagation: Network learns by adjusting weights based on errors
- Epochs: Number of times the network sees the entire dataset
- Learning Rate: How big the weight adjustments are
=============================================================================
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, mean_squared_error
from sklearn.datasets import load_digits, make_moons

# ============================================================
# EXAMPLE 1: Building Intuition - A Simple Neural Network
# XOR Problem (classic problem that linear models can't solve!)
# ============================================================

print("=" * 60)
print("EXAMPLE 1: The XOR Problem")
print("Why We Need Neural Networks")
print("=" * 60)

print("""
The XOR (exclusive or) truth table:
  Input A | Input B | Output
  --------|---------|-------
    0     |   0     |   0
    0     |   1     |   1
    1     |   0     |   1
    1     |   1     |   0

A straight line CANNOT separate these classes!
A neural network with a hidden layer CAN solve this.
""")

# XOR data
X_xor = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y_xor = np.array([0, 1, 1, 0])

# Train neural network on XOR
nn_xor = MLPClassifier(hidden_layer_sizes=(4,), max_iter=1000, random_state=42)
nn_xor.fit(X_xor, y_xor)

predictions = nn_xor.predict(X_xor)
print("Neural Network Predictions:")
for inputs, pred, actual in zip(X_xor, predictions, y_xor):
    status = "correct" if pred == actual else "WRONG"
    print(f"  Input: {inputs} -> Predicted: {pred} (Actual: {actual}) [{status}]")

# ============================================================
# EXAMPLE 2: Neural Network Classification
# Handwritten Digit Recognition
# ============================================================

print("\n" + "=" * 60)
print("EXAMPLE 2: Handwritten Digit Recognition")
print("Teaching a Neural Network to Read Numbers")
print("=" * 60)

# Load digits dataset
digits = load_digits()
X_digits = digits.data
y_digits = digits.target

print(f"\nDataset: {len(X_digits)} handwritten digit images")
print(f"Image size: 8x8 pixels = 64 input features")
print(f"Classes: 10 (digits 0-9)")

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X_digits, y_digits, test_size=0.2, random_state=42
)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train networks with different architectures
architectures = {
    'Small (1 layer, 32 neurons)': (32,),
    'Medium (2 layers, 64-32)': (64, 32),
    'Large (3 layers, 128-64-32)': (128, 64, 32),
}

print(f"\n--- Comparing Architectures ---")
best_model = None
best_acc = 0

for name, layers in architectures.items():
    nn = MLPClassifier(
        hidden_layer_sizes=layers,
        max_iter=500,
        random_state=42,
        activation='relu',
        solver='adam',
        learning_rate_init=0.001
    )
    nn.fit(X_train_scaled, y_train)
    acc = nn.score(X_test_scaled, y_test)
    print(f"  {name}: Accuracy = {acc:.2%}")

    if acc > best_acc:
        best_acc = acc
        best_model = nn

print(f"\n  Best model accuracy: {best_acc:.2%}")

# Detailed evaluation of best model
y_pred = best_model.predict(X_test_scaled)
print(f"\nClassification Report:")
print(classification_report(y_test, y_pred))

# Training progress
print(f"\n--- Training Progress ---")
print(f"  Final Loss: {best_model.loss_:.4f}")
print(f"  Iterations: {best_model.n_iter_}")
print(f"  Number of layers: {best_model.n_layers_}")

# Visualize
fig, axes = plt.subplots(2, 4, figsize=(16, 8))

# Row 1: Show some digit predictions
for i in range(4):
    ax = axes[0, i]
    ax.imshow(X_test[i].reshape(8, 8), cmap='gray')
    color = 'green' if y_pred[i] == y_test[i] else 'red'
    ax.set_title(f'Pred: {y_pred[i]} (True: {y_test[i]})', color=color, fontsize=12)
    ax.axis('off')

# Plot: Learning curve (loss over iterations)
ax_loss = axes[1, 0]
ax_loss.plot(best_model.loss_curve_, 'b-', linewidth=1)
ax_loss.set_xlabel('Iteration')
ax_loss.set_ylabel('Loss')
ax_loss.set_title('Training Loss Curve')
ax_loss.grid(True, alpha=0.3)

# Plot: Confusion matrix
from sklearn.metrics import confusion_matrix
cm = confusion_matrix(y_test, y_pred)
ax_cm = axes[1, 1]
im = ax_cm.imshow(cm, cmap='Blues')
ax_cm.set_xlabel('Predicted')
ax_cm.set_ylabel('Actual')
ax_cm.set_title('Confusion Matrix')
plt.colorbar(im, ax=ax_cm, fraction=0.046)

# Plot: Architecture comparison
ax_arch = axes[1, 2]
arch_names = ['Small\n(32)', 'Medium\n(64-32)', 'Large\n(128-64-32)']
arch_accs = []
for name, layers in architectures.items():
    nn_temp = MLPClassifier(hidden_layer_sizes=layers, max_iter=500, random_state=42)
    nn_temp.fit(X_train_scaled, y_train)
    arch_accs.append(nn_temp.score(X_test_scaled, y_test))

ax_arch.bar(arch_names, arch_accs, color=['#FF6B6B', '#4ECDC4', '#45B7D1'])
ax_arch.set_ylabel('Accuracy')
ax_arch.set_title('Architecture Comparison')
ax_arch.set_ylim(0.9, 1.0)

# Plot: Network architecture diagram
ax_nn = axes[1, 3]
ax_nn.set_xlim(0, 10)
ax_nn.set_ylim(0, 10)

# Draw a simple network diagram
layer_positions = [2, 4, 6, 8]
layer_sizes = [4, 6, 4, 3]
layer_labels = ['Input\n(64)', 'Hidden 1\n(128)', 'Hidden 2\n(64)', 'Output\n(10)']

for l, (x, size, label) in enumerate(zip(layer_positions, layer_sizes, layer_labels)):
    y_positions = np.linspace(2, 8, size)
    for y_pos in y_positions:
        circle = plt.Circle((x, y_pos), 0.25, color='#4ECDC4', ec='black', linewidth=1.5)
        ax_nn.add_patch(circle)
    ax_nn.text(x, 0.8, label, ha='center', fontsize=8, fontweight='bold')

    # Draw connections to next layer
    if l < len(layer_positions) - 1:
        next_x = layer_positions[l + 1]
        next_y_positions = np.linspace(2, 8, layer_sizes[l + 1])
        for y1 in y_positions[::2]:  # Draw only some connections for clarity
            for y2 in next_y_positions[::2]:
                ax_nn.plot([x + 0.25, next_x - 0.25], [y1, y2], 'k-', alpha=0.1)

ax_nn.set_title('Network Architecture')
ax_nn.axis('off')

plt.suptitle('Neural Network: Handwritten Digit Recognition', fontsize=14, y=1.02)
plt.tight_layout()
plt.savefig('ml_algorithms_examples/plots/07_neural_network.png', dpi=150, bbox_inches='tight')
plt.show()

# ============================================================
# EXAMPLE 3: Neural Network for Non-linear Classification
# ============================================================

print("\n" + "=" * 60)
print("EXAMPLE 3: Non-linear Decision Boundaries")
print("Neural Networks vs Linear Models")
print("=" * 60)

# Create moon-shaped data
X_moons, y_moons = make_moons(n_samples=300, noise=0.2, random_state=42)
scaler_m = StandardScaler()
X_moons_scaled = scaler_m.fit_transform(X_moons)

X_train_m, X_test_m, y_train_m, y_test_m = train_test_split(
    X_moons_scaled, y_moons, test_size=0.25, random_state=42
)

# Compare different hidden layer sizes
print(f"\n--- Hidden Layer Size Comparison ---")
configs = {
    '(2,)': (2,),        # Very small - limited capacity
    '(10,)': (10,),      # Single layer
    '(10, 10)': (10, 10), # Two layers
    '(50, 25)': (50, 25), # Larger network
}

fig, axes = plt.subplots(1, 4, figsize=(20, 4))
h = 0.02
x_min, x_max = X_moons_scaled[:, 0].min() - 1, X_moons_scaled[:, 0].max() + 1
y_min, y_max = X_moons_scaled[:, 1].min() - 1, X_moons_scaled[:, 1].max() + 1
xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))

for idx, (name, layers) in enumerate(configs.items()):
    nn = MLPClassifier(hidden_layer_sizes=layers, max_iter=1000, random_state=42)
    nn.fit(X_train_m, y_train_m)
    acc = nn.score(X_test_m, y_test_m)
    print(f"  Hidden layers {name}: Accuracy = {acc:.2%}")

    Z = nn.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    axes[idx].contourf(xx, yy, Z, alpha=0.3, cmap='RdBu')
    axes[idx].scatter(X_moons_scaled[y_moons == 0, 0], X_moons_scaled[y_moons == 0, 1],
                      c='red', alpha=0.5, s=20)
    axes[idx].scatter(X_moons_scaled[y_moons == 1, 0], X_moons_scaled[y_moons == 1, 1],
                      c='blue', alpha=0.5, s=20)
    axes[idx].set_title(f'Layers: {name}\nAcc: {acc:.2%}', fontsize=11)
    axes[idx].grid(True, alpha=0.3)

plt.suptitle('Effect of Network Size on Decision Boundary', fontsize=14)
plt.tight_layout()
plt.savefig('ml_algorithms_examples/plots/07b_nn_boundaries.png', dpi=150, bbox_inches='tight')
plt.show()

# ============================================================
# EXAMPLE 4: Neural Network for Regression
# ============================================================

print("\n" + "=" * 60)
print("EXAMPLE 4: Neural Network Regression")
print("Learning a Complex Function")
print("=" * 60)

# Create non-linear data
np.random.seed(42)
X_reg = np.sort(np.random.uniform(-3, 3, 200)).reshape(-1, 1)
y_reg = np.sin(X_reg.flatten()) * X_reg.flatten()**2 + np.random.normal(0, 0.5, 200)

X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(
    X_reg, y_reg, test_size=0.2, random_state=42
)

scaler_r = StandardScaler()
X_train_r_scaled = scaler_r.fit_transform(X_train_r)
X_test_r_scaled = scaler_r.transform(X_test_r)

# Train regression neural network
nn_reg = MLPRegressor(
    hidden_layer_sizes=(64, 32),
    max_iter=1000,
    random_state=42,
    activation='relu'
)
nn_reg.fit(X_train_r_scaled, y_train_r)

y_pred_r = nn_reg.predict(X_test_r_scaled)
rmse = np.sqrt(mean_squared_error(y_test_r, y_pred_r))
print(f"\nRMSE: {rmse:.4f}")

# Plot regression result
X_plot = np.linspace(-3, 3, 500).reshape(-1, 1)
X_plot_scaled = scaler_r.transform(X_plot)
y_plot = nn_reg.predict(X_plot_scaled)

plt.figure(figsize=(10, 5))
plt.scatter(X_train_r, y_train_r, c='blue', alpha=0.4, label='Training Data', s=20)
plt.scatter(X_test_r, y_test_r, c='green', alpha=0.6, label='Test Data', s=30)
plt.plot(X_plot, y_plot, 'r-', linewidth=2, label=f'NN Prediction (RMSE={rmse:.3f})')
plt.xlabel('X')
plt.ylabel('y')
plt.title('Neural Network Regression: Learning a Complex Function')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('ml_algorithms_examples/plots/07c_nn_regression.png', dpi=150, bbox_inches='tight')
plt.show()

print("\n--- KEY TAKEAWAYS ---")
print("1. Neural Networks can learn ANY function (Universal Approximation Theorem)")
print("2. More layers/neurons = more capacity to learn complex patterns")
print("3. Too many neurons can OVERFIT - use regularization or dropout")
print("4. Activation functions (ReLU, Sigmoid) add non-linearity")
print("5. Backpropagation adjusts weights to minimize error")
print("6. Learning rate controls step size: too big = unstable, too small = slow")
print("7. ALWAYS scale your input features!")
print("8. Neural Networks need MORE DATA than simpler algorithms")
print("9. Deep Learning = Neural Networks with many hidden layers")
print("10. They're 'black boxes' - hard to interpret compared to Decision Trees")
