# Machine Learning Algorithms - Complete Learning Guide

A hands-on guide to understanding the most important ML algorithms with practical Python examples.

## Prerequisites

```bash
pip install numpy pandas matplotlib scikit-learn
```

## Algorithms Covered

### 1. Linear Regression (`01_linear_regression.py`)
**Type:** Supervised Learning - Regression

**What it does:** Predicts a continuous number by fitting a straight line through data.

**Real-world examples:**
- Predicting house prices from square footage
- Forecasting sales revenue
- Estimating salary from years of experience

**Key formula:** `y = mx + b`

**When to use:** Your target variable is a number and you suspect a linear relationship.

---

### 2. Logistic Regression (`02_logistic_regression.py`)
**Type:** Supervised Learning - Classification

**What it does:** Predicts the probability of belonging to a class (despite the "regression" name, it's for classification!).

**Real-world examples:**
- Email: spam or not spam?
- Patient: disease or healthy?
- Transaction: fraud or legitimate?

**Key concept:** Uses the Sigmoid function to output probabilities between 0 and 1.

**When to use:** Binary classification problems with (mostly) linearly separable classes.

---

### 3. Decision Tree & Random Forest (`03_decision_tree_random_forest.py`)
**Type:** Supervised Learning - Classification & Regression

**What it does:**
- **Decision Tree:** Creates a flowchart of yes/no questions to make predictions
- **Random Forest:** Combines many decision trees for better accuracy

**Real-world examples:**
- Medical diagnosis (symptom-based flowchart)
- Customer churn prediction
- Credit approval decisions

**Key concept:** Feature importance - tells you which features matter most!

**When to use:**
- Decision Tree: When you need an interpretable model
- Random Forest: When you want high accuracy with minimal tuning

---

### 4. K-Nearest Neighbors (`04_knn.py`)
**Type:** Supervised Learning - Classification & Regression

**What it does:** Classifies a data point based on what its closest neighbors are.

**Real-world examples:**
- Recommendation systems ("users like you also liked...")
- Handwriting recognition
- Gene expression classification

**Key concept:** "You are the average of your K closest friends"

**When to use:** Small-to-medium datasets where similar inputs should have similar outputs.

---

### 5. K-Means Clustering (`05_kmeans_clustering.py`)
**Type:** Unsupervised Learning - Clustering

**What it does:** Groups data into K clusters without any labels. Discovers hidden patterns!

**Real-world examples:**
- Customer segmentation (group by behavior)
- Image compression (reduce colors)
- Document topic grouping

**Key concept:** No labels needed! The algorithm finds groups on its own.

**When to use:** You want to discover natural groupings in your data.

---

### 6. Support Vector Machine (`06_svm.py`)
**Type:** Supervised Learning - Classification & Regression

**What it does:** Finds the boundary with the maximum margin between classes. Uses the "Kernel Trick" for non-linear data.

**Real-world examples:**
- Text classification
- Image recognition
- Bioinformatics

**Key concept:** Maximize the gap between classes. Support vectors are the critical boundary points.

**When to use:** Small-to-medium datasets with clear class separation.

---

### 7. Neural Networks (`07_neural_network.py`)
**Type:** Supervised Learning - Classification & Regression

**What it does:** Layers of interconnected neurons that can learn incredibly complex patterns.

**Real-world examples:**
- Image recognition (faces, objects)
- Natural language processing
- Self-driving cars
- Game playing AI

**Key concept:** Universal approximators - can learn ANY function given enough data and neurons.

**When to use:** Large datasets with complex, non-linear patterns. When accuracy matters more than interpretability.

---

### 8. Algorithm Comparison (`08_algorithm_comparison.py`)
Compares all algorithms side-by-side on the same datasets, showing decision boundaries and accuracy.

## Quick Decision Guide

```
Is your target variable a NUMBER?
  YES -> Start with Linear Regression
  NO  -> Is it a CATEGORY?
           YES -> Start with Logistic Regression
           NO  -> Do you have LABELS?
                    YES -> Try Random Forest
                    NO  -> Use K-Means Clustering
```

## Algorithm Complexity Ladder

Start simple, add complexity only when needed:

```
Simple & Fast          -->          Complex & Powerful
Linear/Logistic Reg. -> KNN -> Decision Tree -> Random Forest -> SVM -> Neural Network
```

## Running the Examples

Run each file individually:
```bash
cd ml_algorithms_examples
python 01_linear_regression.py
python 02_logistic_regression.py
python 03_decision_tree_random_forest.py
python 04_knn.py
python 05_kmeans_clustering.py
python 06_svm.py
python 07_neural_network.py
python 08_algorithm_comparison.py
```

Each script will:
1. Print explanations and results to the console
2. Save visualizations to the `plots/` directory

## Learning Path

1. **Start with Linear Regression** - understand the basics of fitting data
2. **Move to Logistic Regression** - learn classification fundamentals
3. **Learn Decision Trees** - understand feature-based splitting
4. **Explore Random Forest** - see the power of ensemble methods
5. **Try KNN** - understand distance-based learning
6. **Discover K-Means** - enter the world of unsupervised learning
7. **Study SVM** - master margin-based classification
8. **Tackle Neural Networks** - understand deep learning foundations
9. **Compare Everything** - run the comparison script to see trade-offs
