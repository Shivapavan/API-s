"""
=============================================================================
LINEAR REGRESSION - Machine Learning Algorithm #1
=============================================================================

WHAT IS LINEAR REGRESSION?
--------------------------
Linear Regression is a supervised learning algorithm that models the
relationship between a dependent variable (y) and one or more independent
variables (x) by fitting a linear equation to the observed data.

The equation: y = mx + b  (simple) or y = b0 + b1*x1 + b2*x2 + ... (multiple)

WHERE TO USE IT:
- Predicting house prices based on features (size, rooms, location)
- Forecasting sales revenue
- Estimating salary based on years of experience
- Any problem where the output is a continuous number

KEY CONCEPTS:
- Cost Function: Mean Squared Error (MSE) - measures how wrong our predictions are
- Gradient Descent: Optimization algorithm to minimize the cost function
- R-squared (R2): Measures how well the model fits the data (0 to 1, higher is better)
=============================================================================
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# ============================================================
# EXAMPLE 1: Simple Linear Regression
# Predicting salary based on years of experience
# ============================================================

print("=" * 60)
print("EXAMPLE 1: Simple Linear Regression")
print("Predicting Salary from Years of Experience")
print("=" * 60)

# Step 1: Create sample data
# Years of experience
X_experience = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
                          11, 12, 13, 14, 15, 16, 17, 18, 19, 20]).reshape(-1, 1)

# Salary in thousands (with some noise to simulate real data)
np.random.seed(42)
y_salary = 30 + 5 * X_experience.flatten() + np.random.normal(0, 3, 20)

print(f"\nDataset: {len(X_experience)} employees")
print(f"Features: Years of Experience")
print(f"Target: Salary (in thousands)")

# Step 2: Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X_experience, y_salary, test_size=0.2, random_state=42
)
print(f"\nTraining samples: {len(X_train)}")
print(f"Testing samples: {len(X_test)}")

# Step 3: Create and train the model
model = LinearRegression()
model.fit(X_train, y_train)

# Step 4: Model parameters
print(f"\n--- Model Parameters ---")
print(f"Slope (coefficient): {model.coef_[0]:.2f}")
print(f"Intercept: {model.intercept_:.2f}")
print(f"Equation: Salary = {model.intercept_:.2f} + {model.coef_[0]:.2f} * Experience")

# Step 5: Make predictions
y_pred = model.predict(X_test)

# Step 6: Evaluate the model
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"\n--- Model Evaluation ---")
print(f"Mean Squared Error (MSE): {mse:.2f}")
print(f"Root Mean Squared Error (RMSE): {np.sqrt(mse):.2f}")
print(f"R-squared Score: {r2:.4f}")
print(f"Interpretation: The model explains {r2*100:.1f}% of the variance in salary")

# Step 7: Make a prediction for a new employee
new_experience = np.array([[25]])
predicted_salary = model.predict(new_experience)
print(f"\nPrediction: An employee with 25 years of experience")
print(f"            Expected salary: ${predicted_salary[0]:.2f}K")

# Step 8: Visualize the results
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Plot 1: Training data + regression line
axes[0].scatter(X_train, y_train, color='blue', alpha=0.7, label='Training Data')
axes[0].scatter(X_test, y_test, color='green', alpha=0.7, label='Testing Data')
axes[0].plot(X_experience, model.predict(X_experience), color='red', linewidth=2, label='Regression Line')
axes[0].set_xlabel('Years of Experience')
axes[0].set_ylabel('Salary (Thousands $)')
axes[0].set_title('Simple Linear Regression: Salary vs Experience')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Plot 2: Actual vs Predicted
axes[1].scatter(y_test, y_pred, color='purple', alpha=0.7)
axes[1].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()],
             'r--', linewidth=2, label='Perfect Prediction Line')
axes[1].set_xlabel('Actual Salary')
axes[1].set_ylabel('Predicted Salary')
axes[1].set_title(f'Actual vs Predicted (R2 = {r2:.4f})')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('ml_algorithms_examples/plots/01_linear_regression.png', dpi=150, bbox_inches='tight')
plt.show()

# ============================================================
# EXAMPLE 2: Multiple Linear Regression
# Predicting house prices from multiple features
# ============================================================

print("\n" + "=" * 60)
print("EXAMPLE 2: Multiple Linear Regression")
print("Predicting House Prices from Multiple Features")
print("=" * 60)

# Create synthetic house data
np.random.seed(42)
n_houses = 200

# Features
size_sqft = np.random.uniform(800, 4000, n_houses)        # Square footage
bedrooms = np.random.randint(1, 6, n_houses)                # Number of bedrooms
age_years = np.random.uniform(0, 50, n_houses)              # Age of house
distance_city = np.random.uniform(1, 30, n_houses)           # Distance to city center

# Price formula (with noise): price depends on all features
price = (150 * size_sqft
         + 20000 * bedrooms
         - 1000 * age_years
         - 5000 * distance_city
         + np.random.normal(0, 30000, n_houses))

# Combine features into a matrix
X_house = np.column_stack([size_sqft, bedrooms, age_years, distance_city])
feature_names = ['Size (sqft)', 'Bedrooms', 'Age (years)', 'Distance to City (miles)']

print(f"\nDataset: {n_houses} houses")
print(f"Features: {', '.join(feature_names)}")
print(f"Target: House Price ($)")

# Split data
X_train_h, X_test_h, y_train_h, y_test_h = train_test_split(
    X_house, price, test_size=0.2, random_state=42
)

# Train model
model_multi = LinearRegression()
model_multi.fit(X_train_h, y_train_h)

# Display coefficients
print(f"\n--- Model Coefficients ---")
for name, coef in zip(feature_names, model_multi.coef_):
    print(f"  {name}: ${coef:,.2f}")
print(f"  Intercept: ${model_multi.intercept_:,.2f}")

# Evaluate
y_pred_h = model_multi.predict(X_test_h)
mse_h = mean_squared_error(y_test_h, y_pred_h)
r2_h = r2_score(y_test_h, y_pred_h)

print(f"\n--- Model Evaluation ---")
print(f"RMSE: ${np.sqrt(mse_h):,.2f}")
print(f"R-squared: {r2_h:.4f}")

# Predict for a specific house
new_house = np.array([[2000, 3, 10, 5]])  # 2000 sqft, 3 bed, 10 years old, 5 miles from city
predicted_price = model_multi.predict(new_house)
print(f"\nPrediction for a 2000 sqft, 3-bed, 10-year-old house, 5 miles from city:")
print(f"  Estimated Price: ${predicted_price[0]:,.2f}")

print("\n--- KEY TAKEAWAYS ---")
print("1. Linear Regression assumes a LINEAR relationship between features and target")
print("2. It minimizes the sum of squared differences between actual and predicted values")
print("3. R-squared tells you how well the model fits (1.0 = perfect)")
print("4. Multiple Linear Regression handles many features simultaneously")
print("5. It's fast, interpretable, but may underfit complex non-linear patterns")
