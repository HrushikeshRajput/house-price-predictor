# Import necessary libraries
import pandas as pd  # For handling data tables
import numpy as np  # For math operations
from sklearn.datasets import fetch_california_housing  # To load the dataset
from sklearn.model_selection import train_test_split  # To split data into train/test
from sklearn.ensemble import RandomForestRegressor  # The advanced model (ensemble of trees)
from sklearn.metrics import mean_absolute_error, r2_score  # To measure how good the model is
from sklearn.preprocessing import StandardScaler  # To scale features for better learning
import matplotlib.pyplot as plt  # For visualizations
import seaborn as sns  # For nicer plots
import joblib  # To save the model
import time  # For pausing display
import warnings  # For suppressing warnings
warnings.filterwarnings("ignore", category=FutureWarning)

# Step 1: Load the dataset
# California Housing dataset: Features like MedInc (median income), HouseAge, etc. Target: Median house value (in $100,000s)
housing = fetch_california_housing()
data = pd.DataFrame(housing.data, columns=housing.feature_names)  # Convert to DataFrame
data['Price'] = housing.target  # Add the target column (price)

# Explore the data
print("Dataset Shape:", data.shape)  # Shows rows and columns
print(data.describe())  # Statistics like mean, min, max
print(data.head())  # First few rows

# Visualize correlations (how features relate to price)
plt.figure(figsize=(10, 8))
sns.heatmap(data.corr(), annot=True, cmap='coolwarm')  # Heatmap of correlations
plt.title('Feature Correlations')
plt.savefig('correlations.png')  # Save as image
plt.show(block=False)  # Non-blocking
plt.pause(2)  # Pause for 2 seconds to display (increased for reliability)
plt.close()

# Visualize price distribution
plt.figure(figsize=(8, 6))
data['Price'] = data['Price'].replace([np.inf, -np.inf], np.nan)  # Handle inf values
sns.histplot(data['Price'].dropna(), kde=True)  # Drop NaN for plotting
plt.title('House Price Distribution')
plt.savefig('price_distribution.png')
plt.show(block=False)  # Non-blocking
plt.pause(2)  # Pause for 2 seconds to display
plt.close()

# Step 2: Preprocess the data
# No missing values in this dataset, but in real projects, check with data.isnull().sum()

# Scale features (make them standard, mean=0, std=1) for better model performance
scaler = StandardScaler()
X = data.drop('Price', axis=1)  # Features (all except price)
y = data['Price']  # Target (price)
X_scaled = scaler.fit_transform(X)  # Scale features

# Split data: 80% train, 20% test
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# Step 3: Train the model
# Random Forest: Unique because it uses multiple trees to vote on predictions, reduces errors
model = RandomForestRegressor(n_estimators=50, random_state=42)  # Reduced to 50 for deployment
model.fit(X_train, y_train)  # Train on training data

# Step 4: Evaluate the model
predictions = model.predict(X_test)  # Predict on test data
mae = mean_absolute_error(y_test, predictions)  # Average error in predictions
r2 = r2_score(y_test, predictions)  # How well it explains variance (closer to 1 is better)
print(f"Mean Absolute Error: {mae:.2f} (in $100,000s)")  # e.g., 0.33 means average error of $33,000
print(f"R² Score: {r2:.2f}")

# Visualize predictions vs actual
plt.figure(figsize=(8, 6))
plt.scatter(y_test, predictions, alpha=0.3)
plt.plot([0, 5], [0, 5], color='red')  # Ideal line
plt.title('Actual vs Predicted Prices')
plt.xlabel('Actual Price')
plt.ylabel('Predicted Price')
plt.savefig('predictions.png')
plt.show(block=False)  # Non-blocking
plt.pause(2)  # Pause for 2 seconds to display
plt.close()

# Feature importance (shows which features matter most, unique insight)
importances = pd.Series(model.feature_importances_, index=housing.feature_names)
importances.sort_values().plot(kind='barh')
plt.title('Feature Importances')
plt.savefig('feature_importances.png')
plt.show(block=False)  # Non-blocking
plt.pause(2)  # Pause for 2 seconds to display
plt.close()

# Step 5: Save the model and scaler for the app
joblib.dump(model, 'house_model.pkl')  # Save model
joblib.dump(scaler, 'scaler.pkl')  # Save scaler
print("Model and scaler saved!")