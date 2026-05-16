# Lab 13: Support Vector Machine (SVM) Using Simple Dataset

# Step 1: Import Libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix

# Step 2: Load Simple Dataset (Iris Dataset)
iris = load_iris()

# Create DataFrame
df = pd.DataFrame(iris.data, columns=iris.feature_names)

# Add target column
df['Target'] = iris.target

# Show dataset
print("Dataset Preview:")
print(df.head())

# Step 3: Split Input and Output
X = iris.data
y = iris.target

# Step 4: Split into Training and Testing Data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 5: Feature Scaling
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Step 6: Create SVM Model
model = SVC(kernel='linear')

# Step 7: Train Model
model.fit(X_train, y_train)

# Step 8: Predict Output
y_pred = model.predict(X_test)

# Show predictions
print("\nPredicted Values:")
print(y_pred)

# Step 9: Check Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy:")
print(accuracy)

# Confusion Matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# ---------------------------------------------------
# Visualization (using first two features only)
# ---------------------------------------------------

plt.figure(figsize=(8,6))

# Scatter plot
plt.scatter(
    X[:,0],
    X[:,1],
    c=y,
    cmap='viridis'
)

plt.xlabel(iris.feature_names[0])
plt.ylabel(iris.feature_names[1])

plt.title("SVM Classification on Iris Dataset")

plt.grid(True)

plt.show()