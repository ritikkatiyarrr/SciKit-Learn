from sklearn.datasets import load_iris
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsClassifier

# Load the Iris dataset
iris = load_iris()
X = iris.data[:, :2]  # Use first two features for easier 2D plotting
y = iris.target
feature_names = iris.feature_names[:2]

# ---------------- Linear Regression ----------------
lr_model = LinearRegression()
lr_model.fit(X, y)
lr_pred = lr_model.predict(X)

# ---------------- K-Nearest Neighbors ----------------
knn_model = KNeighborsClassifier(n_neighbors=5)
knn_model.fit(X, y)
knn_pred = knn_model.predict(X)

# Prepare DataFrame for plotting
df = pd.DataFrame(X, columns=feature_names)
df['Actual'] = y
df['LR_Pred'] = lr_pred
df['KNN_Pred'] = knn_pred

# ---------------- Plots ----------------
plt.figure(figsize=(15,5))

plt.subplot(1,3,1)
sns.scatterplot(x=df[feature_names[0]], y=df[feature_names[1]], hue=df['Actual'], palette='Set1')
plt.title("Actual Classes")

plt.subplot(1,3,2)
sns.scatterplot(x=df[feature_names[0]], y=df[feature_names[1]], hue=df['LR_Pred'], palette='Set1')
plt.title("Linear Regression Predictions")

plt.subplot(1,3,3)
sns.scatterplot(x=df[feature_names[0]], y=df[feature_names[1]], hue=df['KNN_Pred'], palette='Set1')
plt.title("KNN Predictions")


plt.show()
