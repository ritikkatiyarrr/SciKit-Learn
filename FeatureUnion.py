from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.decomposition import PCA
from sklearn.pipeline import FeatureUnion
import numpy as np

# --- Definition ---
# FeatureUnion: combines outputs of multiple transformers applied on the same input.
# It merges their results side by side into a single feature set.
# --- Type ---
# Only one main type: FeatureUnion (can combine any transformers in parallel).

# Sample Data
X = np.array([[1, 2], [3, 4], [5, 6]])

# Create FeatureUnion combining PCA and PolynomialFeatures
fu = FeatureUnion([
    ('pca', PCA(n_components=1)),          # dimensionality reduction
    ('poly', PolynomialFeatures(degree=2)) # create polynomial features
])

# Apply transformation
X_transformed = fu.fit_transform(X)
print(X_transformed)
