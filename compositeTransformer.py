from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
import pandas as pd

# --- Definition ---
# Composite Transformer: combines multiple transformers applied to different columns.
# It helps preprocess numerical and categorical data together in one step.
# --- Types ---
# 1. ColumnTransformer – apply different transformers to column subsets.
# 2. FeatureUnion – combine outputs of multiple transformers side by side.

# Sample Data
data = pd.DataFrame({
    'age': [25, 30, 35, 40],
    'salary': [50000, 60000, 80000, 90000],
    'city': ['Delhi', 'Mumbai', 'Delhi', 'Bangalore']
})

# Composite transformer example using ColumnTransformer
ct = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), ['age', 'salary']),     # for numeric columns
        ('cat', OneHotEncoder(), ['city'])                # for categorical column
    ]
)

# Apply transformation
transformed = ct.fit_transform(data)
print(transformed.toarray() if hasattr(transformed, 'toarray') else transformed)
