import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer

# Load data
data = pd.read_csv('./cars.csv')

# Split data
X_train, X_test, Y_train, Y_test = train_test_split(
    data.iloc[:, 0:4],
    data.iloc[:, -1],
    test_size=0.2,
    random_state=1
)

# One-hot encoding for 'fuel' column (drop first to avoid dummy trap)
ct = ColumnTransformer(
    [('encoder', OneHotEncoder(drop='first', sparse_output=False), ['fuel'])],
    remainder='passthrough'
)

# Transform and convert to DataFrame
transformed_df = pd.DataFrame(
    ct.fit_transform(X_train),
    columns=ct.get_feature_names_out()
)

print(transformed_df.head())
