# Definitions:

"""
In scikit-learn, a transformer is a specific type of estimator that is used for transforming datasets. Transformers are designed to pre-process data, which can include tasks such as scaling, encoding categorical variables, handling missing values, and feature extraction. 

The main goal of a transformer is to modify or create new features from the original dataset in a way that makes the data more suitable for modeling by machine learning algorithms. Contains a fit and a transform(fit_transform) method. Examples Main disadvantage of Transformer 

1. Can be applied only to the entire dataset 
2. Can't cover every use case-------->soloution------->custom transformer


"""
# code
from sklearn.base import TransformerMixin, BaseEstimator
import numpy as np

class SquareTransformer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self  # nothing to learn
    
    def transform(self, X):
        return np.square(X)

# Example usage
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

pipe = Pipeline([
    ('scaler', StandardScaler()),
    ('squarer', SquareTransformer())
])

X = np.array([[1, 2], [3, 4], [5, 6]])
print(pipe.fit_transform(X))



