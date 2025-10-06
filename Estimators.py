# objects that can learn from model is an estimator
# it also has the FIT method.
# You can create your custom estimators.


"""estimators has two types
1-Predictor-----> .predict methid is there
2-Transformer----> .transform or fit_transform methid is there
""" 
"""
Predictors has two types
1-regression predictor
2-Classification predictor
"""

"""custom estimators are user defined classes that implement the estimator interface"""


from sklearn.base import BaseEstimator, TransformerMixin

class CustomAdder(BaseEstimator, TransformerMixin):
    def __init__(self, add_value=0):
        self.add_value = add_value

    def fit(self, X, y=None):
        return self  # nothing to learn

    def transform(self, X):
        return X + self.add_value

# Example use
import numpy as np
from sklearn.pipeline import Pipeline

X = np.array([[1, 2], [3, 4], [5, 6]])

pipe = Pipeline([
    ('add', CustomAdder(add_value=10))
])

print(pipe.fit_transform(X))
