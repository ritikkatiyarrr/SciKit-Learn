from sklearn.datasets import load_iris
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import fetch_openml
from sklearn.impute import SimpleImputer
#Important

df=fetch_openml('titanic',version=1,as_frame=True)['data']
df.drop(['body'],axis=1,inplace=True)

#printingbefore imputation
print(df['age'].isnull().sum())

#Mqking Imputer
imputer=SimpleImputer(missing_values=np.nan,strategy='mean')

# putting values
df['age']=imputer.fit_transform(df[['age']])
print(df['age'].isnull().sum())

