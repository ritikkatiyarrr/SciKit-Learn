from sklearn.datasets import load_iris
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import fetch_openml

#Important

df=fetch_openml('titanic',version=1,as_frame=True)['data']
print(df.info())

# to see null values use isnull()
print(df.isnull())

# calculate null values in each column
print(df.isnull().sum())

nullValusPerCol=(df.isnull().sum()/len(df))*100
print(nullValusPerCol)

sns.set()
nullValusPerCol.plot(kind='bar',title='missing values percentage',ylabel='percent')


# We use kind when the Seaborn function can create different types of plots under one API. Mainly in:

# sns.catplot() → kind="bar", "box", "violin", "strip", "swarm", "point", "count"

# sns.relplot() → kind="scatter", "line"

# sns.displot() → kind="hist", "kde", "ecdf"

# So, kind is used when one function supports multiple plot styles.
df.drop(['body'],axis=1,inplace=True)

print(df.info())


plt.show()
