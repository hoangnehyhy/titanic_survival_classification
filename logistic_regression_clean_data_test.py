import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

path = 'logistic_regression/data/test.csv'

test = pd.read_csv(path)

# test.head()

# test.info()

# test.describe()

print(test.isnull().sum())

#DEA (Xu ly data missing, phan loai)
def mean_age(cols):
    Age = cols['Age']
    Pclass = cols['Pclass']

    if pd.isnull(Age):
        return int(test[test['Pclass'] == Pclass]['Age'].mean())
    else:
        return Age


test['Age'] = test[['Age', 'Pclass']].apply(mean_age, axis=1)

test.drop('Cabin', axis=1, inplace=True)

test['Embarked'] = test['Embarked'].fillna(test['Embarked'].mode()[0])

def combine(df, col1, col2):
    df['Family'] = df[col1] + df[col2]
    df.drop([col1, col2], axis=1, inplace=True)
    return df

test = combine(test, 'SibSp', 'Parch')

def age_process(df, cut_points, labels):
    df['Age'] = df['Age'].fillna(-0.5)
    df['Age_categories'] = pd.cut(df['Age'], cut_points, labels=labels)
    return df

cutpoints = [-1, 0, 5, 12, 18, 35, 60, 100]
labels = ['Missing', 'Infant', 'Child', 'Teenager', 'Young Adult', 'Adult', 'Senior']
test = age_process(test, cutpoints, labels)

test['Fare'] = test['Fare'].fillna(test['Fare'].mean())
#Encoding data

def create_dummies(df,column_name):
    dummies = pd.get_dummies(df[column_name],prefix=column_name)
    df = pd.concat([df,dummies],axis=1)
    return df

for column in ["Pclass","Sex","Age_categories",'Embarked']:
    test = create_dummies(test,column)

#drop after encoding
test.drop(['Pclass', 'Sex', 'Age_categories', 'Embarked'], axis=1, inplace=True)

test.to_csv('data/test_clean.csv', index=False)