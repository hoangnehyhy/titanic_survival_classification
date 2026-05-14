import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


path1 = "logistic_regression/data/train.csv"
train = pd.read_csv(path1)

#DEA (Xu ly data missing, phan loai)
def mean_age(cols):
    Age = cols['Age']
    Pclass = cols['Pclass']

    if pd.isnull(Age):
        return int(train[train['Pclass'] == Pclass]['Age'].mean())
    else:
        return Age


train['Age'] = train[['Age', 'Pclass']].apply(mean_age, axis=1)

train.drop('Cabin', axis=1, inplace=True)

train['Embarked'] = train['Embarked'].fillna(train['Embarked'].mode()[0])


def combine(df, col1, col2):
    df['Family'] = df[col1] + df[col2]
    df.drop([col1, col2], axis=1, inplace=True)
    return df

train = combine(train, 'SibSp', 'Parch')


def age_process(df, cut_points, labels):
    df['Age'] = df['Age'].fillna(-0.5)
    df['Age_categories'] = pd.cut(df['Age'], cut_points, labels=labels)
    return df

cutpoints = [-1, 0, 5, 12, 18, 35, 60, 100]
labels = ['Missing', 'Infant', 'Child', 'Teenager', 'Young Adult', 'Adult', 'Senior']
train = age_process(train, cutpoints, labels)



#Encoding data

def create_dummies(df,column_name):
    dummies = pd.get_dummies(df[column_name],prefix=column_name)
    df = pd.concat([df,dummies],axis=1)
    return df

for column in ["Pclass","Sex","Age_categories",'Embarked']:
    train = create_dummies(train,column)

#drop after encoding
train.drop(['Sex', 'Embarked', 'Pclass', 'Age_categories'], axis=1, inplace=True)


#Logistic Regression
lr = LogisticRegression()
columns = ['PassengerId', 'Age', 'Fare','Family',
       'Pclass_1', 'Pclass_2', 'Pclass_3', 'Sex_female', 'Sex_male',
       'Age_categories_Missing', 'Age_categories_Infant',
       'Age_categories_Child', 'Age_categories_Teenager',
       'Age_categories_Young Adult', 'Age_categories_Adult',
       'Age_categories_Senior']
lr.fit(train[columns], train['Survived'])




# path_test = 'data/test_clean.csv'
# real_test = pd.read_csv(path_test)

# final_prediction = lr.predict(real_test[columns])

# submission = pd.DataFrame({
#     'PassengerId': real_test['PassengerId'],
#     'Survived': final_prediction
# })

# submission.to_csv('submission.csv', index=False)

train_sub = pd.DataFrame({
    'PassengerId': train['PassengerId'],
    'Survived': lr.predict(train[columns])
})

train_sub.to_csv('train_submission.csv', index=False)


















