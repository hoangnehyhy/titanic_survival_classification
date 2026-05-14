from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import pandas as pd

path1 = 'logistic_regression/data/gender_submission.csv'
path2 = 'logistic_regression/data/submission.csv'

x = pd.read_csv(path1)['Survived']
y = pd.read_csv(path2)['Survived']

print("Accuracy:", accuracy_score(x, y))
print("Confusion Matrix:")
print(confusion_matrix(x, y))
print("Classification Report:")
print(classification_report(x, y))