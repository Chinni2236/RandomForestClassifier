import numpy as np 
import pandas as pd 
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, classification_report

data = {
    'income' : [5, 4, 6, 7, 3, 2, 7, 5, 8, 6],
    'credit_score' : [720, 710, 650, 640, 780, 600, 701, 720, 650, 670],
    'loan_amount' : [10, 8, 7, 5, 7, 6, 5, 11, 7, 6],
    'emp_status' : ['self_emp','salaried','unemployed', 'self_emp','unemployed', 'salaried', 'unemployed', 'self_emp', 'salaried', 'unemployed'],
    'loan_status' : ['yes','no', 'yes','no', 'yes','no', 'yes','no', 'yes', 'no']
}

df = pd.DataFrame(data)
#print(df.head())

le = LabelEncoder()
df['emp_status'] = le.fit_transform(df['emp_status'])
df['loan_status'] = le.fit_transform(df['loan_status'])

print(df.head())

x = df[['income', 'credit_score', 'loan_amount', 'emp_status']]
y = df['loan_status']

#print(f"Inputs:\n{x}\nOuput:{y}")

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size = 0.2)

print(x_train.shape, x_test.shape,  y_train.shape, y_test.shape)

model = RandomForestClassifier(n_estimators=100, criterion='gini')
model.fit(x_train, y_train)
y_pred = model.predict(x_test)

print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred))


