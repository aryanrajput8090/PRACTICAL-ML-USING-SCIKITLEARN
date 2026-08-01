import pandas as pd
from sklearn.ensemble import RandomForestClassifier

data = pd.read_excel("iris-train.xlsx")
print(data.head())
x = data.iloc[: , :-1]
y = data.iloc[: , -1]

model = RandomForestClassifier()
model.fit(x.values , y.values)

predictions = model.predict([[5.4,	3	,4.5,	1.5]])
print(predictions)

#step 2

dataset = pd.read_excel("iris-test.xlsx")

#step 3 : gets only the input features

x_test = dataset.iloc[: , : -1]

#step 4 : predict 
predictions = model.predict(x_test.values)

y_test = dataset.iloc[: , -1]

print("Acuracy of the model is : " , model.score(x_test.values , y_test.values)*100, "%")

