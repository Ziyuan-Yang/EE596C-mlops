import numpy as np
import mlflow
import pandas as pd

model_name = "sk-learn-linear-regression"
model_version = "latest"

model_uri = f"models:/{model_name}/{model_version}"
model = mlflow.sklearn.load_model(model_uri) 

columns = ["CRIM","ZN","INDUS","CHAS","NOX","RM","AGE","DIS","RAD","TAX","PTRATIO","B","LSTAT"]
X = [0.1, 0.1, 0.1, 0, 0.1, 0.1, 0.1, 0.1, 3, 100, 0.1, 0.1, 0.1]
# X_test_df = pd.DataFrame([X], columns=columns)
X = np.array(X).reshape(1,-1)
y_pred = model.predict(X)
print(y_pred)