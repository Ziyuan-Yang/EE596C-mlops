import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
    
# create scaler and model

standard_scaler = StandardScaler()
model = LinearRegression()

# create pipeline
pipe = Pipeline([
    ('scaler', standard_scaler),
    ('regressor', model)
])



with mlflow.start_run() as run:

    # load boston dataset
    dataset = pd.read_excel("Boston_Housing.xlsx")

    # split into train and test
    y = dataset["MEDV"]
    X = dataset.drop(columns=["MEDV"])
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # train model pipeline
    pipe.fit(X_train, y_train)
    
    # test and record metrics
    y_pred = pipe.predict(X_test)
    mlflow.log_metrics({"mse": mean_squared_error(y_test, y_pred)})

    # register model
    mlflow.sklearn.log_model(
        sk_model=pipe,
        name="sklearn_model",
        input_example=X_train,
        registered_model_name="sk-learn-linear-regression",
    )
