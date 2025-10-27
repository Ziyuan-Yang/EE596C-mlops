import numpy as np
import pandas as pd
import mlflow.sklearn
from typing import Annotated
from datetime import datetime
from fastapi import FastAPI, Query
from pydantic import BaseModel, Field

# Define input data schema
class HouseData(BaseModel):
    CRIM: float = Field(..., ge=0, description="per capita crime rate by town")
    ZN: float = Field(..., ge=0, le=100, description="proportion of residential land zoned for lots over 25,000 sq.ft")
    INDUS: float = Field(..., ge=0, le=100, description="proportion of non-retial business acres per town")
    CHAS: int = Field(..., ge=0, le=1, description="charles river dummy variable (=1 if tract bounds rive, 0 otherwise)")
    NOX: float = Field(..., ge=0, description="nitric oxides concentration (parts per 10 million)")
    RM: float = Field(..., ge=0, description="average number of rooms per dwelling")
    AGE: float = Field(..., ge=0, le=100, description="proportion of owner-occupied units built prior to 1940")
    DIS: float = Field(..., ge=0, description="weighted distances to five Boston employment centres")
    RAD: int = Field(..., ge=0, description="index of accessibility to radial highwaysn")
    TAX: int = Field(..., ge=0, description="full-value property-tax rate per $10,000")
    PTRATIO: float = Field(..., ge=0, le=100, description="pupil-teacher ratio by town")
    B: float = Field(..., ge=0, description="1000(bk-0.63)^2 where bk is proportion of blacks by town")
    LSTAT: float = Field(..., ge=0, le=100, description="percentage lower status of population")

# initialize fastapi app
APP_VERSION = "0.1.0"
app = FastAPI(
    title="House Price Predictor",
    description="Predict the House Price using 13 features",
    version=APP_VERSION,
)

@app.post("/predict")
def predict_house_price(features: Annotated[HouseData, ...], model_version: Annotated[str, Query()] = "latest"):
    
    # load model
    model_name = "sk-learn-linear-regression"
    model_uri = f"models:/{model_name}/{model_version}"
    model = mlflow.sklearn.load_model(model_uri)
    # convert to numpy array
    x = np.array([features.CRIM, features.ZN, features.INDUS, features.CHAS,
                     features.NOX, features.RM, features.AGE, features.DIS,
                     features.RAD, features.TAX, features.PTRATIO, features.B, features.LSTAT
                     ]).reshape(1, -1)
    print(x)
    # make prediction
    y_pred = model.predict(x)

    return {"prediction": y_pred[0],
            "metadata": {
                "app_version": APP_VERSION,
                "model_version": model_version,
                "datetime_of_prediction": datetime.utcnow().isoformat(),
            }}
