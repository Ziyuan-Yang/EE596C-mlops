from fastapi import FastAPI
from pydantic import BaseModel
import pickle
import numpy as np
import os

# Define input data schema
class HouseData(BaseModel):
    crim: float
    zn: float  
    indus: float
    chas: float 
    nox: float
    rm: float
    age: float
    dis: float
    rad: float
    tax: float
    ptratio: float
    b: float
    lstat: float

# initialize fastapi app
app = FastAPI(
    title="House Price Predictor",
    description="Predict the House Price using 13 features",
    version="1.0.0",
)

# load model
model_path = os.path.join("models", "model.pkl")
with open(model_path, 'rb') as f:
    model = pickle.load(f)
w = model['w']
b = model['b']
scaler = model['scaler']

@app.post("/predict")
def predict_house_price(features: HouseData):

    # convert to numpy array
    x = np.array([features.crim, features.zn, features.indus, features.chas,
                  features.nox, features.rm, features.age, features.dis,
                  features.rad, features.tax, features.ptratio, features.b,
                  features.lstat])
    
    # must be 2D array
    x = x.reshape(1, -1)
    
    # transform data
    x_scaled = scaler.transform(x)

    # make prediction
    y_pred = float(np.dot(x_scaled, w) + b)

    return {"prediction": y_pred}
