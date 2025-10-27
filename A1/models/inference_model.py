import os
import pickle
import numpy as np

# load model
model_path = os.path.join(os.path.dirname(__file__), "model.pkl")
with open(model_path, "rb") as f:
    model_data = pickle.load(f)

w = model_data['w']
b = model_data['b']
scaler = model_data['scaler']


# inference
def predict(X, w, b, scaler):
    X_scaled = scaler.transform(X)
    y_pred = float(np.dot(X_scaled, w) + b)
    return y_pred