# train_model.py
from sklearn.model_selection import train_test_split
import pandas as pd
import numpy as np
from models.utils import gradient_descent, compute_cost, compute_gradient, predict, compute_mse
import pickle
from sklearn.preprocessing import StandardScaler

# load boston dataset
dataset = pd.read_excel("Boston_Housing.xlsx")

# split into train and test
y = dataset["MEDV"]
X = dataset.drop(columns=["MEDV"])
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# change origingal data
standard_scaler = StandardScaler()
X_train_norm = standard_scaler.fit_transform(X_train)
X_test_norm = standard_scaler.transform(X_test)

# initialize parameters
iterations = 1000
lr = 1e-2
w_init, b_init = np.zeros(X.shape[1]), 0
lamda = 0.7

# Training
w_out, b_out, J_hist = gradient_descent(X=X_train_norm, 
                                        y=y_train, 
                                        w_in=w_init, 
                                        b_in=b_init, 
                                        cost_function=compute_cost, 
                                        gradient_function=compute_gradient, 
                                        alpha=lr, 
                                        num_iters=iterations, 
                                        lamda=0.7,)

# Test
y_test_pred = predict(X_test_norm, w_out, b_out)
mse = compute_mse(y_test_pred, y_test)
print('mse')
print(mse)

# save model into a pkl file
model_data = {
    "w": w_out,
    "b": b_out,
    "scaler": standard_scaler
}
with open("model.pkl", "wb") as f:
    pickle.dump(model_data, f)

