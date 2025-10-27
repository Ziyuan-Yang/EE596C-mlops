import copy
import math
import numpy as np

def gradient_descent(X, y, w_in, b_in, cost_function, gradient_function, alpha, num_iters, lamda=None):
    J_history = []
    w = copy.deepcopy(w_in)
    b = b_in

    for i in range(num_iters):
        dj_db, dj_dw = gradient_function(X, y, w, b, lamda)

        w = w - alpha * dj_dw
        b = b - alpha * dj_db

        cost = cost_function(X, y, w, b, lamda)
        J_history.append(cost)

        if i % math.ceil(num_iters/10) == 0:
            print(f"Iteration {i:4d}: Cost {J_history[-1]:8.2f}")

    return w, b, J_history

def compute_gradient(X, y, w, b, lamda=None):
    m, n = X.shape
    dj_dw = np.zeros((n,))
    dj_db = 0.

    err = (np.dot(X, w) + b) - y
    if lamda:
        dj_dw = np.dot(X.T, err) + lamda * w
    else:
        dj_dw = np.dot(X.T, err)    # dimension: (n,m)*(m,1)=(n,1)
    dj_db = np.sum(err)

    dj_dw = dj_dw / m
    dj_db = dj_db / m

    return dj_db, dj_dw

def compute_cost(X, y, w, b, lamda=None): 
    m = X.shape[0] 

    f_wb = np.dot(X, w) + b
    cost = np.sum(np.power(f_wb - y, 2))
    if lamda:
        ridge_cost = (lamda / (2 * m)) * np.sum(np.power(w, 2))
    total_cost = 1 / (2 * m) * cost

    return total_cost+ ridge_cost

def predict(X, w, b):
    p = np.dot(X, w) + b
    return p

def compute_mse(y1, y2):
    return np.mean(np.power((y1 - y2),2))
