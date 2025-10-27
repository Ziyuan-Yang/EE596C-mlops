# A0: Build a Linear Regression model

Repository for EEP 596 C Assignment 0: Build a Linear Regression model.

## File Structure

1. `a0.ipynb`: the whole model building pipeline.
2. `Boston_Housing`: model training dataset.

## Linear Regression Model

#### What is linear regression model

A linear regression model is a statistical model used to predict an output variable as a linear combination of multiple independent input variables. The model can be used to estimate future outcomes from historical data. 

#### Linear regression model equations

Suppose there are `N` input variables are `x_{i}` and predicted variable is `y'`. Each `x_{i}` represent a feature about `y` and has a scalar weight `w_{i}` indicating the importance of `x_{i}` to `y'`. 

The linear regression model build an equation: `y' = w_1 * x_1 + w_2 * x_2 + ... + w_N * x_N + b`. The equation can be simplified as `y' = W * X + b`, where `W` is a vector with dimension `(1, N)`, `X` is a vector with dimension `(N, 1)` and `b` is a scalar to adjust offset. 

## Dataset

#### What is a ML regression dataset

A ML regression dataset is a collection of data used to train and evaluate an linear regression model. The dataset contains `K` collections and one collection has a feature `x` and a ground truth target `y`. 

#### Split the dataset to train and test

During training, we hope the model can learn from limited-size dataset and generalize to whole data distribution. If we use the whole dataset to train the model, the model may memorize the data to overfit. When model encounters new, unseen data, its performance may decrease. 

To test the model, we split the original dataset into `train` and `test` splits. The `train` split is for train the model and `test` is for evaluate the model's performance. Typically, the `train` contains ~70-80% of the whole dataset.

## Model Learning

#### Learning objective

Given a dataset, the main purpose of the linear regression model is to learn parameters `W` and `b` to minimize distance between predicted output `y'` and ground truth `y`. The distance also can be called as cost `C`. 

To measure the cost `C`, there are many cost functions for regression: Sum of Squared Errors (SSE), Mean Squared Error (MSE) and Mean Absolute Error (MAE). *MSE* is the most popular one and its equation is: `C = 0.5 * mean(sum((y-y')^2))`.

#### Learning method

Given the learning objective, the model needs to find the optimal parameters. Gradient descent is a optimization algorithm to minimize `C` and learn good parameters. 

Each step, it updates parameters towards the opposite direction of gradient to `C` (also towards the minimum point of `C`). And a scalar learning rate: `lr` defines scale of each step. The process conducts multiple steps to reach desired parameters.

## Run

#### Import dataset and split 

Here we use the [Boston House Price dataset](https://faculty.tuck.dartmouth.edu/images/uploads/faculty/business-analytics/Boston_Housing.xlsx) to train the linear regression model. Once downloaded, we can use python package pandas to read dataset into a dataframe (something like table). The dataset has 506 collections, 13 input features and ground_truth `y`(`MEDV`). We extract input features `X` and ground_truth `y` from the dataset.

```
import pandas as pd 
data = pd.read_excel("Boston_Housing.xlsx")
y = data['MEDV']
X = data.drop(columns=['MEDV])
```

We also need to split dataset into `train` and `test` split. The python package sklearn provides a function `train_test_split` to split dataset. The test set contains 20% of the whole dataset.

```
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
```

#### Visualize dataset features

Here we want to visualize the dataset. Specifically, we want to visualize individual feature `x_{i}`'s distribution and its relation with `y`. From the figures, we checked that whether any transformation is needed for individual feature and identify the type of relationship between individual variable and target.
```
import numpy as np
import matplotlib.pyplot as plt

for col in X.columns:
    fig, ax = plt.subplots(1, 2, figsize=(6,2))
    ax[0].hist(X[col])
    ax[1].scatter(X[col], y)
    fig.suptitle(col)
    plt.show()
```

#### Define cost function
Here, we use MSE cost function to measure distance between predicted `y'` and ground_truth `y`. 
```
def compute_cost(X, y, w, b): 
    m = X.shape[0] 

    f_wb = np.dot(X, w) + b
    cost = np.sum(np.power(f_wb - y, 2))

    total_cost = 1 / (2 * m) * cost

    return total_cost
```
#### Define gradient and gradient descent
Here, from the cost, we can get gradient for parameter `W` and `b`. 

```
def compute_gradient(X, y, w, b):
    m, n = X.shape
    dj_dw = np.zeros((n,))
    dj_db = 0.

    err = (np.dot(X, w) + b) - y
    dj_dw = np.dot(X.T, err)
    dj_db = np.sum(err)

    dj_dw = dj_dw / m
    dj_db = dj_db / m

    return dj_db, dj_dw
```

To conduct gradient descent, we can warp `compute_cost` and `compute_gradient` together to perform graident descent for `num_iters` iterations. Each iteration, paramters are updated with `lr` * `gradient`. During training, we record the cost history. 

```
import copy
import math
def gradient_descent(X, y, w_in, b_in, cost_function, gradient_function, alpha, num_iters):
    J_history = []
    w = copy.deepcopy(w_in)
    b = b_in

    for i in range(num_iters):
        dj_db, dj_dw = gradient_function(X, y, w, b)

        w = w - alpha * dj_dw
        b = b - alpha * dj_db

        cost = cost_function(X, y, w, b)
        J_history.append(cost)

        if i % math.ceil(num_iters/10) == 0:
            print(f"Iteration {i:4d}: Cost {J_history[-1]:8.2f}")

    return w, b, J_history
```

#### Train and test model
The parameters `W` and `b` is initialized as zero vector and scalar. Once defined `iterations` and `lr`, we can train the model using function `gradien_descent` using the `train` split.

```
iterations = 1000
lr = 1.0e-6
w_init = np.zeros(X.shape[1])
b_init = 0
w_out, b_out, J_hist = gradient_descent(X_train, y_train, w_init, b_init, compute_cost, compute_gradient, lr, iterations)
```

After training, we can visualize the process of cost as the iteration using:
```
def plot_cost(data, cost_type):
    plt.figure(figsize=(4,2))
    plt.plot(data)
    plt.xlabel("Iteration Step")
    plt.ylabel(cost_type)
    plt.title("Cost vs. Iteration")
    plt.show() 
plot_cost(J_hist, "MSE")
```
We also want to test how well the model perform on the `test` split. Here, we also use `MSE` to measure how well our model predicts house price. Lower `mse` result indicates better performance. It is also helpful to visualize the predicted result and ground_truth to check whether it forms a diagonal straight line.
```
def predict(X, w, b):
    p = np.dot(X, w) + b
    return p
def compute_mse(y1, y2):
    return np.mean(np.power((y1 - y2),2))

y_pred = predict(X_test, w_out, b_out)
mse = compute_mse(y_test, y_pred)
```
Here, the initial model's mse on test set is pretty big (66.89), and the visualization figure don't form a diagonal straight line. Both evidence indicates the model's performance need improvements.

### Improvements

#### Feature Scaling
Feature scaling is a technique used to normalize or standardize the range of features. Features with different scales can cause the loss function contours to become skewed or elongated, and influence model performance. The optimizer may take inefficient paths and costs longer to converge. Here, we use python package sklearn's function `StandardScaler` to preprocess feature `X`.
```
from sklearn.preprocessing import StandardScaler

standard_scaler = StandardScaler()
X_train_norm = standard_scaler.fit_transform(X_train)
X_test_norm = standard_scaler.transform(X_test)
```
Using the `X_train_norm` to train the linear regression model, the optimizer take faster to converge and the final mse is 25.34, which is much better than original model. 

#### Ridge Regression
Ridge Regression is a type of regularized linear regression that adds a L2 penalty to the loss function. It prevent overfit and improve model generalization on unseen data. Here, the L2 penalty is computed as `lambda_ * sum(W^2)`, where `lambda_` is a hyperparameter that control degree of penalty. Also, the gradient for `W` is added by `2 * lambda_ * W`.

Using the ridge regression to train the linear regression model, the final mse is 25.33, which is much better than original model. 

#### LASSO Regression
Lasso regression adds a L1 penalty to the loss function. The L2 penalty is computed as `lambda_ * (sum(W) + b)`. Also, the gradient for `W` is added by `2 * lambda_ * W`. But for L1 penalty, the objective is not differentiable at `W=0`, so gradient-based methods struggle here.

To solve the problem, we utilize Coordinate descent. Coordinate Descent is also an optimization algorithm used to minimize a function. It iteratively updates one parameter `w_{j}` per time using a closed-form soft-threshold, while keeping all others fixed. Using this method to train the linear regression model, the final mse is 24.29, which is the best performance. 


## Additions

#### What was easy
It is easy to understand how the model works, how to play the dataset and how to train the model.  

#### What was hard
It is hard to understand how to get gradient decent equations. Also, the coordinate descent is also difficult to understand compared to gradent-based method.

#### If anyone helped you 
No.

#### Other resources
No other resources.