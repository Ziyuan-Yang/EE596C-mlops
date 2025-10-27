# Tracking ML Jobs

Repository for EEP 596 C Assignment 2: Tracking ML Jobs. This assignment set up the MLFlow model registry in MLflow and modify serving application to utilize the registry. Plus, we add testing into our application and the deployment pipeline. 

## File Structure

1. `train_model.py`: create linear regression model, train the model and register model.
2. `inference_model.py`: (debug) load the MLflow registered linear regression model and do inference.
3. `main.py`: update fastapi main file with data validation, MLflow model and version.
4. `main_test.py`: test for the main app with various test inputs.
3. `/mlruns`: diectory stores experiments, runs and etc.

## Run

### Set up the Model Registry Locally

MLflow provides comprehensive support for traditional ML workflows, making it effortless to track experiments, manage models, and deploy solutions at scale. MLflow also integrates sklearn package. Here we train and register the model.

Install MLflow:
```
pip install --upgrade mlflow
```

#### Train and Register Model Locally

Here is the step to register model:
1. Create a `LinearRegression` model from sklearn API for convenience instead of the hard-coding model.
2. Import data `StandardScaler` function and construct a pipeline model with scaler and linear regression.
3. Load train data `X_train, y_train` and test data `X_test, y_test`. 
4. Train the pipeline model on `X_train` and `y_train`. Test it on `X_test` and log MSE metric by `mlflow.log_metrics`.
4. Register model by `mlflow.sklearn.log_model` with registered model name.

```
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
        sk_model=model,
        name="sklearn_model",
        input_example=X_train,
        registered_model_name="sk-learn-linear-regression",
    )
```

#### Explore MLflow UI

After registering the model, the experiments are stored on the `/mlruns` folder. The tracking folder is organized by xperiment ID and Run ID. It is responsible for storing experiment artifacts, parameters, and metrics. We can check the experiment and model on webpage by running:
```
mlflow server --host 127.0.0.1 --port 8080
```
We can see the registered model and experiment record in the website. We can also add tags and a model version alias to facilitate model deployment. For instance here, we add Tags: `problem_type:regression` and version alias: `the_best_model`

Experiment:
<img src="pics/pic1.png" alt="pic1" title="pic1">

Model:
<img src="pics/pic2.png" alt="pic2" title="pic2">

#### Load Registered Model

To perform inference on a registered model version, we need to load it into memory. Here is how to load a model from the model registry via a specific model URI and perform inference.
```
model_name = "sk-learn-linear-regression"
model_version = "latest" # or version 1

model_uri = f"models:/{model_name}/{model_version}"
model = mlflow.pyfunc.load_model(model_uri) 
```

### Make FastAPI application more robust with Data Validation

The FastAPI endpoint with a long list of parameters that map to the features passing into the model. This can be achieved by adding Pydantic model to allow FastAPI to do basic data validation.

#### Request Body Class

Let's add fastapi with data validation by defining a request body class. The class inherits from `pydantic.BaseModel` and It conducts type validation and converting. The `Field` configures every feature with its type, ranges and descriptions. `ge` means >= and `le` means <=.

```
from pydantic import BaseModel, Field

class HouseData(BaseModel):
    crim: float = Field(..., ge=0, description="per capita crime rate by town")
    zn: float = Field(..., ge=0, le=100, description="proportion of residential land zoned for lots over 25,000 sq.ft")
    indus: float = Field(..., ge=0, le=100, description="proportion of non-retial business acres per town")
    chas: int = Field(..., ge=0, le=1, description="charles river dummy variable (=1 if tract bounds rive, 0 otherwise)")
    nox: float = Field(..., ge=0, description="nitric oxides concentration (parts per 10 million)")
    rm: float = Field(..., ge=0, description="average number of rooms per dwelling")
    age: float = Field(..., ge=0, le=100, description="proportion of owner-occupied units built prior to 1940")
    dis: float = Field(..., ge=0, description="weighted distances to five Boston employment centres")
    rad: int = Field(..., ge=0, description="index of accessibility to radial highwaysn")
    tax: int = Field(..., ge=0, description="full-value property-tax rate per $10,000")
    ptratio: float = Field(..., ge=0, le=100, description="pupil-teacher ratio by town")
    b: float = Field(..., ge=0, description="1000(bk-0.63)^2 where bk is proportion of blacks by town")
    lstat: float = Field(..., ge=0, le=100, description="percentage lower status of population")
```
When predicting house price, the input parameter is declared as a `HouseData`:
```
@app.post("/predict")
def predict_house_price(features: HouseData):
  xxx
```

In the fastapi docs, it read request and validate the data. The input schemas in fastapi docs are shown below.
 <img src="pics/pic3.png" alt="pic3" title="pic3">
 <img src="pics/pic4.png" alt="pic4" title="pic4">

#### Testing with wrong input

We can also try input a JSON to test the model. If we change one feature from number 0 to string "0", the `HouseData` class will automatically convert it to number 0 and prediction is successful. However, if we change number 0 to string "test", the convert is unsuessfully and show error message like "Input should be a valid number, unable to parse string as a number".

 <img src="pics/pic5.png" alt="pic4" title="pic4">


### Add Basic Testing

FastAPI makes adding tests to our application very easy. We can add some tests to the project. 

1. Happy Path Tests: happly path tests are expected to pass because the software is being used in the way they are supposed to be used. 

2. Error tests: error tests are expected to commonly be wrong, such as a response returning a boolean instead of a string.

#### Add Tests

We can create a few good basic and solid tests for the fastapi service. We create `main_test.py` to run our test and import `TestClient` to test the `app` created in `main.py`. Here, we first create a `TestClient` client.
```
from main import app
from fastapi.testclient import TestClient

client = TestClient(app)
```
Then, we create one happy pass test and three bad tests JSON inputs (input missing, type error, range error). After creating these test inputs, we can define test as follows. If the test is mean to be success, we expect that the house prediction should equal to ground truth. If the test is mean to be wrong, we expect that the output error type is the corresponding error type.
```
test_1 = {JSON} # good input
test_2 = {JSON} # one feature is missing
test_3 = {JSON} # type error
test_4 = {JSON} # range error

# test template
def test():
    response = client.post(
        "/predict",
        json={JSON test_i}) 
    data = response.json()

    # if success
    assert data["prediction"] == <prediction_value>

    # if error
    assert data["detail"][0]["type"] == <error_type>
```

#### Run Testing

To run tests, we can use `pytest` package. Firstly, use `pip install pytest` to install pytest. Then, under the test file folder, we run command `pytest`. It will detect the files and tests automatically, execute them, and report the results back to you. If everything ok, you will see messages (Please omit the warning messages of package version). It shows that all four designed tests are passed and the designed function is good.

 <img src="pics/pic6.png" alt="pic4" title="pic4">


### Add Model and App Versioning to the Application

Now that we're preparing to allow our model to evolve, we need to make sure our application can utilize different model and app versions. 

#### App Version

Firstly, we declare the version for this app to be 0.1.0 when creating the app. The version is stored in a const.
```
APP_VERSION = "0.1.0"
app = FastAPI(
    title="House Price Predictor",
    description="Predict the House Price using 13 features",
    version=APP_VERSION)
```

#### Model Version

For model API call, as models are trained and registered in MLflow, we can add model version in the predict function parameters. The `model_version` is a parameter and its default is latest. It means if the model version is not specified, we pull the newest model for inference.

```
@app.post("/predict")
def predict_house_price(features: Annotated[HouseData, ...], model_version: Annotated[str, Query()] = "latest"):
    # load model
    model_name = "sk-learn-random-forest-reg-model"
    model_uri = f"models:/{model_name}/{model_version}"
    model = mlflow.sklearn.load_model(model_uri)
```
#### App Versions to response

We also modify the return of our prediction function. The returned `metadata` includes app version, model version and the datetime of prediction:
```
return {"prediction": y_pred[0],
            "metadata": {
                "app_version": APP_VERSION,
                "model_version": model_version,
                "datetime_of_prediction": datetime.utcnow().isoformat(),
            }}
```