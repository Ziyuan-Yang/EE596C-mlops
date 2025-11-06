# Ziyuan-Yang

This is Machine Learning Operation Project. 

### Part 0: Build a Linear Regression Model

Build a basic ML model (Linear Regression Model) on the classic Boston House Price dataset. For details, please see folder `A0`.

### Part 1: First MLOPs Pipeline

Deploy the linear regression model created in `A0` on AWS in an EC2 instance. For deatils, please see folder `A1`. 

The **`README.md`** contains the steps to deploy AWS and the final service website. 

The **`depoly_notes.md`** is a more detailed version with more details about how to deploy the fastapi service on AWS.

### Part 2: Tracking ML Jobs

Register model in MLFlow and modify serving application to utilize the registry. Plus, we add testing into our application and the deployment pipeline. For details, please see folder `A2`.

The **`README.md`** contains steps to build updated API with mlflow.

### Part 3: Observability Instrumentation

Monitor fastapi application with Prometheus, Grafana, Jaeger and OpenTelemetry. For details, please see folder `A3`.

The **`README.md`** contains steps to build fastapi observability.
