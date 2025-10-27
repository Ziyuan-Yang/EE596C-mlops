# First MLOPs Pipleline

Repository for EEP 596 C Assignment 1: First MLOps Pipeline.

For check convenience, **the AWS service url**: http://44.220.156.6/docs (still open yet).

## File Structure

#### /app

The `/app` file contains the files to deploy fastapi service.

1. `main.py`: start fastapi service, load model weights and set prediction function.
2. `__init__.py`: empty init file.

#### /model

The `/model` file contains the linear regression model to deploy.

1. `Boston_Housing`: model training dataset.
2. `train_model.py`: pipeline to load dataset, prepare data, initilize model, train model and save model as `model.pkl`.
3. `utils.py`: functions to compute cost, gradient and do gradient descent.
4. `model.pkl`: trained model weights.

#### requirements.txt

The `requirements.txt` contains all the packages need to be installed. It includes fastapi, pydantic, uvicorn, pickledb
numpy, scikit-learn, and pandas.


#### Dockerfile

The `Dockerfile` contains how to build the image and container. It will pull python:3.10 image, install packages in requirements.txt, copy `/app` and `/model` into the container, expose port 8000 and start fastapi service on port 8000.


## Run

#### Run fastapi locally
FastAPI is a modern, fast (high-performance), web framework for building APIs with Python based on standard Python type hints. Let's run fastapi on local machine to check. `/app/main.py` set the fastapi configuration. It set the `HouseData` class with 13 features with type float, fastapi app, model inference function `predict_house_price`.

Install fastapi locally:
```
pip install "fastapi[standard]"
```

Run fastapi on port 8000:
```
uvicorn app.main:app --reload --port 8000
```

The fastapi service will start correctly on port 8000. Go to `localhost:8000/docs` to see the automatic interactive API documentation. Click on the button "Try it out" and fill the input features. Then click on the "Execute" button, the user interface will communicate with API, send parameters, get the house price prediction results and show on the screen.

<img src="docs.png" alt="docs" title="docs">


#### Run fastapi locally on docker

Let's run fastapi in a local docker containers to check. 

To build a docker fastapi image called `<local_image_name>`:
```
docker build -t <local_image_name> .
```

To build a docker container using image `<local_image_name>` and map container port 8000 to local port 8000:
```
docker run -d -p 8000:8000 <local_image_name>
```

Similarly, go to `localhost:8000/docs` to see the automatic interactive API documentation. Click on the button "Try it out" and fill the input parameters. Then click on the "Execute" button, the user interface will communicate with API, send parameters, get the results and show on the screen.


#### Deploy fastapi to AWS
AWS is a cloud web service provided by Amazon. AWS ECS (Elastic Container Service) is a container orchestration service in AWS. It lets you run and manage Docker containers without having to manually handle low-level things.

Let's deploy fastapi on AWS.

1. Create a [AWS](https://aws.amazon.com) account and dowanload [AWS CLI](https://docs.aws.amazon.com/cli/latest/userguide/getting-started-install.html) in laptop. You can verify installation with `aws --version`. 

2. Configured AWS credentials in local terminal using `aws configure`. Fill four parameters: AWS Access Key ID (create one in AWS console), AWS Secret Access Key (create one in AWS console), Default region name (e.g. us-east-1), Default output format (e.g. json). 

3. Build a Docker image with the FastAPI application code. On mac with Apple silicon (Arm64 system), to build a docker image with amd64 system for ECS, use `buildx`:
    ```
    docker buildx build --platform linux/amd64 -t <image_name> .
    ```

4. Set environment variables `ACCOUNT_ID`, `AWS_REGION`, `APP_NAME`, `APP_PORT`, `IMAGE_TAG`:
    ```
    ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text) 
    echo $ACCOUNT_ID

    export AWS_REGION=us-east-1
    export APP_NAME=my-fastapi-app
    export APP_PORT=8080
    export IMAGE_TAG=latest
    ```
5. **Create a AWS Elastic Container Registry (ECR) repository** with name `$APP_NAME` for ECS to pull:
    ```
    aws ecr create-repository --repository-name $APP_NAME --region $AWS_REGION >/dev/null 2>&1 || true
    ```
    Once the repository has been created, authenticate and log into the remote ECR repository. After that, tag local Docker image with the remote repository and tag `latest`, then push image to ECR:
    ```
    aws ecr get-login-password --region $AWS_REGION | docker login --username AWS --password-stdin $ACCOUNT_ID.dkr.ecr.$AWS_REGION.amazonaws.com 

    docker tag <image_name>:$IMAGE_TAG $ACCOUNT_ID.dkr.ecr.$AWS_REGION.amazonaws.com/$APP_NAME:$IMAGE_TAG

    docker push $ACCOUNT_ID.dkr.ecr.$AWS_REGION.amazonaws.com/$APP_NAME:$IMAGE_TAG
    ```

6. **Create a new AWS ECS cluster**. Cluster can host one or more services or tasks, providing isolation, scalability, and centralized management for your deployments. Go to AWS ECS on AWS console and create a cluster in `us-east-1` with Fargate only.

7. **Create a AWS Identity & Acces Management (IAM) Execution Role Defination**. The IAM role provide necessary permissions for cluster. Go to AWS IAM roles on AWS console and create a Role. Choose `Custom Trust Policy` and use the json as `Custom trust policy`. In the next step, add `AmazonECSTaskExecutionRolePolicy` as permission. Finally, provide a name of role.

    ```
    {
    "Version": "2008-10-17",
    "Statement": [
        {
            "Sid": "",
            "Effect": "Allow",
            "Principal": {
                "Service": "ecs-tasks.amazonaws.com"
            },
            "Action": "sts:AssumeRole"
            }
        ]
    }
    ```

8. **Create a AWS ECS Task Defination**. A task definition is the blueprint for running application in ECS. It describes what to run and how to run it. Go to AWS ECS on AWS console and create a task definition. Choose the task size, task role as None, task execution role as IAM role created in step 7. In the container, choose the image URI as the latest image pushed in Step 5. For container port, as our fastapi runs on 8000 port, we set container port as 8000 here.

9. **Create a AWS ECS Service**. A serive runs and manages tasks on the cluster. Go to AWS ECS cluster on the AWS console and create a service. Choose the task definition defined in step 8. For network, create a new Virtual Private Cloud (VPC) (with `VPC and more`) and use the VPC in service creation. Its subnet will be added automatically. Then, create a new safety group. Its value can be set as 0.0.0.0/0.


10. **Open fastapi service**. After few minutes, the service is successfully deployed. To open it, select the Task/Networking page and click `open address` next to public IP. To visit fastapi docs, append `/docs` after the URL and the fastapi doc is opened.

**The AWS service**: http://44.220.156.6/docs

#### Github Actions to Automate Process 

Here, we want to use Github to automate the process. The whole pipeline is building the image and container with Dockerfile, pushing it to AWS ECR, and then having new model being served. The workflow is set with Github Actions.

1. Go the Github repository. Before create a new workflow, we store sensitive items like AWS Access Key ID and Secret Access Key in Github Secrets. Go to Settings of the repository and create these two secrets.

2. Now, go to Actions of the repository and create a new workflow with `set up a workflow yourself`. In the page we create the .yml as follows. 

    The file sets the name of workflow, the branchs to start workflows when a commit happens, the machine type where the workflows runs and steps that workflow runs. The steps contains checking code, configuring AWS, logging in AWS ECR, buiding the image and pushing container.

    Notably, change the ECR_REPOSITORY to the repository created in AWS ECR before and aws-region to the region ECR in.


```
name: Deploy to ECR

on:
  push:
    branches: [main]

jobs:
  build:
    name: Build Image
    runs-on: ubuntu-latest
    steps:
      - name: Check out code
        uses: actions/checkout@v2

      - name: Configure AWS credentials
        uses: aws-actions/configure-aws-credentials@v1
        with:
          aws-access-key-id: ${{ secrets.AWS_ACCESS_KEY_ID }}
          aws-secret-access-key: ${{ secrets.AWS_SECRET_ACCESS_KEY }}
          aws-region: <ECR_region>

      - name: Login to Amazon ECR
        id: login-ecr
        uses: aws-actions/amazon-ecr-login@v1

      - name: Build, tag, and push image to Amazon ECR
        env:
          ECR_REGISTRY: ${{ steps.login-ecr.outputs.registry }}
          ECR_REPOSITORY: <ECR_repository_name>
          IMAGE_TAG: latest
        run: |
          docker build -t $ECR_REGISTRY/$ECR_REPOSITORY:$IMAGE_TAG -f A1/Dockerfile A1
          docker push $ECR_REGISTRY/$ECR_REPOSITORY:$IMAGE_TAG
```

3. Make a commitment to repository. Once the changes are pushed to the repository, a workflow with the same name as commit begins. A successful workflow looks like this. Once completion, enter the AWS ECR and a new image is uplodaed.

<img src="docs2.png" alt="docs2" title="docs2">
