# First MLOPs Pipleline Deployment Notes

For check convenience, **the AWS service url**: http://44.220.156.6/docs (still open yet).


## Create Files

#### fastapi

In order to create a fastapi application, first download fastapi with `pip install "fastapi[standard], pydantic, uvicorn"`. 

#### /app

To create the `/app` file to deploy fastapi service, we firstly create one empty init file `__init__.py`. 

Then, according to the guide of [fastapi in docker](https://fastapi.tiangolo.com/deployment/docker/), we create a `main.py`. In the file,  the `HouseData` class includes all the 13 features in Boston House Price dataset as float type. And use `FastAPI` function to create a app with `title`, `description` and `version`. Having the saved model weight `model.pkl`, pickle package is used to load model weight `w`, `b` and `scaler`. We also create fastapi posting function `predict_house_price` to predict house prices given a `HouseData` house features. Sepecifically, the input features are reshaped as a 2D array and rescaled by `scaler` we read to conduct inference. Finally, the function output a dict `{"prediction": y_pred}`. 

#### /model

The `/model` file contains the linear regression model to deploy. The `Boston_Housing.xlsx` is the  model training dataset used in `A0`. The `utils.py` contains functions to compute cost, gradient and do gradient descent. The `train_model.py` defines pipeline to load dataset, prepare data, initilize model, train model and save model as `model.pkl` as `A0`. 

#### requirements.txt

The `requirements.txt` contains all the packages need to be installed. It includes fastapi, pydantic, uvicorn for fastapi service, and pickledb numpy, scikit-learn, and pandas for model inference.


#### Dockerfile

The `Dockerfile` is created to build the fastapi image similiar to [fastapi in docker](https://fastapi.tiangolo.com/deployment/docker/). It defines image to pull, packages to install, port to expose and the cmd to start fastapi service.

## Run

#### Run fastapi locally
Under the guidance of [fastapi file](https://fastapi.tiangolo.com/#recap), run fastapi firstly on local machine to check accuracy. Insted of using fastapi, I used uvicorn to run fastapi on port 8000:
```
uvicorn app.main:app --reload --port 8000
```

Go to `localhost:8000/docs` to see the automatic interactive API documentation. Click on the button "Try it out" and fill the input 13 features one-by-one. Then click on the "Execute" button, the user interface will get the house price prediction results and show on the screen as below:

<img src="docs.png" alt="docs" title="docs">

#### Run fastapi locally on docker
Under the guidance of [fastapi in docker](https://fastapi.tiangolo.com/deployment/docker/), run fastapi on docker. To use docker, I install docker desktop to manage images and containers for convenience. 

This command is used to build a docker fastapi image called `<local_image_name>`:
```
docker build -t <local_image_name> .
```
And this command is used to build a docker container using image `<local_image_name>` and map container port 8000 to local port 8000. Notablly, the container port must be as same as the port defined in `Dockerfile`.
```
docker run -d -p 8000:8000 <local_image_name>
```

Similarly, go to `localhost:8000/docs` to see the automatic interactive API documentation. 


#### Deploy fastapi to AWS
The whole process to depoly fastapi on AWS is guided by [Steps to create an AWS Deployment on Fargate using a Docker Image](https://www.notion.so/Steps-to-create-an-AWS-Deployment-on-Fargate-using-a-Docker-Image-28781f26ba9980929db8e0b0698fcb7d?source=copy_link).

1. Create a [AWS](https://aws.amazon.com) account and dowanload [AWS CLI](https://docs.aws.amazon.com/cli/latest/userguide/getting-started-install.html) in laptop. After downloading, verify installation with `aws --version` and output is `aws-cli/2.31.13 Python/3.13.7 Darwin/24.5.0 exe/arm64`.

2. In the AWS console, click the userID/My security credentials, create and copy new access key id and secret acces key in the tab access key. After that, run `aws configure` and set AWS Access Key ID and AWS Secret Access Key. For Default region name, it must be as same as the cluster created below. Otherwise, the service may fail. 

3. Build a Docker image with the FastAPI application code. Cause I am using a mac with Apple silicon and its system us Arm64, the docker created defaultly is Arm64. However, the ECS uses Amd 64 system. So, to build a docker image with amd64 system for ECS, the `buildx` and `--platform linux/amd64` must be added.
    ```
    docker buildx build --platform linux/amd64 -t <image_name> .
    ```

4. Set environment variables `ACCOUNT_ID`, `AWS_REGION`, `APP_NAME`, `APP_PORT`, `IMAGE_TAG`. The `AWS_REGION` must be as same as the cluster region created below. Otherwise, the service will fail.
    ```
    ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text) 
    echo $ACCOUNT_ID

    export AWS_REGION=us-east-1
    export APP_NAME=my-fastapi-app
    export APP_PORT=8080
    export IMAGE_TAG=latest
    ```
5. Create a AWS Elastic Container Registry (ECR) repository:
    ```
    aws ecr create-repository --repository-name $APP_NAME --region $AWS_REGION >/dev/null 2>&1 || true
    ```
    Once the repository has been created, authenticate and log into the remote ECR repository. It will output `sucessfully log in`. After that, tag local Docker image with the remote repository and tag `latest`, then push image to ECR.
    ```
    aws ecr get-login-password --region $AWS_REGION | docker login --username AWS --password-stdin $ACCOUNT_ID.dkr.ecr.$AWS_REGION.amazonaws.com 

    docker tag <image_name>:$IMAGE_TAG $ACCOUNT_ID.dkr.ecr.$AWS_REGION.amazonaws.com/$APP_NAME:$IMAGE_TAG

    docker push $ACCOUNT_ID.dkr.ecr.$AWS_REGION.amazonaws.com/$APP_NAME:$IMAGE_TAG
    ```

6. Create a new AWS ECS cluster. Go to AWS ECS on AWS console and create a cluster in the same region with the image with Fargate only.

7. Create a AWS Identity & Acces Management (IAM) Execution Role Defination. Go to AWS IAM roles on AWS console and create a Role. Choose `Custom Trust Policy` and use the json as `Custom trust policy`. In the next step, add `AmazonECSTaskExecutionRolePolicy` as permission. Finally, provide a name of role.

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

8. Create a AWS ECS Task Defination. Go to AWS ECS on AWS console and create a task definition. Choose the task size, task role as `None`, task execution role as IAM role created in step 7. In the container, choose the image URI as the latest image pushed in Step 5. For container port, as our fastapi runs on 8000 port, we must set container port as 8000 here. Otherwise, the service may fail.

9. Create a AWS ECS Service. Go to AWS ECS cluster on the AWS console and create a service. Choose the task definition defined in step 8. For network, create a new VPC, select `VPC and more` and use the default subnet setting. Back to the service creation and refresh. Then use the VPC and its subnet will be added automatically. Also, I create a new safety group. Its value can be set as 0.0.0.0/0 for everyone to visit. I had failed many times here and this setting works for me. Different machines and docker settings may lead to different service settings and my setting may fail in others' machine.


10. Open fastapi service. After few minutes, go the Clusters/Service/Event, the service is successfully deployed when it messages `service mlops-demo-task-service-wja7ut7s deployment ecs-svc/2037072268600197613 deployment completed.` and `service mlops-demo-task-service-wja7ut7s has reached a steady state.`(Oops, finally). To open it, select the Service/Task/Networking page and click `open address` next to public IP. To visit fastapi docs, append `/docs` after the URL and the fastapi doc is opened.

**The AWS service I created**: http://44.220.156.6/docs

#### Github Actions to Automate Process 

Here, we want to use Github to automate the process. The whole pipeline is building the image and container with Dockerfile, pushing it to AWS ECR, and then having new model being served. The workflow is set with Github Actions.

1. Go the Github repository. Before create a new workflow, we store sensitive items like AWS Access Key ID and Secret Access Key in Github Secrets. (Secret Access Key only shows once during creation, it is better to to memorize it). Go to Settings of the repository and create these two secrets.

2. Now, go to Actions of the repository and create a new workflow with `set up a workflow yourself`. In the page we create the .yml as follows. 

    The file sets the name of workflow, the branchs to start workflows when a commit happens, the machine type where the workflows runs and steps that workflow runs. The steps contains checking code, configuring AWS, logging in AWS ECR, buiding the image and pushing container.

    Notably, change the ECR_REPOSITORY to the repository created in AWS ECR before and aws-region to the region ECR in. During docker push, we can set the Dockerfile's actual location in `-f location`.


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
          aws-region: us-east-1

      - name: Login to Amazon ECR
        id: login-ecr
        uses: aws-actions/amazon-ecr-login@v1

      - name: Build, tag, and push image to Amazon ECR
        env:
          ECR_REGISTRY: ${{ steps.login-ecr.outputs.registry }}
          ECR_REPOSITORY: my-fastapi-app
          IMAGE_TAG: latest
        run: |
          docker build -t $ECR_REGISTRY/$ECR_REPOSITORY:$IMAGE_TAG -f A1/Dockerfile A1
          docker push $ECR_REGISTRY/$ECR_REPOSITORY:$IMAGE_TAG
```

3. Make a commitment to repository. Once the changes are pushed to the repository, a workflow with the same name as commit begins. A successful workflow looks like this. Once completion, enter the AWS ECR and a new image is uplodaed.

<img src="docs2.png" alt="docs2" title="docs2">
