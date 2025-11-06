import numpy as np
import pandas as pd
import mlflow.sklearn
import traceback
import os
from typing import Annotated, Callable
from datetime import datetime
from fastapi import FastAPI, Query, Request
from pydantic import BaseModel, Field
from prometheus_fastapi_instrumentator import Instrumentator, metrics
from prometheus_fastapi_instrumentator.metrics import Info
from prometheus_client import Gauge, Summary

# OpenTelemetry imports
from opentelemetry import trace
from opentelemetry.exporter.jaeger.thrift import JaegerExporter
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from opentelemetry.sdk.resources import Resource

# Define the metrics at module level to ensure singletons
METRIC = Gauge(
    "model_prediction_value",
    "Prediction value returned by the model.",
    labelnames=("endpoint",)
)
PREDICTION_SUMMARY = Summary(
    "model_prediction",
    "Summary of model predictions (exposes _sum and _count)",
    labelnames=("endpoint",)
)

PREDICTION_MEAN_GAUGE = Gauge(
    "model_prediction_mean",
    "Running mean of model predictions",
    labelnames=("endpoint",)
)

# In-process accumulators to compute mean without relying on internal counter state
_prediction_sum_running = 0.0
_prediction_count_running = 0

def model_prediction_metric() -> Callable[[Info], None]:
    def instrumentation(info: Info) -> None:
        try:
            # Check if the request path is /predict
            # Try multiple ways to get the path
            path = None
            if hasattr(info, 'modified_route') and info.modified_route:
                path = str(info.modified_route)
            elif hasattr(info.request, 'url') and hasattr(info.request.url, 'path'):
                path = info.request.url.path
            elif hasattr(info.request, 'url'):
                path = str(info.request.url)
            
            # Check if this is the /predict endpoint
            if path and "/predict" in path:
                # Get the prediction value passed from the route handler via request.state.
                # request.state is an object, not a dict, so we use getattr
                y_pred = getattr(info.request.state, "prediction_value", None)
                
                if y_pred is not None:
                    # y_pred is already a float, so we set the Gauge directly
                    METRIC.labels(endpoint="/predict").set(y_pred)
                    PREDICTION_SUMMARY.labels(endpoint="/predict").observe(y_pred)

                    # Update in-process running stats and set mean gauge
                    global _prediction_sum_running, _prediction_count_running
                    _prediction_sum_running += float(y_pred)
                    _prediction_count_running += 1
                    if _prediction_count_running > 0:
                        mean_value = _prediction_sum_running / _prediction_count_running
                        PREDICTION_MEAN_GAUGE.labels(endpoint="/predict").set(mean_value)

                    print(f"[Metric] model_prediction_value = {y_pred}")
                else:
                    print(f"[Metric] Warning: prediction_value not found in request.state for path {path}")
        except Exception as e:
            # Catch exceptions during metric setting
            print(f"Metric instrumentation failed: {e}")
            traceback.print_exc()
    return instrumentation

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

# Set up OpenTelemetry Tracer Provider with service name
resource = Resource.create({
    "service.name": "house-price-predictor",
    "service.version": APP_VERSION,
})

trace.set_tracer_provider(TracerProvider(resource=resource))
tracer = trace.get_tracer_provider().get_tracer(__name__)

# Configure Jaeger Exporter
# Use Jaeger Thrift UDP exporter (port 6831)
jaeger_agent_host = os.getenv("JAEGER_AGENT_HOST", "jaeger")
print("JAEGER_AGENT_HOST =", jaeger_agent_host)
try:
    # Use Jaeger Thrift UDP exporter
    exporter = JaegerExporter(
        # agent_host_name=jaeger_agent_host,
        # agent_port=6831,  # UDP port
        collector_endpoint="http://jaeger:14268/api/traces",
    )
    print(f"[OpenTelemetry] Jaeger Thrift UDP exporter configured to send traces to {jaeger_agent_host}:6831")
    
    # Create a BatchSpanProcessor and add the exporter to it
    span_processor = BatchSpanProcessor(exporter)
    trace.get_tracer_provider().add_span_processor(span_processor)
    
    # Also add console exporter for debugging (optional - remove in production)
    console_exporter = ConsoleSpanExporter()
    console_processor = BatchSpanProcessor(console_exporter)
    trace.get_tracer_provider().add_span_processor(console_processor)
    print("[OpenTelemetry] Console exporter added for debugging")
    print(f"[OpenTelemetry] Service name configured: house-price-predictor")
except Exception as e:
    print(f"[OpenTelemetry] Warning: Failed to configure exporter: {e}")
    traceback.print_exc()

# Instrument the FastAPI app with OpenTelemetry
try:
    FastAPIInstrumentor.instrument_app(app, tracer_provider=trace.get_tracer_provider())
    print("[OpenTelemetry] FastAPI app instrumented successfully")
    print(f"[OpenTelemetry] Service name: house-price-predictor")
except Exception as e:
    print(f"[OpenTelemetry] Warning: Failed to instrument FastAPI app: {e}")
    traceback.print_exc()


@app.get("/")
def root():
    """Root endpoint to test OpenTelemetry instrumentation"""
    current_span = trace.get_current_span()
    if current_span:
        current_span.set_attribute("test.attribute", "test_value")
        current_span.set_attribute("service.name", "house-price-predictor")
    return {
        "message": "House Price Predictor API",
        "service": "house-price-predictor",
        "version": APP_VERSION,
        "endpoints": {
            "predict": "/predict",
            "metrics": "/metrics"
        }
    }


@app.post("/predict")
def predict_house_price(
    request: Request,
    features: Annotated[HouseData, ...], 
    model_version: Annotated[str, Query()] = "latest"
):
    # Get the current span from the context (created by FastAPI instrumentation)
    current_span = trace.get_current_span()
    
    # Debug: Print span info
    if current_span:
        print(f"[OpenTelemetry] Current span: {current_span.get_span_context()}")
        print(f"[OpenTelemetry] Span name: {current_span.name if hasattr(current_span, 'name') else 'N/A'}")
    else:
        print("[OpenTelemetry] Warning: No current span found!")
    
    # Add custom attributes to the main request span
    if current_span:
        try:
            # Add request metadata
            current_span.set_attribute("http.route", "/predict")
            current_span.set_attribute("http.method", "POST")
            current_span.set_attribute("model.version", model_version)
            current_span.set_attribute("app.version", APP_VERSION)
            
            # Add key input features to the span
            current_span.set_attribute("input.features.crim", float(features.CRIM))
            current_span.set_attribute("input.features.rm", float(features.RM))
            current_span.set_attribute("input.features.lstat", float(features.LSTAT))
            current_span.set_attribute("input.features.nox", float(features.NOX))
            current_span.set_attribute("input.features.age", float(features.AGE))
            
            # Add an event to mark the start of prediction
            current_span.add_event("prediction.request.received", {
                "model_version": model_version,
                "timestamp": datetime.utcnow().isoformat()
            })
            
            print(f"[OpenTelemetry] Added attributes to main span: model.version={model_version}, prediction attributes will be added after prediction")
        except Exception as e:
            print(f"[OpenTelemetry] Warning: Failed to set request span attributes: {e}")
            traceback.print_exc()
    
    # load model
    model_name = "sk-learn-linear-regression"
    # IMPORTANT: Ensure you have an MLflow tracking server running and a model registered 
    # under "sk-learn-linear-regression" for this line to work in a real environment.
    # For a runnable example without MLflow, you would mock the model loading and prediction.
    
    # Create a span for model loading
    try:
        with tracer.start_as_current_span("load_model") as span:
            try:
                # Add model metadata attributes
                span.set_attribute("model.name", model_name)
                span.set_attribute("model.version", model_version)
                span.set_attribute("model.type", "sk-learn-linear-regression")
                
                print(f"[OpenTelemetry] Added model attributes to load_model span: model.name={model_name}, model.version={model_version}")
                
                # Add an event to mark model loading start
                span.add_event("model.loading.started", {
                    "model_name": model_name,
                    "model_version": model_version
                })
            except Exception as e:
                print(f"[OpenTelemetry] Warning: Failed to set span attributes: {e}")
            
            try:
                model_uri = f"models:/{model_name}/{model_version}"
                model = mlflow.sklearn.load_model(model_uri)
                try:
                    span.set_attribute("model.loaded", True)
                    span.set_attribute("model.uri", model_uri)
                    span.set_attribute("model.source", "mlflow")
                    
                    # Add an event to mark successful model loading
                    span.add_event("model.loading.completed", {
                        "model_uri": model_uri,
                        "status": "success"
                    })
                except Exception:
                    pass
            except Exception as e:
                print(f"Could not load MLflow model: {e}. Using mock prediction.")
                try:
                    span.set_attribute("model.loaded", False)
                    span.set_attribute("model.source", "mock")
                    span.set_attribute("model.error", str(e))
                    
                    # Add an event to mark model loading failure
                    span.add_event("model.loading.failed", {
                        "error": str(e),
                        "fallback": "mock_model"
                    })
                except Exception:
                    pass
                # Fallback/Mock for testing without MLflow setup
                class MockModel:
                    def predict(self, x):
                        # Simple mock prediction based on the number of features (13)
                        # In a real environment, the model loading would succeed.
                        return np.array([30.5])
                model = MockModel()
    except Exception as e:
        print(f"[OpenTelemetry] Warning: Failed to create load_model span: {e}")
        # Fallback to mock model if span creation fails
        class MockModel:
            def predict(self, x):
                return np.array([30.5])
        model = MockModel()

    # Create a span for prediction
    try:
        with tracer.start_as_current_span("make_prediction") as span:
            # convert to numpy array
            x = np.array([features.CRIM, features.ZN, features.INDUS, features.CHAS,
                             features.NOX, features.RM, features.AGE, features.DIS,
                             features.RAD, features.TAX, features.PTRATIO, features.B, features.LSTAT
                             ]).reshape(1, -1)
            
            # make prediction
            y_pred = model.predict(x)
            prediction_value = float(y_pred[0])
            
            # Add attributes to the prediction span
            try:
                span.set_attribute("prediction.value", prediction_value)
                span.set_attribute("prediction.model_version", model_version)
                span.set_attribute("prediction.model_name", model_name)
                
                print(f"[OpenTelemetry] Added prediction span attributes: prediction.value={prediction_value}, model_name={model_name}")
                
                # Add an event to mark successful prediction
                span.add_event("prediction.completed", {
                    "prediction_value": prediction_value,
                    "model_version": model_version
                })
            except Exception as e:
                print(f"[OpenTelemetry] Warning: Failed to set prediction span attributes: {e}")
                traceback.print_exc()
            
            # Add prediction value and metadata to the main request span
            if current_span:
                try:
                    current_span.set_attribute("prediction.value", prediction_value)
                    current_span.set_attribute("prediction.status", "success")
                    current_span.set_attribute("response.prediction", prediction_value)
                    
                    print(f"[OpenTelemetry] Added prediction attributes to main span: prediction.value={prediction_value}")
                    
                    # Add an event to mark successful completion
                    current_span.add_event("prediction.request.completed", {
                        "prediction_value": prediction_value,
                        "model_version": model_version,
                        "timestamp": datetime.utcnow().isoformat()
                    })
                except Exception as e:
                    print(f"[OpenTelemetry] Warning: Failed to set main span attributes: {e}")
                    traceback.print_exc()
    except Exception as e:
        print(f"[OpenTelemetry] Warning: Failed to create make_prediction span: {e}")
        # Continue without span if it fails
        x = np.array([features.CRIM, features.ZN, features.INDUS, features.CHAS,
                         features.NOX, features.RM, features.AGE, features.DIS,
                         features.RAD, features.TAX, features.PTRATIO, features.B, features.LSTAT
                         ]).reshape(1, -1)
        y_pred = model.predict(x)
        prediction_value = float(y_pred[0])
        
        # Still try to add to main span even if custom span failed
        if current_span:
            try:
                current_span.set_attribute("prediction.value", prediction_value)
                current_span.set_attribute("prediction.status", "success")
            except Exception:
                pass
    
    # Store the prediction value in the request state, which is accessible
    # by the instrumentation hook via info.request.state
    request.state.prediction_value = prediction_value
    
    # Add final attributes to the main span before returning
    if current_span:
        try:
            current_span.set_attribute("http.status_code", 200)
            current_span.set_attribute("response.success", True)
        except Exception:
            pass

    return {"prediction": prediction_value,
            "metadata": {
                "app_version": APP_VERSION,
                "model_version": model_version,
                "datetime_of_prediction": datetime.utcnow().isoformat(),
            }}
# prometheus
instrumentator = Instrumentator()
instrumentator.add(model_prediction_metric())
instrumentator.instrument(app)
instrumentator.expose(app, endpoint="/metrics", include_in_schema=False)
