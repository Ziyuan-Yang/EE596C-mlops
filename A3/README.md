# A3: Observability Instrumentation

Repository for Part 3: Observability Instrumentation.

## File Structure

1. `/grafana_data`: diectory grafana data.
2. `/prometheus`: diectory stores prometheus configuration yaml.
3. `/src`: diectory stores fastapi main files, including main.py, Dockerfile, requirements.txt, /mlruns
4. `docker-compose.yml`: docker compose file to start images and containers.

## Run

### Monitor fastapi with Prometheus and Grafana Locally

Prometheus is an open-source monitoring system that collects metrics from your application and stores in a time series database. It can be used to monitor the performance of application and alert when something goes wrong. Grafana is an open-source visualization tool that can be used to create dashboards for application visualization. It can be used to create dashboards that show the status of application.

#### Set up Prometheus

We can install prometheus docker image:
```bash
docker pull prom/prometheus
```

After that, we create `prometheus.yml` in prometheus_data folder to define Prometheus settings and targets. This configuration specifies the scrape interval and sets the FastAPI app's target to be monitored.

```
global:
  scrape_interval: 15s
scrape_configs:
  - job_name: 'fastapi-app'
    static_configs:
      - targets: ['web:8000']
```

We can start prometheus container with this command. Then, we can access prometheus in localhost:9090.

```
docker run -p 9090:9090 -v ./A3/prometheus_data/prometheus.yml:/etc/prometheus/prometheus.yml prom/prometheus
```

#### Set up Prometheus with fastapi


Install Prometheus:
```bash
pip install prometheus-fastapi-instrumentator prometheus_client
```

We can add prometheus into our fastapi service by:
```
from prometheus_fastapi_instrumentator import Instrumentator
app = FastAPI()

Instrumentator().instrument(app).expose(app)
```

When running the fastapi on local port 8000, we can visit the monitor metrics in localhost:8000/metrics. The metrics include http_request_duration_seconds_created and etc.

#### Run fastapi with Docker Compose

The grafana can be set up with docker at the same time. We create `docker-compose.yml` to start service. In the service part, it start the fastapi service and link `src` and `mlruns` to the container. It also pull the image from prometheus and grafana, then run each of them in port 9090 and 3000. Meanwhile, We also change the `prometheus.yml` to be more stronger.

```
version: "3.8"

services:
  web:
    build: ./src
    command: uvicorn app.main:app --reload --workers 1 --host 0.0.0.0 --port 8000
    volumes:
      - ./src/:/usr/src/app/
    ports:
      - "8002:8000"
    environment:
      - DATABASE_URL=postgresql://hello_fastapi:hello_fastapi@db/hello_fastapi_dev
    depends_on:
      - db
  db:
    image: postgres:13.1-alpine
    volumes:
      - postgres_data:/var/lib/postgresql/data/
    environment:
      - POSTGRES_USER=hello_fastapi
      - POSTGRES_PASSWORD=hello_fastapi
      - POSTGRES_DB=hello_fastapi_dev

    ports:
      - "5432:5432"

  prometheus:
    image: prom/prometheus
    container_name: prometheus
    ports:
      - 9090:9090
    volumes:
      - ./prometheus_data/prometheus.yml:/etc/prometheus/prometheus.yml
    command:
      - '--config.file=/etc/prometheus/prometheus.yml'

  grafana:
    image: grafana/grafana
    container_name: grafana
    ports:
      - 3000:3000
    volumes:
      - grafana_data:/var/lib/grafana

volumes:
  prometheus_data:
    driver: local
    driver_opts:
      o: bind
      type: none
      device: ./prometheus_data
  grafana_data:
    driver: local
    driver_opts:
      o: bind
      type: none
      device: ./grafana_data
  postgres_data:

networks:
  default: 
    name: hello_fastapi
```

After that, we run `docker compose up -d` to start container.

#### Set up Grafana Dashboard

After setting the container, we verify that Prometheus is scraping the metrics from your FastAPI app by visiting http://localhost:9090/targets. The FastAPI app target should be listed with a "UP" state. After that, we visit grafana in http://localhost:3000. We log in with default username and password (admin/admin) and change password to (admin123). We create data source from prometheus with URL http://prometheus:9000 and HTTP Method GET. Then, we create a new Dashboard for prometheus data and visualize in time series. The visulization for `http_request_duration_seconds_count` is below:

 <img src="pics/pic1.png" alt="pic1" title="pic1">

### Add Custom Metrics to Prometheus

In order to add a new metric about prediction model returned, we can add a new model_prediction_metric() class to get model prediction return. The prediction value is a Gauge class. To calculate the prediction mean, we store model prediction sum and count. Each time, we calculate mean using sum/count. The class `model_prediction_metric` is a wrap of model prediction value and add to prometheus using: `instrumentator.add(model_prediction_metric())`.

```
from prometheus_client import Gauge, Summary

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

_prediction_sum_running = 0.0
_prediction_count_running = 0

def model_prediction_metric() -> Callable[[Info], None]:
    def instrumentation(info: Info) -> None:
        try:
            path = None
            if hasattr(info, 'modified_route') and info.modified_route:
                path = str(info.modified_route)
            elif hasattr(info.request, 'url') and hasattr(info.request.url, 'path'):
                path = info.request.url.path
            elif hasattr(info.request, 'url'):
                path = str(info.request.url)
            
            if path and "/predict" in path:
                y_pred = getattr(info.request.state, "prediction_value", None)
                
                if y_pred is not None:
                    METRIC.labels(endpoint="/predict").set(y_pred)
                    PREDICTION_SUMMARY.labels(endpoint="/predict").observe(y_pred)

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
            print(f"Metric instrumentation failed: {e}")
            traceback.print_exc()
    return instrumentation
```
We can see the added new metrics in Grafana dashboard:

 <img src="pics/pic2.png" alt="pic2" title="pic2">

You can also open localhost:8002/metrics to see the collected Prometheus metrics log:

 <img src="pics/pic3.png" alt="pic3" title="pic3">


### Add OpenTelemetry instrumentation

OpenTelemetry is a monitor SDK which collects tracing, metrics and logs to monitor system like Jaeger. We can use OpenTelemetry to collect program internal data and send it to Jaeger.

#### Install OpenTelemetry packages

Install OpenTelemetry packages:
```bash
pip install opentelemetry-instrumentation-fastapi opentelemetry-exporter-jaeger opentelemetry-sdk
```

#### OpenTelemetry Configuration

The FastAPI application is instrumented with OpenTelemetry to automatically capture traces. The configuration includes:

1. **Service and Tracer Provider**: Sets up the service name and OpenTelemetry tracer provider.
2. **Jaeger Exporter**: Configures the exporter to send traces to Jaeger running on 6831 using http to port 14268.
3. **Batch Span Processor**: Processes spans in batches for better performance.
4. **FastAPI Instrumentation**: Automatically instruments all FastAPI routes.


#### Set up Jaeger

Jaeger is a distributed tracing system that can be used to visualize traces. We can add Jaeger to Docker compose file. After starting Jaeger, you can access the Jaeger UI at localhost:16686 to view traces. Open the Jaeger UI at http://localhost:16686. We can see our service `house-price-predictor`. Once we do inference on fastapi doc, we can see detailed span information. 

 <img src="pics/pic4.png" alt="pic4" title="pic4">

### Add Custom Traces/Data to the Otel Spans

In order to collect internal program data, we can use `set_attribute` and `add_event` under our new span `with tracer.start_as_current_span("<span_name>") as span:` to our fastapi main prediction to record model loading and inference. The new span will be added to our Jager UI.

 <img src="pics/pic5.png" alt="pic5" title="pic5">