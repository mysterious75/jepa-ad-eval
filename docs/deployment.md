# Deployment Guide

This guide covers local Docker Compose deployment and container deployment to
AWS, Google Cloud, and Azure. The API is stateless: it loads a checkpoint at
startup and serves predictions from memory.

## 1. Local deployment

Prerequisites:

- Docker with the Compose plugin
- A serving checkpoint at `data/checkpoints/serving.pt`

Build and start:

```bash
docker compose up --build
```

Check health:

```bash
curl http://localhost:8000/health
# {"status":"ok"}
```

Follow logs and stop:

```bash
docker compose logs -f api
docker compose down
```

The Compose service mounts `./data/checkpoints` read-only at
`/app/data/checkpoints` and sets:

```yaml
MODEL_PATH: /app/data/checkpoints/serving.pt
```

If the checkpoint is missing, create it first with
`python -m src.evaluation.eval_ad --export-serving` as described in the
[README](../README.md).

To build and run without Compose:

```bash
docker build -t jepa-anomaly-api .
docker run --rm -p 8000:8000 \
  -v "$PWD/data/checkpoints:/app/data/checkpoints:ro" \
  -e MODEL_PATH=/app/data/checkpoints/serving.pt \
  jepa-anomaly-api
```

On Windows PowerShell, use `${PWD}` for the bind-mount source.

### Edge export (ONNX / INT8)

Export the loaded checkpoint from the running API:

```bash
curl -X POST http://localhost:8000/export/onnx \
  -H "Content-Type: application/json" \
  -d '{"quantize": true, "opset": 18}'
```

Artifacts are written under `data/exports/`. The standalone CLI is:

```bash
python -m src.serving.export_onnx \
  --checkpoint data/checkpoints/serving.pt \
  --out data/exports/jepa_model.onnx \
  --quantize
```

INT8 dynamic quantization reduces model size and speeds up CPU inference on
edge devices such as Jetson-class hardware. Validate accuracy after
quantization against the FP32 ONNX model.

## 2. Cloud deployment options

The container listens on port `8000`. Every platform below needs the serving
checkpoint made available at `/app/data/checkpoints/serving.pt` (or another
path supplied through `MODEL_PATH`). Choose one of:

- Bake the checkpoint into a private image layer.
- Mount object/file storage at `/app/data/checkpoints`.
- Add a startup download step (not implemented in the current image).

### AWS ECS on Fargate

1. Build and push the image to Amazon ECR:

```bash
aws ecr create-repository --repository-name jepa-api
aws ecr get-login-password --region us-east-1 \
  | docker login --username AWS --password-stdin <account>.dkr.ecr.us-east-1.amazonaws.com
docker build -t jepa-api .
docker tag jepa-api:latest <account>.dkr.ecr.us-east-1.amazonaws.com/jepa-api:latest
docker push <account>.dkr.ecr.us-east-1.amazonaws.com/jepa-api:latest
```

2. Create an ECS cluster and a Fargate task definition:
   - Container port: `8000`
   - CPU/memory starting point: `1 vCPU` / `2 GB`
   - Environment: `MODEL_PATH=/app/data/checkpoints/serving.pt`
   - Secrets: inject `API_KEY` from AWS Secrets Manager
   - Health check: HTTP `GET /health` on port `8000`

3. Mount the checkpoint with an EFS access point at
   `/app/data/checkpoints`, or copy it into the image during a private build.

4. Run an ECS service behind an Application Load Balancer:
   - Target group protocol/port: HTTP `8000`
   - Health check path: `/health`
   - Desired count: `2` or more for availability

Useful references: `aws ecs register-task-definition`,
`aws ecs create-service`, and the ECS console task-definition editor.

### Google Cloud Run

Build with Cloud Build and deploy:

```bash
gcloud builds submit --tag gcr.io/$PROJECT_ID/jepa-api

gcloud run deploy jepa-api \
  --image gcr.io/$PROJECT_ID/jepa-api \
  --region us-central1 \
  --port 8000 \
  --memory 2Gi \
  --cpu 1 \
  --allow-unauthenticated \
  --set-env-vars MODEL_PATH=/app/data/checkpoints/serving.pt
```

For a checkpoint in Cloud Storage, mount a bucket (second-generation execution
environment):

```bash
gcloud run deploy jepa-api \
  --image gcr.io/$PROJECT_ID/jepa-api \
  --region us-central1 \
  --port 8000 \
  --memory 2Gi \
  --execution-environment gen2 \
  --add-volume name=checkpoints,type=cloud-storage,bucket=my-jepa-checkpoints \
  --add-volume-mount volume=checkpoints,mount-path=/app/data/checkpoints \
  --set-env-vars MODEL_PATH=/app/data/checkpoints/serving.pt
```

Cloud Run sets `PORT`; this image uses a fixed `8000` command, which matches
the `--port 8000` flag above. Restrict `--allow-unauthenticated` if the service
should be private.

### Azure Container Instances

Build in Azure Container Registry and create the container:

```bash
az acr build --registry $ACR_NAME --image jepa-api:latest .

az container create \
  --resource-group $RG \
  --name jepa-api \
  --image $ACR_NAME.azurecr.io/jepa-api:latest \
  --registry-login-server $ACR_NAME.azurecr.io \
  --ports 8000 \
  --cpu 1 \
  --memory 2 \
  --dns-name-label jepa-api-$RANDOM \
  --environment-variables MODEL_PATH=/app/data/checkpoints/serving.pt \
  --azure-file-volume-account-name $STORAGE_ACCOUNT \
  --azure-file-volume-account-key $STORAGE_KEY \
  --azure-file-volume-share-name checkpoints \
  --azure-file-volume-mount-path /app/data/checkpoints
```

ACI is useful for a single always-on container. For production autoscaling and
revisions, prefer Azure Container Apps with the same image and environment
variables.

## 3. Environment variables

| Variable | Required | Read by | Notes |
|---|---|---|---|
| `MODEL_PATH` | Recommended | Serving API | Checkpoint path. Falls back to `JEPA_CHECKPOINT`, then `data/checkpoints/serving.pt`. |
| `THRESHOLD` | Optional | Serving API | Numeric override applied to every score-mode threshold. Leave unset to use checkpoint thresholds. |
| `ALERT_WEBHOOK_URL` | Optional | Alerting integration | Webhook URL for `AlertManager(AlertConfig(webhook_url=...))`. The scoring API does not read this variable. |
| `API_KEY` | Recommended | Serving API | Shared secret for `POST /reload`. Falls back to `JEPA_API_KEY`. Reload returns `503` when neither is set. |
| `JEPA_CHECKPOINT` | Optional | Serving API | Legacy alias for `MODEL_PATH`. |
| `JEPA_API_KEY` | Optional | Serving API | Legacy alias for `API_KEY`. |

Security notes:

- Store `API_KEY` in the platform secret manager, not in a Dockerfile or source
  control.
- Do not expose `/reload` publicly without a key.
- `THRESHOLD` overrides all modes at once. Prefer the checkpoint's calibrated
  thresholds unless you have a specific operational reason to pin one.

## 4. Scaling notes

The API is stateless and can run as multiple replicas behind a load balancer:

- No sticky sessions are required.
- Each replica loads its own copy of the model; memory scales with replica
  count.
- `/reload` affects only the replica that receives it. For consistent model
  versions, roll a new deployment rather than reloading individual replicas.
- Autoscale on CPU utilization or concurrent requests. Start with 1 vCPU and
  2 GB per replica, then measure.
- Keep the checkpoint on shared read-only storage if replicas must all use the
  same model version.
- If alert output is enabled, use a shared append target or a per-replica file;
  JSONL files on local disk are not aggregated across replicas.

## 5. Monitoring

The API currently logs one JSON line per request and exposes `/health`. A
Prometheus endpoint is a recommended next addition, for example with
`prometheus-fastapi-instrumentator`:

```python
from prometheus_fastapi_instrumentator import Instrumentator

Instrumentator().instrument(app).expose(app, endpoint="/metrics")
```

Suggested metrics and alerts:

- Request rate, 4xx/5xx error rate, and p50/p95/p99 latency per route.
- Container restarts and failed health checks.
- `/score` latency separated by context-only vs context-plus-future windows.
- Score distribution drift and anomaly-rate drift versus validation data.
- Reload failures and the loaded checkpoint identifier (from `/model`).
- Saturation: CPU, memory, and in-flight requests per replica.

Scrape `/metrics` with Prometheus, visualize in Grafana, and alert on sustained
5xx rates, latency regressions, or a sudden anomaly-rate change.
