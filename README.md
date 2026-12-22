# Acoustic Scene Classification — MLOps Project

MLOps project on Acoustic Scene Classification (ASC) using the [TAU Urban Acoustic Scenes 2020 Mobile](https://dcase.community/challenge2020/task1) dataset.

<img src="docs/mlops.png" alt="Architecture diagram">

## Tech stack

| Concern | Tool |
|---|---|
| Data versioning | DVC |
| Pipeline orchestration | Prefect |
| Configuration | Hydra |
| Model | PyTorch (CRNN) |
| Experiment tracking | MLflow (SQLite) |
| Deployment | Flask + Gunicorn + Docker |
| Monitoring | Prometheus + Grafana |
| CI | GitHub Actions |

## Architecture

```
new data / drift detected
        ↓
    dvc repro              ← ct_pipeline triggers this
        ↓
 training_pipeline         ← trains, registers candidate, promotes champion
        ↓
 docker compose up --build ← redeploy inference API with new champion
        ↓
  prometheus / grafana     ← monitor performance + drift
```

### Data pipeline (DVC)
`bronze` → `silver` → `gold` → `compute_reference_stats`

- **Bronze**: ingest raw DCASE CSVs, validate schema
- **Silver**: merge metadata with split assignments (train/val/test)
- **Gold**: encode labels, produce ML-ready CSV
- **compute_reference_stats**: compute mel spectrogram reference statistics for drift monitoring

### Training
- Feature extraction: mel spectrogram (`src/transforms/`)
- Model: CRNN — CNN blocks → RNN → attention pooling → MLP (`src/model/`)
- Trainer + training module (`src/training/`)
- Prefect flow with MLflow tracking and model registry (`src/pipelines/training_pipelines.py`)
- Auto-promotes best candidate to `champion` alias after each run

### Inference
- REST API: `POST /predict`, `GET /health`, `GET /metrics` (`src/app/app.py`)
- Batch inference: `src/pipelines/batch_inference_pipelines.py`
- Model loaded from MLflow registry (`@champion` alias) with local fallback

### Monitoring
- **Performance**: Prometheus counters/histograms on inference latency and request count
- **Drift**: mel spectrogram feature drift vs training reference, exposed as Prometheus gauges
- **Drift pipeline**: scheduled Prefect flow (`src/pipelines/drift_monitoring_pipeline.py`) writing `monitoring/drift.json`

### Continuous training
- `src/pipelines/ct_pipeline.py` — host-side watcher combining two signals:
  - Drift detected (`monitoring/drift.json`)
  - Data change (`dvc status train`)
- Interval cooldown between retraining runs

---

## How to run

### Prerequisites
- Python 3.10, pipenv, Docker, Docker Compose, DVC
- TAU Urban Acoustic Scenes 2020 Mobile dataset in `data/raw/`

### 1. Install dependencies

```bash
cd env && pipenv install --dev --system && cd ..
```

### 2. Start MLflow server and Prefect server

```bash
mlflow server --backend-store-uri sqlite:///mlflow/mlruns.db \
              --default-artifact-root ./mlflow/mlruns \
              --host 0.0.0.0 --port 5000

prefect server start
```

Open **http://localhost:5000** and **http://localhost:4200** to verify.

### 3. Run the data and training pipeline

```bash
dvc repro
```

Runs all stages: bronze → silver → gold → compute_reference_stats → train. Skips stages whose inputs haven't changed.

#### 3.1 Data pipeline
Move data through bronze, silver, and gold stages. Gold stage results in ML ready data

#### 3.2. Train and promote

Training pipeline can be triggered manually with
```bash
python -m src.pipelines.training_pipelines
```

- Trains CRNN, logs metrics and artifacts to MLflow
- Registers model as candidate in the MLflow registry
- Auto-promotes to `champion` alias if accuracy exceeds current champion

To skip promotion (experimental run):
```bash
python -m src.pipelines.training_pipelines promote=false
```

### 4. Deploy all services

```bash
docker compose up --build
```

| Service | URL |
|---|---|
| Inference API | http://localhost:9696 |
| Prometheus | http://localhost:9090 |
| Grafana | http://localhost:3000 (admin / admin) |
| cAdvisor | http://localhost:8080 |
|Prefect (for drift monitoring) | http://localhost:4201|

```bash
# health check
curl http://localhost:9696/health

# inference
curl -X POST http://localhost:9696/predict -F "file=@audio.wav"

# raw Prometheus metrics
curl http://localhost:9696/metrics
```

Tear down:
```bash
docker compose down --volumes --rmi all
```

### 5. Monitoring

**Prometheus** (http://localhost:9090) — useful PromQL queries:
```promql
# Request rate (requests per second over last 5 min)
rate(inference_requests_total[5m])

# p95 latency over last 5 min
histogram_quantile(0.95, rate(inference_latency_seconds_bucket[5m]))

# Error rate
rate(inference_requests_total{status="error"}[5m])

# Container CPU usage rate
rate(container_cpu_usage_seconds_total{name="inference-api"}[5m])

# Container memory usage
container_memory_usage_bytes{name="inference-api"}

# Current drift score
mel_drift_score

# Drift score over time (useful for spotting gradual shift)
mel_drift_score[6h]

# Is drift currently flagged?
mel_drift_detected

# How many samples are in the window?
mel_drift_window_size
```

**Grafana** (http://localhost:3000):
1. Add data source → Prometheus → URL: `http://prometheus:9090`
2. Create dashboard panels using the queries above

### 6. Continuous training (CT)

```bash
# one-shot check (manual trigger)
python -m src.pipelines.ct_pipeline

# long-running scheduled watcher (checks every hour)
python -m src.pipelines.ct_pipeline --scheduled
```

The watcher checks drift and data change signals. If either is active and the cooldown has elapsed, it runs `dvc repro train` then prompts to redeploy.

Full CT loop:
1. Add new audio → `dvc repro gold` → ct_pipeline detects data change → retrains → promotes
2. Or: drift builds up in production → ct_pipeline detects → retrains → promotes
3. Reloading mechanism to check if there is new model version, if yes, update model automatically

### 7. Continuous integration (CI)

GitHub Actions runs on every push / PR to `main`:
- **lint**: `black --check src/ tests/`
- **test**: `pytest tests/ -v`

View results at `github.com/<repo>/actions`.

Run locally:
```bash
black src/ tests/
pytest tests/ -v
```
