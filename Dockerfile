FROM python:3.10-slim

RUN apt-get update && apt-get install -y python-is-python3 python3-pip libsndfile1 ffmpeg && \
    rm -rf /var/lib/apt/lists/*

RUN python3 -m pip install -U pip pipenv

WORKDIR /app
ENV PYTHONPATH="/app"
ENV MLFLOW_TRACKING_URI="http://host.docker.internal:5000"

# Copy Pipenv files first (for build caching)
COPY env/Pipfile env/Pipfile.lock ./
RUN pipenv install --system --deploy

# Copy application code
COPY src/ /app/src/
COPY settings/ /app/settings/
COPY outputs/ /app/outputs/

COPY mlflow/mlruns/1/a87cc0a27edf4fca8c9b2ed5815f7f09/artifacts/model/best_model /app/best_model

EXPOSE 9696

# Run Flask app via Gunicorn
ENTRYPOINT ["gunicorn", "--workers=1", "--timeout=0", "--bind=0.0.0.0:9696", "src.app.app:app"]