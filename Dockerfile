FROM astrocrpublic.azurecr.io/runtime:3.0-5

# LightGBM needs the OpenMP library. Nothing is compiled here: every Python package in
# requirements.txt comes as a ready-made wheel, so no compilers are installed.
USER root
RUN apt-get -o Acquire::Retries=5 -o Acquire::http::Timeout=20 update \
    && apt-get -o Acquire::Retries=5 -o Acquire::http::Timeout=20 install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

USER astro

# Set environment variables for MLflow and MinIO
ENV MLFLOW_TRACKING_URI=http://mlflow:5001
ENV MLFLOW_S3_ENDPOINT_URL=http://minio:9000
ENV AWS_ACCESS_KEY_ID=minioadmin
ENV AWS_SECRET_ACCESS_KEY=minioadmin
ENV AWS_DEFAULT_REGION=us-east-1
