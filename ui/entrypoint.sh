#!/bin/bash
set -e

# System library needed by LightGBM
apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

# Python dependencies (versions kept in sync with the Airflow image via requirements.txt)
pip install --no-cache-dir -r /app/requirements.txt

# Run Streamlit app
exec streamlit run /app/inference_app.py --server.address 0.0.0.0 --server.port 8501 --server.headless true
