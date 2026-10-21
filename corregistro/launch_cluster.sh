#!/bin/bash

set -euo pipefail

module load Python/3.11.5-GCCcore-11.2.0

cleanup() {
    echo "Terminando servidores..."
    trap - EXIT SIGINT SIGTERM SIGHUP

    # Mata todo el grupo de procesos creado por este script
    kill -- -$$ 2>/dev/null || true
}

trap cleanup EXIT SIGINT SIGTERM SIGHUP

# ----------------------------
# Jupyter Lab
# ----------------------------
(
    source /projects/ceib/python_enviroments/radiomics_venv/bin/activate
    cd /home/jaalzate/Projects/Tumor-Habitats-Prostate-Cancer

    exec jupyter lab \
        --no-browser \
        --ip=0.0.0.0 \
        --port=8888 \
        --ServerApp.port_retries=0
) &

# ----------------------------
# FastAPI
# ----------------------------
(
    source /home/jaalzate/Projects/Tumor-Habitats-Prostate-Cancer/corregistro/.venv/bin/activate
    cd /home/jaalzate/Projects/Tumor-Habitats-Prostate-Cancer/corregistro

    exec python -m uvicorn server:app \
        --host 0.0.0.0 \
        --port 8080
) &

wait